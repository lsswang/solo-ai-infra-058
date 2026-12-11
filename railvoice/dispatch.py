"""夜间天窗检修台：接声纹故障分，核天窗许可与轨道车名额，发派工令。

规则要点：
* 故障分跨过抢修阈值，例行巡查工单升级为抢修排程；高危分重复到达时工单稳住不动
  （同一单号、同一状态），靠每区段单调递增的消费序号挡住旧消息迟滞回灌。
* 区间天窗许可被撤、或所属工务段轨道车名额被扣光，在途工单立即挂起；
  邻段许可在手、车辆充裕的班组不受波及，照常派发。
* 历史工单凭号翻看只返回冻结快照，绝不回写；全部状态变化以只追加事件入账。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

OrderKind = Literal["routine", "repair"]
OrderStatus = Literal["dispatched", "suspended", "closed"]


class StaleConsumptionError(ValueError):
    """迟到/重复的旧消费消息：序号不大于该区段已消费序号，整体拒收且不产生任何副作用。"""


class UnknownSectionError(KeyError):
    pass


# ---------------------------------------------------------------- 不可变事件
@dataclass(frozen=True)
class OrderEvent:
    tick: int
    order_no: int
    section: int
    kind: str
    status: str
    detail: str


@dataclass(frozen=True)
class WorkOrder:
    """工单冻结快照。状态流转不就地改写，而是生成新快照并追加事件。"""

    order_no: int
    section: int
    team: str
    kind: OrderKind
    status: OrderStatus
    score: float
    seq: int
    born_tick: int
    suspend_reason: str = ""

    @property
    def active(self) -> bool:
        return self.status in ("dispatched", "suspended")


@dataclass
class _SectionRuntime:
    section: int
    team: str
    permit: bool
    last_seq: int = -1
    score: float = 0.0
    active_order_no: int | None = None


class MaintenanceConsole:
    """天窗检修台状态机。逻辑时钟 *tick* 由调用方在每次外部输入时推进。"""

    def __init__(
        self,
        routine_threshold: float = 0.5,
        repair_threshold: float = 0.75,
        first_order_no: int = 10001,
    ) -> None:
        self.routine_threshold = routine_threshold
        self.repair_threshold = repair_threshold
        self._sections: dict[int, _SectionRuntime] = {}
        self._cars_total: dict[str, int] = {}
        self._cars_reserved: dict[str, int] = {}
        self._orders: dict[int, WorkOrder] = {}
        self._ledger: list[OrderEvent] = []
        self._stale_log: list[tuple[int, int, int]] = []  # (tick, section, seq)
        self._next_order_no = first_order_no
        self._tick = 0

    # ------------------------------------------------------------ 台账登记
    def add_section(self, section: int, team: str, permit: bool = True) -> None:
        if section in self._sections:
            raise ValueError(f"section {section} already registered")
        self._sections[section] = _SectionRuntime(section, team, permit)
        self._cars_total.setdefault(team, 0)
        self._cars_reserved.setdefault(team, 0)

    def _append(self, order: WorkOrder, status: OrderStatus, detail: str) -> None:
        self._ledger.append(
            OrderEvent(self._tick, order.order_no, order.section,
                       order.kind, status, detail)
        )

    # ------------------------------------------------------------ 资源核查
    def _free_cars(self, team: str) -> int:
        return self._cars_total[team] - self._cars_reserved[team]

    def set_car_count(self, team: str, total: int) -> None:
        """调整工务段轨道车总台数。名额扣光时，该段在途工单按最新单号倒序挂起。"""
        self._tick += 1
        if team not in self._cars_total:
            self._cars_total[team] = max(0, total)
            self._cars_reserved[team] = 0
            return
        previous = self._cars_total[team]
        self._cars_total[team] = max(0, total)
        if total < previous:
            while self._cars_reserved[team] > self._cars_total[team]:
                victims = sorted(
                    (o for o in self._orders.values()
                     if o.team == team and o.status == "dispatched"),
                    key=lambda o: o.order_no,
                    reverse=True,
                )
                if not victims:
                    break
                self._suspend(victims[0], reason="track_car_exhausted")
        elif total > previous:
            # 名额回升：尝试让该班组挂起工单按单号顺序复工。
            self._recover_team(team)

    def consume_car(self, team: str) -> None:
        """外部占用一台轨道车（名额扣一台）；无富余则触发挂起。"""
        self.set_car_count(team, self._cars_total.get(team, 0) - 1)

    def replenish_cars(self, team: str, total: int) -> None:
        """补还轨道车并尝试恢复该段挂起工单。"""
        self._tick += 1
        self._cars_total[team] = total
        self._recover_team(team)

    def revoke_permit(self, section: int) -> None:
        """撤掉区间天窗许可：该区段在途工单立即挂起。"""
        self._tick += 1
        rt = self._require_section(section)
        rt.permit = False
        order = self._active_order(section)
        if order is not None and order.status == "dispatched":
            self._suspend(order, reason="window_permit_revoked")

    def restore_permit(self, section: int) -> None:
        """恢复天窗许可：条件满足时自动复工（单号不变）。"""
        self._tick += 1
        rt = self._require_section(section)
        rt.permit = True
        self._recover_section(section)

    # ------------------------------------------------------------ 故障分消费
    def ingest_score(self, section: int, score: float, seq: int) -> WorkOrder | None:
        """消费一条带单调序号的故障分，返回该区段当前工单快照（无工单返回 None）。

        旧消息（seq 不大于已消费序号）一律拒收，记入迟滞日志，状态纹丝不动。
        """
        self._tick += 1
        rt = self._require_section(section)
        if seq <= rt.last_seq:
            self._stale_log.append((self._tick, section, seq))
            raise StaleConsumptionError(
                f"section {section} stale score seq={seq}, "
                f"already consumed up to {rt.last_seq}"
            )
        rt.last_seq = seq
        rt.score = float(score)

        if score >= self.repair_threshold:
            target: OrderKind | None = "repair"
        elif score >= self.routine_threshold:
            target = "routine"
        else:
            target = None

        current = self._active_order(section)
        if target is None:
            if current is not None:
                self._close(current, detail="score_below_routine")
            return None

        if current is None:
            order = self._open(rt, target, score, seq)
        elif current.kind != target:
            # 分值跳升：例行 -> 抢修，旧单结清、新单接续；降级同理。
            self._close(current, detail=f"superseded_by_{target}")
            order = self._open(rt, target, score, seq)
        else:
            # 高危分稳住不动：同级别新分数沿用原单号，不新建、不扰动状态。
            order = current
        return self._orders[order.order_no]

    # ------------------------------------------------------------ 工单生命周期
    def _open(self, rt: _SectionRuntime, kind: OrderKind, score: float, seq: int) -> WorkOrder:
        order_no = self._next_order_no
        self._next_order_no += 1
        order = WorkOrder(
            order_no=order_no,
            section=rt.section,
            team=rt.team,
            kind=kind,
            status="suspended",
            score=score,
            seq=seq,
            born_tick=self._tick,
        )
        self._orders[order_no] = order
        rt.active_order_no = order_no
        self._append(order, "suspended", "order_created")
        self._try_dispatch(order)
        return order

    def _try_dispatch(self, order: WorkOrder) -> WorkOrder:
        rt = self._sections[order.section]
        if order.status != "suspended":
            return order
        if not rt.permit:
            updated = self._replace(order, status="suspended",
                                    suspend_reason="window_permit_revoked")
            self._append(updated, "suspended", "awaiting_window_permit")
            return updated
        if self._free_cars(order.team) <= 0:
            updated = self._replace(order, status="suspended",
                                    suspend_reason="track_car_exhausted")
            self._append(updated, "suspended", "awaiting_track_car")
            return updated
        self._cars_reserved[order.team] += 1
        updated = self._replace(order, status="dispatched", suspend_reason="")
        self._append(updated, "dispatched", "permit_and_car_ready")
        return updated

    def _suspend(self, order: WorkOrder, reason: str) -> WorkOrder:
        if order.status != "dispatched":
            return order
        self._cars_reserved[order.team] -= 1  # 挂起即释放车辆，留给邻段班组
        updated = self._replace(order, status="suspended", suspend_reason=reason)
        self._append(updated, "suspended", reason)
        return updated

    def _close(self, order: WorkOrder, detail: str) -> WorkOrder:
        if order.status == "dispatched":
            self._cars_reserved[order.team] -= 1
        updated = self._replace(order, status="closed")
        self._append(updated, "closed", detail)
        self._sections[order.section].active_order_no = None
        return updated

    def _recover_section(self, section: int) -> None:
        order = self._active_order(section)
        if order is not None and order.status == "suspended":
            self._try_dispatch(order)

    def _recover_team(self, team: str) -> None:
        # 与挂起时的倒序对应：最新单号的挂起工单优先复工，直到名额用尽。
        suspended = sorted(
            (o for o in self._orders.values()
             if o.team == team and o.status == "suspended"),
            key=lambda o: o.order_no,
            reverse=True,
        )
        for order in suspended:
            if not order.active:
                continue
            self._try_dispatch(order)

    # ------------------------------------------------------------ 查询（只读）
    def get_order(self, order_no: int) -> WorkOrder:
        """凭号翻看历史工单：返回冻结快照，不产生任何写入。"""
        return self._orders[order_no]

    def view_order(self, order_no: int) -> WorkOrder:
        """显式只读翻看别名，语义同 :meth:`get_order`。"""
        return self.get_order(order_no)

    def active_order(self, section: int) -> WorkOrder | None:
        return self._active_order(section)

    @property
    def ledger(self) -> tuple[OrderEvent, ...]:
        """只追加事件台账的只读副本。"""
        return tuple(self._ledger)

    @property
    def stale_log(self) -> tuple[tuple[int, int, int], ...]:
        return tuple(self._stale_log)

    def free_cars(self, team: str) -> int:
        return self._free_cars(team)

    # ------------------------------------------------------------ 内部辅助
    def _require_section(self, section: int) -> _SectionRuntime:
        try:
            return self._sections[section]
        except KeyError as exc:
            raise UnknownSectionError(section) from exc

    def _active_order(self, section: int) -> WorkOrder | None:
        rt = self._sections[section]
        if rt.active_order_no is None:
            return None
        order = self._orders[rt.active_order_no]
        return order if order.active else None

    def _replace(self, order: WorkOrder, **changes) -> WorkOrder:
        updated = WorkOrder(**{**order.__dict__, **changes})
        self._orders[order.order_no] = updated
        return updated
