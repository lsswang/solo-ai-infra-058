"""第二关：夜间天窗检修台的状态机、迟滞防护与历史工单封冻。"""

import pytest

from railvoice import MaintenanceConsole, StaleConsumptionError, UnknownSectionError


@pytest.fixture()
def console():
    c = MaintenanceConsole(routine_threshold=0.5, repair_threshold=0.75)
    # 两个相邻区段，分属同一工务段班组 A；另有班组 B 的区段 2。
    c.add_section(section=10, team="A", permit=True)
    c.add_section(section=11, team="A", permit=True)
    c.add_section(section=20, team="B", permit=True)
    c.set_car_count("A", 2)
    c.set_car_count("B", 1)
    return c


# ------------------------------------------------------------ 分值跳升与切换
def test_routine_to_repair_upgrade_on_score_jump(console):
    low = console.ingest_score(10, 0.55, seq=1)
    assert low.kind == "routine" and low.status == "dispatched"

    high = console.ingest_score(10, 0.92, seq=2)
    assert high.kind == "repair" and high.status == "dispatched"
    # 升级产生新单号，旧例行单被结清关闭。
    assert high.order_no != low.order_no
    old = console.get_order(low.order_no)
    assert old.status == "closed"
    assert any(
        e.order_no == low.order_no and e.status == "closed"
        and "superseded" in e.detail
        for e in console.ledger
    )


def test_below_routine_score_closes_order(console):
    console.ingest_score(10, 0.9, seq=1)
    assert console.active_order(10) is not None
    console.ingest_score(10, 0.1, seq=2)
    assert console.active_order(10) is None
    assert console.free_cars("A") == 2  # 车辆释放


def test_high_risk_score_holds_order_steady(console):
    first = console.ingest_score(10, 0.95, seq=1)
    second = console.ingest_score(10, 0.97, seq=2)
    third = console.ingest_score(10, 0.99, seq=3)
    # 高危分稳住不动：同一单号、同一状态，不新建工单。
    assert first.order_no == second.order_no == third.order_no
    assert all(o.status == "dispatched" for o in (first, second, third))
    assert console.free_cars("A") == 1  # 始终只占一台车


# ------------------------------------------------------------ 旧消费迟滞
def test_stale_and_duplicate_sequence_rejected_without_side_effect(console):
    good = console.ingest_score(10, 0.9, seq=5)
    before = len(console.ledger)

    for stale_seq in (5, 3, 0):
        with pytest.raises(StaleConsumptionError):
            console.ingest_score(10, 0.99, seq=stale_seq)

    # 迟滞消息未改动任何状态：单号不变、台账不增、车辆不多占。
    assert console.active_order(10).order_no == good.order_no
    assert len(console.ledger) == before
    assert console.free_cars("A") == 1
    assert all(s == 10 for _, s, _ in console.stale_log)

    # 序号继续向前仍正常消费。
    nxt = console.ingest_score(10, 0.91, seq=6)
    assert nxt.order_no == good.order_no


def test_unknown_section_rejected(console):
    with pytest.raises(UnknownSectionError):
        console.ingest_score(999, 0.9, seq=1)


# ------------------------------------------------------------ 撤天窗 / 缺车
def test_revoke_permit_suspends_immediately_and_restore_resumes(console):
    order = console.ingest_score(10, 0.9, seq=1)
    assert order.status == "dispatched"
    assert console.free_cars("A") == 1

    console.revoke_permit(10)
    suspended = console.active_order(10)
    assert suspended.status == "suspended"
    assert suspended.suspend_reason == "window_permit_revoked"
    assert suspended.order_no == order.order_no  # 单号不变
    assert console.free_cars("A") == 2            # 挂起释放车辆

    console.restore_permit(10)
    resumed = console.active_order(10)
    assert resumed.status == "dispatched"
    assert resumed.order_no == order.order_no


def test_exhausted_cars_suspend_and_neighbor_with_cars_dispatches(console):
    # 班组 A 两台车先被两个区段占满。
    o10 = console.ingest_score(10, 0.9, seq=1)
    o11 = console.ingest_score(11, 0.9, seq=1)
    assert console.free_cars("A") == 0

    # 工务段轨道车名额被扣光：在途工单按最新单号倒序挂起。
    console.set_car_count("A", 0)
    assert console.active_order(11).status == "suspended"
    assert console.active_order(10).status == "suspended"

    # 邻段（班组 B）许可在手、车辆充裕，照常派发，不受 A 段牵连。
    o20 = console.ingest_score(20, 0.9, seq=1)
    assert o20.status == "dispatched"

    # 补还一台车：只够恢复一张工单（最新的 11 区段）。
    console.set_car_count("A", 1)
    assert console.active_order(11).status == "dispatched"
    assert console.active_order(10).status == "suspended"


def test_new_order_waits_when_no_permit_or_car(console):
    console.revoke_permit(10)
    order = console.ingest_score(10, 0.95, seq=1)
    assert order.status == "suspended"
    assert order.suspend_reason == "window_permit_revoked"

    console.set_car_count("A", 0)
    console.restore_permit(10)
    # 许可恢复但无车，仍挂起，原因切换为缺车。
    assert console.active_order(10).suspend_reason == "track_car_exhausted"

    console.set_car_count("A", 2)
    assert console.active_order(10).status == "dispatched"


def test_neighbor_independence_under_revocation(console):
    o10 = console.ingest_score(10, 0.9, seq=1)
    o11 = console.ingest_score(11, 0.9, seq=1)
    console.revoke_permit(10)
    assert console.active_order(10).status == "suspended"
    # 邻段许可在手、车辆仍有保障，工单纹丝不动。
    assert console.active_order(11).status == "dispatched"
    assert o11.order_no == console.active_order(11).order_no


# ------------------------------------------------------------ 历史工单封冻
def test_history_orders_frozen_and_append_only(console):
    first = console.ingest_score(10, 0.55, seq=1)
    console.ingest_score(10, 0.95, seq=2)
    snapshot = console.get_order(first.order_no)
    assert snapshot.status == "closed"

    # 凭号翻看多次，拿到的快照内容逐字段相同，且后续事件不回改旧单。
    again = console.view_order(first.order_no)
    assert again == snapshot
    ledger_len = len(console.ledger)
    console.view_order(first.order_no)
    console.get_order(first.order_no)
    assert len(console.ledger) == ledger_len  # 只读翻看不产生事件

    # 台账只追加：每次状态流转都留痕，事件不可变（frozen dataclass）。
    with pytest.raises(Exception):
        console.ledger[0].status = "tampered"  # type: ignore[misc]
    kinds = [(e.order_no, e.status) for e in console.ledger]
    assert (first.order_no, "closed") in kinds
    assert all(e.tick >= 0 for e in console.ledger)


def test_order_numbers_monotonic_across_sections(console):
    o1 = console.ingest_score(10, 0.9, seq=1)
    o2 = console.ingest_score(11, 0.6, seq=1)
    o3 = console.ingest_score(20, 0.9, seq=1)
    assert o1.order_no < o2.order_no < o3.order_no
