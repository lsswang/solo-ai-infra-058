"""实验二：声纹模型故障分 -> 夜间天窗检修台 的端到端派单演练。

先用全局裁剪训练声纹双任务网络，再把各钢轨区段的预测故障分喂给检修台，
演练分值跳升升级、旧消息迟滞拒收、撤天窗/缺车挂起与历史工单封冻。

运行：python -m experiments.run_dispatch_demo
"""

from __future__ import annotations

import numpy as np

from railvoice import (
    MaintenanceConsole,
    StaleConsumptionError,
    make_dataset,
    fresh_model,
    train_sharded_global,
)


def main() -> None:
    # 1) 合规训练声纹模型（四路偏斜 + 全局范数裁剪）。
    data = make_dataset(n_samples=1024, n_critical=160, seed=7)
    model = fresh_model(0, hidden=384)
    train_sharded_global(model, data, 15, 0.08, 1.0, 4, "skewed", "fused")

    # 2) 按区段汇总故障分（两路概率均值，再取区段内均值作为整段评级），
    #    挑出一个中危段与三个高危段分别演练。
    pf, ps = model.predict(data.x)
    score = (pf + ps) / 2.0
    section_score = {
        sec: float(score[data.section == sec].mean())
        for sec in np.unique(data.section)
    }
    ordered = sorted(section_score, key=section_score.get)
    routine_sec = next(s for s in ordered if 0.55 <= section_score[s] < 0.75)
    high_secs = sorted(section_score, key=section_score.get, reverse=True)[:3]
    demo_sections = [routine_sec] + high_secs
    teams = ["工务一段", "工务一段", "工务二段", "工务二段"]

    console = MaintenanceConsole(routine_threshold=0.5, repair_threshold=0.75)
    for sec, team in zip(demo_sections, teams):
        console.add_section(sec, team, permit=True)
    # 工务一段两张单给两台车，工务二段两张单给两台车，首轮均可正常派发。
    console.set_car_count("工务一段", 2)
    console.set_car_count("工务二段", 2)

    print("=== 首轮故障分接入（序号 seq=1）===")
    orders = {}
    for sec in demo_sections:
        order = console.ingest_score(sec, section_score[sec], seq=1)
        orders[sec] = order
        print(f"区段 {sec:>2} 故障分 {section_score[sec]:.3f} -> "
              f"工单 {order.order_no} [{order.kind}/{order.status}]")
    assert orders[routine_sec].kind == "routine"

    print("\n=== 分值跳升：中危区段故障分冲高，例行巡查切抢修排程 ===")
    top = routine_sec
    jumped = console.ingest_score(top, 0.93, seq=2)
    print(f"区段 {top} 新单 {jumped.order_no} [{jumped.kind}/{jumped.status}]，"
          f"旧例行单 {orders[top].order_no} 已 "
          f"{console.get_order(orders[top].order_no).status}")
    assert jumped.order_no != orders[top].order_no and jumped.kind == "repair"

    print("\n=== 旧消费迟滞：重放 seq=1 必须拒收且无副作用 ===")
    before = len(console.ledger)
    try:
        console.ingest_score(top, 0.99, seq=1)
    except StaleConsumptionError as exc:
        print(f"已拒收：{exc}")
    assert len(console.ledger) == before

    print("\n=== 撤天窗许可：在途工单立即挂起；邻段不受影响 ===")
    console.revoke_permit(top)
    print(f"区段 {top}: {console.active_order(top).status} "
          f"({console.active_order(top).suspend_reason})")
    neighbor = demo_sections[2]
    print(f"邻段 {neighbor}: {console.active_order(neighbor).status}（照常派发）")

    print("\n=== 轨道车名额扣光：工务二段在途工单挂起，补还后复工 ===")
    console.set_car_count("工务二段", 0)
    for sec in demo_sections[2:]:
        print(f"区段 {sec}: {console.active_order(sec).status}")
    console.set_car_count("工务二段", 2)
    for sec in demo_sections[2:]:
        print(f"补还后 区段 {sec}: {console.active_order(sec).status}")

    print("\n=== 历史工单封冻：凭号翻看只返回冻结快照 ===")
    old_no = orders[top].order_no
    snap = console.view_order(old_no)
    print(f"工单 {old_no} 冻结状态={snap.status}，台账事件数={len(console.ledger)}，"
          f"迟滞拦截={len(console.stale_log)} 条")


if __name__ == "__main__":
    main()
