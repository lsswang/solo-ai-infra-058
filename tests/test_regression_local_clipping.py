"""复现并钉死事故：偏斜四路 + 各路提前局部裁剪，十五轮内临界钢轨被漏判成正常。

同一初始权重下对照全局裁剪（合规）与局部裁剪（旧程序）。断言：
1. 全局轨迹临界区段召回持续走高、末轮双任务零漏判；
2. 局部轨迹承载高误差样本的那一路被显著砍扁，末轮仍有临界段双隐患漏判；
3. 同样的局部裁剪换成交错分摊则翻盘消失——证明病根是「高误差扎堆 + 提前缩水」。
"""

import numpy as np

from railvoice import (
    fresh_model,
    make_dataset,
    train_sharded_global,
    train_sharded_local,
)

# 与实验脚本 experiments/run_regression.py 保持一致的确定性配置。
SEED = 7
EPOCHS = 15
LR = 0.08
MAX_NORM = 1.0
N_CRITICAL = 160


def _critical_miss_both(model, data):
    idx = np.where(data.critical)[0]
    pf, ps = model.predict(data.x[idx])
    return float(((pf < 0.5) & (ps < 0.5)).mean())


def test_local_clipping_flips_critical_sections_within_15_epochs():
    data = make_dataset(n_samples=1024, n_critical=N_CRITICAL, seed=SEED)

    m_global = fresh_model(seed=0, hidden=384, in_dim=data.x.shape[1])
    m_local = fresh_model(seed=0, hidden=384, in_dim=data.x.shape[1])
    res_g = train_sharded_global(
        m_global, data, EPOCHS, LR, MAX_NORM, 4, "skewed", "fused"
    )
    res_l = train_sharded_local(
        m_local, data, EPOCHS, LR, MAX_NORM, 4, "skewed"
    )

    # 承载全部临界样本的第 0 路被提前砍扁，其它三路基本不裁。
    last = res_l.history[-1]
    ratios = last.timing["local_ratios"]
    assert ratios[0] < 0.5
    assert all(r > 0.9 for r in ratios[1:])

    # 全局轨迹：临界区段召回显著高于局部轨迹，且末轮零双漏判。
    assert _critical_miss_both(m_global, data) == 0.0
    assert _critical_miss_both(m_local, data) >= 0.02
    assert res_l.history[-1].critical_mean_score < res_g.history[-1].critical_mean_score - 0.08

    # 全局轨迹临界召回随轮次整体上行（末轮远好于第 2 轮的震荡低点）。
    assert res_g.history[-1].critical_recall_f >= 0.9
    assert res_g.history[-1].critical_recall_s >= 0.85


def test_interleaved_split_does_not_flip_under_same_local_clipping():
    data = make_dataset(n_samples=1024, n_critical=N_CRITICAL, seed=SEED)

    m_global = fresh_model(seed=0, hidden=384, in_dim=data.x.shape[1])
    m_local = fresh_model(seed=0, hidden=384, in_dim=data.x.shape[1])
    train_sharded_global(m_global, data, EPOCHS, LR, MAX_NORM, 4,
                         "interleaved", "fused")
    res_l = train_sharded_local(m_local, data, EPOCHS, LR, MAX_NORM, 4,
                                "interleaved")

    # 交错分摊让高误差样本均匀散开：各路裁剪比例彼此接近（对比偏斜时第 0 路
    # 被砍到 0.24、其余三路≈1 的悬殊差），临界翻盘不发生。
    ratios = res_l.history[-1].timing["local_ratios"]
    spread = max(ratios) - min(ratios)
    assert spread < 0.25
    assert _critical_miss_both(m_local, data) == 0.0
