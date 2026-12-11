"""第一关：四路偏斜 / 交错 / 随机切分下，全局裁剪梯度与整批轨迹对齐到浮点极限。

无论样本怎样分给各支路、两路动态配权怎样调，汇总后的总梯度范数、裁剪比例
与更新后的参数都必须贴紧单路整批；同时验证旧的局部裁剪确实偏离轨迹。
"""

import numpy as np
import pytest

from railvoice import (
    dynamic_weights,
    fresh_model,
    global_norm,
    grad_diff,
    make_dataset,
    train_full_batch,
    train_sharded_global,
    train_sharded_local,
)

SPLITS = ["skewed", "interleaved", "random"]
SCHEDULES = ["oscillate", "ramp", "fixed"]


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("aggregator", ["fused", "buffered"])
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_sharded_matches_full_batch_per_epoch(split, aggregator, schedule):
    data = make_dataset(n_samples=300, n_critical=64, seed=3)
    epochs, lr, max_norm = 6, 0.05, 2.0

    m_ref = fresh_model(seed=0, hidden=48, in_dim=data.x.shape[1])
    m_shard = fresh_model(seed=0, hidden=48, in_dim=data.x.shape[1])
    ref = train_full_batch(m_ref, data, epochs, lr, max_norm, schedule)
    got = train_sharded_global(
        m_shard, data, epochs, lr, max_norm, 4, split, aggregator, schedule
    )

    for h_ref, h_got in zip(ref.history, got.history):
        # 总范数与裁剪比例逐轮一致（范数是标量，直接全等）。
        assert h_ref.norm_before == pytest.approx(h_got.norm_before, abs=1e-12)
        assert h_ref.norm_after == pytest.approx(h_got.norm_after, abs=1e-12)
        assert h_ref.clip_ratio == pytest.approx(h_got.clip_ratio, abs=1e-12)
        assert h_ref.w_f == h_got.w_f and h_ref.w_s == h_got.w_s

    max_abs, max_rel = grad_diff(m_ref.params(), m_shard.params())
    # float64 机器 epsilon 量级：绝对误差 ~1e-16，相对误差 ~1e-14。
    assert max_abs <= 1e-13
    assert max_rel <= 1e-11


@pytest.mark.parametrize("split", SPLITS)
def test_single_epoch_raw_gradients_identical_before_clipping(split):
    """裁剪之前的未裁剪梯度，两种汇总写法与整批逐元素相同。"""
    from railvoice.aggregate import FusedShardAggregator, BufferedShardAggregator
    from railvoice.data import split_dataset

    data = make_dataset(n_samples=280, n_critical=48, seed=5)
    epoch = 3
    w_f, w_s = dynamic_weights(epoch, "oscillate")

    model = fresh_model(seed=2, hidden=40, in_dim=data.x.shape[1])
    full_cache = model.forward(data.x, data.y_f, data.y_s)
    g_full = model.backward(full_cache, w_f, w_s, scale=1.0)

    from railvoice.data import split_dataset

    shards = split_dataset(data, 4, split, seed=0)
    fused = FusedShardAggregator(model, data.n)
    buffered = BufferedShardAggregator(model, data.n)
    for shard_idx in shards:
        cache = model.forward(data.x[shard_idx], data.y_f[shard_idx], data.y_s[shard_idx])
        fused.add_shard(cache, w_f, w_s)
        buffered.add_shard(cache, w_f, w_s)

    g_fused = fused.finalize(1e9).grads  # 阈值极大 -> 不触发裁剪
    g_buf = buffered.finalize(1e9).grads
    for name in g_full:
        np.testing.assert_allclose(g_fused[name], g_full[name], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(g_buf[name], g_full[name], rtol=1e-12, atol=1e-14)
    assert global_norm(g_fused) == pytest.approx(global_norm(g_full), abs=1e-11)


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("aggregator", ["fused", "buffered"])
@pytest.mark.parametrize("max_norm", [0.2, 50.0])
def test_clipping_active_and_inactive_both_align(split, aggregator, max_norm):
    """裁剪真实触发（小阈值）与不触发（大阈值）两种情形都须贴紧整批。"""
    data = make_dataset(n_samples=256, n_critical=64, seed=12)
    m_ref = fresh_model(seed=0, hidden=48, in_dim=data.x.shape[1])
    m_shard = fresh_model(seed=0, hidden=48, in_dim=data.x.shape[1])
    ref = train_full_batch(m_ref, data, 5, 0.05, max_norm, "oscillate")
    got = train_sharded_global(m_shard, data, 5, 0.05, max_norm, 4,
                               split, aggregator, "oscillate")
    for h_ref, h_got in zip(ref.history, got.history):
        assert h_ref.clip_ratio == pytest.approx(h_got.clip_ratio, abs=1e-12)
        assert h_ref.norm_after == pytest.approx(h_got.norm_after, abs=1e-12)
    max_abs, _ = grad_diff(m_ref.params(), m_shard.params())
    assert max_abs <= 1e-13


def test_dynamic_weights_feed_both_paths_identically():
    """配权逐轮变化时，整批与拆批拿到的是同一组权重，且权重确实在变。"""
    data = make_dataset(n_samples=200, n_critical=40, seed=9)
    m1 = fresh_model(seed=4, hidden=32, in_dim=data.x.shape[1])
    m2 = fresh_model(seed=4, hidden=32, in_dim=data.x.shape[1])
    r1 = train_full_batch(m1, data, 10, 0.05, 1.5, "ramp")
    r2 = train_sharded_global(m2, data, 10, 0.05, 1.5, 4, "skewed", "fused", "ramp")
    ws1 = [(h.w_f, h.w_s) for h in r1.history]
    ws2 = [(h.w_f, h.w_s) for h in r2.history]
    assert ws1 == ws2
    assert len({round(w, 9) for w, _ in ws1}) > 1  # 权重随轮次确实在调整


def test_local_clipping_diverges_only_under_skew():
    """局部裁剪在偏斜切分下偏离整批轨迹；交错切分下偏差小一个量级。"""
    data = make_dataset(n_samples=400, n_critical=80, seed=6)

    def divergence(split):
        m_g = fresh_model(seed=0, hidden=64, in_dim=data.x.shape[1])
        m_l = fresh_model(seed=0, hidden=64, in_dim=data.x.shape[1])
        train_sharded_global(m_g, data, 8, 0.08, 1.0, 4, split, "fused")
        train_sharded_local(m_l, data, 8, 0.08, 1.0, 4, split)
        return grad_diff(m_g.params(), m_l.params())[0]

    d_skew = divergence("skewed")
    d_inter = divergence("interleaved")
    assert d_skew > 1e-3
    # 交错把高误差样本散开，局部裁剪的轨迹偏差明显小于偏斜情形。
    assert d_inter < d_skew / 2
