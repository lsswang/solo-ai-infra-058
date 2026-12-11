"""合成声纹数据：双任务标签、动态轮次配权、以及四路并行的两种切分。

样本模拟轨道声学指纹（24 维谱特征）。两个标签彼此相关：
``y_f``=扣件松动，``y_s``=轨枕暗裂，由共同的潜在结构 + 各自噪声生成。
同时显式构造一批「临界区段」高误差样本（双隐患正样本、信号更弱），
它们在偏斜切分下会整段落进同一路，专门用于复现局部裁剪翻盘事故。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_DIM = 24


@dataclass
class VoiceDataset:
    x: np.ndarray                    # (N, 24)
    y_f: np.ndarray                  # 扣件松动标签 (N,)
    y_s: np.ndarray                  # 轨枕暗裂标签 (N,)
    critical: np.ndarray             # 临界区段样本掩码 (N,) bool
    section: np.ndarray              # 钢轨区段编号 (N,)
    name: str = "synthetic"

    @property
    def n(self) -> int:
        return self.x.shape[0]


def make_dataset(
    n_samples: int = 1024,
    n_critical: int = 128,
    seed: int = 42,
) -> VoiceDataset:
    """生成带双任务标签的合成声纹。

    普通样本与临界样本共用一组潜在判别方向，但临界样本信噪比更低、
    且两个标签同时为正，属最容易在训练早期被「漏判成正常」的临近告警钢轨。
    """
    rng = np.random.default_rng(seed)
    n = n_samples
    section = rng.integers(0, 32, size=n)  # 32 个工务段区段

    # 潜在因子与两个任务各自的判别投影方向。
    latent = rng.standard_normal((n, 6))
    w_lat_f = rng.standard_normal(6)
    w_lat_s = rng.standard_normal(6)
    shared = latent @ rng.standard_normal((6, FEATURE_DIM)) * 0.5

    logit_f = latent @ w_lat_f
    logit_s = 0.8 * (latent @ w_lat_s) + 0.5 * logit_f  # 两任务相关
    y_f = (logit_f + rng.standard_normal(n) * 0.6 > 0).astype(np.float64)
    y_s = (logit_s + rng.standard_normal(n) * 0.7 > 0).astype(np.float64)

    noise = rng.standard_normal((n, FEATURE_DIM))
    signal_f = np.outer(2 * y_f - 1, rng.standard_normal(FEATURE_DIM))
    signal_s = np.outer(2 * y_s - 1, rng.standard_normal(FEATURE_DIM)) * 0.8
    x = shared + signal_f + signal_s + noise

    # 临界区段：挑双正样本中信号最弱的一批，再额外加噪并压低信号幅度。
    both_pos = np.where((y_f == 1) & (y_s == 1))[0]
    strength = np.abs(logit_f[both_pos]) + np.abs(logit_s[both_pos])
    weak_order = both_pos[np.argsort(strength)]
    n_critical = min(n_critical, len(weak_order))
    critical_idx = weak_order[:n_critical]
    critical = np.zeros(n, dtype=bool)
    critical[critical_idx] = True
    # 临界样本信噪比显著降低，构成训练中的高误差扎堆样本。
    x[critical_idx] *= 0.35
    x[critical_idx] += rng.standard_normal((n_critical, FEATURE_DIM)) * 1.4
    # 临界样本集中到若干连续区段，模拟「好几段临近告警钢轨」。
    section[critical_idx] = rng.integers(24, 28, size=n_critical)

    return VoiceDataset(
        x=x.astype(np.float64),
        y_f=y_f,
        y_s=y_s,
        critical=critical,
        section=section,
    )


# ---------------------------------------------------------------- 切分方式
def split_dataset(
    data: VoiceDataset, n_shards: int, mode: str, seed: int = 0
) -> list[np.ndarray]:
    """按数据集的临界样本掩码做切分，返回每路的样本索引数组。"""
    n = data.n
    idx = np.arange(n)
    if mode == "interleaved":
        return [idx[k::n_shards] for k in range(n_shards)]

    rng = np.random.default_rng(seed)
    if mode == "random":
        perm = rng.permutation(n)
        return [np.array(sorted(perm[k::n_shards])) for k in range(n_shards)]

    if mode != "skewed":
        raise ValueError(f"unknown split mode: {mode}")
    return _skewed_with_mask(n, n_shards, data.critical, rng)


def _skewed_with_mask(
    n: int, n_shards: int, critical_mask: np.ndarray, rng: np.random.Generator
) -> list[np.ndarray]:
    crit = np.where(critical_mask)[0]
    rest = np.where(~critical_mask)[0]
    rng.shuffle(rest)
    # 先让每路拿到大致均等的普通样本，再把全部临界样本压进第 0 路。
    shards: list[list[int]] = [list(rest[k::n_shards]) for k in range(n_shards)]
    shards[0].extend(crit.tolist())
    return [np.array(sorted(s), dtype=np.int64) for s in shards]


# ---------------------------------------------------------------- 动态配权
def dynamic_weights(epoch: int, schedule: str = "oscillate") -> tuple[float, float]:
    """两路损失权重随轮次调整。

    - ``oscillate``：扣件/轨枕权重反相振荡，和恒为 2；
    - ``ramp``：扣件权重线性让位给轨枕；
    - ``fixed``：等权 1:1。
    """
    if schedule == "fixed":
        return 1.0, 1.0
    if schedule == "ramp":
        t = epoch / 14.0
        return float(1.5 - t), float(0.5 + t)
    if schedule == "oscillate":
        t = 0.6 * np.sin(epoch * 2 * np.pi / 5.0)
        return float(1.0 + t), float(1.0 - t)
    raise ValueError(f"unknown schedule: {schedule}")
