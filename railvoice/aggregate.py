"""四路拆批反传后的梯度汇总与全局范数裁剪。

提供两种合规汇总写法（二者数学上严格等价于单路整批）：

* :class:`FusedShardAggregator` —— 各路反传时直接按动态配权把共享主干梯度
  合算进唯一一个累加器，全程只留一份梯度缓冲。省内存、省二次遍历，
  汇总全局范数时一次拼接即可，耦合最紧，为默认写法。
* :class:`BufferedShardAggregator` —— 每路分任务留存「未裁剪」的原始梯度副本，
  全部到齐后再按轮次配权合成并统一缩放。解耦清晰、便于逐路核对，
  代价是缓冲随路数线性放大、且要二次遍历所有分片梯度。

另提供 :func:`local_clipped_shard_grads`，复现旧程序「每支反传完各自做一回
局部范数裁剪」的错误写法，仅用于回归对照，严禁用于正式训练。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .model import (
    ForwardCache,
    TwoTaskMLP,
    global_norm,
    scale_grads,
    zero_grads_like,
)


@dataclass
class AggregateTiming:
    """记录一个轮次里各阶段墙钟秒数，便于拆写反传与范数汇总时间。"""

    backward: float = 0.0
    aggregate: float = 0.0
    norm_clip: float = 0.0
    update: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "backward": self.backward,
            "aggregate": self.aggregate,
            "norm_clip": self.norm_clip,
            "update": self.update,
            "clip_and_update": self.norm_clip + self.update,
        }


@dataclass
class AggregateResult:
    grads: dict[str, np.ndarray]
    norm_before: float
    norm_after: float
    clip_ratio: float
    timing: AggregateTiming = field(default_factory=AggregateTiming)


class FusedShardAggregator:
    """省内存写法：一个累加器，各路反传即合算，最后只算一次全局范数。"""

    name = "fused"

    def __init__(self, model: TwoTaskMLP, n_total: int) -> None:
        self.model = model
        self.n_total = n_total
        self._acc = zero_grads_like(model.params())

    def add_shard(self, cache: ForwardCache, w_f: float, w_s: float) -> None:
        # scale = n_shard / N：分片均值梯度按片大小折算后，求和 == 整批均值梯度。
        self.model.backward(
            cache,
            w_f,
            w_s,
            scale=cache.batch_size / self.n_total,
            grads=self._acc,
        )

    def finalize(
        self, max_norm: float, timing: AggregateTiming | None = None
    ) -> AggregateResult:
        timing = timing or AggregateTiming()
        t0 = time.perf_counter()
        # 全局范数只在此处计算一次——任何分片都没有提前裁剪过。
        norm_before = global_norm(self._acc)
        factor = min(1.0, max_norm / (norm_before + 1e-12))
        scale_grads(self._acc, factor)
        norm_after = global_norm(self._acc)
        timing.norm_clip += time.perf_counter() - t0
        return AggregateResult(
            grads=self._acc,
            norm_before=norm_before,
            norm_after=norm_after,
            clip_ratio=factor,
            timing=timing,
        )


class BufferedShardAggregator:
    """解耦写法：分任务留存未裁剪梯度，再按轮次配权合成、统一缩放。

    每路缓存两组梯度：扣件支路梯度（单位 w_f）与轨枕支路梯度（单位 w_s），
    共享主干的两部分贡献也分开留存。全部到齐后：

        G_f = Σ_m (n_m/N) ĝ_f,m          G_s = Σ_m (n_m/N) ĝ_s,m
        G   = w_f · G_f + w_s · G_s      （头参数只取对应支路）

    与整批 ``w_f·∇BCE_f + w_s·∇BCE_s`` 逐项相同，最后统一做一次全局裁剪。
    """

    name = "buffered"

    HEAD_F = ("Wf", "bf")
    HEAD_S = ("Ws", "bs")
    SHARED = ("W1", "b1", "W2", "b2")

    def __init__(self, model: TwoTaskMLP, n_total: int) -> None:
        self.model = model
        self.n_total = n_total
        self._grad_f: list[dict[str, np.ndarray]] = []
        self._grad_s: list[dict[str, np.ndarray]] = []
        self._weights: list[tuple[float, float]] = []

    def add_shard(self, cache: ForwardCache, w_f: float, w_s: float) -> None:
        scale = cache.batch_size / self.n_total
        gf = zero_grads_like(self.model.params())
        gs = zero_grads_like(self.model.params())
        # 单位配权反传两次，分别留存两条支路的未裁剪梯度。
        self.model.backward(cache, 1.0, 0.0, scale=scale, grads=gf)
        self.model.backward(cache, 0.0, 1.0, scale=scale, grads=gs)
        self._grad_f.append(gf)
        self._grad_s.append(gs)
        self._weights.append((w_f, w_s))

    def finalize(
        self, max_norm: float, timing: AggregateTiming | None = None
    ) -> AggregateResult:
        timing = timing or AggregateTiming()
        w_f, w_s = self._weights[0]
        assert all(pair == (w_f, w_s) for pair in self._weights), "同一轮配权必须一致"

        t0 = time.perf_counter()
        sum_f = zero_grads_like(self.model.params())
        sum_s = zero_grads_like(self.model.params())
        for gf, gs in zip(self._grad_f, self._grad_s):
            for name in sum_f:
                sum_f[name] += gf[name]
                sum_s[name] += gs[name]

        acc = zero_grads_like(self.model.params())
        for name in acc:
            if name in self.HEAD_F:
                acc[name] = w_f * sum_f[name]
            elif name in self.HEAD_S:
                acc[name] = w_s * sum_s[name]
            else:  # 共享主干：两路贡献按动态配权合成
                acc[name] = w_f * sum_f[name] + w_s * sum_s[name]
        timing.aggregate += time.perf_counter() - t0

        t1 = time.perf_counter()
        norm_before = global_norm(acc)
        factor = min(1.0, max_norm / (norm_before + 1e-12))
        scale_grads(acc, factor)
        norm_after = global_norm(acc)
        timing.norm_clip += time.perf_counter() - t1
        return AggregateResult(
            grads=acc,
            norm_before=norm_before,
            norm_after=norm_after,
            clip_ratio=factor,
            timing=timing,
        )

    def buffer_bytes(self) -> int:
        """当前留存的未裁剪梯度缓冲总字节数（核对内存放大用）。"""
        total = 0
        for gf, gs in zip(self._grad_f, self._grad_s):
            total += sum(a.nbytes for a in gf.values())
            total += sum(a.nbytes for a in gs.values())
        return total


# ------------------------------------------------------------ 旧程序错误写法
def local_clipped_shard_grads(
    model: TwoTaskMLP,
    cache: ForwardCache,
    w_f: float,
    w_s: float,
    max_norm: float,
) -> tuple[dict[str, np.ndarray], float, float]:
    """旧程序：单路反传后立刻按该路局部范数裁剪（错误，仅用于回归对照）。

    返回 (裁剪后梯度, 裁剪前局部范数, 裁剪比例)。各路裁剪后的梯度再平均，
    一旦高误差样本扎堆，该路方向被提前砍扁，整网更新偏离整批等效轨迹。
    """
    grads = model.backward(cache, w_f, w_s, scale=1.0, grads=None)
    norm = global_norm(grads)
    factor = min(1.0, max_norm / (norm + 1e-12))
    scale_grads(grads, factor)
    return grads, norm, factor
