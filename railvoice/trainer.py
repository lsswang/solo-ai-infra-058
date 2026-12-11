"""训练循环：整批参考轨迹、四路拆批全局裁剪、以及旧的局部裁剪对照。

三种跑法共用同一份初始权重、同一套动态配权与同一份数据顺序，
因此每一轮的梯度范数、裁剪比例与参数更新都可以逐位比对。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .aggregate import (
    AggregateTiming,
    BufferedShardAggregator,
    FusedShardAggregator,
    local_clipped_shard_grads,
)
from .data import VoiceDataset, dynamic_weights, split_dataset
from .model import (
    TwoTaskMLP,
    binary_bce,
    global_norm,
    scale_grads,
    zero_grads_like,
)

AGGREGATORS = {
    "fused": FusedShardAggregator,
    "buffered": BufferedShardAggregator,
}


@dataclass
class EpochRecord:
    epoch: int
    w_f: float
    w_s: float
    loss_f: float
    loss_s: float
    norm_before: float
    norm_after: float
    clip_ratio: float
    critical_recall_f: float
    critical_recall_s: float
    critical_mean_score: float
    timing: dict[str, float] = field(default_factory=dict)


@dataclass
class TrainResult:
    history: list[EpochRecord]
    model: TwoTaskMLP
    mode: str

    @property
    def final_params(self) -> dict[str, np.ndarray]:
        return self.model.params()


def _evaluate_critical(model: TwoTaskMLP, data: VoiceDataset) -> tuple[float, float, float]:
    """临界区段上的两路召回率与平均故障分（两路概率均值）。"""
    idx = np.where(data.critical)[0]
    pf, ps = model.predict(data.x[idx])
    rec_f = float((pf >= 0.5).mean())
    rec_s = float((ps >= 0.5).mean())
    return rec_f, rec_s, float(np.concatenate([pf, ps]).mean())


def _losses(model: TwoTaskMLP, data: VoiceDataset) -> tuple[float, float]:
    cache = model.forward(data.x, data.y_f, data.y_s)
    return binary_bce(cache.pf, data.y_f), binary_bce(cache.ps, data.y_s)


# ---------------------------------------------------------------- 整批参考
def train_full_batch(
    model: TwoTaskMLP,
    data: VoiceDataset,
    epochs: int,
    lr: float,
    max_norm: float,
    schedule: str = "oscillate",
) -> TrainResult:
    """单路整批 + 全局范数裁剪，作为对齐基准轨迹。"""
    history: list[EpochRecord] = []
    for epoch in range(epochs):
        w_f, w_s = dynamic_weights(epoch, schedule)
        timing = AggregateTiming()
        cache = model.forward(data.x, data.y_f, data.y_s)

        t0 = _now()
        grads = model.backward(cache, w_f, w_s, scale=1.0)
        timing.backward = _now() - t0

        t1 = _now()
        norm_before = global_norm(grads)
        factor = min(1.0, max_norm / (norm_before + 1e-12))
        scale_grads(grads, factor)
        norm_after = global_norm(grads)
        timing.norm_clip = _now() - t1

        t2 = _now()
        model.sgd_step(grads, lr)
        timing.update = _now() - t2

        history.append(_record(epoch, w_f, w_s, model, data,
                               norm_before, norm_after, factor, timing))
    return TrainResult(history=history, model=model, mode="full_batch")


# ------------------------------------------------ 四路拆批 + 全局裁剪（合规）
def train_sharded_global(
    model: TwoTaskMLP,
    data: VoiceDataset,
    epochs: int,
    lr: float,
    max_norm: float,
    n_shards: int = 4,
    split_mode: str = "skewed",
    aggregator: str = "fused",
    schedule: str = "oscillate",
    seed: int = 0,
) -> TrainResult:
    """四路并行反传，汇总后只做一次全局范数裁剪。"""
    agg_cls = AGGREGATORS[aggregator]
    shards = split_dataset(data, n_shards, split_mode, seed=seed)
    history: list[EpochRecord] = []

    for epoch in range(epochs):
        w_f, w_s = dynamic_weights(epoch, schedule)
        timing = AggregateTiming()
        agg = agg_cls(model, data.n)

        for shard_idx in shards:
            cache = model.forward(
                data.x[shard_idx], data.y_f[shard_idx], data.y_s[shard_idx]
            )
            t0 = _now()
            agg.add_shard(cache, w_f, w_s)
            timing.backward += _now() - t0

        result = agg.finalize(max_norm, timing)
        t2 = _now()
        model.sgd_step(result.grads, lr)
        timing.update = _now() - t2

        history.append(_record(
            epoch, w_f, w_s, model, data,
            result.norm_before, result.norm_after, result.clip_ratio, timing,
        ))
    return TrainResult(history=history, model=model, mode=f"shard_{split_mode}_{aggregator}")


# ------------------------------------------------ 四路拆批 + 局部裁剪（旧错）
def train_sharded_local(
    model: TwoTaskMLP,
    data: VoiceDataset,
    epochs: int,
    lr: float,
    max_norm: float,
    n_shards: int = 4,
    split_mode: str = "skewed",
    schedule: str = "oscillate",
    seed: int = 0,
) -> TrainResult:
    """复现旧程序：各路反传完各自局部范数裁剪，再求平均更新。"""
    shards = split_dataset(data, n_shards, split_mode, seed=seed)
    history: list[EpochRecord] = []

    for epoch in range(epochs):
        w_f, w_s = dynamic_weights(epoch, schedule)
        timing = AggregateTiming()
        acc = zero_grads_like(model.params())
        local_norms: list[float] = []
        local_ratios: list[float] = []

        for shard_idx in shards:
            cache = model.forward(
                data.x[shard_idx], data.y_f[shard_idx], data.y_s[shard_idx]
            )
            t0 = _now()
            # 旧写法：局部梯度按整批均值口径折算，但裁剪在平均之前发生。
            clipped, norm, factor = local_clipped_shard_grads(
                model, cache, w_f, w_s, max_norm
            )
            timing.backward += _now() - t0
            local_norms.append(norm)
            local_ratios.append(factor)
            shrink = cache.batch_size / data.n
            for name in acc:
                acc[name] += shrink * clipped[name]

        t1 = _now()
        norm_before = global_norm(acc)   # 已是被各路砍扁后的范数
        norm_after = norm_before
        timing.norm_clip = _now() - t1

        t2 = _now()
        model.sgd_step(acc, lr)
        timing.update = _now() - t2

        rec = _record(epoch, w_f, w_s, model, data,
                      norm_before, norm_after, float(np.mean(local_ratios)), timing)
        rec.timing["local_norms"] = list(local_norms)
        rec.timing["local_ratios"] = list(local_ratios)
        history.append(rec)
    return TrainResult(history=history, model=model, mode=f"local_{split_mode}")


# ---------------------------------------------------------------- 工具
def _now() -> float:
    import time
    return time.perf_counter()


def _record(epoch, w_f, w_s, model, data, norm_before, norm_after,
            clip_ratio, timing: AggregateTiming) -> EpochRecord:
    loss_f, loss_s = _losses(model, data)
    rec_f, rec_s, crit_score = _evaluate_critical(model, data)
    return EpochRecord(
        epoch=epoch,
        w_f=w_f,
        w_s=w_s,
        loss_f=loss_f,
        loss_s=loss_s,
        norm_before=norm_before,
        norm_after=norm_after,
        clip_ratio=clip_ratio,
        critical_recall_f=rec_f,
        critical_recall_s=rec_s,
        critical_mean_score=crit_score,
        timing=timing.as_dict(),
    )


def fresh_model(seed: int = 0, hidden: int = 384, in_dim: int = 24) -> TwoTaskMLP:
    """统一入口，保证各对照实验初始权重逐位相同。"""
    return TwoTaskMLP(in_dim=in_dim, hidden=hidden, seed=seed)
