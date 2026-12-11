"""轨道扣件声纹多任务全局范数裁剪训练套件 + 夜间天窗检修台。"""

from .aggregate import (
    AggregateResult,
    AggregateTiming,
    BufferedShardAggregator,
    FusedShardAggregator,
    local_clipped_shard_grads,
)
from .data import (
    VoiceDataset,
    dynamic_weights,
    make_dataset,
    split_dataset,
)
from .dispatch import (
    MaintenanceConsole,
    OrderEvent,
    StaleConsumptionError,
    UnknownSectionError,
    WorkOrder,
)
from .model import TwoTaskMLP, global_norm, grad_diff
from .trainer import (
    EpochRecord,
    TrainResult,
    fresh_model,
    train_full_batch,
    train_sharded_global,
    train_sharded_local,
)

__all__ = [
    "AggregateResult",
    "AggregateTiming",
    "BufferedShardAggregator",
    "FusedShardAggregator",
    "local_clipped_shard_grads",
    "VoiceDataset",
    "dynamic_weights",
    "make_dataset",
    "split_dataset",
    "MaintenanceConsole",
    "OrderEvent",
    "StaleConsumptionError",
    "UnknownSectionError",
    "WorkOrder",
    "TwoTaskMLP",
    "global_norm",
    "grad_diff",
    "EpochRecord",
    "TrainResult",
    "fresh_model",
    "train_full_batch",
    "train_sharded_global",
    "train_sharded_local",
]
