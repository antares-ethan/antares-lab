"""Antares Lab — Open-Source Model Optimization Research Lab."""

from antares_lab.core import (
    BenchmarkRecord,
    BenchmarkReport,
    DeviceInfo,
    LatencyStats,
    collect_device_info,
    profile_callable,
    resolve_device,
    seed_everything,
)
from antares_lab.decision import (
    GRPOConfig,
    GRPOOptimizer,
    PolicyOptimizer,
    PolicyUpdateMetrics,
    TrajectoryBatch,
    compute_group_relative_advantages,
    grpo_clipped_surrogate_loss,
)
from antares_lab.generative import (
    AttentionSaliencyPruner,
    BaseVisionTokenPruner,
    DivMergePruner,
    HuggingFaceVisionPrunerHook,
    NormSaliencyPruner,
    PruningOutput,
    TokenBudget,
    UniformStridePruner,
    build_pruner,
)

__version__ = "0.1.0"

__all__ = [
    "AttentionSaliencyPruner",
    "BaseVisionTokenPruner",
    "BenchmarkRecord",
    "BenchmarkReport",
    "DeviceInfo",
    "DivMergePruner",
    "GRPOConfig",
    "GRPOOptimizer",
    "HuggingFaceVisionPrunerHook",
    "LatencyStats",
    "NormSaliencyPruner",
    "PolicyOptimizer",
    "PolicyUpdateMetrics",
    "PruningOutput",
    "TokenBudget",
    "TrajectoryBatch",
    "UniformStridePruner",
    "__version__",
    "build_pruner",
    "collect_device_info",
    "compute_group_relative_advantages",
    "grpo_clipped_surrogate_loss",
    "profile_callable",
    "resolve_device",
    "seed_everything",
]
