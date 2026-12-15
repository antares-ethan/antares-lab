"""Decision & RL Policy Optimization track (Module 2 foundation)."""

from antares_lab.decision.grpo import (
    GRPOConfig,
    GRPOOptimizer,
    compute_group_relative_advantages,
    compute_kl_k3_penalty,
    grpo_clipped_surrogate_loss,
)
from antares_lab.decision.types import PolicyOptimizer, PolicyUpdateMetrics, TrajectoryBatch

__all__ = [
    "GRPOConfig",
    "GRPOOptimizer",
    "PolicyOptimizer",
    "PolicyUpdateMetrics",
    "TrajectoryBatch",
    "compute_group_relative_advantages",
    "compute_kl_k3_penalty",
    "grpo_clipped_surrogate_loss",
]
