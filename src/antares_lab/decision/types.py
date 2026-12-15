"""Typed contracts for Decision / RL Policy Optimization (Module 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch


@dataclass(frozen=True)
class TrajectoryBatch:
    """Group-structured rollout batch for policy gradient / GRPO updates.

    Shapes support either batched groups ``(B, G, T)`` with rewards ``(B, G)`` or
    a single prompt group ``(G, T)`` with rewards ``(G,)``, where:
      - ``B`` = number of prompts in the batch
      - ``G`` = group size (number of sampled completions per prompt)
      - ``T`` = response sequence length

    Attributes:
        rewards: Scalar outcome or verifier rewards per rollout, shape ``(B, G)`` or ``(G,)``.
        old_log_probs: Log-probabilities under the rollout behavior policy, ``(B, G, T)`` or ``(G, T)``.
        new_log_probs: Log-probabilities under the current trainable policy, ``(B, G, T)`` or ``(G, T)``.
        ref_log_probs: Optional reference policy log-probabilities for KL regularization.
        response_mask: Optional binary mask (``1.0`` for valid response tokens, ``0.0`` for
            prompt/padding tokens), same shape as ``new_log_probs``.
    """

    rewards: torch.Tensor
    old_log_probs: torch.Tensor
    new_log_probs: torch.Tensor
    ref_log_probs: torch.Tensor | None = None
    response_mask: torch.Tensor | None = None

    def normalized_3d(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        """Validate and canonicalize tensors to 3D ``(B, G, T)`` and rewards ``(B, G)``."""
        if self.new_log_probs.shape != self.old_log_probs.shape:
            raise ValueError(
                f"new_log_probs shape {tuple(self.new_log_probs.shape)} must match "
                f"old_log_probs shape {tuple(self.old_log_probs.shape)}."
            )
        if self.new_log_probs.ndim == 2:
            if self.rewards.ndim != 1 or self.rewards.shape[0] != self.new_log_probs.shape[0]:
                raise ValueError(
                    f"For 2D log_probs {tuple(self.new_log_probs.shape)}, rewards must have "
                    f"shape (G,), got {tuple(self.rewards.shape)}."
                )
            rewards = self.rewards.unsqueeze(0)
            old_lp = self.old_log_probs.unsqueeze(0)
            new_lp = self.new_log_probs.unsqueeze(0)
            ref_lp = self.ref_log_probs.unsqueeze(0) if self.ref_log_probs is not None else None
            mask = self.response_mask.unsqueeze(0) if self.response_mask is not None else None
        elif self.new_log_probs.ndim == 3:
            if self.rewards.shape != self.new_log_probs.shape[:2]:
                raise ValueError(
                    f"For 3D log_probs {tuple(self.new_log_probs.shape)}, rewards must have "
                    f"shape (B, G)={tuple(self.new_log_probs.shape[:2])}, "
                    f"got {tuple(self.rewards.shape)}."
                )
            rewards = self.rewards
            old_lp = self.old_log_probs
            new_lp = self.new_log_probs
            ref_lp = self.ref_log_probs
            mask = self.response_mask
        else:
            raise ValueError(
                f"log_probs must be 2D (G, T) or 3D (B, G, T), got {tuple(self.new_log_probs.shape)}."
            )

        if ref_lp is not None and ref_lp.shape != new_lp.shape:
            raise ValueError(
                f"ref_log_probs shape {tuple(ref_lp.shape)} must match log_probs {tuple(new_lp.shape)}."
            )
        if mask is None:
            mask = torch.ones_like(new_lp, dtype=new_lp.dtype)
        else:
            if mask.shape != new_lp.shape:
                raise ValueError(
                    f"response_mask shape {tuple(mask.shape)} must match log_probs {tuple(new_lp.shape)}."
                )
            mask = mask.to(device=new_lp.device, dtype=new_lp.dtype)

        return (
            rewards.to(device=new_lp.device),
            old_lp.to(device=new_lp.device),
            new_lp,
            ref_lp.to(device=new_lp.device) if ref_lp is not None else None,
            mask,
        )


@dataclass(frozen=True)
class PolicyUpdateMetrics:
    """Scalar diagnostics returned alongside a policy optimization objective."""

    loss: float
    policy_loss: float
    kl_divergence: float
    clip_fraction: float
    mean_advantage: float
    std_advantage: float
    mean_reward: float
    mean_ratio: float


@runtime_checkable
class PolicyOptimizer(Protocol):
    """Protocol shared by decision-track RL policy optimizers (GRPO, DAPO, etc.)."""

    def compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        """Compute advantage estimates from rollout rewards."""

    def compute_loss(self, batch: TrajectoryBatch) -> tuple[torch.Tensor, PolicyUpdateMetrics]:
        """Compute differentiable scalar loss and diagnostic metrics for ``batch``."""

    def step(
        self,
        batch: TrajectoryBatch,
        optimizer: torch.optim.Optimizer,
        parameters: list[torch.nn.Parameter] | None = None,
    ) -> PolicyUpdateMetrics:
        """Execute one gradient update step and return scalar metrics."""
