"""GRPO (Group Relative Policy Optimization) advantage & clipped KL-regularized loss core."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from antares_lab.decision.types import PolicyUpdateMetrics, TrajectoryBatch


@dataclass(frozen=True)
class GRPOConfig:
    """Hyperparameters for Group Relative Policy Optimization (GRPO).

    Supports both symmetric PPO/GRPO clipping (``clip_eps_low == clip_eps_high``)
    and asymmetric Clip-Higher clipping (DAPO-style), plus optional std-free
    advantage scaling (Dr. GRPO ablation) via ``normalize_std=False``.
    """

    clip_eps_low: float = 0.2
    clip_eps_high: float = 0.2
    kl_coef: float = 0.04
    advantage_eps: float = 1e-6
    normalize_std: bool = True
    zero_std_tolerance: float = 1e-8
    max_log_ratio: float = 20.0
    max_grad_norm: float | None = 1.0

    def __post_init__(self) -> None:
        if self.clip_eps_low <= 0.0 or self.clip_eps_high <= 0.0:
            raise ValueError(
                f"clip_eps_low ({self.clip_eps_low}) and clip_eps_high ({self.clip_eps_high}) "
                "must be strictly positive."
            )
        if self.kl_coef < 0.0:
            raise ValueError(f"kl_coef must be >= 0, got {self.kl_coef}.")
        if self.advantage_eps <= 0.0:
            raise ValueError(f"advantage_eps must be > 0, got {self.advantage_eps}.")
        if self.zero_std_tolerance < 0.0:
            raise ValueError(f"zero_std_tolerance must be >= 0, got {self.zero_std_tolerance}.")
        if self.max_log_ratio <= 0.0:
            raise ValueError(f"max_log_ratio must be > 0, got {self.max_log_ratio}.")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0 or None, got {self.max_grad_norm}.")


def compute_group_relative_advantages(
    rewards: torch.Tensor,
    *,
    eps: float = 1e-6,
    normalize_std: bool = True,
    zero_std_tolerance: float = 1e-8,
) -> torch.Tensor:
    """Compute critic-free group-relative advantages within each prompt group.

    For a prompt group ``r = (r_1, ..., r_G)``:
      - ``A_i = (r_i - mean(r)) / (std(r) + eps)`` when ``normalize_std=True``
      - ``A_i = r_i - mean(r)`` when ``normalize_std=False``
      - If a group has degenerate reward variance (``std(r) <= zero_std_tolerance``,
        e.g., all completions solved or all failed), advantages are cleanly zeroed
        to avoid amplifying numerical noise.

    Accepts shape ``(G,)`` or ``(B, G)`` and returns the same shape in float32/input dtype.
    """
    if rewards.ndim not in (1, 2):
        raise ValueError(f"rewards must be 1D (G,) or 2D (B, G), got {tuple(rewards.shape)}.")
    if rewards.shape[-1] < 1:
        raise ValueError(f"Group size G must be >= 1, got {tuple(rewards.shape)}.")

    orig_dtype = rewards.dtype
    squeeze = rewards.ndim == 1
    r = rewards.float().unsqueeze(0) if squeeze else rewards.float()

    mean = r.mean(dim=-1, keepdim=True)
    centered = r - mean

    if not normalize_std:
        adv = centered
    else:
        # Population std (unbiased=False) guarantees exact zero-mean / unit-std even for G=2
        std = centered.pow(2).mean(dim=-1, keepdim=True).sqrt()
        degenerate = std <= zero_std_tolerance
        scaled = centered / (std + eps)
        adv = torch.where(degenerate, torch.zeros_like(scaled), scaled)

    if squeeze:
        adv = adv.squeeze(0)
    return adv.to(dtype=orig_dtype if orig_dtype.is_floating_point else torch.float32)


def compute_kl_k3_penalty(
    new_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    *,
    max_log_ratio: float = 20.0,
) -> torch.Tensor:
    """Unbiased non-negative Schulman k3 / DeepSeek-R1 GRPO KL estimator per token.

    ``D_KL(pi_theta || pi_ref) ≈ exp(log_pi_ref - log_pi_theta) - (log_pi_ref - log_pi_theta) - 1``
    Always >= 0, equals 0 iff ``new_log_probs == ref_log_probs``.
    """
    log_ratio = (ref_log_probs - new_log_probs).clamp(-max_log_ratio, max_log_ratio)
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_clipped_surrogate_loss(
    batch: TrajectoryBatch,
    config: GRPOConfig | None = None,
) -> tuple[torch.Tensor, PolicyUpdateMetrics]:
    """Compute token-masked GRPO clipped surrogate objective + k3 KL regularization."""
    cfg = config if config is not None else GRPOConfig()
    rewards, old_lp, new_lp, ref_lp, mask = batch.normalized_3d()

    advantages = compute_group_relative_advantages(
        rewards,
        eps=cfg.advantage_eps,
        normalize_std=cfg.normalize_std,
        zero_std_tolerance=cfg.zero_std_tolerance,
    ).detach()  # (B, G)
    adv_expanded = advantages.unsqueeze(-1).to(dtype=new_lp.dtype)  # (B, G, 1)

    log_ratio = (new_lp - old_lp.detach()).clamp(-cfg.max_log_ratio, cfg.max_log_ratio)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - cfg.clip_eps_low, 1.0 + cfg.clip_eps_high)

    surr1 = ratio * adv_expanded
    surr2 = clipped_ratio * adv_expanded
    token_policy_loss = -torch.minimum(surr1, surr2)

    valid_tokens = mask.sum()
    if float(valid_tokens.item()) <= 0.0:
        zero_loss = new_lp.sum() * 0.0
        metrics = PolicyUpdateMetrics(
            loss=0.0,
            policy_loss=0.0,
            kl_divergence=0.0,
            clip_fraction=0.0,
            mean_advantage=float(advantages.mean().item()),
            std_advantage=float(advantages.std(unbiased=False).item()),
            mean_reward=float(rewards.float().mean().item()),
            mean_ratio=1.0,
        )
        return zero_loss, metrics

    denom = valid_tokens.clamp_min(1.0)
    policy_loss = (token_policy_loss * mask).sum() / denom

    if ref_lp is not None and cfg.kl_coef > 0.0:
        token_kl = compute_kl_k3_penalty(
            new_lp,
            ref_lp.detach(),
            max_log_ratio=cfg.max_log_ratio,
        )
        kl_div = (token_kl * mask).sum() / denom
    else:
        kl_div = new_lp.new_zeros(())

    total_loss = policy_loss + cfg.kl_coef * kl_div

    with torch.no_grad():
        was_clipped = ((ratio > 1.0 + cfg.clip_eps_high) & (adv_expanded > 0)) | (
            (ratio < 1.0 - cfg.clip_eps_low) & (adv_expanded < 0)
        )
        clip_fraction = float((was_clipped.to(mask.dtype) * mask).sum().item() / denom.item())
        mean_ratio = float((ratio * mask).sum().item() / denom.item())

    metrics = PolicyUpdateMetrics(
        loss=float(total_loss.detach().item()),
        policy_loss=float(policy_loss.detach().item()),
        kl_divergence=float(kl_div.detach().item()),
        clip_fraction=clip_fraction,
        mean_advantage=float(advantages.mean().item()),
        std_advantage=float(advantages.std(unbiased=False).item()),
        mean_reward=float(rewards.float().mean().item()),
        mean_ratio=mean_ratio,
    )
    return total_loss, metrics


class GRPOOptimizer:
    """Reusable GRPO policy optimizer satisfying the ``PolicyOptimizer`` protocol."""

    def __init__(self, config: GRPOConfig | None = None) -> None:
        self.config = config if config is not None else GRPOConfig()

    def compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        return compute_group_relative_advantages(
            rewards,
            eps=self.config.advantage_eps,
            normalize_std=self.config.normalize_std,
            zero_std_tolerance=self.config.zero_std_tolerance,
        )

    def compute_loss(self, batch: TrajectoryBatch) -> tuple[torch.Tensor, PolicyUpdateMetrics]:
        return grpo_clipped_surrogate_loss(batch, self.config)

    def step(
        self,
        batch: TrajectoryBatch,
        optimizer: torch.optim.Optimizer,
        parameters: list[torch.nn.Parameter] | None = None,
    ) -> PolicyUpdateMetrics:
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.compute_loss(batch)
        loss.backward()
        if self.config.max_grad_norm is not None:
            params = (
                parameters
                if parameters is not None
                else [p for group in optimizer.param_groups for p in group["params"]]
            )
            if params:
                torch.nn.utils.clip_grad_norm_(params, self.config.max_grad_norm)
        optimizer.step()
        return metrics
