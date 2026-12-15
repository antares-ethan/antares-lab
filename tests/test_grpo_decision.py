"""Deterministic tests for Module 2 (Decision / RL Policy Optimization — GRPO core)."""

from __future__ import annotations

import torch
import torch.nn as nn

from antares_lab.core import seed_everything
from antares_lab.decision import (
    GRPOConfig,
    GRPOOptimizer,
    PolicyOptimizer,
    TrajectoryBatch,
    compute_group_relative_advantages,
    compute_kl_k3_penalty,
    grpo_clipped_surrogate_loss,
)


def test_grpo_protocol_conformance() -> None:
    opt = GRPOOptimizer(GRPOConfig(clip_eps_low=0.2, clip_eps_high=0.28, kl_coef=0.04))
    assert isinstance(opt, PolicyOptimizer)


def test_group_relative_advantages_zero_mean_and_unit_std() -> None:
    rewards_2d = torch.tensor([[0.0, 0.25, 0.75, 1.0], [-2.0, 1.0, 4.0, 5.0]], dtype=torch.float32)
    adv = compute_group_relative_advantages(rewards_2d)

    assert adv.shape == (2, 4)
    assert torch.allclose(adv.mean(dim=-1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(adv.std(dim=-1, unbiased=False), torch.ones(2), atol=1e-4)

    # 1D single-group convenience shape
    adv_1d = compute_group_relative_advantages(rewards_2d[0])
    assert adv_1d.shape == (4,)
    assert torch.allclose(adv_1d, adv[0], atol=1e-6)


def test_group_relative_advantages_degenerate_zero_std_group() -> None:
    """Groups where all rollouts receive identical reward must yield exact 0.0 (no NaN/Inf)."""
    rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    adv = compute_group_relative_advantages(rewards)

    assert torch.isfinite(adv).all()
    assert torch.equal(adv[0], torch.zeros(4))
    assert torch.equal(adv[1], torch.zeros(4))
    assert torch.allclose(adv[2].std(unbiased=False), torch.tensor(1.0), atol=1e-4)


def test_group_relative_advantages_dr_grpo_std_free_mode() -> None:
    rewards = torch.tensor([1.0, 3.0, 5.0, 7.0])
    adv = compute_group_relative_advantages(rewards, normalize_std=False)
    assert torch.allclose(adv, torch.tensor([-3.0, -1.0, 1.0, 3.0]))


def test_kl_k3_penalty_non_negative_and_stable() -> None:
    same = torch.tensor([-1.5, -0.2, -3.1])
    assert torch.allclose(compute_kl_k3_penalty(same, same), torch.zeros_like(same), atol=1e-7)

    # Non-negative for both positive and negative shifts
    new_lp = torch.tensor([-2.0, -0.5, -10.0, -0.1])
    ref_lp = torch.tensor([-1.0, -3.5, -0.2, -50.0])
    kl = compute_kl_k3_penalty(new_lp, ref_lp)
    assert torch.isfinite(kl).all()
    assert (kl >= -1e-6).all()


def test_grpo_loss_masking_clipping_and_gradient_flow() -> None:
    seed_everything(21)
    rewards = torch.tensor([[0.0, 0.3, 0.8, 1.0]])  # (1, 4)
    old_lp = torch.randn((1, 4, 6)) - 2.0
    ref_lp = old_lp - 0.05
    # Create a large shift so PPO/GRPO clipping activates
    new_lp = (old_lp + 0.6).detach().requires_grad_(True)
    mask = torch.tensor([[[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]] * 4])

    batch = TrajectoryBatch(
        rewards=rewards,
        old_log_probs=old_lp,
        new_log_probs=new_lp,
        ref_log_probs=ref_lp,
        response_mask=mask,
    )
    loss, metrics = grpo_clipped_surrogate_loss(
        batch, GRPOConfig(clip_eps_low=0.2, clip_eps_high=0.2)
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert metrics.clip_fraction > 0.0
    assert metrics.kl_divergence > 0.0
    assert new_lp.grad is not None
    # Masked-out padding positions MUST receive exact zero gradient
    assert torch.equal(new_lp.grad[:, :, 3:], torch.zeros((1, 4, 3)))
    assert new_lp.grad[:, :, :3].abs().sum() > 0.0


def test_grpo_empty_mask_edge_case() -> None:
    rewards = torch.tensor([0.0, 1.0])
    old_lp = torch.zeros((2, 4))
    new_lp = torch.zeros((2, 4), requires_grad=True)
    empty_mask = torch.zeros((2, 4))
    batch = TrajectoryBatch(
        rewards=rewards,
        old_log_probs=old_lp,
        new_log_probs=new_lp,
        response_mask=empty_mask,
    )
    loss, metrics = grpo_clipped_surrogate_loss(batch)
    loss.backward()
    assert float(loss.item()) == 0.0
    assert metrics.loss == 0.0
    assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all()


def test_grpo_optimizer_step_improves_high_reward_log_prob() -> None:
    """End-to-end training smoke test: GRPO step pushes policy toward high-reward rollouts."""
    seed_everything(42)
    policy = nn.Linear(8, 4)
    torch_opt = torch.optim.Adam(policy.parameters(), lr=0.1)
    grpo = GRPOOptimizer(GRPOConfig(clip_eps_low=0.2, clip_eps_high=0.2, kl_coef=0.01))

    states = torch.randn((4, 5, 8))  # Group G=4, T=5 tokens
    actions = torch.tensor([[0, 1, 2, 3, 0], [1, 1, 1, 1, 1], [2, 2, 2, 2, 2], [3, 3, 3, 3, 3]])
    rewards = torch.tensor([0.0, 0.2, 0.4, 1.0])  # Action 3 rollout has highest reward

    with torch.no_grad():
        old_logits = policy(states)
        old_lp = torch.log_softmax(old_logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        ref_lp = old_lp.clone()

    for _ in range(8):
        logits = policy(states)
        new_lp = torch.log_softmax(logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        batch = TrajectoryBatch(
            rewards=rewards,
            old_log_probs=old_lp,
            new_log_probs=new_lp,
            ref_log_probs=ref_lp,
        )
        grpo.step(batch, torch_opt)

    with torch.no_grad():
        final_lp = (
            torch.log_softmax(policy(states), dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        )
    # Highest-reward rollout (index 3) log-prob must increase while lowest (index 0) decreases
    assert float(final_lp[3].mean()) > float(old_lp[3].mean())
    assert float(final_lp[0].mean()) < float(old_lp[0].mean())
