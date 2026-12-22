"""Comprehensive TDD tests for Test-Time Compute Scaling & PRM Verifier primitives."""

from __future__ import annotations

import math
import random

import pytest
import torch

from antares_lab.core import is_mps_available, seed_everything
from antares_lab.decision.test_time_scaling import (
    CandidateTrajectory,
    ProblemRollouts,
    ProcessRewardScorer,
    ReasoningStep,
    aggregate_step_rewards,
    aggregate_step_rewards_tensor,
    allocate_compute_optimal_budget,
    best_of_n,
    compute_pass_at_k,
    evaluate_tts_scaling_curve,
    majority_vote,
    prm_beam_select,
    score_candidate,
    weighted_majority_vote,
)


def test_candidate_and_problem_validation() -> None:
    """Dataclasses enforce valid scores, non-empty answers, and difficulty bounds."""
    c = CandidateTrajectory(
        trajectory_id=0,
        answer="42",
        steps=(ReasoningStep("s1", step_score=0.9), ReasoningStep("s2", step_score=0.8)),
        num_tokens=120,
    )
    assert c.resolved_step_scores == (0.9, 0.8)

    with pytest.raises(ValueError, match="non-empty"):
        CandidateTrajectory(trajectory_id=0, answer="   ")
    with pytest.raises(ValueError, match="step_score"):
        CandidateTrajectory(trajectory_id=0, answer="1", step_scores=(1.2,))
    with pytest.raises(ValueError, match="outcome_score"):
        CandidateTrajectory(trajectory_id=0, answer="1", outcome_score=-0.1)
    with pytest.raises(ValueError, match="at least 1 candidate"):
        ProblemRollouts(problem_id="p0", ground_truth="42", candidates=())
    with pytest.raises(ValueError, match="difficulty"):
        ProblemRollouts(problem_id="p0", ground_truth="42", candidates=(c,), difficulty=1.5)


def test_prm_step_aggregation_modes_and_masking() -> None:
    """All five PRM aggregation rules respect variable-length masks and ordering invariants."""
    step_probs = torch.tensor(
        [
            [0.95, 0.90, 0.20, 0.00],  # 3 valid steps (last col is pad), weak link = 0.20
            [0.80, 0.85, 0.90, 0.95],  # 4 valid steps, all strong
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, True, True],
        ]
    )

    s_min = aggregate_step_rewards_tensor(step_probs, step_mask=mask, mode="min")
    s_prod = aggregate_step_rewards_tensor(step_probs, step_mask=mask, mode="prod")
    s_mean = aggregate_step_rewards_tensor(step_probs, step_mask=mask, mode="mean")
    s_last = aggregate_step_rewards_tensor(step_probs, step_mask=mask, mode="last")
    s_lme = aggregate_step_rewards_tensor(
        step_probs, step_mask=mask, mode="log_mean_exp", temperature=0.2
    )

    assert s_min.tolist() == pytest.approx([0.20, 0.80], abs=1e-6)
    assert s_prod.tolist() == pytest.approx(
        [0.95 * 0.90 * 0.20, 0.80 * 0.85 * 0.90 * 0.95], abs=1e-5
    )
    assert s_mean.tolist() == pytest.approx([(0.95 + 0.90 + 0.20) / 3.0, 0.875], abs=1e-6)
    assert s_last.tolist() == pytest.approx([0.20, 0.95], abs=1e-6)

    # Soft-min lies strictly between min and mean for non-constant step sequences.
    assert float(s_min[0]) <= float(s_lme[0]) <= float(s_mean[0])
    assert float(s_min[1]) <= float(s_lme[1]) <= float(s_mean[1])

    # Temperature limits of log_mean_exp: tau -> 0+ approaches min, tau -> inf approaches mean.
    lme_sharp = aggregate_step_rewards([0.95, 0.90, 0.20], mode="log_mean_exp", temperature=0.01)
    lme_flat = aggregate_step_rewards([0.95, 0.90, 0.20], mode="log_mean_exp", temperature=100.0)
    assert lme_sharp == pytest.approx(0.20, abs=0.02)
    assert lme_flat == pytest.approx((0.95 + 0.90 + 0.20) / 3.0, abs=0.01)

    with pytest.raises(ValueError, match="Unsupported aggregation mode"):
        aggregate_step_rewards([0.5, 0.5], mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one valid step"):
        aggregate_step_rewards_tensor(
            step_probs[:1], step_mask=torch.zeros((1, 4), dtype=torch.bool), mode="min"
        )


def test_weighted_majority_beats_both_majority_and_best_of_n_on_canonical_cases() -> None:
    """Verify why Weighted Majority dominates naive Majority and single-shot Best-of-N."""
    # Case A: Majority wrong (3 noisy wrong paths) vs 2 high-PRM right paths.
    # Majority picks "wrong" (3 vs 2); Weighted Majority picks "right" (1.82 vs 0.45).
    cands_a = [
        CandidateTrajectory(0, "wrong", step_scores=(0.9, 0.15), num_tokens=100),
        CandidateTrajectory(1, "wrong", step_scores=(0.8, 0.10), num_tokens=100),
        CandidateTrajectory(2, "wrong", step_scores=(0.7, 0.20), num_tokens=100),
        CandidateTrajectory(3, "right", step_scores=(0.92, 0.91), num_tokens=110),
        CandidateTrajectory(4, "right", step_scores=(0.95, 0.91), num_tokens=105),
    ]
    dec_maj_a = majority_vote(cands_a)
    dec_wm_a = weighted_majority_vote(cands_a, aggregation="min")
    assert dec_maj_a.selected_answer == "wrong"
    assert dec_wm_a.selected_answer == "right"
    assert dec_wm_a.confidence > 0.75
    assert dec_wm_a.total_tokens == 515

    # Case B: Single overconfident false-positive path (0.94) fools Best-of-N,
    # whereas 3 solid consistent paths (0.78, 0.80, 0.76 -> sum 2.34) carry Weighted Majority.
    cands_b = [
        CandidateTrajectory(0, "spurious", step_scores=(0.94, 0.94), num_tokens=90),
        CandidateTrajectory(1, "true_ans", step_scores=(0.85, 0.78), num_tokens=100),
        CandidateTrajectory(2, "true_ans", step_scores=(0.82, 0.80), num_tokens=100),
        CandidateTrajectory(3, "true_ans", step_scores=(0.88, 0.76), num_tokens=100),
    ]
    dec_bon_b = best_of_n(cands_b, aggregation="min")
    dec_wm_b = weighted_majority_vote(cands_b, aggregation="min")
    dec_wm_soft = weighted_majority_vote(
        cands_b, aggregation="min", use_softmax_weights=True, softmax_temperature=0.2
    )
    assert dec_bon_b.selected_answer == "spurious"
    assert dec_wm_b.selected_answer == "true_ans"
    assert dec_wm_soft.selected_answer == "true_ans"

    # Outcome-score fallback when step_scores are absent.
    orm_only = CandidateTrajectory(7, "42", outcome_score=0.88)
    assert score_candidate(orm_only, aggregation="min") == pytest.approx(0.88)
    with pytest.raises(ValueError, match="neither step_scores nor outcome_score"):
        score_candidate(CandidateTrajectory(8, "42"))


def test_prm_beam_select_ordering_and_diversity_penalty() -> None:
    """PRM beam selection ranks by verifier score and optionally enforces hypothesis diversity."""
    cands = [
        CandidateTrajectory(0, "A", step_scores=(0.95, 0.92)),
        CandidateTrajectory(1, "A", step_scores=(0.91, 0.90)),
        CandidateTrajectory(2, "B", step_scores=(0.85, 0.84)),
        CandidateTrajectory(3, "C", step_scores=(0.60, 0.55)),
    ]

    top2_plain = prm_beam_select(cands, beam_width=2, aggregation="min", diversity_penalty=0.0)
    assert [c.trajectory_id for c in top2_plain] == [0, 1]

    # With diversity_penalty=0.5, the second "A" is discounted to 0.90 * 0.5 = 0.45 < B (0.84).
    top2_diverse = prm_beam_select(cands, beam_width=2, aggregation="min", diversity_penalty=0.5)
    assert [c.trajectory_id for c in top2_diverse] == [0, 2]
    assert {c.answer for c in top2_diverse} == {"A", "B"}


def test_compute_optimal_budget_allocation_conservation_and_monotonicity() -> None:
    """Compute-optimal allocator conserves total budget, respects caps, and favors hard prompts."""
    difficulties = [0.05, 0.25, 0.50, 0.80, 0.98]
    budgets = allocate_compute_optimal_budget(
        difficulties,
        total_budget=40,
        min_budget=2,
        max_budget=16,
        gamma=1.5,
    )
    assert sum(budgets) == 40
    assert all(2 <= b <= 16 for b in budgets)
    assert budgets == sorted(budgets), f"Expected monotonic budgets, got {budgets}"
    assert budgets[-1] > budgets[0]

    # Exact saturation at max_budget must still conserve sum cleanly.
    sat = allocate_compute_optimal_budget(
        [0.0, 0.1, 1.0], total_budget=20, min_budget=1, max_budget=8
    )
    assert sum(sat) == 20
    assert max(sat) <= 8
    assert sat[2] == 8

    with pytest.raises(ValueError, match="smaller than"):
        allocate_compute_optimal_budget([0.5, 0.5], total_budget=3, min_budget=2)
    with pytest.raises(ValueError, match="exceeds"):
        allocate_compute_optimal_budget([0.5, 0.5], total_budget=10, min_budget=1, max_budget=4)


def test_compute_pass_at_k_exact_identities() -> None:
    """Exact combinatorial pass@k satisfies boundary and analytical identities without overflow."""
    assert compute_pass_at_k(10, 0, 1) == pytest.approx(0.0)
    assert compute_pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert compute_pass_at_k(10, 10, 1) == pytest.approx(1.0)
    assert compute_pass_at_k(10, 4, 7) == pytest.approx(1.0)
    # n=5, c=2, k=2 -> 1 - C(3,2)/C(5,2) = 1 - 3/10 = 0.7
    assert compute_pass_at_k(5, 2, 2) == pytest.approx(0.7)
    # Large n must not overflow float combinatorics.
    p_large = compute_pass_at_k(1000, 10, 50)
    assert 0.0 < p_large < 1.0
    assert math.isfinite(p_large)


def test_process_reward_scorer_training_and_device_parity() -> None:
    """ProcessRewardScorer trains via masked BCE, separates good/bad steps, and matches on MPS."""
    seed_everything(2026)
    hidden_dim = 32
    prm = ProcessRewardScorer(hidden_dim=hidden_dim, mlp_dim=48, dropout=0.0)

    # Construct separable step embeddings: positive steps centered at +v, corrupted at -v.
    direction = torch.randn(hidden_dim)
    direction = direction / direction.norm()

    bsz, max_steps = 32, 5
    labels = torch.randint(0, 2, (bsz, max_steps)).float()
    mask = torch.ones((bsz, max_steps), dtype=torch.bool)
    mask[:, -1] = torch.arange(bsz) % 2 == 0  # variable sequence lengths
    signs = (2.0 * labels - 1.0).unsqueeze(-1)
    hidden = signs * direction[None, None, :] * 1.5 + 0.35 * torch.randn(bsz, max_steps, hidden_dim)

    opt = torch.optim.AdamW(prm.parameters(), lr=5e-3)
    initial_loss = 0.0
    final_loss = 0.0
    for step in range(40):
        opt.zero_grad()
        logits, _ = prm(hidden, step_mask=mask)
        loss = prm.compute_prm_loss(logits, labels, step_mask=mask, label_smoothing=0.02)
        if step == 0:
            initial_loss = float(loss.item())
        loss.backward()
        opt.step()
        final_loss = float(loss.item())

    assert final_loss < initial_loss * 0.25

    prm.eval()
    with torch.inference_mode():
        traj_scores, step_probs = prm.score_trajectories(hidden, step_mask=mask, aggregation="min")
        assert traj_scores.shape == (bsz,)
        assert step_probs.shape == (bsz, max_steps)
        # Masked-out padding steps must be zeroed in step_probs.
        assert float(step_probs[~mask].abs().max().item()) == 0.0
        pos_mean = float(step_probs[mask & (labels == 1.0)].mean().item())
        neg_mean = float(step_probs[mask & (labels == 0.0)].mean().item())
        assert pos_mean > 0.85
        assert neg_mean < 0.15

        if is_mps_available():
            mps_dev = torch.device("mps")
            prm_mps = ProcessRewardScorer(hidden_dim=hidden_dim, mlp_dim=48, dropout=0.0).eval()
            prm_mps.load_state_dict(prm.state_dict())
            prm_mps.to(mps_dev)
            t_mps, p_mps = prm_mps.score_trajectories(
                hidden.to(mps_dev), step_mask=mask.to(mps_dev), aggregation="min"
            )
            assert torch.allclose(traj_scores, t_mps.cpu(), atol=1e-5, rtol=1e-4)
            assert torch.allclose(step_probs, p_mps.cpu(), atol=1e-5, rtol=1e-4)


def test_evaluate_tts_scaling_curve_reproducibility_and_monotonic_gains() -> None:
    """Scaling evaluator is deterministic and shows weighted majority outperforming majority."""
    rng = random.Random(1234)
    problems: list[ProblemRollouts] = []

    for pid in range(25):
        gt = f"ans_{pid}"
        wrong_pool = [f"wrong_{pid}_a", f"wrong_{pid}_b", f"wrong_{pid}_c"]
        cands: list[CandidateTrajectory] = []
        for cid in range(16):
            # 30% correct paths with calibrated PRM scores; 70% wrong paths with a weak step.
            is_correct = rng.random() < 0.32
            if is_correct:
                ans = gt
                steps = tuple(round(rng.uniform(0.75, 0.97), 3) for _ in range(4))
            else:
                ans = wrong_pool[0] if rng.random() < 0.65 else rng.choice(wrong_pool[1:])
                bad_step = round(rng.uniform(0.08, 0.45), 3)
                good_steps = [round(rng.uniform(0.65, 0.92), 3) for _ in range(3)]
                # Occasional false-positive verifier spike (10%) to test BoN vs Weighted Majority.
                if rng.random() < 0.10:
                    bad_step = round(rng.uniform(0.85, 0.98), 3)
                steps = tuple([*good_steps, bad_step])
            cands.append(
                CandidateTrajectory(
                    trajectory_id=cid,
                    answer=ans,
                    step_scores=steps,
                    num_tokens=rng.randint(80, 160),
                )
            )
        problems.append(
            ProblemRollouts(
                problem_id=f"prob_{pid}",
                ground_truth=gt,
                candidates=tuple(cands),
                difficulty=0.6,
            )
        )

    curve_1 = evaluate_tts_scaling_curve(
        problems, budgets=(1, 4, 8, 16), aggregation="min", num_trials=24, seed=7
    )
    curve_2 = evaluate_tts_scaling_curve(
        problems, budgets=(1, 4, 8, 16), aggregation="min", num_trials=24, seed=7
    )
    assert curve_1 == curve_2

    by_key = {(pt.budget, pt.strategy): pt for pt in curve_1}
    for pt in curve_1:
        assert pt.accuracy <= pt.pass_at_n + 1e-9
        assert pt.to_dict()["budget"] == pt.budget

    # Scaling from N=1 to N=16 improves weighted_majority substantially and beats naive majority.
    wm_1 = by_key[(1, "weighted_majority")].accuracy
    wm_16 = by_key[(16, "weighted_majority")].accuracy
    maj_16 = by_key[(16, "majority")].accuracy
    assert wm_16 > wm_1 + 0.25
    assert wm_16 > maj_16 + 0.15
