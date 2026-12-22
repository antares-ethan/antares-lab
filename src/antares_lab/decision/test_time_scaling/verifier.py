"""Process Reward Model (PRM) scoring, Best-of-N, Weighted Majority, and Compute-Optimal TTS."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from antares_lab.decision.test_time_scaling.types import (
    AggregationMode,
    CandidateTrajectory,
    ProblemRollouts,
    ScalingCurvePoint,
    ScalingDecision,
    SelectionStrategy,
)

VALID_AGGREGATIONS: tuple[AggregationMode, ...] = ("min", "prod", "mean", "last", "log_mean_exp")
VALID_STRATEGIES: tuple[SelectionStrategy, ...] = ("majority", "best_of_n", "weighted_majority")


def aggregate_step_rewards_tensor(
    step_probs: torch.Tensor,
    *,
    step_mask: torch.Tensor | None = None,
    mode: AggregationMode = "min",
    temperature: float = 0.25,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Aggregate per-step PRM correctness probabilities ``[B, T]`` into trajectory scores ``[B]``.

    Supports the five canonical PRM aggregation operators used in test-time scaling:
    - ``"min"``: weakest-link step score (immediately penalizes any single hallucinated step).
    - ``"prod"``: cumulative probability product computed stably in log-space.
    - ``"mean"``: arithmetic mean across valid steps.
    - ``"last"``: final valid step score (ORM-equivalent endpoint verifier).
    - ``"log_mean_exp"``: smooth soft-min ``-tau * log(mean_t exp(-s_t / tau))`` interpolating
      between ``"min"`` (``tau -> 0``) and ``"mean"`` (``tau -> inf``).
    """
    if mode not in VALID_AGGREGATIONS:
        raise ValueError(f"Unsupported aggregation mode {mode!r}; expected {VALID_AGGREGATIONS}")
    if step_probs.ndim != 2:
        raise ValueError(f"step_probs must be 2D [B, T], got shape {tuple(step_probs.shape)}")
    if step_probs.shape[1] == 0:
        raise ValueError("step_probs must have at least 1 step (T >= 1)")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    probs = step_probs.float().clamp(min=0.0, max=1.0)
    bsz, max_steps = probs.shape
    if step_mask is None:
        mask = torch.ones((bsz, max_steps), dtype=torch.bool, device=probs.device)
    else:
        if step_mask.shape != probs.shape:
            raise ValueError(
                f"step_mask shape {tuple(step_mask.shape)} must match step_probs {tuple(probs.shape)}"
            )
        mask = step_mask.to(dtype=torch.bool, device=probs.device)
        if not bool(mask.any(dim=1).all().item()):
            raise ValueError("Every trajectory must have at least one valid step in step_mask.")

    if mode == "min":
        masked = probs.masked_fill(~mask, float("inf"))
        return masked.min(dim=1).values

    if mode == "prod":
        log_p = torch.log(probs.clamp_min(eps))
        summed = log_p.masked_fill(~mask, 0.0).sum(dim=1)
        return torch.exp(summed).clamp(min=0.0, max=1.0)

    if mode == "mean":
        counts = mask.sum(dim=1).float().clamp_min(1.0)
        return probs.masked_fill(~mask, 0.0).sum(dim=1) / counts

    if mode == "last":
        # Find the highest valid index per row (works even for non-contiguous masks).
        positions = torch.arange(max_steps, device=probs.device).unsqueeze(0).expand(bsz, -1)
        last_idx = positions.masked_fill(~mask, -1).max(dim=1).values
        return probs[torch.arange(bsz, device=probs.device), last_idx]

    # mode == "log_mean_exp": soft-min over valid steps: -tau * log((1/M) * sum exp(-s_t / tau))
    neg_scaled = (-probs / float(temperature)).masked_fill(~mask, float("-inf"))
    log_sum = torch.logsumexp(neg_scaled, dim=1)
    counts = mask.sum(dim=1).float().clamp_min(1.0)
    soft_min = -float(temperature) * (log_sum - torch.log(counts))
    return soft_min.clamp(min=0.0, max=1.0)


def aggregate_step_rewards(
    step_scores: Sequence[float],
    *,
    mode: AggregationMode = "min",
    temperature: float = 0.25,
    eps: float = 1e-6,
) -> float:
    """Scalar wrapper around :func:`aggregate_step_rewards_tensor` for one trajectory."""
    if not step_scores:
        raise ValueError("step_scores must be non-empty")
    t = torch.tensor([list(step_scores)], dtype=torch.float32)
    return float(
        aggregate_step_rewards_tensor(t, mode=mode, temperature=temperature, eps=eps)[0].item()
    )


def score_candidate(
    candidate: CandidateTrajectory,
    *,
    aggregation: AggregationMode = "min",
    temperature: float = 0.25,
    use_outcome_fallback: bool = True,
) -> float:
    """Compute a scalar verifier score in ``[0, 1]`` for a candidate trajectory."""
    step_scores = candidate.resolved_step_scores
    if step_scores:
        return aggregate_step_rewards(step_scores, mode=aggregation, temperature=temperature)
    if use_outcome_fallback and candidate.outcome_score is not None:
        return float(candidate.outcome_score)
    raise ValueError(
        f"Candidate {candidate.trajectory_id} has neither step_scores nor outcome_score."
    )


class ProcessRewardScorer(nn.Module):
    """Trainable neural Process Reward Model (PRM) head for step-level verification.

    Takes per-step hidden representations ``[B, T, D]`` (e.g., hidden states at step
    delimiter tokens) and predicts calibrated step-correctness probabilities in ``(0, 1)``,
    alongside masked binary cross-entropy training loss and trajectory aggregation.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        mlp_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        inner = hidden_dim if mlp_dim is None else mlp_dim
        if inner <= 0:
            raise ValueError(f"mlp_dim must be positive, got {inner}")

        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, inner)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(inner, 1)

    def forward(
        self,
        step_hidden: torch.Tensor,
        step_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(step_logits, step_probs)`` of shape ``[B, T]``."""
        if step_hidden.ndim != 3:
            raise ValueError(
                f"step_hidden must be 3D [B, T, D], got shape {tuple(step_hidden.shape)}"
            )
        h = self.norm(step_hidden)
        h = self.drop(F.gelu(self.fc1(h)))
        logits = self.fc2(h).squeeze(-1)
        probs = torch.sigmoid(logits.float())
        if step_mask is not None:
            mask = step_mask.to(dtype=torch.bool, device=logits.device)
            probs = probs.masked_fill(~mask, 0.0)
        return logits, probs

    def score_trajectories(
        self,
        step_hidden: torch.Tensor,
        *,
        step_mask: torch.Tensor | None = None,
        aggregation: AggregationMode = "min",
        temperature: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(trajectory_scores [B], step_probs [B, T])``."""
        _, step_probs = self.forward(step_hidden, step_mask=step_mask)
        traj_scores = aggregate_step_rewards_tensor(
            step_probs,
            step_mask=step_mask,
            mode=aggregation,
            temperature=temperature,
        )
        return traj_scores, step_probs

    @staticmethod
    def compute_prm_loss(
        step_logits: torch.Tensor,
        step_labels: torch.Tensor,
        *,
        step_mask: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> torch.Tensor:
        """Compute masked binary cross-entropy loss for PRM step supervision."""
        if step_logits.shape != step_labels.shape:
            raise ValueError(
                f"step_logits {tuple(step_logits.shape)} and step_labels {tuple(step_labels.shape)} must match"
            )
        if not (0.0 <= label_smoothing < 0.5):
            raise ValueError(f"label_smoothing must lie in [0, 0.5), got {label_smoothing}")

        targets = step_labels.float()
        if label_smoothing > 0.0:
            targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing

        raw_loss = F.binary_cross_entropy_with_logits(
            step_logits.float(), targets, reduction="none"
        )
        if step_mask is None:
            return raw_loss.mean()

        mask = step_mask.to(dtype=torch.float32, device=step_logits.device)
        denom = mask.sum().clamp_min(1.0)
        return (raw_loss * mask).sum() / denom


def _normalize_answer(answer: str) -> str:
    return answer.strip()


def majority_vote(candidates: Sequence[CandidateTrajectory]) -> ScalingDecision:
    """Unweighted self-consistency majority vote (Wang et al., 2023)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")

    counts: dict[str, float] = {}
    first_traj_id: dict[str, int] = {}
    total_tokens = 0
    for cand in candidates:
        ans = _normalize_answer(cand.answer)
        counts[ans] = counts.get(ans, 0.0) + 1.0
        if ans not in first_traj_id:
            first_traj_id[ans] = cand.trajectory_id
        total_tokens += cand.num_tokens

    # Deterministic tie-break: higher count, then earlier appearance in candidates.
    best_answer = max(counts.keys(), key=lambda a: (counts[a], -first_traj_id[a]))
    total_votes = float(len(candidates))
    return ScalingDecision(
        selected_answer=best_answer,
        selected_trajectory_id=first_traj_id[best_answer],
        selected_score=counts[best_answer] / total_votes,
        confidence=counts[best_answer] / total_votes,
        answer_weights=counts,
        strategy="majority",
        aggregation="mean",
        num_candidates=len(candidates),
        total_tokens=total_tokens,
    )


def best_of_n(
    candidates: Sequence[CandidateTrajectory],
    *,
    aggregation: AggregationMode = "min",
    temperature: float = 0.25,
    use_outcome_fallback: bool = True,
) -> ScalingDecision:
    """Select the single highest-PRM-scored trajectory (Best-of-N verification)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")

    best_cand: CandidateTrajectory | None = None
    best_score = -1.0
    max_score_per_answer: dict[str, float] = {}
    total_tokens = 0

    for cand in candidates:
        sc = score_candidate(
            cand,
            aggregation=aggregation,
            temperature=temperature,
            use_outcome_fallback=use_outcome_fallback,
        )
        ans = _normalize_answer(cand.answer)
        if ans not in max_score_per_answer or sc > max_score_per_answer[ans]:
            max_score_per_answer[ans] = sc
        if best_cand is None or sc > best_score:
            best_cand = cand
            best_score = sc
        total_tokens += cand.num_tokens

    assert best_cand is not None
    denom = sum(max_score_per_answer.values())
    confidence = best_score / denom if denom > 0.0 else 1.0 / len(max_score_per_answer)
    return ScalingDecision(
        selected_answer=_normalize_answer(best_cand.answer),
        selected_trajectory_id=best_cand.trajectory_id,
        selected_score=best_score,
        confidence=confidence,
        answer_weights=max_score_per_answer,
        strategy="best_of_n",
        aggregation=aggregation,
        num_candidates=len(candidates),
        total_tokens=total_tokens,
    )


def weighted_majority_vote(
    candidates: Sequence[CandidateTrajectory],
    *,
    aggregation: AggregationMode = "min",
    agg_temperature: float = 0.25,
    score_power: float = 1.0,
    use_softmax_weights: bool = False,
    softmax_temperature: float = 0.2,
    min_weight: float = 0.0,
    use_outcome_fallback: bool = True,
) -> ScalingDecision:
    """Verifier-Weighted Majority Voting (Weighted Best-of-N; Snell et al., ICLR 2025).

    Sums PRM trajectory weights per canonical final answer:
        ``W(a) = sum_{i: answer_i == a} w(r_i)``
    combining verifier precision (down-weighting flawed reasoning paths) with
    consensus robustness (preventing a single overconfident false-positive path
    from overriding multiple high-scoring consistent paths).
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if score_power <= 0.0:
        raise ValueError(f"score_power must be > 0, got {score_power}")
    if softmax_temperature <= 0.0:
        raise ValueError(f"softmax_temperature must be > 0, got {softmax_temperature}")
    if min_weight < 0.0:
        raise ValueError(f"min_weight must be >= 0, got {min_weight}")

    raw_scores = [
        score_candidate(
            cand,
            aggregation=aggregation,
            temperature=agg_temperature,
            use_outcome_fallback=use_outcome_fallback,
        )
        for cand in candidates
    ]

    if use_softmax_weights:
        score_t = torch.tensor(raw_scores, dtype=torch.float64) / float(softmax_temperature)
        weights = F.softmax(score_t, dim=0).tolist()
    else:
        weights = [max(min_weight, float(sc) ** float(score_power)) for sc in raw_scores]

    answer_weights: dict[str, float] = {}
    best_traj_for_answer: dict[str, tuple[float, int]] = {}
    total_tokens = 0

    for cand, sc, w in zip(candidates, raw_scores, weights, strict=True):
        ans = _normalize_answer(cand.answer)
        answer_weights[ans] = answer_weights.get(ans, 0.0) + float(w)
        if ans not in best_traj_for_answer or sc > best_traj_for_answer[ans][0]:
            best_traj_for_answer[ans] = (sc, cand.trajectory_id)
        total_tokens += cand.num_tokens

    # Deterministic tie-break: higher accumulated weight, then higher best single score, then lower id.
    best_answer = max(
        answer_weights.keys(),
        key=lambda a: (
            answer_weights[a],
            best_traj_for_answer[a][0],
            -best_traj_for_answer[a][1],
        ),
    )
    total_w = sum(answer_weights.values())
    confidence = answer_weights[best_answer] / total_w if total_w > 0.0 else 0.0
    return ScalingDecision(
        selected_answer=best_answer,
        selected_trajectory_id=best_traj_for_answer[best_answer][1],
        selected_score=answer_weights[best_answer],
        confidence=confidence,
        answer_weights=answer_weights,
        strategy="weighted_majority",
        aggregation=aggregation,
        num_candidates=len(candidates),
        total_tokens=total_tokens,
    )


def prm_beam_select(
    candidates: Sequence[CandidateTrajectory],
    beam_width: int,
    *,
    aggregation: AggregationMode = "min",
    temperature: float = 0.25,
    diversity_penalty: float = 0.0,
) -> list[CandidateTrajectory]:
    """Select the top ``beam_width`` partial trajectories for verifier-guided beam search.

    Optional ``diversity_penalty`` (in ``[0, 1]``) discounts repeated canonical answers
    so beam search preserves diverse high-scoring reasoning hypotheses across steps.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}")
    if not (0.0 <= diversity_penalty <= 1.0):
        raise ValueError(f"diversity_penalty must lie in [0, 1], got {diversity_penalty}")

    k = min(beam_width, len(candidates))
    scored = [
        (
            score_candidate(cand, aggregation=aggregation, temperature=temperature),
            idx,
            cand,
        )
        for idx, cand in enumerate(candidates)
    ]

    if diversity_penalty == 0.0:
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:k]]

    # Greedy penalized selection to maintain answer/path diversity.
    remaining = list(scored)
    selected: list[CandidateTrajectory] = []
    answer_counts: dict[str, int] = {}

    for _ in range(k):
        best_pos = max(
            range(len(remaining)),
            key=lambda pos: (
                remaining[pos][0]
                * (
                    (1.0 - diversity_penalty)
                    ** answer_counts.get(_normalize_answer(remaining[pos][2].answer), 0)
                ),
                -remaining[pos][1],
            ),
        )
        _, _, chosen = remaining.pop(best_pos)
        ans = _normalize_answer(chosen.answer)
        answer_counts[ans] = answer_counts.get(ans, 0) + 1
        selected.append(chosen)

    return selected


def allocate_compute_optimal_budget(
    difficulty_scores: Sequence[float],
    total_budget: int,
    *,
    min_budget: int = 1,
    max_budget: int | None = None,
    gamma: float = 1.5,
) -> list[int]:
    """Allocate per-prompt test-time sampling budgets ``N_i`` proportionally to prompt difficulty.

    Implements the compute-optimal allocation principle (Snell et al., ICLR 2025):
    harder prompts receive larger rollout budgets while easy prompts conserve compute,
    subject to exact sum conservation ``sum(N_i) == total_budget`` and box bounds
    ``min_budget <= N_i <= max_budget``.
    """
    num_prompts = len(difficulty_scores)
    if num_prompts == 0:
        raise ValueError("difficulty_scores must be non-empty")
    if min_budget < 1:
        raise ValueError(f"min_budget must be >= 1, got {min_budget}")
    if gamma <= 0.0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    for d in difficulty_scores:
        if not (0.0 <= d <= 1.0):
            raise ValueError(f"Each difficulty score must lie in [0, 1], got {d}")

    cap = total_budget if max_budget is None else max_budget
    if cap < min_budget:
        raise ValueError(f"max_budget ({cap}) must be >= min_budget ({min_budget})")
    if total_budget < num_prompts * min_budget:
        raise ValueError(
            f"total_budget ({total_budget}) is smaller than num_prompts * min_budget "
            f"({num_prompts * min_budget})."
        )
    if total_budget > num_prompts * cap:
        raise ValueError(
            f"total_budget ({total_budget}) exceeds num_prompts * max_budget ({num_prompts * cap})."
        )

    budgets = [min_budget] * num_prompts
    remaining = total_budget - num_prompts * min_budget
    if remaining == 0:
        return budgets

    # Small floor ensures strictly positive weights even when all difficulties are 0.
    weights = [(float(d) + 0.05) ** float(gamma) for d in difficulty_scores]

    # Iterative water-filling respecting `cap` and exact integer conservation.
    while remaining > 0:
        uncapped = [i for i in range(num_prompts) if budgets[i] < cap]
        w_sum = sum(weights[i] for i in uncapped)
        ideals = {i: remaining * (weights[i] / w_sum) for i in uncapped}

        added_any = False
        for i in uncapped:
            add = min(cap - budgets[i], math.floor(ideals[i]))
            if add > 0:
                budgets[i] += add
                remaining -= add
                added_any = True

        if remaining == 0:
            break

        # Distribute leftover remainder units by largest fractional remainder (then difficulty).
        uncapped = [i for i in range(num_prompts) if budgets[i] < cap]
        if not added_any:
            order = sorted(
                uncapped,
                key=lambda i: (ideals[i] - math.floor(ideals[i]), difficulty_scores[i], -i),
                reverse=True,
            )
            for i in order:
                if remaining == 0:
                    break
                budgets[i] += 1
                remaining -= 1

    return budgets


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased combinatorial ``pass@k`` estimator (Chen et al., 2021)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not (0 <= c <= n):
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}")
    if not (1 <= k <= n):
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got {k}")
    if n - c < k:
        return 1.0
    # 1 - C(n - c, k) / C(n, k) computed stably via exact integer math.
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def evaluate_tts_scaling_curve(
    problems: Sequence[ProblemRollouts],
    budgets: Sequence[int],
    *,
    strategies: Sequence[SelectionStrategy] = ("majority", "best_of_n", "weighted_majority"),
    aggregation: AggregationMode = "min",
    num_trials: int = 32,
    seed: int = 42,
) -> list[ScalingCurvePoint]:
    """Evaluate accuracy vs test-time compute budget ``N`` across selection strategies.

    For each problem and budget ``N``, draws ``num_trials`` without-replacement subsets
    of size ``N`` (using a fixed seed for full reproducibility) and computes exact
    expected ``pass@N`` alongside empirical strategy accuracy and mean token cost.
    """
    if not problems:
        raise ValueError("problems must be non-empty")
    if not budgets:
        raise ValueError("budgets must be non-empty")
    if num_trials < 1:
        raise ValueError(f"num_trials must be >= 1, got {num_trials}")
    for strat in strategies:
        if strat not in VALID_STRATEGIES:
            raise ValueError(f"Unsupported strategy {strat!r}; expected {VALID_STRATEGIES}")

    min_pool = min(len(p.candidates) for p in problems)
    for b in budgets:
        if b < 1 or b > min_pool:
            raise ValueError(
                f"Budget {b} must lie in [1, {min_pool}] (smallest candidate pool across problems)."
            )

    rng = random.Random(seed)
    results: list[ScalingCurvePoint] = []

    for budget in budgets:
        # Compute exact unbiased pass@N once per budget.
        pass_at_n_vals = []
        for prob in problems:
            gt = _normalize_answer(prob.ground_truth)
            correct_count = sum(1 for c in prob.candidates if _normalize_answer(c.answer) == gt)
            pass_at_n_vals.append(compute_pass_at_k(len(prob.candidates), correct_count, budget))
        mean_pass_at_n = sum(pass_at_n_vals) / len(pass_at_n_vals)

        # Draw shared subsets per problem so all strategies are evaluated on identical rollouts.
        sampled_batches: list[list[list[CandidateTrajectory]]] = []
        for prob in problems:
            pool = list(prob.candidates)
            trials_for_prob: list[list[CandidateTrajectory]] = []
            if budget == len(pool):
                trials_for_prob.append(pool)
            else:
                for _ in range(num_trials):
                    trials_for_prob.append(rng.sample(pool, budget))
            sampled_batches.append(trials_for_prob)

        for strat in strategies:
            correct_total = 0.0
            token_total = 0.0
            trial_count = 0

            for prob, prob_trials in zip(problems, sampled_batches, strict=True):
                gt = _normalize_answer(prob.ground_truth)
                for subset in prob_trials:
                    if strat == "majority":
                        dec = majority_vote(subset)
                    elif strat == "best_of_n":
                        dec = best_of_n(subset, aggregation=aggregation)
                    else:
                        dec = weighted_majority_vote(subset, aggregation=aggregation)
                    if dec.selected_answer == gt:
                        correct_total += 1.0
                    token_total += float(dec.total_tokens)
                    trial_count += 1

            results.append(
                ScalingCurvePoint(
                    budget=budget,
                    strategy=strat,
                    accuracy=correct_total / max(1, trial_count),
                    mean_tokens=token_total / max(1, trial_count),
                    pass_at_n=mean_pass_at_n,
                    num_problems=len(problems),
                )
            )

    return results
