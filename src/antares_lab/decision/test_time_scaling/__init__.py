"""Test-Time Compute Scaling & Process Reward Model (PRM) Verifier package."""

from antares_lab.decision.test_time_scaling.types import (
    AggregationMode,
    CandidateTrajectory,
    ProblemRollouts,
    ReasoningStep,
    ScalingCurvePoint,
    ScalingDecision,
    SelectionStrategy,
)
from antares_lab.decision.test_time_scaling.verifier import (
    VALID_AGGREGATIONS,
    VALID_STRATEGIES,
    ProcessRewardScorer,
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

__all__ = [
    "VALID_AGGREGATIONS",
    "VALID_STRATEGIES",
    "AggregationMode",
    "CandidateTrajectory",
    "ProblemRollouts",
    "ProcessRewardScorer",
    "ReasoningStep",
    "ScalingCurvePoint",
    "ScalingDecision",
    "SelectionStrategy",
    "aggregate_step_rewards",
    "aggregate_step_rewards_tensor",
    "allocate_compute_optimal_budget",
    "best_of_n",
    "compute_pass_at_k",
    "evaluate_tts_scaling_curve",
    "majority_vote",
    "prm_beam_select",
    "score_candidate",
    "weighted_majority_vote",
]
