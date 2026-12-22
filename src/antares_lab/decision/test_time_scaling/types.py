"""Data structures for Test-Time Compute Scaling and Process Reward Verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

AggregationMode = Literal["min", "prod", "mean", "last", "log_mean_exp"]
SelectionStrategy = Literal["majority", "best_of_n", "weighted_majority"]


@dataclass(frozen=True)
class ReasoningStep:
    """Single intermediate reasoning step with optional PRM verifier score."""

    text: str
    step_score: float | None = None
    logprob: float | None = None


@dataclass(frozen=True)
class CandidateTrajectory:
    """One sampled reasoning trajectory for a prompt during test-time scaling."""

    trajectory_id: int
    answer: str
    step_scores: tuple[float, ...] = ()
    outcome_score: float | None = None
    steps: tuple[ReasoningStep, ...] = ()
    logprob: float | None = None
    num_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.answer, str) or not self.answer.strip():
            raise ValueError("CandidateTrajectory.answer must be a non-empty string")
        if self.num_tokens < 0:
            raise ValueError(f"num_tokens must be >= 0, got {self.num_tokens}")
        for score in self.step_scores:
            if not (0.0 <= score <= 1.0):
                raise ValueError(f"Each PRM step_score must lie in [0, 1], got {score}")
        if self.outcome_score is not None and not (0.0 <= self.outcome_score <= 1.0):
            raise ValueError(f"outcome_score must lie in [0, 1], got {self.outcome_score}")

    @property
    def resolved_step_scores(self) -> tuple[float, ...]:
        """Return explicit ``step_scores`` or extract them from ``steps`` if present."""
        if self.step_scores:
            return self.step_scores
        extracted = tuple(s.step_score for s in self.steps if s.step_score is not None)
        return extracted


@dataclass(frozen=True)
class ScalingDecision:
    """Result of selecting a final answer from ``N`` candidate trajectories."""

    selected_answer: str
    selected_trajectory_id: int | None
    selected_score: float
    confidence: float
    answer_weights: dict[str, float]
    strategy: SelectionStrategy
    aggregation: AggregationMode
    num_candidates: int
    total_tokens: int


@dataclass(frozen=True)
class ProblemRollouts:
    """Ground-truth benchmark item containing a pool of sampled trajectories."""

    problem_id: str
    ground_truth: str
    candidates: tuple[CandidateTrajectory, ...]
    difficulty: float = 0.5

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError(f"ProblemRollouts '{self.problem_id}' requires at least 1 candidate")
        if not (0.0 <= self.difficulty <= 1.0):
            raise ValueError(f"difficulty must lie in [0, 1], got {self.difficulty}")


@dataclass(frozen=True)
class ScalingCurvePoint:
    """Aggregated accuracy and compute metrics at a specific test-time budget ``N``."""

    budget: int
    strategy: str
    accuracy: float
    mean_tokens: float
    pass_at_n: float
    num_problems: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "strategy": self.strategy,
            "accuracy": round(self.accuracy, 6),
            "mean_tokens": round(self.mean_tokens, 2),
            "pass_at_n": round(self.pass_at_n, 6),
            "num_problems": self.num_problems,
        }
