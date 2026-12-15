"""Verifiable multi-objective recommendation rewards and evaluation metrics.

Provides:
  - ``RecRewardConfig`` and ``compute_rec_trajectory_rewards`` for critic-free
    GRPO policy optimization (combining exact relevance, semantic-cluster partial
    credit, catalog validity, hard constraint compliance, cold-start discovery,
    and within-group diversity anti-collapse shaping).
  - Standard ranking, catalog validity, constraint compliance, cold-start recall,
    and category diversity metrics for offline evaluation and ablation benchmarks.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from antares_lab.rec_agent.datasets import CatalogItem, UserSession
from antares_lab.rec_agent.trie import DecodedCandidate


@dataclass(frozen=True)
class RecRewardConfig:
    """Weights for verifiable multi-objective trajectory rewards used in GRPO."""

    exact_hit_reward: float = 1.65
    same_subcluster_reward: float = 0.55
    same_category_reward: float = 0.20
    valid_sid_bonus: float = 0.20
    invalid_sid_penalty: float = -1.00
    constraint_pass_bonus: float = 0.55
    constraint_violation_penalty: float = -0.80
    cold_start_hit_bonus: float = 0.60
    diversity_unique_bonus: float = 0.15
    duplicate_in_group_penalty: float = -0.25


@dataclass(frozen=True)
class SystemEvalMetrics:
    """Aggregated evaluation metrics for one recommendation system across a test split."""

    system_name: str
    top_k: int
    num_sessions: int
    ndcg_at_k: float
    recall_at_k: float
    valid_sid_rate: float
    constraint_compliance: float
    cold_start_recall_at_k: float
    category_diversity: float
    mean_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "top_k": self.top_k,
            "num_sessions": self.num_sessions,
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "recall_at_k": round(self.recall_at_k, 4),
            "valid_sid_rate": round(self.valid_sid_rate, 4),
            "constraint_compliance": round(self.constraint_compliance, 4),
            "cold_start_recall_at_k": round(self.cold_start_recall_at_k, 4),
            "category_diversity": round(self.category_diversity, 4),
            "mean_latency_ms": round(self.mean_latency_ms, 3),
        }


def check_item_constraints(
    item: CatalogItem,
    session: UserSession,
) -> tuple[bool, list[str]]:
    """Verify all hard runtime serving constraints for ``item`` under ``session``."""
    violations: list[str] = []
    if not item.in_stock:
        violations.append("out_of_stock")
    if item.price > session.budget_cap:
        violations.append("over_budget")
    if item.item_id in session.disliked_item_ids:
        violations.append("disliked")
    if item.item_id in session.history_item_ids:
        violations.append("already_seen")
    if item.category_id in session.blocked_categories:
        violations.append("blocked_category")
    return len(violations) == 0, violations


def compute_rec_trajectory_rewards(
    sampled_item_ids: Sequence[Sequence[int | None]],
    sessions: Sequence[UserSession],
    catalog_by_id: dict[int, CatalogItem],
    config: RecRewardConfig | None = None,
    *,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute verifiable composite rewards ``(B, G)`` for GRPO candidate groups.

    Every sampled trajectory is scored purely via deterministic ground-truth & catalog
    verifiers (no learned reward model needed), preventing reward model drift while
    providing dense semantic-prefix credit and within-group anti-collapse shaping.
    """
    cfg = config if config is not None else RecRewardConfig()
    bsz = len(sessions)
    if bsz == 0:
        return torch.empty((0, 0), dtype=torch.float32, device=device), {}
    group_size = len(sampled_item_ids[0])

    rewards = np.zeros((bsz, group_size), dtype=np.float32)
    n_total = bsz * group_size
    n_valid = 0
    n_compliant = 0
    n_exact_hits = 0
    n_cold_hits = 0

    for b_idx, session in enumerate(sessions):
        rel_set = set(session.relevant_item_ids)
        cold_rel_set = set(session.relevant_cold_start_ids)
        rel_clusters = {
            (catalog_by_id[i].category_id, catalog_by_id[i].subcluster_id)
            for i in rel_set
            if i in catalog_by_id
        }
        target_cats = {session.primary_category, session.secondary_category}
        seen_in_group: set[int] = set()

        for g_idx, item_id in enumerate(sampled_item_ids[b_idx]):
            if item_id is None or item_id not in catalog_by_id:
                rewards[b_idx, g_idx] = cfg.invalid_sid_penalty
                continue

            n_valid += 1
            item = catalog_by_id[item_id]
            score = cfg.valid_sid_bonus

            # Hard runtime constraint verifier
            compliant, _ = check_item_constraints(item, session)
            if compliant:
                n_compliant += 1
                score += cfg.constraint_pass_bonus
            else:
                score += cfg.constraint_violation_penalty

            # Relevance + dense semantic cluster partial credit
            if item_id in rel_set:
                n_exact_hits += 1
                score += cfg.exact_hit_reward
                if item_id in cold_rel_set:
                    n_cold_hits += 1
                    score += cfg.cold_start_hit_bonus
            elif (item.category_id, item.subcluster_id) in rel_clusters:
                score += cfg.same_subcluster_reward
                if item.is_cold_start and compliant:
                    score += 0.25 * cfg.cold_start_hit_bonus
            elif item.category_id in target_cats:
                score += cfg.same_category_reward

            # Within-group diversity / anti-mode-collapse shaping
            if item_id not in seen_in_group:
                seen_in_group.add(item_id)
                score += cfg.diversity_unique_bonus
            else:
                score += cfg.duplicate_in_group_penalty

            rewards[b_idx, g_idx] = score

    denom = float(max(1, n_total))
    diagnostics = {
        "mean_reward": float(rewards.mean()),
        "valid_rate": n_valid / denom,
        "compliance_rate": n_compliant / denom,
        "exact_hit_rate": n_exact_hits / denom,
        "cold_start_hit_rate": n_cold_hits / denom,
    }
    return torch.tensor(rewards, dtype=torch.float32, device=device), diagnostics


def ndcg_at_k(
    ranked_item_ids: Sequence[int | None],
    relevant_ids: Sequence[int],
    k: int = 10,
) -> float:
    """Compute Normalized Discounted Cumulative Gain @ K (deduplicating repeated items)."""
    if k <= 0 or not relevant_ids:
        return 0.0
    rel_set = set(relevant_ids)
    dcg = 0.0
    seen: set[int] = set()
    for rank, item_id in enumerate(ranked_item_ids[:k]):
        if item_id is None or item_id in seen:
            continue
        seen.add(item_id)
        if item_id in rel_set:
            dcg += 1.0 / math.log2(rank + 2.0)

    ideal_hits = min(k, len(rel_set))
    idcg = sum(1.0 / math.log2(r + 2.0) for r in range(ideal_hits))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def recall_at_k(
    ranked_item_ids: Sequence[int | None],
    relevant_ids: Sequence[int],
    k: int = 10,
) -> float:
    """Compute Recall @ K over unique valid recommended item IDs."""
    if k <= 0 or not relevant_ids:
        return 0.0
    rel_set = set(relevant_ids)
    pred_set = {iid for iid in ranked_item_ids[:k] if iid is not None}
    return len(pred_set & rel_set) / float(len(rel_set))


def valid_sid_rate(candidates: Sequence[DecodedCandidate], k: int = 10) -> float:
    """Fraction of top-K decoded slots that map to valid catalog Semantic IDs."""
    if k <= 0:
        return 0.0
    sliced = list(candidates[:k])
    if not sliced:
        return 0.0
    valid_cnt = sum(1 for c in sliced if c.is_valid and c.item_id is not None)
    return valid_cnt / float(k)


def constraint_compliance_rate(
    ranked_item_ids: Sequence[int | None],
    session: UserSession,
    catalog_by_id: dict[int, CatalogItem],
    k: int = 10,
) -> float:
    """Fraction of top-K slots that are valid catalog items satisfying ALL hard constraints."""
    if k <= 0:
        return 0.0
    compliant_cnt = 0
    seen: set[int] = set()
    for item_id in ranked_item_ids[:k]:
        if item_id is None or item_id not in catalog_by_id or item_id in seen:
            continue
        seen.add(item_id)
        ok, _ = check_item_constraints(catalog_by_id[item_id], session)
        if ok:
            compliant_cnt += 1
    return compliant_cnt / float(k)


def cold_start_recall_at_k(
    ranked_item_ids: Sequence[int | None],
    relevant_cold_start_ids: Sequence[int],
    k: int = 10,
) -> float:
    """Recall @ K restricted to relevant held-out cold-start catalog items."""
    if k <= 0 or not relevant_cold_start_ids:
        return 0.0
    return recall_at_k(ranked_item_ids, relevant_cold_start_ids, k=k)


def category_diversity_at_k(
    ranked_item_ids: Sequence[int | None],
    catalog_by_id: dict[int, CatalogItem],
    k: int = 10,
    num_categories: int = 8,
) -> float:
    """Normalized Shannon entropy of category distribution across top-K slots in ``[0, 1]``."""
    if k <= 0 or num_categories <= 1:
        return 0.0
    cats = [
        catalog_by_id[iid].category_id
        for iid in ranked_item_ids[:k]
        if iid is not None and iid in catalog_by_id
    ]
    if not cats:
        return 0.0
    counts = Counter(cats)
    total_valid = float(len(cats))
    entropy = 0.0
    for cnt in counts.values():
        p = cnt / total_valid
        entropy -= p * math.log(p)
    max_entropy = math.log(min(k, num_categories))
    valid_ratio = total_valid / float(k)
    return (entropy / max_entropy) * valid_ratio if max_entropy > 0.0 else 0.0


def evaluate_predictions(
    *,
    system_name: str,
    sessions: Sequence[UserSession],
    candidate_lists: Sequence[Sequence[DecodedCandidate]],
    catalog_by_id: dict[int, CatalogItem],
    num_categories: int,
    latencies_ms: Sequence[float],
    top_k: int = 10,
) -> SystemEvalMetrics:
    """Aggregate all six quality metrics and mean serving latency across ``sessions``."""
    ndcgs: list[float] = []
    recalls: list[float] = []
    valids: list[float] = []
    compliances: list[float] = []
    cold_recalls: list[float] = []
    diversities: list[float] = []

    for session, cands in zip(sessions, candidate_lists, strict=True):
        ranked_ids = [c.item_id if c.is_valid else None for c in cands[:top_k]]
        ndcgs.append(ndcg_at_k(ranked_ids, session.relevant_item_ids, k=top_k))
        recalls.append(recall_at_k(ranked_ids, session.relevant_item_ids, k=top_k))
        valids.append(valid_sid_rate(cands, k=top_k))
        compliances.append(constraint_compliance_rate(ranked_ids, session, catalog_by_id, k=top_k))
        if session.relevant_cold_start_ids:
            cold_recalls.append(
                cold_start_recall_at_k(ranked_ids, session.relevant_cold_start_ids, k=top_k)
            )
        diversities.append(
            category_diversity_at_k(
                ranked_ids, catalog_by_id, k=top_k, num_categories=num_categories
            )
        )

    return SystemEvalMetrics(
        system_name=system_name,
        top_k=top_k,
        num_sessions=len(sessions),
        ndcg_at_k=float(np.mean(ndcgs)) if ndcgs else 0.0,
        recall_at_k=float(np.mean(recalls)) if recalls else 0.0,
        valid_sid_rate=float(np.mean(valids)) if valids else 0.0,
        constraint_compliance=float(np.mean(compliances)) if compliances else 0.0,
        cold_start_recall_at_k=float(np.mean(cold_recalls)) if cold_recalls else 0.0,
        category_diversity=float(np.mean(diversities)) if diversities else 0.0,
        mean_latency_ms=float(np.mean(latencies_ms)) if latencies_ms else 0.0,
    )
