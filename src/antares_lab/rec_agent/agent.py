"""End-to-End Generative Recommendation Agent (``GenerativeRecAgent``).

Implements the full agentic serving loop:
  ``UserPreferenceMemory`` -> ``IntentPlanner (<THINK>)`` -> ``CatalogToolRegistry``
  (Dynamic Constraint Trie Mask + RQ-VAE Cold-Start Semantic Bridge) ->
  Prefix-Trie Constrained Generative Decode -> ``audit_recommendations`` &
  Bounded Self-Reflection (``max_reflections=1``) -> ``RecommendationTrace``.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from antares_lab.rec_agent.datasets import BUDGET_TIER_CAPS, CatalogItem, UserSession
from antares_lab.rec_agent.model import GenerativeRecTransformer, build_session_prompt
from antares_lab.rec_agent.rq_vae import RQVAE, SemanticIDIndex
from antares_lab.rec_agent.trie import (
    DecodedCandidate,
    RecVocab,
    SemanticTrieProtocol,
    constrained_beam_search,
)


@dataclass
class _UserMemoryState:
    history_item_ids: list[int] = field(default_factory=list)
    disliked_item_ids: set[int] = field(default_factory=set)
    liked_item_ids: set[int] = field(default_factory=set)
    blocked_categories: set[int] = field(default_factory=set)
    budget_tier: int = 1
    budget_cap: float = BUDGET_TIER_CAPS[1]
    category_feedback_delta: dict[int, float] = field(default_factory=lambda: defaultdict(float))


@dataclass(frozen=True)
class UserProfile:
    """Snapshot of a user's live preference state extracted from ``UserPreferenceMemory``."""

    user_id: int
    history_item_ids: tuple[int, ...]
    disliked_item_ids: frozenset[int]
    blocked_categories: frozenset[int]
    budget_tier: int
    budget_cap: float
    category_affinities: dict[int, float]
    preferred_categories: tuple[int, ...]
    intent_embedding: np.ndarray


class UserPreferenceMemory:
    """Multi-turn user preference store tracking recency-weighted affinities & constraints."""

    def __init__(self, *, recency_decay: float = 0.85, max_history: int = 32) -> None:
        self.recency_decay = recency_decay
        self.max_history = max_history
        self._users: dict[int, _UserMemoryState] = {}

    def _get_or_create(self, user_id: int) -> _UserMemoryState:
        state = self._users.get(user_id)
        if state is None:
            state = _UserMemoryState()
            self._users[user_id] = state
        return state

    def record_interaction(
        self,
        user_id: int,
        item_id: int,
        *,
        category_id: int | None = None,
        price: float | None = None,
    ) -> None:
        """Record a positive interaction (click/view/purchase) for ``user_id``."""
        state = self._get_or_create(user_id)
        if item_id in state.disliked_item_ids:
            state.disliked_item_ids.discard(item_id)
        if not state.history_item_ids or state.history_item_ids[-1] != item_id:
            state.history_item_ids.append(int(item_id))
            if len(state.history_item_ids) > self.max_history:
                state.history_item_ids = state.history_item_ids[-self.max_history :]
        if category_id is not None:
            state.category_feedback_delta[int(category_id)] += 0.20
        if price is not None and price > state.budget_cap:
            # Gently observe higher observed willingness-to-pay only when unset explicitly
            pass

    def record_feedback(
        self,
        user_id: int,
        item_id: int,
        *,
        liked: bool,
        category_id: int | None = None,
    ) -> None:
        """Record explicit multi-turn like or dislike feedback for ``item_id``."""
        state = self._get_or_create(user_id)
        if liked:
            state.liked_item_ids.add(int(item_id))
            state.disliked_item_ids.discard(int(item_id))
            self.record_interaction(user_id, item_id, category_id=category_id)
            if category_id is not None:
                state.category_feedback_delta[int(category_id)] += 0.35
        else:
            state.disliked_item_ids.add(int(item_id))
            state.liked_item_ids.discard(int(item_id))
            if category_id is not None:
                state.category_feedback_delta[int(category_id)] -= 0.45

    def set_constraints(
        self,
        user_id: int,
        *,
        budget_cap: float | None = None,
        budget_tier: int | None = None,
        blocked_categories: Collection[int] | None = None,
    ) -> None:
        """Update explicit runtime budget or blocked-category constraints."""
        state = self._get_or_create(user_id)
        if budget_cap is not None:
            state.budget_cap = float(budget_cap)
            if budget_tier is None:
                if budget_cap <= BUDGET_TIER_CAPS[0]:
                    state.budget_tier = 0
                elif budget_cap <= BUDGET_TIER_CAPS[1]:
                    state.budget_tier = 1
                else:
                    state.budget_tier = 2
        if budget_tier is not None:
            state.budget_tier = min(max(int(budget_tier), 0), 2)
            if budget_cap is None:
                state.budget_cap = BUDGET_TIER_CAPS[state.budget_tier]
        if blocked_categories is not None:
            state.blocked_categories = {int(c) for c in blocked_categories}

    def seed_from_session(
        self,
        session: UserSession,
        catalog_by_id: dict[int, CatalogItem],
    ) -> None:
        """Populate (or reset) memory state for ``session.user_id`` from a ``UserSession``."""
        state = _UserMemoryState(
            history_item_ids=list(session.history_item_ids),
            disliked_item_ids=set(session.disliked_item_ids),
            blocked_categories=set(session.blocked_categories),
            budget_tier=session.budget_tier,
            budget_cap=session.budget_cap,
        )
        for item_id in session.disliked_item_ids:
            it = catalog_by_id.get(item_id)
            if it is not None:
                state.category_feedback_delta[it.category_id] -= 0.10
        self._users[session.user_id] = state

    def extract_profile(
        self,
        user_id: int,
        catalog_by_id: dict[int, CatalogItem],
        *,
        query_embedding: np.ndarray | None = None,
    ) -> UserProfile:
        """Build a recency-weighted ``UserProfile`` from stored memory + optional live query."""
        state = self._get_or_create(user_id)
        cat_scores: dict[int, float] = defaultdict(float)

        weighted_embs: list[np.ndarray] = []
        weights: list[float] = []
        hist = state.history_item_ids
        n_hist = len(hist)
        for idx, item_id in enumerate(hist):
            item = catalog_by_id.get(item_id)
            if item is None:
                continue
            age = (n_hist - 1) - idx
            w = self.recency_decay**age
            cat_scores[item.category_id] += w
            weighted_embs.append(item.embedding * w)
            weights.append(w)

        for cat_id, delta in state.category_feedback_delta.items():
            cat_scores[cat_id] = max(0.0, cat_scores[cat_id] + delta)

        for blocked in state.blocked_categories:
            cat_scores.pop(blocked, None)

        ranked_cats = [c for c, _ in sorted(cat_scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        if not ranked_cats:
            ranked_cats = [0]

        if weighted_embs:
            mem_emb = np.sum(weighted_embs, axis=0) / max(1e-6, sum(weights))
            norm = float(np.linalg.norm(mem_emb))
            mem_emb = (mem_emb / norm).astype(np.float32) if norm > 1e-8 else mem_emb
        else:
            first_item = next(iter(catalog_by_id.values()))
            mem_emb = np.zeros_like(first_item.embedding, dtype=np.float32)

        if query_embedding is not None:
            blended = 0.65 * query_embedding.astype(np.float32) + 0.35 * mem_emb
            norm = float(np.linalg.norm(blended))
            intent_emb = (blended / norm).astype(np.float32) if norm > 1e-8 else blended
        else:
            intent_emb = mem_emb

        return UserProfile(
            user_id=user_id,
            history_item_ids=tuple(hist),
            disliked_item_ids=frozenset(state.disliked_item_ids),
            blocked_categories=frozenset(state.blocked_categories),
            budget_tier=state.budget_tier,
            budget_cap=state.budget_cap,
            category_affinities=dict(cat_scores),
            preferred_categories=tuple(ranked_cats[:3]),
            intent_embedding=intent_emb,
        )


@dataclass(frozen=True)
class IntentPlan:
    """Structured reasoning plan emitted before constrained generative decoding."""

    intent_mode: str
    target_categories: tuple[int, ...]
    budget_tier: int
    budget_cap: float
    enable_cold_start_bridge: bool
    strict_constraints: bool
    max_per_category: int
    min_distinct_categories: int
    min_cold_start_slots: int
    think_tokens: tuple[int, ...]
    rationale: str


class IntentPlanner:
    """Derives an explicit ``IntentPlan`` and serialized ``<THINK>`` tokens from user state."""

    def __init__(self, vocab: RecVocab, *, num_categories: int = 8) -> None:
        self.vocab = vocab
        self.num_categories = num_categories

    def plan(
        self,
        profile: UserProfile,
        *,
        intent_mode_override: str | None = None,
        secondary_category_hint: int | None = None,
    ) -> IntentPlan:
        """Produce a deterministic intent plan and ``<THINK>...</THINK>`` control trace."""
        cats = list(profile.preferred_categories)
        primary_cat = cats[0] if cats else 0
        if secondary_category_hint is not None and secondary_category_hint != primary_cat:
            secondary_cat = secondary_category_hint
        elif len(cats) >= 2:
            secondary_cat = cats[1]
        else:
            secondary_cat = (primary_cat + 1) % max(1, self.num_categories)

        target_cats: list[int] = [primary_cat]
        if secondary_cat not in target_cats and secondary_cat not in profile.blocked_categories:
            target_cats.append(secondary_cat)

        if intent_mode_override in ("exploit", "explore", "coldstart"):
            mode = intent_mode_override
        elif len(profile.history_item_ids) <= 2:
            mode = "coldstart"
        elif len(profile.preferred_categories) >= 2:
            mode = "explore"
        else:
            mode = "exploit"

        if mode == "explore":
            max_per_cat = 5
            min_distinct = 3
            min_cold = 3
        elif mode == "coldstart":
            max_per_cat = 5
            min_distinct = 3
            min_cold = 4
        else:
            max_per_cat = 5
            min_distinct = 3
            min_cold = 3

        think_tokens = (
            self.vocab.think_start_id,
            self.vocab.intent_token(mode),
            self.vocab.budget_token(profile.budget_tier),
            self.vocab.category_token(primary_cat),
            self.vocab.constraint_token(True),
            self.vocab.think_end_id,
        )
        rationale = (
            f"mode={mode}, targets={target_cats}, budget<=${profile.budget_cap:.0f}, "
            f"cold_bridge=on, max_per_cat={max_per_cat}"
        )
        return IntentPlan(
            intent_mode=mode,
            target_categories=tuple(target_cats),
            budget_tier=profile.budget_tier,
            budget_cap=profile.budget_cap,
            enable_cold_start_bridge=True,
            strict_constraints=True,
            max_per_category=max_per_cat,
            min_distinct_categories=min_distinct,
            min_cold_start_slots=min_cold,
            think_tokens=think_tokens,
            rationale=rationale,
        )


@dataclass(frozen=True)
class EligibleCatalogResult:
    """Output of the ``filter_eligible_catalog`` runtime inventory/constraint tool."""

    allowed_item_ids: tuple[int, ...]
    allowed_mask: int
    total_catalog: int
    excluded_counts: dict[str, int]


@dataclass(frozen=True)
class ColdStartBridgeResult:
    """Output of the ``cold_start_semantic_bridge`` RQ-VAE prefix lookup tool."""

    matched_prefixes: tuple[tuple[int, ...], ...]
    candidate_item_ids: tuple[int, ...]
    candidate_scores: dict[int, float]
    prefix_boost_tokens: dict[tuple[int, ...], float]


@dataclass(frozen=True)
class AuditResult:
    """Output of the ``audit_recommendations`` slate verification tool."""

    passed: bool
    constraint_violations: int
    invalid_sids: int
    max_category_count: int
    distinct_categories: int
    cold_start_count: int
    issues: tuple[str, ...]


class CatalogToolRegistry:
    """Deterministic, inspectable tool suite invoked by ``GenerativeRecAgent``."""

    def __init__(
        self,
        *,
        catalog: Sequence[CatalogItem],
        rq_vae: RQVAE,
        sid_index: SemanticIDIndex,
        trie: SemanticTrieProtocol,
        vocab: RecVocab,
    ) -> None:
        self.catalog = list(catalog)
        self.catalog_by_id = {it.item_id: it for it in self.catalog}
        self.rq_vae = rq_vae
        self.sid_index = sid_index
        self.trie = trie
        self.vocab = vocab
        self.cold_start_ids = frozenset(it.item_id for it in self.catalog if it.is_cold_start)

        # Precompute normalized RQ-VAE latent vectors for fast online cold-start scoring
        device = next(rq_vae.parameters()).device
        was_training = rq_vae.training
        rq_vae.eval()
        with torch.no_grad():
            emb_t = torch.as_tensor(
                np.stack([it.embedding for it in self.catalog], axis=0),
                dtype=torch.float32,
                device=device,
            )
            latents = F.normalize(rq_vae.encode_latent(emb_t).float(), dim=-1).cpu().numpy()
        if was_training:
            rq_vae.train()
        self._latent_by_id: dict[int, np.ndarray] = {
            it.item_id: latents[idx] for idx, it in enumerate(self.catalog)
        }

    def filter_eligible_catalog(
        self,
        profile: UserProfile,
        *,
        required_categories: Collection[int] | None = None,
        excluded_categories: Collection[int] | None = None,
        excluded_item_ids: Collection[int] | None = None,
    ) -> EligibleCatalogResult:
        """Tool 1: Filter live catalog by stock, budget, dislikes, seen history, and categories."""
        seen_set = set(profile.history_item_ids)
        extra_excl_items = set(excluded_item_ids) if excluded_item_ids is not None else set()
        extra_excl_cats = set(excluded_categories) if excluded_categories is not None else set()
        req_cats = set(required_categories) if required_categories is not None else None

        excluded_counts: dict[str, int] = defaultdict(int)
        allowed: list[int] = []
        mask = 0

        for item in self.catalog:
            if not item.in_stock:
                excluded_counts["out_of_stock"] += 1
                continue
            if item.price > profile.budget_cap:
                excluded_counts["over_budget"] += 1
                continue
            if item.item_id in profile.disliked_item_ids:
                excluded_counts["disliked"] += 1
                continue
            if item.item_id in seen_set or item.item_id in extra_excl_items:
                excluded_counts["already_seen"] += 1
                continue
            if (
                item.category_id in profile.blocked_categories
                or item.category_id in extra_excl_cats
            ):
                excluded_counts["blocked_category"] += 1
                continue
            if req_cats is not None and item.category_id not in req_cats:
                excluded_counts["category_filter"] += 1
                continue

            allowed.append(item.item_id)
            mask |= 1 << item.item_id

        return EligibleCatalogResult(
            allowed_item_ids=tuple(allowed),
            allowed_mask=mask,
            total_catalog=len(self.catalog),
            excluded_counts=dict(excluded_counts),
        )

    def cold_start_semantic_bridge(
        self,
        profile: UserProfile,
        allowed_item_ids: Collection[int],
        *,
        top_prefixes: int = 6,
        max_candidates: int = 6,
    ) -> ColdStartBridgeResult:
        """Tool 2: Project user intent into RQ-VAE prefixes to retrieve eligible cold-start items."""
        allowed_set = set(allowed_item_ids)
        eligible_cold = allowed_set & self.cold_start_ids
        if not eligible_cold:
            return ColdStartBridgeResult(
                matched_prefixes=(),
                candidate_item_ids=(),
                candidate_scores={},
                prefix_boost_tokens={},
            )

        device = next(self.rq_vae.parameters()).device
        q_tensor = torch.as_tensor(profile.intent_embedding, dtype=torch.float32, device=device)

        # Look up nearest level-2 and level-1 semantic prefixes in RQ-VAE space
        l2_prefixes = self.rq_vae.nearest_prefixes(
            q_tensor,
            prefix_len=min(2, self.rq_vae.config.num_levels),
            top_k=top_prefixes,
        )
        l1_prefixes = self.rq_vae.nearest_prefixes(q_tensor, prefix_len=1, top_k=top_prefixes)

        with torch.no_grad():
            q_latent = (
                F.normalize(self.rq_vae.encode_latent(q_tensor.unsqueeze(0)).float(), dim=-1)[0]
                .cpu()
                .numpy()
            )

        matched_prefixes: list[tuple[int, ...]] = []
        candidate_pool: set[int] = set()
        prefix_boost: dict[tuple[int, ...], float] = {}

        for rank, (prefix, _dist) in enumerate(l2_prefixes):
            matched_prefixes.append(prefix)
            items_in_prefix = self.sid_index.items_for_prefix(prefix)
            cold_hits = [iid for iid in items_in_prefix if iid in eligible_cold]
            if cold_hits:
                candidate_pool.update(cold_hits)
                tok_pref = self.vocab.encode_prefix(prefix)
                prefix_boost[tok_pref] = max(
                    prefix_boost.get(tok_pref, 0.0), 1.0 / (1.0 + 0.2 * rank)
                )

        if len(candidate_pool) < max_candidates:
            for prefix, _dist in l1_prefixes:
                items_in_prefix = self.sid_index.items_for_prefix(prefix)
                cold_hits = [iid for iid in items_in_prefix if iid in eligible_cold]
                candidate_pool.update(cold_hits)

        # Also check eligible cold-start items in user's preferred categories via latent similarity
        preferred_cat_set = set(profile.preferred_categories[:2])
        for iid in eligible_cold:
            if self.catalog_by_id[iid].category_id in preferred_cat_set:
                candidate_pool.add(iid)

        scored: list[tuple[float, int]] = []
        for iid in candidate_pool:
            item = self.catalog_by_id[iid]
            lat_sim = float(np.dot(q_latent, self._latent_by_id[iid]))
            raw_sim = float(np.dot(profile.intent_embedding, item.embedding))
            cat_bonus = 0.15 if item.category_id in preferred_cat_set else 0.0
            score = 0.50 * lat_sim + 0.50 * raw_sim + cat_bonus
            scored.append((score, iid))

        scored.sort(key=lambda t: t[0], reverse=True)
        top_scored = scored[:max_candidates]
        cand_ids = tuple(iid for _, iid in top_scored)
        cand_scores = {iid: sc for sc, iid in top_scored}

        return ColdStartBridgeResult(
            matched_prefixes=tuple(matched_prefixes),
            candidate_item_ids=cand_ids,
            candidate_scores=cand_scores,
            prefix_boost_tokens=prefix_boost,
        )

    def audit_recommendations(
        self,
        candidates: Sequence[DecodedCandidate],
        profile: UserProfile,
        plan: IntentPlan,
        *,
        available_cold_start_count: int = 0,
        top_k: int = 10,
    ) -> AuditResult:
        """Tool 3: Audit top-K recommendations for hard violations, collapse, and cold-start gap."""
        issues: list[str] = []
        violations = 0
        invalid_sids = 0
        cat_counts: Counter[int] = Counter()
        cold_count = 0
        seen_ids: set[int] = set()
        hist_set = set(profile.history_item_ids)

        for cand in candidates[:top_k]:
            if not cand.is_valid or cand.item_id is None or cand.item_id not in self.catalog_by_id:
                invalid_sids += 1
                continue
            item = self.catalog_by_id[cand.item_id]
            if (
                not item.in_stock
                or item.price > profile.budget_cap
                or item.item_id in profile.disliked_item_ids
                or item.item_id in hist_set
                or item.category_id in profile.blocked_categories
                or item.item_id in seen_ids
            ):
                violations += 1
            seen_ids.add(item.item_id)
            cat_counts[item.category_id] += 1
            if item.is_cold_start:
                cold_count += 1

        max_cat = max(cat_counts.values(), default=0)
        distinct_cats = len(cat_counts)

        if invalid_sids > 0:
            issues.append(f"invalid_sids={invalid_sids}")
        if violations > 0:
            issues.append(f"constraint_violations={violations}")
        if max_cat > plan.max_per_category:
            issues.append(f"category_collapse(max={max_cat}>{plan.max_per_category})")
        if distinct_cats < plan.min_distinct_categories:
            issues.append(f"low_category_diversity({distinct_cats}<{plan.min_distinct_categories})")
        expected_cold = min(plan.min_cold_start_slots, available_cold_start_count)
        if plan.enable_cold_start_bridge and cold_count < expected_cold:
            issues.append(f"cold_start_underrepresented({cold_count}<{expected_cold})")

        return AuditResult(
            passed=len(issues) == 0,
            constraint_violations=violations,
            invalid_sids=invalid_sids,
            max_category_count=max_cat,
            distinct_categories=distinct_cats,
            cold_start_count=cold_count,
            issues=tuple(issues),
        )


@dataclass(frozen=True)
class RecommendationTrace:
    """Complete inspectable execution trace of one ``GenerativeRecAgent.recommend`` call."""

    user_id: int
    recommendations: tuple[DecodedCandidate, ...]
    intent_plan: IntentPlan
    tool_calls: tuple[str, ...]
    eligible_catalog_size: int
    cold_start_injected: int
    initial_audit: AuditResult
    final_audit: AuditResult
    reflected: bool
    stage_latencies_ms: dict[str, float]


class GenerativeRecAgent:
    """End-to-end agentic generative recommender integrating memory, tools, Trie, and GRPO."""

    def __init__(
        self,
        *,
        model: GenerativeRecTransformer,
        rq_vae: RQVAE,
        sid_index: SemanticIDIndex,
        trie: SemanticTrieProtocol,
        vocab: RecVocab,
        catalog: Sequence[CatalogItem],
        memory: UserPreferenceMemory | None = None,
        num_categories: int = 8,
    ) -> None:
        self.model = model
        self.rq_vae = rq_vae
        self.sid_index = sid_index
        self.trie = trie
        self.vocab = vocab
        self.catalog_by_id = {it.item_id: it for it in catalog}
        self.num_categories = num_categories
        self.memory = memory if memory is not None else UserPreferenceMemory()
        self.planner = IntentPlanner(vocab, num_categories=num_categories)
        self.tools = CatalogToolRegistry(
            catalog=catalog,
            rq_vae=rq_vae,
            sid_index=sid_index,
            trie=trie,
            vocab=vocab,
        )

    def _make_candidate_for_item(self, item_id: int, score: float) -> DecodedCandidate:
        toks = self.trie.tokens_for_item(item_id)
        raw_sid = self.sid_index.item_to_sid[item_id]
        return DecodedCandidate(
            item_id=item_id,
            sid_tokens=toks,
            raw_sid=raw_sid,
            score=float(score),
            token_log_probs=tuple(score / len(toks) for _ in toks),
            is_valid=True,
        )

    def recommend(
        self,
        user_or_session: int | UserSession,
        *,
        top_k: int = 10,
        beam_size: int = 16,
        query_embedding: np.ndarray | None = None,
        max_reflections: int = 1,
        persist_session: bool = False,
    ) -> RecommendationTrace:
        """Execute the full memory -> plan -> tool -> constrained decode -> audit/reflect loop."""
        t_start = time.perf_counter()
        tool_calls: list[str] = []

        # ── Stage 1: User Preference Memory Read ────────────────────────────────
        t0 = time.perf_counter()
        session: UserSession | None = None
        if isinstance(user_or_session, UserSession):
            session = user_or_session
            user_id = session.user_id
            if persist_session:
                self.memory.seed_from_session(session, self.catalog_by_id)
                profile = self.memory.extract_profile(
                    user_id,
                    self.catalog_by_id,
                    query_embedding=query_embedding
                    if query_embedding is not None
                    else session.query_embedding,
                )
            else:
                temp_mem = UserPreferenceMemory()
                temp_mem.seed_from_session(session, self.catalog_by_id)
                profile = temp_mem.extract_profile(
                    user_id,
                    self.catalog_by_id,
                    query_embedding=query_embedding
                    if query_embedding is not None
                    else session.query_embedding,
                )
        else:
            user_id = int(user_or_session)
            profile = self.memory.extract_profile(
                user_id, self.catalog_by_id, query_embedding=query_embedding
            )
        memory_ms = (time.perf_counter() - t0) * 1000.0

        # ── Stage 2: Intent Planning (<THINK>) ──────────────────────────────────
        t0 = time.perf_counter()
        intent_plan = self.planner.plan(
            profile,
            intent_mode_override=session.intent_mode if session is not None else None,
            secondary_category_hint=session.secondary_category if session is not None else None,
        )
        prompt_ids = build_session_prompt(
            profile.history_item_ids,
            self.sid_index,
            self.vocab,
            think_tokens=intent_plan.think_tokens,
        )
        plan_ms = (time.perf_counter() - t0) * 1000.0

        # ── Stage 3: Live Catalog Tool Filter + RQ-VAE Cold-Start Bridge ────────
        t0 = time.perf_counter()
        eligible = self.tools.filter_eligible_catalog(profile)
        tool_calls.append("filter_eligible_catalog")

        bridge = self.tools.cold_start_semantic_bridge(
            profile,
            eligible.allowed_item_ids,
            top_prefixes=6,
            max_candidates=max(5, intent_plan.min_cold_start_slots + 2),
        )
        tool_calls.append("cold_start_semantic_bridge")
        tool_filter_ms = (time.perf_counter() - t0) * 1000.0

        # ── Stage 4: Dynamic Prefix-Trie Constrained Generative Decode ──────────
        t0 = time.perf_counter()
        decoded = constrained_beam_search(
            self.model,
            prompt_ids,
            self.trie,
            self.vocab,
            beam_size=max(beam_size, top_k + 4),
            top_k=max(beam_size, top_k + 4),
            allowed_mask=eligible.allowed_mask,
            prefix_boost_tokens=bridge.prefix_boost_tokens,
            boost_weight=0.35,
        )

        # Calibrated semantic fusion with eligible cold-start candidates from RQ-VAE bridge
        base_top_score = decoded[0].score if decoded else 0.0
        merged_by_id: dict[int, DecodedCandidate] = {}
        for cand in decoded:
            if cand.is_valid and cand.item_id is not None and cand.item_id not in merged_by_id:
                merged_by_id[cand.item_id] = cand

        cold_injected = 0
        for rank, cold_iid in enumerate(bridge.candidate_item_ids):
            if cold_iid not in merged_by_id:
                sim_score = bridge.candidate_scores.get(cold_iid, 0.5)
                calibrated = base_top_score + 0.30 * (sim_score - 0.45) - 0.05 * rank
                merged_by_id[cold_iid] = self._make_candidate_for_item(cold_iid, calibrated)
                cold_injected += 1

        initial_slate = sorted(merged_by_id.values(), key=lambda c: c.score, reverse=True)[:top_k]
        decode_ms = (time.perf_counter() - t0) * 1000.0

        # ── Stage 5: Audit & Bounded Self-Reflection (max_reflections=1) ────────
        t0 = time.perf_counter()
        initial_audit = self.tools.audit_recommendations(
            initial_slate,
            profile,
            intent_plan,
            available_cold_start_count=len(bridge.candidate_item_ids),
            top_k=top_k,
        )
        tool_calls.append("audit_recommendations")

        final_slate = initial_slate
        final_audit = initial_audit
        reflected = False

        if not initial_audit.passed and max_reflections >= 1:
            reflected = True
            # Enforce category cap & cold-start coverage while preserving top relevance
            # across primary and secondary target categories before exploring a 3rd category.
            all_pool = sorted(merged_by_id.values(), key=lambda c: c.score, reverse=True)
            selected: list[DecodedCandidate] = []
            selected_ids: set[int] = set()
            cat_counts: Counter[int] = Counter()

            # Reserve top high-affinity bridged cold-start slots first (bounded by plan)
            target_cold = min(intent_plan.min_cold_start_slots, len(bridge.candidate_item_ids))
            for cold_iid in bridge.candidate_item_ids[:target_cold]:
                cand = merged_by_id.get(cold_iid)
                if cand is None or cand.item_id is None:
                    continue
                cat_id = self.catalog_by_id[cand.item_id].category_id
                if cat_counts[cat_id] < intent_plan.max_per_category:
                    selected.append(cand)
                    selected_ids.add(cand.item_id)
                    cat_counts[cat_id] += 1

            # Ensure secondary target category gets dedicated representation via dynamic Trie
            if len(intent_plan.target_categories) >= 2:
                sec_cat = intent_plan.target_categories[1]
                sec_eligible = self.tools.filter_eligible_catalog(
                    profile,
                    required_categories=(sec_cat,),
                    excluded_item_ids=selected_ids,
                )
                if sec_eligible.allowed_mask != 0:
                    sec_cands = constrained_beam_search(
                        self.model,
                        prompt_ids,
                        self.trie,
                        self.vocab,
                        beam_size=6,
                        top_k=4,
                        allowed_mask=sec_eligible.allowed_mask,
                    )
                    for cand in sec_cands:
                        if cand.item_id is not None and cand.item_id not in merged_by_id:
                            merged_by_id[cand.item_id] = cand
                            all_pool.append(cand)
                    all_pool.sort(key=lambda c: c.score, reverse=True)
                    # Add top 2 secondary-category items to prevent primary-only collapse
                    sec_added = 0
                    for cand in sec_cands:
                        if sec_added >= 2 or len(selected) >= top_k:
                            break
                        if cand.item_id is None or cand.item_id in selected_ids:
                            continue
                        if cat_counts[sec_cat] >= intent_plan.max_per_category:
                            break
                        selected.append(cand)
                        selected_ids.add(cand.item_id)
                        cat_counts[sec_cat] += 1
                        sec_added += 1

            # Fill from GRPO beam pool respecting per-category diversity cap
            for cand in all_pool:
                if len(selected) >= top_k:
                    break
                if cand.item_id is None or cand.item_id in selected_ids:
                    continue
                cat_id = self.catalog_by_id[cand.item_id].category_id
                if cat_counts[cat_id] >= intent_plan.max_per_category:
                    continue
                selected.append(cand)
                selected_ids.add(cand.item_id)
                cat_counts[cat_id] += 1

            # If distinct categories still below target or slate incomplete, re-decode with
            # over-represented categories masked out inside the dynamic Prefix-Trie!
            need_more_diversity = (
                len(cat_counts) < intent_plan.min_distinct_categories or len(selected) < top_k
            )
            if need_more_diversity:
                over_cats = set(cat_counts.keys())
                div_eligible = self.tools.filter_eligible_catalog(
                    profile,
                    excluded_categories=over_cats,
                    excluded_item_ids=selected_ids,
                )
                tool_calls.append("filter_eligible_catalog[reflect]")
                if div_eligible.allowed_mask != 0:
                    div_cands = constrained_beam_search(
                        self.model,
                        prompt_ids,
                        self.trie,
                        self.vocab,
                        beam_size=6,
                        top_k=3,
                        allowed_mask=div_eligible.allowed_mask,
                    )
                    for cand in div_cands:
                        if cand.item_id is None or cand.item_id in selected_ids:
                            continue
                        cat_id = self.catalog_by_id[cand.item_id].category_id
                        if len(selected) < top_k:
                            selected.append(cand)
                            selected_ids.add(cand.item_id)
                            cat_counts[cat_id] += 1
                        elif len(cat_counts) < intent_plan.min_distinct_categories:
                            # Swap only the lowest-ranked non-cold tail slot from largest category
                            swap_idx: int | None = None
                            for idx in range(len(selected) - 1, -1, -1):
                                prev_id = selected[idx].item_id
                                if prev_id is None:
                                    continue
                                prev_item = self.catalog_by_id[prev_id]
                                if (
                                    not prev_item.is_cold_start
                                    and cat_counts[prev_item.category_id] >= 3
                                ):
                                    swap_idx = idx
                                    break
                            if swap_idx is not None:
                                dropped_id = selected[swap_idx].item_id
                                assert dropped_id is not None
                                dropped_cat = self.catalog_by_id[dropped_id].category_id
                                cat_counts[dropped_cat] -= 1
                                selected_ids.discard(dropped_id)
                                selected[swap_idx] = cand
                                selected_ids.add(cand.item_id)
                                cat_counts[cat_id] += 1

            # Final top-up if still < top_k (guarantee full top-K valid compliant list)
            for cand in all_pool:
                if len(selected) >= top_k:
                    break
                if cand.item_id is not None and cand.item_id not in selected_ids:
                    selected.append(cand)
                    selected_ids.add(cand.item_id)

            final_slate = selected[:top_k]
            final_audit = self.tools.audit_recommendations(
                final_slate,
                profile,
                intent_plan,
                available_cold_start_count=len(bridge.candidate_item_ids),
                top_k=top_k,
            )
            tool_calls.append("audit_recommendations[reflect]")

        audit_reflect_ms = (time.perf_counter() - t0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RecommendationTrace(
            user_id=user_id,
            recommendations=tuple(final_slate),
            intent_plan=intent_plan,
            tool_calls=tuple(tool_calls),
            eligible_catalog_size=len(eligible.allowed_item_ids),
            cold_start_injected=cold_injected,
            initial_audit=initial_audit,
            final_audit=final_audit,
            reflected=reflected,
            stage_latencies_ms={
                "memory_ms": round(memory_ms, 4),
                "plan_ms": round(plan_ms, 4),
                "tool_filter_ms": round(tool_filter_ms, 4),
                "decode_ms": round(decode_ms, 4),
                "audit_reflect_ms": round(audit_reflect_ms, 4),
                "total_ms": round(total_ms, 4),
            },
        )
