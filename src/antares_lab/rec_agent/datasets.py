"""Offline deterministic recommendation benchmark and standard public dataset adapters.

Provides:
  - ``StructuredRecBenchmark``: zero-network, deterministic multi-intent catalog and
    session generator with explicit cold-start holdouts, live inventory flags, user
    budget constraints, and explicit negative feedback.
  - ``MovieLensAdapter``: local file adapter for MovieLens CSV (``movies.csv`` +
    ``ratings.csv``) and 100K tab/pipe (``u.item`` + ``u.data``) datasets.
  - ``AmazonReviewsAdapter``: local file adapter for Amazon Reviews JSONL
    (``reviews.jsonl`` + ``meta.jsonl``) datasets.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CATEGORY_NAMES: tuple[str, ...] = (
    "Audio & Hi-Fi",
    "Compute & Peripherals",
    "Photography",
    "Smart Home",
    "Outdoor Gear",
    "Reading & Stationery",
    "Fitness & Recovery",
    "Workspace & Lighting",
)

PRICE_TIER_RANGES: tuple[tuple[float, float], ...] = (
    (18.0, 48.0),
    (60.0, 145.0),
    (165.0, 360.0),
)

BUDGET_TIER_CAPS: tuple[float, ...] = (55.0, 155.0, 420.0)


@dataclass(frozen=True)
class CatalogItem:
    """Single item in a recommendation catalog with content features and live metadata."""

    item_id: int
    title: str
    category_id: int
    category_name: str
    subcluster_id: int
    price: float
    price_tier: int
    in_stock: bool
    is_cold_start: bool
    popularity_score: float
    embedding: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UserSession:
    """Single user recommendation context with history, constraints, and ground truth."""

    user_id: int
    session_id: str
    history_item_ids: tuple[int, ...]
    disliked_item_ids: tuple[int, ...]
    blocked_categories: tuple[int, ...]
    budget_tier: int
    budget_cap: float
    primary_category: int
    secondary_category: int
    intent_mode: str
    query_embedding: np.ndarray
    sft_target_item_id: int
    relevant_item_ids: tuple[int, ...]
    relevant_cold_start_ids: tuple[int, ...]


@dataclass(frozen=True)
class RecDatasetSplit:
    """Unified dataset container consumed by RQ-VAE, SFT, GRPO, and Rec-Agent."""

    catalog: list[CatalogItem]
    catalog_by_id: dict[int, CatalogItem]
    embeddings: np.ndarray
    train_sessions: list[UserSession]
    val_sessions: list[UserSession]
    test_sessions: list[UserSession]
    category_names: tuple[str, ...]
    cold_start_item_ids: frozenset[int]
    warm_item_ids: frozenset[int]
    dataset_name: str

    @property
    def num_items(self) -> int:
        return len(self.catalog)

    @property
    def num_categories(self) -> int:
        return len(self.category_names)

    @property
    def embed_dim(self) -> int:
        return int(self.embeddings.shape[1])


@dataclass(frozen=True)
class StructuredBenchmarkConfig:
    """Configuration for the deterministic offline ``StructuredRecBenchmark``."""

    num_items: int = 384
    num_categories: int = 8
    subclusters_per_category: int = 4
    embed_dim: int = 64
    cold_start_ratio: float = 0.20
    out_of_stock_ratio: float = 0.16
    num_train_sessions: int = 1200
    num_val_sessions: int = 160
    num_test_sessions: int = 220
    history_len: int = 6
    max_relevant_items: int = 12
    seed: int = 42


def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _deterministic_text_embedding(text: str, dim: int) -> np.ndarray:
    """Map arbitrary item text/tags into a deterministic dense L2-normalized vector."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [
        tok.strip().lower() for tok in text.replace("|", " ").replace("/", " ").split() if tok
    ]
    if not tokens:
        tokens = ["default"]
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        for k in range(4):
            idx = int.from_bytes(digest[k * 4 : k * 4 + 2], "little") % dim
            sign = 1.0 if (digest[k * 4 + 2] & 1) == 0 else -1.0
            weight = 0.5 + (digest[k * 4 + 3] / 255.0)
            vec[idx] += sign * weight
    return _l2_normalize(vec)


class StructuredRecBenchmark:
    """Deterministic multi-intent recommendation benchmark with realistic cold-start & constraints.

    Catalog structure:
      - ``num_categories`` top-level categories, each split into ``subclusters_per_category``
        micro-clusters.
      - Multimodal content embeddings combine well-separated category prototypes, sub-cluster
        residuals, price-tier attributes, and item-level fine features so Residual-Quantized
        Semantic IDs naturally align coarse-to-fine hierarchy.
      - ``cold_start_ratio`` of items are held out strictly from SFT interaction logs and
        historical targets, while remaining eligible and in-stock for semantic-prefix
        discovery and agentic cold-start bridging.
      - Logged SFT next-click targets reflect warm-only exposure/popularity bias and historical
        availability (some logged warm items become out-of-stock, exceed live budget caps, or
        appear in recent dislikes), whereas ground-truth evaluation relevance reflects true
        user satisfaction under live runtime constraints and fresh cold-start discovery.
    """

    def __init__(self, config: StructuredBenchmarkConfig | None = None) -> None:
        self.config = config if config is not None else StructuredBenchmarkConfig()

    def build(self) -> RecDatasetSplit:
        """Generate the complete deterministic catalog and train/val/test session splits."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        num_cats = cfg.num_categories
        sub_per_cat = cfg.subclusters_per_category
        dim = cfg.embed_dim
        cat_names = tuple(
            DEFAULT_CATEGORY_NAMES[i] if i < len(DEFAULT_CATEGORY_NAMES) else f"Category {i}"
            for i in range(num_cats)
        )

        # Build orthonormal-ish category prototypes, subcluster residuals, and price directions
        raw_basis = rng.standard_normal((dim, dim)).astype(np.float64)
        q_mat, _ = np.linalg.qr(raw_basis)
        cat_protos = q_mat[:num_cats].astype(np.float32)  # (C, D)

        sub_protos = np.zeros((num_cats, sub_per_cat, dim), dtype=np.float32)
        for c in range(num_cats):
            for s in range(sub_per_cat):
                base_idx = num_cats + (c * sub_per_cat + s) % max(1, dim - num_cats - 6)
                v = q_mat[base_idx].astype(np.float32)
                noise = rng.standard_normal(dim).astype(np.float32) * 0.15
                sub_protos[c, s] = _l2_normalize(v + noise)

        price_protos = q_mat[dim - 3 : dim].astype(np.float32)  # (3, D)

        num_clusters = num_cats * sub_per_cat
        catalog: list[CatalogItem] = []
        cluster_warm_items: dict[tuple[int, int], list[int]] = defaultdict(list)
        cluster_cold_items: dict[tuple[int, int], list[int]] = defaultdict(list)
        cat_warm_items: dict[int, list[int]] = defaultdict(list)

        for item_id in range(cfg.num_items):
            cluster_idx = item_id % num_clusters
            cat_id = cluster_idx // sub_per_cat
            sub_id = cluster_idx % sub_per_cat
            rank_in_cluster = item_id // num_clusters
            cluster_total = (cfg.num_items - cluster_idx + num_clusters - 1) // num_clusters

            # Deterministic cold-start holdout (~cold_start_ratio per micro-cluster, at least 2)
            num_cold_in_cluster = max(2, round(cluster_total * cfg.cold_start_ratio))
            is_cold = rank_in_cluster >= (cluster_total - num_cold_in_cluster)

            # Balanced price tiers across both warm and cold items in every micro-cluster
            price_tier = int((rank_in_cluster + cat_id + sub_id) % 3)
            lo_p, hi_p = PRICE_TIER_RANGES[price_tier]
            price = round(float(rng.uniform(lo_p, hi_p)), 2)

            # Fresh cold-start arrivals are in stock; a realistic fraction of warm items are OOS
            if is_cold:
                in_stock = True
                popularity = float(rng.uniform(0.05, 0.15))
            else:
                # Skew popularity so popular warm items also occasionally suffer stockouts
                popularity = float(np.clip(rng.pareto(a=2.4) * 0.28 + 0.12, 0.10, 1.0))
                in_stock = bool(rng.random() >= cfg.out_of_stock_ratio)

            # Construct structured 64-d multimodal embedding
            fine_attr = rng.standard_normal(dim).astype(np.float32) * 0.22
            raw_emb = (
                2.30 * cat_protos[cat_id]
                + 1.15 * sub_protos[cat_id, sub_id]
                + 0.48 * price_protos[price_tier]
                + fine_attr
            )
            emb = _l2_normalize(raw_emb)

            tier_label = ("Value", "Standard", "Pro")[price_tier]
            freshness = "New" if is_cold else "Core"
            title = f"{cat_names[cat_id]} {freshness}-{sub_id + 1} {tier_label} #{item_id:03d}"

            item = CatalogItem(
                item_id=item_id,
                title=title,
                category_id=cat_id,
                category_name=cat_names[cat_id],
                subcluster_id=sub_id,
                price=price,
                price_tier=price_tier,
                in_stock=in_stock,
                is_cold_start=is_cold,
                popularity_score=popularity,
                embedding=emb,
                metadata={"tier_label": tier_label, "cluster_idx": cluster_idx},
            )
            catalog.append(item)
            if is_cold:
                cluster_cold_items[(cat_id, sub_id)].append(item_id)
            else:
                cluster_warm_items[(cat_id, sub_id)].append(item_id)
                cat_warm_items[cat_id].append(item_id)

        catalog_by_id = {it.item_id: it for it in catalog}
        embeddings = np.stack([it.embedding for it in catalog], axis=0).astype(np.float32)
        warm_ids = frozenset(it.item_id for it in catalog if not it.is_cold_start)
        cold_ids = frozenset(it.item_id for it in catalog if it.is_cold_start)

        def _generate_sessions(
            split_name: str,
            count: int,
            user_offset: int,
            session_rng: np.random.Generator,
        ) -> list[UserSession]:
            sessions: list[UserSession] = []
            for idx in range(count):
                user_id = user_offset + idx
                primary_cat = int(session_rng.integers(0, num_cats))
                primary_sub = int(session_rng.integers(0, sub_per_cat))

                sec_offset = int(session_rng.integers(1, num_cats))
                secondary_cat = (primary_cat + sec_offset) % num_cats
                secondary_sub = int(session_rng.integers(0, sub_per_cat))

                # User budget tier (weighted toward low & mid so budget constraints bite)
                budget_tier = int(session_rng.choice([0, 1, 2], p=[0.42, 0.38, 0.20]))
                budget_cap = BUDGET_TIER_CAPS[budget_tier]

                # User intent mode
                intent_mode = str(
                    session_rng.choice(["exploit", "explore", "coldstart"], p=[0.40, 0.35, 0.25])
                )

                # Optional blocked category (never primary or secondary)
                remaining_cats = [
                    c for c in range(num_cats) if c not in (primary_cat, secondary_cat)
                ]
                blocked_cats: tuple[int, ...] = ()
                if remaining_cats and session_rng.random() < 0.35:
                    blocked_cats = (int(session_rng.choice(remaining_cats)),)

                # Build chronological warm interaction history (strictly warm items only):
                # Early turns (0..1) reflect a prior drifted category, while recent turns
                # reflect the user's active primary & secondary intent — rewarding sequential
                # attention over bag-of-items co-visitation.
                prim_warm = list(cluster_warm_items[(primary_cat, primary_sub)])
                sec_warm = list(cluster_warm_items[(secondary_cat, secondary_sub)])
                prim_cat_warm = list(cat_warm_items[primary_cat])

                drift_candidates = [
                    c
                    for c in range(num_cats)
                    if c not in (primary_cat, secondary_cat) and c not in blocked_cats
                ]
                history: list[int] = []
                if drift_candidates and cfg.history_len >= 5:
                    drift_cat = int(session_rng.choice(drift_candidates))
                    drift_pool = list(cat_warm_items[drift_cat])
                    if len(drift_pool) >= 2:
                        chosen_drift = session_rng.choice(drift_pool, size=2, replace=False)
                        history.extend(int(i) for i in chosen_drift)

                remaining_slots = cfg.history_len - len(history)
                n_sec = min(1, remaining_slots)
                if n_sec > 0 and sec_warm:
                    chosen_sec = session_rng.choice(sec_warm, size=n_sec, replace=False)
                    history.extend(int(i) for i in chosen_sec)

                n_prim = cfg.history_len - len(history)
                prim_pool = prim_warm if len(prim_warm) >= n_prim else prim_cat_warm
                if n_prim > 0 and prim_pool:
                    prim_weights = np.array(
                        [catalog_by_id[i].popularity_score + 0.1 for i in prim_pool],
                        dtype=np.float64,
                    )
                    prim_weights /= prim_weights.sum()
                    chosen_prim = session_rng.choice(
                        prim_pool,
                        size=min(n_prim, len(prim_pool)),
                        replace=False,
                        p=prim_weights,
                    )
                    history.extend(int(i) for i in chosen_prim)

                history_tuple = tuple(history)
                history_set = set(history_tuple)

                # Explicit dislikes: 2 warm items in primary/secondary categories not in history
                dislike_pool = [
                    i
                    for i in (prim_cat_warm + cat_warm_items[secondary_cat])
                    if i not in history_set
                ]
                disliked: tuple[int, ...] = ()
                if dislike_pool:
                    n_dis = min(2, len(dislike_pool))
                    dis_weights = np.array(
                        [catalog_by_id[i].popularity_score + 0.05 for i in dislike_pool],
                        dtype=np.float64,
                    )
                    dis_weights /= dis_weights.sum()
                    chosen_dis = session_rng.choice(
                        dislike_pool, size=n_dis, replace=False, p=dis_weights
                    )
                    disliked = tuple(int(i) for i in chosen_dis)
                disliked_set = set(disliked)

                # Logged SFT target: warm item correlated with historical user budget & intent,
                # yet still affected by realistic exposure/popularity bias, post-log stockouts,
                # late dislikes, and zero cold-start coverage (strictly warm items only).
                explore_prob = 0.42 if intent_mode == "explore" else 0.18
                if session_rng.random() >= explore_prob:
                    sft_pool = [i for i in prim_warm if i not in history_set]
                    if not sft_pool:
                        sft_pool = [i for i in prim_cat_warm if i not in history_set]
                else:
                    sft_pool = [i for i in sec_warm if i not in history_set]
                if not sft_pool:
                    sft_pool = [i for i in warm_ids if i not in history_set]

                # Soft budget affinity in historical logs (noisy: ~30% over-budget / OOS exposure)
                raw_sft_w = []
                for iid in sft_pool:
                    it = catalog_by_id[iid]
                    pop_w = (it.popularity_score + 0.08) ** 1.35
                    budget_mult = 2.4 if it.price <= budget_cap else 0.65
                    raw_sft_w.append(pop_w * budget_mult)
                sft_weights = np.asarray(raw_sft_w, dtype=np.float64)
                sft_weights /= sft_weights.sum()
                sft_target = int(session_rng.choice(sft_pool, p=sft_weights))

                # User true latent query vector (primary + secondary + budget tier)
                sec_mix = 0.45 if intent_mode == "explore" else 0.28
                raw_query = (
                    (1.0 - sec_mix)
                    * (2.2 * cat_protos[primary_cat] + 1.15 * sub_protos[primary_cat, primary_sub])
                    + sec_mix
                    * (
                        2.2 * cat_protos[secondary_cat]
                        + 1.15 * sub_protos[secondary_cat, secondary_sub]
                    )
                    + 0.45 * price_protos[budget_tier]
                )
                query_emb = _l2_normalize(raw_query)

                # Ground-truth relevant items: eligible items matching primary/secondary clusters
                eligible_scores: list[tuple[float, int, bool]] = []
                for it in catalog:
                    if not it.in_stock:
                        continue
                    if it.price > budget_cap:
                        continue
                    if it.item_id in history_set or it.item_id in disliked_set:
                        continue
                    if it.category_id in blocked_cats:
                        continue

                    sim = float(np.dot(query_emb, it.embedding))
                    cluster_bonus = 0.0
                    if it.category_id == primary_cat and it.subcluster_id == primary_sub:
                        cluster_bonus = 0.55
                    elif it.category_id == secondary_cat and it.subcluster_id == secondary_sub:
                        cluster_bonus = 0.48 if intent_mode == "explore" else 0.36
                    elif it.category_id == primary_cat:
                        cluster_bonus = 0.22
                    elif it.category_id == secondary_cat:
                        cluster_bonus = 0.18

                    cold_bonus = 0.18 if (it.is_cold_start and cluster_bonus >= 0.35) else 0.0
                    if intent_mode == "coldstart" and it.is_cold_start and cluster_bonus >= 0.20:
                        cold_bonus += 0.15

                    total_score = sim + cluster_bonus + cold_bonus
                    if cluster_bonus >= 0.18:
                        eligible_scores.append((total_score, it.item_id, it.is_cold_start))

                eligible_scores.sort(key=lambda t: t[0], reverse=True)

                # Guarantee balanced representation of both matching warm and matching cold items
                chosen_rel: list[int] = []
                chosen_cold: list[int] = []
                cold_candidates = [iid for _, iid, is_c in eligible_scores if is_c]
                warm_candidates = [iid for _, iid, is_c in eligible_scores if not is_c]

                target_cold = 4 if intent_mode == "coldstart" else 3
                for iid in cold_candidates[:target_cold]:
                    chosen_rel.append(iid)
                    chosen_cold.append(iid)
                for iid in warm_candidates:
                    if len(chosen_rel) >= cfg.max_relevant_items:
                        break
                    chosen_rel.append(iid)
                for iid in cold_candidates[target_cold:]:
                    if len(chosen_rel) >= cfg.max_relevant_items:
                        break
                    chosen_rel.append(iid)
                    chosen_cold.append(iid)

                sessions.append(
                    UserSession(
                        user_id=user_id,
                        session_id=f"{split_name}_{idx:05d}",
                        history_item_ids=history_tuple,
                        disliked_item_ids=disliked,
                        blocked_categories=blocked_cats,
                        budget_tier=budget_tier,
                        budget_cap=budget_cap,
                        primary_category=primary_cat,
                        secondary_category=secondary_cat,
                        intent_mode=intent_mode,
                        query_embedding=query_emb,
                        sft_target_item_id=sft_target,
                        relevant_item_ids=tuple(chosen_rel),
                        relevant_cold_start_ids=tuple(chosen_cold),
                    )
                )
            return sessions

        train_sessions = _generate_sessions(
            "train", cfg.num_train_sessions, 0, np.random.default_rng(cfg.seed + 101)
        )
        val_sessions = _generate_sessions(
            "val",
            cfg.num_val_sessions,
            cfg.num_train_sessions,
            np.random.default_rng(cfg.seed + 202),
        )
        test_sessions = _generate_sessions(
            "test",
            cfg.num_test_sessions,
            cfg.num_train_sessions + cfg.num_val_sessions,
            np.random.default_rng(cfg.seed + 303),
        )

        return RecDatasetSplit(
            catalog=catalog,
            catalog_by_id=catalog_by_id,
            embeddings=embeddings,
            train_sessions=train_sessions,
            val_sessions=val_sessions,
            test_sessions=test_sessions,
            category_names=cat_names,
            cold_start_item_ids=cold_ids,
            warm_item_ids=warm_ids,
            dataset_name="structured_rec_benchmark",
        )


class MovieLensAdapter:
    """Offline file adapter for MovieLens CSV (``movies.csv`` + ``ratings.csv``) and 100K formats.

    Parses local files into the unified ``RecDatasetSplit`` contract without network calls.
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        embed_dim: int = 64,
        min_history_len: int = 3,
        max_history_len: int = 8,
        positive_rating_threshold: float = 3.5,
        dislike_rating_threshold: float = 2.0,
        cold_start_ratio: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.embed_dim = embed_dim
        self.min_history_len = min_history_len
        self.max_history_len = max_history_len
        self.positive_rating_threshold = positive_rating_threshold
        self.dislike_rating_threshold = dislike_rating_threshold
        self.cold_start_ratio = cold_start_ratio
        self.seed = seed

    def load(self) -> RecDatasetSplit:
        """Load MovieLens files from ``data_dir`` and build chronological leave-one-out splits."""
        movies_csv = self.data_dir / "movies.csv"
        ratings_csv = self.data_dir / "ratings.csv"
        u_item = self.data_dir / "u.item"
        u_data = self.data_dir / "u.data"

        if movies_csv.exists() and ratings_csv.exists():
            raw_items = self._read_movies_csv(movies_csv)
            raw_interactions = self._read_ratings_csv(ratings_csv)
        elif u_item.exists() and u_data.exists():
            raw_items = self._read_u_item(u_item)
            raw_interactions = self._read_u_data(u_data)
        else:
            raise FileNotFoundError(
                f"Expected (movies.csv, ratings.csv) or (u.item, u.data) inside {self.data_dir}."
            )

        return _build_split_from_interactions(
            raw_items=raw_items,
            raw_interactions=raw_interactions,
            dataset_name="movielens",
            embed_dim=self.embed_dim,
            min_history_len=self.min_history_len,
            max_history_len=self.max_history_len,
            positive_threshold=self.positive_rating_threshold,
            dislike_threshold=self.dislike_rating_threshold,
            cold_start_ratio=self.cold_start_ratio,
            seed=self.seed,
        )

    @staticmethod
    def _read_movies_csv(path: Path) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                genres_raw = row.get("genres", "Unknown")
                genres = [g.strip() for g in genres_raw.split("|") if g.strip()]
                items.append(
                    {
                        "raw_id": str(row["movieId"]),
                        "title": row.get("title", f"Movie {row['movieId']}"),
                        "category": genres[0] if genres else "Unknown",
                        "tags": " ".join(genres),
                        "price": 12.0 + (abs(hash(row["movieId"])) % 15),
                    }
                )
        return items

    @staticmethod
    def _read_ratings_csv(path: Path) -> list[tuple[str, str, float, float]]:
        rows: list[tuple[str, str, float, float]] = []
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rows.append(
                    (
                        str(row["userId"]),
                        str(row["movieId"]),
                        float(row["rating"]),
                        float(row.get("timestamp", 0.0)),
                    )
                )
        return rows

    @staticmethod
    def _read_u_item(path: Path) -> list[dict[str, Any]]:
        genre_names = [
            "Unknown",
            "Action",
            "Adventure",
            "Animation",
            "Children",
            "Comedy",
            "Crime",
            "Documentary",
            "Drama",
            "Fantasy",
            "Film-Noir",
            "Horror",
            "Musical",
            "Mystery",
            "Romance",
            "Sci-Fi",
            "Thriller",
            "War",
            "Western",
        ]
        items: list[dict[str, Any]] = []
        with path.open("r", encoding="latin-1") as fh:
            for line in fh:
                parts = line.strip().split("|")
                if len(parts) < 5:
                    continue
                raw_id = parts[0]
                title = parts[1]
                flags = parts[5:]
                genres = [
                    genre_names[i]
                    for i, flag in enumerate(flags[: len(genre_names)])
                    if flag == "1"
                ]
                primary_genre = genres[0] if genres else "Unknown"
                items.append(
                    {
                        "raw_id": raw_id,
                        "title": title,
                        "category": primary_genre,
                        "tags": " ".join(genres),
                        "price": 15.0 + (int(raw_id) % 20 if raw_id.isdigit() else 5.0),
                    }
                )
        return items

    @staticmethod
    def _read_u_data(path: Path) -> list[tuple[str, str, float, float]]:
        rows: list[tuple[str, str, float, float]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split("\t")
                if len(parts) < 4:
                    parts = line.strip().split()
                if len(parts) < 4:
                    continue
                rows.append((parts[0], parts[1], float(parts[2]), float(parts[3])))
        return rows


class AmazonReviewsAdapter:
    """Offline file adapter for standard Amazon Reviews JSONL (``reviews.jsonl`` + ``meta.jsonl``)."""

    def __init__(
        self,
        reviews_path: str | Path,
        meta_path: str | Path | None = None,
        *,
        embed_dim: int = 64,
        min_history_len: int = 3,
        max_history_len: int = 8,
        positive_rating_threshold: float = 3.5,
        dislike_rating_threshold: float = 2.0,
        cold_start_ratio: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.reviews_path = Path(reviews_path)
        self.meta_path = Path(meta_path) if meta_path is not None else None
        self.embed_dim = embed_dim
        self.min_history_len = min_history_len
        self.max_history_len = max_history_len
        self.positive_rating_threshold = positive_rating_threshold
        self.dislike_rating_threshold = dislike_rating_threshold
        self.cold_start_ratio = cold_start_ratio
        self.seed = seed

    def load(self) -> RecDatasetSplit:
        """Load Amazon Reviews JSONL files and return a ``RecDatasetSplit``."""
        if not self.reviews_path.exists():
            raise FileNotFoundError(f"Reviews JSONL not found: {self.reviews_path}")

        meta_map: dict[str, dict[str, Any]] = {}
        if self.meta_path is not None and self.meta_path.exists():
            with self.meta_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    asin = str(obj.get("parent_asin") or obj.get("asin") or "")
                    if not asin:
                        continue
                    cat = _extract_amazon_category(obj)
                    price = _parse_price(obj.get("price"), default=49.0)
                    meta_map[asin] = {
                        "raw_id": asin,
                        "title": str(obj.get("title") or f"Item {asin}"),
                        "category": cat,
                        "tags": f"{cat} {obj.get('store', '')} {obj.get('brand', '')}".strip(),
                        "price": price,
                    }

        raw_interactions: list[tuple[str, str, float, float]] = []
        with self.reviews_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                uid = str(obj.get("user_id") or obj.get("reviewerID") or "")
                asin = str(obj.get("parent_asin") or obj.get("asin") or "")
                if not uid or not asin:
                    continue
                rating = float(obj.get("rating", obj.get("overall", 4.0)))
                ts = float(obj.get("timestamp", obj.get("unixReviewTime", 0.0)))
                raw_interactions.append((uid, asin, rating, ts))
                if asin not in meta_map:
                    meta_map[asin] = {
                        "raw_id": asin,
                        "title": f"Product {asin}",
                        "category": "General",
                        "tags": "General",
                        "price": 45.0,
                    }

        return _build_split_from_interactions(
            raw_items=list(meta_map.values()),
            raw_interactions=raw_interactions,
            dataset_name="amazon_reviews",
            embed_dim=self.embed_dim,
            min_history_len=self.min_history_len,
            max_history_len=self.max_history_len,
            positive_threshold=self.positive_rating_threshold,
            dislike_threshold=self.dislike_rating_threshold,
            cold_start_ratio=self.cold_start_ratio,
            seed=self.seed,
        )


def _extract_amazon_category(meta_obj: dict[str, Any]) -> str:
    main_cat = meta_obj.get("main_category")
    if isinstance(main_cat, str) and main_cat.strip():
        return main_cat.strip()
    cats = meta_obj.get("categories") or meta_obj.get("category")
    if isinstance(cats, list) and cats:
        first = cats[0]
        if isinstance(first, list) and first:
            return str(first[0]).strip()
        if isinstance(first, str) and first.strip():
            return first.strip()
    return "General"


def _parse_price(raw_price: Any, default: float = 49.0) -> float:
    if isinstance(raw_price, (int, float)) and raw_price > 0:
        return float(raw_price)
    if isinstance(raw_price, str):
        cleaned = raw_price.strip().replace("$", "").replace(",", "")
        if "-" in cleaned:
            cleaned = cleaned.split("-")[0].strip()
        try:
            val = float(cleaned)
            if val > 0:
                return val
        except ValueError:
            pass
    return default


def _build_split_from_interactions(
    *,
    raw_items: list[dict[str, Any]],
    raw_interactions: list[tuple[str, str, float, float]],
    dataset_name: str,
    embed_dim: int,
    min_history_len: int,
    max_history_len: int,
    positive_threshold: float,
    dislike_threshold: float,
    cold_start_ratio: float,
    seed: int,
) -> RecDatasetSplit:
    """Convert normalized raw items and interactions into a ``RecDatasetSplit``."""
    rng = np.random.default_rng(seed)
    sorted_raw_items = sorted(raw_items, key=lambda x: str(x["raw_id"]))

    cat_names_unique = sorted({str(it["category"]) for it in sorted_raw_items})
    cat_to_id = {name: idx for idx, name in enumerate(cat_names_unique)}

    raw_to_int: dict[str, int] = {}
    interaction_counts: dict[str, int] = defaultdict(int)
    for _, raw_iid, _, _ in raw_interactions:
        interaction_counts[raw_iid] += 1

    max_count = max(interaction_counts.values(), default=1)
    # Identify least-interacted tail items as cold-start items
    items_by_freq = sorted(
        sorted_raw_items, key=lambda it: (interaction_counts[str(it["raw_id"])], str(it["raw_id"]))
    )
    num_cold = max(1, round(len(items_by_freq) * cold_start_ratio)) if items_by_freq else 0
    cold_raw_ids = {str(it["raw_id"]) for it in items_by_freq[:num_cold]}

    catalog: list[CatalogItem] = []
    for idx, it in enumerate(sorted_raw_items):
        raw_id = str(it["raw_id"])
        raw_to_int[raw_id] = idx
        cat_name = str(it["category"])
        cat_id = cat_to_id[cat_name]
        price = float(it.get("price", 45.0))
        if price <= BUDGET_TIER_CAPS[0]:
            price_tier = 0
        elif price <= BUDGET_TIER_CAPS[1]:
            price_tier = 1
        else:
            price_tier = 2

        emb = _deterministic_text_embedding(
            f"{cat_name} {it.get('title', '')} {it.get('tags', '')}",
            dim=embed_dim,
        )
        pop = float(interaction_counts[raw_id] / max(1, max_count))
        is_cold = raw_id in cold_raw_ids
        catalog.append(
            CatalogItem(
                item_id=idx,
                title=str(it.get("title", f"Item {idx}")),
                category_id=cat_id,
                category_name=cat_name,
                subcluster_id=idx % 4,
                price=round(price, 2),
                price_tier=price_tier,
                in_stock=True,
                is_cold_start=is_cold,
                popularity_score=max(0.05, pop),
                embedding=emb,
                metadata={"raw_id": raw_id},
            )
        )

    catalog_by_id = {it.item_id: it for it in catalog}
    embeddings = (
        np.stack([it.embedding for it in catalog], axis=0).astype(np.float32)
        if catalog
        else np.zeros((0, embed_dim), dtype=np.float32)
    )

    user_events: dict[str, list[tuple[float, int, float]]] = defaultdict(list)
    for raw_uid, raw_iid, rating, ts in raw_interactions:
        if raw_iid in raw_to_int:
            user_events[raw_uid].append((ts, raw_to_int[raw_iid], rating))

    train_sessions: list[UserSession] = []
    val_sessions: list[UserSession] = []
    test_sessions: list[UserSession] = []

    for u_idx, raw_uid in enumerate(sorted(user_events.keys())):
        events = sorted(user_events[raw_uid], key=lambda t: (t[0], t[1]))
        positives = [iid for _, iid, r in events if r >= positive_threshold]
        dislikes = tuple(dict.fromkeys(iid for _, iid, r in events if r <= dislike_threshold))

        # Deduplicate preserving chronological order
        dedup_pos = list(dict.fromkeys(positives))
        if len(dedup_pos) < min_history_len + 1:
            continue

        def _make_session(
            hist_slice: list[int],
            target_id: int,
            split_tag: str,
            extra_rel: list[int],
            user_id: int = u_idx,
            user_dislikes: tuple[int, ...] = dislikes,
        ) -> UserSession:
            trimmed = tuple(hist_slice[-max_history_len:])
            cat_counts: dict[int, int] = defaultdict(int)
            prices: list[float] = []
            for hi in trimmed:
                cat_counts[catalog_by_id[hi].category_id] += 1
                prices.append(catalog_by_id[hi].price)

            ranked_cats = sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            prim_cat = ranked_cats[0][0]
            sec_cat = (
                ranked_cats[1][0]
                if len(ranked_cats) > 1
                else (prim_cat + 1) % max(1, len(cat_names_unique))
            )

            max_price = max(prices) if prices else 155.0
            if max_price <= BUDGET_TIER_CAPS[0]:
                b_tier, b_cap = 0, BUDGET_TIER_CAPS[0]
            elif max_price <= BUDGET_TIER_CAPS[1]:
                b_tier, b_cap = 1, BUDGET_TIER_CAPS[1]
            else:
                b_tier, b_cap = 2, max(BUDGET_TIER_CAPS[2], max_price * 1.25)

            q_emb = _l2_normalize(np.mean([catalog_by_id[hi].embedding for hi in trimmed], axis=0))
            rel_ids = tuple(dict.fromkeys([target_id, *extra_rel]))
            cold_rel = tuple(iid for iid in rel_ids if catalog_by_id[iid].is_cold_start)
            return UserSession(
                user_id=user_id,
                session_id=f"{dataset_name}_{split_tag}_{user_id}",
                history_item_ids=trimmed,
                disliked_item_ids=user_dislikes,
                blocked_categories=(),
                budget_tier=b_tier,
                budget_cap=b_cap,
                primary_category=prim_cat,
                secondary_category=sec_cat,
                intent_mode="exploit",
                query_embedding=q_emb,
                sft_target_item_id=target_id,
                relevant_item_ids=rel_ids,
                relevant_cold_start_ids=cold_rel,
            )

        # Chronological leave-one-out: last item -> test, second-to-last -> val, earlier -> train
        if len(dedup_pos) >= min_history_len + 3:
            test_sessions.append(_make_session(dedup_pos[:-1], dedup_pos[-1], "test", []))
            val_sessions.append(
                _make_session(dedup_pos[:-2], dedup_pos[-2], "val", [dedup_pos[-1]])
            )
            for end_idx in range(min_history_len, len(dedup_pos) - 2):
                train_sessions.append(
                    _make_session(dedup_pos[:end_idx], dedup_pos[end_idx], f"tr{end_idx}", [])
                )
        else:
            # Short sequences still yield deterministic train + test splits
            split_roll = float(rng.random())
            sess = _make_session(dedup_pos[:-1], dedup_pos[-1], "all", [])
            if split_roll < 0.70:
                train_sessions.append(sess)
            elif split_roll < 0.85:
                val_sessions.append(sess)
            else:
                test_sessions.append(sess)

    return RecDatasetSplit(
        catalog=catalog,
        catalog_by_id=catalog_by_id,
        embeddings=embeddings,
        train_sessions=train_sessions,
        val_sessions=val_sessions,
        test_sessions=test_sessions,
        category_names=tuple(cat_names_unique),
        cold_start_item_ids=frozenset(it.item_id for it in catalog if it.is_cold_start),
        warm_item_ids=frozenset(it.item_id for it in catalog if not it.is_cold_start),
        dataset_name=dataset_name,
    )
