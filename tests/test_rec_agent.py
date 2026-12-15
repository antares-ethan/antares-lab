"""Comprehensive offline unit and integration tests for ``antares_lab.rec_agent``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from antares_lab.decision.grpo import GRPOConfig, GRPOOptimizer
from antares_lab.decision.types import TrajectoryBatch
from antares_lab.rec_agent.agent import (
    GenerativeRecAgent,
    UserPreferenceMemory,
)
from antares_lab.rec_agent.benchmark import run_rec_agent_benchmark
from antares_lab.rec_agent.datasets import (
    AmazonReviewsAdapter,
    MovieLensAdapter,
    StructuredBenchmarkConfig,
    StructuredRecBenchmark,
)
from antares_lab.rec_agent.model import (
    RecModelConfig,
    build_default_think_tokens,
    build_session_prompt,
    left_pad_sequences,
)
from antares_lab.rec_agent.rewards import (
    RecRewardConfig,
    category_diversity_at_k,
    check_item_constraints,
    cold_start_recall_at_k,
    compute_rec_trajectory_rewards,
    constraint_compliance_rate,
    ndcg_at_k,
    recall_at_k,
)
from antares_lab.rec_agent.rq_vae import RQVAE, RQVAEConfig, SemanticIDIndex
from antares_lab.rec_agent.trainer import (
    GRPOTrainConfig,
    RQVAETrainConfig,
    SFTTrainConfig,
    train_grpo,
    train_rq_vae,
    train_sft,
)
from antares_lab.rec_agent.trie import (
    TrieConstrainedLogitsProcessor,
    constrained_beam_search,
    sample_constrained_group,
    unconstrained_beam_search,
)


@pytest.fixture(scope="module")
def mini_dataset():
    cfg = StructuredBenchmarkConfig(
        num_items=96,
        num_categories=4,
        subclusters_per_category=3,
        embed_dim=32,
        cold_start_ratio=0.20,
        out_of_stock_ratio=0.15,
        num_train_sessions=120,
        num_val_sessions=24,
        num_test_sessions=28,
        history_len=5,
        max_relevant_items=8,
        seed=123,
    )
    return StructuredRecBenchmark(cfg).build()


@pytest.fixture(scope="module")
def mini_pipeline(mini_dataset):
    stage1 = train_rq_vae(
        mini_dataset,
        rq_config=RQVAEConfig(
            input_dim=mini_dataset.embed_dim,
            hidden_dim=48,
            embed_dim=16,
            num_levels=3,
            codebook_size=8,
            kmeans_init=True,
        ),
        train_config=RQVAETrainConfig(epochs=35, batch_size=48, lr=3e-3, revive_every=10),
        device="cpu",
        seed=123,
    )
    sft_model, sft_hist = train_sft(
        mini_dataset,
        stage1.sid_index,
        stage1.vocab,
        model_config=RecModelConfig(
            vocab_size=stage1.vocab.vocab_size,
            d_model=48,
            n_heads=4,
            n_layers=2,
            max_seq_len=64,
            dropout=0.05,
        ),
        train_config=SFTTrainConfig(epochs=6, batch_size=32, lr=3e-3),
        device="cpu",
        seed=123,
    )
    return stage1, sft_model, sft_hist


# ── 1. RQ-VAE, Dead-Code Revival, and Unique SID Bijection ────────────────────


def test_rq_vae_shapes_loss_decrease_and_unique_sid_bijection(mini_dataset) -> None:
    emb = torch.as_tensor(mini_dataset.embeddings, dtype=torch.float32)
    rq = RQVAE(
        RQVAEConfig(
            input_dim=mini_dataset.embed_dim,
            hidden_dim=48,
            embed_dim=16,
            num_levels=3,
            codebook_size=8,
            kmeans_init=True,
        )
    )
    rq.initialize_codebooks(emb, seed=7)
    out0 = rq(emb)
    assert out0.reconstructed.shape == emb.shape
    assert out0.codes.shape == (mini_dataset.num_items, 3)
    assert out0.z_e.shape == (mini_dataset.num_items, 16)
    init_recon = float(out0.recon_loss.item())

    opt = torch.optim.AdamW(rq.parameters(), lr=4e-3)
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        out = rq(emb)
        out.total_loss.backward()
        opt.step()

    final_recon = float(rq(emb).recon_loss.item())
    assert final_recon < init_recon

    sid_index, diag = SemanticIDIndex.build(rq, emb)
    assert diag.num_items == mini_dataset.num_items
    assert diag.unique_sids == mini_dataset.num_items
    assert len(sid_index.item_to_sid) == mini_dataset.num_items
    assert len(sid_index.sid_to_item) == mini_dataset.num_items
    # Verify exact bijection
    for iid, sid in sid_index.item_to_sid.items():
        assert sid_index.sid_to_item[sid] == iid

    # Incremental onboarding of a brand-new cold-start item allocates a unique SID
    new_vec = mini_dataset.embeddings[0] * 0.99
    new_sid = sid_index.register_new_item(999, new_vec, rq)
    assert len(new_sid) == 4
    assert sid_index.sid_to_item[new_sid] == 999
    assert len(sid_index.sid_to_item) == mini_dataset.num_items + 1


def test_rq_vae_dead_code_revival_activates_on_collapsed_codebook() -> None:
    rng = np.random.default_rng(11)
    x = torch.as_tensor(rng.standard_normal((64, 16)).astype(np.float32))
    rq = RQVAE(
        RQVAEConfig(
            input_dim=16,
            hidden_dim=24,
            embed_dim=8,
            num_levels=2,
            codebook_size=8,
            kmeans_init=False,
        )
    )
    # Intentionally collapse level-0 codebook: push codes 1..7 far away so only code 0 is used
    with torch.no_grad():
        rq.quantizers[0].codebook.data[0].zero_()
        rq.quantizers[0].codebook.data[1:].fill_(1e4)
        rq.quantizers[0].usage_count.zero_()

    rq.train()
    out_before = rq(x)
    used_before = len(set(out_before.codes[:, 0].tolist()))
    assert used_before == 1

    revived = rq.revive_dead_codes(x, threshold=1.0, seed=11)
    assert revived[0] == 7

    out_after = rq(x)
    used_after = len(set(out_after.codes[:, 0].tolist()))
    assert used_after > used_before


# ── 2. Prefix-Trie Constrained Decoding & Dynamic Constraint Masking ──────────


def test_prefix_trie_constrained_decoding_and_dynamic_mask(mini_dataset, mini_pipeline) -> None:
    stage1, sft_model, _ = mini_pipeline
    session = mini_dataset.test_sessions[0]
    prompt = build_session_prompt(
        session.history_item_ids,
        stage1.sid_index,
        stage1.vocab,
        think_tokens=build_default_think_tokens(session, stage1.vocab),
    )

    # Static catalog Trie guarantees 100% valid catalog SIDs
    static_cands = constrained_beam_search(
        sft_model, prompt, stage1.trie, stage1.vocab, beam_size=12, top_k=10
    )
    assert len(static_cands) == 10
    assert all(c.is_valid and c.item_id is not None for c in static_cands)

    # Dynamic runtime mask strictly restricts decoded outputs to eligible subset
    allowed_subset = {
        it.item_id
        for it in mini_dataset.catalog
        if it.in_stock
        and it.price <= session.budget_cap
        and it.item_id not in session.history_item_ids
    }
    assert len(allowed_subset) >= 15
    dyn_cands = constrained_beam_search(
        sft_model,
        prompt,
        stage1.trie,
        stage1.vocab,
        beam_size=12,
        top_k=10,
        allowed_item_ids=allowed_subset,
    )
    assert len(dyn_cands) == 10
    for cand in dyn_cands:
        assert cand.is_valid
        assert cand.item_id in allowed_subset

    # Vectorized logits processor produces -inf outside allowed branches
    proc = TrieConstrainedLogitsProcessor(stage1.trie)
    raw_logits = torch.zeros((2, stage1.vocab.vocab_size), dtype=torch.float32)
    mask = stage1.trie.make_item_mask(allowed_subset)
    masked = proc(raw_logits, [[], []], allowed_masks=mask)
    allowed_l0 = set(stage1.trie.allowed_next_tokens([], allowed_mask=mask))
    finite_toks = set(torch.nonzero(torch.isfinite(masked[0]), as_tuple=False).flatten().tolist())
    assert finite_toks == allowed_l0

    # Unconstrained decoding produces syntactically valid length-4 SIDs
    unc_cands = unconstrained_beam_search(
        sft_model, prompt, stage1.trie, stage1.vocab, beam_size=10, top_k=8
    )
    assert len(unc_cands) == 8
    assert all(len(c.sid_tokens) == stage1.vocab.sid_length for c in unc_cands)


# ── 3. Direct GRPOOptimizer Integration & Real Gradient Steps ─────────────────


def test_direct_grpo_optimizer_integration_updates_policy(mini_dataset, mini_pipeline) -> None:
    stage1, sft_model, _ = mini_pipeline
    before_weights = {name: param.detach().clone() for name, param in sft_model.named_parameters()}

    # Unit check: direct TrajectoryBatch -> GRPOOptimizer.compute_loss
    sessions = mini_dataset.train_sessions[:4]
    prompts = [
        build_session_prompt(
            s.history_item_ids,
            stage1.sid_index,
            stage1.vocab,
            think_tokens=build_default_think_tokens(s, stage1.vocab),
        )
        for s in sessions
    ]
    p_ids, p_mask = left_pad_sequences(prompts, stage1.vocab.pad_id, torch.device("cpu"))
    rollout = sample_constrained_group(
        sft_model, p_ids, p_mask, stage1.trie, stage1.vocab, group_size=4, temperature=1.0
    )
    assert rollout.response_ids.shape == (4, 4, stage1.vocab.sid_length)
    assert bool(rollout.valid_mask.all().item())

    rewards, r_diag = compute_rec_trajectory_rewards(
        rollout.item_ids, sessions, mini_dataset.catalog_by_id, RecRewardConfig()
    )
    assert rewards.shape == (4, 4)
    assert r_diag["valid_rate"] == 1.0

    new_lp, _ = sft_model.evaluate_sequence_log_probs(p_ids, rollout.response_ids, p_mask)
    batch = TrajectoryBatch(
        rewards=rewards,
        old_log_probs=rollout.old_log_probs.detach(),
        new_log_probs=new_lp,
        ref_log_probs=rollout.old_log_probs.detach(),
        response_mask=torch.ones_like(new_lp),
    )
    grpo = GRPOOptimizer(GRPOConfig(clip_eps_low=0.2, clip_eps_high=0.28, kl_coef=0.04))
    loss, metrics = grpo.compute_loss(batch)
    assert torch.isfinite(loss)
    assert abs(metrics.mean_ratio - 1.0) < 1e-4
    assert metrics.kl_divergence < 1e-5

    # Full Stage 3 trainer runs real GRPO gradient updates and mutates model weights
    grpo_model, logs = train_grpo(
        sft_model,
        mini_dataset,
        stage1.sid_index,
        stage1.trie,
        stage1.vocab,
        train_config=GRPOTrainConfig(
            num_steps=4,
            batch_size=8,
            group_size=4,
            ppo_epochs=2,
            lr=1e-3,
            eval_every=2,
            val_eval_sessions=12,
            val_beam_size=6,
        ),
        device="cpu",
        seed=123,
    )
    assert len(logs) == 5  # step 0 + 4 steps
    assert logs[0].kl_divergence == 0.0
    assert all(log.kl_divergence >= 0.0 for log in logs)
    max_param_diff = max(
        float((param.detach() - before_weights[name]).abs().max().item())
        for name, param in grpo_model.named_parameters()
    )
    assert max_param_diff > 1e-4


# ── 4. GenerativeRecAgent Multi-Turn Memory, Constraints, Cold-Start & Audit ──


def test_rec_agent_multi_turn_memory_hard_constraints_and_reflection(
    mini_dataset, mini_pipeline
) -> None:
    stage1, sft_model, _ = mini_pipeline
    memory = UserPreferenceMemory()
    agent = GenerativeRecAgent(
        model=sft_model,
        rq_vae=stage1.rq_vae,
        sid_index=stage1.sid_index,
        trie=stage1.trie,
        vocab=stage1.vocab,
        catalog=mini_dataset.catalog,
        memory=memory,
        num_categories=mini_dataset.num_categories,
    )

    # Check 100% hard constraint compliance and valid trace latencies across test sessions
    cold_hits_total = 0
    for session in mini_dataset.test_sessions[:12]:
        trace = agent.recommend(session, top_k=10, beam_size=12, max_reflections=1)
        assert len(trace.recommendations) == 10
        assert trace.final_audit.invalid_sids == 0
        assert trace.final_audit.constraint_violations == 0
        assert "filter_eligible_catalog" in trace.tool_calls
        assert "cold_start_semantic_bridge" in trace.tool_calls
        assert "audit_recommendations" in trace.tool_calls
        for key in (
            "memory_ms",
            "plan_ms",
            "tool_filter_ms",
            "decode_ms",
            "audit_reflect_ms",
            "total_ms",
        ):
            assert key in trace.stage_latencies_ms
            assert trace.stage_latencies_ms[key] >= 0.0

        for cand in trace.recommendations:
            assert cand.is_valid and cand.item_id is not None
            ok, violations = check_item_constraints(
                mini_dataset.catalog_by_id[cand.item_id], session
            )
            assert ok, f"Unexpected constraint violation: {violations}"
            if mini_dataset.catalog_by_id[cand.item_id].is_cold_start:
                cold_hits_total += 1
    assert cold_hits_total > 0

    # Multi-turn feedback: dislike the top recommendation and tighten budget cap
    first_session = mini_dataset.test_sessions[0]
    turn1 = agent.recommend(
        first_session, top_k=8, beam_size=10, persist_session=True, max_reflections=1
    )
    top_item_id = turn1.recommendations[0].item_id
    assert top_item_id is not None

    memory.record_feedback(
        first_session.user_id,
        top_item_id,
        liked=False,
        category_id=mini_dataset.catalog_by_id[top_item_id].category_id,
    )
    memory.set_constraints(first_session.user_id, budget_cap=55.0)
    turn2 = agent.recommend(
        first_session.user_id,
        top_k=8,
        beam_size=10,
        query_embedding=first_session.query_embedding,
    )
    turn2_ids = [c.item_id for c in turn2.recommendations]
    assert top_item_id not in turn2_ids
    for iid in turn2_ids:
        assert iid is not None
        assert mini_dataset.catalog_by_id[iid].price <= 55.0
        assert mini_dataset.catalog_by_id[iid].in_stock


# ── 5. Metrics Sanity Checks ──────────────────────────────────────────────────


def test_ranking_and_diversity_metrics(mini_dataset) -> None:
    session = mini_dataset.test_sessions[0]
    rel = list(session.relevant_item_ids)
    assert ndcg_at_k(rel, rel, k=len(rel)) == pytest.approx(1.0)
    assert recall_at_k(rel, rel, k=len(rel)) == pytest.approx(1.0)
    assert ndcg_at_k([None, None], rel, k=2) == 0.0
    if session.relevant_cold_start_ids:
        assert cold_start_recall_at_k(
            list(session.relevant_cold_start_ids), session.relevant_cold_start_ids, k=10
        ) == pytest.approx(1.0)
    assert constraint_compliance_rate(
        rel, session, mini_dataset.catalog_by_id, k=len(rel)
    ) == pytest.approx(1.0)
    div = category_diversity_at_k(
        [it.item_id for it in mini_dataset.catalog[:8]],
        mini_dataset.catalog_by_id,
        k=8,
        num_categories=mini_dataset.num_categories,
    )
    assert 0.0 < div <= 1.0


# ── 6. MovieLens & Amazon Reviews Offline File Adapters ───────────────────────


def test_movielens_csv_and_100k_adapters(tmp_path: Path) -> None:
    # CSV format (movies.csv + ratings.csv)
    csv_dir = tmp_path / "ml_csv"
    csv_dir.mkdir()
    movies_lines = ["movieId,title,genres"]
    genres_cycle = ["Sci-Fi|Action", "Drama|Romance", "Comedy", "Thriller|Mystery"]
    for mid in range(1, 17):
        movies_lines.append(f"{mid},Film Horizon {mid},{genres_cycle[mid % 4]}")
    (csv_dir / "movies.csv").write_text("\n".join(movies_lines) + "\n", encoding="utf-8")

    rating_lines = ["userId,movieId,rating,timestamp"]
    ts = 1_700_000_000
    for uid in range(1, 7):
        for offset in range(7):
            mid = ((uid + offset) % 14) + 1
            rating = 4.5 if offset < 6 else 1.5
            rating_lines.append(f"{uid},{mid},{rating},{ts + offset * 100}")
    (csv_dir / "ratings.csv").write_text("\n".join(rating_lines) + "\n", encoding="utf-8")

    split_csv = MovieLensAdapter(csv_dir, embed_dim=32, min_history_len=3, seed=7).load()
    assert split_csv.dataset_name == "movielens"
    assert split_csv.num_items == 16
    assert split_csv.embeddings.shape == (16, 32)
    assert (
        len(split_csv.train_sessions) + len(split_csv.val_sessions) + len(split_csv.test_sessions)
        > 0
    )
    assert any(
        len(s.disliked_item_ids) > 0 for s in split_csv.test_sessions + split_csv.train_sessions
    )

    # 100K format (u.item + u.data)
    ml100k_dir = tmp_path / "ml_100k"
    ml100k_dir.mkdir()
    item_lines = []
    for mid in range(1, 13):
        flags = ["0"] * 19
        flags[(mid % 5) + 1] = "1"
        item_lines.append(
            f"{mid}|Cinema Story {mid}|01-Jan-2020||http://example.org|" + "|".join(flags)
        )
    (ml100k_dir / "u.item").write_text("\n".join(item_lines) + "\n", encoding="utf-8")

    data_lines = []
    for uid in range(1, 5):
        for offset in range(7):
            mid = ((uid * 2 + offset) % 10) + 1
            data_lines.append(f"{uid}\t{mid}\t4\t{ts + offset * 50}")
    (ml100k_dir / "u.data").write_text("\n".join(data_lines) + "\n", encoding="utf-8")

    split_100k = MovieLensAdapter(ml100k_dir, embed_dim=32, min_history_len=3, seed=7).load()
    assert split_100k.num_items == 12
    assert len(split_100k.test_sessions) > 0


def test_amazon_reviews_jsonl_adapter(tmp_path: Path) -> None:
    meta_path = tmp_path / "meta.jsonl"
    reviews_path = tmp_path / "reviews.jsonl"

    cats = ["Audio", "Cameras", "Camping", "Lighting"]
    meta_records = []
    for idx in range(14):
        meta_records.append(
            json.dumps(
                {
                    "parent_asin": f"B00ITEM{idx:03d}",
                    "title": f"Orbit Gear Model {idx}",
                    "main_category": cats[idx % 4],
                    "price": f"${25 + idx * 12:.2f}",
                    "store": "OrbitLab",
                }
            )
        )
    meta_path.write_text("\n".join(meta_records) + "\n", encoding="utf-8")

    review_records = []
    ts = 1_710_000_000
    for uid in range(5):
        for step in range(8):
            asin = f"B00ITEM{(uid + step) % 12:03d}"
            rating = 5.0 if step != 2 else 1.0
            review_records.append(
                json.dumps(
                    {
                        "user_id": f"U{uid:03d}",
                        "parent_asin": asin,
                        "rating": rating,
                        "timestamp": ts + step * 300,
                    }
                )
            )
    reviews_path.write_text("\n".join(review_records) + "\n", encoding="utf-8")

    split = AmazonReviewsAdapter(
        reviews_path, meta_path, embed_dim=32, min_history_len=3, seed=9
    ).load()
    assert split.dataset_name == "amazon_reviews"
    assert split.num_items == 14
    assert split.embeddings.shape == (14, 32)
    assert len(split.test_sessions) > 0
    assert any(len(s.disliked_item_ids) >= 1 for s in split.test_sessions)


# ── 7. Fast End-to-End Mini Benchmark + Chart Generation Smoke Test ───────────


def test_end_to_end_mini_benchmark_and_chart_smoke(tmp_path: Path) -> None:
    json_out = tmp_path / "mini_report.json"
    chart_out = tmp_path / "mini_ablation.png"
    mini_cfg = {
        "suite_name": "rec_agent_smoke",
        "seed": 42,
        "hardware": {"device": "cpu"},
        "dataset": {
            "num_items": 64,
            "num_categories": 4,
            "subclusters_per_category": 2,
            "embed_dim": 32,
            "cold_start_ratio": 0.25,
            "out_of_stock_ratio": 0.15,
            "num_train_sessions": 80,
            "num_val_sessions": 16,
            "num_test_sessions": 20,
            "history_len": 5,
            "max_relevant_items": 8,
        },
        "rq_vae": {
            "hidden_dim": 32,
            "embed_dim": 16,
            "num_levels": 3,
            "codebook_size": 8,
            "epochs": 20,
            "batch_size": 32,
            "revive_every": 10,
        },
        "model": {
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "max_seq_len": 64,
        },
        "sft": {"epochs": 3, "batch_size": 32, "lr": 0.003},
        "grpo": {
            "num_steps": 4,
            "batch_size": 8,
            "group_size": 4,
            "ppo_epochs": 1,
            "eval_every": 2,
            "val_eval_sessions": 8,
            "val_beam_size": 6,
        },
        "evaluation": {"top_k": 6, "beam_size": 8},
        "outputs": {"json_path": str(json_out), "chart_path": str(chart_out)},
    }

    report = run_rec_agent_benchmark(mini_cfg, generate_plots=True)
    assert json_out.exists()
    assert chart_out.exists()
    assert chart_out.stat().st_size > 10_000

    loaded = json.loads(json_out.read_text(encoding="utf-8"))
    sys_names = [row["system_name"] for row in loaded["ablation_results"]]
    assert sys_names == [
        "popularity_covis",
        "sft_unconstrained",
        "sft_trie",
        "sft_trie_grpo",
        "rec_agent_full",
    ]
    agent_row = loaded["ablation_results"][-1]
    assert agent_row["valid_sid_rate"] == pytest.approx(1.0)
    assert agent_row["constraint_compliance"] == pytest.approx(1.0)
    assert len(loaded["grpo_history"]) == 5
    assert "###" not in report.to_markdown_table()
    assert "Rec-Agent (Full)" in report.to_markdown_table()
