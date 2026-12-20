"""Unit & integration tests for rec_agent x Sink-KIVI KV serving and scale co-design benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from antares_lab.core.device import is_mps_available
from antares_lab.core.seed import seed_everything
from antares_lab.rec_agent.compressed_trie import CompressedSemanticIDTrie
from antares_lab.rec_agent.kv_serving import (
    RecTransformerKVCache,
    kv_cached_constrained_beam_search,
    kv_cached_decode_step,
    prefill_rec_kv_cache,
    resolve_rec_quantizer,
)
from antares_lab.rec_agent.model import GenerativeRecTransformer, RecModelConfig
from antares_lab.rec_agent.scale_benchmark import (
    load_scale_benchmark_config,
    run_rec_agent_scale_benchmark,
)
from antares_lab.rec_agent.trie import (
    RecVocab,
    SemanticIDTrie,
    constrained_beam_search,
)


def _make_small_catalog(
    num_items: int = 48,
    *,
    codebook_size: int = 8,
    max_disambig: int = 4,
    seed: int = 123,
) -> tuple[RecVocab, SemanticIDTrie, CompressedSemanticIDTrie, np.ndarray]:
    rng = np.random.default_rng(seed)
    vocab = RecVocab(
        num_levels=3,
        codebook_size=codebook_size,
        max_disambig_size=max_disambig,
        num_categories=4,
    )
    seen: set[tuple[int, int, int, int]] = set()
    rows: list[tuple[int, int, int, int]] = []
    while len(rows) < num_items:
        cand = (
            int(rng.integers(0, codebook_size)),
            int(rng.integers(0, codebook_size)),
            int(rng.integers(0, codebook_size)),
            int(rng.integers(0, max_disambig)),
        )
        if cand not in seen:
            seen.add(cand)
            rows.append(cand)
    raw_sids = np.array(rows, dtype=np.int32)
    item_ids = np.arange(num_items, dtype=np.int64)

    ptr_trie = SemanticIDTrie(vocab)
    for iid, sid in zip(item_ids.tolist(), raw_sids.tolist(), strict=True):
        ptr_trie.insert_item(iid, sid)
    csr_trie = CompressedSemanticIDTrie.from_raw_sids(raw_sids, item_ids, vocab)
    return vocab, ptr_trie, csr_trie, raw_sids


def test_resolve_rec_quantizer_isolates_non_sink_presets() -> None:
    q_sink, name_sink = resolve_rec_quantizer(
        "sink_kivi_int4", group_size=32, num_sink_tokens=4, recent_window=32
    )
    assert name_sink == "sink_kivi_int4"
    assert q_sink.config.num_sink_tokens == 4
    assert q_sink.config.recent_window == 32
    assert q_sink.config.key_quant_axis == "channel"

    q_naive, name_naive = resolve_rec_quantizer(
        "naive_token_int2", group_size=32, num_sink_tokens=4, recent_window=32
    )
    assert name_naive == "naive_token_int2"
    assert q_naive.config.num_sink_tokens == 0
    assert q_naive.config.recent_window == 0
    assert q_naive.config.key_quant_axis == "token"


def test_kv_prefill_and_decode_step_match_uncached_forward_exactly() -> None:
    seed_everything(7)
    vocab, _, _, _ = _make_small_catalog(num_items=32)
    cfg = RecModelConfig(
        vocab_size=vocab.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=128,
        dropout=0.0,
    )
    model = GenerativeRecTransformer(cfg).eval()

    prompt = torch.randint(0, vocab.vocab_size, (1, 40), dtype=torch.long)
    extra = torch.randint(0, vocab.vocab_size, (1, 3), dtype=torch.long)
    full = torch.cat([prompt, extra], dim=1)

    with torch.no_grad():
        ref_logits = model(full)

        step0_logits, cache = prefill_rec_kv_cache(model, prompt, quantizer="fp16_baseline")
        assert isinstance(cache, RecTransformerKVCache)
        assert cache.seq_len == 40
        assert cache.compression_ratio() == pytest.approx(1.0, rel=1e-4)
        # Step-0 prefill logits match exact forward at position 39
        assert torch.allclose(step0_logits, ref_logits[:, 39, :], atol=1e-5, rtol=1e-4)

        suffix_kv = None
        mat_pref = cache.materialize_all(dtype=torch.float32)
        for step in range(3):
            nxt_logits, suffix_kv = kv_cached_decode_step(
                model,
                extra[:, step : step + 1],
                cache,
                suffix_kv=suffix_kv,
                materialized_prefix=mat_pref,
            )
            # FP16 KV storage introduces only tiny float16 rounding (< 5e-3)
            cos = torch.nn.functional.cosine_similarity(
                nxt_logits, ref_logits[:, 40 + step, :], dim=-1
            ).item()
            assert cos > 0.9999
            assert torch.allclose(nxt_logits, ref_logits[:, 40 + step, :], atol=1e-2, rtol=1e-2)


def test_kv_cached_beam_search_matches_uncached_beam_search() -> None:
    seed_everything(19)
    vocab, ptr_trie, csr_trie, _ = _make_small_catalog(num_items=48)
    cfg = RecModelConfig(
        vocab_size=vocab.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=160,
        dropout=0.0,
    )
    model = GenerativeRecTransformer(cfg).eval()
    prompt = [
        vocab.bos_id,
        *list(csr_trie.tokens_for_item(0)),
        vocab.sep_id,
        *list(csr_trie.tokens_for_item(1)),
        vocab.rec_id,
    ]
    eligible_ids = list(range(5, 42))

    uncached = constrained_beam_search(
        model,
        prompt,
        ptr_trie,
        vocab,
        beam_size=10,
        top_k=8,
        allowed_item_ids=eligible_ids,
    )
    cached_csr = kv_cached_constrained_beam_search(
        model,
        prompt,
        csr_trie,
        vocab,
        quantizer="fp16_baseline",
        beam_size=10,
        top_k=8,
        allowed_item_ids=eligible_ids,
    )
    cached_ptr = kv_cached_constrained_beam_search(
        model,
        prompt,
        ptr_trie,
        vocab,
        quantizer="fp16_baseline",
        beam_size=10,
        top_k=8,
        allowed_item_ids=eligible_ids,
    )

    assert [c.item_id for c in cached_csr.candidates] == [c.item_id for c in uncached]
    assert [c.item_id for c in cached_ptr.candidates] == [c.item_id for c in uncached]
    assert all(c.item_id in eligible_ids for c in cached_csr.candidates)
    assert len(cached_csr.step_top_logits) == vocab.sid_length


def test_sink_kivi_long_history_compression_and_oos_compliance() -> None:
    seed_everything(31)
    vocab, _, csr_trie, _ = _make_small_catalog(num_items=64)
    cfg = RecModelConfig(
        vocab_size=vocab.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=300,
        dropout=0.0,
    )
    model = GenerativeRecTransformer(cfg).eval()

    # Build a 256-token prompt representing ~50 historical items
    toks = [vocab.bos_id]
    for i in range(50):
        if i > 0:
            toks.append(vocab.sep_id)
        toks.extend(csr_trie.tokens_for_item(i % 40))
    toks.append(vocab.rec_id)
    prompt = toks[:256]

    # Mark half the catalog out-of-stock via live O(1) CatalogBitset
    oos_ids = list(range(0, 32))
    csr_trie.set_items_available(oos_ids, False)

    tel_fp16 = kv_cached_constrained_beam_search(
        model, prompt, csr_trie, vocab, quantizer="fp16_baseline", beam_size=10, top_k=8
    )
    tel_k4 = kv_cached_constrained_beam_search(
        model, prompt, csr_trie, vocab, quantizer="sink_kivi_int4", beam_size=10, top_k=8
    )
    tel_k2 = kv_cached_constrained_beam_search(
        model, prompt, csr_trie, vocab, quantizer="sink_kivi_int2", beam_size=10, top_k=8
    )

    assert tel_k4.kv_memory_bytes < tel_fp16.kv_memory_bytes
    assert tel_k2.kv_memory_bytes < tel_k4.kv_memory_bytes
    assert tel_k4.kv_compression_ratio > 2.0
    assert tel_k2.kv_compression_ratio > 3.0

    for tel in (tel_fp16, tel_k4, tel_k2):
        assert len(tel.candidates) == 8
        assert all(c.is_valid and c.item_id is not None and c.item_id >= 32 for c in tel.candidates)


def test_kv_cached_beam_search_edge_cases_short_and_truncated() -> None:
    seed_everything(5)
    vocab, _, csr_trie, _ = _make_small_catalog(num_items=24)
    cfg = RecModelConfig(
        vocab_size=vocab.vocab_size,
        d_model=32,
        n_heads=4,
        n_layers=2,
        max_seq_len=32,
        dropout=0.0,
    )
    model = GenerativeRecTransformer(cfg).eval()

    # Single-token prompt
    tel_short = kv_cached_constrained_beam_search(
        model, [vocab.rec_id], csr_trie, vocab, quantizer="sink_kivi_int4", beam_size=6, top_k=5
    )
    assert len(tel_short.candidates) == 5
    assert all(c.is_valid for c in tel_short.candidates)

    # Prompt longer than max_seq_len gets safely truncated leaving room for SID decoding
    long_prompt = [vocab.bos_id] + [vocab.sep_id] * 60 + [vocab.rec_id]
    tel_trunc = kv_cached_constrained_beam_search(
        model, long_prompt, csr_trie, vocab, quantizer="sink_kivi_int4", beam_size=6, top_k=5
    )
    assert tel_trunc.prompt_len == cfg.max_seq_len - vocab.sid_length
    assert len(tel_trunc.candidates) == 5
    assert all(c.is_valid for c in tel_trunc.candidates)


@pytest.mark.skipif(not is_mps_available(), reason="MPS backend unavailable on this host.")
def test_kv_cached_serving_cpu_mps_parity() -> None:
    seed_everything(99)
    vocab, _, csr_trie, _ = _make_small_catalog(num_items=32)
    cfg = RecModelConfig(
        vocab_size=vocab.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=128,
        dropout=0.0,
    )
    model_cpu = GenerativeRecTransformer(cfg).eval()
    model_mps = GenerativeRecTransformer(cfg).to("mps").eval()
    model_mps.load_state_dict(model_cpu.state_dict())

    prompt = [vocab.bos_id] + list(csr_trie.tokens_for_item(0)) * 20 + [vocab.rec_id]
    tel_cpu = kv_cached_constrained_beam_search(
        model_cpu, prompt, csr_trie, vocab, quantizer="sink_kivi_int4", beam_size=8, top_k=6
    )
    tel_mps = kv_cached_constrained_beam_search(
        model_mps, prompt, csr_trie, vocab, quantizer="sink_kivi_int4", beam_size=8, top_k=6
    )
    assert [c.item_id for c in tel_cpu.candidates] == [c.item_id for c in tel_mps.candidates]
    for lc, lm in zip(tel_cpu.step_top_logits, tel_mps.step_top_logits, strict=True):
        cos = torch.nn.functional.cosine_similarity(lc.unsqueeze(0), lm.unsqueeze(0)).item()
        assert cos > 0.9995


def test_scale_benchmark_end_to_end_smoke(tmp_path: Path) -> None:
    # Verify official YAML config loads cleanly
    repo_root = Path(__file__).resolve().parents[1]
    prod_cfg = load_scale_benchmark_config(repo_root / "configs" / "rec_agent_scale_local.yaml")
    assert prod_cfg["suite_name"] == "rec_agent_scale_local"

    mini_cfg = {
        "suite_name": "rec_agent_scale_smoke",
        "seed": 42,
        "hardware": {"device": "cpu", "kv_dtype": "float32"},
        "dataset": {
            "num_items": 96,
            "num_categories": 4,
            "subclusters_per_category": 2,
            "embed_dim": 32,
            "cold_start_ratio": 0.20,
            "out_of_stock_ratio": 0.15,
            "num_train_sessions": 90,
            "num_val_sessions": 16,
            "num_test_sessions": 20,
            "history_len": 4,
            "max_relevant_items": 8,
        },
        "suite_a": {
            "codebook_size": 16,
            "max_disambig_size": 8,
            "catalog_sizes": [100, 500],
            "pointer_max_items": 500,
            "query_samples": 20,
        },
        "suite_b": {
            "seq_lens": [64, 128],
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "served_num_layers": 8,
            "served_batch_size": 8,
            "beam_size": 6,
            "top_k": 5,
            "group_size": 16,
            "num_sink_tokens": 4,
            "recent_window": 16,
            "warmup_runs": 1,
            "timed_runs": 2,
            "fidelity_prompts": 3,
            "long_model_train_steps": 4,
        },
        "suite_c": {
            "rq_hidden_dim": 48,
            "rq_embed_dim": 16,
            "rq_num_levels": 3,
            "rq_codebook_size": 8,
            "rq_warmup_epochs": 6,
            "sft_warmup_steps": 4,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "num_rounds": 2,
            "tokenizer_steps_per_round": 2,
            "recommender_steps_per_round": 4,
            "batch_size": 16,
            "tokenizer_lr": 0.0003,
            "recommender_lr": 0.002,
            "top_k": 5,
            "beam_size": 6,
        },
        "outputs": {
            "json_path": "out/scale.json",
            "chart_path": "out/scale.png",
        },
    }
    report = run_rec_agent_scale_benchmark(
        mini_cfg,
        device_override="cpu",
        generate_plots=True,
        base_dir=tmp_path,
    )
    json_path = tmp_path / "out" / "scale.json"
    png_path = tmp_path / "out" / "scale.png"
    assert json_path.exists()
    assert png_path.exists()
    assert png_path.stat().st_size > 10_000

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded["suite_a"]["records"]) == 2
    assert len(loaded["suite_b"]["latency_records"]) == 8
    assert len(loaded["suite_b"]["fidelity_records"]) == 5
    assert len(loaded["suite_c"]["records"]) == 4

    assert "CSR Trie (MiB)" in report.to_markdown_suite_a()
    assert "Speedup" in report.to_markdown_suite_b_latency()
    assert "Top-10 Overlap" in report.to_markdown_suite_b_fidelity()
    assert "NDCG@10" in report.to_markdown_suite_c()
