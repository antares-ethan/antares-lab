"""Comprehensive TDD tests for Compressed CSR/Bitset Prefix-Trie (``CompressedSemanticIDTrie``)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from antares_lab.rec_agent.agent import GenerativeRecAgent, UserPreferenceMemory
from antares_lab.rec_agent.compressed_trie import (
    CatalogBitset,
    CompressedSemanticIDTrie,
    estimate_pointer_trie_bytes,
)
from antares_lab.rec_agent.datasets import StructuredBenchmarkConfig, StructuredRecBenchmark
from antares_lab.rec_agent.model import (
    RecModelConfig,
    build_default_think_tokens,
    build_session_prompt,
    left_pad_sequences,
)
from antares_lab.rec_agent.rq_vae import RQVAEConfig
from antares_lab.rec_agent.trainer import (
    RQVAETrainConfig,
    SFTTrainConfig,
    train_rq_vae,
    train_sft,
)
from antares_lab.rec_agent.trie import (
    RecVocab,
    SemanticIDTrie,
    SemanticTrieProtocol,
    TrieConstrainedLogitsProcessor,
    constrained_beam_search,
    sample_constrained_group,
    unconstrained_beam_search,
)


def _generate_unique_raw_sids(
    n_items: int,
    *,
    num_levels: int = 3,
    codebook_size: int = 64,
    max_disambig_size: int = 16,
    seed: int = 42,
) -> tuple[RecVocab, np.ndarray]:
    """Generate ``n_items`` guaranteed-unique raw SIDs via mixed-radix sampling."""
    vocab = RecVocab(
        num_levels=num_levels,
        codebook_size=codebook_size,
        max_disambig_size=max_disambig_size,
        num_categories=4,
    )
    sizes = vocab.sid_level_sizes
    capacity = 1
    for s in sizes:
        capacity *= s
    assert n_items <= capacity

    rng = np.random.default_rng(seed)
    # Use a deterministic coprime affine permutation over [0, capacity) for O(N) uniqueness
    step = 1_000_003
    while np.gcd(step, capacity) != 1:
        step += 2
    offset = int(rng.integers(0, capacity))
    flat = (np.arange(n_items, dtype=np.int64) * step + offset) % capacity

    raw = np.empty((n_items, len(sizes)), dtype=np.int32)
    rem = flat
    for lvl in range(len(sizes) - 1, -1, -1):
        base = sizes[lvl]
        raw[:, lvl] = (rem % base).astype(np.int32)
        rem = rem // base
    return vocab, raw


# ── 1. Hierarchical CatalogBitset Word-Boundary Correctness ───────────────────


@pytest.mark.parametrize("size", [0, 1, 63, 64, 65, 128, 4095, 4096, 4097, 10_000])
def test_catalog_bitset_word_boundaries_and_range_queries(size: int) -> None:
    rng = np.random.default_rng(size + 7)
    if size == 0:
        bs = CatalogBitset.all_ones(0)
        assert not bs.any()
        assert bs.count() == 0
        assert not bs.any_in_range(0, 0)
        assert bs.memory_bytes() == 0
        return

    ref = rng.random(size) < 0.08
    bs = CatalogBitset.from_bool_mask(ref)
    assert bs.count() == int(ref.sum())
    assert bs.any() == bool(ref.any())

    # Validate range queries across exact 64-bit / 4096-bit word boundaries and random intervals
    probe_ranges: list[tuple[int, int]] = [
        (0, size),
        (0, min(1, size)),
        (max(0, size - 1), size),
        (0, min(64, size)),
        (min(63, size), min(65, size)),
        (min(64, size), min(129, size)),
        (min(4095, size), min(4097, size)),
    ]
    for _ in range(40):
        a = int(rng.integers(0, size))
        b = int(rng.integers(a, size + 1))
        probe_ranges.append((a, b))

    for lo, hi in probe_ranges:
        assert bs.any_in_range(lo, hi) == bool(ref[lo:hi].any()), f"Mismatch on [{lo}, {hi})"

    # Single-bit toggles update L0/L1/L2 summaries accurately
    for idx in [0, size // 2, size - 1]:
        new_val = not bool(ref[idx])
        ref[idx] = new_val
        bs.set_leaf(idx, new_val)
        assert bs.is_leaf_set(idx) == new_val
        assert bs.count() == int(ref.sum())
        assert bs.any_in_range(max(0, idx - 70), min(size, idx + 70)) == bool(
            ref[max(0, idx - 70) : min(size, idx + 70)].any()
        )

    # Batch toggle + intersection parity
    batch_idx = rng.choice(size, size=min(25, size), replace=False)
    ref[batch_idx] = False
    bs.set_leaves(batch_idx, False)
    assert bs.count() == int(ref.sum())
    assert bs.any_in_range(0, size) == bool(ref.any())

    other_ref = rng.random(size) < 0.35
    other_bs = CatalogBitset.from_bool_mask(other_ref)
    inter = bs.intersect(other_bs)
    inter_ref = ref & other_ref
    assert inter.count() == int(inter_ref.sum())
    assert inter.any_in_range(0, size) == bool(inter_ref.any())


def test_catalog_bitset_large_three_level_l2_summary() -> None:
    # > 262,144 bits exercises multiple L2 words
    size = 300_000
    bs = CatalogBitset.all_zeros(size)
    assert not bs.any()
    assert bs.memory_bytes() < 45_000

    bs.set_leaf(275_123, True)
    assert bs.any()
    assert bs.count() == 1
    assert not bs.any_in_range(0, 275_123)
    assert bs.any_in_range(0, 275_124)
    assert bs.any_in_range(10, 299_999)
    assert not bs.any_in_range(275_124, size)

    bs.set_leaf(275_123, False)
    assert not bs.any()
    assert not bs.any_in_range(0, size)


# ── 2. Exact Semantic Drop-In Equivalence with SemanticIDTrie ─────────────────


@pytest.mark.parametrize(
    ("num_levels", "codebook_size", "max_disambig", "dense_l1"),
    [
        (3, 10, 6, 65_536),
        (3, 10, 6, 0),  # CSR-only beyond root
        (2, 12, 4, 65_536),
        (1, 32, 8, 65_536),
    ],
)
def test_exact_equivalence_with_pointer_trie_across_shapes(
    num_levels: int,
    codebook_size: int,
    max_disambig: int,
    dense_l1: int,
) -> None:
    vocab, raw_sids = _generate_unique_raw_sids(
        180,
        num_levels=num_levels,
        codebook_size=codebook_size,
        max_disambig_size=max_disambig,
        seed=100 + num_levels,
    )
    ref_trie = SemanticIDTrie(vocab)
    for iid, raw in enumerate(raw_sids.tolist()):
        ref_trie.insert_item(iid, raw)

    comp_trie = CompressedSemanticIDTrie.from_raw_sids(
        raw_sids,
        np.arange(raw_sids.shape[0], dtype=np.int64),
        vocab,
        dense_l1_max_entries=dense_l1,
    )
    assert isinstance(comp_trie, SemanticTrieProtocol)
    assert comp_trie.num_items == ref_trie.num_items
    assert comp_trie.all_items_mask == ref_trie.all_items_mask

    rng = np.random.default_rng(77)
    subset_ids = set(rng.choice(180, size=45, replace=False).tolist())
    subset_mask = ref_trie.make_item_mask(subset_ids)
    subset_bs = comp_trie.make_bitset(subset_ids)

    # Full item lookup, reverse token mapping, and validity checks
    for iid in range(180):
        ref_toks = ref_trie.tokens_for_item(iid)
        assert comp_trie.tokens_for_item(iid) == ref_toks
        assert comp_trie.lookup_item(ref_toks) == iid
        assert comp_trie.is_valid_sid_tokens(ref_toks) is True
        assert comp_trie.is_valid_sid_tokens(ref_toks, allowed_item_ids=subset_ids) == (
            iid in subset_ids
        )
        assert comp_trie.is_valid_sid_tokens(ref_toks, allowed_mask=subset_mask) == (
            iid in subset_ids
        )
        assert comp_trie.is_valid_sid_tokens(ref_toks, allowed_bitset=subset_bs) == (
            iid in subset_ids
        )

    # Exact prefix expansion parity at EVERY prefix length (0 .. sid_length)
    prefixes: set[tuple[int, ...]] = {()}
    for iid in range(180):
        toks = ref_trie.tokens_for_item(iid)
        for plen in range(1, vocab.sid_length + 1):
            prefixes.add(toks[:plen])
    # Also include invalid prefixes
    prefixes.add((vocab.pad_id,))
    prefixes.add((vocab.sid_level_offsets[0], vocab.pad_id))

    for prefix in sorted(prefixes):
        expected_all = sorted(ref_trie.allowed_next_tokens(prefix))
        assert comp_trie.allowed_next_tokens(prefix) == expected_all

        expected_sub = sorted(ref_trie.allowed_next_tokens(prefix, allowed_mask=subset_mask))
        assert comp_trie.allowed_next_tokens(prefix, allowed_mask=subset_mask) == expected_sub
        assert comp_trie.allowed_next_tokens(prefix, allowed_item_ids=subset_ids) == expected_sub
        assert comp_trie.allowed_next_tokens(prefix, allowed_bitset=subset_bs) == expected_sub


def test_sparse_item_ids_empty_single_and_validation_edges() -> None:
    vocab = RecVocab(num_levels=2, codebook_size=8, max_disambig_size=4, num_categories=4)

    # Empty trie
    empty = CompressedSemanticIDTrie.from_raw_sids(
        np.empty((0, vocab.sid_length), dtype=np.int32), None, vocab
    )
    assert empty.num_items == 0
    assert empty.allowed_next_tokens([]) == []
    assert empty.lookup_item([0, 0, 0]) is None
    assert empty.is_valid_sid_tokens([0, 0, 0]) is False
    assert empty.has_any_eligible() is False

    # Sparse non-contiguous large item IDs (exercises binary-search reverse map)
    sparse_ids = np.array([15, 50_000, 9_999_999], dtype=np.int64)
    raw = np.array([[0, 1, 0], [0, 1, 1], [3, 5, 0]], dtype=np.int32)
    trie = CompressedSemanticIDTrie.from_raw_sids(raw, sparse_ids, vocab)
    assert trie._dense_item_to_leaf is None
    for iid, r in zip(sparse_ids.tolist(), raw.tolist(), strict=True):
        toks = tuple(vocab.encode_sid(r))
        assert trie.tokens_for_item(iid) == toks
        assert trie.lookup_item(toks) == iid

    assert trie.set_item_available(50_000, False) is True
    assert trie.set_item_available(123_456, False) is False
    assert trie.available_count == 2
    assert trie.is_valid_sid_tokens(trie.tokens_for_item(50_000)) is False
    assert trie.is_valid_sid_tokens(trie.tokens_for_item(15)) is True

    # Duplicate SID and duplicate item_id rejected cleanly
    with pytest.raises(ValueError, match="Duplicate Semantic ID"):
        CompressedSemanticIDTrie.from_raw_sids(
            np.array([[1, 2, 0], [1, 2, 0]], dtype=np.int32), [0, 1], vocab
        )
    with pytest.raises(ValueError, match="Duplicate item_id"):
        CompressedSemanticIDTrie.from_raw_sids(
            np.array([[1, 2, 0], [1, 2, 1]], dtype=np.int32), [5, 5], vocab
        )


# ── 3. Dynamic OOS Availability Filtering Without Rebuilding Trie ─────────────


def test_dynamic_oos_filtering_without_trie_rebuild() -> None:
    vocab, raw_sids = _generate_unique_raw_sids(
        64, num_levels=2, codebook_size=8, max_disambig_size=4, seed=21
    )
    trie = CompressedSemanticIDTrie.from_raw_sids(raw_sids, None, vocab)
    indptr_id_before = id(trie.indptr)
    edges_id_before = id(trie.edge_tokens)

    # Pick one depth-0 branch and mark ALL of its items out-of-stock
    l0_toks = trie.allowed_next_tokens([])
    target_l0 = l0_toks[0]
    branch_items = [iid for iid in range(64) if trie.tokens_for_item(iid)[0] == target_l0]
    assert len(branch_items) >= 1

    matched = trie.set_items_available(branch_items, False)
    assert matched == len(branch_items)
    assert trie.available_count == 64 - len(branch_items)

    # Root must immediately prune target_l0 WITHOUT rebuilding underlying CSR arrays
    assert target_l0 not in trie.allowed_next_tokens([])
    assert id(trie.indptr) == indptr_id_before
    assert id(trie.edge_tokens) == edges_id_before

    # Re-enabling a single item in that branch restores ONLY that item's path
    restored_iid = branch_items[0]
    assert trie.set_item_available(restored_iid, True) is True
    assert target_l0 in trie.allowed_next_tokens([])
    restored_toks = trie.tokens_for_item(restored_iid)
    assert trie.is_valid_sid_tokens(restored_toks) is True
    for oos_iid in branch_items[1:]:
        assert trie.is_valid_sid_tokens(trie.tokens_for_item(oos_iid)) is False

    # Per-request filter intersects cleanly with live global OOS
    req_subset = set(branch_items)
    assert trie.allowed_next_tokens(restored_toks[:-1], allowed_item_ids=req_subset) == [
        restored_toks[-1]
    ]

    # Reset restores full catalog in-place
    trie.reset_availability()
    assert trie.available_count == 64
    assert trie.allowed_next_tokens([]) == l0_toks


# ── 4. Drop-In Integration with Decoding & GenerativeRecAgent ─────────────────


def test_drop_in_parity_with_beam_search_grpo_and_rec_agent() -> None:
    cfg = StructuredBenchmarkConfig(
        num_items=64,
        num_categories=4,
        subclusters_per_category=2,
        embed_dim=32,
        cold_start_ratio=0.20,
        out_of_stock_ratio=0.15,
        num_train_sessions=64,
        num_val_sessions=12,
        num_test_sessions=12,
        history_len=4,
        max_relevant_items=6,
        seed=55,
    )
    dataset = StructuredRecBenchmark(cfg).build()
    stage1 = train_rq_vae(
        dataset,
        rq_config=RQVAEConfig(
            input_dim=32, hidden_dim=32, embed_dim=16, num_levels=3, codebook_size=8
        ),
        train_config=RQVAETrainConfig(epochs=15, batch_size=32, revive_every=10),
        device="cpu",
        seed=55,
    )
    model, _ = train_sft(
        dataset,
        stage1.sid_index,
        stage1.vocab,
        model_config=RecModelConfig(
            vocab_size=stage1.vocab.vocab_size, d_model=32, n_heads=4, n_layers=2, max_seq_len=64
        ),
        train_config=SFTTrainConfig(epochs=3, batch_size=32),
        device="cpu",
        seed=55,
    )

    comp_trie = CompressedSemanticIDTrie.from_semantic_trie(stage1.trie)
    session = dataset.test_sessions[0]
    prompt = build_session_prompt(
        session.history_item_ids,
        stage1.sid_index,
        stage1.vocab,
        think_tokens=build_default_think_tokens(session, stage1.vocab),
    )

    allowed_ids = {it.item_id for it in dataset.catalog if it.in_stock}
    ref_cands = constrained_beam_search(
        model,
        prompt,
        stage1.trie,
        stage1.vocab,
        beam_size=10,
        top_k=8,
        allowed_item_ids=allowed_ids,
    )
    comp_cands = constrained_beam_search(
        model, prompt, comp_trie, stage1.vocab, beam_size=10, top_k=8, allowed_item_ids=allowed_ids
    )
    assert [c.item_id for c in comp_cands] == [c.item_id for c in ref_cands]
    assert [c.sid_tokens for c in comp_cands] == [c.sid_tokens for c in ref_cands]
    for c_ref, c_cmp in zip(ref_cands, comp_cands, strict=True):
        assert c_cmp.score == pytest.approx(c_ref.score, abs=1e-6)

    # Logits processor & batch_allowed_mask parity
    logits = torch.zeros((2, stage1.vocab.vocab_size), dtype=torch.float32)
    mask_int = comp_trie.make_item_mask(allowed_ids)
    proc_ref = TrieConstrainedLogitsProcessor(stage1.trie)(logits, [[], []], allowed_masks=mask_int)
    proc_cmp = TrieConstrainedLogitsProcessor(comp_trie)(logits, [[], []], allowed_masks=mask_int)
    assert torch.equal(torch.isfinite(proc_ref), torch.isfinite(proc_cmp))
    batch_bool = comp_trie.batch_allowed_mask([[], []], allowed_masks=mask_int)
    assert torch.equal(batch_bool, torch.isfinite(proc_cmp))

    # Unconstrained beam search & GRPO group rollout parity
    unc = unconstrained_beam_search(model, prompt, comp_trie, stage1.vocab, beam_size=8, top_k=6)
    assert len(unc) == 6
    p_ids, p_mask = left_pad_sequences([prompt], stage1.vocab.pad_id, torch.device("cpu"))
    rollout = sample_constrained_group(
        model, p_ids, p_mask, comp_trie, stage1.vocab, group_size=4, allowed_masks=[mask_int]
    )
    assert bool(rollout.valid_mask.all().item())
    assert all(iid in allowed_ids for iid in rollout.item_ids[0])

    # Full GenerativeRecAgent runs seamlessly with CompressedSemanticIDTrie
    agent = GenerativeRecAgent(
        model=model,
        rq_vae=stage1.rq_vae,
        sid_index=stage1.sid_index,
        trie=comp_trie,
        vocab=stage1.vocab,
        catalog=dataset.catalog,
        memory=UserPreferenceMemory(),
        num_categories=dataset.num_categories,
    )
    trace = agent.recommend(session, top_k=8, beam_size=10, max_reflections=1)
    assert len(trace.recommendations) == 8
    assert trace.final_audit.invalid_sids == 0
    assert trace.final_audit.constraint_violations == 0


# ── 5. Real Measured Memory Compression & 100K-1M Scale Stress Tests ──────────


def test_memory_compression_ratio_against_pointer_trie_10k_catalog() -> None:
    n_items = 10_000
    vocab, raw_sids = _generate_unique_raw_sids(
        n_items, num_levels=3, codebook_size=64, max_disambig_size=16, seed=42
    )
    ptr_trie = SemanticIDTrie(vocab)
    for iid, raw in enumerate(raw_sids.tolist()):
        ptr_trie.insert_item(iid, raw)

    comp_trie = CompressedSemanticIDTrie.from_raw_sids(
        raw_sids, np.arange(n_items, dtype=np.int64), vocab, dense_l1_max_entries=16_384
    )

    ptr_mem = estimate_pointer_trie_bytes(ptr_trie)
    comp_bytes = comp_trie.memory_bytes()
    comp_stats = comp_trie.stats()

    total_ratio = ptr_mem["total_bytes"] / float(comp_bytes)
    structure_only_ratio = ptr_mem["structure_only_bytes"] / float(comp_bytes)

    assert comp_stats.num_items == n_items
    assert comp_stats.bytes_per_item < 64.0
    # Honest guarantee: >= 10x vs actual SemanticIDTrie AND >= 5x even vs stripped pointer-dict trie
    assert total_ratio >= 10.0, f"Expected >=10x total compression, got {total_ratio:.2f}x"
    assert structure_only_ratio >= 5.0, (
        f"Expected >=5x structure-only compression, got {structure_only_ratio:.2f}x"
    )


@pytest.mark.parametrize("n_items", [100_000, 1_000_000])
def test_large_scale_compressed_trie_100k_to_1m_sids(n_items: int) -> None:
    vocab, raw_sids = _generate_unique_raw_sids(
        n_items, num_levels=3, codebook_size=128, max_disambig_size=16, seed=99
    )

    t0 = time.perf_counter()
    trie = CompressedSemanticIDTrie.from_raw_sids(
        raw_sids,
        None,
        vocab,
        dense_l1_max_entries=65_536,
    )
    build_s = time.perf_counter() - t0
    stats = trie.stats()

    assert stats.num_items == n_items
    # Compact memory footprint (< 64 bytes/item -> < 64 MB for 1M SIDs!)
    assert stats.bytes_per_item < 64.0
    assert build_s < 15.0

    # Verify exact lookups and constrained prefix expansions on random sampled items
    rng = np.random.default_rng(1234)
    sample_ids = rng.choice(n_items, size=200, replace=False)
    for iid in sample_ids.tolist():
        toks = trie.tokens_for_item(iid)
        assert len(toks) == vocab.sid_length
        assert trie.lookup_item(toks) == iid
        # Every prefix along the item's path must allow its next token
        node = 0
        for depth in range(vocab.sid_length):
            assert toks[depth] in trie.allowed_next_tokens(toks[:depth])
            node = trie.step_node(node, depth, toks[depth])
            assert node >= 0

    # Dynamic OOS toggle on 5% of catalog WITHOUT rebuilding the trie
    oos_ids = rng.choice(n_items, size=n_items // 20, replace=False)
    t_oos = time.perf_counter()
    matched = trie.set_items_available(oos_ids.tolist(), False)
    oos_s = time.perf_counter() - t_oos
    assert matched == oos_ids.size
    assert trie.available_count == n_items - oos_ids.size
    assert oos_s < 2.0

    for iid in oos_ids[:50].tolist():
        assert trie.is_valid_sid_tokens(trie.tokens_for_item(iid)) is False
    # Check an available item remains valid
    oos_set = set(oos_ids.tolist())
    avail_id = next(i for i in range(n_items) if i not in oos_set)
    assert trie.is_valid_sid_tokens(trie.tokens_for_item(avail_id)) is True


def test_rec_agent_package_exports_and_empty_mask_fallback() -> None:
    import antares_lab.rec_agent as rec_agent

    for symbol in (
        "CatalogBitset",
        "CompressedSemanticIDTrie",
        "CompressedTrieStats",
        "SemanticTrieProtocol",
        "estimate_pointer_trie_bytes",
        "ETEGRecConfig",
        "ETEGRecTrainConfig",
        "ETEGRecJointTrainer",
        "ETEGRecArtifacts",
        "ETEGRecRoundLog",
        "JointAlignmentLoss",
        "JointAlignmentOutput",
        "build_capacity_bounded_sid_index",
        "pack_etegrec_batch",
    ):
        assert hasattr(rec_agent, symbol), f"Missing rec_agent export: {symbol}"

    vocab, raw_sids = _generate_unique_raw_sids(
        24, num_levels=2, codebook_size=6, max_disambig_size=4, seed=13
    )
    trie = CompressedSemanticIDTrie.from_raw_sids(raw_sids, None, vocab)
    assert trie.has_any_eligible(allowed_mask=0) is False
    assert trie.allowed_next_tokens([], allowed_mask=0) == []

    # Empty runtime mask gracefully falls back inside constrained_beam_search
    model = rec_agent.GenerativeRecTransformer(
        RecModelConfig(vocab_size=vocab.vocab_size, d_model=16, n_heads=2, n_layers=1)
    )
    prompt = [vocab.bos_id, vocab.rec_id]
    cands = constrained_beam_search(
        model, prompt, trie, vocab, beam_size=6, top_k=4, allowed_mask=0
    )
    assert len(cands) == 4
    assert all(c.is_valid for c in cands)
