"""Comprehensive TDD unit, causality, fidelity, gradient, and device-parity tests for NSA."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from antares_lab.core import is_mps_available, seed_everything
from antares_lab.generative.sparse_attention import (
    NSA_PRESETS,
    NativeSparseAttention,
    NSAConfig,
    NSACoreAttention,
    TokenCompressor,
    block_topk_attention,
    build_compression_to_selection_matrix,
    build_sparse_attention,
    compute_nsa_sparsity_stats,
    compute_selection_block_indices,
    dense_causal_sdpa,
    generate_niah_workload,
    load_sparse_attn_config,
    run_sparse_attention_benchmark,
    selected_block_attention,
    sliding_window_attention,
)


def _reference_banded_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int | None = None,
) -> torch.Tensor:
    """Independent O(S^2) ground-truth causal (or sliding-window) GQA attention."""
    _, h_q, s_len, d_head = q.shape
    h_kv = k.shape[1]
    group = h_q // h_kv
    k_rep = k.repeat_interleave(group, dim=1)
    v_rep = v.repeat_interleave(group, dim=1)
    scale = 1.0 / math.sqrt(d_head)
    scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scale
    q_idx = torch.arange(s_len, device=q.device)[:, None]
    k_idx = torch.arange(s_len, device=q.device)[None, :]
    valid = k_idx <= q_idx
    if window_size is not None:
        valid = valid & (k_idx >= q_idx - window_size + 1)
    scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
    probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, v_rep.float()).to(q.dtype)


def test_nsa_config_validation_and_derived_properties() -> None:
    """NSAConfig validates all architectural invariants and computes GQA/head dimensions."""
    cfg = NSAConfig(
        hidden_dim=256,
        num_heads=8,
        num_kv_heads=2,
        compress_block_size=32,
        compress_stride=16,
        select_block_size=64,
        num_selected_blocks=8,
        num_initial_blocks=1,
        num_local_blocks=2,
        window_size=128,
    )
    assert cfg.resolved_head_dim == 32
    assert cfg.gqa_group_size == 4
    assert cfg.num_dynamic_selected_blocks == 5

    # Explicit head_dim override works even when num_heads * head_dim != hidden_dim
    cfg_explicit = NSAConfig(
        hidden_dim=192,
        num_heads=6,
        num_kv_heads=2,
        head_dim=48,
        num_selected_blocks=4,
        num_initial_blocks=1,
        num_local_blocks=1,
    )
    assert cfg_explicit.resolved_head_dim == 48
    assert cfg_explicit.gqa_group_size == 3

    with pytest.raises(ValueError, match="hidden_dim"):
        NSAConfig(hidden_dim=0, num_heads=4, num_kv_heads=2)
    with pytest.raises(ValueError, match="num_heads"):
        NSAConfig(hidden_dim=64, num_heads=0, num_kv_heads=1)
    with pytest.raises(ValueError, match="num_kv_heads"):
        NSAConfig(hidden_dim=64, num_heads=6, num_kv_heads=4)
    with pytest.raises(ValueError, match="divisible"):
        NSAConfig(hidden_dim=65, num_heads=4, num_kv_heads=2)
    with pytest.raises(ValueError, match="compress_stride"):
        NSAConfig(
            hidden_dim=64,
            num_heads=4,
            num_kv_heads=2,
            compress_block_size=16,
            compress_stride=32,
        )
    with pytest.raises(ValueError, match="num_selected_blocks"):
        NSAConfig(
            hidden_dim=64,
            num_heads=4,
            num_kv_heads=2,
            num_selected_blocks=2,
            num_initial_blocks=1,
            num_local_blocks=2,
        )
    with pytest.raises(ValueError, match="window_size"):
        NSAConfig(hidden_dim=64, num_heads=4, num_kv_heads=2, window_size=0)
    with pytest.raises(ValueError, match="compress_mode"):
        NSAConfig(
            hidden_dim=64,
            num_heads=4,
            num_kv_heads=2,
            compress_mode="invalid",  # type: ignore[arg-type]
        )


def test_nsa_sparsity_stats_exact_analytical_and_long_context_scaling() -> None:
    """Exact active KV accounting matches hand-derived values and shrinks density at long S."""
    # Hand-worked small sequence: S=8, l=4, d=2, l'=4, n=1, w=2
    # Queries t=0..7:
    # - dense causal KV counts: 1,2,3,4,5,6,7,8 -> avg = 4.5
    # - compressed blocks end at pos 3, 5, 7 (3 blocks):
    #   visible counts for t=0..7: 0, 0, 0, 1, 1, 2, 2, 3 -> avg = 9/8 = 1.125
    # - selected blocks (l'=4, n=1, num_local_blocks=1):
    #   each query attends only to its own current block (1,2,3,4,1,2,3,4) -> sum = 20 -> avg = 2.5
    # - sliding window (w=2):
    #   t=0..7 attend to 1,2,2,2,2,2,2,2 -> sum = 15 -> avg = 1.875
    cfg_small = NSAConfig(
        hidden_dim=64,
        num_heads=4,
        num_kv_heads=2,
        compress_block_size=4,
        compress_stride=2,
        select_block_size=4,
        num_selected_blocks=1,
        num_initial_blocks=0,
        num_local_blocks=1,
        window_size=2,
    )
    stats_small = compute_nsa_sparsity_stats(seq_len=8, config=cfg_small)
    assert stats_small.seq_len == 8
    assert math.isclose(stats_small.dense_causal_pairs_per_query, 4.5, rel_tol=1e-6)
    assert math.isclose(stats_small.compressed_kv_tokens_avg, 9.0 / 8.0, rel_tol=1e-6)
    assert math.isclose(stats_small.selected_kv_tokens_avg, 20.0 / 8.0, rel_tol=1e-6)
    assert math.isclose(stats_small.sliding_kv_tokens_avg, 15.0 / 8.0, rel_tol=1e-6)
    assert math.isclose(
        stats_small.total_effective_kv_tokens_avg,
        (9.0 + 20.0 + 15.0) / 8.0,
        rel_tol=1e-6,
    )

    # Long context scaling: S=4096 with realistic NSA config achieves > 3x KV reduction
    cfg_long = NSAConfig(
        hidden_dim=256,
        num_heads=8,
        num_kv_heads=2,
        compress_block_size=32,
        compress_stride=16,
        select_block_size=64,
        num_selected_blocks=6,
        num_initial_blocks=1,
        num_local_blocks=2,
        window_size=128,
    )
    stats_1k = compute_nsa_sparsity_stats(seq_len=1024, config=cfg_long)
    stats_4k = compute_nsa_sparsity_stats(seq_len=4096, config=cfg_long)
    assert stats_4k.density_ratio < stats_1k.density_ratio
    assert stats_4k.kv_reduction_factor > 3.0


@pytest.mark.parametrize(("num_heads", "num_kv_heads"), [(4, 4), (8, 2), (6, 1)])
def test_dense_causal_sdpa_matches_explicit_gqa_reference(
    num_heads: int, num_kv_heads: int
) -> None:
    """dense_causal_sdpa matches independent O(S^2) GQA causal reference across MHA/GQA/MQA."""
    seed_everything(101 + num_heads * 7 + num_kv_heads)
    q = torch.randn(2, num_heads, 37, 32, dtype=torch.float32)
    k = torch.randn(2, num_kv_heads, 37, 32, dtype=torch.float32)
    v = torch.randn(2, num_kv_heads, 37, 32, dtype=torch.float32)

    out = dense_causal_sdpa(q, k, v)
    ref = _reference_banded_causal_attention(q, k, v, window_size=None)
    assert out.shape == q.shape
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("window_size", [1, 5, 17, 64])
def test_sliding_window_attention_exact_parity_and_zero_future_leakage(
    window_size: int,
) -> None:
    """Chunked sliding_window_attention matches O(S^2) reference and leaks zero future info."""
    seed_everything(202 + window_size)
    seq_len = 43
    q = torch.randn(2, 8, seq_len, 32, dtype=torch.float32)
    k = torch.randn(2, 2, seq_len, 32, dtype=torch.float32)
    v = torch.randn(2, 2, seq_len, 32, dtype=torch.float32)

    out = sliding_window_attention(q, k, v, window_size=window_size, chunk_size=7)
    ref = _reference_banded_causal_attention(q, k, v, window_size=window_size)
    assert out.shape == q.shape
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # Mutate future tokens strictly after cutoff -> prefix output must stay bit-identical
    cutoff = 19
    k_mut = k.clone()
    v_mut = v.clone()
    k_mut[:, :, cutoff + 1 :, :] = 999.0
    v_mut[:, :, cutoff + 1 :, :] = -999.0
    out_mut = sliding_window_attention(q, k_mut, v_mut, window_size=window_size, chunk_size=7)
    assert torch.allclose(out[:, :, : cutoff + 1, :], out_mut[:, :, : cutoff + 1, :], atol=1e-6)


def test_compression_to_selection_overlap_matrix_exactness() -> None:
    """Overlap mapping preserves probability mass and matches exact fractional intervals."""
    eye = build_compression_to_selection_matrix(
        seq_len=64,
        compress_block_size=16,
        compress_stride=16,
        select_block_size=16,
    )
    assert eye.shape == (4, 4)
    assert torch.allclose(eye, torch.eye(4), atol=1e-6)

    mat = build_compression_to_selection_matrix(
        seq_len=192,
        compress_block_size=32,
        compress_stride=16,
        select_block_size=64,
    )
    assert mat.shape == (11, 3)
    assert torch.allclose(mat.sum(dim=-1), torch.ones(11), atol=1e-6)
    expected_col1 = torch.tensor([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0])
    assert torch.allclose(mat[:, 1], expected_col1, atol=1e-6)

    # Short sequence with zero complete compressed blocks returns empty (0, N_slc)
    empty = build_compression_to_selection_matrix(
        seq_len=10,
        compress_block_size=32,
        compress_stride=16,
        select_block_size=16,
    )
    assert empty.shape == (0, 1)


def test_gqa_selection_indices_causality_anchors_and_group_sharing() -> None:
    """Selection sums scores per GQA group, enforces causality, and locks initial/local blocks."""
    seq_len = 128
    l_cmp, d_cmp, l_slc = 16, 8, 16
    n_cmp = (seq_len - l_cmp) // d_cmp + 1  # 15 blocks
    n_slc = math.ceil(seq_len / l_slc)  # 8 blocks
    b_size, h_q, h_kv = 1, 8, 2

    # Craft compression probabilities where group 0 prefers blocks {2, 4} and group 1 prefers {3, 5}
    probs = torch.full((b_size, h_q, seq_len, n_cmp), 1e-4, dtype=torch.float32)
    # Block j=2 covers [32,48) -> cmp idx 4 ([32,48)); j=4 -> cmp idx 8 ([64,80))
    probs[:, 0:4, 120, 4] = 0.55
    probs[:, 0:4, 120, 8] = 0.35
    # Block j=3 covers [48,64) -> cmp idx 6 ([48,64)); j=5 -> cmp idx 10 ([80,96))
    probs[:, 4:8, 120, 6] = 0.50
    probs[:, 4:8, 120, 10] = 0.40

    sel_idx, sel_valid, group_scores = compute_selection_block_indices(
        compression_probs=probs,
        seq_len=seq_len,
        compress_block_size=l_cmp,
        compress_stride=d_cmp,
        select_block_size=l_slc,
        num_selected_blocks=4,
        num_initial_blocks=1,
        num_local_blocks=1,
        num_kv_heads=h_kv,
    )

    assert sel_idx.shape == (b_size, h_kv, seq_len, 4)
    assert sel_valid.shape == (b_size, h_kv, seq_len, 4)
    assert group_scores.shape == (b_size, h_kv, seq_len, n_slc)

    # Strict causality and uniqueness for every query position and KV group
    q_blocks = torch.arange(seq_len) // l_slc
    for h in range(h_kv):
        for t in range(seq_len):
            row = sel_idx[0, h, t].tolist()
            assert len(set(row)) == 4
            for slot_idx, blk_id in enumerate(row):
                if sel_valid[0, h, t, slot_idx]:
                    assert blk_id <= int(q_blocks[t])
                else:
                    assert blk_id > int(q_blocks[t])

    # Early token t=0 has only block 0 causally valid
    assert int(sel_valid[0, 0, 0].sum().item()) == 1
    assert int(sel_idx[0, 0, 0][sel_valid[0, 0, 0]][0].item()) == 0

    # At t=120 (block 7): fixed initial=0 + local=7 + dynamic group-specific top-2
    assert set(sel_idx[0, 0, 120].tolist()) == {0, 2, 4, 7}
    assert set(sel_idx[0, 1, 120].tolist()) == {0, 3, 5, 7}


def test_selected_block_attention_exact_dense_equivalence_chunk_invariance_and_causality() -> None:
    """Full-budget selected attention matches dense SDPA regardless of block order or chunk size."""
    seed_everything(303)
    b_size, h_q, h_kv, seq_len, d_head = 2, 8, 2, 53, 32
    l_slc = 12
    n_slc = math.ceil(seq_len / l_slc)  # 5 blocks, non-divisible S!
    q = torch.randn(b_size, h_q, seq_len, d_head, dtype=torch.float32)
    k = torch.randn(b_size, h_kv, seq_len, d_head, dtype=torch.float32)
    v = torch.randn(b_size, h_kv, seq_len, d_head, dtype=torch.float32)

    # Deliberately shuffled block order [4, 1, 3, 0, 2] covering all blocks
    perm = torch.tensor([4, 1, 3, 0, 2], dtype=torch.long)
    sel_idx = perm.view(1, 1, 1, n_slc).expand(b_size, h_kv, seq_len, n_slc).clone()
    q_blocks = (torch.arange(seq_len) // l_slc).view(1, 1, seq_len, 1)
    sel_valid = sel_idx <= q_blocks

    out_c7 = selected_block_attention(
        q, k, v, sel_idx, sel_valid, select_block_size=l_slc, query_chunk_size=7
    )
    out_c64 = selected_block_attention(
        q, k, v, sel_idx, sel_valid, select_block_size=l_slc, query_chunk_size=64
    )
    dense_ref = dense_causal_sdpa(q, k, v)

    assert torch.allclose(out_c7, out_c64, atol=1e-6)
    assert torch.allclose(out_c7, dense_ref, atol=1e-5, rtol=1e-5)

    # Partial selection (2 blocks per query) matches explicit per-token subset mask & stays causal
    sel_partial = torch.zeros((b_size, h_kv, seq_len, 2), dtype=torch.long)
    sel_partial[..., 0] = 0
    sel_partial[..., 1] = torch.clamp(torch.arange(seq_len) // l_slc, min=1).view(1, 1, seq_len)
    sel_partial_valid = sel_partial <= q_blocks
    out_partial = selected_block_attention(
        q, k, v, sel_partial, sel_partial_valid, select_block_size=l_slc, query_chunk_size=11
    )

    # Independent verification on query t=40 (block 3 -> blocks {0, 3} -> tokens [0..11] U [36..40])
    t_probe = 40
    allowed_tokens = list(range(0, 12)) + list(range(36, 41))
    group = h_q // h_kv
    k_sub = k[:, :, allowed_tokens, :].repeat_interleave(group, dim=1)
    v_sub = v[:, :, allowed_tokens, :].repeat_interleave(group, dim=1)
    logits = torch.matmul(q[:, :, t_probe : t_probe + 1, :], k_sub.transpose(-2, -1)) / math.sqrt(
        d_head
    )
    expected_t = torch.matmul(F.softmax(logits, dim=-1), v_sub).squeeze(2)
    assert torch.allclose(out_partial[:, :, t_probe, :], expected_t, atol=1e-5)

    # Causality check: mutate tokens after cutoff
    cutoff = 25
    k_mut = k.clone()
    v_mut = v.clone()
    k_mut[:, :, cutoff + 1 :, :] = 1234.0
    v_mut[:, :, cutoff + 1 :, :] = -1234.0
    out_mut = selected_block_attention(
        q,
        k_mut,
        v_mut,
        sel_partial,
        sel_partial_valid,
        select_block_size=l_slc,
        query_chunk_size=11,
    )
    assert torch.allclose(
        out_partial[:, :, : cutoff + 1, :], out_mut[:, :, : cutoff + 1, :], atol=1e-6
    )


def test_block_topk_attention_dense_equivalence_and_needle_retrieval() -> None:
    """block_topk_attention matches dense SDPA at full budget and retrieves a distant needle."""
    seed_everything(404)
    b_size, h_q, h_kv, seq_len, d_head = 1, 8, 2, 128, 32
    q = torch.randn(b_size, h_q, seq_len, d_head) * 0.2
    k = torch.randn(b_size, h_kv, seq_len, d_head) * 0.2
    v = torch.randn(b_size, h_kv, seq_len, d_head) * 0.2

    out_full = block_topk_attention(
        q,
        k,
        v,
        select_block_size=16,
        num_selected_blocks=8,
        num_initial_blocks=1,
        num_local_blocks=1,
    )
    assert torch.allclose(out_full, dense_causal_sdpa(q, k, v), atol=1e-5)

    # Inject a strong distant needle at pos=20 (block 1) and query at t=127 matching it
    needle_key = F.normalize(torch.randn(1, h_kv, 1, d_head), dim=-1) * 14.0
    needle_val = F.normalize(torch.randn(1, h_kv, 1, d_head), dim=-1) * 5.0
    k[:, :, 20:21, :] = needle_key
    v[:, :, 20:21, :] = needle_val
    q[:, :, 127:128, :] = needle_key.repeat_interleave(h_q // h_kv, dim=1)

    out_topk = block_topk_attention(
        q,
        k,
        v,
        select_block_size=16,
        num_selected_blocks=3,
        num_initial_blocks=1,
        num_local_blocks=1,
    )
    out_dense = dense_causal_sdpa(q, k, v)
    cos = float(F.cosine_similarity(out_topk[:, :, 127, :], out_dense[:, :, 127, :], dim=-1).mean())
    assert cos > 0.98


def test_token_compressor_modes_shapes_and_short_sequence() -> None:
    """TokenCompressor handles mean, mlp_residual, mlp modes, short S < l, and step-1 grads."""
    seed_everything(505)
    b_size, h_kv, seq_len, d_head = 2, 2, 48, 32
    l_cmp, d_cmp = 16, 8
    expected_n_cmp = (seq_len - l_cmp) // d_cmp + 1  # 5
    x = torch.randn(b_size, h_kv, seq_len, d_head, requires_grad=True)

    # 1. Exact mean mode
    comp_mean = TokenCompressor(head_dim=d_head, block_size=l_cmp, stride=d_cmp, mode="mean")
    y_mean = comp_mean(x)
    assert y_mean.shape == (b_size, h_kv, expected_n_cmp, d_head)
    for i in range(expected_n_cmp):
        manual = x[:, :, i * d_cmp : i * d_cmp + l_cmp, :].mean(dim=2)
        assert torch.allclose(y_mean[:, :, i, :], manual, atol=1e-6)

    # 2. mlp_residual preserves block-mean geometry at init AND receives non-zero step-1 grads
    comp_res = TokenCompressor(head_dim=d_head, block_size=l_cmp, stride=d_cmp, mode="mlp_residual")
    y_res = comp_res(x)
    assert y_res.shape == (b_size, h_kv, expected_n_cmp, d_head)
    cos_init = float(F.cosine_similarity(y_res, y_mean.detach(), dim=-1).mean().item())
    assert cos_init > 0.99
    y_res.square().mean().backward()
    assert comp_res.pos_embed is not None and comp_res.pos_embed.grad is not None
    assert torch.isfinite(comp_res.pos_embed.grad).all()
    assert float(comp_res.pos_embed.grad.abs().sum().item()) > 0.0

    # 3. Pure mlp mode
    comp_mlp = TokenCompressor(head_dim=d_head, block_size=l_cmp, stride=d_cmp, mode="mlp")
    y_mlp = comp_mlp(x.detach())
    assert y_mlp.shape == (b_size, h_kv, expected_n_cmp, d_head)
    assert torch.isfinite(y_mlp).all()

    # 4. Short sequence S < l yields zero blocks cleanly
    short_x = torch.randn(b_size, h_kv, l_cmp - 1, d_head)
    assert comp_res(short_x).shape == (b_size, h_kv, 0, d_head)


def test_nsa_core_branch_exact_equivalence_to_dense_sdpa() -> None:
    """Each NSA branch reduces identically to dense causal SDPA under full-context limits."""
    seed_everything(606)
    b_size, h_q, h_kv, seq_len, d_head = 2, 8, 2, 37, 32
    q = torch.randn(b_size, h_q, seq_len, d_head)
    k = torch.randn(b_size, h_kv, seq_len, d_head)
    v = torch.randn(b_size, h_kv, seq_len, d_head)
    dense_ref = dense_causal_sdpa(q, k, v)

    # 1. Compressed branch with l=1, d=1, mean mode equals dense causal SDPA
    cfg_cmp = NSAConfig(
        hidden_dim=h_q * d_head,
        num_heads=h_q,
        num_kv_heads=h_kv,
        compress_block_size=1,
        compress_stride=1,
        select_block_size=8,
        num_selected_blocks=5,
        num_initial_blocks=1,
        num_local_blocks=1,
        window_size=64,
        compress_mode="mean",
    )
    core_cmp = NSACoreAttention(cfg_cmp)
    gates_cmp = torch.tensor([1.0, 0.0, 0.0]).view(1, 1, 1, 3).expand(b_size, h_q, seq_len, 3)
    out_cmp = core_cmp(q, k, v, gates=gates_cmp, return_details=True)
    assert torch.allclose(out_cmp.output, dense_ref, atol=1e-5, rtol=1e-5)

    # 2. Selected branch (n >= ceil(S / l')) and Sliding branch (w >= S) each equal dense SDPA
    cfg_full = NSAConfig(
        hidden_dim=h_q * d_head,
        num_heads=h_q,
        num_kv_heads=h_kv,
        compress_block_size=8,
        compress_stride=4,
        select_block_size=8,
        num_selected_blocks=5,
        num_initial_blocks=1,
        num_local_blocks=1,
        window_size=64,
    )
    core_full = NSACoreAttention(cfg_full)
    gates_slc = torch.tensor([0.0, 1.0, 0.0]).view(1, 1, 1, 3).expand(b_size, h_q, seq_len, 3)
    gates_win = torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 1, 3).expand(b_size, h_q, seq_len, 3)

    out_slc = core_full(q, k, v, gates=gates_slc, return_details=True)
    out_win = core_full(q, k, v, gates=gates_win, return_details=True)
    assert torch.allclose(out_slc.output, dense_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_win.output, dense_ref, atol=1e-5, rtol=1e-5)

    # 3. Gate fusion exact linearity across all three branches
    rand_gates = torch.rand(b_size, h_q, seq_len, 3)
    out_mix = core_full(q, k, v, gates=rand_gates, return_details=True)
    assert out_mix.branch_outputs is not None
    expected_mix = (
        rand_gates[..., 0:1] * out_mix.branch_outputs["compressed"]
        + rand_gates[..., 1:2] * out_mix.branch_outputs["selected"]
        + rand_gates[..., 2:3] * out_mix.branch_outputs["sliding"]
    )
    assert torch.allclose(out_mix.output, expected_mix, atol=1e-6)


@pytest.mark.parametrize("seq_len", [1, 7, 16, 45])
def test_nsa_core_strict_causality_and_finite_grads_across_edge_lengths(seq_len: int) -> None:
    """NSACoreAttention stays finite with finite grads for S=1, S<l, S==l, S>l and leaks 0 future."""
    seed_everything(707 + seq_len)
    cfg = NSAConfig(
        hidden_dim=128,
        num_heads=4,
        num_kv_heads=2,
        compress_block_size=16,
        compress_stride=8,
        select_block_size=16,
        num_selected_blocks=3,
        num_initial_blocks=1,
        num_local_blocks=1,
        window_size=12,
        query_chunk_size=11,
    )
    core = NSACoreAttention(cfg)
    q = torch.randn(2, 4, seq_len, 32, requires_grad=True)
    k = torch.randn(2, 2, seq_len, 32, requires_grad=True)
    v = torch.randn(2, 2, seq_len, 32, requires_grad=True)

    res = core(q, k, v, return_details=True)
    assert res.output.shape == q.shape
    assert torch.isfinite(res.output).all()
    assert res.gates is not None
    assert (res.gates > 0.0).all() and (res.gates < 1.0).all()

    res.output.square().mean().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()

    if seq_len >= 20:
        cutoff = seq_len // 2
        q_mut = q.detach().clone()
        k_mut = k.detach().clone()
        v_mut = v.detach().clone()
        q_mut[:, :, cutoff + 1 :, :] = 77.0
        k_mut[:, :, cutoff + 1 :, :] = -88.0
        v_mut[:, :, cutoff + 1 :, :] = 99.0
        with torch.no_grad():
            res_orig = core(q.detach(), k.detach(), v.detach(), return_details=True)
            res_mut = core(q_mut, k_mut, v_mut, return_details=True)
        assert torch.allclose(
            res_orig.output[:, :, : cutoff + 1, :],
            res_mut.output[:, :, : cutoff + 1, :],
            atol=1e-6,
        )
        assert res_orig.branch_outputs is not None and res_mut.branch_outputs is not None
        for branch_name in ("compressed", "selected", "sliding"):
            assert torch.allclose(
                res_orig.branch_outputs[branch_name][:, :, : cutoff + 1, :],
                res_mut.branch_outputs[branch_name][:, :, : cutoff + 1, :],
                atol=1e-6,
            )


def test_nsa_core_needle_in_haystack_retrieves_distant_block_unlike_sliding_window() -> None:
    """NSA routes compressed scores to select a distant needle block missed by sliding window."""
    seed_everything(808)
    b_size, h_q, h_kv, seq_len, d_head = 1, 8, 2, 256, 32
    cfg = NSAConfig(
        hidden_dim=h_q * d_head,
        num_heads=h_q,
        num_kv_heads=h_kv,
        compress_block_size=16,
        compress_stride=8,
        select_block_size=32,
        num_selected_blocks=4,  # 1 initial + 1 local + 2 dynamic
        num_initial_blocks=1,
        num_local_blocks=1,
        window_size=32,
        compress_mode="mlp_residual",
    )
    core = NSACoreAttention(cfg)
    core.eval()

    q = torch.randn(b_size, h_q, seq_len, d_head) * 0.15
    k = torch.randn(b_size, h_kv, seq_len, d_head) * 0.15
    v = torch.randn(b_size, h_kv, seq_len, d_head) * 0.15

    # Place distant needle at pos=75 (selection block 2: [64, 96)), far outside window [224, 255]
    needle_pos = 75
    needle_block = needle_pos // cfg.select_block_size
    needle_key = F.normalize(torch.randn(1, h_kv, 1, d_head), dim=-1) * 18.0
    needle_val = F.normalize(torch.randn(1, h_kv, 1, d_head), dim=-1) * 6.0
    k[:, :, needle_pos : needle_pos + 1, :] = needle_key
    v[:, :, needle_pos : needle_pos + 1, :] = needle_val
    q[:, :, -1:, :] = needle_key.repeat_interleave(h_q // h_kv, dim=1)

    with torch.no_grad():
        dense_out = dense_causal_sdpa(q, k, v)
        win_out = sliding_window_attention(q, k, v, window_size=cfg.window_size)
        nsa_res = core(q, k, v, return_details=True)

    assert nsa_res.selected_block_indices is not None
    assert nsa_res.branch_outputs is not None
    # Every KV head group selected the exact needle block (block 2) for the final query
    for h in range(h_kv):
        assert needle_block in nsa_res.selected_block_indices[0, h, -1].tolist()

    cos_slc = float(
        F.cosine_similarity(
            nsa_res.branch_outputs["selected"][:, :, -1, :], dense_out[:, :, -1, :], dim=-1
        ).mean()
    )
    cos_nsa = float(
        F.cosine_similarity(nsa_res.output[:, :, -1, :], dense_out[:, :, -1, :], dim=-1).mean()
    )
    cos_win = float(
        F.cosine_similarity(win_out[:, :, -1, :], dense_out[:, :, -1, :], dim=-1).mean()
    )
    assert cos_slc > 0.98
    assert cos_nsa > 0.90
    assert cos_win < 0.35


@pytest.mark.parametrize("use_branch_specific_kv", [True, False])
def test_native_sparse_attention_end_to_end_causality_and_full_parameter_gradients(
    use_branch_specific_kv: bool,
) -> None:
    """NativeSparseAttention is strictly causal, natively trainable, and has 0 unused params."""
    seed_everything(909 + int(use_branch_specific_kv))
    cfg = NSAConfig(
        hidden_dim=128,
        num_heads=4,
        num_kv_heads=2,
        compress_block_size=16,
        compress_stride=8,
        select_block_size=16,
        num_selected_blocks=3,
        num_initial_blocks=1,
        num_local_blocks=1,
        window_size=16,
        use_branch_specific_kv=use_branch_specific_kv,
    )
    layer = NativeSparseAttention(cfg)
    x = torch.randn(2, 48, 128, requires_grad=True)

    res = layer(x, return_details=True)
    assert res.output.shape == x.shape
    assert torch.isfinite(res.output).all()
    assert res.gates is not None and res.gates.shape == (2, 4, 48, 3)
    assert (res.gates > 0.0).all() and (res.gates < 1.0).all()
    assert res.sparsity_stats is not None and res.sparsity_stats.seq_len == 48

    # Every single parameter must participate and receive finite non-zero gradients
    target = torch.randn_like(res.output)
    loss_before = F.mse_loss(res.output, target)
    loss_before.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in layer.named_parameters():
        assert param.grad is not None, f"Parameter {name} received no gradient"
        assert torch.isfinite(param.grad).all(), f"Parameter {name} has non-finite gradient"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Parameter {name} has zero gradient"

    # Strict end-to-end causality check
    cutoff = 21
    x_clean = x.detach().clone()
    x_mut = x_clean.clone()
    x_mut[:, cutoff + 1 :, :] = 42.0
    layer.eval()
    with torch.no_grad():
        out_clean = layer(x_clean).output
        out_mut = layer(x_mut).output
    assert torch.allclose(out_clean[:, : cutoff + 1, :], out_mut[:, : cutoff + 1, :], atol=1e-6)

    # Single optimizer step lowers loss (verifying native end-to-end trainability)
    layer.train()
    opt = torch.optim.AdamW(layer.parameters(), lr=3e-3)
    opt.zero_grad()
    loss_step0 = F.mse_loss(layer(x_clean).output, target)
    loss_step0.backward()
    opt.step()
    with torch.no_grad():
        loss_step1 = F.mse_loss(layer(x_clean).output, target)
    assert float(loss_step1.item()) < float(loss_step0.item())


def test_build_sparse_attention_presets_and_error_handling() -> None:
    """build_sparse_attention constructs all registered presets and rejects unknown names."""
    assert {"nsa", "nsa_shared_kv", "nsa_compact"}.issubset(set(NSA_PRESETS.keys()))
    for preset_name in NSA_PRESETS:
        mod = build_sparse_attention(preset_name, hidden_dim=128, num_heads=4, num_kv_heads=2)
        assert isinstance(mod, NativeSparseAttention)
        x = torch.randn(1, 32, 128)
        out = mod(x).output
        assert out.shape == x.shape
        assert torch.isfinite(out).all()

    with pytest.raises(ValueError, match="Unknown sparse attention preset"):
        build_sparse_attention("nonexistent_preset")


def test_nsa_mps_cpu_numerical_parity_and_gradients() -> None:
    """NSACoreAttention and NativeSparseAttention match between CPU and MPS in fp32 and fp16."""
    if not is_mps_available():
        pytest.skip("MPS backend is not available on this host.")

    seed_everything(1010)
    mps = torch.device("mps")
    cfg = NSAConfig(
        hidden_dim=128,
        num_heads=4,
        num_kv_heads=2,
        compress_block_size=16,
        compress_stride=8,
        select_block_size=16,
        num_selected_blocks=4,
        num_initial_blocks=1,
        num_local_blocks=1,
        window_size=24,
        query_chunk_size=16,
    )
    layer_cpu = NativeSparseAttention(cfg).eval()
    layer_mps = NativeSparseAttention(cfg).to(mps).eval()
    layer_mps.load_state_dict(layer_cpu.state_dict())

    x_cpu = torch.randn(2, 64, 128, dtype=torch.float32)

    # 1. FP32 forward parity + selection parity
    with torch.no_grad():
        res_cpu = layer_cpu(x_cpu, return_details=True)
        res_mps = layer_mps(x_cpu.to(mps), return_details=True)

    assert res_cpu.output.shape == res_mps.output.shape
    cos_fp32 = float(
        F.cosine_similarity(res_cpu.output, res_mps.output.cpu(), dim=-1).mean().item()
    )
    assert cos_fp32 > 0.9999
    assert torch.allclose(res_cpu.output, res_mps.output.cpu(), atol=1e-4, rtol=1e-4)

    # 2. FP16 forward parity on MPS
    layer_mps_fp16 = NativeSparseAttention(cfg).to(device=mps, dtype=torch.float16).eval()
    layer_mps_fp16.load_state_dict(
        {k: v.to(device=mps, dtype=torch.float16) for k, v in layer_cpu.state_dict().items()}
    )
    with torch.no_grad():
        out_mps_fp16 = layer_mps_fp16(x_cpu.to(device=mps, dtype=torch.float16)).output
    assert out_mps_fp16.dtype == torch.float16
    assert torch.isfinite(out_mps_fp16).all()
    cos_fp16 = float(
        F.cosine_similarity(res_cpu.output, out_mps_fp16.float().cpu(), dim=-1).mean().item()
    )
    assert cos_fp16 > 0.995

    # 3. Finite gradients on MPS backward pass
    layer_mps_train = NativeSparseAttention(cfg).to(mps).train()
    x_mps = x_cpu.to(mps).detach().requires_grad_(True)
    out_train = layer_mps_train(x_mps).output
    out_train.square().mean().backward()
    assert x_mps.grad is not None and torch.isfinite(x_mps.grad).all()
    for name, param in layer_mps_train.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"MPS bad grad: {name}"


def test_nsa_bfloat16_dropout_determinism_and_error_guards() -> None:
    """NSA handles bfloat16 cleanly, keeps eval() deterministic with dropout, and rejects bad shapes."""
    seed_everything(1111)
    cfg = NSAConfig(
        hidden_dim=128,
        num_heads=4,
        num_kv_heads=2,
        compress_block_size=16,
        compress_stride=8,
        select_block_size=16,
        num_selected_blocks=3,
        num_initial_blocks=1,
        num_local_blocks=1,
        window_size=16,
        dropout=0.1,
    )
    layer = NativeSparseAttention(cfg).to(dtype=torch.bfloat16)
    x = torch.randn(1, 32, 128, dtype=torch.bfloat16)

    # Train mode runs with dropout cleanly
    layer.train()
    out_train = layer(x).output
    assert out_train.dtype == torch.bfloat16
    assert torch.isfinite(out_train).all()

    # Eval mode is strictly deterministic even with dropout > 0
    layer.eval()
    with torch.no_grad():
        out_eval_1 = layer(x).output
        out_eval_2 = layer(x).output
    assert torch.equal(out_eval_1, out_eval_2)

    # Invalid hidden dim / ndim guards
    with pytest.raises(ValueError, match="3D"):
        layer(torch.randn(32, 128, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="hidden_dim"):
        layer(torch.randn(1, 32, 64, dtype=torch.bfloat16))

    core_no_gate = NSACoreAttention(cfg, use_internal_gate=False)
    q = torch.randn(1, 4, 16, 32)
    k = torch.randn(1, 2, 16, 32)
    v = torch.randn(1, 2, 16, 32)
    with pytest.raises(ValueError, match="gates"):
        core_no_gate(q, k, v)


@pytest.mark.parametrize("decode_steps", [1, 8])
def test_nsa_cached_decode_matches_full_prefill_suffix(decode_steps: int) -> None:
    """Cached suffix/decode queries (S_q <= S_kv) match full prefill suffix identically."""
    seed_everything(1212 + decode_steps)
    b_size, h_q, h_kv, s_kv, d_head = 2, 8, 2, 96, 32
    cfg = NSAConfig(
        hidden_dim=h_q * d_head,
        num_heads=h_q,
        num_kv_heads=h_kv,
        compress_block_size=16,
        compress_stride=8,
        select_block_size=16,
        num_selected_blocks=4,
        num_initial_blocks=1,
        num_local_blocks=1,
        window_size=24,
        query_chunk_size=16,
    )
    core = NSACoreAttention(cfg).eval()
    q = torch.randn(b_size, h_q, s_kv, d_head)
    k = torch.randn(b_size, h_kv, s_kv, d_head)
    v = torch.randn(b_size, h_kv, s_kv, d_head)
    q_dec = q[:, :, -decode_steps:, :]

    with torch.no_grad():
        # 1. Dense SDPA prefill vs decode
        dense_pre = dense_causal_sdpa(q, k, v)[:, :, -decode_steps:, :]
        dense_dec = dense_causal_sdpa(q_dec, k, v)
        assert torch.allclose(dense_dec, dense_pre, atol=1e-5)

        # 2. Sliding window prefill vs decode
        win_pre = sliding_window_attention(q, k, v, window_size=cfg.window_size)[
            :, :, -decode_steps:, :
        ]
        win_dec = sliding_window_attention(q_dec, k, v, window_size=cfg.window_size)
        assert torch.allclose(win_dec, win_pre, atol=1e-5)

        # 3. Block Top-K prefill vs decode
        topk_pre = block_topk_attention(
            q,
            k,
            v,
            select_block_size=cfg.select_block_size,
            num_selected_blocks=cfg.num_selected_blocks,
            num_initial_blocks=cfg.num_initial_blocks,
            num_local_blocks=cfg.num_local_blocks,
        )[:, :, -decode_steps:, :]
        topk_dec = block_topk_attention(
            q_dec,
            k,
            v,
            select_block_size=cfg.select_block_size,
            num_selected_blocks=cfg.num_selected_blocks,
            num_initial_blocks=cfg.num_initial_blocks,
            num_local_blocks=cfg.num_local_blocks,
        )
        assert torch.allclose(topk_dec, topk_pre, atol=1e-5)

        # 4. Full NSA prefill vs cached-compressed decode
        nsa_pre = core(q, k, v, return_details=True)
        cached_cmp = core.compress_kv(k, v)
        nsa_dec = core(q_dec, k, v, compressed_kv=cached_cmp, return_details=True)
        assert torch.allclose(nsa_dec.output, nsa_pre.output[:, :, -decode_steps:, :], atol=1e-5)
        assert nsa_pre.selected_block_indices is not None
        assert nsa_dec.selected_block_indices is not None
        assert torch.equal(
            nsa_dec.selected_block_indices,
            nsa_pre.selected_block_indices[:, :, -decode_steps:, :],
        )


def test_generate_niah_workload_shapes_placements_and_determinism() -> None:
    """generate_niah_workload alternates interior/boundary needles deterministically with outliers."""
    wl_a = generate_niah_workload(
        seq_len=512,
        num_heads=8,
        num_kv_heads=2,
        head_dim=32,
        depths=(0.20, 0.50, 0.75),
        trials_per_depth=2,
        needle_len=6,
        select_block_size=32,
        num_sink_tokens=4,
        recent_window=32,
        num_outlier_channels=4,
        seed=77,
    )
    wl_b = generate_niah_workload(
        seq_len=512,
        num_heads=8,
        num_kv_heads=2,
        head_dim=32,
        depths=(0.20, 0.50, 0.75),
        trials_per_depth=2,
        needle_len=6,
        select_block_size=32,
        num_sink_tokens=4,
        recent_window=32,
        num_outlier_channels=4,
        seed=77,
    )
    assert wl_a.q.shape == (6, 8, 1, 32)
    assert wl_a.k.shape == (6, 2, 512, 32)
    assert wl_a.v.shape == (6, 2, 512, 32)
    assert torch.equal(wl_a.q, wl_b.q)
    assert torch.equal(wl_a.k, wl_b.k)
    assert wl_a.is_boundary_straddle == (False, False, True, True, False, False)
    # Boundary-straddling needles must span two consecutive 32-token blocks
    for pos, is_bnd in zip(wl_a.needle_positions, wl_a.is_boundary_straddle, strict=True):
        if is_bnd:
            assert pos // 32 < (pos + wl_a.needle_len - 1) // 32
        else:
            assert pos // 32 == (pos + wl_a.needle_len - 1) // 32

    with pytest.raises(ValueError, match="num_kv_heads"):
        generate_niah_workload(num_heads=7, num_kv_heads=2)
    with pytest.raises(ValueError, match="seq_len"):
        generate_niah_workload(seq_len=64, select_block_size=64)


def test_sparse_attention_benchmark_end_to_end_cpu_smoke(tmp_path: Path) -> None:
    """Mini CPU run exercises Suites A/B/C, NSA x Sink-KIVI co-design, JSON, Markdown & 300-DPI PNG."""
    mini_cfg = {
        "suite_name": "sparse_attn_smoke",
        "seed": 42,
        "hardware": {"device": "cpu", "dtype": "float32"},
        "profiling": {"warmup_runs": 1, "timed_runs": 2},
        "model": {
            "batch_size": 2,
            "num_heads": 8,
            "num_kv_heads": 2,
            "head_dim": 32,
            "num_layers": 4,
        },
        "nsa": {
            "compress_block_size": 16,
            "compress_stride": 8,
            "select_block_size": 32,
            "num_selected_blocks": 5,
            "num_initial_blocks": 1,
            "num_local_blocks": 2,
            "window_size": 48,
            "compress_mode": "mlp_residual",
            "query_chunk_size": 32,
            "gate_calib_steps": 8,
            "gate_calib_lr": 0.05,
        },
        "suite_a": {
            "seq_lens": [256, 512],
            "methods": ["dense_sdpa", "sliding_window", "block_topk", "nsa_3branch"],
        },
        "suite_b": {
            "seq_len": 512,
            "depths": [0.20, 0.45, 0.70],
            "trials_per_depth": 1,
            "needle_len": 6,
            "num_sink_tokens": 4,
            "recent_window": 32,
            "num_outlier_channels": 4,
        },
        "suite_c": {
            "seq_len": 512,
            "group_size": 32,
            "num_sink_tokens": 4,
            "recent_window": 32,
            "methods": [
                "dense_fp16",
                "nsa_fp16",
                "nsa_naive_int4",
                "nsa_sink_kivi_int4",
                "nsa_naive_int2",
                "nsa_sink_kivi_int2",
            ],
        },
        "outputs": {
            "json_path": "out/sparse_smoke.json",
            "chart_path": "out/sparse_smoke.png",
        },
    }

    report = run_sparse_attention_benchmark(
        mini_cfg,
        device_override="cpu",
        generate_plots=True,
        root_dir=tmp_path,
    )
    assert len(report.suite_a_records) == 2 * 4
    assert len(report.suite_b_records) == 3 * 4
    assert len(report.suite_c_records) == 6

    # NSA outperforms sliding window on distant NIAH retrieval at S=512
    by_a = {(r.seq_len, r.method): r for r in report.suite_a_records}
    assert (
        by_a[(512, "nsa_3branch")].attn_cosine_sim > by_a[(512, "sliding_window")].attn_cosine_sim
    )
    assert by_a[(512, "nsa_3branch")].decode_kv_reduction > 1.0

    # NSA x Sink-KIVI 4-bit compounds storage compression with NSA active token sparsity
    by_c = {r.method: r for r in report.suite_c_records}
    assert by_c["nsa_sink_kivi_int4"].storage_compression_ratio > 2.0
    assert (
        by_c["nsa_sink_kivi_int4"].effective_decode_bw_reduction
        > by_c["nsa_fp16"].effective_decode_bw_reduction
    )
    assert by_c["nsa_sink_kivi_int4"].attn_cosine_sim > by_c["nsa_naive_int2"].attn_cosine_sim

    # Markdown tables, JSON payload, and 300-DPI PNG chart are cleanly generated
    assert "nsa_3branch" in report.to_markdown_suite_a()
    assert "boundary" in report.to_markdown_suite_b()
    assert "Sink-KIVI 4-bit" in report.to_markdown_suite_c()

    json_out = tmp_path / "out" / "sparse_smoke.json"
    chart_out = tmp_path / "out" / "sparse_smoke.png"
    assert json_out.exists()
    assert chart_out.exists() and chart_out.stat().st_size > 20_000
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["suite_name"] == "sparse_attn_smoke"
    assert len(payload["suite_a"]["records"]) == 8
    assert len(payload["suite_c"]["records"]) == 6

    # Missing config file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_sparse_attn_config(tmp_path / "does_not_exist.yaml")
