"""Core sparse attention operators, exact causal masking, and sparsity accounting."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from antares_lab.generative.sparse_attention.config import NSAConfig, NSASparsityStats


def _validate_qkv_tensors(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[int, int, int, int, int, int]:
    """Validate 4D GQA inputs ``q: (B, H_q, S_q, D)`` and ``k, v: (B, H_kv, S_kv, D)``.

    Supports both full prefill (``S_q == S_kv``) and causal suffix/decode queries
    (``1 <= S_q < S_kv`` positioned at ``[S_kv - S_q, S_kv)``).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D (B, H, S, D) tensors, got q={tuple(q.shape)}, "
            f"k={tuple(k.shape)}, v={tuple(v.shape)}."
        )
    if k.shape != v.shape:
        raise ValueError(f"k and v shapes must match, got k={tuple(k.shape)}, v={tuple(v.shape)}.")
    batch, h_q, s_q, d_head = q.shape
    b_k, h_kv, s_kv, d_k = k.shape
    if batch != b_k or d_head != d_k:
        raise ValueError(
            f"Incompatible Q/K shapes: q={tuple(q.shape)}, k={tuple(k.shape)} "
            "(batch and head_dim must match)."
        )
    if h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f"num_kv_heads ({h_kv}) must be positive and divide num_heads ({h_q}).")
    if s_q <= 0 or s_kv <= 0 or s_q > s_kv:
        raise ValueError(
            f"Require 1 <= S_q <= S_kv for causal attention, got S_q={s_q}, S_kv={s_kv}."
        )
    return batch, h_q, h_kv, s_q, s_kv, d_head


def _expand_kv_for_gqa(kv: torch.Tensor, group_size: int) -> torch.Tensor:
    """Expand ``(B, H_kv, S, D)`` to ``(B, H_kv * G, S, D)`` via zero-copy stride broadcast."""
    if group_size == 1:
        return kv
    batch, h_kv, seq_len, d_head = kv.shape
    return (
        kv.unsqueeze(2)
        .expand(batch, h_kv, group_size, seq_len, d_head)
        .reshape(batch, h_kv * group_size, seq_len, d_head)
    )


def compute_nsa_sparsity_stats(seq_len: int, config: NSAConfig) -> NSASparsityStats:
    """Compute exact average per-query active KV tokens across the three NSA branches.

    Matches the paper's remapped KV budget ``N_t = |K_t^cmp| + |K_t^slc| + |K_t^win|``
    averaged over causal positions ``t in [0, seq_len)``.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}.")

    l_cmp = config.compress_block_size
    d_cmp = config.compress_stride
    l_slc = config.select_block_size
    n_slc = config.num_selected_blocks
    n_local = config.num_local_blocks
    win = config.window_size

    dense_sum = seq_len * (seq_len + 1) / 2.0

    # Compressed branch: block i ends at i * d_cmp + l_cmp - 1 <= t
    cmp_sum = 0.0
    slc_sum = 0.0
    win_sum = 0.0
    for t in range(seq_len):
        if t + 1 >= l_cmp:
            cmp_sum += ((t + 1 - l_cmp) // d_cmp) + 1

        q_block = t // l_slc
        avail_blocks = q_block + 1
        k_eff = min(n_slc, avail_blocks)
        if n_local >= 1:
            # Query's own block is always selected; remaining k_eff - 1 blocks are full past blocks
            slc_tokens = (k_eff - 1) * l_slc + ((t % l_slc) + 1)
        else:
            slc_tokens = min(t + 1, k_eff * l_slc)
        slc_sum += slc_tokens

        win_sum += min(t + 1, win)

    dense_avg = dense_sum / seq_len
    cmp_avg = cmp_sum / seq_len
    slc_avg = slc_sum / seq_len
    win_avg = win_sum / seq_len
    total_avg = cmp_avg + slc_avg + win_avg
    density_ratio = total_avg / dense_avg
    kv_reduction = dense_avg / max(total_avg, 1e-9)

    return NSASparsityStats(
        seq_len=seq_len,
        dense_causal_pairs_per_query=dense_avg,
        compressed_kv_tokens_avg=cmp_avg,
        selected_kv_tokens_avg=slc_avg,
        sliding_kv_tokens_avg=win_avg,
        total_effective_kv_tokens_avg=total_avg,
        density_ratio=density_ratio,
        kv_reduction_factor=kv_reduction,
    )


def dense_causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Exact GQA-aware causal SDPA supporting full prefill (``S_q == S_kv``) and decode."""
    _, h_q, h_kv, s_q, s_kv, d_head = _validate_qkv_tensors(q, k, v)
    group = h_q // h_kv
    k_exp = _expand_kv_for_gqa(k, group)
    v_exp = _expand_kv_for_gqa(v, group)
    attn_scale = (1.0 / math.sqrt(d_head)) if scale is None else scale

    if s_q == s_kv:
        return F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=True,
            scale=attn_scale,
        )
    if s_q == 1:
        # Single decode query at position s_kv - 1 attends causally to all s_kv keys
        return F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=False,
            scale=attn_scale,
        )

    q_offset = s_kv - s_q
    q_pos = (q_offset + torch.arange(s_q, device=q.device, dtype=torch.long))[:, None]
    k_pos = torch.arange(s_kv, device=q.device, dtype=torch.long)[None, :]
    causal_mask = k_pos <= q_pos
    return F.scaled_dot_product_attention(
        q,
        k_exp,
        v_exp,
        attn_mask=causal_mask,
        dropout_p=dropout_p,
        is_causal=False,
        scale=attn_scale,
    )


def sliding_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int,
    *,
    scale: float | None = None,
    chunk_size: int | None = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Exact ``O(S_q * w)`` chunked causal sliding-window attention with GQA support.

    Query at absolute position ``t`` attends strictly to keys in ``[max(0, t - window_size + 1), t]``.
    """
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}.")
    _, h_q, h_kv, s_q, s_kv, d_head = _validate_qkv_tensors(q, k, v)
    attn_scale = (1.0 / math.sqrt(d_head)) if scale is None else scale

    if window_size >= s_kv:
        return dense_causal_sdpa(q, k, v, scale=attn_scale, dropout_p=dropout_p)

    group = h_q // h_kv
    if s_q == 1:
        k_win = _expand_kv_for_gqa(k[:, :, -window_size:, :], group)
        v_win = _expand_kv_for_gqa(v[:, :, -window_size:, :], group)
        return F.scaled_dot_product_attention(
            q,
            k_win,
            v_win,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=False,
            scale=attn_scale,
        )

    tile = chunk_size if chunk_size is not None else min(max(window_size, 64), 256)
    if tile <= 0:
        raise ValueError(f"chunk_size must be positive, got {tile}.")

    device = q.device
    q_offset = s_kv - s_q

    # Precompute reusable interior tile mask when abs_q_start >= window_size - 1 and full chunk
    interior_q_len = tile
    interior_k_len = tile + window_size - 1
    iq = torch.arange(interior_q_len, device=device)[:, None] + (window_size - 1)
    ik = torch.arange(interior_k_len, device=device)[None, :]
    interior_mask = (ik <= iq) & (ik >= iq - window_size + 1)

    outputs: list[torch.Tensor] = []
    for c_start in range(0, s_q, tile):
        c_end = min(c_start + tile, s_q)
        abs_q_start = q_offset + c_start
        abs_q_end = q_offset + c_end
        k_start = max(0, abs_q_start - window_size + 1)
        k_end = abs_q_end

        q_chunk = q[:, :, c_start:c_end, :]
        k_chunk = _expand_kv_for_gqa(k[:, :, k_start:k_end, :], group)
        v_chunk = _expand_kv_for_gqa(v[:, :, k_start:k_end, :], group)

        q_len = c_end - c_start
        k_len = k_end - k_start
        if q_len == interior_q_len and k_len == interior_k_len:
            local_mask = interior_mask
        else:
            q_pos = torch.arange(abs_q_start, abs_q_end, device=device)[:, None]
            k_pos = torch.arange(k_start, k_end, device=device)[None, :]
            local_mask = (k_pos <= q_pos) & (k_pos >= q_pos - window_size + 1)

        out_chunk = F.scaled_dot_product_attention(
            q_chunk,
            k_chunk,
            v_chunk,
            attn_mask=local_mask,
            dropout_p=dropout_p,
            is_causal=False,
            scale=attn_scale,
        )
        outputs.append(out_chunk)

    return torch.cat(outputs, dim=2)


def build_compression_to_selection_matrix(
    seq_len: int,
    compress_block_size: int,
    compress_stride: int,
    select_block_size: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build exact fractional token-overlap matrix ``M`` of shape ``(N_cmp, N_slc)``.

    Maps compression-branch attention probabilities ``p_t^{cmp}`` to fine selection
    block importance scores ``p_t^{slc} = p_t^{cmp} @ M`` for arbitrary ``(l, d, l')``
    and non-divisible sequence lengths while conserving probability mass across complete
    compressed blocks.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}.")
    if compress_block_size <= 0 or compress_stride <= 0 or compress_stride > compress_block_size:
        raise ValueError(
            f"Invalid compression block geometry: l={compress_block_size}, d={compress_stride}."
        )
    if select_block_size <= 0:
        raise ValueError(f"select_block_size must be positive, got {select_block_size}.")

    n_slc = math.ceil(seq_len / select_block_size)
    if seq_len < compress_block_size:
        return torch.zeros((0, n_slc), device=device, dtype=dtype)

    n_cmp = (seq_len - compress_block_size) // compress_stride + 1
    cmp_start = (torch.arange(n_cmp, device=device, dtype=torch.long) * compress_stride)[:, None]
    cmp_end = cmp_start + compress_block_size

    slc_start = (torch.arange(n_slc, device=device, dtype=torch.long) * select_block_size)[None, :]
    slc_end = torch.clamp(slc_start + select_block_size, max=seq_len)

    overlap = torch.clamp(
        torch.minimum(cmp_end, slc_end) - torch.maximum(cmp_start, slc_start),
        min=0,
    )
    return overlap.to(dtype=dtype) / float(compress_block_size)


def _select_blocks_from_group_scores(
    group_scores: torch.Tensor,
    *,
    seq_len: int,
    select_block_size: int,
    num_selected_blocks: int,
    num_initial_blocks: int,
    num_local_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-n distinct causal blocks per KV group, pinning initial and local anchors."""
    device = group_scores.device
    s_q = group_scores.shape[2]
    n_slc = group_scores.shape[-1]
    k_eff = min(num_selected_blocks, n_slc)
    q_offset = seq_len - s_q

    q_blocks = (
        (q_offset + torch.arange(s_q, device=device, dtype=torch.long)) // select_block_size
    )[:, None]
    blk_ids = torch.arange(n_slc, device=device, dtype=torch.long)[None, :]
    causal_blk = blk_ids <= q_blocks

    is_initial = (blk_ids < num_initial_blocks) & causal_blk
    if num_local_blocks > 0:
        is_local = (blk_ids >= q_blocks - num_local_blocks + 1) & causal_blk
    else:
        is_local = torch.zeros_like(causal_blk)
    is_fixed = is_initial | is_local

    # Per-query non-negative scores & deterministic fixed priority (prefill == decode invariant)
    nonneg_scores = group_scores.detach().float().clamp(min=0.0)
    per_query_max = nonneg_scores.masked_fill(~causal_blk[None, None, :, :], 0.0).amax(
        dim=-1, keepdim=True
    )
    fixed_base = per_query_max.clamp(min=1.0) + 100.0
    fixed_tiebreak = 1.0 - (blk_ids.float() / float(max(n_slc, 1)))
    fixed_scores = fixed_base + fixed_tiebreak[None, None, :, :]

    routing = torch.where(is_fixed[None, None, :, :], fixed_scores, nonneg_scores)
    routing = routing.masked_fill(~causal_blk[None, None, :, :], -1e9)

    _, selected_indices = torch.topk(routing, k=k_eff, dim=-1, largest=True, sorted=True)
    selected_valid = selected_indices <= q_blocks.view(1, 1, s_q, 1)
    return selected_indices, selected_valid


def compute_selection_block_indices(
    compression_probs: torch.Tensor,
    *,
    seq_len: int,
    compress_block_size: int,
    compress_stride: int,
    select_block_size: int,
    num_selected_blocks: int,
    num_initial_blocks: int,
    num_local_blocks: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive GQA-shared selection block indices from compressed attention probabilities.

    Args:
        compression_probs: Tensor of shape ``(B, H_q, S_q, N_cmp)`` where ``1 <= S_q <= seq_len``.

    Returns:
        ``(selected_indices, selected_valid_mask, group_scores)`` with shapes
        ``(B, H_kv, S_q, k_eff)``, ``(B, H_kv, S_q, k_eff)``, and ``(B, H_kv, S_q, N_slc)``.
    """
    if compression_probs.ndim != 4:
        raise ValueError(
            f"compression_probs must be 4D (B, H_q, S_q, N_cmp), "
            f"got {tuple(compression_probs.shape)}."
        )
    batch, h_q, s_q, n_cmp = compression_probs.shape
    if s_q <= 0 or s_q > seq_len:
        raise ValueError(f"compression_probs S_q ({s_q}) must satisfy 1 <= S_q <= {seq_len}.")
    if num_kv_heads <= 0 or h_q % num_kv_heads != 0:
        raise ValueError(f"num_kv_heads ({num_kv_heads}) must divide num_heads ({h_q}).")

    group = h_q // num_kv_heads
    n_slc = math.ceil(seq_len / select_block_size)
    device = compression_probs.device

    if n_cmp > 0:
        overlap = build_compression_to_selection_matrix(
            seq_len=seq_len,
            compress_block_size=compress_block_size,
            compress_stride=compress_stride,
            select_block_size=select_block_size,
            device=device,
            dtype=torch.float32,
        )
        if overlap.shape[0] != n_cmp:
            raise ValueError(
                f"Expected N_cmp={overlap.shape[0]} for seq_len={seq_len}, "
                f"l={compress_block_size}, d={compress_stride}; got {n_cmp}."
            )
        p_slc = torch.matmul(compression_probs.float(), overlap)
        group_scores = p_slc.view(batch, num_kv_heads, group, s_q, n_slc).sum(dim=2)
    else:
        group_scores = torch.zeros(
            (batch, num_kv_heads, s_q, n_slc), device=device, dtype=torch.float32
        )

    selected_indices, selected_valid = _select_blocks_from_group_scores(
        group_scores,
        seq_len=seq_len,
        select_block_size=select_block_size,
        num_selected_blocks=num_selected_blocks,
        num_initial_blocks=num_initial_blocks,
        num_local_blocks=num_local_blocks,
    )
    return selected_indices, selected_valid, group_scores


def selected_block_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected_block_indices: torch.Tensor,
    selected_valid_mask: torch.Tensor,
    select_block_size: int,
    *,
    scale: float | None = None,
    query_chunk_size: int = 128,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Query-chunked GQA-shared fine-grained block-selected attention.

    Shares gathered KV blocks across all ``G = H_q // H_kv`` query heads in each KV group
    without duplicating KV memory, runs matmuls in native ``q.dtype`` with float32 softmax
    for numerical stability, and enforces exact token-level causality inside every block.
    """
    if select_block_size <= 0:
        raise ValueError(f"select_block_size must be positive, got {select_block_size}.")
    if query_chunk_size <= 0:
        raise ValueError(f"query_chunk_size must be positive, got {query_chunk_size}.")

    batch, h_q, h_kv, s_q, s_kv, d_head = _validate_qkv_tensors(q, k, v)
    group = h_q // h_kv
    attn_scale = (1.0 / math.sqrt(d_head)) if scale is None else scale

    if (
        selected_block_indices.ndim != 4
        or selected_valid_mask.shape != selected_block_indices.shape
    ):
        raise ValueError(
            "selected_block_indices and selected_valid_mask must share 4D shape "
            f"(B, H_kv, S_q, K); got {tuple(selected_block_indices.shape)} and "
            f"{tuple(selected_valid_mask.shape)}."
        )
    if selected_block_indices.shape[:3] != (batch, h_kv, s_q):
        raise ValueError(
            f"Expected selected_block_indices prefix {(batch, h_kv, s_q)}, "
            f"got {tuple(selected_block_indices.shape[:3])}."
        )

    k_eff = selected_block_indices.shape[-1]
    n_slc = math.ceil(s_kv / select_block_size)
    padded_len = n_slc * select_block_size
    pad_tokens = padded_len - s_kv
    device = q.device
    q_offset = s_kv - s_q

    if pad_tokens > 0:
        k_pad = F.pad(k, (0, 0, 0, pad_tokens))
        v_pad = F.pad(v, (0, 0, 0, pad_tokens))
    else:
        k_pad = k
        v_pad = v

    bh = batch * h_kv
    k_blocks = k_pad.reshape(bh, n_slc, select_block_size, d_head)
    v_blocks = v_pad.reshape(bh, n_slc, select_block_size, d_head)

    bh_offsets = torch.arange(bh, device=device, dtype=torch.long).view(bh, 1, 1)
    in_blk_offsets = torch.arange(select_block_size, device=device, dtype=torch.long).view(
        1, 1, 1, select_block_size
    )
    num_gathered = k_eff * select_block_size

    q_grouped = q.reshape(bh, group, s_q, d_head)
    idx_flat = selected_block_indices.reshape(bh, s_q, k_eff)
    valid_flat = selected_valid_mask.reshape(bh, s_q, k_eff).bool()

    outputs: list[torch.Tensor] = []
    for c_start in range(0, s_q, query_chunk_size):
        c_end = min(c_start + query_chunk_size, s_q)
        q_len = c_end - c_start

        idx_c = idx_flat[:, c_start:c_end, :]
        val_c = valid_flat[:, c_start:c_end, :]

        # Gather (BH, q_len, K, l', D) -> (BH, q_len, K * l', D)
        k_sel = k_blocks[bh_offsets, idx_c].reshape(bh, q_len, num_gathered, d_head)
        v_sel = v_blocks[bh_offsets, idx_c].reshape(bh, q_len, num_gathered, d_head)

        # Token-level exact causal & non-padding mask
        tok_pos = idx_c.unsqueeze(-1) * select_block_size + in_blk_offsets
        q_pos = (q_offset + torch.arange(c_start, c_end, device=device, dtype=torch.long)).view(
            1, q_len, 1, 1
        )
        tok_valid = (val_c.unsqueeze(-1) & (tok_pos <= q_pos) & (tok_pos < s_kv)).reshape(
            bh, q_len, num_gathered
        )

        # Native-dtype matmul across G shared query heads; float32 softmax for stability
        q_c = q_grouped[:, :, c_start:c_end, :].transpose(1, 2)
        logits = torch.matmul(q_c, k_sel.transpose(-2, -1)).float() * attn_scale

        has_any = tok_valid.any(dim=-1, keepdim=True).unsqueeze(2)  # (BH, q_len, 1, 1)
        mask_exp = tok_valid.unsqueeze(2)  # (BH, q_len, 1, M)
        safe_logits = torch.where(
            has_any,
            logits.masked_fill(~mask_exp, float("-inf")),
            torch.zeros_like(logits),
        )
        probs = F.softmax(safe_logits, dim=-1) * has_any.to(logits.dtype)
        if dropout_p > 0.0:
            probs = F.dropout(probs, p=dropout_p, training=True)

        out_c = torch.matmul(probs.to(q.dtype), v_sel)  # (BH, q_len, G, D)
        out_c = out_c.transpose(1, 2).reshape(batch, h_q, q_len, d_head)
        outputs.append(out_c)

    return torch.cat(outputs, dim=2)


def block_topk_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    select_block_size: int = 64,
    num_selected_blocks: int = 8,
    num_initial_blocks: int = 1,
    num_local_blocks: int = 1,
    scale: float | None = None,
    query_chunk_size: int = 128,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Mean-pooled Block Top-K GQA sparse attention baseline (strictly causal).

    Scores strictly past selection blocks ``j < floor(t / l')`` using mean-pooled
    block keys summed across GQA heads, pins initial/local anchor blocks, and runs
    :func:`selected_block_attention`.
    """
    if select_block_size <= 0:
        raise ValueError(f"select_block_size must be positive, got {select_block_size}.")
    min_req = num_initial_blocks + num_local_blocks
    if num_selected_blocks <= 0 or num_selected_blocks < min_req:
        raise ValueError(
            f"num_selected_blocks ({num_selected_blocks}) must be >= {min_req} and positive."
        )

    batch, h_q, h_kv, s_q, s_kv, d_head = _validate_qkv_tensors(q, k, v)
    group = h_q // h_kv
    attn_scale = (1.0 / math.sqrt(d_head)) if scale is None else scale
    n_slc = math.ceil(s_kv / select_block_size)
    pad_tokens = n_slc * select_block_size - s_kv
    device = q.device
    q_offset = s_kv - s_q

    k_pad = F.pad(k, (0, 0, 0, pad_tokens)) if pad_tokens > 0 else k
    k_blocks = k_pad.reshape(batch, h_kv, n_slc, select_block_size, d_head)

    # Exact per-block token counts (handles partial final block cleanly)
    blk_starts = torch.arange(n_slc, device=device, dtype=torch.long) * select_block_size
    blk_counts = torch.clamp(s_kv - blk_starts, min=1, max=select_block_size).to(k.dtype)
    k_block_mean = k_blocks.sum(dim=3) / blk_counts.view(1, 1, n_slc, 1)  # (B, H_kv, N_slc, D)

    q_grouped = q.reshape(batch, h_kv, group, s_q, d_head)
    raw_logits = (
        torch.matmul(q_grouped, k_block_mean.unsqueeze(2).transpose(-2, -1)).float() * attn_scale
    )  # (B, H_kv, G, S_q, N_slc)

    q_blocks = (
        (q_offset + torch.arange(s_q, device=device, dtype=torch.long)) // select_block_size
    )[:, None]
    blk_ids = torch.arange(n_slc, device=device, dtype=torch.long)[None, :]
    strictly_past = blk_ids < q_blocks  # (S_q, N_slc)
    has_past = strictly_past.any(dim=-1, keepdim=True)

    safe_logits = torch.where(
        has_past[None, None, None, :, :],
        raw_logits.masked_fill(~strictly_past[None, None, None, :, :], float("-inf")),
        torch.zeros_like(raw_logits),
    )
    block_probs = F.softmax(safe_logits, dim=-1) * has_past[None, None, None, :, :].to(
        raw_logits.dtype
    )
    group_scores = block_probs.sum(dim=2)  # (B, H_kv, S_q, N_slc)

    sel_idx, sel_valid = _select_blocks_from_group_scores(
        group_scores,
        seq_len=s_kv,
        select_block_size=select_block_size,
        num_selected_blocks=num_selected_blocks,
        num_initial_blocks=num_initial_blocks,
        num_local_blocks=num_local_blocks,
    )
    return selected_block_attention(
        q,
        k,
        v,
        sel_idx,
        sel_valid,
        select_block_size=select_block_size,
        scale=attn_scale,
        query_chunk_size=query_chunk_size,
        dropout_p=dropout_p,
    )
