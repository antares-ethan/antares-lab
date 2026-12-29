"""Fused online-softmax attention and zero-materialization Sink-KIVI decode kernels.

Implements two composable, hardware-neutral PyTorch tiled reference kernels that mirror
FlashAttention-2 / FlashDecoding Split-KV execution semantics on CPU, MPS, and CUDA:

1. :func:`fused_online_sdpa`: Tiled online-softmax GQA attention with causal masking,
   optional ``DivMerge`` ``log(token_weights)`` bias, Split-KV parallelism, and a custom
   FlashAttention-2 recomputation autograd backward (computing exact ``dQ, dK, dV``
   without materializing the ``Q_len x S`` attention probability matrix).
2. :func:`fused_sink_kivi_decode_attention`: Streaming tiled decode attention operating
   directly on bit-packed :class:`QuantizedKVCache` or :class:`QuantizedKVBlock` objects.
   Unpacks and dequantizes only ``block_n`` tokens per tile (never calling
   ``cache.materialize()``), supports algebraic per-channel K dot-FMA fusion
   ``q · (c*s + z) = (q*s) · c + (q · z)``, Split-KV log-sum-exp reduction, and exact
   recomputation backward w.r.t. ``q``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from antares_lab.generative.kv_quant.attention import QuantizedKVCache
from antares_lab.generative.kv_quant.quantizer import (
    QuantizedKVBlock,
    QuantizedTensor,
    unpack_uint_tensor,
)
from antares_lab.kernels.specs import FusedAttentionSchedule


@dataclass(frozen=True)
class FusedDecodeTelemetry:
    """Memory and execution telemetry for a fused Sink-KIVI decode invocation."""

    backend: str
    schedule_id: str
    seq_len: int
    sink_tokens: int
    mid_tokens: int
    recent_tokens: int
    num_tiles_processed: int
    split_kv: int
    peak_tile_scratch_bytes: int
    unfused_materialized_bytes: int
    scratch_memory_reduction: float


def _prepare_token_log_weights(
    token_weights: torch.Tensor | None,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor | None:
    if token_weights is None:
        return None
    w = token_weights.to(device=device, dtype=torch.float32)
    if w.ndim == 1:
        w = w.unsqueeze(0).expand(batch_size, -1)
    if w.ndim != 2 or w.shape != (batch_size, seq_len):
        raise ValueError(
            f"token_weights must have shape ({batch_size}, {seq_len}) or ({seq_len},), "
            f"got {tuple(token_weights.shape)}."
        )
    return torch.log(w.clamp_min(1e-6))


def _online_softmax_update(
    m_i: torch.Tensor,
    l_i: torch.Tensor,
    acc_i: torch.Tensor,
    scores: torch.Tensor,
    v_tile: torch.Tensor,
    *,
    online_softmax_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically stable online softmax tile update, safe under fully-masked causal rows."""
    compute_dtype = torch.float32 if online_softmax_fp32 else scores.dtype
    s_work = scores.to(dtype=compute_dtype)
    v_work = v_tile.to(dtype=compute_dtype)

    m_tile = s_work.amax(dim=-1, keepdim=True)
    valid_row = torch.isfinite(m_tile)
    has_prev = torch.isfinite(m_i)

    m_new = torch.where(valid_row, torch.maximum(m_i, m_tile), m_i)
    # Safe shift: avoid (-inf) - (-inf) NaN on fully masked rows.
    safe_m_new = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
    safe_m_prev = torch.where(has_prev, m_i, safe_m_new)

    alpha = torch.where(
        has_prev & valid_row,
        torch.exp(safe_m_prev - safe_m_new),
        torch.where(valid_row, torch.zeros_like(m_i), torch.ones_like(m_i)),
    )

    p_tile = torch.where(
        torch.isfinite(s_work) & valid_row,
        torch.exp(s_work - safe_m_new),
        torch.zeros_like(s_work),
    )

    l_new = l_i * alpha + p_tile.sum(dim=-1, keepdim=True)
    acc_new = acc_i * alpha + torch.matmul(p_tile, v_work)
    return m_new, l_new, acc_new


def _finalize_online_softmax(
    m_i: torch.Tensor,
    l_i: torch.Tensor,
    acc_i: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert running ``(m_i, l_i, acc_i)`` into normalized ``(out, lse)`` in FP32."""
    valid = torch.isfinite(m_i) & (l_i > 0.0)
    safe_l = torch.where(valid, l_i, torch.ones_like(l_i))
    out = torch.where(valid, acc_i / safe_l, torch.zeros_like(acc_i))
    lse = torch.where(
        valid,
        m_i + torch.log(safe_l),
        torch.full_like(m_i, float("-inf")),
    )
    return out, lse.squeeze(-1)


def _merge_split_kv_partials(
    partial_outs: list[torch.Tensor],
    partial_lses: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact log-sum-exp reduction across Split-KV partitions."""
    if len(partial_outs) == 1:
        return partial_outs[0], partial_lses[0]

    stacked_out = torch.stack(partial_outs, dim=0)  # (P, B, H_q, Q, D)
    stacked_lse = torch.stack(partial_lses, dim=0)  # (P, B, H_q, Q)

    lse_max = stacked_lse.amax(dim=0)  # (B, H_q, Q)
    valid_any = torch.isfinite(lse_max)
    safe_max = torch.where(valid_any, lse_max, torch.zeros_like(lse_max))

    weights = torch.where(
        torch.isfinite(stacked_lse),
        torch.exp(stacked_lse - safe_max.unsqueeze(0)),
        torch.zeros_like(stacked_lse),
    )  # (P, B, H_q, Q)
    weight_sum = weights.sum(dim=0)  # (B, H_q, Q)
    safe_sum = torch.where(valid_any & (weight_sum > 0.0), weight_sum, torch.ones_like(weight_sum))

    merged_out = (weights.unsqueeze(-1) * stacked_out).sum(dim=0) / safe_sum.unsqueeze(-1)
    merged_out = torch.where(valid_any.unsqueeze(-1), merged_out, torch.zeros_like(merged_out))
    merged_lse = torch.where(
        valid_any & (weight_sum > 0.0),
        safe_max + torch.log(safe_sum),
        torch.full_like(lse_max, float("-inf")),
    )
    return merged_out, merged_lse


def _expand_kv_heads(x: torch.Tensor, kv_repeat: int) -> torch.Tensor:
    if kv_repeat == 1:
        return x
    return x.repeat_interleave(kv_repeat, dim=1)


def _reduce_kv_grad_heads(
    grad_exp: torch.Tensor, num_kv_heads: int, kv_repeat: int
) -> torch.Tensor:
    if kv_repeat == 1:
        return grad_exp
    b, _, s, d = grad_exp.shape
    return grad_exp.reshape(b, num_kv_heads, kv_repeat, s, d).sum(dim=2)


def _tiled_sdpa_forward_range(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    k_start_global: int,
    k_end_global: int,
    seq_len: int,
    causal: bool,
    log_weights: torch.Tensor | None,
    block_m: int,
    block_n: int,
    online_softmax_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run tiled online softmax over KV range ``[k_start_global, k_end_global)``."""
    b, h_q, q_len, d = q.shape
    h_kv = k.shape[1]
    kv_repeat = h_q // h_kv
    scale = 1.0 / math.sqrt(float(d))
    causal_offset = seq_len - q_len

    out_dtype = torch.float32 if online_softmax_fp32 else q.dtype
    out_full = torch.empty((b, h_q, q_len, d), device=q.device, dtype=out_dtype)
    lse_full = torch.empty((b, h_q, q_len), device=q.device, dtype=out_dtype)

    for q0 in range(0, q_len, block_m):
        q1 = min(q0 + block_m, q_len)
        bm = q1 - q0
        q_tile = q[:, :, q0:q1, :].to(dtype=out_dtype)

        m_i = torch.full((b, h_q, bm, 1), float("-inf"), device=q.device, dtype=out_dtype)
        l_i = torch.zeros((b, h_q, bm, 1), device=q.device, dtype=out_dtype)
        acc_i = torch.zeros((b, h_q, bm, d), device=q.device, dtype=out_dtype)

        if causal:
            q_pos = torch.arange(q0, q1, device=q.device) + causal_offset

        for k0 in range(k_start_global, k_end_global, block_n):
            k1 = min(k0 + block_n, k_end_global)
            if causal and k0 > (causal_offset + q1 - 1):
                break

            k_tile = _expand_kv_heads(k[:, :, k0:k1, :], kv_repeat).to(dtype=out_dtype)
            v_tile = _expand_kv_heads(v[:, :, k0:k1, :], kv_repeat).to(dtype=out_dtype)

            scores = torch.matmul(q_tile, k_tile.transpose(-2, -1)) * scale

            if log_weights is not None:
                scores = scores + log_weights[:, None, None, k0:k1].to(dtype=out_dtype)

            if causal:
                k_pos = torch.arange(k0, k1, device=q.device)
                mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # (bm, bn)
                scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))

            m_i, l_i, acc_i = _online_softmax_update(
                m_i,
                l_i,
                acc_i,
                scores,
                v_tile,
                online_softmax_fp32=online_softmax_fp32,
            )

        out_i, lse_i = _finalize_online_softmax(m_i, l_i, acc_i)
        out_full[:, :, q0:q1, :] = out_i
        lse_full[:, :, q0:q1] = lse_i

    return out_full, lse_full


class _FusedOnlineSDPAFn(torch.autograd.Function):
    """Tiled online-softmax attention with FlashAttention-2 recomputation backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        token_weights: torch.Tensor | None,
        causal: bool,
        block_m: int,
        block_n: int,
        split_kv: int,
        online_softmax_fp32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, _, _ = q.shape
        seq_len = int(k.shape[2])
        log_weights = _prepare_token_log_weights(
            token_weights, batch_size=b, seq_len=seq_len, device=q.device
        )

        eff_splits = max(1, min(split_kv, seq_len))
        chunk = math.ceil(seq_len / eff_splits)
        partial_outs: list[torch.Tensor] = []
        partial_lses: list[torch.Tensor] = []

        for s_idx in range(eff_splits):
            k_start = s_idx * chunk
            if k_start >= seq_len:
                break
            k_end = min(k_start + chunk, seq_len)
            p_out, p_lse = _tiled_sdpa_forward_range(
                q,
                k,
                v,
                k_start_global=k_start,
                k_end_global=k_end,
                seq_len=seq_len,
                causal=causal,
                log_weights=log_weights,
                block_m=block_m,
                block_n=block_n,
                online_softmax_fp32=online_softmax_fp32,
            )
            partial_outs.append(p_out.float())
            partial_lses.append(p_lse.float())

        out_f32, lse_f32 = _merge_split_kv_partials(partial_outs, partial_lses)
        out_cast = out_f32.to(dtype=q.dtype)

        ctx.save_for_backward(q, k, v, out_f32, lse_f32, log_weights)
        ctx.causal = causal
        ctx.block_m = block_m
        ctx.block_n = block_n
        return out_cast, lse_f32

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_out: torch.Tensor,
        grad_lse: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        del grad_lse
        q, k, v, out_f32, lse_f32, log_weights = ctx.saved_tensors
        causal: bool = ctx.causal
        block_m: int = ctx.block_m
        block_n: int = ctx.block_n

        b, h_q, q_len, d = q.shape
        h_kv = int(k.shape[1])
        seq_len = int(k.shape[2])
        kv_repeat = h_q // h_kv
        scale = 1.0 / math.sqrt(float(d))
        causal_offset = seq_len - q_len

        grad_out_f = grad_out.float()
        delta = (grad_out_f * out_f32).sum(dim=-1, keepdim=True)  # (B, H_q, Q, 1)

        dq = torch.zeros((b, h_q, q_len, d), device=q.device, dtype=torch.float32)
        dk = torch.zeros((b, h_kv, seq_len, d), device=k.device, dtype=torch.float32)
        dv = torch.zeros((b, h_kv, seq_len, d), device=v.device, dtype=torch.float32)

        for q0 in range(0, q_len, block_m):
            q1 = min(q0 + block_m, q_len)
            q_tile = q[:, :, q0:q1, :].float()
            do_tile = grad_out_f[:, :, q0:q1, :]
            lse_tile = lse_f32[:, :, q0:q1].unsqueeze(-1)
            delta_tile = delta[:, :, q0:q1, :]
            dq_tile = torch.zeros_like(q_tile)

            if causal:
                q_pos = torch.arange(q0, q1, device=q.device) + causal_offset

            for k0 in range(0, seq_len, block_n):
                k1 = min(k0 + block_n, seq_len)
                if causal and k0 > (causal_offset + q1 - 1):
                    break

                k_tile = _expand_kv_heads(k[:, :, k0:k1, :], kv_repeat).float()
                v_tile = _expand_kv_heads(v[:, :, k0:k1, :], kv_repeat).float()

                scores = torch.matmul(q_tile, k_tile.transpose(-2, -1)) * scale
                if log_weights is not None:
                    scores = scores + log_weights[:, None, None, k0:k1]
                if causal:
                    k_pos = torch.arange(k0, k1, device=q.device)
                    mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
                    scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))

                valid_p = torch.isfinite(scores) & torch.isfinite(lse_tile)
                safe_lse = torch.where(
                    torch.isfinite(lse_tile), lse_tile, torch.zeros_like(lse_tile)
                )
                p_tile = torch.where(
                    valid_p,
                    torch.exp(scores - safe_lse),
                    torch.zeros_like(scores),
                )

                dv_exp = torch.matmul(p_tile.transpose(-2, -1), do_tile)
                dv[:, :, k0:k1, :] += _reduce_kv_grad_heads(dv_exp, h_kv, kv_repeat)

                dp_tile = torch.matmul(do_tile, v_tile.transpose(-2, -1))
                ds_tile = p_tile * (dp_tile - delta_tile) * scale

                dq_tile += torch.matmul(ds_tile, k_tile)
                dk_exp = torch.matmul(ds_tile.transpose(-2, -1), q_tile)
                dk[:, :, k0:k1, :] += _reduce_kv_grad_heads(dk_exp, h_kv, kv_repeat)

            dq[:, :, q0:q1, :] = dq_tile

        return (
            dq.to(dtype=q.dtype) if ctx.needs_input_grad[0] else None,
            dk.to(dtype=k.dtype) if ctx.needs_input_grad[1] else None,
            dv.to(dtype=v.dtype) if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_online_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    token_weights: torch.Tensor | None = None,
    schedule: FusedAttentionSchedule | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused tiled online-softmax GQA attention with exact recomputation backward.

    Args:
        q: Query tensor of shape ``(B, H_q, Q_len, D_head)``.
        k: Key tensor of shape ``(B, H_kv, S, D_head)``.
        v: Value tensor of shape ``(B, H_kv, S, D_head)``.
        causal: Whether to apply lower-triangular causal masking (with decode offset ``S - Q_len``).
        token_weights: Optional positive weights ``(B, S)`` or ``(S,)`` fused as ``log(w)`` bias.
        schedule: Optional :class:`FusedAttentionSchedule` controlling tile sizes and Split-KV.

    Returns:
        Tuple ``(attn_out, lse)`` where ``attn_out`` has shape ``(B, H_q, Q_len, D_head)`` in
        ``q.dtype`` and ``lse`` has shape ``(B, H_q, Q_len)`` in ``float32``.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D tensors (B, H, L, D), got q={tuple(q.shape)}, "
            f"k={tuple(k.shape)}, v={tuple(v.shape)}."
        )
    if k.shape != v.shape:
        raise ValueError(f"k and v shapes must match, got {tuple(k.shape)} vs {tuple(v.shape)}.")
    if q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3]:
        raise ValueError(
            f"Query shape {tuple(q.shape)} incompatible with KV shape {tuple(k.shape)}."
        )
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(f"H_q ({q.shape[1]}) must be divisible by H_kv ({k.shape[1]}).")
    if k.shape[2] == 0:
        raise ValueError("KV sequence length S must be >= 1.")

    sched = (
        schedule
        if schedule is not None
        else FusedAttentionSchedule(block_d=max(16, 1 << (q.shape[3] - 1).bit_length()))
    )
    out, lse = _FusedOnlineSDPAFn.apply(
        q,
        k,
        v,
        token_weights if sched.fuse_token_weights else None,
        causal,
        sched.block_m,
        sched.block_n,
        sched.split_kv,
        sched.online_softmax_fp32,
    )
    return out, lse


def _extract_quantized_tile_codes_and_meta(
    qt: QuantizedTensor,
    t0: int,
    t1: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice ONLY ``[t0, t1)`` from a bit-packed :class:`QuantizedTensor` without full dequant.

    Returns:
        - If ``qt.axis == "channel"``:
            ``codes`` of shape ``(B, H_kv, D, tile_n)`` (float32 integer values in ``[0, 2^b-1]``),
            ``scales`` of shape ``(B, H_kv, D, tile_n)`` (float32),
            ``zeros`` of shape ``(B, H_kv, D, tile_n)`` (float32).
        - If ``qt.axis == "token"``:
            ``codes`` of shape ``(B, H_kv, tile_n, D)`` (float32 integer values),
            ``scales`` of shape ``(B, H_kv, tile_n, D)`` (float32),
            ``zeros`` of shape ``(B, H_kv, tile_n, D)`` (float32).
    """
    _, _, _, head_dim = qt.orig_shape
    tile_n = t1 - t0

    if qt.axis == "channel":
        if qt.packed and qt.bits < 8:
            vals_per_byte = 8 // qt.bits
            b0 = t0 // vals_per_byte
            b1 = math.ceil(t1 / vals_per_byte)
            raw_slice = qt.data[..., b0:b1]
            span = (b1 - b0) * vals_per_byte
            unpacked = unpack_uint_tensor(raw_slice, qt.bits, span)
            offset = t0 - b0 * vals_per_byte
            codes = unpacked[..., offset : offset + tile_n].float()
        else:
            codes = qt.data[..., t0:t1].float()

        group_idx = torch.arange(t0, t1, device=qt.scales.device) // qt.group_size
        scales = qt.scales.index_select(-1, group_idx).float()
        zeros = qt.zeros.index_select(-1, group_idx).float()
        return codes, scales, zeros

    # axis == "token": grouped along head_dim, sequence axis is dim 2.
    raw_tile = qt.data[:, :, t0:t1, :]
    if qt.packed and qt.bits < 8:
        codes = unpack_uint_tensor(raw_tile, qt.bits, head_dim).float()
    else:
        codes = raw_tile.float()

    group_idx = torch.arange(head_dim, device=qt.scales.device) // qt.group_size
    scales = qt.scales[:, :, t0:t1, :].index_select(-1, group_idx).float()
    zeros = qt.zeros[:, :, t0:t1, :].index_select(-1, group_idx).float()
    return codes, scales, zeros


def _dequantize_tile_from_qt(
    qt: QuantizedTensor,
    t0: int,
    t1: int,
) -> torch.Tensor:
    """Dequantize ONLY ``[t0, t1)`` into ``(B, H_kv, tile_n, D)`` FP32 tile."""
    codes, scales, zeros = _extract_quantized_tile_codes_and_meta(qt, t0, t1)
    recon = codes * scales + zeros
    if qt.axis == "channel":
        recon = recon.transpose(-2, -1)
    return recon


def _compute_qk_tile_scores_fused(
    q_tile: torch.Tensor,
    qk: QuantizedTensor,
    t0: int,
    t1: int,
    *,
    kv_repeat: int,
    scale: float,
    use_dot_fma_fusion: bool,
) -> tuple[torch.Tensor, int]:
    """Compute ``(q_tile @ k_tile^T) * scale`` directly from packed ``QuantizedTensor`` tile.

    When ``use_dot_fma_fusion=True`` and ``qk.axis == "channel"``, applies the algebraic
    group-constant rewrite per quantization group ``g``:

        ``q · (code * s_g + z_g) = (q * s_g) · code + (q · z_g)``

    avoiding per-token ``code * s + z`` dequantization multiplies inside the inner tile loop.
    Returns ``(scores_fp32, tile_scratch_bytes)``.
    """
    b, h_q, q_len, d = q_tile.shape
    h_kv = qk.orig_shape[1]
    tile_n = t1 - t0

    if use_dot_fma_fusion and qk.axis == "channel":
        # Process contiguous sub-spans sharing identical group index g so s_g, z_g fold into q.
        scores = torch.empty((b, h_q, q_len, tile_n), device=q_tile.device, dtype=torch.float32)
        q_grouped = q_tile.float().reshape(b, h_kv, kv_repeat, q_len, d)
        max_scratch = 0

        pos = t0
        while pos < t1:
            g = pos // qk.group_size
            seg_end = min(t1, (g + 1) * qk.group_size)
            seg_len = seg_end - pos

            if qk.packed and qk.bits < 8:
                vals_per_byte = 8 // qk.bits
                b0 = pos // vals_per_byte
                b1 = math.ceil(seg_end / vals_per_byte)
                unpacked = unpack_uint_tensor(
                    qk.data[..., b0:b1], qk.bits, (b1 - b0) * vals_per_byte
                )
                off = pos - b0 * vals_per_byte
                codes_seg = unpacked[..., off : off + seg_len].float()  # (B, H_kv, D, seg_len)
            else:
                codes_seg = qk.data[..., pos:seg_end].float()

            s_g = qk.scales[..., g].float()  # (B, H_kv, D)
            z_g = qk.zeros[..., g].float()  # (B, H_kv, D)

            # Pre-scale query once per group: O(Q*D) instead of O(seg_len*D).
            q_scaled = q_grouped * s_g[:, :, None, None, :]  # (B, H_kv, G, Q, D)
            q_zero_dot = (q_grouped * z_g[:, :, None, None, :]).sum(
                dim=-1, keepdim=True
            )  # (..., Q, 1)

            dot_codes = torch.matmul(
                q_scaled.reshape(b * h_kv, kv_repeat * q_len, d),
                codes_seg.reshape(b * h_kv, d, seg_len),
            ).reshape(b, h_kv, kv_repeat, q_len, seg_len)

            seg_scores = (dot_codes + q_zero_dot).reshape(b, h_q, q_len, seg_len) * scale
            scores[:, :, :, pos - t0 : seg_end - t0] = seg_scores
            max_scratch = max(max_scratch, int(codes_seg.numel() * 4))
            pos = seg_end

        return scores, max_scratch

    k_tile = _dequantize_tile_from_qt(qk, t0, t1)  # (B, H_kv, tile_n, D)
    scratch = int(k_tile.numel() * k_tile.element_size())
    k_exp = _expand_kv_heads(k_tile, kv_repeat)
    scores = torch.matmul(q_tile.float(), k_exp.transpose(-2, -1)) * scale
    return scores, scratch


@dataclass(frozen=True)
class _CacheSegment:
    """Internal uniform descriptor for FP16 or bit-packed quantized cache segments."""

    kind: str  # "fp16" | "quant"
    global_start: int
    length: int
    k_fp16: torch.Tensor | None = None
    v_fp16: torch.Tensor | None = None
    k_quant: QuantizedTensor | None = None
    v_quant: QuantizedTensor | None = None


def _extract_cache_segments(
    cache: QuantizedKVCache | QuantizedKVBlock,
) -> tuple[list[_CacheSegment], int, int, int, int, int, int]:
    """Return ordered segments plus ``(B, H_kv, D, s_sink, s_mid, s_recent)`` without materializing."""
    segments: list[_CacheSegment] = []
    cursor = 0

    if isinstance(cache, QuantizedKVCache):
        if cache.is_empty:
            raise RuntimeError("QuantizedKVCache is empty.")
        assert cache._sink_k is not None and cache._sink_v is not None
        assert cache._recent_k is not None and cache._recent_v is not None
        b, h_kv, s_sink, d = cache._sink_k.shape
        if s_sink > 0:
            segments.append(
                _CacheSegment(
                    "fp16", cursor, int(s_sink), k_fp16=cache._sink_k, v_fp16=cache._sink_v
                )
            )
            cursor += int(s_sink)
        s_mid = 0
        for qk, qv in zip(cache._mid_blocks_k, cache._mid_blocks_v, strict=True):
            seg_len = qk.num_tokens
            if seg_len > 0:
                segments.append(_CacheSegment("quant", cursor, seg_len, k_quant=qk, v_quant=qv))
                cursor += seg_len
                s_mid += seg_len
        s_recent = int(cache._recent_k.shape[2])
        if s_recent > 0:
            segments.append(
                _CacheSegment(
                    "fp16", cursor, s_recent, k_fp16=cache._recent_k, v_fp16=cache._recent_v
                )
            )
            cursor += s_recent
        return segments, int(b), int(h_kv), int(d), int(s_sink), int(s_mid), int(s_recent)

    if isinstance(cache, QuantizedKVBlock):
        b, h_kv, s_sink, d = cache.sink_k.shape
        if s_sink > 0:
            segments.append(
                _CacheSegment("fp16", cursor, int(s_sink), k_fp16=cache.sink_k, v_fp16=cache.sink_v)
            )
            cursor += int(s_sink)
        s_mid = 0
        if cache.mid_k is not None and cache.mid_v is not None and cache.mid_k.num_tokens > 0:
            s_mid = cache.mid_k.num_tokens
            segments.append(
                _CacheSegment("quant", cursor, s_mid, k_quant=cache.mid_k, v_quant=cache.mid_v)
            )
            cursor += s_mid
        s_recent = int(cache.recent_k.shape[2])
        if s_recent > 0:
            segments.append(
                _CacheSegment(
                    "fp16", cursor, s_recent, k_fp16=cache.recent_k, v_fp16=cache.recent_v
                )
            )
            cursor += s_recent
        return segments, int(b), int(h_kv), int(d), int(s_sink), int(s_mid), int(s_recent)

    raise TypeError(
        f"cache must be QuantizedKVCache or QuantizedKVBlock, got {type(cache).__name__}."
    )


def _sink_kivi_forward_range(
    q: torch.Tensor,
    segments: list[_CacheSegment],
    *,
    range_start: int,
    range_end: int,
    kv_repeat: int,
    log_weights: torch.Tensor | None,
    schedule: FusedAttentionSchedule,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Stream Sink-KIVI tiles overlapping ``[range_start, range_end)`` via online softmax."""
    b, h_q, q_len, d = q.shape
    scale = 1.0 / math.sqrt(float(d))
    work_dtype = torch.float32 if schedule.online_softmax_fp32 else q.dtype

    m_i = torch.full((b, h_q, q_len, 1), float("-inf"), device=q.device, dtype=work_dtype)
    l_i = torch.zeros((b, h_q, q_len, 1), device=q.device, dtype=work_dtype)
    acc_i = torch.zeros((b, h_q, q_len, d), device=q.device, dtype=work_dtype)

    tiles_processed = 0
    peak_scratch = 0

    for seg in segments:
        seg_start = seg.global_start
        seg_end = seg_start + seg.length
        ov_start = max(seg_start, range_start)
        ov_end = min(seg_end, range_end)
        if ov_start >= ov_end:
            continue

        local_start = ov_start - seg_start
        local_end = ov_end - seg_start

        for t0 in range(local_start, local_end, schedule.block_n):
            t1 = min(t0 + schedule.block_n, local_end)
            g0 = seg_start + t0
            g1 = seg_start + t1

            if seg.kind == "fp16":
                assert seg.k_fp16 is not None and seg.v_fp16 is not None
                k_tile = seg.k_fp16[:, :, t0:t1, :].to(dtype=work_dtype)
                v_tile = seg.v_fp16[:, :, t0:t1, :].to(dtype=work_dtype)
                tile_scratch = int(
                    k_tile.numel() * k_tile.element_size() + v_tile.numel() * v_tile.element_size()
                )
                k_exp = _expand_kv_heads(k_tile, kv_repeat)
                v_exp = _expand_kv_heads(v_tile, kv_repeat)
                scores = torch.matmul(q.to(dtype=work_dtype), k_exp.transpose(-2, -1)) * scale
            else:
                assert seg.k_quant is not None and seg.v_quant is not None
                scores_f32, k_scratch = _compute_qk_tile_scores_fused(
                    q,
                    seg.k_quant,
                    t0,
                    t1,
                    kv_repeat=kv_repeat,
                    scale=scale,
                    use_dot_fma_fusion=schedule.use_dot_fma_fusion,
                )
                scores = scores_f32.to(dtype=work_dtype)
                v_tile = _dequantize_tile_from_qt(seg.v_quant, t0, t1).to(dtype=work_dtype)
                tile_scratch = k_scratch + int(v_tile.numel() * v_tile.element_size())
                v_exp = _expand_kv_heads(v_tile, kv_repeat)

            if log_weights is not None:
                scores = scores + log_weights[:, None, None, g0:g1].to(dtype=work_dtype)

            m_i, l_i, acc_i = _online_softmax_update(
                m_i,
                l_i,
                acc_i,
                scores,
                v_exp,
                online_softmax_fp32=schedule.online_softmax_fp32,
            )
            tiles_processed += 1
            peak_scratch = max(peak_scratch, tile_scratch)

    out_f, lse_f = _finalize_online_softmax(m_i, l_i, acc_i)
    return out_f.float(), lse_f.float(), tiles_processed, peak_scratch


class _FusedSinkKIVIDecodeFn(torch.autograd.Function):
    """Zero-materialization Sink-KIVI decode attention with exact recomputation backward for Q."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        q: torch.Tensor,
        segments: list[_CacheSegment],
        total_tokens: int,
        kv_repeat: int,
        log_weights: torch.Tensor | None,
        schedule: FusedAttentionSchedule,
        telemetry_box: dict[str, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eff_splits = max(1, min(schedule.split_kv, total_tokens))
        chunk = math.ceil(total_tokens / eff_splits)
        partial_outs: list[torch.Tensor] = []
        partial_lses: list[torch.Tensor] = []
        total_tiles = 0
        peak_scratch = 0

        for s_idx in range(eff_splits):
            r0 = s_idx * chunk
            if r0 >= total_tokens:
                break
            r1 = min(r0 + chunk, total_tokens)
            p_out, p_lse, n_tiles, scratch = _sink_kivi_forward_range(
                q,
                segments,
                range_start=r0,
                range_end=r1,
                kv_repeat=kv_repeat,
                log_weights=log_weights,
                schedule=schedule,
            )
            partial_outs.append(p_out)
            partial_lses.append(p_lse)
            total_tiles += n_tiles
            peak_scratch = max(peak_scratch, scratch)

        out_f32, lse_f32 = _merge_split_kv_partials(partial_outs, partial_lses)
        telemetry_box["tiles"] = total_tiles
        telemetry_box["peak_scratch"] = peak_scratch

        ctx.save_for_backward(q, out_f32, lse_f32, log_weights)
        ctx.segments = segments
        ctx.kv_repeat = kv_repeat
        ctx.schedule = schedule
        return out_f32.to(dtype=q.dtype), lse_f32

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_out: torch.Tensor,
        grad_lse: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        del grad_lse
        if not ctx.needs_input_grad[0]:
            return (None, None, None, None, None, None, None)

        q, out_f32, lse_f32, log_weights = ctx.saved_tensors
        segments: list[_CacheSegment] = ctx.segments
        kv_repeat: int = ctx.kv_repeat
        schedule: FusedAttentionSchedule = ctx.schedule

        d = int(q.shape[3])
        scale = 1.0 / math.sqrt(float(d))
        grad_out_f = grad_out.float()
        delta = (grad_out_f * out_f32).sum(dim=-1, keepdim=True)
        lse_u = lse_f32.unsqueeze(-1)
        safe_lse = torch.where(torch.isfinite(lse_u), lse_u, torch.zeros_like(lse_u))

        dq = torch.zeros_like(q, dtype=torch.float32)

        for seg in segments:
            for t0 in range(0, seg.length, schedule.block_n):
                t1 = min(t0 + schedule.block_n, seg.length)
                g0 = seg.global_start + t0
                g1 = seg.global_start + t1

                if seg.kind == "fp16":
                    assert seg.k_fp16 is not None and seg.v_fp16 is not None
                    k_tile = seg.k_fp16[:, :, t0:t1, :].float()
                    v_tile = seg.v_fp16[:, :, t0:t1, :].float()
                else:
                    assert seg.k_quant is not None and seg.v_quant is not None
                    k_tile = _dequantize_tile_from_qt(seg.k_quant, t0, t1)
                    v_tile = _dequantize_tile_from_qt(seg.v_quant, t0, t1)

                k_exp = _expand_kv_heads(k_tile, kv_repeat)
                v_exp = _expand_kv_heads(v_tile, kv_repeat)

                scores = torch.matmul(q.float(), k_exp.transpose(-2, -1)) * scale
                if log_weights is not None:
                    scores = scores + log_weights[:, None, None, g0:g1]

                p_tile = torch.where(
                    torch.isfinite(lse_u),
                    torch.exp(scores - safe_lse),
                    torch.zeros_like(scores),
                )
                dp_tile = torch.matmul(grad_out_f, v_exp.transpose(-2, -1))
                ds_tile = p_tile * (dp_tile - delta) * scale
                dq += torch.matmul(ds_tile, k_exp)

        return (dq.to(dtype=q.dtype), None, None, None, None, None, None)


def fused_sink_kivi_decode_attention(
    q: torch.Tensor,
    cache: QuantizedKVCache | QuantizedKVBlock,
    *,
    token_weights: torch.Tensor | None = None,
    schedule: FusedAttentionSchedule | None = None,
    return_telemetry: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, FusedDecodeTelemetry]:
    """Streaming tiled decode attention directly over bit-packed Sink-KIVI KV cache.

    Never materializes the full dequantized ``(B, H_kv, S, D)`` K/V tensors. Instead
    processes FP16 sinks, bit-packed middle blocks, and FP16 recent tokens in
    ``schedule.block_n`` tiles with online softmax and optional Split-KV reduction.

    Args:
        q: Query tensor of shape ``(B, H_q, Q_len, D_head)``.
        cache: :class:`QuantizedKVCache` or :class:`QuantizedKVBlock`.
        token_weights: Optional positive weights ``(B, S)`` or ``(S,)`` (e.g. DivMerge masses).
        schedule: Optional :class:`FusedAttentionSchedule`.
        return_telemetry: When ``True``, also return :class:`FusedDecodeTelemetry`.

    Returns:
        ``(attn_out, lse)`` or ``(attn_out, lse, telemetry)``.
    """
    if q.ndim != 4:
        raise ValueError(f"Expected 4D query tensor (B, H_q, Q_len, D_head), got {tuple(q.shape)}.")

    segments, b_kv, h_kv, d_kv, s_sink, s_mid, s_recent = _extract_cache_segments(cache)
    total_tokens = s_sink + s_mid + s_recent
    if total_tokens == 0:
        raise ValueError("Cannot run decode attention on a cache with 0 stored tokens.")

    b_q, h_q, _, d_q = q.shape
    if b_q != b_kv or d_q != d_kv:
        raise ValueError(
            f"Query shape {tuple(q.shape)} incompatible with cache "
            f"(B={b_kv}, H_kv={h_kv}, D_head={d_kv})."
        )
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv}).")

    kv_repeat = h_q // h_kv
    sched = (
        schedule
        if schedule is not None
        else FusedAttentionSchedule(block_d=max(16, 1 << (d_q - 1).bit_length()))
    )
    log_weights = (
        _prepare_token_log_weights(
            token_weights, batch_size=b_q, seq_len=total_tokens, device=q.device
        )
        if sched.fuse_token_weights
        else None
    )

    telemetry_box: dict[str, int] = {"tiles": 0, "peak_scratch": 0}
    out, lse = _FusedSinkKIVIDecodeFn.apply(
        q,
        segments,
        total_tokens,
        kv_repeat,
        log_weights,
        sched,
        telemetry_box,
    )

    if not return_telemetry:
        return out, lse

    unfused_mat_bytes = int(2 * b_kv * h_kv * total_tokens * d_kv * q.element_size())
    peak_scratch = max(1, telemetry_box["peak_scratch"])
    backend_name = "pytorch_split_kv" if sched.split_kv > 1 else "pytorch_tiled"
    telemetry = FusedDecodeTelemetry(
        backend=backend_name,
        schedule_id=sched.schedule_id(),
        seq_len=total_tokens,
        sink_tokens=s_sink,
        mid_tokens=s_mid,
        recent_tokens=s_recent,
        num_tiles_processed=telemetry_box["tiles"],
        split_kv=sched.split_kv,
        peak_tile_scratch_bytes=telemetry_box["peak_scratch"],
        unfused_materialized_bytes=unfused_mat_bytes,
        scratch_memory_reduction=unfused_mat_bytes / float(peak_scratch),
    )
    return out, lse, telemetry
