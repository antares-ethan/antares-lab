"""Streaming quantized KV cache, GQA decode attention, and realistic KV workload generator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from antares_lab.generative.kv_quant.quantizer import (
    AsymmetricKVQuantizer,
    QuantizedKVBlock,
    QuantizedTensor,
)


class QuantizedKVCache:
    """Streaming sink-aware quantized KV cache supporting ``prefill`` and chunked ``append``.

    Layout in memory:
      1. ``sink_k, sink_v``: exact FP16 prefix sink tokens ``[:num_sink_tokens]``.
      2. ``mid_blocks_k, mid_blocks_v``: list of bit-packed :class:`QuantizedTensor` segments
         flushed in full ``group_size`` chunks without re-quantizing older history.
      3. ``recent_k, recent_v``: exact FP16 trailing residual buffer of length
         ``<= recent_window + group_size - 1``.
    """

    def __init__(self, quantizer: AsymmetricKVQuantizer | None = None) -> None:
        self.quantizer = quantizer if quantizer is not None else AsymmetricKVQuantizer()
        self._sink_k: torch.Tensor | None = None
        self._sink_v: torch.Tensor | None = None
        self._mid_blocks_k: list[QuantizedTensor] = []
        self._mid_blocks_v: list[QuantizedTensor] = []
        self._recent_k: torch.Tensor | None = None
        self._recent_v: torch.Tensor | None = None
        self._output_dtype: torch.dtype = torch.float16

    def _ensure_initialized(self) -> None:
        if self._sink_k is None or self._recent_k is None:
            raise RuntimeError("QuantizedKVCache is empty. Call prefill() or append() first.")

    @property
    def is_empty(self) -> bool:
        return self._sink_k is None

    @property
    def batch_size(self) -> int:
        self._ensure_initialized()
        assert self._sink_k is not None
        return int(self._sink_k.shape[0])

    @property
    def num_kv_heads(self) -> int:
        self._ensure_initialized()
        assert self._sink_k is not None
        return int(self._sink_k.shape[1])

    @property
    def head_dim(self) -> int:
        self._ensure_initialized()
        assert self._sink_k is not None
        return int(self._sink_k.shape[3])

    @property
    def num_sink_tokens(self) -> int:
        return int(self._sink_k.shape[2]) if self._sink_k is not None else 0

    @property
    def num_mid_tokens(self) -> int:
        return sum(blk.num_tokens for blk in self._mid_blocks_k)

    @property
    def num_recent_tokens(self) -> int:
        return int(self._recent_k.shape[2]) if self._recent_k is not None else 0

    @property
    def num_mid_blocks(self) -> int:
        return len(self._mid_blocks_k)

    @property
    def total_tokens(self) -> int:
        return self.num_sink_tokens + self.num_mid_tokens + self.num_recent_tokens

    @property
    def seq_len(self) -> int:
        return self.total_tokens

    @property
    def output_dtype(self) -> torch.dtype:
        return self._output_dtype

    def reset(self) -> None:
        """Clear all stored KV states."""
        self._sink_k = None
        self._sink_v = None
        self._mid_blocks_k.clear()
        self._mid_blocks_v.clear()
        self._recent_k = None
        self._recent_v = None

    def prefill(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Populate the cache from an initial prefill ``(k, v)`` of shape ``(B, H_kv, S, D_head)``."""
        block = self.quantizer.quantize(k, v)
        self._output_dtype = block.output_dtype
        self._sink_k = block.sink_k
        self._sink_v = block.sink_v
        self._mid_blocks_k = [block.mid_k] if block.mid_k is not None else []
        self._mid_blocks_v = [block.mid_v] if block.mid_v is not None else []
        self._recent_k = block.recent_k
        self._recent_v = block.recent_v

    def append(self, new_k: torch.Tensor, new_v: torch.Tensor) -> None:
        """Append new decode/chunk KV tokens to the FP16 buffer and flush full groups cleanly."""
        if new_k.ndim != 4 or new_v.ndim != 4 or new_k.shape != new_v.shape:
            raise ValueError(
                f"Expected matching 4D (B, H_kv, S_new, D_head) tensors, "
                f"got K={tuple(new_k.shape)} and V={tuple(new_v.shape)}."
            )

        if self.is_empty:
            self.prefill(new_k, new_v)
            return

        assert self._sink_k is not None and self._sink_v is not None
        assert self._recent_k is not None and self._recent_v is not None

        if (
            new_k.shape[0] != self.batch_size
            or new_k.shape[1] != self.num_kv_heads
            or new_k.shape[3] != self.head_dim
        ):
            raise ValueError(
                f"Appended KV shape {tuple(new_k.shape)} incompatible with cache "
                f"(B={self.batch_size}, H_kv={self.num_kv_heads}, D_head={self.head_dim})."
            )

        if new_k.shape[2] == 0:
            return

        nk = new_k.to(device=self._sink_k.device, dtype=torch.float16)
        nv = new_v.to(device=self._sink_v.device, dtype=torch.float16)

        cfg = self.quantizer.config
        if not cfg.enabled:
            self._recent_k = torch.cat((self._recent_k, nk), dim=2).contiguous()
            self._recent_v = torch.cat((self._recent_v, nv), dim=2).contiguous()
            return

        # 1. Fill attention sink prefix if prefill was shorter than num_sink_tokens.
        sink_deficit = cfg.num_sink_tokens - self.num_sink_tokens
        if sink_deficit > 0:
            take = min(sink_deficit, int(nk.shape[2]))
            self._sink_k = torch.cat((self._sink_k, nk[:, :, :take, :]), dim=2).contiguous()
            self._sink_v = torch.cat((self._sink_v, nv[:, :, :take, :]), dim=2).contiguous()
            nk = nk[:, :, take:, :]
            nv = nv[:, :, take:, :]
            if nk.shape[2] == 0:
                return

        # 2. Append remaining tokens to the FP16 recent residual buffer.
        self._recent_k = torch.cat((self._recent_k, nk), dim=2).contiguous()
        self._recent_v = torch.cat((self._recent_v, nv), dim=2).contiguous()

        # 3. Flush complete groups beyond recent_window into quantized middle storage.
        excess = int(self._recent_k.shape[2]) - cfg.recent_window
        if excess >= cfg.group_size:
            flush_len = (excess // cfg.group_size) * cfg.group_size
            flush_k = self._recent_k[:, :, :flush_len, :]
            flush_v = self._recent_v[:, :, :flush_len, :]
            qk, qv = self.quantizer.quantize_segment(flush_k, flush_v)
            self._mid_blocks_k.append(qk)
            self._mid_blocks_v.append(qv)
            self._recent_k = self._recent_k[:, :, flush_len:, :].contiguous()
            self._recent_v = self._recent_v[:, :, flush_len:, :].contiguous()

    def materialize(self, *, dtype: torch.dtype | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize middle blocks and return contiguous full ``(k, v)`` tensors."""
        self._ensure_initialized()
        assert self._sink_k is not None and self._sink_v is not None
        assert self._recent_k is not None and self._recent_v is not None

        target_dtype = dtype if dtype is not None else self._output_dtype
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []

        if self._sink_k.shape[2] > 0:
            k_parts.append(self._sink_k.to(dtype=target_dtype))
            v_parts.append(self._sink_v.to(dtype=target_dtype))

        for qk, qv in zip(self._mid_blocks_k, self._mid_blocks_v, strict=True):
            dk, dv = self.quantizer.dequantize_segment(qk, qv, dtype=target_dtype)
            k_parts.append(dk)
            v_parts.append(dv)

        if self._recent_k.shape[2] > 0:
            k_parts.append(self._recent_k.to(dtype=target_dtype))
            v_parts.append(self._recent_v.to(dtype=target_dtype))

        if not k_parts:
            return self._sink_k.to(dtype=target_dtype), self._sink_v.to(dtype=target_dtype)
        if len(k_parts) == 1:
            return k_parts[0].contiguous(), v_parts[0].contiguous()
        return torch.cat(k_parts, dim=2).contiguous(), torch.cat(v_parts, dim=2).contiguous()

    def memory_bytes(self) -> int:
        """Exact byte footprint across FP16 sinks, quantized middle blocks, and FP16 recent."""
        if self.is_empty:
            return 0
        assert self._sink_k is not None and self._sink_v is not None
        assert self._recent_k is not None and self._recent_v is not None

        fp16_bytes = (
            self._sink_k.numel() * self._sink_k.element_size()
            + self._sink_v.numel() * self._sink_v.element_size()
            + self._recent_k.numel() * self._recent_k.element_size()
            + self._recent_v.numel() * self._recent_v.element_size()
        )
        mid_bytes = sum(b.memory_bytes() for b in self._mid_blocks_k) + sum(
            b.memory_bytes() for b in self._mid_blocks_v
        )
        return int(fp16_bytes + mid_bytes)

    def fp16_baseline_bytes(self) -> int:
        """Exact uncompressed FP16 baseline bytes for the stored tokens."""
        if self.is_empty:
            return 0
        total_elems = 2 * self.batch_size * self.num_kv_heads * self.total_tokens * self.head_dim
        return int(total_elems * 2)

    def compression_ratio(self) -> float:
        mem = self.memory_bytes()
        if mem == 0:
            return 1.0
        return self.fp16_baseline_bytes() / float(mem)

    def effective_bits_per_elem(self) -> float:
        if self.is_empty or self.total_tokens == 0:
            return 0.0
        total_elems = 2 * self.batch_size * self.num_kv_heads * self.total_tokens * self.head_dim
        return (self.memory_bytes() * 8.0) / float(total_elems)


def decode_attention_with_kv_cache(
    q: torch.Tensor,
    cache: QuantizedKVCache | QuantizedKVBlock,
    token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product GQA attention over a quantized KV cache.

    Supports optional ``token_weights`` (e.g., DivMerge residual token cardinalities ``m_j``)
    by adding ``log(token_weights)`` proportional attention bias to pre-softmax logits.

    Args:
        q: Query tensor of shape ``(B, H_q, Q_len, D_head)``.
        cache: :class:`QuantizedKVCache` or :class:`QuantizedKVBlock`.
        token_weights: Optional positive weights of shape ``(B, S)`` or ``(S,)``.

    Returns:
        Tuple ``(attn_out, attn_probs)`` where ``attn_out`` has shape ``(B, H_q, Q_len, D_head)``
        in ``q.dtype`` and ``attn_probs`` has shape ``(B, H_q, Q_len, S)`` in ``float32``.
    """
    if q.ndim != 4:
        raise ValueError(f"Expected 4D query tensor (B, H_q, Q_len, D_head), got {tuple(q.shape)}.")

    if isinstance(cache, QuantizedKVCache):
        k, v = cache.materialize(dtype=q.dtype)
    elif isinstance(cache, QuantizedKVBlock):
        quantizer = AsymmetricKVQuantizer(cache.config)
        k, v = quantizer.dequantize(cache, dtype=q.dtype)
    else:
        raise TypeError(
            f"cache must be QuantizedKVCache or QuantizedKVBlock, got {type(cache).__name__}."
        )

    batch_q, num_q_heads, _, head_dim = q.shape
    batch_k, num_kv_heads, seq_len, head_dim_k = k.shape
    if batch_q != batch_k or head_dim != head_dim_k:
        raise ValueError(
            f"Query shape {tuple(q.shape)} incompatible with KV shape {tuple(k.shape)}."
        )
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
        )

    kv_repeat = num_q_heads // num_kv_heads
    if kv_repeat > 1:
        k_exp = k.repeat_interleave(kv_repeat, dim=1)
        v_exp = v.repeat_interleave(kv_repeat, dim=1)
    else:
        k_exp = k
        v_exp = v

    scale = 1.0 / math.sqrt(float(head_dim))
    logits = torch.matmul(q * scale, k_exp.transpose(-2, -1)).float()  # (B, H_q, Q_len, S)

    if token_weights is not None:
        w = token_weights.to(device=logits.device, dtype=torch.float32)
        if w.ndim == 1:
            w = w.unsqueeze(0).expand(batch_q, -1)
        if w.ndim != 2 or w.shape != (batch_q, seq_len):
            raise ValueError(
                f"token_weights must have shape ({batch_q}, {seq_len}) or ({seq_len},), "
                f"got {tuple(token_weights.shape)}."
            )
        logits = logits + torch.log(w.clamp_min(1e-6))[:, None, None, :]

    attn_probs = torch.softmax(logits, dim=-1)
    attn_out = torch.matmul(attn_probs.to(dtype=v_exp.dtype), v_exp)
    return attn_out, attn_probs


@dataclass(frozen=True)
class AttentionFidelityMetrics:
    """Attention output & distribution preservation metrics vs FP16 reference."""

    cosine_sim: float
    rel_l2_err: float
    kl_div: float


def evaluate_attention_fidelity(
    ref_out: torch.Tensor,
    ref_probs: torch.Tensor,
    cand_out: torch.Tensor,
    cand_probs: torch.Tensor,
) -> AttentionFidelityMetrics:
    """Measure output cosine similarity, relative L2 error, and attention KL divergence."""
    ref_f = ref_out.float()
    cand_f = cand_out.float()

    cos = float(F.cosine_similarity(ref_f, cand_f, dim=-1).mean().item())
    diff_norm = torch.linalg.vector_norm(ref_f - cand_f, ord=2, dim=-1)
    ref_norm = torch.linalg.vector_norm(ref_f, ord=2, dim=-1).clamp_min(1e-6)
    rel_l2 = float((diff_norm / ref_norm).mean().item())

    eps = 1e-7
    p = ref_probs.float().clamp_min(eps)
    q_prob = cand_probs.float().clamp_min(eps)
    kl_per_query = (p * (torch.log(p) - torch.log(q_prob))).sum(dim=-1).clamp_min(0.0)
    kl_div = float(kl_per_query.mean().item())

    return AttentionFidelityMetrics(
        cosine_sim=cos,
        rel_l2_err=rel_l2,
        kl_div=kl_div,
    )


@dataclass(frozen=True)
class RealisticKVWorkload:
    """Structured long-context GQA KV-cache workload modeling modern decoder statistics."""

    q: torch.Tensor  # (B, H_q, Q_len, D_head)
    k: torch.Tensor  # (B, H_kv, S, D_head)
    v: torch.Tensor  # (B, H_kv, S, D_head)
    num_sink_tokens: int
    recent_window: int
    outlier_channel_indices: tuple[int, ...]


def generate_realistic_kv_workload(
    *,
    batch_size: int = 1,
    num_heads: int = 16,
    num_kv_heads: int = 4,
    seq_len: int = 2048,
    head_dim: int = 64,
    num_queries: int = 16,
    num_sink_tokens: int = 4,
    recent_window: int = 32,
    num_outlier_channels: int = 6,
    seed: int = 42,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> RealisticKVWorkload:
    """Generate a reproducible long-context KV workload exhibiting empirical LLM structure.

    Models four well-documented KV-cache properties from StreamingLLM & KIVI:
      1. **Heavy-tailed persistent channel outliers in Keys**: a fixed subset of head
         channels carries persistent high-amplitude bias + scale (``8x-14x`` normal channels)
         across the entire sequence, crushing naive per-token quantization.
      2. **High-norm Attention Sink prefix tokens** (``[:num_sink_tokens]``): receive
         ~35-45% of softmax attention mass across query heads and carry distinct sink value
         vectors.
      3. **Local recency correlation** (``[-recent_window:]``): correlated with active
         decode queries (~25-32% attention mass).
      4. **Value token-level magnitude variance & long-range retrieved middle tokens**:
         middle-context tokens exhibit per-token norm variance and contain salient retrieved
         context tokens (~28-35% attention mass), ensuring middle-segment quantization
         fidelity directly impacts downstream attention output.
    """
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
        )
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}.")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_sink = min(num_sink_tokens, seq_len)
    n_recent = min(recent_window, max(0, seq_len - n_sink))
    mid_start = n_sink
    mid_end = seq_len - n_recent
    mid_len = mid_end - mid_start

    # Choose deterministic persistent outlier channels in Keys (e.g., 6 out of 64 channels).
    n_out = min(max(1, num_outlier_channels), max(1, head_dim // 4))
    perm = torch.randperm(head_dim, generator=gen)
    outlier_idx = torch.sort(perm[:n_out]).values
    normal_mask = torch.ones(head_dim, dtype=torch.bool)
    normal_mask[outlier_idx] = False
    normal_idx = torch.nonzero(normal_mask, as_tuple=False).squeeze(-1)
    n_norm = int(normal_idx.numel())

    # 1. Base Keys and Values in float32
    k = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), generator=gen) * 0.56
    v = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), generator=gen) * 0.65

    # Low-frequency temporal correlation across sequence (RoPE + contextual coherence)
    t_axis = torch.linspace(0.0, 2.0 * math.pi, seq_len)
    wave_sin = torch.sin(t_axis).view(1, 1, seq_len, 1)
    wave_cos = torch.cos(t_axis * 1.5).view(1, 1, seq_len, 1)
    drift_a = torch.randn((1, num_kv_heads, 1, head_dim), generator=gen) * 0.24
    drift_b = torch.randn((1, num_kv_heads, 1, head_dim), generator=gen) * 0.24
    k = k + wave_sin * drift_a + wave_cos * drift_b

    # Value token-level variance (some content tokens carry 2.2x-3.0x norm across head_dim)
    tok_scales = torch.exp(
        torch.randn((batch_size, num_kv_heads, seq_len, 1), generator=gen) * 0.48
    ).clamp(0.45, 3.2)
    v = v * tok_scales

    # 2. Construct semantic subspace directions on normal channels for:
    #    - sink anchor direction (~40% attention mass)
    #    - local recency direction (~28% attention mass)
    #    - per-query long-range retrieved middle tokens (~20% needle + ~12% context mass)
    sink_dir = F.normalize(torch.randn((batch_size, num_kv_heads, n_norm), generator=gen), dim=-1)
    recent_dir = F.normalize(torch.randn((batch_size, num_kv_heads, n_norm), generator=gen), dim=-1)

    # Queries live primarily on normal semantic channels with small residual on outlier channels.
    kv_repeat = num_heads // num_kv_heads
    q = torch.randn((batch_size, num_heads, num_queries, head_dim), generator=gen) * 0.25

    # Build distinct long-range semantic directions in normal channels for middle retrieval.
    n_topics = min(num_queries, 8)
    topic_k_dirs = F.normalize(
        torch.randn((batch_size, num_kv_heads, n_topics, n_norm), generator=gen), dim=-1
    )
    topic_v_vecs = (
        F.normalize(
            torch.randn((batch_size, num_kv_heads, n_topics, head_dim), generator=gen), dim=-1
        )
        * 5.5
    )

    # Scale semantic dot products smoothly with log(seq_len) so sink mass stays ~38-42%
    # across sequence lengths from 128 to 4096.
    scale_ref = math.sqrt(float(head_dim))
    log_s = math.log(max(seq_len, 16))
    q_gain = 6.2 * (scale_ref / 8.0)

    # Inject structured sink keys & distinct sink values on [:n_sink]
    if n_sink > 0:
        sink_v_anchor = (
            F.normalize(
                torch.randn((batch_size, num_kv_heads, n_sink, head_dim), generator=gen), dim=-1
            )
            * 6.8
        )
        v[:, :, :n_sink, :] = sink_v_anchor
        sink_k_gain = (log_s - 0.10) * scale_ref / max(q_gain, 1e-6)
        sink_k_norm = (
            sink_dir.unsqueeze(2) * sink_k_gain
            + torch.randn((batch_size, num_kv_heads, n_sink, n_norm), generator=gen) * 0.22
        )
        k[:, :, :n_sink, normal_idx] = sink_k_norm

    # Inject structured recent local keys & values on [-n_recent:]
    if n_recent > 0:
        recency_ramp = torch.linspace(0.75, 1.15, n_recent).view(1, 1, n_recent, 1)
        recent_k_gain = max(2.0, log_s - 2.30) * scale_ref / max(q_gain, 1e-6)
        recent_k_norm = (
            recent_dir.unsqueeze(2) * (recent_k_gain * recency_ramp)
            + torch.randn((batch_size, num_kv_heads, n_recent, n_norm), generator=gen) * 0.35
        )
        k[:, :, mid_end:, normal_idx] = recent_k_norm
        recent_v_base = (
            F.normalize(torch.randn((batch_size, num_kv_heads, 1, head_dim), generator=gen), dim=-1)
            * 5.2
        )
        v[:, :, mid_end:, :] = (
            recent_v_base
            + torch.randn((batch_size, num_kv_heads, n_recent, head_dim), generator=gen) * 0.50
        )

    # Inject salient long-range retrieved tokens across the middle segment
    if mid_len >= n_topics:
        needle_k_gain = max(2.5, log_s - 0.42) * scale_ref / max(q_gain, 1e-6)
        stride = max(1, mid_len // (n_topics * 3))
        for t_id in range(n_topics):
            for rep in range(3):
                pos = mid_start + min(mid_len - 1, (t_id * 3 + rep) * stride + stride // 2)
                k[:, :, pos, normal_idx] = (
                    topic_k_dirs[:, :, t_id, :] * needle_k_gain
                    + torch.randn((batch_size, num_kv_heads, n_norm), generator=gen) * 0.22
                )
                v[:, :, pos, :] = topic_v_vecs[:, :, t_id, :]

    # Align each query head with: sink (~40% mass) + recent (~28% mass) + its middle topic (~32%)
    for h_kv in range(num_kv_heads):
        h_start = h_kv * kv_repeat
        h_end = h_start + kv_repeat
        for q_i in range(num_queries):
            t_id = q_i % n_topics
            head_jitter = torch.randn((batch_size, kv_repeat, n_norm), generator=gen) * 0.18
            q_norm_vec = (
                q_gain * sink_dir[:, h_kv : h_kv + 1, :]
                + q_gain * recent_dir[:, h_kv : h_kv + 1, :]
                + q_gain * topic_k_dirs[:, h_kv : h_kv + 1, t_id, :]
                + head_jitter
            )
            q[:, h_start:h_end, q_i, normal_idx] = q_norm_vec

    # 3. Inject heavy-tailed persistent channel outliers into Keys (KIVI signature!)
    #    Each outlier channel has a strong persistent offset (+/- 11..18) across all tokens.
    signs = torch.where(
        torch.rand((batch_size, num_kv_heads, 1, n_out), generator=gen) > 0.5, 1.0, -1.0
    )
    mag = 11.0 + 7.0 * torch.rand((batch_size, num_kv_heads, 1, n_out), generator=gen)
    persistent_bias = signs * mag
    outlier_var = torch.randn((batch_size, num_kv_heads, seq_len, n_out), generator=gen) * 0.90
    k[:, :, :, outlier_idx] = persistent_bias + outlier_var

    # Sink tokens additionally exhibit sharp outlier spikes (StreamingLLM / Massive Activations)
    if n_sink > 0:
        sink_spike = signs * (
            12.0 + 6.0 * torch.rand((batch_size, num_kv_heads, n_sink, n_out), generator=gen)
        )
        k[:, :, :n_sink, outlier_idx] = k[:, :, :n_sink, outlier_idx] + sink_spike

    # Keep query magnitude small on outlier channels so FP16 attention remains well-calibrated
    # while naive per-token quantization suffers catastrophic range inflation from outlier channels.
    q[:, :, :, outlier_idx] = (
        torch.randn((batch_size, num_heads, num_queries, n_out), generator=gen) * 0.12
    )

    return RealisticKVWorkload(
        q=q.to(device=device, dtype=dtype).contiguous(),
        k=k.to(device=device, dtype=dtype).contiguous(),
        v=v.to(device=device, dtype=dtype).contiguous(),
        num_sink_tokens=n_sink,
        recent_window=n_recent,
        outlier_channel_indices=tuple(int(i) for i in outlier_idx.tolist()),
    )
