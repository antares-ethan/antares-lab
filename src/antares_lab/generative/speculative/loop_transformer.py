"""GLM-5.4-style Loop Transformer with Cross-Loop Hybrid KV Sharing & Loop-Depth Self-Speculation.

Implements the three core inference and architectural mechanisms popularized by
open-weight Loop Transformers (such as GLM-5.4's 26 opening + 28x2 looped core +
24 closing = 78 physical -> 106 effective layers):

1. **Gated Progressive Residual Updates**: learned per-token scalar gates on each
   loop pass modulate candidate updates back into the residual stream so repeated
   block execution deepens representations without activation norm explosion.
2. **Cross-Loop Hybrid KV Cache Sharing**: pass ``r >= 2`` reuses pass-1 global KV
   states for distant tokens while maintaining a bounded local sliding window ``W``
   of fresh pass-``r`` KV states (alongside exact ``separate`` and zero-overhead
   ``cross_loop_share`` modes), collapsing extra multi-loop KV memory from
   ``+(R-1)*L_loop/L_phys`` (+35.9% for 78->106L) to ``O(W)`` independent of
   context length.
3. **Loop-Depth Self-Speculative Decoding**: drafts ``K`` tokens using 1 loop pass
   (78 effective layers or post-pass-1 exit) and verifies all ``K`` tokens in one
   parallel ``R``-loop pass (106 effective layers), reusing both opening-layer and
   pass-1 hidden states/KV caches with exact lossless rejection sampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from antares_lab.generative.speculative.config import (
    SpeculativeDecodeConfig,
    SpeculativeGenerationResult,
    SpeculativeStats,
)
from antares_lab.generative.speculative.model import (
    RMSNorm,
    _apply_rope,
    _build_rope_cache,
)
from antares_lab.generative.speculative.sampling import (
    logits_to_probs,
    sample_from_probs,
    verify_draft_tokens,
)

LoopKVCacheMode = Literal["separate", "cross_loop_share", "hybrid_window"]
LoopDraftMode = Literal["one_loop_full", "post_loop1_exit"]


@dataclass(frozen=True)
class LoopTransformerConfig:
    """Configuration for a GLM-5.4-style Loop Transformer causal language model.

    The layer stack executes:
    ``Opening (num_open_layers) -> Loop Core (num_loop_layers x num_loops) -> Closing (num_close_layers)``.
    Setting ``num_open_layers=26, num_loop_layers=28, num_close_layers=24, num_loops=2``
    matches GLM-5.4's exact 78 physical -> 106 effective layer topology.
    """

    vocab_size: int = 512
    hidden_dim: int = 128
    num_open_layers: int = 4
    num_loop_layers: int = 4
    num_close_layers: int = 4
    num_loops: int = 2
    num_heads: int = 4
    num_kv_heads: int | None = None
    head_dim: int | None = None
    ffn_dim: int | None = None
    max_seq_len: int = 2048
    kv_cache_mode: LoopKVCacheMode = "hybrid_window"
    loop_sliding_window: int = 64
    use_progressive_gates: bool = True
    gate_init_biases: tuple[float, ...] | None = None
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < 4:
            raise ValueError(f"vocab_size must be >= 4, got {self.vocab_size}")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.num_open_layers < 1:
            raise ValueError(f"num_open_layers must be >= 1, got {self.num_open_layers}")
        if self.num_loop_layers < 1:
            raise ValueError(f"num_loop_layers must be >= 1, got {self.num_loop_layers}")
        if self.num_close_layers < 1:
            raise ValueError(f"num_close_layers must be >= 1, got {self.num_close_layers}")
        if self.num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {self.num_loops}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        kv_heads = self.resolved_num_kv_heads
        if kv_heads <= 0 or self.num_heads % kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({kv_heads})."
            )
        if self.head_dim is None and self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads}) "
                "when head_dim is not set explicitly."
            )
        if self.resolved_head_dim <= 0 or self.resolved_head_dim % 2 != 0:
            raise ValueError(
                f"head_dim must be a positive even integer for RoPE, got {self.resolved_head_dim}."
            )
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.kv_cache_mode not in ("separate", "cross_loop_share", "hybrid_window"):
            raise ValueError(
                "kv_cache_mode must be 'separate', 'cross_loop_share', or 'hybrid_window', "
                f"got {self.kv_cache_mode!r}"
            )
        if self.kv_cache_mode == "hybrid_window" and self.loop_sliding_window < 1:
            raise ValueError(
                f"loop_sliding_window must be >= 1 for 'hybrid_window', got {self.loop_sliding_window}"
            )
        if self.gate_init_biases is not None and len(self.gate_init_biases) != self.num_loops:
            raise ValueError(
                f"gate_init_biases length ({len(self.gate_init_biases)}) must match "
                f"num_loops ({self.num_loops})."
            )
        if self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {self.rms_norm_eps}")
        if self.rope_theta <= 1.0:
            raise ValueError(f"rope_theta must be > 1.0, got {self.rope_theta}")

    @property
    def resolved_num_kv_heads(self) -> int:
        return self.num_heads if self.num_kv_heads is None else self.num_kv_heads

    @property
    def resolved_head_dim(self) -> int:
        return self.hidden_dim // self.num_heads if self.head_dim is None else self.head_dim

    @property
    def resolved_ffn_dim(self) -> int:
        if self.ffn_dim is not None:
            return self.ffn_dim
        raw = round(self.hidden_dim * 8 / 3)
        return max(16, ((raw + 15) // 16) * 16)

    @property
    def gqa_group_size(self) -> int:
        return self.num_heads // self.resolved_num_kv_heads

    @property
    def physical_layers(self) -> int:
        return self.num_open_layers + self.num_loop_layers + self.num_close_layers

    @property
    def effective_layers(self) -> int:
        return self.num_open_layers + self.num_loops * self.num_loop_layers + self.num_close_layers

    @property
    def depth_expansion_ratio(self) -> float:
        return self.effective_layers / float(self.physical_layers)

    @property
    def extra_loop_layers(self) -> int:
        return (self.num_loops - 1) * self.num_loop_layers

    @property
    def resolved_gate_init_biases(self) -> tuple[float, ...]:
        if self.gate_init_biases is not None:
            return self.gate_init_biases
        if self.num_loops == 1:
            return (0.0,)
        # Pass 0 writes conservatively (sigmoid(-0.4) ~= 0.40); deeper passes refine progressively.
        return tuple(-0.4 - 0.35 * i for i in range(self.num_loops))

    @classmethod
    def glm54_scaled(
        cls,
        *,
        scale: Literal["tiny", "local", "half", "full_topology"] = "local",
        vocab_size: int = 512,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_kv_heads: int | None = 2,
        num_loops: int = 2,
        kv_cache_mode: LoopKVCacheMode = "hybrid_window",
        loop_sliding_window: int = 64,
        use_progressive_gates: bool = True,
        gate_init_biases: tuple[float, ...] | None = None,
        max_seq_len: int = 2048,
    ) -> LoopTransformerConfig:
        """Build a LoopTransformerConfig matching GLM-5.4's 26:28:24 layer proportions."""
        presets: dict[str, tuple[int, int, int]] = {
            "tiny": (2, 3, 2),  # 7 phys -> 10 eff (1.43x)
            "local": (4, 5, 4),  # 13 phys -> 18 eff (1.385x vs GLM-5.4 1.359x)
            "half": (13, 14, 12),  # 39 phys -> 53 eff (exact 1/2 GLM-5.4: 1.3590x)
            "full_topology": (26, 28, 24),  # 78 phys -> 106 eff (exact GLM-5.4: 1.3590x)
        }
        if scale not in presets:
            raise ValueError(f"Unknown preset scale {scale!r}; choose from {tuple(presets)}")
        n_open, n_loop, n_close = presets[scale]
        return cls(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            num_open_layers=n_open,
            num_loop_layers=n_loop,
            num_close_layers=n_close,
            num_loops=num_loops,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_seq_len=max_seq_len,
            kv_cache_mode=kv_cache_mode,
            loop_sliding_window=loop_sliding_window,
            use_progressive_gates=use_progressive_gates,
            gate_init_biases=gate_init_biases,
        )


class LoopKVCache:
    """KV cache supporting Separate, Cross-Loop Shared, and Hybrid Sliding-Window modes.

    Tracks:
    - ``open`` caches: ``num_open_layers`` full-sequence caches.
    - ``loop_pass0`` caches: ``num_loop_layers`` full-sequence global caches (shared
      across loop iterations ``r >= 1`` in ``cross_loop_share`` and ``hybrid_window``).
    - ``loop_extra`` caches: ``(num_loops - 1) x num_loop_layers`` caches storing either
      full sequences (``separate``), bounded sliding windows of capacity
      ``loop_sliding_window + rollback_slack`` (``hybrid_window``), or ``None``
      (``cross_loop_share``).
    - ``close`` caches: ``num_close_layers`` full-sequence caches.

    Supports O(1)-slice ``crop(new_len)`` rollback for lossless speculative decoding.
    """

    def __init__(
        self,
        config: LoopTransformerConfig,
        *,
        rollback_slack: int = 0,
    ) -> None:
        if rollback_slack < 0:
            raise ValueError(f"rollback_slack must be >= 0, got {rollback_slack}")
        self.config = config
        self.mode: LoopKVCacheMode = config.kv_cache_mode
        self.window_size = config.loop_sliding_window
        self.rollback_slack = rollback_slack
        self.max_window_retain = self.window_size + self.rollback_slack

        self._open_k: list[torch.Tensor | None] = [None] * config.num_open_layers
        self._open_v: list[torch.Tensor | None] = [None] * config.num_open_layers

        self._pass0_k: list[torch.Tensor | None] = [None] * config.num_loop_layers
        self._pass0_v: list[torch.Tensor | None] = [None] * config.num_loop_layers

        extra_loops = max(0, config.num_loops - 1)
        self._extra_k: list[list[torch.Tensor | None]] = [
            [None] * config.num_loop_layers for _ in range(extra_loops)
        ]
        self._extra_v: list[list[torch.Tensor | None]] = [
            [None] * config.num_loop_layers for _ in range(extra_loops)
        ]
        # Absolute sequence index of slot 0 in _extra_{k,v}[r-1][l]
        self._extra_start: list[list[int]] = [
            [0] * config.num_loop_layers for _ in range(extra_loops)
        ]
        # Logical total sequence length processed by pass r >= 1 (needed for cross_loop_share)
        self._extra_logical_len: list[list[int]] = [
            [0] * config.num_loop_layers for _ in range(extra_loops)
        ]

        self._close_k: list[torch.Tensor | None] = [None] * config.num_close_layers
        self._close_v: list[torch.Tensor | None] = [None] * config.num_close_layers

    @staticmethod
    def _cat_pair(
        prev_k: torch.Tensor | None,
        prev_v: torch.Tensor | None,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prev_k is None or prev_v is None:
            return new_k, new_v
        return torch.cat((prev_k, new_k), dim=2), torch.cat((prev_v, new_v), dim=2)

    def open_seq_len(self, layer_idx: int) -> int:
        k = self._open_k[layer_idx]
        return 0 if k is None else int(k.shape[2])

    def pass0_seq_len(self, layer_idx: int) -> int:
        k = self._pass0_k[layer_idx]
        return 0 if k is None else int(k.shape[2])

    def extra_seq_len(self, loop_idx: int, layer_idx: int) -> int:
        return self._extra_logical_len[loop_idx - 1][layer_idx]

    def close_seq_len(self, layer_idx: int) -> int:
        k = self._close_k[layer_idx]
        return 0 if k is None else int(k.shape[2])

    def append_open(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_full, v_full = self._cat_pair(
            self._open_k[layer_idx], self._open_v[layer_idx], k_new, v_new
        )
        self._open_k[layer_idx] = k_full
        self._open_v[layer_idx] = v_full
        return k_full, v_full

    def append_loop_pass0(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_full, v_full = self._cat_pair(
            self._pass0_k[layer_idx], self._pass0_v[layer_idx], k_new, v_new
        )
        self._pass0_k[layer_idx] = k_full
        self._pass0_v[layer_idx] = v_full
        return k_full, v_full

    def get_loop_pass0(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        k = self._pass0_k[layer_idx]
        v = self._pass0_v[layer_idx]
        if k is None or v is None:
            raise RuntimeError(f"Pass-0 KV cache at loop layer {layer_idx} has not been populated.")
        return k, v

    def append_loop_extra(
        self,
        loop_idx: int,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        *,
        seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Append pass ``loop_idx >= 1`` KV and return ``(k_avail, v_avail, start_pos)``.

        In ``hybrid_window`` mode, returns all positions needed for the current step
        (previous retained window + newly appended chunk) and then trims the stored
        cache to at most ``window_size + rollback_slack`` trailing positions so steady-state
        memory stays strictly ``O(W)``.
        """
        r_slot = loop_idx - 1
        seq_new = int(k_new.shape[2]) if seq_len is None else seq_len
        prev_len = self._extra_logical_len[r_slot][layer_idx]
        new_total_len = prev_len + seq_new

        if self.mode == "cross_loop_share":
            self._extra_logical_len[r_slot][layer_idx] = new_total_len
            k0, v0 = self.get_loop_pass0(layer_idx)
            return k0[:, :, :new_total_len, :], v0[:, :, :new_total_len, :], 0

        k_cat, v_cat = self._cat_pair(
            self._extra_k[r_slot][layer_idx],
            self._extra_v[r_slot][layer_idx],
            k_new,
            v_new,
        )
        start_pos = self._extra_start[r_slot][layer_idx]
        self._extra_logical_len[r_slot][layer_idx] = new_total_len

        if self.mode == "separate":
            self._extra_k[r_slot][layer_idx] = k_cat
            self._extra_v[r_slot][layer_idx] = v_cat
            self._extra_start[r_slot][layer_idx] = 0
            return k_cat, v_cat, 0

        # hybrid_window: return full k_cat covering current query window, store bounded tail
        if k_cat.shape[2] > self.max_window_retain:
            trim = int(k_cat.shape[2]) - self.max_window_retain
            self._extra_k[r_slot][layer_idx] = k_cat[:, :, trim:, :].contiguous()
            self._extra_v[r_slot][layer_idx] = v_cat[:, :, trim:, :].contiguous()
            self._extra_start[r_slot][layer_idx] = start_pos + trim
        else:
            self._extra_k[r_slot][layer_idx] = k_cat
            self._extra_v[r_slot][layer_idx] = v_cat
            self._extra_start[r_slot][layer_idx] = start_pos
        return k_cat, v_cat, start_pos

    def append_close(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_full, v_full = self._cat_pair(
            self._close_k[layer_idx], self._close_v[layer_idx], k_new, v_new
        )
        self._close_k[layer_idx] = k_full
        self._close_v[layer_idx] = v_full
        return k_full, v_full

    def clone_close_caches(self) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
        ks = [None if t is None else t.clone() for t in self._close_k]
        vs = [None if t is None else t.clone() for t in self._close_v]
        return ks, vs

    def crop(self, new_len: int) -> None:
        """Roll back every layer cache to logical length ``<= new_len``."""
        if new_len < 0:
            raise ValueError(f"new_len must be >= 0, got {new_len}")

        def _crop_list(ks: list[torch.Tensor | None], vs: list[torch.Tensor | None]) -> None:
            for i in range(len(ks)):
                k, v = ks[i], vs[i]
                if k is None or v is None:
                    continue
                if new_len == 0:
                    ks[i], vs[i] = None, None
                elif k.shape[2] > new_len:
                    ks[i] = k[:, :, :new_len, :].contiguous()
                    vs[i] = v[:, :, :new_len, :].contiguous()

        _crop_list(self._open_k, self._open_v)
        _crop_list(self._pass0_k, self._pass0_v)
        _crop_list(self._close_k, self._close_v)

        for r_slot in range(len(self._extra_k)):
            for l_idx in range(self.config.num_loop_layers):
                prev_logical = self._extra_logical_len[r_slot][l_idx]
                if prev_logical > new_len:
                    self._extra_logical_len[r_slot][l_idx] = new_len
                k = self._extra_k[r_slot][l_idx]
                v = self._extra_v[r_slot][l_idx]
                if k is None or v is None:
                    if new_len == 0:
                        self._extra_start[r_slot][l_idx] = 0
                    continue
                if new_len == 0:
                    self._extra_k[r_slot][l_idx] = None
                    self._extra_v[r_slot][l_idx] = None
                    self._extra_start[r_slot][l_idx] = 0
                    continue
                start_pos = self._extra_start[r_slot][l_idx]
                keep = new_len - start_pos
                if keep <= 0:
                    self._extra_k[r_slot][l_idx] = None
                    self._extra_v[r_slot][l_idx] = None
                    self._extra_start[r_slot][l_idx] = new_len
                elif k.shape[2] > keep:
                    self._extra_k[r_slot][l_idx] = k[:, :, :keep, :].contiguous()
                    self._extra_v[r_slot][l_idx] = v[:, :, :keep, :].contiguous()

    def memory_bytes(self) -> int:
        """Exact byte footprint of all resident K/V tensors across all layer groups."""
        total = 0
        for group in (
            self._open_k,
            self._open_v,
            self._pass0_k,
            self._pass0_v,
            self._close_k,
            self._close_v,
        ):
            for t in group:
                if t is not None:
                    total += t.numel() * t.element_size()
        for r_group in (self._extra_k, self._extra_v):
            for layer_list in r_group:
                for t in layer_list:
                    if t is not None:
                        total += t.numel() * t.element_size()
        return total

    def breakdown_bytes(self) -> dict[str, int]:
        """Per-group byte breakdown (open, loop_pass0, loop_extra, close)."""

        def _sum_list(lst: list[torch.Tensor | None]) -> int:
            return sum(t.numel() * t.element_size() for t in lst if t is not None)

        open_b = _sum_list(self._open_k) + _sum_list(self._open_v)
        pass0_b = _sum_list(self._pass0_k) + _sum_list(self._pass0_v)
        extra_b = sum(
            _sum_list(rk) + _sum_list(rv)
            for rk, rv in zip(self._extra_k, self._extra_v, strict=True)
        )
        close_b = _sum_list(self._close_k) + _sum_list(self._close_v)
        return {
            "open_bytes": open_b,
            "loop_pass0_bytes": pass0_b,
            "loop_extra_bytes": extra_b,
            "close_bytes": close_b,
            "total_bytes": open_b + pass0_b + extra_b + close_b,
        }


class LoopGQABlock(nn.Module):
    """Causal GQA + SwiGLU block supporting cross-loop hybrid KV attention and gated updates."""

    def __init__(self, config: LoopTransformerConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.resolved_num_kv_heads
        self.head_dim = config.resolved_head_dim
        self.gqa_group = config.gqa_group_size
        hidden = config.hidden_dim
        ffn_dim = config.resolved_ffn_dim

        self.attn_norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bias=False)

        self.ffn_norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.gate_proj = nn.Linear(hidden, ffn_dim, bias=False)
        self.up_proj = nn.Linear(hidden, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, hidden, bias=False)

    def _expand_kv(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.gqa_group > 1:
            return (
                k.repeat_interleave(self.gqa_group, dim=1),
                v.repeat_interleave(self.gqa_group, dim=1),
            )
        return k, v

    def _standard_attn(
        self,
        q: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        *,
        past_len: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        seq_len = int(q.shape[2])
        k_attn, v_attn = self._expand_kv(k_full, v_full)
        total_k_len = int(k_attn.shape[2])
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k_attn.float().transpose(-2, -1)) * scale

        if seq_len > 1 or total_k_len > past_len + seq_len:
            q_pos = torch.arange(past_len, past_len + seq_len, device=q.device)[:, None]
            k_pos = torch.arange(total_k_len, device=q.device)[None, :]
            scores = scores.masked_fill(~(k_pos <= q_pos)[None, None, :, :], float("-inf"))

        probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_attn.float()).to(out_dtype)
        bsz = int(q.shape[0])
        return attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)

    def _hybrid_window_attn(
        self,
        q: torch.Tensor,
        k_global: torch.Tensor,
        v_global: torch.Tensor,
        k_local: torch.Tensor,
        v_local: torch.Tensor,
        *,
        past_len: int,
        local_start_pos: int,
        window_size: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Exact GLM-5.4 hybrid attention: pass-0 global KV for j <= q-W, pass-r KV for j > q-W."""
        bsz, _, seq_len, _ = q.shape
        device = q.device
        scale = 1.0 / math.sqrt(self.head_dim)

        kg_exp, vg_exp = self._expand_kv(k_global, v_global)
        kl_exp, vl_exp = self._expand_kv(k_local, v_local)

        q_pos = torch.arange(past_len, past_len + seq_len, device=device)[:, None]
        g_len = int(kg_exp.shape[2])
        l_len = int(kl_exp.shape[2])

        g_pos = torch.arange(g_len, device=device)[None, :]
        l_pos = torch.arange(local_start_pos, local_start_pos + l_len, device=device)[None, :]

        # Strictly disjoint partition of [0 .. q_pos]:
        #   global mask: 0 <= j <= q_pos - W
        #   local mask : max(0, q_pos - W + 1) <= j <= q_pos
        global_mask = g_pos <= (q_pos - window_size)
        local_mask = (l_pos <= q_pos) & (l_pos > (q_pos - window_size))

        scores_g = torch.matmul(q.float(), kg_exp.float().transpose(-2, -1)) * scale
        scores_g = scores_g.masked_fill(~global_mask[None, None, :, :], float("-inf"))

        scores_l = torch.matmul(q.float(), kl_exp.float().transpose(-2, -1)) * scale
        scores_l = scores_l.masked_fill(~local_mask[None, None, :, :], float("-inf"))

        scores_all = torch.cat((scores_g, scores_l), dim=-1)
        probs_all = F.softmax(scores_all, dim=-1)
        probs_g = probs_all[..., :g_len]
        probs_l = probs_all[..., g_len:]

        attn_out = (
            torch.matmul(probs_g, vg_exp.float()) + torch.matmul(probs_l, vl_exp.float())
        ).to(out_dtype)
        return attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)

    def forward_delta(
        self,
        hidden_states: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_len: int,
        kv_source: Literal["standard", "cross_loop_share", "hybrid_window"] = "standard",
        k_cached_full: torch.Tensor | None = None,
        v_cached_full: torch.Tensor | None = None,
        k_local: torch.Tensor | None = None,
        v_local: torch.Tensor | None = None,
        local_start_pos: int = 0,
        window_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute block update ``delta = block(h) - h`` and newly projected ``(k, v)``."""
        bsz, seq_len, _ = hidden_states.shape
        normed = self.attn_norm(hidden_states)

        q = self.q_proj(normed).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        pos_cos = cos[past_len : past_len + seq_len]
        pos_sin = sin[past_len : past_len + seq_len]
        q = _apply_rope(q, pos_cos, pos_sin)

        if kv_source == "cross_loop_share":
            # Pass r >= 1 reuses pass-0 K/V directly without projecting fresh K/V.
            assert k_cached_full is not None and v_cached_full is not None
            k_new = k_cached_full.new_empty((bsz, self.num_kv_heads, 0, self.head_dim))
            v_new = v_cached_full.new_empty((bsz, self.num_kv_heads, 0, self.head_dim))
            attn_flat = self._standard_attn(
                q, k_cached_full, v_cached_full, past_len=past_len, out_dtype=hidden_states.dtype
            )
        else:
            k_new = (
                self.k_proj(normed)
                .view(bsz, seq_len, self.num_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v_new = (
                self.v_proj(normed)
                .view(bsz, seq_len, self.num_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            k_new = _apply_rope(k_new, pos_cos, pos_sin)

            if kv_source == "standard":
                if k_cached_full is not None and v_cached_full is not None:
                    k_full = torch.cat((k_cached_full, k_new), dim=2)
                    v_full = torch.cat((v_cached_full, v_new), dim=2)
                else:
                    k_full, v_full = k_new, v_new
                attn_flat = self._standard_attn(
                    q, k_full, v_full, past_len=past_len, out_dtype=hidden_states.dtype
                )
            else:
                # hybrid_window: k_cached_full is pass-0 global KV; k_local is previous retained pass-r KV
                assert k_cached_full is not None and v_cached_full is not None
                if k_local is not None and v_local is not None:
                    k_loc_full = torch.cat((k_local, k_new), dim=2)
                    v_loc_full = torch.cat((v_local, v_new), dim=2)
                else:
                    k_loc_full, v_loc_full = k_new, v_new
                attn_flat = self._hybrid_window_attn(
                    q,
                    k_cached_full,
                    v_cached_full,
                    k_loc_full,
                    v_loc_full,
                    past_len=past_len,
                    local_start_pos=local_start_pos,
                    window_size=window_size,
                    out_dtype=hidden_states.dtype,
                )

        h_mid = hidden_states + self.o_proj(attn_flat)
        ffn_in = self.ffn_norm(h_mid)
        ffn_out = self.down_proj(F.silu(self.gate_proj(ffn_in)) * self.up_proj(ffn_in))
        delta = (h_mid + ffn_out) - hidden_states
        return delta, k_new, v_new


class ProgressiveLoopGate(nn.Module):
    """Per-token sigmoid gate controlling progressive residual writes per loop pass."""

    def __init__(self, hidden_dim: int, init_bias: float = -0.4, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_dim, eps=eps)
        self.proj = nn.Linear(hidden_dim, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, init_bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.proj(self.norm(hidden_states)))


class LoopTransformerCausalLM(nn.Module):
    """GLM-5.4-style Loop Transformer with Gated Progressive Updates & Hybrid Loop KV."""

    def __init__(self, config: LoopTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.open_layers = nn.ModuleList(
            [LoopGQABlock(config) for _ in range(config.num_open_layers)]
        )
        self.loop_layers = nn.ModuleList(
            [LoopGQABlock(config) for _ in range(config.num_loop_layers)]
        )
        self.close_layers = nn.ModuleList(
            [LoopGQABlock(config) for _ in range(config.num_close_layers)]
        )

        # Independent per-iteration, per-layer progressive gates (when enabled).
        self.loop_gates: nn.ModuleList | None
        if config.use_progressive_gates:
            biases = config.resolved_gate_init_biases
            self.loop_gates = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            ProgressiveLoopGate(
                                config.hidden_dim,
                                init_bias=biases[r],
                                eps=config.rms_norm_eps,
                            )
                            for _ in range(config.num_loop_layers)
                        ]
                    )
                    for r in range(config.num_loops)
                ]
            )
        else:
            self.loop_gates = None

        self.final_norm = RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        cos, sin = _build_rope_cache(
            config.max_seq_len,
            config.resolved_head_dim,
            config.rope_theta,
            device=torch.device("cpu"),
        )
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        for module in self.modules():
            if isinstance(module, ProgressiveLoopGate):
                continue
            if isinstance(module, nn.Linear):
                if module is self.lm_head and self.config.tie_embeddings:
                    continue
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

        # Re-apply progressive gate zero-weight / bias initialization after general init.
        if self.loop_gates is not None:
            biases = self.config.resolved_gate_init_biases
            for r, layer_gates in enumerate(self.loop_gates):
                for gate in layer_gates:
                    assert isinstance(gate, ProgressiveLoopGate)
                    nn.init.zeros_(gate.proj.weight)
                    nn.init.constant_(gate.proj.bias, biases[r])

    def _rope_tables(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self._rope_cos
        sin = self._rope_sin
        assert isinstance(cos, torch.Tensor) and isinstance(sin, torch.Tensor)
        if cos.device != device:
            cos = cos.to(device=device)
            sin = sin.to(device=device)
        return cos, sin

    def _run_open_and_pass0(
        self,
        input_ids: torch.Tensor,
        *,
        kv_cache: LoopKVCache | None = None,
        return_loop_kv_pass0: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run embedding -> opening layers -> loop pass 0 (shared by draft & target)."""
        cos, sin = self._rope_tables(input_ids.device)
        h = self.embed_tokens(input_ids)

        for idx, block in enumerate(self.open_layers):
            assert isinstance(block, LoopGQABlock)
            past_len = 0 if kv_cache is None else kv_cache.open_seq_len(idx)
            k_prev = None if kv_cache is None else kv_cache._open_k[idx]
            v_prev = None if kv_cache is None else kv_cache._open_v[idx]
            delta, k_new, v_new = block.forward_delta(
                h,
                cos=cos,
                sin=sin,
                past_len=past_len,
                kv_source="standard",
                k_cached_full=k_prev,
                v_cached_full=v_prev,
            )
            if kv_cache is not None:
                kv_cache.append_open(idx, k_new, v_new)
            h = h + delta

        pass0_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.loop_layers):
            assert isinstance(block, LoopGQABlock)
            past_len = 0 if kv_cache is None else kv_cache.pass0_seq_len(idx)
            k_prev = None if kv_cache is None else kv_cache._pass0_k[idx]
            v_prev = None if kv_cache is None else kv_cache._pass0_v[idx]
            delta, k_new, v_new = block.forward_delta(
                h,
                cos=cos,
                sin=sin,
                past_len=past_len,
                kv_source="standard",
                k_cached_full=k_prev,
                v_cached_full=v_prev,
            )
            if kv_cache is not None:
                k_full, v_full = kv_cache.append_loop_pass0(idx, k_new, v_new)
            else:
                k_full, v_full = k_new, v_new
            if return_loop_kv_pass0:
                pass0_kvs.append((k_full, v_full))
            if self.loop_gates is not None:
                gate = self.loop_gates[0][idx](h)
                h = h + gate * delta
            else:
                h = h + delta

        return h, pass0_kvs

    def _run_remaining_loops(
        self,
        h_after_pass0: torch.Tensor,
        *,
        num_loops: int,
        kv_cache: LoopKVCache | None = None,
        pass0_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_iteration_norms: bool = False,
    ) -> tuple[torch.Tensor, list[float]]:
        """Execute loop passes ``r = 1 .. num_loops - 1``."""
        cos, sin = self._rope_tables(h_after_pass0.device)
        h = h_after_pass0
        iter_norms: list[float] = []
        if return_iteration_norms:
            iter_norms.append(float(h.float().norm(dim=-1).mean().item()))

        mode = self.config.kv_cache_mode
        window = self.config.loop_sliding_window

        for r in range(1, num_loops):
            for idx, block in enumerate(self.loop_layers):
                assert isinstance(block, LoopGQABlock)
                if kv_cache is not None:
                    past_len = kv_cache.extra_seq_len(r, idx)
                    seq_len = int(h.shape[1])
                    k_p0, v_p0 = kv_cache.get_loop_pass0(idx)
                    # Restrict pass-0 KV view to the logical horizon of this verification/decode step
                    k_p0_view = k_p0[:, :, : past_len + seq_len, :]
                    v_p0_view = v_p0[:, :, : past_len + seq_len, :]

                    if mode == "cross_loop_share":
                        delta, k_new, v_new = block.forward_delta(
                            h,
                            cos=cos,
                            sin=sin,
                            past_len=past_len,
                            kv_source="cross_loop_share",
                            k_cached_full=k_p0_view,
                            v_cached_full=v_p0_view,
                        )
                        kv_cache.append_loop_extra(r, idx, k_new, v_new, seq_len=seq_len)
                    elif mode == "separate":
                        k_prev = kv_cache._extra_k[r - 1][idx]
                        v_prev = kv_cache._extra_v[r - 1][idx]
                        delta, k_new, v_new = block.forward_delta(
                            h,
                            cos=cos,
                            sin=sin,
                            past_len=past_len,
                            kv_source="standard",
                            k_cached_full=k_prev,
                            v_cached_full=v_prev,
                        )
                        kv_cache.append_loop_extra(r, idx, k_new, v_new)
                    else:
                        # hybrid_window
                        k_loc_prev = kv_cache._extra_k[r - 1][idx]
                        v_loc_prev = kv_cache._extra_v[r - 1][idx]
                        loc_start = kv_cache._extra_start[r - 1][idx]
                        delta, k_new, v_new = block.forward_delta(
                            h,
                            cos=cos,
                            sin=sin,
                            past_len=past_len,
                            kv_source="hybrid_window",
                            k_cached_full=k_p0_view,
                            v_cached_full=v_p0_view,
                            k_local=k_loc_prev,
                            v_local=v_loc_prev,
                            local_start_pos=loc_start,
                            window_size=window,
                        )
                        kv_cache.append_loop_extra(r, idx, k_new, v_new)
                else:
                    # Stateless full-sequence forward (training / no KV cache)
                    assert pass0_kvs is not None
                    k_p0, v_p0 = pass0_kvs[idx]
                    if mode == "cross_loop_share":
                        delta, _, _ = block.forward_delta(
                            h,
                            cos=cos,
                            sin=sin,
                            past_len=0,
                            kv_source="cross_loop_share",
                            k_cached_full=k_p0,
                            v_cached_full=v_p0,
                        )
                    elif mode == "separate":
                        delta, _, _ = block.forward_delta(
                            h,
                            cos=cos,
                            sin=sin,
                            past_len=0,
                            kv_source="standard",
                        )
                    else:
                        delta, _, _ = block.forward_delta(
                            h,
                            cos=cos,
                            sin=sin,
                            past_len=0,
                            kv_source="hybrid_window",
                            k_cached_full=k_p0,
                            v_cached_full=v_p0,
                            k_local=None,
                            v_local=None,
                            local_start_pos=0,
                            window_size=window,
                        )

                if self.loop_gates is not None:
                    gate = self.loop_gates[r][idx](h)
                    h = h + gate * delta
                else:
                    h = h + delta

            if return_iteration_norms:
                iter_norms.append(float(h.float().norm(dim=-1).mean().item()))

        return h, iter_norms

    def _run_close_layers(
        self,
        h: torch.Tensor,
        *,
        kv_cache: LoopKVCache | None = None,
        override_close_kv: tuple[list[torch.Tensor | None], list[torch.Tensor | None]]
        | None = None,
    ) -> torch.Tensor:
        """Execute closing transformer layers + final RMSNorm + LM head."""
        cos, sin = self._rope_tables(h.device)
        for idx, block in enumerate(self.close_layers):
            assert isinstance(block, LoopGQABlock)
            if override_close_kv is not None:
                ks, vs = override_close_kv
                k_prev, v_prev = ks[idx], vs[idx]
                past_len = 0 if k_prev is None else int(k_prev.shape[2])
            elif kv_cache is not None:
                past_len = kv_cache.close_seq_len(idx)
                k_prev = kv_cache._close_k[idx]
                v_prev = kv_cache._close_v[idx]
            else:
                past_len = 0
                k_prev, v_prev = None, None

            delta, k_new, v_new = block.forward_delta(
                h,
                cos=cos,
                sin=sin,
                past_len=past_len,
                kv_source="standard",
                k_cached_full=k_prev,
                v_cached_full=v_prev,
            )
            if override_close_kv is not None:
                ks, vs = override_close_kv
                if k_prev is None or v_prev is None:
                    ks[idx], vs[idx] = k_new, v_new
                else:
                    ks[idx] = torch.cat((k_prev, k_new), dim=2)
                    vs[idx] = torch.cat((v_prev, v_new), dim=2)
            elif kv_cache is not None:
                kv_cache.append_close(idx, k_new, v_new)
            h = h + delta

        return self.lm_head(self.final_norm(h))

    def project_hidden(self, h: torch.Tensor) -> torch.Tensor:
        """Project intermediate hidden states through final norm & LM head."""
        return self.lm_head(self.final_norm(h))

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        kv_cache: LoopKVCache | None = None,
        num_loops_override: int | None = None,
        return_iteration_norms: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[float]]:
        """Full Loop Transformer forward pass (prefill or incremental decode)."""
        loops = self.config.num_loops if num_loops_override is None else num_loops_override
        if not (1 <= loops <= self.config.num_loops):
            raise ValueError(
                f"num_loops_override must lie in [1, {self.config.num_loops}], got {loops}"
            )
        h_p0, pass0_kvs = self._run_open_and_pass0(
            input_ids,
            kv_cache=kv_cache,
            return_loop_kv_pass0=(kv_cache is None and loops > 1),
        )
        h_looped, norms = self._run_remaining_loops(
            h_p0,
            num_loops=loops,
            kv_cache=kv_cache,
            pass0_kvs=pass0_kvs if kv_cache is None else None,
            return_iteration_norms=return_iteration_norms,
        )
        logits = self._run_close_layers(h_looped, kv_cache=kv_cache)
        if return_iteration_norms:
            return logits, norms
        return logits

    def forward_draft_one_loop_step(
        self,
        input_ids: torch.Tensor,
        *,
        kv_cache: LoopKVCache,
        draft_mode: LoopDraftMode = "one_loop_full",
        draft_close_kv: tuple[list[torch.Tensor | None], list[torch.Tensor | None]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run shared opening + pass-0 layers (updating authoritative cache) and emit draft logits.

        Returns ``(draft_logits, h_after_pass0)`` so verification reuses ``h_after_pass0``
        without recomputing opening or pass-0 layers.
        """
        h_p0, _ = self._run_open_and_pass0(input_ids, kv_cache=kv_cache, return_loop_kv_pass0=False)
        if draft_mode == "post_loop1_exit":
            logits = self.project_hidden(h_p0)
        else:
            logits = self._run_close_layers(h_p0, override_close_kv=draft_close_kv)
        return logits, h_p0

    def forward_verify_from_pass0(
        self,
        h_after_pass0: torch.Tensor,
        *,
        kv_cache: LoopKVCache,
    ) -> torch.Tensor:
        """Parallel target verification running ONLY passes ``2..R`` + closing layers."""
        h_looped, _ = self._run_remaining_loops(
            h_after_pass0,
            num_loops=self.config.num_loops,
            kv_cache=kv_cache,
            pass0_kvs=None,
            return_iteration_norms=False,
        )
        return self._run_close_layers(h_looped, kv_cache=kv_cache)

    def compute_loop_distillation_loss(
        self,
        input_ids: torch.Tensor,
        *,
        one_loop_weight: float = 0.5,
        kl_weight: float = 0.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Joint full-loop LM loss + 1-loop self-distillation KL alignment loss."""
        targets = input_ids[:, 1:].contiguous()
        inp = input_ids[:, :-1].contiguous()
        h_p0, pass0_kvs = self._run_open_and_pass0(
            inp, kv_cache=None, return_loop_kv_pass0=(self.config.num_loops > 1)
        )
        h_full, _ = self._run_remaining_loops(
            h_p0, num_loops=self.config.num_loops, kv_cache=None, pass0_kvs=pass0_kvs
        )
        full_logits = self._run_close_layers(h_full, kv_cache=None)
        one_loop_logits = self._run_close_layers(h_p0, kv_cache=None)

        full_ce = F.cross_entropy(
            full_logits.reshape(-1, full_logits.shape[-1]), targets.reshape(-1)
        )
        one_ce = F.cross_entropy(
            one_loop_logits.reshape(-1, one_loop_logits.shape[-1]), targets.reshape(-1)
        )
        with torch.no_grad():
            p_target = F.softmax(full_logits.float(), dim=-1)
        log_q_draft = F.log_softmax(one_loop_logits.float(), dim=-1)
        kl = F.kl_div(log_q_draft, p_target, reduction="batchmean")

        total = full_ce + one_loop_weight * one_ce + kl_weight * kl
        metrics = {
            "total_loss": float(total.item()),
            "full_ce": float(full_ce.item()),
            "one_loop_ce": float(one_ce.item()),
            "one_loop_kl": float(kl.item()),
        }
        return total, metrics


def _normalize_prompt(prompt_ids: torch.Tensor) -> torch.Tensor:
    if prompt_ids.ndim == 1:
        prompt = prompt_ids.unsqueeze(0)
    elif prompt_ids.ndim == 2 and prompt_ids.shape[0] == 1:
        prompt = prompt_ids
    else:
        raise ValueError(
            f"Expected single prompt with shape [L] or [1, L], got {tuple(prompt_ids.shape)}"
        )
    if prompt.shape[1] < 1:
        raise ValueError("prompt_ids must contain at least 1 token")
    return prompt.to(dtype=torch.long)


class LoopSelfSpeculativeDecoder:
    """Lossless 1-Loop Draft -> R-Loop Exact Verify Decoder for Loop Transformers.

    Reuses both opening-layer and pass-1 KV caches and pass-1 hidden states across
    drafting and parallel verification, enforcing 100% greedy exact match and exact
    target-distribution invariance via lossless rejection sampling.
    """

    def __init__(
        self,
        model: LoopTransformerCausalLM,
        *,
        draft_mode: LoopDraftMode = "one_loop_full",
    ) -> None:
        if draft_mode not in ("one_loop_full", "post_loop1_exit"):
            raise ValueError(
                f"draft_mode must be 'one_loop_full' or 'post_loop1_exit', got {draft_mode!r}"
            )
        self.model = model
        self.draft_mode: LoopDraftMode = draft_mode

    @torch.inference_mode()
    def generate_vanilla(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> SpeculativeGenerationResult:
        """Exact KV-cached R-loop autoregressive decoding baseline."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        prompt = _normalize_prompt(prompt_ids)
        prompt_len = int(prompt.shape[1])
        eff_layers = self.model.config.effective_layers

        if max_new_tokens == 0:
            empty = prompt.new_empty((1, 0))
            return SpeculativeGenerationResult(
                token_ids=prompt,
                generated_ids=empty,
                stats=SpeculativeStats(
                    prompt_tokens=prompt_len,
                    generated_tokens=0,
                    total_drafted=0,
                    total_accepted_draft=0,
                    verification_rounds=0,
                    draft_layer_evals=0,
                    verify_layer_evals=0,
                    vanilla_equivalent_layer_evals=0,
                ),
            )

        kv_cache = LoopKVCache(self.model.config, rollback_slack=0)
        if prompt_len > 1:
            self.model.forward(prompt[:, :-1], kv_cache=kv_cache)

        cur_token = prompt[:, -1:]
        generated: list[torch.Tensor] = []
        greedy = temperature == 0.0

        for _ in range(max_new_tokens):
            logits = self.model.forward(cur_token, kv_cache=kv_cache)
            assert isinstance(logits, torch.Tensor)
            probs = logits_to_probs(
                logits[0, -1], temperature=temperature, top_k=top_k, top_p=top_p
            )
            next_tok = sample_from_probs(probs, greedy=greedy, generator=generator)
            generated.append(next_tok)
            cur_token = next_tok.view(1, 1)
            if eos_token_id is not None and int(next_tok.item()) == eos_token_id:
                break

        gen_tensor = torch.stack(generated, dim=0).unsqueeze(0).to(dtype=torch.long)
        full_tokens = torch.cat((prompt, gen_tensor), dim=1)
        gen_count = int(gen_tensor.shape[1])
        layer_evals = gen_count * eff_layers
        stats = SpeculativeStats(
            prompt_tokens=prompt_len,
            generated_tokens=gen_count,
            total_drafted=0,
            total_accepted_draft=0,
            verification_rounds=gen_count,
            draft_layer_evals=0,
            verify_layer_evals=layer_evals,
            vanilla_equivalent_layer_evals=layer_evals,
        )
        return SpeculativeGenerationResult(
            token_ids=full_tokens, generated_ids=gen_tensor, stats=stats
        )

    @torch.inference_mode()
    def generate_speculative(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        config: SpeculativeDecodeConfig | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> SpeculativeGenerationResult:
        """Exact lossless 1-Loop Draft -> R-Loop Parallel Verification decoding."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        cfg = SpeculativeDecodeConfig() if config is None else config
        prompt = _normalize_prompt(prompt_ids)
        prompt_len = int(prompt.shape[1])
        model_cfg = self.model.config
        eff_layers = model_cfg.effective_layers

        if max_new_tokens == 0:
            empty = prompt.new_empty((1, 0))
            return SpeculativeGenerationResult(
                token_ids=prompt,
                generated_ids=empty,
                stats=SpeculativeStats(
                    prompt_tokens=prompt_len,
                    generated_tokens=0,
                    total_drafted=0,
                    total_accepted_draft=0,
                    verification_rounds=0,
                    draft_layer_evals=0,
                    verify_layer_evals=0,
                    vanilla_equivalent_layer_evals=0,
                ),
            )

        if model_cfg.num_loops == 1:
            return self.generate_vanilla(
                prompt,
                max_new_tokens,
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
                eos_token_id=cfg.eos_token_id,
                generator=generator,
            )

        max_gamma = cfg.max_gamma if cfg.adaptive_gamma else cfg.gamma
        kv_cache = LoopKVCache(model_cfg, rollback_slack=max_gamma + 2)
        if prompt_len > 1:
            self.model.forward(prompt[:, :-1], kv_cache=kv_cache)

        cur_token = prompt[:, -1:]
        prefix_len = prompt_len
        generated: list[torch.Tensor] = []
        greedy = cfg.temperature == 0.0
        cur_gamma = cfg.gamma

        total_drafted = 0
        total_accepted_draft = 0
        verification_rounds = 0
        draft_layer_evals = 0
        verify_layer_evals = 0
        accepted_per_round: list[int] = []

        # Layer counts for sequential layer-step telemetry:
        # Draft executes open + pass0 (+ close in one_loop_full);
        # Parallel verify executes ONLY extra loop passes + close in one shot.
        shared_layers = model_cfg.num_open_layers + model_cfg.num_loop_layers
        draft_step_layers = (
            shared_layers + model_cfg.num_close_layers
            if self.draft_mode == "one_loop_full"
            else shared_layers
        )
        verify_step_layers = model_cfg.extra_loop_layers + model_cfg.num_close_layers

        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            k_steps = min(cur_gamma, remaining)

            draft_close_kv = (
                kv_cache.clone_close_caches() if self.draft_mode == "one_loop_full" else None
            )

            draft_tokens: list[torch.Tensor] = []
            draft_probs_list: list[torch.Tensor] = []
            h_pass0_list: list[torch.Tensor] = []

            step_tok = cur_token
            for _ in range(k_steps):
                d_logits, h_p0 = self.model.forward_draft_one_loop_step(
                    step_tok,
                    kv_cache=kv_cache,
                    draft_mode=self.draft_mode,
                    draft_close_kv=draft_close_kv,
                )
                draft_layer_evals += draft_step_layers
                h_pass0_list.append(h_p0)
                q_probs = logits_to_probs(
                    d_logits[0, -1],
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                )
                d_tok = sample_from_probs(q_probs, greedy=greedy, generator=generator)
                draft_tokens.append(d_tok)
                draft_probs_list.append(q_probs)
                step_tok = d_tok.view(1, 1)

                if cfg.eos_token_id is not None and int(d_tok.item()) == cfg.eos_token_id:
                    break
                if (
                    cfg.early_exit_confidence_threshold is not None
                    and float(q_probs.max().item()) < cfg.early_exit_confidence_threshold
                ):
                    break

            actual_k = len(draft_tokens)
            # Advance open + pass0 on the final drafted token so parallel verify gets bonus logits
            h_bonus, _ = self.model._run_open_and_pass0(
                step_tok, kv_cache=kv_cache, return_loop_kv_pass0=False
            )
            draft_layer_evals += shared_layers
            h_pass0_list.append(h_bonus)

            h_verify = torch.cat(h_pass0_list, dim=1)  # [1, actual_k + 1, D]
            target_logits = self.model.forward_verify_from_pass0(h_verify, kv_cache=kv_cache)
            verify_layer_evals += verify_step_layers
            verification_rounds += 1

            target_probs = logits_to_probs(
                target_logits[0],
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
            )
            draft_tok_tensor = torch.stack(draft_tokens, dim=0)
            draft_prob_tensor = torch.stack(draft_probs_list, dim=0)

            outcome = verify_draft_tokens(
                draft_tok_tensor,
                draft_prob_tensor,
                target_probs,
                greedy=greedy,
                generator=generator,
            )

            emitted = outcome.accepted_tokens[:remaining]
            emit_count = int(emitted.shape[0])

            eos_hit = False
            if cfg.eos_token_id is not None:
                for pos in range(emit_count):
                    if int(emitted[pos].item()) == cfg.eos_token_id:
                        emitted = emitted[: pos + 1]
                        emit_count = pos + 1
                        eos_hit = True
                        break

            for pos in range(emit_count):
                generated.append(emitted[pos])

            total_drafted += actual_k
            total_accepted_draft += outcome.num_accepted_draft
            accepted_per_round.append(outcome.num_accepted_draft)

            # Invariant: cache holds exact target KV for positions [0 .. prefix_len + emit_count - 2];
            # cur_token holds the last emitted token at position (prefix_len + emit_count - 1).
            kv_cache.crop(prefix_len + emit_count - 1)
            prefix_len += emit_count
            cur_token = emitted[-1].view(1, 1)

            if cfg.adaptive_gamma:
                if outcome.all_accepted:
                    cur_gamma = min(cfg.max_gamma, cur_gamma + 1)
                elif outcome.num_accepted_draft == 0:
                    cur_gamma = max(cfg.min_gamma, cur_gamma - 1)

            if eos_hit:
                break

        gen_tensor = torch.stack(generated, dim=0).unsqueeze(0).to(dtype=torch.long)
        full_tokens = torch.cat((prompt, gen_tensor), dim=1)
        gen_count = int(gen_tensor.shape[1])
        stats = SpeculativeStats(
            prompt_tokens=prompt_len,
            generated_tokens=gen_count,
            total_drafted=total_drafted,
            total_accepted_draft=total_accepted_draft,
            verification_rounds=verification_rounds,
            draft_layer_evals=draft_layer_evals,
            verify_layer_evals=verify_layer_evals,
            vanilla_equivalent_layer_evals=gen_count * eff_layers,
            accepted_per_round=tuple(accepted_per_round),
        )
        return SpeculativeGenerationResult(
            token_ids=full_tokens, generated_ids=gen_tensor, stats=stats
        )


def analyze_glm54_scale_profile(
    context_lengths: tuple[int, ...] = (4096, 32768, 131072, 1_048_576),
    *,
    sliding_window: int = 4096,
    mla_latent_dim: int = 576,
    dtype_bytes: int = 2,
    physical_layers: int = 78,
    loop_layers: int = 28,
    num_loops: int = 2,
) -> list[dict[str, Any]]:
    """Analytical KV cache memory profile at GLM-5.4 topology (78 phys -> 106 eff, MLA latent KV).

    Compares single-sequence MLA KV cache footprint across context lengths up to 1M tokens for:
    - ``unlooped_78L`` / ``cross_loop_share`` (78 layers of compressed latent KV)
    - ``hybrid_window`` (78 full layers + 28 looped layers bounded by ``sliding_window``)
    - ``separate_106L`` (full independent KV for all 106 effective layers)
    """
    eff_layers = physical_layers + (num_loops - 1) * loop_layers
    extra_layers = (num_loops - 1) * loop_layers
    bytes_per_tok_layer = mla_latent_dim * dtype_bytes

    rows: list[dict[str, Any]] = []
    for ctx in context_lengths:
        base_78_mib = (physical_layers * ctx * bytes_per_tok_layer) / (1024**2)
        sep_106_mib = (eff_layers * ctx * bytes_per_tok_layer) / (1024**2)
        hyb_mib = (
            (physical_layers * ctx + extra_layers * min(ctx, sliding_window)) * bytes_per_tok_layer
        ) / (1024**2)
        extra_sep_pct = ((sep_106_mib - base_78_mib) / base_78_mib) * 100.0
        extra_hyb_pct = ((hyb_mib - base_78_mib) / base_78_mib) * 100.0
        savings_vs_sep_pct = ((sep_106_mib - hyb_mib) / sep_106_mib) * 100.0
        rows.append(
            {
                "context_length": ctx,
                "sliding_window": sliding_window,
                "cross_loop_share_mib": round(base_78_mib, 3),
                "hybrid_window_mib": round(hyb_mib, 3),
                "separate_106l_mib": round(sep_106_mib, 3),
                "separate_overhead_vs_78l_pct": round(extra_sep_pct, 3),
                "hybrid_overhead_vs_78l_pct": round(extra_hyb_pct, 3),
                "hybrid_savings_vs_separate_pct": round(savings_vs_sep_pct, 3),
            }
        )
    return rows
