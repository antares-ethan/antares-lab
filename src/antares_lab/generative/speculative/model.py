"""Layer-Skip Self-Speculative Causal Transformer with Reusable & Rollbackable KV Cache."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from antares_lab.generative.speculative.config import LayerSkipSpecConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama / Qwen / DeepSeek style)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(x.dtype) * self.weight


def _build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary positional embeddings to ``x`` of shape ``[B, H, S, D]``."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos_b = cos[None, None, :, :].to(dtype=x.dtype)
    sin_b = sin[None, None, :, :].to(dtype=x.dtype)
    out_even = x_even * cos_b - x_odd * sin_b
    out_odd = x_even * sin_b + x_odd * cos_b
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class SpeculativeKVCache:
    """Per-layer KV cache with O(1) prefix rollback and independent layer lengths.

    Independent per-layer lengths are critical for LayerSkip early-exit reuse:
    during drafting, layers ``0 .. E-1`` advance from length ``c - 1`` to
    ``c + K`` while layers ``E .. N-1`` remain at ``c - 1``; during parallel
    verification, layers ``E .. N-1`` advance in one shot from ``c - 1`` to
    ``c + K`` using the cached early-exit hidden states, and on rejection all
    layers roll back uniformly via ``crop(new_len)``.
    """

    def __init__(self, num_layers: int) -> None:
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.num_layers = num_layers
        self._keys: list[torch.Tensor | None] = [None] * num_layers
        self._values: list[torch.Tensor | None] = [None] * num_layers

    def layer_seq_len(self, layer_idx: int) -> int:
        k = self._keys[layer_idx]
        return 0 if k is None else int(k.shape[2])

    @property
    def min_seq_len(self) -> int:
        return min(self.layer_seq_len(i) for i in range(self.num_layers))

    @property
    def max_seq_len(self) -> int:
        return max(self.layer_seq_len(i) for i in range(self.num_layers))

    def append(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append ``[B, H_kv, S_new, D]`` to ``layer_idx`` and return full ``(K, V)``."""
        k_prev = self._keys[layer_idx]
        v_prev = self._values[layer_idx]
        if k_prev is None or v_prev is None:
            k_full, v_full = k_new, v_new
        else:
            k_full = torch.cat((k_prev, k_new), dim=2)
            v_full = torch.cat((v_prev, v_new), dim=2)
        self._keys[layer_idx] = k_full
        self._values[layer_idx] = v_full
        return k_full, v_full

    def crop(self, new_len: int) -> None:
        """Roll back all layers to at most ``new_len`` cached positions."""
        if new_len < 0:
            raise ValueError(f"new_len must be >= 0, got {new_len}")
        for i in range(self.num_layers):
            k = self._keys[i]
            v = self._values[i]
            if k is None or v is None:
                continue
            if new_len == 0:
                self._keys[i] = None
                self._values[i] = None
            elif k.shape[2] > new_len:
                self._keys[i] = k[:, :, :new_len, :].contiguous()
                self._values[i] = v[:, :, :new_len, :].contiguous()

    def clone(self) -> SpeculativeKVCache:
        copied = SpeculativeKVCache(self.num_layers)
        for i in range(self.num_layers):
            k = self._keys[i]
            v = self._values[i]
            if k is not None and v is not None:
                copied._keys[i] = k.clone()
                copied._values[i] = v.clone()
        return copied


class CausalGQABlock(nn.Module):
    """Pre-norm Causal GQA + SwiGLU Transformer block supporting incremental KV caching."""

    def __init__(self, config: LayerSkipSpecConfig) -> None:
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: SpeculativeKVCache | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        normed = self.attn_norm(hidden_states)

        q = self.q_proj(normed).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(normed).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(normed).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        past_len = 0 if kv_cache is None else kv_cache.layer_seq_len(layer_idx)
        pos_cos = cos[past_len : past_len + seq_len]
        pos_sin = sin[past_len : past_len + seq_len]
        q = _apply_rope(q, pos_cos, pos_sin)
        k = _apply_rope(k, pos_cos, pos_sin)

        if kv_cache is not None:
            k_full, v_full = kv_cache.append(layer_idx, k, v)
        else:
            k_full, v_full = k, v

        if self.gqa_group > 1:
            k_attn = k_full.repeat_interleave(self.gqa_group, dim=1)
            v_attn = v_full.repeat_interleave(self.gqa_group, dim=1)
        else:
            k_attn = k_full
            v_attn = v_full

        total_k_len = k_attn.shape[2]
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k_attn.float().transpose(-2, -1)) * scale

        if seq_len > 1:
            q_pos = torch.arange(past_len, past_len + seq_len, device=hidden_states.device)[:, None]
            k_pos = torch.arange(total_k_len, device=hidden_states.device)[None, :]
            causal_mask = k_pos <= q_pos
            scores = scores.masked_fill(~causal_mask[None, None, :, :], float("-inf"))

        probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_attn.float()).to(hidden_states.dtype)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        hidden_states = hidden_states + self.o_proj(attn_out)

        ffn_in = self.ffn_norm(hidden_states)
        ffn_out = self.down_proj(F.silu(self.gate_proj(ffn_in)) * self.up_proj(ffn_in))
        return hidden_states + ffn_out


class LayerSkipCausalLM(nn.Module):
    """Self-contained Causal LM supporting LayerSkip early-exit and selective layer-skipping.

    Key properties:
    - Zero separate draft model: shares embeddings, early layers, RMSNorm, and ``lm_head``.
    - ``forward_layers(hidden, start_layer, end_layer, kv_cache)`` cleanly splits execution
      at any ``exit_layer``, enabling full KV-cache and hidden-state reuse during parallel
      speculative verification.
    - ``compute_early_exit_loss(...)`` implements LayerSkip-style joint final-layer CE +
      early-exit CE + KL self-distillation so early layers rapidly align with the full
      model distribution for high speculative acceptance rates.
    """

    def __init__(self, config: LayerSkipSpecConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.layers = nn.ModuleList([CausalGQABlock(config) for _ in range(config.num_layers)])
        self.final_norm = RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = _build_rope_cache(
            config.max_seq_len,
            config.resolved_head_dim,
            config.rope_theta,
            device=torch.device("cpu"),
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        scale = 1.0 / math.sqrt(self.config.hidden_dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=scale)
        residual_scale = scale / math.sqrt(2.0 * self.config.num_layers)
        for layer in self.layers:
            assert isinstance(layer, CausalGQABlock)
            for linear in (
                layer.q_proj,
                layer.k_proj,
                layer.v_proj,
                layer.gate_proj,
                layer.up_proj,
            ):
                nn.init.normal_(linear.weight, mean=0.0, std=scale)
            nn.init.normal_(layer.o_proj.weight, mean=0.0, std=residual_scale)
            nn.init.normal_(layer.down_proj.weight, mean=0.0, std=residual_scale)

    def _ensure_rope_capacity(self, needed_len: int, device: torch.device) -> None:
        cos_buf: torch.Tensor = self.rope_cos  # type: ignore[assignment]
        if needed_len > cos_buf.shape[0] or cos_buf.device != device:
            new_len = max(needed_len, int(cos_buf.shape[0]))
            cos, sin = _build_rope_cache(
                new_len,
                self.config.resolved_head_dim,
                self.config.rope_theta,
                device=device,
            )
            self.rope_cos = cos
            self.rope_sin = sin

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.tok_emb(input_ids)

    def project_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project hidden states (final or early-exit) to vocabulary logits."""
        return self.lm_head(self.final_norm(hidden_states))

    def forward_layer_subset(
        self,
        hidden_states: torch.Tensor,
        layer_indices: tuple[int, ...] | list[int],
        *,
        kv_cache: SpeculativeKVCache | None = None,
    ) -> torch.Tensor:
        """Run an ordered subset of transformer blocks on ``hidden_states``."""
        seq_len = int(hidden_states.shape[1])
        max_past = 0
        if kv_cache is not None and layer_indices:
            max_past = max(kv_cache.layer_seq_len(i) for i in layer_indices)
        self._ensure_rope_capacity(max_past + seq_len, hidden_states.device)
        cos_buf: torch.Tensor = self.rope_cos  # type: ignore[assignment]
        sin_buf: torch.Tensor = self.rope_sin  # type: ignore[assignment]

        h = hidden_states
        for idx in layer_indices:
            h = self.layers[idx](h, cos=cos_buf, sin=sin_buf, kv_cache=kv_cache, layer_idx=idx)
        return h

    def forward_early_exit(
        self,
        input_ids: torch.Tensor,
        *,
        exit_layer: int | None = None,
        kv_cache: SpeculativeKVCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run layers ``0 .. exit_layer - 1`` and return ``(draft_logits, exit_hidden)``."""
        e_layer = self.config.exit_layer if exit_layer is None else exit_layer
        if not (1 <= e_layer <= self.config.num_layers):
            raise ValueError(f"exit_layer must lie in [1, {self.config.num_layers}], got {e_layer}")
        h = self.embed_tokens(input_ids)
        h_exit = self.forward_layer_subset(h, tuple(range(e_layer)), kv_cache=kv_cache)
        return self.project_logits(h_exit), h_exit

    def forward_remaining_layers(
        self,
        exit_hidden: torch.Tensor,
        *,
        exit_layer: int | None = None,
        kv_cache: SpeculativeKVCache | None = None,
    ) -> torch.Tensor:
        """Resume verification from ``exit_hidden`` through layers ``exit_layer .. N - 1``."""
        e_layer = self.config.exit_layer if exit_layer is None else exit_layer
        if not (1 <= e_layer <= self.config.num_layers):
            raise ValueError(f"exit_layer must lie in [1, {self.config.num_layers}], got {e_layer}")
        remaining = tuple(range(e_layer, self.config.num_layers))
        h_final = self.forward_layer_subset(exit_hidden, remaining, kv_cache=kv_cache)
        return self.project_logits(h_final)

    def forward_selective_skip(
        self,
        input_ids: torch.Tensor,
        *,
        active_layers: tuple[int, ...] | None = None,
        kv_cache: SpeculativeKVCache | None = None,
    ) -> torch.Tensor:
        """Run a Draft-&-Verify subset of layers and return draft logits."""
        chosen = self.config.draft_active_layers if active_layers is None else active_layers
        h = self.embed_tokens(input_ids)
        h_out = self.forward_layer_subset(h, chosen, kv_cache=kv_cache)
        return self.project_logits(h_out)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        kv_cache: SpeculativeKVCache | None = None,
        return_early_exit_logits: bool = False,
        exit_layer: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Standard full-model causal forward pass (with optional early-exit tap)."""
        h = self.embed_tokens(input_ids)
        if not return_early_exit_logits:
            h_final = self.forward_layer_subset(
                h, tuple(range(self.config.num_layers)), kv_cache=kv_cache
            )
            return self.project_logits(h_final)

        e_layer = self.config.exit_layer if exit_layer is None else exit_layer
        h_exit = self.forward_layer_subset(h, tuple(range(e_layer)), kv_cache=kv_cache)
        early_logits = self.project_logits(h_exit)
        h_final = self.forward_layer_subset(
            h_exit, tuple(range(e_layer, self.config.num_layers)), kv_cache=kv_cache
        )
        return self.project_logits(h_final), early_logits

    def compute_early_exit_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        exit_layers: tuple[int, ...] | None = None,
        early_ce_weight: float = 0.5,
        kl_distill_weight: float = 0.5,
        distill_temperature: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute LayerSkip-style joint final CE + early-exit CE + KL self-distillation loss.

        Self-distilling early exit logits toward detached final-layer logits aligns
        ``q(x)`` with ``p(x)``, directly increasing lossless speculative acceptance rate
        without requiring any external draft model.
        """
        if distill_temperature <= 0.0:
            raise ValueError(f"distill_temperature must be > 0, got {distill_temperature}")

        chosen_exits = (self.config.exit_layer,) if exit_layers is None else exit_layers
        if not chosen_exits:
            raise ValueError("exit_layers must be non-empty")
        exit_set = set(chosen_exits)
        if any(not (1 <= e < self.config.num_layers) for e in exit_set):
            raise ValueError(
                f"All exit_layers must lie in [1, {self.config.num_layers - 1}], got {chosen_exits}"
            )

        h = self.embed_tokens(input_ids)
        self._ensure_rope_capacity(int(input_ids.shape[1]), input_ids.device)
        cos_buf: torch.Tensor = self.rope_cos  # type: ignore[assignment]
        sin_buf: torch.Tensor = self.rope_sin  # type: ignore[assignment]

        early_logits_map: dict[int, torch.Tensor] = {}
        for idx, layer in enumerate(self.layers):
            h = layer(h, cos=cos_buf, sin=sin_buf, kv_cache=None, layer_idx=idx)
            depth = idx + 1
            if depth in exit_set:
                early_logits_map[depth] = self.project_logits(h)

        final_logits = self.project_logits(h)
        vocab = final_logits.shape[-1]
        final_ce = F.cross_entropy(final_logits.reshape(-1, vocab), targets.reshape(-1))

        teacher_probs = F.softmax(final_logits.detach().float() / distill_temperature, dim=-1)
        early_ce_terms: list[torch.Tensor] = []
        kl_terms: list[torch.Tensor] = []
        for depth in chosen_exits:
            e_logits = early_logits_map[depth]
            early_ce_terms.append(F.cross_entropy(e_logits.reshape(-1, vocab), targets.reshape(-1)))
            student_log_probs = F.log_softmax(e_logits.float() / distill_temperature, dim=-1)
            kl = (
                F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
                / max(1, int(input_ids.shape[1]))
                * (distill_temperature**2)
            )
            kl_terms.append(kl)

        mean_early_ce = torch.stack(early_ce_terms).mean()
        mean_kl = torch.stack(kl_terms).mean()
        total_loss = final_ce + early_ce_weight * mean_early_ce + kl_distill_weight * mean_kl
        metrics = {
            "total_loss": float(total_loss.detach().item()),
            "final_ce": float(final_ce.detach().item()),
            "early_ce": float(mean_early_ce.detach().item()),
            "self_distill_kl": float(mean_kl.detach().item()),
        }
        return total_loss, metrics
