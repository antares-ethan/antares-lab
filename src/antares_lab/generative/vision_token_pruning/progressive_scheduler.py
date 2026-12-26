"""Cross-layer progressive visual token pruning scheduler & VLM prefill stack.

Unifies three complementary multimodal efficiency insights into one composable PyTorch stack:
  1. **Pre-Layer-0 Dynamic Multi-Slice Budgeting**: Optional entropy-aware budget allocation
     (``prune_after_layer == -1``) immediately removes redundant background/duplicate tiles
     before early decoder layers pay quadratic attention cost.
  2. **PyramidDrop / FastV Mid-Layer Progressive Pruning**: Executes scheduled visual token
     reductions across decoder depth using live text-to-vision cross-attention scores extracted
     in ``O(T_suffix * S)`` memory (zero materialized ``S x S`` attention matrix!) blended via
     exponential moving average with prior anchor saliency.
  3. **Information-Horizon Guard + Cumulative ``DivMergePruner`` Mass Conservation**:
     Caps attention-driven pruning depth at ``horizon_ratio * num_layers`` (preventing deep-layer
     saliency vanishing) and carries cumulative ``token_weights`` across consecutive pruning
     stages so proportional attention ``+ log(m_j)`` stays calibrated end-to-end.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from antares_lab.generative.vision_token_pruning.base import (
    BaseVisionTokenPruner,
    PruningOutput,
    TokenBudget,
)
from antares_lab.generative.vision_token_pruning.dynamic_budget import (
    DynamicBudgetConfig,
    EntropyDynamicBudgetAllocator,
    MultiSliceVisionPruner,
    VisualSliceSpec,
)
from antares_lab.generative.vision_token_pruning.strategies import (
    DivMergePruner,
    build_pruner,
)

SchedulePreset = Literal["dense", "single_shot_early", "pyramid_drop", "hybrid_dynamic_pyramid"]
DecayCurve = Literal["geometric", "cosine", "linear"]


@dataclass(frozen=True)
class ProgressiveStageSpec:
    """Single pruning checkpoint inside a multi-layer VLM prefill stack.

    Args:
        prune_after_layer: ``-1`` applies pre-layer-0 visual compression before layer 0;
            ``l in [0, num_layers - 2]`` compresses visual tokens immediately after layer ``l``.
        target_keep_ratio: Cumulative fraction of *original* visual tokens retained after
            this stage, in ``(0.0, 1.0]``.
        strategy_name: Registered pruner strategy name (defaults to ``"div_merge"``).
        use_text_to_vision_attention: When ``True`` and ``prune_after_layer >= 0``, guides
            the pruner with live text-to-vision cross-attention scores from layer ``l``.
        attention_ema_beta: Blend weight in ``(0.0, 1.0]`` for live attention vs carried
            saliency from earlier stages (``1.0`` uses pure live attention).
        use_dynamic_slice_budget: When ``True`` and multi-slice specs are supplied, re-allocates
            the stage budget dynamically across slices using ``EntropyDynamicBudgetAllocator``.
    """

    prune_after_layer: int
    target_keep_ratio: float
    strategy_name: str = "div_merge"
    use_text_to_vision_attention: bool = True
    attention_ema_beta: float = 0.70
    use_dynamic_slice_budget: bool = True

    def __post_init__(self) -> None:
        if self.prune_after_layer < -1:
            raise ValueError(f"prune_after_layer must be >= -1, got {self.prune_after_layer}.")
        if not (0.0 < self.target_keep_ratio <= 1.0):
            raise ValueError(
                f"target_keep_ratio must be in (0.0, 1.0], got {self.target_keep_ratio}."
            )
        if not (0.0 < self.attention_ema_beta <= 1.0):
            raise ValueError(
                f"attention_ema_beta must be in (0.0, 1.0], got {self.attention_ema_beta}."
            )


@dataclass(frozen=True)
class ProgressiveScheduleConfig:
    """Validated multi-stage cross-layer progressive visual token pruning schedule."""

    num_layers: int
    stages: tuple[ProgressiveStageSpec, ...] = ()
    horizon_ratio: float = 0.75
    min_visual_tokens: int = 1
    use_proportional_attention: bool = True
    vision_bidirectional: bool = True

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}.")
        if not (0.0 < self.horizon_ratio <= 1.0):
            raise ValueError(f"horizon_ratio must be in (0.0, 1.0], got {self.horizon_ratio}.")
        if self.min_visual_tokens < 1:
            raise ValueError(f"min_visual_tokens must be >= 1, got {self.min_visual_tokens}.")

        prev_layer = -2
        prev_ratio = 1.0 + 1e-9
        for st in self.stages:
            if st.prune_after_layer >= self.num_layers - 1 and self.num_layers > 1:
                raise ValueError(
                    f"prune_after_layer ({st.prune_after_layer}) must be < num_layers - 1 "
                    f"({self.num_layers - 1}) so pruning saves compute in subsequent layers."
                )
            if self.num_layers == 1 and st.prune_after_layer >= 0:
                raise ValueError(
                    "With num_layers == 1, only pre-layer pruning (prune_after_layer == -1) is valid."
                )
            if st.prune_after_layer <= prev_layer:
                raise ValueError(
                    "Progressive stages must be strictly sorted by ascending prune_after_layer."
                )
            if st.target_keep_ratio > prev_ratio + 1e-9:
                raise ValueError(
                    "target_keep_ratio must be monotonically non-increasing across stages; "
                    f"got {st.target_keep_ratio} after {prev_ratio}."
                )
            prev_layer = st.prune_after_layer
            prev_ratio = st.target_keep_ratio

    @property
    def horizon_layer_limit(self) -> int:
        """Maximum 0-indexed layer index allowed before the deep-layer information horizon."""
        if self.num_layers <= 1:
            return -1
        return min(
            self.num_layers - 2, max(0, math.floor((self.num_layers - 1) * self.horizon_ratio))
        )

    def stage_map(self) -> dict[int, ProgressiveStageSpec]:
        """Return mapping from ``prune_after_layer`` to ``ProgressiveStageSpec``."""
        return {st.prune_after_layer: st for st in self.stages}

    def per_layer_keep_ratios(self) -> tuple[float, ...]:
        """Return exact cumulative visual token keep ratio processed by each layer ``0..L-1``."""
        smap = self.stage_map()
        curr = smap[-1].target_keep_ratio if -1 in smap else 1.0
        ratios: list[float] = []
        for layer_idx in range(self.num_layers):
            ratios.append(curr)
            if layer_idx in smap:
                curr = smap[layer_idx].target_keep_ratio
        return tuple(ratios)

    def effective_avg_keep_ratio(self) -> float:
        """Layer-averaged visual retention ratio (equals visual KV-cache footprint ratio)."""
        ratios = self.per_layer_keep_ratios()
        return sum(ratios) / float(len(ratios))

    def estimate_prefill_flops_ratio(
        self,
        num_visual_tokens: int,
        num_text_tokens: int,
        hidden_dim: int,
        *,
        mlp_ratio: float = 4.0,
    ) -> float:
        """Estimate exact prefill FLOPs ratio vs dense unpruned prefill across all layers.

        Counts per-layer linear projections (QKV + O + SwiGLU 3-matrix MLP: ``(4 + 3*mlp_ratio) * 2*S*D^2``)
        and self-attention QK^T + AV matmuls (``4 * S^2 * D``).
        """
        if num_visual_tokens < 1 or num_text_tokens < 0 or hidden_dim < 1:
            raise ValueError("Invalid token counts or hidden_dim for FLOPs estimation.")

        proj_coeff = 2.0 * (4.0 + 3.0 * mlp_ratio) * (hidden_dim**2)

        def _layer_flops(seq_len: float) -> float:
            return proj_coeff * seq_len + 4.0 * (seq_len**2) * hidden_dim

        dense_seq = float(num_visual_tokens + num_text_tokens)
        dense_total = self.num_layers * _layer_flops(dense_seq)
        pruned_total = sum(
            _layer_flops(
                num_text_tokens + max(float(self.min_visual_tokens), num_visual_tokens * r)
            )
            for r in self.per_layer_keep_ratios()
        )
        return pruned_total / max(dense_total, 1e-12)


def build_progressive_schedule(
    num_layers: int,
    final_keep_ratio: float,
    *,
    preset: SchedulePreset = "hybrid_dynamic_pyramid",
    num_stages: int = 3,
    first_prune_layer: int | None = None,
    horizon_ratio: float = 0.75,
    curve: DecayCurve = "geometric",
    pre_prune_ratio: float | None = None,
    strategy_name: str = "div_merge",
    use_dynamic_slice_budget: bool = True,
    use_proportional_attention: bool = True,
    vision_bidirectional: bool = True,
) -> ProgressiveScheduleConfig:
    """Construct a principled cross-layer progressive pruning schedule from a preset."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
    if not (0.0 < final_keep_ratio <= 1.0):
        raise ValueError(f"final_keep_ratio must be in (0.0, 1.0], got {final_keep_ratio}.")
    if num_stages < 1:
        raise ValueError(f"num_stages must be >= 1, got {num_stages}.")

    if preset == "dense" or final_keep_ratio >= 1.0 - 1e-9:
        return ProgressiveScheduleConfig(
            num_layers=num_layers,
            stages=(),
            horizon_ratio=horizon_ratio,
            use_proportional_attention=use_proportional_attention,
            vision_bidirectional=vision_bidirectional,
        )

    horizon_max = (
        -1
        if num_layers == 1
        else min(num_layers - 2, max(0, math.floor((num_layers - 1) * horizon_ratio)))
    )
    start_layer = (
        first_prune_layer
        if first_prune_layer is not None
        else min(horizon_max, max(0, round(num_layers * 0.15)))
    )

    if preset == "single_shot_early":
        if num_layers == 1:
            stages = (
                ProgressiveStageSpec(
                    prune_after_layer=-1,
                    target_keep_ratio=final_keep_ratio,
                    strategy_name=strategy_name,
                    use_text_to_vision_attention=False,
                    use_dynamic_slice_budget=use_dynamic_slice_budget,
                ),
            )
        else:
            drop_layer = max(0, min(start_layer, num_layers - 2))
            stages = (
                ProgressiveStageSpec(
                    prune_after_layer=drop_layer,
                    target_keep_ratio=final_keep_ratio,
                    strategy_name=strategy_name,
                    use_text_to_vision_attention=True,
                    use_dynamic_slice_budget=use_dynamic_slice_budget,
                ),
            )
        return ProgressiveScheduleConfig(
            num_layers=num_layers,
            stages=stages,
            horizon_ratio=horizon_ratio,
            use_proportional_attention=use_proportional_attention,
            vision_bidirectional=vision_bidirectional,
        )

    def _interpolate_ratios(start_r: float, end_r: float, steps: int) -> list[float]:
        if steps <= 1:
            return [end_r]
        out: list[float] = []
        for idx in range(1, steps + 1):
            t = idx / float(steps)
            if curve == "geometric":
                val = start_r * ((end_r / start_r) ** t)
            elif curve == "cosine":
                val = end_r + 0.5 * (start_r - end_r) * (1.0 + math.cos(math.pi * t))
            elif curve == "linear":
                val = start_r + (end_r - start_r) * t
            else:
                raise ValueError(f"Unknown decay curve '{curve}'.")
            out.append(max(end_r, min(start_r, val)))
        out[-1] = end_r
        return out

    def _pick_layers(low: int, high: int, count: int) -> list[int]:
        if high < low or count <= 0:
            return []
        avail = high - low + 1
        actual = min(count, avail)
        if actual == 1:
            return [low]
        positions = [low + round(i * (high - low) / float(actual - 1)) for i in range(actual)]
        # Ensure strict ascending uniqueness
        unique_layers: list[int] = []
        for p in positions:
            if not unique_layers or p > unique_layers[-1]:
                unique_layers.append(p)
            elif unique_layers[-1] + 1 <= high:
                unique_layers.append(unique_layers[-1] + 1)
        return unique_layers

    stages_list: list[ProgressiveStageSpec] = []

    if preset == "pyramid_drop":
        if num_layers == 1:
            stages_list.append(
                ProgressiveStageSpec(
                    prune_after_layer=-1,
                    target_keep_ratio=final_keep_ratio,
                    strategy_name=strategy_name,
                    use_text_to_vision_attention=False,
                    use_dynamic_slice_budget=use_dynamic_slice_budget,
                )
            )
        else:
            layers = _pick_layers(max(0, min(start_layer, horizon_max)), horizon_max, num_stages)
            ratios = _interpolate_ratios(1.0, final_keep_ratio, len(layers))
            for l_idx, r_val in zip(layers, ratios, strict=True):
                stages_list.append(
                    ProgressiveStageSpec(
                        prune_after_layer=l_idx,
                        target_keep_ratio=r_val,
                        strategy_name=strategy_name,
                        use_text_to_vision_attention=True,
                        use_dynamic_slice_budget=use_dynamic_slice_budget,
                    )
                )
    elif preset == "hybrid_dynamic_pyramid":
        # Stage 0 (pre-layer-0): dynamic multi-slice entropy pruning trims obvious redundancy upfront.
        # When num_layers == 1 there are no mid-layer stages, so Stage 0 directly targets final_keep_ratio.
        if num_layers == 1:
            init_r = final_keep_ratio
        else:
            init_r = (
                pre_prune_ratio
                if pre_prune_ratio is not None
                else min(0.85, max(final_keep_ratio, math.sqrt(final_keep_ratio)))
            )
            init_r = max(final_keep_ratio, min(1.0, init_r))
        stages_list.append(
            ProgressiveStageSpec(
                prune_after_layer=-1,
                target_keep_ratio=init_r,
                strategy_name=strategy_name,
                use_text_to_vision_attention=False,
                use_dynamic_slice_budget=use_dynamic_slice_budget,
            )
        )
        # Remaining mid-layer stages up to the information horizon
        if num_layers > 1 and init_r > final_keep_ratio + 1e-6:
            mid_count = max(1, num_stages - 1)
            layers = _pick_layers(max(0, min(start_layer, horizon_max)), horizon_max, mid_count)
            ratios = _interpolate_ratios(init_r, final_keep_ratio, len(layers))
            for l_idx, r_val in zip(layers, ratios, strict=True):
                stages_list.append(
                    ProgressiveStageSpec(
                        prune_after_layer=l_idx,
                        target_keep_ratio=r_val,
                        strategy_name=strategy_name,
                        use_text_to_vision_attention=True,
                        use_dynamic_slice_budget=use_dynamic_slice_budget,
                    )
                )
    else:
        raise ValueError(f"Unknown schedule preset '{preset}'.")

    return ProgressiveScheduleConfig(
        num_layers=num_layers,
        stages=tuple(stages_list),
        horizon_ratio=horizon_ratio,
        use_proportional_attention=use_proportional_attention,
        vision_bidirectional=vision_bidirectional,
    )


def _build_multimodal_attention_bias(
    seq_len: int,
    vision_start: int,
    vision_end: int,
    *,
    vision_bidirectional: bool,
    token_weights: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build additive attention bias ``(B or 1, 1, S, S)`` for multimodal prefill.

    Text tokens obey standard causal masking; when ``vision_bidirectional=True``, visual
    tokens inside ``[vision_start, vision_end)`` attend bidirectionally to one another
    (matching Qwen2.5-VL / PaliGemma / Gemma-3 multimodal prefix masking). Optional
    ``token_weights`` adds proportional attention bias ``+ log(m_j)`` to visual key columns.
    """
    neg_large = torch.finfo(dtype).min / 2.0
    causal_allow = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
    if vision_bidirectional and vision_end > vision_start:
        causal_allow[vision_start:vision_end, vision_start:vision_end] = True

    base_bias = torch.where(
        causal_allow,
        torch.zeros((seq_len, seq_len), device=device, dtype=dtype),
        torch.full((seq_len, seq_len), neg_large, device=device, dtype=dtype),
    )
    bias = base_bias.unsqueeze(0).unsqueeze(0)  # (1, 1, S, S)

    if token_weights is not None:
        batch_size = token_weights.shape[0]
        log_w = torch.log(token_weights.to(device=device, dtype=dtype).clamp_min(1e-6))
        col_bias = torch.zeros((batch_size, 1, 1, seq_len), device=device, dtype=dtype)
        col_bias[:, :, :, vision_start:vision_end] = log_w[:, None, None, :]
        bias = bias + col_bias

    return bias


class ProgressivePrefillBlock(nn.Module):
    """Multimodal Pre-Norm MHA + SwiGLU block with O(T_suffix * S) attention saliency extraction.

    Uses fused ``F.scaled_dot_product_attention`` for forward execution at every layer.
    Only when ``return_text_to_vision_attn=True`` at a scheduled pruning checkpoint does
    it compute lightweight ``Q_suffix @ K^T`` rows to obtain exact text-to-vision softmax
    attention probabilities without materializing an ``S x S`` attention matrix.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        ff_dim = int(hidden_dim * mlp_ratio)

        self.norm1 = nn.RMSNorm(hidden_dim) if hasattr(nn, "RMSNorm") else nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.norm2 = nn.RMSNorm(hidden_dim) if hasattr(nn, "RMSNorm") else nn.LayerNorm(hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, ff_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, ff_dim, bias=False)
        self.down_proj = nn.Linear(ff_dim, hidden_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        vision_span: tuple[int, int],
        vision_token_weights: torch.Tensor | None = None,
        vision_bidirectional: bool = True,
        return_text_to_vision_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_len, hidden_dim = x.shape
        v_start, v_end = vision_span

        h = self.norm1(x)
        qkv = self.qkv(h).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, S, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_bias = _build_multimodal_attention_bias(
            seq_len,
            v_start,
            v_end,
            vision_bidirectional=vision_bidirectional,
            token_weights=vision_token_weights,
            device=x.device,
            dtype=q.dtype,
        )

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, hidden_dim)
        x = x + self.out_proj(attn_out)

        t2v_scores: torch.Tensor | None = None
        if return_text_to_vision_attn and v_end > v_start:
            # Extract exact softmax attention from suffix text queries (or visual self-queries
            # if no suffix text exists) in O(T_q * S) memory.
            q_start = v_end if v_end < seq_len else v_start
            q_rows = q[:, :, q_start:, :].float()  # (B, H, T_q, Dh)
            k_fp32 = k.float()  # (B, H, S, Dh)
            scale = 1.0 / math.sqrt(float(self.head_dim))
            row_logits = torch.matmul(q_rows, k_fp32.transpose(-2, -1)) * scale
            row_logits = row_logits + attn_bias[:, :, q_start:, :].float()
            row_probs = torch.softmax(row_logits, dim=-1)  # (B, H, T_q, S)
            # Average over heads and query rows, slice visual columns -> (B, N_vis)
            t2v_scores = row_probs[:, :, :, v_start:v_end].mean(dim=(1, 2))

        h2 = self.norm2(x)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp_out, t2v_scores


@dataclass(frozen=True)
class LayerPruningTrace:
    """Telemetry snapshot recorded at each decoder layer during progressive prefill."""

    layer_index: int
    visual_tokens_in: int
    visual_tokens_out: int
    cumulative_keep_ratio: float
    pruned_at_layer: bool
    strategy_used: str | None
    merged_tokens_avg: float
    total_token_mass_mean: float
    text_to_vision_attn_entropy: float | None


@dataclass(frozen=True)
class ProgressivePrefillOutput:
    """End-to-end output from ``ProgressiveVLMPrefillStack`` with full lineage tracking."""

    hidden_states: torch.Tensor
    text_suffix_states: torch.Tensor
    vision_states: torch.Tensor
    kept_original_indices: torch.Tensor
    token_weights: torch.Tensor
    layer_traces: tuple[LayerPruningTrace, ...]
    avg_visual_tokens_per_layer: float
    kv_cache_compression_ratio: float
    final_slice_allocations: tuple[int, ...] | None


def _update_active_slices(
    old_slices: Sequence[VisualSliceSpec],
    new_allocations: Sequence[int],
) -> tuple[VisualSliceSpec, ...]:
    """Build updated ``VisualSliceSpec`` sequence whose spatial shape matches kept token counts."""
    updated: list[VisualSliceSpec] = []
    for spec, k_new in zip(old_slices, new_allocations, strict=True):
        # After unstructured pruning/merging, a slice's surviving anchors form a 1D sequence
        # of length k_new while preserving image_index, slice_id, and thumbnail identity.
        updated.append(
            VisualSliceSpec(
                slice_id=spec.slice_id,
                image_index=spec.image_index,
                num_tokens=k_new,
                spatial_shape=(1, k_new),
                is_thumbnail=spec.is_thumbnail,
                min_tokens=min(spec.min_tokens, k_new),
                max_tokens=None,
            )
        )
    return tuple(updated)


def _attention_shannon_entropy(scores: torch.Tensor) -> float:
    """Compute normalized Shannon entropy in ``[0, 1]`` of a ``(B, N)`` attention map."""
    n = scores.shape[-1]
    if n <= 1:
        return 0.0
    probs = scores.float().clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    h = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    return float((h / math.log(float(n))).mean().item())


class ProgressiveVLMPrefillStack(nn.Module):
    """Multi-layer VLM prefill stack with cross-layer progressive visual token pruning.

    Supports both single-image sequences and multi-image / high-resolution tiled sequences
    (via ``slices: Sequence[VisualSliceSpec]``), integrating ``EntropyDynamicBudgetAllocator``
    and ``DivMergePruner`` with cumulative token mass conservation across layers.
    """

    def __init__(
        self,
        num_layers: int = 8,
        hidden_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.layers = nn.ModuleList(
            [
                ProgressivePrefillBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        vision_tokens: torch.Tensor,
        *,
        text_prefix: torch.Tensor | None = None,
        text_suffix: torch.Tensor | None = None,
        schedule: ProgressiveScheduleConfig | None = None,
        slices: Sequence[VisualSliceSpec] | None = None,
        initial_attention_scores: torch.Tensor | None = None,
        allocator_config: DynamicBudgetConfig | None = None,
        pruner_overrides: dict[str, BaseVisionTokenPruner] | None = None,
    ) -> ProgressivePrefillOutput:
        """Run multimodal prefill with optional pre-layer and cross-layer progressive pruning."""
        if vision_tokens.ndim != 3:
            raise ValueError(
                f"Expected vision_tokens shape (B, N_vis, D), got {tuple(vision_tokens.shape)}."
            )
        batch_size, orig_vis_n, hidden_dim = vision_tokens.shape
        if hidden_dim != self.hidden_dim:
            raise ValueError(
                f"vision_tokens hidden_dim ({hidden_dim}) != stack hidden_dim ({self.hidden_dim})."
            )
        device = vision_tokens.device
        dtype = vision_tokens.dtype

        prefix = (
            text_prefix
            if text_prefix is not None
            else torch.empty((batch_size, 0, hidden_dim), device=device, dtype=dtype)
        )
        suffix = (
            text_suffix
            if text_suffix is not None
            else torch.empty((batch_size, 0, hidden_dim), device=device, dtype=dtype)
        )
        if prefix.shape[0] != batch_size or prefix.shape[2] != hidden_dim:
            raise ValueError(
                f"text_prefix shape {tuple(prefix.shape)} incompatible with vision_tokens."
            )
        if suffix.shape[0] != batch_size or suffix.shape[2] != hidden_dim:
            raise ValueError(
                f"text_suffix shape {tuple(suffix.shape)} incompatible with vision_tokens."
            )

        if schedule is None:
            schedule = ProgressiveScheduleConfig(num_layers=self.num_layers, stages=())
        elif schedule.num_layers != self.num_layers:
            raise ValueError(
                f"schedule.num_layers ({schedule.num_layers}) != stack.num_layers ({self.num_layers})."
            )

        stage_map = schedule.stage_map()
        allocator = EntropyDynamicBudgetAllocator(allocator_config)
        overrides = pruner_overrides or {}

        def _get_pruner(name: str) -> BaseVisionTokenPruner:
            if name in overrides:
                return overrides[name]
            return build_pruner(name)

        # Running multimodal sequence state
        curr_vis = vision_tokens
        curr_weights = torch.ones((batch_size, orig_vis_n), device=device, dtype=torch.float32)
        orig_indices = (
            torch.arange(orig_vis_n, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .clone()
        )
        active_slices: tuple[VisualSliceSpec, ...] | None = (
            tuple(slices) if slices is not None else None
        )
        saliency_ema: torch.Tensor | None = (
            initial_attention_scores.to(device=device, dtype=torch.float32)
            if initial_attention_scores is not None
            else None
        )

        def _apply_stage(
            vis_in: torch.Tensor,
            stage: ProgressiveStageSpec,
            live_attn: torch.Tensor | None,
            query_ctx: torch.Tensor | None,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            tuple[VisualSliceSpec, ...] | None,
            torch.Tensor | None,
            float,
        ]:
            nonlocal orig_indices, curr_weights, active_slices, saliency_ema
            curr_n = int(vis_in.shape[1])
            target_k = max(
                schedule.min_visual_tokens,
                min(curr_n, round(orig_vis_n * stage.target_keep_ratio)),
            )

            # Blend live text-to-vision attention with carried saliency EMA
            attn_for_stage: torch.Tensor | None = None
            if stage.use_text_to_vision_attention and live_attn is not None:
                live_norm = live_attn / live_attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                if saliency_ema is not None and saliency_ema.shape == live_norm.shape:
                    prev_norm = saliency_ema / saliency_ema.sum(dim=-1, keepdim=True).clamp_min(
                        1e-12
                    )
                    beta = stage.attention_ema_beta
                    attn_for_stage = beta * live_norm + (1.0 - beta) * prev_norm
                else:
                    attn_for_stage = live_norm
            elif saliency_ema is not None and saliency_ema.shape == (batch_size, curr_n):
                attn_for_stage = saliency_ema

            if target_k >= curr_n:
                return vis_in, curr_weights, orig_indices, active_slices, attn_for_stage, 0.0

            pruner = _get_pruner(stage.strategy_name)
            if active_slices is not None and stage.use_dynamic_slice_budget:
                ms_pruner = MultiSliceVisionPruner(pruner=pruner, allocator=allocator)
                ms_out = ms_pruner.prune_slices(
                    vis_in,
                    active_slices,
                    target_k,
                    attention_scores=attn_for_stage,
                    query_embeddings=query_ctx
                    if query_ctx is not None and query_ctx.shape[1] > 0
                    else None,
                    prior_token_weights=curr_weights,
                )
                p_out = ms_out.pruning_output
                active_slices = _update_active_slices(active_slices, ms_out.allocation.allocations)
            else:
                stage_budget = TokenBudget(
                    keep_ratio=target_k / float(curr_n),
                    min_tokens=target_k,
                    max_tokens=target_k,
                )
                if isinstance(pruner, DivMergePruner):
                    p_out = pruner.prune(
                        vis_in,
                        stage_budget,
                        attention_scores=attn_for_stage,
                        prior_token_weights=curr_weights,
                    )
                else:
                    p_out = pruner.prune(
                        vis_in,
                        stage_budget,
                        attention_scores=attn_for_stage,
                    )
                    carried_w = torch.gather(curr_weights, dim=1, index=p_out.kept_indices)
                    p_out = PruningOutput(
                        tokens=p_out.tokens,
                        kept_indices=p_out.kept_indices,
                        token_weights=carried_w,
                        merge_map=p_out.merge_map,
                        stats=p_out.stats,
                    )
                if active_slices is not None:
                    # Drop slice tracking if a stage chose flat non-slice pruning
                    active_slices = None

            orig_indices = torch.gather(orig_indices, dim=1, index=p_out.kept_indices)
            curr_weights = p_out.token_weights
            if attn_for_stage is not None:
                saliency_ema = torch.gather(attn_for_stage, dim=1, index=p_out.kept_indices)
            merged_avg = float(p_out.stats.get("merged_tokens_avg", 0.0))
            return p_out.tokens, curr_weights, orig_indices, active_slices, saliency_ema, merged_avg

        # Optional pre-layer-0 pruning stage
        if -1 in stage_map:
            curr_vis, curr_weights, orig_indices, active_slices, saliency_ema, _ = _apply_stage(
                curr_vis,
                stage_map[-1],
                live_attn=None,
                query_ctx=suffix,
            )

        t_prefix = int(prefix.shape[1])
        t_suffix = int(suffix.shape[1])
        seq = torch.cat([prefix, curr_vis, suffix], dim=1)

        traces: list[LayerPruningTrace] = []
        total_vis_tokens_across_layers = 0
        total_kv_tokens_pruned = 0
        total_kv_tokens_dense = self.num_layers * (t_prefix + orig_vis_n + t_suffix)

        for layer_idx, block in enumerate(self.layers):
            curr_vis_n = int(seq.shape[1]) - t_prefix - t_suffix
            v_start = t_prefix
            v_end = t_prefix + curr_vis_n
            total_vis_tokens_across_layers += curr_vis_n
            total_kv_tokens_pruned += int(seq.shape[1])

            has_stage = layer_idx in stage_map
            need_attn = has_stage and stage_map[layer_idx].use_text_to_vision_attention

            seq, t2v_attn = block(
                seq,
                vision_span=(v_start, v_end),
                vision_token_weights=(
                    curr_weights if schedule.use_proportional_attention else None
                ),
                vision_bidirectional=schedule.vision_bidirectional,
                return_text_to_vision_attn=need_attn,
            )

            attn_ent = _attention_shannon_entropy(t2v_attn) if t2v_attn is not None else None
            merged_avg = 0.0
            strat_used: str | None = None

            if has_stage:
                st = stage_map[layer_idx]
                strat_used = st.strategy_name
                p_slice = seq[:, :v_start, :]
                v_slice = seq[:, v_start:v_end, :]
                s_slice = seq[:, v_end:, :]

                v_slice, curr_weights, orig_indices, active_slices, saliency_ema, merged_avg = (
                    _apply_stage(
                        v_slice,
                        st,
                        live_attn=t2v_attn,
                        query_ctx=s_slice,
                    )
                )
                seq = torch.cat([p_slice, v_slice, s_slice], dim=1)

            vis_out_n = int(seq.shape[1]) - t_prefix - t_suffix
            traces.append(
                LayerPruningTrace(
                    layer_index=layer_idx,
                    visual_tokens_in=curr_vis_n,
                    visual_tokens_out=vis_out_n,
                    cumulative_keep_ratio=vis_out_n / float(orig_vis_n),
                    pruned_at_layer=has_stage,
                    strategy_used=strat_used,
                    merged_tokens_avg=merged_avg,
                    total_token_mass_mean=float(curr_weights.sum(dim=-1).mean().item()),
                    text_to_vision_attn_entropy=attn_ent,
                )
            )

        final_vis_n = int(seq.shape[1]) - t_prefix - t_suffix
        final_vis = seq[:, t_prefix : t_prefix + final_vis_n, :]
        final_suffix = seq[:, t_prefix + final_vis_n :, :]
        final_allocs = (
            tuple(s.num_tokens for s in active_slices) if active_slices is not None else None
        )

        return ProgressivePrefillOutput(
            hidden_states=seq,
            text_suffix_states=final_suffix,
            vision_states=final_vis,
            kept_original_indices=orig_indices,
            token_weights=curr_weights,
            layer_traces=tuple(traces),
            avg_visual_tokens_per_layer=total_vis_tokens_across_layers / float(self.num_layers),
            kv_cache_compression_ratio=total_kv_tokens_pruned
            / float(max(total_kv_tokens_dense, 1)),
            final_slice_allocations=final_allocs,
        )
