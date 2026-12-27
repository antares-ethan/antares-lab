"""Qwen2.5-VL style native-resolution multi-image & high-res tile dynamic token budget allocation.

When a multimodal request mixes heterogeneous images or high-resolution tiles (for example,
dense OCR/chart pages alongside sparse slides or near-duplicate video frames), naive uniform
keep-ratio pruning wastes tokens on low-entropy slices while starving dense foreground scenes.

This module implements a training-free, vectorized entropy-aware dynamic token budget allocator:
  1. Native dynamic resolution grid calculation (``compute_native_resolution_grid``) and
     optional high-resolution tiling + thumbnail planning (``plan_dynamic_image_slices``).
  2. Per-slice information complexity profiling from visual token embeddings:
       - Spectral entropy of the normalized token Gram/covariance spectrum.
       - 2D local spatial variation across adjacent patch neighbors.
       - Inter-slice novelty / redundancy suppression across multi-image sequences.
       - Optional text-to-vision cross-modal relevance weighting.
  3. Exact active-set water-filling with largest-remainder (Hamilton) integer rounding so
     per-slice allocations strictly satisfy ``sum(k_i) == K_total`` and ``l_i <= k_i <= u_i``.
  4. Seamless composition with any ``BaseVisionTokenPruner`` (default ``DivMergePruner``) via
     ``MultiSliceVisionPruner`` with cumulative ``prior_token_weights`` propagation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from antares_lab.generative.vision_token_pruning.base import (
    BaseVisionTokenPruner,
    PruningOutput,
    TokenBudget,
    reduce_attention_scores,
    validate_vision_tokens,
)
from antares_lab.generative.vision_token_pruning.strategies import DivMergePruner


@dataclass(frozen=True)
class VisualSliceSpec:
    """Descriptor for one native-resolution image or high-res crop/thumbnail tile."""

    slice_id: str
    image_index: int
    num_tokens: int
    spatial_shape: tuple[int, int]
    is_thumbnail: bool = False
    min_tokens: int = 1
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        h, w = self.spatial_shape
        if not self.slice_id:
            raise ValueError("slice_id must be a non-empty string.")
        if self.image_index < 0:
            raise ValueError(f"image_index must be >= 0, got {self.image_index}.")
        if h < 1 or w < 1:
            raise ValueError(f"spatial_shape entries must be >= 1, got {self.spatial_shape}.")
        if self.num_tokens != h * w:
            raise ValueError(
                f"num_tokens ({self.num_tokens}) must equal spatial_shape product "
                f"{h} * {w} = {h * w}."
            )
        if self.min_tokens < 1:
            raise ValueError(f"min_tokens must be >= 1, got {self.min_tokens}.")
        if self.min_tokens > self.num_tokens:
            raise ValueError(
                f"min_tokens ({self.min_tokens}) cannot exceed num_tokens ({self.num_tokens})."
            )
        if self.max_tokens is not None:
            if self.max_tokens < self.min_tokens:
                raise ValueError(
                    f"max_tokens ({self.max_tokens}) must be >= min_tokens ({self.min_tokens})."
                )
            if self.max_tokens > self.num_tokens:
                raise ValueError(
                    f"max_tokens ({self.max_tokens}) cannot exceed num_tokens ({self.num_tokens})."
                )


def compute_native_resolution_grid(
    height_px: int,
    width_px: int,
    *,
    patch_size: int = 14,
    merge_size: int = 2,
    min_pixels: int = 64 * 28 * 28,
    max_pixels: int = 1280 * 28 * 28,
    max_aspect_ratio: float = 200.0,
) -> tuple[int, int]:
    """Compute Qwen2.5-VL style native-resolution visual token grid ``(H_tok, W_tok)``.

    Rounds ``(height_px, width_px)`` to multiples of ``factor = patch_size * merge_size``
    while keeping total resized pixels within ``[min_pixels, max_pixels]`` and preserving
    aspect ratio. Returns the post-spatial-merge visual token grid ``(H_tok, W_tok)``.
    """
    if height_px < 1 or width_px < 1:
        raise ValueError(f"Image dimensions must be >= 1, got ({height_px}, {width_px}).")
    if patch_size < 1 or merge_size < 1:
        raise ValueError(f"patch_size ({patch_size}) and merge_size ({merge_size}) must be >= 1.")
    if min_pixels < 1 or max_pixels < min_pixels:
        raise ValueError(
            f"Expected 1 <= min_pixels <= max_pixels, got ({min_pixels}, {max_pixels})."
        )
    aspect = max(height_px, width_px) / float(min(height_px, width_px))
    if aspect > max_aspect_ratio:
        raise ValueError(
            f"Image aspect ratio {aspect:.2f} exceeds max_aspect_ratio ({max_aspect_ratio})."
        )

    factor = patch_size * merge_size
    h_bar = max(factor, round(height_px / factor) * factor)
    w_bar = max(factor, round(width_px / factor) * factor)

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height_px * width_px) / float(max_pixels))
        h_bar = max(factor, math.floor(height_px / beta / factor) * factor)
        w_bar = max(factor, math.floor(width_px / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (height_px * width_px))
        h_bar = max(factor, math.ceil(height_px * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width_px * beta / factor) * factor)

    return h_bar // factor, w_bar // factor


def plan_dynamic_image_slices(
    image_sizes_px: Sequence[tuple[int, int]],
    *,
    patch_size: int = 14,
    merge_size: int = 2,
    min_pixels: int = 64 * 28 * 28,
    max_pixels: int = 1280 * 28 * 28,
    tile_max_tokens: int | None = None,
    include_thumbnail: bool = True,
    thumbnail_grid: tuple[int, int] = (8, 8),
) -> list[VisualSliceSpec]:
    """Plan native-resolution or tiled ``VisualSliceSpec`` descriptors for a multi-image batch.

    When ``tile_max_tokens is None`` or an image's native visual token grid fits within
    ``tile_max_tokens``, emits a single Qwen2.5-VL native-resolution slice. When an image
    exceeds ``tile_max_tokens``, partitions the grid into a balanced ``R x C`` tile mosaic
    and optionally prepends a global overview thumbnail slice (``is_thumbnail=True``).
    """
    if len(image_sizes_px) == 0:
        raise ValueError("image_sizes_px must contain at least one (height_px, width_px) entry.")
    if tile_max_tokens is not None and tile_max_tokens < 1:
        raise ValueError(f"tile_max_tokens must be >= 1, got {tile_max_tokens}.")
    if thumbnail_grid[0] < 1 or thumbnail_grid[1] < 1:
        raise ValueError(f"thumbnail_grid entries must be >= 1, got {thumbnail_grid}.")

    specs: list[VisualSliceSpec] = []
    for img_idx, (h_px, w_px) in enumerate(image_sizes_px):
        h_tok, w_tok = compute_native_resolution_grid(
            h_px,
            w_px,
            patch_size=patch_size,
            merge_size=merge_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        total_tok = h_tok * w_tok
        if tile_max_tokens is None or total_tok <= tile_max_tokens:
            specs.append(
                VisualSliceSpec(
                    slice_id=f"img{img_idx}_native",
                    image_index=img_idx,
                    num_tokens=total_tok,
                    spatial_shape=(h_tok, w_tok),
                    is_thumbnail=False,
                )
            )
            continue

        if include_thumbnail:
            th, tw = thumbnail_grid
            specs.append(
                VisualSliceSpec(
                    slice_id=f"img{img_idx}_thumb",
                    image_index=img_idx,
                    num_tokens=th * tw,
                    spatial_shape=(th, tw),
                    is_thumbnail=True,
                )
            )

        # Partition (h_tok, w_tok) into balanced (tile_rows, tile_cols) so each tile <= tile_max_tokens
        tile_rows = 1
        tile_cols = 1
        while math.ceil(h_tok / tile_rows) * math.ceil(w_tok / tile_cols) > tile_max_tokens:
            if math.ceil(h_tok / tile_rows) >= math.ceil(w_tok / tile_cols):
                tile_rows += 1
            else:
                tile_cols += 1

        row_bounds = [round(r * h_tok / tile_rows) for r in range(tile_rows + 1)]
        col_bounds = [round(c * w_tok / tile_cols) for c in range(tile_cols + 1)]
        tile_idx = 0
        for r in range(tile_rows):
            rh = row_bounds[r + 1] - row_bounds[r]
            if rh < 1:
                continue
            for c in range(tile_cols):
                cw = col_bounds[c + 1] - col_bounds[c]
                if cw < 1:
                    continue
                specs.append(
                    VisualSliceSpec(
                        slice_id=f"img{img_idx}_tile{tile_idx}",
                        image_index=img_idx,
                        num_tokens=rh * cw,
                        spatial_shape=(rh, cw),
                        is_thumbnail=False,
                    )
                )
                tile_idx += 1

    return specs


@dataclass(frozen=True)
class DynamicBudgetConfig:
    """Hyperparameters governing entropy-aware dynamic token budget allocation."""

    spectral_weight: float = 0.40
    spatial_weight: float = 0.25
    novelty_weight: float = 0.20
    query_weight: float = 0.15
    area_exponent: float = 0.50
    entropy_exponent: float = 1.50
    complexity_floor: float = 0.08
    min_keep_ratio_per_slice: float = 0.05
    thumbnail_min_keep_ratio: float = 0.50
    causal_novelty: bool = True
    novelty_threshold: float = 0.65

    def __post_init__(self) -> None:
        weights = (
            self.spectral_weight,
            self.spatial_weight,
            self.novelty_weight,
            self.query_weight,
        )
        if any(w < 0.0 for w in weights):
            raise ValueError(f"All complexity weights must be >= 0, got {weights}.")
        if sum(weights) <= 0.0:
            raise ValueError("At least one complexity weight must be strictly positive.")
        if not (0.0 <= self.area_exponent <= 1.5):
            raise ValueError(f"area_exponent must be in [0.0, 1.5], got {self.area_exponent}.")
        if self.entropy_exponent < 0.0:
            raise ValueError(f"entropy_exponent must be >= 0.0, got {self.entropy_exponent}.")
        if self.complexity_floor <= 0.0:
            raise ValueError(f"complexity_floor must be > 0.0, got {self.complexity_floor}.")
        if not (0.0 <= self.min_keep_ratio_per_slice <= 1.0):
            raise ValueError(
                f"min_keep_ratio_per_slice must be in [0, 1], got {self.min_keep_ratio_per_slice}."
            )
        if not (0.0 <= self.thumbnail_min_keep_ratio <= 1.0):
            raise ValueError(
                f"thumbnail_min_keep_ratio must be in [0, 1], got {self.thumbnail_min_keep_ratio}."
            )
        if not (0.0 <= self.novelty_threshold < 1.0):
            raise ValueError(f"novelty_threshold must be in [0, 1), got {self.novelty_threshold}.")


@dataclass(frozen=True)
class SliceComplexityMetrics:
    """Information density profile and assigned budget for a single visual slice."""

    slice_id: str
    image_index: int
    num_tokens: int
    spectral_entropy: float
    spatial_variation: float
    inter_slice_novelty: float
    query_relevance: float
    complexity_score: float
    allocated_tokens: int
    keep_ratio: float


@dataclass(frozen=True)
class BudgetAllocationResult:
    """Global integer budget allocation across all visual slices."""

    allocations: tuple[int, ...]
    total_original_tokens: int
    total_allocated_tokens: int
    overall_keep_ratio: float
    slice_metrics: tuple[SliceComplexityMetrics, ...]


def _split_packed_tokens(
    tokens: torch.Tensor | Sequence[torch.Tensor],
    slices: Sequence[VisualSliceSpec],
) -> tuple[list[torch.Tensor], int, int, torch.device, torch.dtype]:
    """Validate and split packed ``(B, N_total, D)`` or per-slice tensors against ``slices``."""
    if len(slices) == 0:
        raise ValueError("slices must contain at least one VisualSliceSpec.")

    if isinstance(tokens, torch.Tensor):
        batch_size, total_n, hidden_dim = validate_vision_tokens(tokens)
        expected_n = sum(s.num_tokens for s in slices)
        if total_n != expected_n:
            raise ValueError(
                f"Packed token length ({total_n}) does not match sum of slice.num_tokens "
                f"({expected_n})."
            )
        chunks = list(torch.split(tokens, [s.num_tokens for s in slices], dim=1))
        return chunks, batch_size, hidden_dim, tokens.device, tokens.dtype

    chunks = list(tokens)
    if len(chunks) != len(slices):
        raise ValueError(
            f"Number of token tensors ({len(chunks)}) must match number of slices ({len(slices)})."
        )
    batch_size, seq_len0, hidden_dim = validate_vision_tokens(chunks[0])
    device = chunks[0].device
    dtype = chunks[0].dtype
    if seq_len0 != slices[0].num_tokens:
        raise ValueError(
            f"Slice 0 tensor length ({seq_len0}) != spec.num_tokens ({slices[0].num_tokens})."
        )
    for idx, (chunk, spec) in enumerate(zip(chunks[1:], slices[1:], strict=True), start=1):
        b, n, d = validate_vision_tokens(chunk)
        if b != batch_size or d != hidden_dim:
            raise ValueError(
                f"Slice {idx} shape ({b}, {n}, {d}) incompatible with slice 0 "
                f"(B={batch_size}, D={hidden_dim})."
            )
        if n != spec.num_tokens:
            raise ValueError(
                f"Slice {idx} tensor length ({n}) != spec.num_tokens ({spec.num_tokens})."
            )
    return chunks, batch_size, hidden_dim, device, dtype


def _compute_spectral_entropy(
    x_fp32: torch.Tensor,
    *,
    max_spectral_samples: int = 128,
) -> float:
    """Compute normalized von Neumann spectral entropy in ``[0, 1]`` for ``(B, N, D)`` tokens.

    Uses the smaller of the token Gram matrix ``(N x N)`` or feature covariance ``(D x D)``
    on L2-normalized token directions so complexity is invariant to global activation scale
    and remains fast across CPU, MPS, and CUDA backends. For high-resolution slices where
    ``min(N, D) > max_spectral_samples``, deterministically subsamples ``max_spectral_samples``
    evenly spaced patches so eigendecomposition stays ``O(1)`` (<1 ms) with exact CPU/MPS parity.
    """
    batch_size, num_tokens, hidden_dim = x_fp32.shape
    if num_tokens > max_spectral_samples and hidden_dim > max_spectral_samples:
        sample_idx = (
            torch.linspace(0, num_tokens - 1, steps=max_spectral_samples, device=x_fp32.device)
            .round()
            .long()
        )
        x_fp32 = x_fp32.index_select(dim=1, index=sample_idx)
        num_tokens = max_spectral_samples

    rank_cap = min(num_tokens, hidden_dim)
    if rank_cap <= 1:
        return 0.0

    norms = torch.linalg.vector_norm(x_fp32, ord=2, dim=-1, keepdim=True)
    nonzero_mask = (norms.squeeze(-1) > 1e-6).float()  # (B, N)
    x_unit = torch.where(norms > 1e-6, x_fp32 / norms.clamp_min(1e-6), torch.zeros_like(x_fp32))

    # Build the smaller symmetric PSD matrix on accelerator, then run eigvalsh on CPU FP32
    # for deterministic cross-backend parity (avoids backend-specific linalg fallbacks).
    if num_tokens <= hidden_dim:
        gram = torch.bmm(x_unit, x_unit.transpose(1, 2))  # (B, N, N)
    else:
        gram = torch.bmm(x_unit.transpose(1, 2), x_unit)  # (B, D, D)
    gram_cpu = gram.detach().to(device="cpu", dtype=torch.float32)
    active_counts_cpu = nonzero_mask.sum(dim=-1).detach().to(device="cpu")

    entropies: list[float] = []
    max_entropy = math.log(float(rank_cap))
    for b in range(batch_size):
        active_tokens = float(active_counts_cpu[b].item())
        if active_tokens <= 1.0:
            entropies.append(0.0)
            continue
        eigvals = torch.linalg.eigvalsh(gram_cpu[b]).clamp_min(0.0)
        total = float(eigvals.sum().item())
        if total <= 1e-12:
            entropies.append(0.0)
            continue
        probs = (eigvals / total).clamp_min(1e-12)
        h_val = float(-(probs * torch.log(probs)).sum().item())
        # Normalize against log(min(N, D))
        entropies.append(max(0.0, min(1.0, h_val / max_entropy)))

    return sum(entropies) / float(len(entropies))


def _compute_spatial_variation(x_fp32: torch.Tensor, spatial_shape: tuple[int, int]) -> float:
    """Compute normalized 2D local neighbor cosine dissimilarity in ``[0, 1]``."""
    height, width = spatial_shape
    if height <= 1 and width <= 1:
        return 0.0

    batch_size, _, hidden_dim = x_fp32.shape
    norms = torch.linalg.vector_norm(x_fp32, ord=2, dim=-1, keepdim=True)
    x_unit = torch.where(norms > 1e-6, x_fp32 / norms.clamp_min(1e-6), torch.zeros_like(x_fp32))
    grid = x_unit.reshape(batch_size, height, width, hidden_dim)

    diffs: list[torch.Tensor] = []
    if height > 1:
        cos_v = (grid[:, :-1, :, :] * grid[:, 1:, :, :]).sum(dim=-1).clamp(-1.0, 1.0)
        diffs.append(0.5 * (1.0 - cos_v).reshape(batch_size, -1))
    if width > 1:
        cos_h = (grid[:, :, :-1, :] * grid[:, :, 1:, :]).sum(dim=-1).clamp(-1.0, 1.0)
        diffs.append(0.5 * (1.0 - cos_h).reshape(batch_size, -1))

    all_diffs = torch.cat(diffs, dim=-1)
    # Zero-norm patches contribute zero variation
    raw = float(all_diffs.mean().item())
    return max(0.0, min(1.0, raw))


def waterfill_integer_allocation(
    weights: Sequence[float],
    lower_bounds: Sequence[int],
    upper_bounds: Sequence[int],
    target_total: int,
) -> list[int]:
    """Exact constrained active-set water-filling with Hamilton largest-remainder rounding.

    Finds integer allocations ``k_i`` satisfying:
      - ``lower_bounds[i] <= k_i <= upper_bounds[i]`` for every ``i``,
      - ``sum(k_i) == clamped_target`` where ``clamped_target`` is ``target_total``
        clamped into ``[sum(lower_bounds), sum(upper_bounds)]``,
      - proportional allocation to ``weights[i]`` on all unconstrained (free) slices.
    """
    num_slices = len(weights)
    if not (len(lower_bounds) == num_slices and len(upper_bounds) == num_slices):
        raise ValueError("weights, lower_bounds, and upper_bounds must share identical length.")
    if num_slices == 0:
        raise ValueError("At least one slice is required for budget allocation.")

    for i in range(num_slices):
        if lower_bounds[i] < 0 or lower_bounds[i] > upper_bounds[i]:
            raise ValueError(
                f"Invalid bounds at slice {i}: lower={lower_bounds[i]}, upper={upper_bounds[i]}."
            )

    min_sum = sum(lower_bounds)
    max_sum = sum(upper_bounds)
    target = max(min_sum, min(int(target_total), max_sum))
    if target == min_sum:
        return list(lower_bounds)
    if target == max_sum:
        return list(upper_bounds)

    sanitized_w = [max(float(w), 1e-12) for w in weights]
    fixed: dict[int, float] = {}
    free = list(range(num_slices))
    continuous = [0.0] * num_slices

    # Active-set water-filling converges in at most num_slices iterations
    for _ in range(num_slices + 1):
        remaining_budget = float(target) - sum(fixed.values())
        if not free:
            break
        w_sum = sum(sanitized_w[i] for i in free)
        if w_sum <= 0.0:
            share = remaining_budget / float(len(free))
            proposals = {i: share for i in free}
        else:
            proposals = {i: remaining_budget * (sanitized_w[i] / w_sum) for i in free}

        newly_clamped = False
        next_free: list[int] = []
        for i in free:
            val = proposals[i]
            if val <= float(lower_bounds[i]):
                fixed[i] = float(lower_bounds[i])
                continuous[i] = float(lower_bounds[i])
                newly_clamped = True
            elif val >= float(upper_bounds[i]):
                fixed[i] = float(upper_bounds[i])
                continuous[i] = float(upper_bounds[i])
                newly_clamped = True
            else:
                continuous[i] = val
                next_free.append(i)
        free = next_free
        if not newly_clamped:
            break

    # Largest-remainder (Hamilton) integer rounding within [lower_i, upper_i]
    ints = [
        max(lower_bounds[i], min(upper_bounds[i], math.floor(continuous[i])))
        for i in range(num_slices)
    ]
    deficit = target - sum(ints)

    if deficit > 0:
        # Sort eligible slices (strictly below upper bound) by largest fractional remainder
        candidates = [i for i in range(num_slices) if ints[i] < upper_bounds[i]]
        candidates.sort(
            key=lambda i: (continuous[i] - ints[i], sanitized_w[i], -i),
            reverse=True,
        )
        for i in candidates[:deficit]:
            ints[i] += 1
    elif deficit < 0:
        # Sort eligible slices (strictly above lower bound) by smallest fractional remainder
        candidates = [i for i in range(num_slices) if ints[i] > lower_bounds[i]]
        candidates.sort(key=lambda i: (continuous[i] - ints[i], sanitized_w[i], i))
        for i in candidates[:(-deficit)]:
            ints[i] -= 1

    return ints


class EntropyDynamicBudgetAllocator:
    """Entropy-, spatial-, novelty-, and query-aware multi-slice token budget allocator."""

    def __init__(self, config: DynamicBudgetConfig | None = None) -> None:
        self.config = config if config is not None else DynamicBudgetConfig()

    @classmethod
    def uniform(cls) -> EntropyDynamicBudgetAllocator:
        """Factory for a pure area-proportional uniform baseline allocator."""
        return cls(
            DynamicBudgetConfig(
                area_exponent=1.0,
                entropy_exponent=0.0,
                min_keep_ratio_per_slice=0.0,
                thumbnail_min_keep_ratio=0.0,
            )
        )

    def allocate(
        self,
        tokens: torch.Tensor | Sequence[torch.Tensor],
        slices: Sequence[VisualSliceSpec],
        total_budget: int | TokenBudget,
        *,
        attention_scores: torch.Tensor | Sequence[torch.Tensor] | None = None,
        query_embeddings: torch.Tensor | None = None,
    ) -> BudgetAllocationResult:
        """Profile every slice and compute exact constrained integer token budgets."""
        chunks, batch_size, hidden_dim, device, _ = _split_packed_tokens(tokens, slices)
        total_original = sum(s.num_tokens for s in slices)
        if isinstance(total_budget, TokenBudget):
            target_total = total_budget.resolve_num_tokens(total_original)
        else:
            if total_budget < 1:
                raise ValueError(f"total_budget must be >= 1, got {total_budget}.")
            target_total = min(int(total_budget), total_original)

        # Split optional attention scores by slice
        attn_chunks: list[torch.Tensor] | None = None
        if attention_scores is not None:
            if isinstance(attention_scores, torch.Tensor):
                reduced = reduce_attention_scores(
                    attention_scores,
                    batch_size=batch_size,
                    seq_len=total_original,
                    device=device,
                )
                attn_chunks = list(torch.split(reduced, [s.num_tokens for s in slices], dim=1))
            else:
                attn_list = list(attention_scores)
                if len(attn_list) != len(slices):
                    raise ValueError(
                        f"attention_scores list length ({len(attn_list)}) != slices ({len(slices)})."
                    )
                attn_chunks = [
                    reduce_attention_scores(
                        a,
                        batch_size=batch_size,
                        seq_len=s.num_tokens,
                        device=device,
                    )
                    for a, s in zip(attn_list, slices, strict=True)
                ]

        # Normalize optional query embeddings (B, Q, D)
        q_norm: torch.Tensor | None = None
        if query_embeddings is not None:
            qb, _, qd = validate_vision_tokens(query_embeddings)
            if qb != batch_size or qd != hidden_dim:
                raise ValueError(
                    f"query_embeddings shape {tuple(query_embeddings.shape)} incompatible with "
                    f"(B={batch_size}, D={hidden_dim})."
                )
            q_norm = F.normalize(
                query_embeddings.to(device=device, dtype=torch.float32), p=2, dim=-1
            )

        # 1. Per-slice spectral entropy, spatial variation, and pooled descriptors
        spectral_vals: list[float] = []
        spatial_vals: list[float] = []
        pooled_dirs: list[torch.Tensor] = []  # each (B, D) unit vector
        raw_query_rel: list[float] = []
        has_query_signal = attn_chunks is not None or q_norm is not None

        for idx, (chunk, spec) in enumerate(zip(chunks, slices, strict=True)):
            x_fp32 = chunk.float()
            spectral_vals.append(_compute_spectral_entropy(x_fp32))
            spatial_vals.append(_compute_spatial_variation(x_fp32, spec.spatial_shape))

            # Pooled slice descriptor for inter-slice novelty
            mean_vec = x_fp32.mean(dim=1)  # (B, D)
            pooled_dirs.append(F.normalize(mean_vec, p=2, dim=-1, eps=1e-6))

            if attn_chunks is not None:
                # Mean attention intensity per visual token (density rather than raw sum)
                raw_query_rel.append(float(attn_chunks[idx].mean().item()))
            elif q_norm is not None:
                x_u = F.normalize(x_fp32, p=2, dim=-1, eps=1e-6)
                sim_q = torch.bmm(q_norm, x_u.transpose(1, 2))  # (B, Q, N_i)
                # Top-quarter patch match captures localized text-to-image relevance cleanly
                top_q = max(1, spec.num_tokens // 4)
                top_match = torch.topk(sim_q, k=top_q, dim=-1).values.mean().item()
                raw_query_rel.append(max(0.0, float(top_match)))
            else:
                raw_query_rel.append(0.0)

        # Normalize query relevance into [0, 1] across slices when query signal is present
        query_vals = [0.0] * len(slices)
        if has_query_signal:
            q_min = min(raw_query_rel)
            q_max = max(raw_query_rel)
            if q_max - q_min > 1e-8:
                query_vals = [(v - q_min) / (q_max - q_min) for v in raw_query_rel]
            else:
                query_vals = [0.5] * len(slices)

        # 2. Inter-slice novelty / duplicate-frame suppression
        novelty_vals = self._compute_inter_slice_novelty(pooled_dirs)

        # 3. Composite complexity & capacity weights
        cfg = self.config
        w_spec = cfg.spectral_weight
        w_spat = cfg.spatial_weight
        w_nov = cfg.novelty_weight if len(slices) > 1 else 0.0
        w_qry = cfg.query_weight if has_query_signal else 0.0
        w_total = w_spec + w_spat + w_nov + w_qry
        if w_total <= 0.0:
            w_spec, w_total = 1.0, 1.0

        complexities: list[float] = []
        capacity_weights: list[float] = []
        lower_bounds: list[int] = []
        upper_bounds: list[int] = []

        for idx, spec in enumerate(slices):
            comp = (
                w_spec * spectral_vals[idx]
                + w_spat * spatial_vals[idx]
                + w_nov * novelty_vals[idx]
                + w_qry * query_vals[idx]
            ) / w_total
            comp = max(0.0, min(1.0, comp))
            complexities.append(comp)

            cap_w = (float(spec.num_tokens) ** cfg.area_exponent) * (
                (cfg.complexity_floor + comp) ** cfg.entropy_exponent
            )
            capacity_weights.append(cap_w)

            ratio_floor = (
                cfg.thumbnail_min_keep_ratio if spec.is_thumbnail else cfg.min_keep_ratio_per_slice
            )
            upper = spec.max_tokens if spec.max_tokens is not None else spec.num_tokens
            floor_tokens = max(spec.min_tokens, math.ceil(spec.num_tokens * ratio_floor))
            lower_bounds.append(min(upper, floor_tokens))
            upper_bounds.append(upper)

        # If sum(lower_bounds) > target_total, relax ratio floors down to hard spec.min_tokens
        if sum(lower_bounds) > target_total:
            lower_bounds = [s.min_tokens for s in slices]

        allocations = waterfill_integer_allocation(
            weights=capacity_weights,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            target_total=target_total,
        )

        metrics = tuple(
            SliceComplexityMetrics(
                slice_id=spec.slice_id,
                image_index=spec.image_index,
                num_tokens=spec.num_tokens,
                spectral_entropy=spectral_vals[i],
                spatial_variation=spatial_vals[i],
                inter_slice_novelty=novelty_vals[i],
                query_relevance=query_vals[i],
                complexity_score=complexities[i],
                allocated_tokens=allocations[i],
                keep_ratio=allocations[i] / float(spec.num_tokens),
            )
            for i, spec in enumerate(slices)
        )

        total_alloc = sum(allocations)
        return BudgetAllocationResult(
            allocations=tuple(allocations),
            total_original_tokens=total_original,
            total_allocated_tokens=total_alloc,
            overall_keep_ratio=total_alloc / float(total_original),
            slice_metrics=metrics,
        )

    def _compute_inter_slice_novelty(self, pooled_dirs: Sequence[torch.Tensor]) -> list[float]:
        """Compute per-slice novelty in ``[0, 1]`` using thresholded inter-slice cosine."""
        num_slices = len(pooled_dirs)
        if num_slices <= 1:
            return [1.0] * num_slices

        # Stack to (B, M, D) and compute mean cosine matrix across batch -> (M, M) on CPU once
        stacked = torch.stack(list(pooled_dirs), dim=1)  # (B, M, D)
        sim_mat_cpu = (
            torch.bmm(stacked, stacked.transpose(1, 2)).mean(dim=0).clamp(-1.0, 1.0).detach().cpu()
        )

        thresh = self.config.novelty_threshold
        denom = max(1.0 - thresh, 1e-6)
        novelties: list[float] = []
        for i in range(num_slices):
            if self.config.causal_novelty:
                if i == 0:
                    novelties.append(1.0)
                    continue
                max_sim = float(sim_mat_cpu[i, :i].max().item())
            else:
                others = [float(sim_mat_cpu[i, j].item()) for j in range(num_slices) if j != i]
                max_sim = max(others)

            excess = max(0.0, min(1.0, (max_sim - thresh) / denom))
            novelties.append(1.0 - excess)
        return novelties


@dataclass(frozen=True)
class MultiSlicePruningOutput:
    """Output returned by ``MultiSliceVisionPruner`` across heterogeneous visual slices."""

    pruning_output: PruningOutput
    allocation: BudgetAllocationResult
    output_slice_spans: tuple[tuple[int, int], ...]


class MultiSliceVisionPruner:
    """End-to-end dynamic budget allocator + per-slice vision token pruner (default ``DivMerge``)."""

    def __init__(
        self,
        pruner: BaseVisionTokenPruner | None = None,
        allocator: EntropyDynamicBudgetAllocator | None = None,
    ) -> None:
        self.pruner: BaseVisionTokenPruner = pruner if pruner is not None else DivMergePruner()
        self.allocator: EntropyDynamicBudgetAllocator = (
            allocator if allocator is not None else EntropyDynamicBudgetAllocator()
        )

    def prune_slices(
        self,
        tokens: torch.Tensor | Sequence[torch.Tensor],
        slices: Sequence[VisualSliceSpec],
        total_budget: int | TokenBudget,
        *,
        attention_scores: torch.Tensor | Sequence[torch.Tensor] | None = None,
        query_embeddings: torch.Tensor | None = None,
        prior_token_weights: torch.Tensor | None = None,
    ) -> MultiSlicePruningOutput:
        """Allocate dynamic per-slice budgets and compress every slice into a packed tensor."""
        chunks, batch_size, _, device, _ = _split_packed_tokens(tokens, slices)
        total_original = sum(s.num_tokens for s in slices)

        allocation = self.allocator.allocate(
            chunks,
            slices,
            total_budget,
            attention_scores=attention_scores,
            query_embeddings=query_embeddings,
        )

        # Split attention scores per slice
        attn_chunks: list[torch.Tensor | None] = [None] * len(slices)
        if attention_scores is not None:
            if isinstance(attention_scores, torch.Tensor):
                reduced = reduce_attention_scores(
                    attention_scores,
                    batch_size=batch_size,
                    seq_len=total_original,
                    device=device,
                )
                attn_chunks = list(torch.split(reduced, [s.num_tokens for s in slices], dim=1))
            else:
                attn_chunks = list(attention_scores)

        # Split optional prior_token_weights per slice
        prior_chunks: list[torch.Tensor | None] = [None] * len(slices)
        if prior_token_weights is not None:
            if prior_token_weights.shape != (batch_size, total_original):
                raise ValueError(
                    f"prior_token_weights shape {tuple(prior_token_weights.shape)} must match "
                    f"(B, N_total)=({batch_size}, {total_original})."
                )
            prior_chunks = list(
                torch.split(prior_token_weights, [s.num_tokens for s in slices], dim=1)
            )

        out_tokens_list: list[torch.Tensor] = []
        out_indices_list: list[torch.Tensor] = []
        out_weights_list: list[torch.Tensor] = []
        out_merge_maps: list[torch.Tensor] = []
        out_spans: list[tuple[int, int]] = []

        in_offset = 0
        out_offset = 0
        merged_total_avg = 0.0

        for spec, chunk, k_slice, attn_s, prior_s in zip(
            slices, chunks, allocation.allocations, attn_chunks, prior_chunks, strict=True
        ):
            slice_budget = TokenBudget(
                keep_ratio=k_slice / float(spec.num_tokens),
                min_tokens=k_slice,
                max_tokens=k_slice,
            )
            if isinstance(self.pruner, DivMergePruner):
                res = self.pruner.prune(
                    chunk,
                    slice_budget,
                    attention_scores=attn_s,
                    spatial_shape=spec.spatial_shape,
                    prior_token_weights=prior_s,
                )
            else:
                res = self.pruner.prune(
                    chunk,
                    slice_budget,
                    attention_scores=attn_s,
                    spatial_shape=spec.spatial_shape,
                )
                if prior_s is not None:
                    # Carry forward prior weights on surviving anchors for non-merging pruners
                    carried_w = torch.gather(
                        prior_s.to(device=device, dtype=torch.float32), 1, res.kept_indices
                    )
                    res = PruningOutput(
                        tokens=res.tokens,
                        kept_indices=res.kept_indices,
                        token_weights=carried_w,
                        merge_map=res.merge_map,
                        stats=res.stats,
                    )

            k_actual = int(res.tokens.shape[1])
            out_tokens_list.append(res.tokens)
            out_indices_list.append(res.kept_indices + in_offset)
            out_weights_list.append(res.token_weights)
            if res.merge_map is not None:
                remapped = torch.where(
                    res.merge_map >= 0,
                    res.merge_map + out_offset,
                    torch.full_like(res.merge_map, -1),
                )
                out_merge_maps.append(remapped)

            out_spans.append((out_offset, out_offset + k_actual))
            in_offset += spec.num_tokens
            out_offset += k_actual
            merged_total_avg += float(res.stats.get("merged_tokens_avg", 0.0))

        packed_tokens = torch.cat(out_tokens_list, dim=1)
        packed_indices = torch.cat(out_indices_list, dim=1)
        packed_weights = torch.cat(out_weights_list, dim=1)
        packed_merge_map = (
            torch.cat(out_merge_maps, dim=1) if len(out_merge_maps) == len(slices) else None
        )

        packed_out = PruningOutput(
            tokens=packed_tokens,
            kept_indices=packed_indices,
            token_weights=packed_weights,
            merge_map=packed_merge_map,
            stats={
                "original_tokens": float(total_original),
                "kept_tokens": float(out_offset),
                "compression_ratio": out_offset / float(total_original),
                "token_reduction_pct": (1.0 - out_offset / float(total_original)) * 100.0,
                "merged_tokens_avg": merged_total_avg,
                "num_slices": float(len(slices)),
            },
        )
        return MultiSlicePruningOutput(
            pruning_output=packed_out,
            allocation=allocation,
            output_slice_spans=tuple(out_spans),
        )


@dataclass(frozen=True)
class MultiSliceVisualWorkload:
    """Deterministic heterogeneous multi-image visual workload for evaluation and TDD."""

    tokens: torch.Tensor  # (B, N_total, D)
    slices: tuple[VisualSliceSpec, ...]
    attention_scores: torch.Tensor  # (B, N_total)
    probe_queries: torch.Tensor  # (B, Q, D)
    foreground_mask: torch.Tensor  # (N_total,) bool
    slice_roles: tuple[
        str, ...
    ]  # e.g. ("dense_document", "sparse_slide", "duplicate_frame", "dense_code")


def generate_multi_image_workload(
    *,
    batch_size: int = 1,
    hidden_dim: int = 128,
    dense_grid: tuple[int, int] = (12, 12),
    sparse_grid: tuple[int, int] = (12, 12),
    compact_grid: tuple[int, int] = (8, 8),
    num_probe_queries: int = 24,
    seed: int = 42,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> MultiSliceVisualWorkload:
    """Generate a reproducible 4-slice heterogeneous multi-image visual workload.

    Slices:
      0. ``dense_document``: Rich multi-region document/chart page (~60% active diverse foreground,
         high spectral entropy + high 2D spatial variation).
      1. ``sparse_slide``: Minimalist presentation slide (~94% uniform low-frequency canvas + 1
         small corner badge, very low spectral entropy & spatial variation).
      2. ``duplicate_frame``: Near-duplicate frame of ``sparse_slide`` (tiny noise perturbation,
         high inter-slice cosine similarity -> low novelty).
      3. ``dense_code``: Compact high-density code/table crop (~70% diverse foreground tokens,
         high spatial contrast + strong cross-modal query focus).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Construct orthogonal semantic basis shared across slices
    num_basis = min(hidden_dim, 64)
    raw_basis = torch.randn((num_basis, hidden_dim), generator=gen)
    q_basis, _ = torch.linalg.qr(raw_basis.T)
    basis = q_basis.T  # (num_basis, D)

    def _make_dense_slice(
        grid: tuple[int, int],
        basis_offset: int,
        fg_density: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, w = grid
        n = h * w
        fg = torch.zeros((h, w), dtype=torch.bool)
        # Checkerboard / multi-panel dense semantic regions covering ~fg_density of patches
        margin = 1 if min(h, w) >= 6 else 0
        fg[margin : h - margin, margin : w - margin] = True
        if fg_density < 0.65 and h >= 8 and w >= 8:
            # Carve a narrow gutter between panels
            fg[h // 2, :] = False
            fg[:, w // 2] = False
        flat_fg = fg.reshape(-1)

        bg_proto = basis[basis_offset % num_basis]
        detail_pool = basis[(basis_offset + 1) % num_basis :]
        if detail_pool.shape[0] < 16:
            detail_pool = basis

        batch_seqs: list[torch.Tensor] = []
        batch_attns: list[torch.Tensor] = []
        for _ in range(batch_size):
            seq = torch.zeros((n, hidden_dim), dtype=torch.float32)
            attn_logits = torch.full((n,), -1.8, dtype=torch.float32)
            noise = F.normalize(torch.randn((n, hidden_dim), generator=gen), p=2, dim=-1)

            bg_mask = ~flat_fg
            if bg_mask.any():
                seq[bg_mask] = 0.9 * F.normalize(
                    bg_proto.unsqueeze(0) + 0.05 * noise[bg_mask], p=2, dim=-1
                )

            fg_idx = torch.nonzero(flat_fg, as_tuple=False).squeeze(-1)
            for local_i, patch_i in enumerate(fg_idx.tolist()):
                c0 = detail_pool[(local_i * 3) % detail_pool.shape[0]]
                c1 = detail_pool[(local_i * 7 + 5) % detail_pool.shape[0]]
                vec = 0.70 * c0 + 0.55 * c1 + 0.25 * noise[patch_i]
                seq[patch_i] = 1.65 * F.normalize(vec, p=2, dim=-1)
                attn_logits[patch_i] = 1.6 + 0.25 * float(torch.randn((1,), generator=gen).item())
            batch_seqs.append(seq)
            batch_attns.append(attn_logits)
        return torch.stack(batch_seqs, dim=0), torch.stack(batch_attns, dim=0), flat_fg

    def _make_sparse_slice(
        grid: tuple[int, int],
        bg_idx: int,
        badge_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, w = grid
        n = h * w
        fg = torch.zeros((h, w), dtype=torch.bool)
        # Tiny 2x2 badge in top-left corner (~3% of patches)
        bh = min(2, h)
        bw = min(2, w)
        fg[:bh, :bw] = True
        flat_fg = fg.reshape(-1)

        bg_proto = basis[bg_idx % num_basis]
        badge_proto = basis[badge_idx % num_basis]
        batch_seqs: list[torch.Tensor] = []
        batch_attns: list[torch.Tensor] = []
        for _ in range(batch_size):
            noise = F.normalize(torch.randn((n, hidden_dim), generator=gen), p=2, dim=-1)
            seq = 0.95 * F.normalize(bg_proto.unsqueeze(0) + 0.03 * noise, p=2, dim=-1)
            attn_logits = torch.full((n,), -2.5, dtype=torch.float32)
            seq[flat_fg] = 1.25 * F.normalize(
                badge_proto.unsqueeze(0) + 0.12 * noise[flat_fg], p=2, dim=-1
            )
            attn_logits[flat_fg] = -0.3
            batch_seqs.append(seq)
            batch_attns.append(attn_logits)
        return torch.stack(batch_seqs, dim=0), torch.stack(batch_attns, dim=0), flat_fg

    s0_tok, s0_att, s0_fg = _make_dense_slice(dense_grid, basis_offset=0, fg_density=0.60)
    s1_tok, s1_att, s1_fg = _make_sparse_slice(sparse_grid, bg_idx=24, badge_idx=25)
    # Near-duplicate frame of sparse slide (tiny perturbation -> cosine > 0.99)
    dup_noise = 0.02 * F.normalize(torch.randn(s1_tok.shape, generator=gen), p=2, dim=-1)
    s2_tok = s1_tok + dup_noise
    s2_att = s1_att - 0.5
    s2_fg = torch.zeros_like(s1_fg)  # Duplicate frame adds no new foreground info
    s3_tok, s3_att, s3_fg = _make_dense_slice(compact_grid, basis_offset=28, fg_density=0.70)
    s3_att = s3_att + 0.4  # Strong task relevance on dense code/table crop

    slices = (
        VisualSliceSpec("slice0_dense_doc", 0, dense_grid[0] * dense_grid[1], dense_grid),
        VisualSliceSpec("slice1_sparse_slide", 1, sparse_grid[0] * sparse_grid[1], sparse_grid),
        VisualSliceSpec("slice2_dup_frame", 2, sparse_grid[0] * sparse_grid[1], sparse_grid),
        VisualSliceSpec("slice3_dense_code", 3, compact_grid[0] * compact_grid[1], compact_grid),
    )
    tokens = torch.cat([s0_tok, s1_tok, s2_tok, s3_tok], dim=1)
    attn_logits = torch.cat([s0_att, s1_att, s2_att, s3_att], dim=1)
    attn_probs = torch.softmax(attn_logits, dim=-1)
    foreground_mask = torch.cat([s0_fg, s1_fg, s2_fg, s3_fg], dim=0)

    # Probe queries targeting foreground details across the information-rich slices
    fg_positions = torch.nonzero(foreground_mask, as_tuple=False).squeeze(-1)
    queries_list: list[torch.Tensor] = []
    for b in range(batch_size):
        q_rows: list[torch.Tensor] = []
        for q_i in range(num_probe_queries):
            pick = int(fg_positions[(q_i * 11 + 3) % fg_positions.numel()].item())
            q_vec = F.normalize(tokens[b, pick], p=2, dim=-1) * 32.0
            q_rows.append(q_vec)
        queries_list.append(torch.stack(q_rows, dim=0))
    probe_queries = torch.stack(queries_list, dim=0)

    return MultiSliceVisualWorkload(
        tokens=tokens.to(device=device, dtype=dtype),
        slices=slices,
        attention_scores=attn_probs.to(device=device, dtype=torch.float32),
        probe_queries=probe_queries.to(device=device, dtype=dtype),
        foreground_mask=foreground_mask,
        slice_roles=("dense_document", "sparse_slide", "duplicate_frame", "dense_code"),
    )
