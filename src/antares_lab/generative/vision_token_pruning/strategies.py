"""Vectorized training-free vision token pruning & residual merging strategies."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from antares_lab.generative.vision_token_pruning.base import (
    BaseVisionTokenPruner,
    PruningOutput,
    TokenBudget,
    build_drop_merge_map,
    build_identity_output,
    gather_tokens_by_indices,
    reduce_attention_scores,
    validate_vision_tokens,
)


def _minmax_normalize(scores: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize ``(B, N)`` tensor per batch item to ``[0, 1]`` with safe constant handling."""
    s_min = scores.amin(dim=-1, keepdim=True)
    s_max = scores.amax(dim=-1, keepdim=True)
    span = s_max - s_min
    is_flat = span <= eps
    normalized = (scores - s_min) / span.clamp_min(eps)
    return torch.where(is_flat, torch.full_like(normalized, 0.5), normalized)


def _select_topk_sorted(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Select top-``k`` indices per batch item and restore ascending spatial order."""
    topk_idx = torch.topk(scores, k=k, dim=-1, largest=True, sorted=False).indices
    return torch.sort(topk_idx, dim=-1).values


def _make_prune_only_output(
    tokens: torch.Tensor,
    kept_indices: torch.Tensor,
    seq_len: int,
) -> PruningOutput:
    batch_size, kept_k = kept_indices.shape
    kept_tokens = gather_tokens_by_indices(tokens, kept_indices)
    weights = torch.ones((batch_size, kept_k), device=tokens.device, dtype=torch.float32)
    merge_map = build_drop_merge_map(kept_indices, seq_len=seq_len)
    return PruningOutput(
        tokens=kept_tokens,
        kept_indices=kept_indices,
        token_weights=weights,
        merge_map=merge_map,
        stats={
            "original_tokens": float(seq_len),
            "kept_tokens": float(kept_k),
            "compression_ratio": kept_k / float(seq_len),
            "token_reduction_pct": (1.0 - kept_k / float(seq_len)) * 100.0,
            "merged_tokens_avg": 0.0,
        },
    )


class UniformStridePruner(BaseVisionTokenPruner):
    """Spatial/sequence uniform stride downsampling baseline.

    Retains ``K`` evenly spaced visual tokens across ``[0, N - 1]``. When
    ``spatial_shape=(H, W)`` matches ``N`` and ``K`` admits an exact 2D sub-grid
    factorization, selects a balanced 2D lattice; otherwise uses exact-``K``
    strictly-increasing linear stride across sequence order.
    """

    name = "uniform_stride"

    def prune(
        self,
        tokens: torch.Tensor,
        budget: TokenBudget,
        *,
        attention_scores: torch.Tensor | None = None,
        spatial_shape: tuple[int, int] | None = None,
    ) -> PruningOutput:
        batch_size, seq_len, _ = validate_vision_tokens(tokens)
        kept_k = budget.resolve_num_tokens(seq_len)
        if kept_k == seq_len:
            return build_identity_output(tokens)

        device = tokens.device
        if kept_k == 1:
            idx_1d = torch.tensor([seq_len // 2], device=device, dtype=torch.long)
        elif (
            spatial_shape is not None
            and spatial_shape[0] * spatial_shape[1] == seq_len
            and self._try_2d_lattice(spatial_shape, kept_k, device) is not None
        ):
            idx_1d = self._try_2d_lattice(spatial_shape, kept_k, device)
            assert idx_1d is not None
        else:
            # Using floor(x + 0.5) guarantees strict monotonicity whenever K <= N
            # because step = (N - 1) / (K - 1) >= 1.0.
            positions = torch.linspace(0.0, float(seq_len - 1), steps=kept_k, device=device)
            idx_1d = torch.floor(positions + 0.5).to(torch.long)

        kept_indices = idx_1d.unsqueeze(0).expand(batch_size, -1).contiguous()
        return _make_prune_only_output(tokens, kept_indices, seq_len=seq_len)

    @staticmethod
    def _try_2d_lattice(
        spatial_shape: tuple[int, int],
        kept_k: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        height, width = spatial_shape
        if height <= 1 or width <= 1:
            return None
        # Find exact integer (kh, kw) matching aspect ratio with kh * kw == kept_k
        ideal_kh = math.sqrt(kept_k * (height / width))
        best_pair: tuple[int, int] | None = None
        best_err = float("inf")
        for kh in range(1, min(height, kept_k) + 1):
            if kept_k % kh != 0:
                continue
            kw = kept_k // kh
            if kw > width:
                continue
            err = abs(kh - ideal_kh)
            if err < best_err:
                best_err = err
                best_pair = (kh, kw)
        if best_pair is None:
            return None

        kh, kw = best_pair
        rows = (
            torch.tensor([height // 2], device=device, dtype=torch.long)
            if kh == 1
            else torch.floor(
                torch.linspace(0.0, float(height - 1), steps=kh, device=device) + 0.5
            ).to(torch.long)
        )
        cols = (
            torch.tensor([width // 2], device=device, dtype=torch.long)
            if kw == 1
            else torch.floor(
                torch.linspace(0.0, float(width - 1), steps=kw, device=device) + 0.5
            ).to(torch.long)
        )
        grid = rows.unsqueeze(1) * width + cols.unsqueeze(0)
        return grid.reshape(-1)


class NormSaliencyPruner(BaseVisionTokenPruner):
    """L2 feature-norm top-k saliency pruning baseline.

    Retains the ``K`` visual tokens with largest Euclidean activation norm
    ``||x_i||_2``, preserving original ascending sequence order.
    """

    name = "norm_saliency"

    def prune(
        self,
        tokens: torch.Tensor,
        budget: TokenBudget,
        *,
        attention_scores: torch.Tensor | None = None,
        spatial_shape: tuple[int, int] | None = None,
    ) -> PruningOutput:
        _, seq_len, _ = validate_vision_tokens(tokens)
        kept_k = budget.resolve_num_tokens(seq_len)
        if kept_k == seq_len:
            return build_identity_output(tokens)

        norms = torch.linalg.vector_norm(tokens.float(), ord=2, dim=-1)
        kept_indices = _select_topk_sorted(norms, kept_k)
        return _make_prune_only_output(tokens, kept_indices, seq_len=seq_len)


class AttentionSaliencyPruner(BaseVisionTokenPruner):
    """FastV-style query/CLS attention-score top-k pruning.

    Uses explicit query-to-vision ``attention_scores`` when provided by a VLM
    cross-attention or prefill attention layer. When omitted, falls back to a
    lightweight CLS/global-query self-attention proxy over the visual sequence.
    """

    name = "attention_saliency"

    def __init__(self, temperature: float | None = None) -> None:
        self.temperature = temperature

    def prune(
        self,
        tokens: torch.Tensor,
        budget: TokenBudget,
        *,
        attention_scores: torch.Tensor | None = None,
        spatial_shape: tuple[int, int] | None = None,
    ) -> PruningOutput:
        batch_size, seq_len, hidden_dim = validate_vision_tokens(tokens)
        kept_k = budget.resolve_num_tokens(seq_len)
        if kept_k == seq_len:
            return build_identity_output(tokens)

        if attention_scores is not None:
            scores = reduce_attention_scores(
                attention_scores,
                batch_size=batch_size,
                seq_len=seq_len,
                device=tokens.device,
            )
        else:
            # Global-query attention proxy: softmax attention mass from pooled visual query
            x_fp32 = tokens.float()
            scale = self.temperature if self.temperature is not None else math.sqrt(hidden_dim)
            global_query = x_fp32.mean(dim=1, keepdim=True)  # (B, 1, D)
            logits = torch.bmm(global_query, x_fp32.transpose(1, 2)).squeeze(1) / max(scale, 1e-6)
            scores = torch.softmax(logits, dim=-1)

        kept_indices = _select_topk_sorted(scores, kept_k)
        return _make_prune_only_output(tokens, kept_indices, seq_len=seq_len)

    def extra_config(self) -> dict[str, Any]:
        return {"strategy": self.name, "temperature": self.temperature}


class DivMergePruner(BaseVisionTokenPruner):
    """Flagship hybrid Saliency x Cosine-Diversity anchor selection + Residual Token Merging.

    Two-stage training-free compression:
      1. **Saliency x Cosine-Diversity (MMR) Anchor Selection**:
         Balances normalized token saliency (explicit query attention when supplied,
         or intrinsic norm + global distinctiveness otherwise) against maximum cosine
         similarity to already selected anchors and local cluster redundancy density.
         Uses configurable batched MMR rounds (``diversity_block_size``) so anchor
         selection remains fast across MPS and CUDA accelerators.
      2. **Weighted Cosine Residual Token Merging**:
         Computes exact cosine similarity between pruned tokens and kept anchors,
         gating merges at ``merge_threshold``. Redundant pruned tokens above threshold
         are folded into their nearest anchor via normalized weighted averaging,
         preserving visual representation energy, calibration scale, and global semantics
         while tracking exact ``token_weights`` for optional proportional attention.

    Args:
        saliency_weight: Weight ``lambda in [0, 1]`` on saliency vs diversity in MMR.
        merge_threshold: Minimum cosine similarity required to merge a pruned token
            into its nearest anchor (protects distinct anchors from noise).
        merge_alpha: Upper scaling factor in ``(0, 1]`` for residual merge weights.
        diversity_rounds: Target number of vectorized MMR selection rounds when
            ``diversity_block_size`` is ``None`` (keeps accelerator launch overhead
            constant across sequence lengths ``N=576..4096``).
        diversity_block_size: Optional explicit anchors selected per MMR round.
            Set to ``1`` for exact token-by-token sequential MMR; leave ``None`` to
            derive automatically from ``diversity_rounds``.
        density_weight: Fraction of the diversity term allocated to local cluster
            redundancy suppression (prevents intra-round duplicate picks).
    """

    name = "div_merge"

    def __init__(
        self,
        *,
        saliency_weight: float = 0.55,
        merge_threshold: float = 0.35,
        merge_alpha: float = 1.0,
        diversity_rounds: int = 8,
        diversity_block_size: int | None = None,
        density_weight: float = 0.30,
    ) -> None:
        if not (0.0 <= saliency_weight <= 1.0):
            raise ValueError(f"saliency_weight must be in [0, 1], got {saliency_weight}.")
        if not (-1.0 <= merge_threshold < 1.0):
            raise ValueError(f"merge_threshold must be in [-1, 1), got {merge_threshold}.")
        if not (0.0 <= merge_alpha <= 1.0):
            raise ValueError(f"merge_alpha must be in [0, 1], got {merge_alpha}.")
        if diversity_rounds < 1:
            raise ValueError(f"diversity_rounds must be >= 1, got {diversity_rounds}.")
        if diversity_block_size is not None and diversity_block_size < 1:
            raise ValueError(f"diversity_block_size must be >= 1, got {diversity_block_size}.")
        if not (0.0 <= density_weight <= 1.0):
            raise ValueError(f"density_weight must be in [0, 1], got {density_weight}.")

        self.saliency_weight = saliency_weight
        self.merge_threshold = merge_threshold
        self.merge_alpha = merge_alpha
        self.diversity_rounds = diversity_rounds
        self.diversity_block_size = diversity_block_size
        self.density_weight = density_weight

    def prune(
        self,
        tokens: torch.Tensor,
        budget: TokenBudget,
        *,
        attention_scores: torch.Tensor | None = None,
        spatial_shape: tuple[int, int] | None = None,
        prior_token_weights: torch.Tensor | None = None,
    ) -> PruningOutput:
        batch_size, seq_len, hidden_dim = validate_vision_tokens(tokens)
        kept_k = budget.resolve_num_tokens(seq_len)

        prior_w: torch.Tensor | None = None
        if prior_token_weights is not None:
            prior_w = prior_token_weights.to(device=tokens.device, dtype=torch.float32)
            if prior_w.shape != (batch_size, seq_len):
                raise ValueError(
                    f"prior_token_weights shape {tuple(prior_w.shape)} must match "
                    f"(B, N)=({batch_size}, {seq_len})."
                )
            if not torch.isfinite(prior_w).all() or bool((prior_w <= 0.0).any().item()):
                raise ValueError("prior_token_weights must be strictly positive and finite.")

        if kept_k == seq_len:
            out = build_identity_output(tokens)
            if prior_w is not None:
                return PruningOutput(
                    tokens=out.tokens,
                    kept_indices=out.kept_indices,
                    token_weights=prior_w.clone(),
                    merge_map=out.merge_map,
                    stats=out.stats,
                )
            return out

        device = tokens.device
        orig_dtype = tokens.dtype
        x_fp32 = tokens.float()

        # L2-normalized directions (safe against zero-norm tokens)
        norms = torch.linalg.vector_norm(x_fp32, ord=2, dim=-1)  # (B, N)
        x_norm = x_fp32 / norms.unsqueeze(-1).clamp_min(1e-6)  # (B, N, D)

        # Pairwise cosine similarity matrix: use native half/bf16 GEMM on accelerators
        if orig_dtype in (torch.float16, torch.bfloat16) and device.type in ("cuda", "mps"):
            x_gemm = x_norm.to(orig_dtype)
            sim_matrix = torch.bmm(x_gemm, x_gemm.transpose(1, 2)).float().clamp(-1.0, 1.0)
        else:
            sim_matrix = torch.bmm(x_norm, x_norm.transpose(1, 2)).clamp(-1.0, 1.0)

        # Stage 1a: Normalized saliency in [0, 1]
        if attention_scores is not None:
            raw_sal = reduce_attention_scores(
                attention_scores,
                batch_size=batch_size,
                seq_len=seq_len,
                device=device,
            )
            saliency = _minmax_normalize(raw_sal)
        else:
            mean_dir = F.normalize(x_norm.mean(dim=1, keepdim=True), p=2, dim=-1, eps=1e-6)
            distinctiveness = 1.0 - (x_norm * mean_dir).sum(dim=-1)  # (B, N)
            saliency = 0.5 * _minmax_normalize(norms) + 0.5 * _minmax_normalize(distinctiveness)

        # Global cluster redundancy density: mean cosine similarity to all other tokens
        if seq_len > 1:
            local_density = (sim_matrix.sum(dim=-1) - 1.0) / float(seq_len - 1)
        else:
            local_density = torch.zeros((batch_size, seq_len), device=device, dtype=torch.float32)
        density_novelty = 0.5 * (1.0 - local_density)  # [0, 1]

        # Stage 1b: Batched MMR Saliency x Cosine-Diversity anchor selection
        selected_mask = torch.zeros((batch_size, seq_len), device=device, dtype=torch.bool)
        max_sim_to_selected = torch.full(
            (batch_size, seq_len),
            fill_value=-1.0,
            device=device,
            dtype=torch.float32,
        )
        chosen_chunks: list[torch.Tensor] = []

        # Seed round: pick the highest-saliency anchor first to ground MMR
        seed_idx = saliency.argmax(dim=-1, keepdim=True)  # (B, 1)
        chosen_chunks.append(seed_idx)
        selected_mask.scatter_(dim=1, index=seed_idx, value=True)
        seed_sim = torch.gather(
            sim_matrix,
            dim=1,
            index=seed_idx.unsqueeze(-1).expand(-1, -1, seq_len),
        ).squeeze(1)
        max_sim_to_selected = torch.maximum(max_sim_to_selected, seed_sim)

        remaining = kept_k - 1
        block_size = (
            self.diversity_block_size
            if self.diversity_block_size is not None
            else max(1, math.ceil(remaining / self.diversity_rounds))
        )
        div_weight = 1.0 - self.saliency_weight
        neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)

        while remaining > 0:
            step = min(block_size, remaining)
            anchor_novelty = 0.5 * (1.0 - max_sim_to_selected)
            diversity_term = (
                1.0 - self.density_weight
            ) * anchor_novelty + self.density_weight * density_novelty
            mmr_score = self.saliency_weight * saliency + div_weight * diversity_term
            mmr_score = torch.where(selected_mask, neg_inf, mmr_score)

            if step == 1:
                new_idx = mmr_score.argmax(dim=-1, keepdim=True)  # (B, 1)
            else:
                new_idx = torch.topk(mmr_score, k=step, dim=-1, largest=True, sorted=False).indices

            chosen_chunks.append(new_idx)
            selected_mask.scatter_(dim=1, index=new_idx, value=True)

            # Update max similarity against newly selected anchor block in one vectorized op
            new_sims = torch.gather(
                sim_matrix,
                dim=1,
                index=new_idx.unsqueeze(-1).expand(-1, -1, seq_len),
            )  # (B, step, N)
            block_max_sim = new_sims.amax(dim=1)  # (B, N)
            max_sim_to_selected = torch.maximum(max_sim_to_selected, block_max_sim)
            remaining -= step

        kept_indices = torch.sort(torch.cat(chosen_chunks, dim=1), dim=-1).values  # (B, K)

        # Derive pruned indices cleanly via sorting the boolean mask (100% vectorized on MPS/CUDA)
        pruned_count = seq_len - kept_k
        # False (unselected) sorts before True when cast to int8/int32; ascending argsort puts pruned first
        pruned_order = torch.argsort(selected_mask.to(torch.int32), dim=-1, stable=True)
        pruned_indices = torch.sort(pruned_order[:, :pruned_count], dim=-1).values  # (B, M)

        # Stage 2: Weighted Cosine Residual Token Merging
        kept_tokens = gather_tokens_by_indices(x_fp32, kept_indices)  # (B, K, D)
        pruned_tokens = gather_tokens_by_indices(x_fp32, pruned_indices)  # (B, M, D)

        # Reuse precomputed sim_matrix rows for pruned->kept cosine similarity!
        # Gather rows `pruned_indices`, then cols `kept_indices` -> (B, M, K)
        pruned_rows = torch.gather(
            sim_matrix,
            dim=1,
            index=pruned_indices.unsqueeze(-1).expand(-1, -1, seq_len),
        )  # (B, M, N)
        cross_sim = torch.gather(
            pruned_rows,
            dim=2,
            index=kept_indices.unsqueeze(1).expand(-1, pruned_count, -1),
        )  # (B, M, K)

        max_sim, nearest_anchor = cross_sim.max(dim=-1)  # (B, M), (B, M)
        merge_mask = max_sim >= self.merge_threshold
        denom = max(1.0 - self.merge_threshold, 1e-6)
        scaled_sim = ((max_sim - self.merge_threshold) / denom).clamp(0.0, 1.0)
        merge_weights = self.merge_alpha * scaled_sim * merge_mask.to(torch.float32)  # (B, M)

        if prior_w is not None:
            anchor_base_w = torch.gather(prior_w, dim=1, index=kept_indices)  # (B, K)
            pruned_prior_w = torch.gather(prior_w, dim=1, index=pruned_indices)  # (B, M)
            accum_weights = anchor_base_w.clone()
            accum_tokens = kept_tokens * anchor_base_w.unsqueeze(-1)
            effective_merge_w = merge_weights * pruned_prior_w
        else:
            accum_tokens = kept_tokens.clone()  # (B, K, D)
            accum_weights = torch.ones((batch_size, kept_k), device=device, dtype=torch.float32)
            effective_merge_w = merge_weights

        if self.merge_alpha > 0.0:
            weighted_pruned = pruned_tokens * effective_merge_w.unsqueeze(-1)  # (B, M, D)
            anchor_idx_exp = nearest_anchor.unsqueeze(-1).expand(-1, -1, hidden_dim)
            accum_tokens.scatter_add_(dim=1, index=anchor_idx_exp, src=weighted_pruned)
            accum_weights.scatter_add_(dim=1, index=nearest_anchor, src=effective_merge_w)

        merged_tokens = (accum_tokens / accum_weights.unsqueeze(-1).clamp_min(1e-6)).to(orig_dtype)

        # Build complete (B, N) merge assignment map
        merge_map = build_drop_merge_map(kept_indices, seq_len=seq_len)
        pruned_dest = torch.where(
            merge_mask & (self.merge_alpha > 0.0),
            nearest_anchor,
            torch.full_like(nearest_anchor, -1),
        )
        merge_map.scatter_(dim=1, index=pruned_indices, src=pruned_dest)

        merged_tokens_avg = float(
            (merge_mask & (self.merge_alpha > 0.0)).float().sum(dim=-1).mean().item()
        )

        return PruningOutput(
            tokens=merged_tokens,
            kept_indices=kept_indices,
            token_weights=accum_weights,
            merge_map=merge_map,
            stats={
                "original_tokens": float(seq_len),
                "kept_tokens": float(kept_k),
                "compression_ratio": kept_k / float(seq_len),
                "token_reduction_pct": (1.0 - kept_k / float(seq_len)) * 100.0,
                "merged_tokens_avg": merged_tokens_avg,
            },
        )

    def extra_config(self) -> dict[str, Any]:
        return {
            "strategy": self.name,
            "saliency_weight": self.saliency_weight,
            "merge_threshold": self.merge_threshold,
            "merge_alpha": self.merge_alpha,
            "diversity_rounds": self.diversity_rounds,
            "diversity_block_size": self.diversity_block_size,
            "density_weight": self.density_weight,
        }


STRATEGY_REGISTRY: dict[str, type[BaseVisionTokenPruner]] = {
    UniformStridePruner.name: UniformStridePruner,
    NormSaliencyPruner.name: NormSaliencyPruner,
    AttentionSaliencyPruner.name: AttentionSaliencyPruner,
    DivMergePruner.name: DivMergePruner,
}


def build_pruner(name: str, **kwargs: Any) -> BaseVisionTokenPruner:
    """Instantiate a registered vision token pruner by name."""
    key = name.strip().lower()
    if key not in STRATEGY_REGISTRY:
        valid = ", ".join(sorted(STRATEGY_REGISTRY))
        raise ValueError(f"Unknown vision pruner '{name}'. Available: {valid}.")
    return STRATEGY_REGISTRY[key](**kwargs)
