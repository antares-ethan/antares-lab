"""Unified interfaces and budget definitions for training-free vision token pruning."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass(frozen=True)
class TokenBudget:
    """Target token retention budget for visual sequence compression.

    Args:
        keep_ratio: Fraction of visual tokens to retain, in ``(0.0, 1.0]``.
        min_tokens: Lower bound on retained tokens (clamped to sequence length ``N``).
        max_tokens: Optional upper bound on retained tokens.
    """

    keep_ratio: float
    min_tokens: int = 1
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        if not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0.0, 1.0], got {self.keep_ratio}.")
        if self.min_tokens < 1:
            raise ValueError(f"min_tokens must be >= 1, got {self.min_tokens}.")
        if self.max_tokens is not None and self.max_tokens < self.min_tokens:
            raise ValueError(
                f"max_tokens ({self.max_tokens}) must be >= min_tokens ({self.min_tokens})."
            )

    def resolve_num_tokens(self, total_tokens: int) -> int:
        """Resolve exact kept token count ``K`` for a sequence of length ``total_tokens``."""
        if total_tokens < 1:
            raise ValueError(f"total_tokens must be >= 1, got {total_tokens}.")
        if self.keep_ratio == 1.0 and self.max_tokens is None:
            return total_tokens

        target = round(total_tokens * self.keep_ratio)
        lower = min(self.min_tokens, total_tokens)
        upper = min(self.max_tokens, total_tokens) if self.max_tokens is not None else total_tokens
        return max(lower, min(target, upper))


@dataclass(frozen=True)
class PruningOutput:
    """Structured output returned by every vision token pruner.

    Attributes:
        tokens: Compressed visual token tensor of shape ``(B, K, D)``.
        kept_indices: Sorted ascending indices of kept anchor tokens, shape ``(B, K)``.
        token_weights: Effective token multiplicity/mass per kept token, shape ``(B, K)``.
            Equals ``1.0`` for unmerged pruning strategies and ``>= 1.0`` for residual
            merging anchors (usable directly as ``log(token_weights)`` proportional
            attention bias).
        merge_map: Optional assignment map of shape ``(B, N)`` mapping each original token
            position ``0..N-1`` to its retained anchor index ``0..K-1`` or ``-1`` if dropped.
        stats: Lightweight scalar summary metrics (compression ratio, merged token count).
    """

    tokens: torch.Tensor
    kept_indices: torch.Tensor
    token_weights: torch.Tensor
    merge_map: torch.Tensor | None = None
    stats: dict[str, float] = field(default_factory=dict)


def validate_vision_tokens(tokens: torch.Tensor) -> tuple[int, int, int]:
    """Validate shape ``(B, N, D)`` and return ``(batch_size, seq_len, hidden_dim)``."""
    if tokens.ndim != 3:
        raise ValueError(
            f"Expected vision tokens tensor with shape (B, N, D), got {tuple(tokens.shape)}."
        )
    batch_size, seq_len, hidden_dim = tokens.shape
    if batch_size < 1 or seq_len < 1 or hidden_dim < 1:
        raise ValueError(f"All dimensions of tokens must be >= 1, got {tuple(tokens.shape)}.")
    return batch_size, seq_len, hidden_dim


def reduce_attention_scores(
    attention_scores: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize arbitrary attention tensor shapes into per-token saliency ``(B, N)``.

    Accepts:
        - ``(B, N)``: pre-aggregated per-token importance scores.
        - ``(B, Q, N)``: query-to-vision attention averaged over ``Q``.
        - ``(B, H, Q, N)``: multi-head attention averaged over heads ``H`` and queries ``Q``.
    """
    scores = attention_scores.to(device=device, dtype=torch.float32)
    if scores.ndim == 2:
        reduced = scores
    elif scores.ndim == 3:
        reduced = scores.mean(dim=1)
    elif scores.ndim == 4:
        reduced = scores.mean(dim=(1, 2))
    else:
        raise ValueError(
            "attention_scores must have 2, 3, or 4 dimensions ((B, N), (B, Q, N), or "
            f"(B, H, Q, N)); got {tuple(attention_scores.shape)}."
        )

    if reduced.shape != (batch_size, seq_len):
        raise ValueError(
            f"Reduced attention_scores shape {tuple(reduced.shape)} does not match "
            f"(B, N)=({batch_size}, {seq_len})."
        )
    return reduced


def build_identity_output(tokens: torch.Tensor) -> PruningOutput:
    """Zero-overhead passthrough output when ``keep_ratio == 1.0`` (``K == N``)."""
    batch_size, seq_len, _ = validate_vision_tokens(tokens)
    idx = (
        torch.arange(seq_len, device=tokens.device, dtype=torch.long)
        .unsqueeze(0)
        .expand(batch_size, -1)
    )
    weights = torch.ones((batch_size, seq_len), device=tokens.device, dtype=torch.float32)
    return PruningOutput(
        tokens=tokens,
        kept_indices=idx,
        token_weights=weights,
        merge_map=idx.clone(),
        stats={
            "original_tokens": float(seq_len),
            "kept_tokens": float(seq_len),
            "compression_ratio": 1.0,
            "token_reduction_pct": 0.0,
            "merged_tokens_avg": 0.0,
        },
    )


def gather_tokens_by_indices(tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather ``(B, K, D)`` tokens from ``(B, N, D)`` given ``(B, K)`` indices."""
    hidden_dim = tokens.shape[-1]
    expanded = indices.unsqueeze(-1).expand(-1, -1, hidden_dim)
    return torch.gather(tokens, dim=1, index=expanded)


def build_drop_merge_map(
    kept_indices: torch.Tensor,
    seq_len: int,
) -> torch.Tensor:
    """Build ``(B, N)`` map assigning kept positions to ``0..K-1`` and dropped tokens to ``-1``."""
    batch_size, kept_k = kept_indices.shape
    merge_map = torch.full(
        (batch_size, seq_len),
        fill_value=-1,
        device=kept_indices.device,
        dtype=torch.long,
    )
    anchor_ids = (
        torch.arange(kept_k, device=kept_indices.device, dtype=torch.long)
        .unsqueeze(0)
        .expand(batch_size, -1)
    )
    merge_map.scatter_(dim=1, index=kept_indices, src=anchor_ids)
    return merge_map


class BaseVisionTokenPruner(ABC):
    """Abstract base class for training-free multimodal vision token pruning strategies."""

    name: str = "base"

    @abstractmethod
    def prune(
        self,
        tokens: torch.Tensor,
        budget: TokenBudget,
        *,
        attention_scores: torch.Tensor | None = None,
        spatial_shape: tuple[int, int] | None = None,
    ) -> PruningOutput:
        """Compress visual token embeddings ``(B, N, D)`` under ``budget``."""

    def __call__(
        self,
        tokens: torch.Tensor,
        budget: TokenBudget,
        *,
        attention_scores: torch.Tensor | None = None,
        spatial_shape: tuple[int, int] | None = None,
    ) -> PruningOutput:
        return self.prune(
            tokens,
            budget,
            attention_scores=attention_scores,
            spatial_shape=spatial_shape,
        )

    def extra_config(self) -> dict[str, Any]:
        """Return strategy hyperparameters for reproducible logging."""
        return {"strategy": self.name}
