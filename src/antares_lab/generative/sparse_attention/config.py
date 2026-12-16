"""Configuration and structured outputs for Native Sparse Attention (NSA)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

CompressMode = Literal["mlp_residual", "mlp", "mean"]


@dataclass(frozen=True)
class NSAConfig:
    """Configuration for three-branch Native Sparse Attention (NSA).

    Follows the hardware-aligned hierarchical sparse attention formulation
    (Yuan et al., 2025):
      1. Compressed coarse branch: block length ``compress_block_size`` (l),
         sliding stride ``compress_stride`` (d).
      2. Selected fine block branch: block length ``select_block_size`` (l'),
         top-n blocks ``num_selected_blocks`` (n) shared across GQA query heads,
         always retaining ``num_initial_blocks`` anchor blocks and
         ``num_local_blocks`` local blocks.
      3. Sliding window branch: local causal window ``window_size`` (w).
      4. Query/token-dependent sigmoid gate fusion across all three branches.
    """

    hidden_dim: int = 256
    num_heads: int = 8
    num_kv_heads: int = 2
    head_dim: int | None = None
    compress_block_size: int = 32
    compress_stride: int = 16
    select_block_size: int = 64
    num_selected_blocks: int = 16
    num_initial_blocks: int = 1
    num_local_blocks: int = 2
    window_size: int = 512
    compress_mode: CompressMode = "mlp_residual"
    compress_mlp_hidden_mult: int = 1
    gate_hidden_dim: int | None = None
    use_branch_specific_kv: bool = True
    query_chunk_size: int = 128
    dropout: float = 0.0
    bias: bool = False

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}.")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}.")
        if self.num_kv_heads <= 0 or self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_kv_heads ({self.num_kv_heads}) must be positive and divide "
                f"num_heads ({self.num_heads})."
            )
        if self.head_dim is None:
            if self.hidden_dim % self.num_heads != 0:
                raise ValueError(
                    f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads "
                    f"({self.num_heads}) when head_dim is not set."
                )
        elif self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}.")

        if self.compress_block_size <= 0:
            raise ValueError(
                f"compress_block_size must be positive, got {self.compress_block_size}."
            )
        if self.compress_stride <= 0 or self.compress_stride > self.compress_block_size:
            raise ValueError(
                f"compress_stride ({self.compress_stride}) must lie in "
                f"[1, compress_block_size={self.compress_block_size}]."
            )
        if self.select_block_size <= 0:
            raise ValueError(f"select_block_size must be positive, got {self.select_block_size}.")
        if self.num_initial_blocks < 0:
            raise ValueError(
                f"num_initial_blocks must be non-negative, got {self.num_initial_blocks}."
            )
        if self.num_local_blocks < 0:
            raise ValueError(f"num_local_blocks must be non-negative, got {self.num_local_blocks}.")
        min_required = self.num_initial_blocks + self.num_local_blocks
        if self.num_selected_blocks <= 0 or self.num_selected_blocks < min_required:
            raise ValueError(
                f"num_selected_blocks ({self.num_selected_blocks}) must be positive and "
                f">= num_initial_blocks + num_local_blocks ({min_required})."
            )
        if self.window_size <= 0:
            raise ValueError(f"window_size must be positive, got {self.window_size}.")
        if self.compress_mode not in ("mlp_residual", "mlp", "mean"):
            raise ValueError(
                f"compress_mode must be 'mlp_residual', 'mlp', or 'mean', got {self.compress_mode!r}."
            )
        if self.compress_mlp_hidden_mult <= 0:
            raise ValueError(
                f"compress_mlp_hidden_mult must be positive, got {self.compress_mlp_hidden_mult}."
            )
        if self.gate_hidden_dim is not None and self.gate_hidden_dim <= 0:
            raise ValueError(f"gate_hidden_dim must be positive, got {self.gate_hidden_dim}.")
        if self.query_chunk_size <= 0:
            raise ValueError(f"query_chunk_size must be positive, got {self.query_chunk_size}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}.")

    @property
    def resolved_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        return self.hidden_dim // self.num_heads

    @property
    def gqa_group_size(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def num_dynamic_selected_blocks(self) -> int:
        return self.num_selected_blocks - self.num_initial_blocks - self.num_local_blocks


@dataclass(frozen=True)
class NSASparsityStats:
    """Analytical per-query active KV accounting for NSA vs dense causal attention."""

    seq_len: int
    dense_causal_pairs_per_query: float
    compressed_kv_tokens_avg: float
    selected_kv_tokens_avg: float
    sliding_kv_tokens_avg: float
    total_effective_kv_tokens_avg: float
    density_ratio: float
    kv_reduction_factor: float


@dataclass
class NSAOutput:
    """Structured output returned by :class:`NSACoreAttention` and :class:`NativeSparseAttention`."""

    output: torch.Tensor
    gates: torch.Tensor | None = None
    branch_outputs: dict[str, torch.Tensor] | None = None
    selected_block_indices: torch.Tensor | None = None
    selected_valid_mask: torch.Tensor | None = None
    compression_probs: torch.Tensor | None = None
    sparsity_stats: NSASparsityStats | None = None
