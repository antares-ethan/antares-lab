"""Configuration and result dataclasses for Layer-Skip Self-Speculative Decoding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

DraftMode = Literal["early_exit", "selective_skip"]


@dataclass(frozen=True)
class LayerSkipSpecConfig:
    """Architecture configuration for a Layer-Skip Self-Speculative causal LM.

    Supports two zero-auxiliary-model drafting regimes:
    - ``"early_exit"`` (LayerSkip style): draft tokens exit after the first
      ``exit_layer`` blocks, reusing both early-layer KV caches and exit hidden
      states during parallel verification through layers ``exit_layer .. num_layers - 1``.
    - ``"selective_skip"`` (Draft & Verify style): draft skips an arbitrary subset
      ``skip_layers`` of intermediate transformer blocks and verifies all ``K``
      draft tokens in parallel on the full target stack.
    """

    vocab_size: int = 512
    hidden_dim: int = 128
    num_layers: int = 8
    num_heads: int = 4
    num_kv_heads: int | None = None
    head_dim: int | None = None
    ffn_dim: int | None = None
    max_seq_len: int = 1024
    exit_layer: int = 3
    draft_mode: DraftMode = "early_exit"
    skip_layers: tuple[int, ...] = ()
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size < 4:
            raise ValueError(f"vocab_size must be >= 4, got {self.vocab_size}")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.num_layers < 2:
            raise ValueError(f"num_layers must be >= 2 for layer skipping, got {self.num_layers}")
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
        if self.draft_mode not in ("early_exit", "selective_skip"):
            raise ValueError(
                f"draft_mode must be 'early_exit' or 'selective_skip', got {self.draft_mode!r}"
            )
        if self.draft_mode == "early_exit":
            if not (1 <= self.exit_layer < self.num_layers):
                raise ValueError(
                    f"exit_layer must satisfy 1 <= exit_layer < num_layers ({self.num_layers}), "
                    f"got {self.exit_layer}"
                )
        else:
            if not self.skip_layers:
                raise ValueError("skip_layers must be non-empty when draft_mode='selective_skip'.")
            if any(idx < 0 or idx >= self.num_layers for idx in self.skip_layers):
                raise ValueError(
                    f"All skip_layers indices must lie in [0, {self.num_layers - 1}], "
                    f"got {self.skip_layers}."
                )
            if len(set(self.skip_layers)) != len(self.skip_layers):
                raise ValueError(f"skip_layers must not contain duplicates: {self.skip_layers}")
            if len(self.skip_layers) >= self.num_layers:
                raise ValueError("Cannot skip all transformer layers during drafting.")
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
    def draft_active_layers(self) -> tuple[int, ...]:
        """Ordered layer indices executed during each draft step."""
        if self.draft_mode == "early_exit":
            return tuple(range(self.exit_layer))
        skipped = set(self.skip_layers)
        return tuple(i for i in range(self.num_layers) if i not in skipped)

    @property
    def draft_layer_ratio(self) -> float:
        """Fraction of total transformer blocks executed per draft step."""
        return len(self.draft_active_layers) / float(self.num_layers)

    @property
    def skip_ratio(self) -> float:
        """Fraction of transformer blocks skipped during drafting."""
        return 1.0 - self.draft_layer_ratio


@dataclass(frozen=True)
class SpeculativeDecodeConfig:
    """Decoding hyperparameters for Layer-Skip Self-Speculative Decoding."""

    gamma: int = 4
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float = 1.0
    eos_token_id: int | None = None
    adaptive_gamma: bool = False
    min_gamma: int = 1
    max_gamma: int = 8
    early_exit_confidence_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {self.gamma}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1 when specified, got {self.top_k}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must lie in (0, 1], got {self.top_p}")
        if self.min_gamma < 1 or self.max_gamma < self.min_gamma:
            raise ValueError(
                f"Invalid adaptive gamma range: min_gamma={self.min_gamma}, max_gamma={self.max_gamma}"
            )
        if self.adaptive_gamma and not (self.min_gamma <= self.gamma <= self.max_gamma):
            raise ValueError(
                f"Initial gamma ({self.gamma}) must lie in [min_gamma, max_gamma] "
                f"([{self.min_gamma}, {self.max_gamma}])."
            )
        if self.early_exit_confidence_threshold is not None and not (
            0.0 <= self.early_exit_confidence_threshold <= 1.0
        ):
            raise ValueError(
                "early_exit_confidence_threshold must lie in [0, 1], "
                f"got {self.early_exit_confidence_threshold}"
            )


@dataclass(frozen=True)
class VerificationStepResult:
    """Outcome of one lossless speculative verification round."""

    accepted_tokens: torch.Tensor
    num_drafted: int
    num_accepted_draft: int
    emitted_count: int
    all_accepted: bool
    bonus_token_used: bool
    rejection_position: int | None


@dataclass(frozen=True)
class SpeculativeStats:
    """Aggregated telemetry from a self-speculative generation run."""

    prompt_tokens: int
    generated_tokens: int
    total_drafted: int
    total_accepted_draft: int
    verification_rounds: int
    draft_layer_evals: int
    verify_layer_evals: int
    vanilla_equivalent_layer_evals: int
    accepted_per_round: tuple[int, ...] = field(default_factory=tuple)

    @property
    def acceptance_rate(self) -> float:
        if self.total_drafted == 0:
            return 0.0
        return self.total_accepted_draft / float(self.total_drafted)

    @property
    def mean_tokens_per_round(self) -> float:
        if self.verification_rounds == 0:
            return 0.0
        return self.generated_tokens / float(self.verification_rounds)

    @property
    def total_layer_evals(self) -> int:
        return self.draft_layer_evals + self.verify_layer_evals

    @property
    def layer_eval_ratio(self) -> float:
        """Ratio of sequential layer-step calls vs vanilla decoding (<1 saves steps)."""
        if self.vanilla_equivalent_layer_evals == 0:
            return 1.0
        return self.total_layer_evals / float(self.vanilla_equivalent_layer_evals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "total_drafted": self.total_drafted,
            "total_accepted_draft": self.total_accepted_draft,
            "verification_rounds": self.verification_rounds,
            "acceptance_rate": round(self.acceptance_rate, 6),
            "mean_tokens_per_round": round(self.mean_tokens_per_round, 6),
            "draft_layer_evals": self.draft_layer_evals,
            "verify_layer_evals": self.verify_layer_evals,
            "vanilla_equivalent_layer_evals": self.vanilla_equivalent_layer_evals,
            "layer_eval_ratio": round(self.layer_eval_ratio, 6),
        }


@dataclass(frozen=True)
class SpeculativeGenerationResult:
    """Full output of vanilla or self-speculative generation."""

    token_ids: torch.Tensor
    generated_ids: torch.Tensor
    stats: SpeculativeStats
