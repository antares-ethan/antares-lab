"""Drop-in PyTorch / HuggingFace VLM vision encoder forward-hook adapter."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle

from antares_lab.generative.vision_token_pruning.base import (
    BaseVisionTokenPruner,
    PruningOutput,
    TokenBudget,
)


class HuggingFaceVisionPrunerHook:
    """Attach any ``BaseVisionTokenPruner`` to a HuggingFace / PyTorch vision encoder or projector.

    Works without forking model code across standard VLM interfaces whose vision tower
    or multimodal projector returns:
      - a plain ``torch.Tensor`` of shape ``(B, N, D)`` (e.g. Qwen2.5-VL merger / projector),
      - a ``tuple`` whose first element is ``(B, N, D)``, or
      - a HuggingFace ``ModelOutput`` dataclass/dict exposing ``last_hidden_state``
        (e.g. SigLIP, CLIP, SmolVLM vision tower).

    Optionally preserves prefix special tokens (such as a leading ``[CLS]`` token) via
    ``preserve_prefix_tokens`` and accepts per-forward external query ``attention_scores``
    via :meth:`set_attention_scores`.
    """

    def __init__(
        self,
        pruner: BaseVisionTokenPruner,
        budget: TokenBudget,
        *,
        preserve_prefix_tokens: int = 0,
        spatial_shape: tuple[int, int] | None = None,
    ) -> None:
        if preserve_prefix_tokens < 0:
            raise ValueError(f"preserve_prefix_tokens must be >= 0, got {preserve_prefix_tokens}.")
        self.pruner = pruner
        self.budget = budget
        self.preserve_prefix_tokens = preserve_prefix_tokens
        self.spatial_shape = spatial_shape

        self._handle: RemovableHandle | None = None
        self._pending_attention_scores: torch.Tensor | None = None
        self._last_output: PruningOutput | None = None
        self.enabled: bool = True

    @property
    def last_output(self) -> PruningOutput | None:
        """Most recent ``PruningOutput`` captured by the hook (for telemetry/Proportional Attn)."""
        return self._last_output

    def set_attention_scores(self, attention_scores: torch.Tensor | None) -> None:
        """Supply external query-to-vision attention scores for the next forward pass."""
        self._pending_attention_scores = attention_scores

    def attach(self, module: nn.Module) -> HuggingFaceVisionPrunerHook:
        """Register the forward hook on ``module`` (vision tower or multimodal projector)."""
        if self._handle is not None:
            raise RuntimeError("Hook is already attached. Call detach() before re-attaching.")
        self._handle = module.register_forward_hook(self._forward_hook)
        return self

    def detach(self) -> None:
        """Remove the forward hook cleanly."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> HuggingFaceVisionPrunerHook:
        return self

    def __exit__(self, *_: object) -> None:
        self.detach()

    def _prune_tensor(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 3:
            return hidden_states

        attn = self._pending_attention_scores
        self._pending_attention_scores = None

        prefix_n = self.preserve_prefix_tokens
        if prefix_n == 0:
            out = self.pruner.prune(
                hidden_states,
                self.budget,
                attention_scores=attn,
                spatial_shape=self.spatial_shape,
            )
            self._last_output = out
            return out.tokens

        if prefix_n >= hidden_states.shape[1]:
            return hidden_states

        prefix = hidden_states[:, :prefix_n, :]
        body = hidden_states[:, prefix_n:, :]
        body_attn = attn[..., prefix_n:] if attn is not None else None
        out = self.pruner.prune(
            body,
            self.budget,
            attention_scores=body_attn,
            spatial_shape=self.spatial_shape,
        )
        # Shift kept indices and prepend prefix weights so telemetry aligns with full sequence
        batch_size = hidden_states.shape[0]
        device = hidden_states.device
        prefix_idx = (
            torch.arange(prefix_n, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        prefix_weights = torch.ones((batch_size, prefix_n), device=device, dtype=torch.float32)
        combined_tokens = torch.cat([prefix, out.tokens], dim=1)
        self._last_output = PruningOutput(
            tokens=combined_tokens,
            kept_indices=torch.cat([prefix_idx, out.kept_indices + prefix_n], dim=1),
            token_weights=torch.cat([prefix_weights, out.token_weights], dim=1),
            merge_map=out.merge_map,
            stats=dict(out.stats),
        )
        return combined_tokens

    def _forward_hook(
        self,
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        output: Any,
    ) -> Any:
        if not self.enabled:
            return output

        if isinstance(output, torch.Tensor):
            return self._prune_tensor(output)

        if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
            pruned_first = self._prune_tensor(output[0])
            return (pruned_first, *output[1:])

        # HuggingFace ModelOutput (OrderedDict subclass with .last_hidden_state attribute)
        if hasattr(output, "last_hidden_state") and isinstance(
            output.last_hidden_state, torch.Tensor
        ):
            pruned = self._prune_tensor(output.last_hidden_state)
            if isinstance(output, dict):
                cloned = output.__class__(**output)
                cloned["last_hidden_state"] = pruned
                return cloned
            try:
                return replace(output, last_hidden_state=pruned)
            except TypeError:
                output.last_hidden_state = pruned
                return output

        return output
