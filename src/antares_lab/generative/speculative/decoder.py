"""Layer-Skip Self-Speculative Decoding Engine with exact KV-cache reuse & rollback."""

from __future__ import annotations

import torch

from antares_lab.generative.speculative.config import (
    SpeculativeDecodeConfig,
    SpeculativeGenerationResult,
    SpeculativeStats,
)
from antares_lab.generative.speculative.model import LayerSkipCausalLM, SpeculativeKVCache
from antares_lab.generative.speculative.sampling import (
    logits_to_probs,
    sample_from_probs,
    verify_draft_tokens,
)


def _normalize_prompt(prompt_ids: torch.Tensor) -> torch.Tensor:
    """Validate and normalize a single-sequence prompt to shape ``[1, L]`` (long)."""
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


class SelfSpeculativeDecoder:
    """Zero-auxiliary-model Layer-Skip Self-Speculative Decoder.

    Implements two lossless self-speculative paths over a single ``LayerSkipCausalLM``:
    1. ``early_exit`` (LayerSkip): drafts ``K`` tokens through layers ``0 .. E-1``,
       caches both early-layer KV entries and exit hidden states, then runs ONLY
       layers ``E .. N-1`` in parallel for verification — achieving zero redundant
       early-layer work and exact KV rollback on rejection.
    2. ``selective_skip`` (Draft & Verify): drafts ``K`` tokens using a temporary
       draft KV cache over active non-skipped layers, then verifies all ``K`` tokens
       in one parallel full-model pass against the authoritative target KV cache.

    Both paths enforce exact greedy identity (``temperature == 0.0``) and exact
    target-distribution invariance (``temperature > 0.0``) via lossless rejection
    sampling.
    """

    def __init__(self, model: LayerSkipCausalLM) -> None:
        self.model = model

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
        """Exact KV-cached autoregressive baseline using all layers per generated token."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        prompt = _normalize_prompt(prompt_ids)
        prompt_len = int(prompt.shape[1])
        num_layers = self.model.config.num_layers

        if max_new_tokens == 0:
            empty = prompt.new_empty((1, 0))
            stats = SpeculativeStats(
                prompt_tokens=prompt_len,
                generated_tokens=0,
                total_drafted=0,
                total_accepted_draft=0,
                verification_rounds=0,
                draft_layer_evals=0,
                verify_layer_evals=0,
                vanilla_equivalent_layer_evals=0,
            )
            return SpeculativeGenerationResult(token_ids=prompt, generated_ids=empty, stats=stats)

        kv_cache = SpeculativeKVCache(num_layers)
        # Prefill all tokens except the last, preserving the same step invariant.
        if prompt_len > 1:
            self.model.forward(prompt[:, :-1], kv_cache=kv_cache)

        cur_token = prompt[:, -1:]
        generated: list[torch.Tensor] = []
        greedy = temperature == 0.0

        for _ in range(max_new_tokens):
            logits = self.model.forward(cur_token, kv_cache=kv_cache)
            assert isinstance(logits, torch.Tensor)
            probs = logits_to_probs(
                logits[0, -1],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            next_tok = sample_from_probs(probs, greedy=greedy, generator=generator)
            generated.append(next_tok)
            cur_token = next_tok.view(1, 1)
            if eos_token_id is not None and int(next_tok.item()) == eos_token_id:
                break

        gen_tensor = torch.stack(generated, dim=0).unsqueeze(0).to(dtype=torch.long)
        full_tokens = torch.cat((prompt, gen_tensor), dim=1)
        gen_count = int(gen_tensor.shape[1])
        layer_evals = gen_count * num_layers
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
            token_ids=full_tokens,
            generated_ids=gen_tensor,
            stats=stats,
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
        """Generate up to ``max_new_tokens`` via lossless Layer-Skip Self-Speculative Decoding."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        cfg = SpeculativeDecodeConfig() if config is None else config
        prompt = _normalize_prompt(prompt_ids)
        prompt_len = int(prompt.shape[1])
        model_cfg = self.model.config
        num_layers = model_cfg.num_layers

        if max_new_tokens == 0:
            empty = prompt.new_empty((1, 0))
            stats = SpeculativeStats(
                prompt_tokens=prompt_len,
                generated_tokens=0,
                total_drafted=0,
                total_accepted_draft=0,
                verification_rounds=0,
                draft_layer_evals=0,
                verify_layer_evals=0,
                vanilla_equivalent_layer_evals=0,
            )
            return SpeculativeGenerationResult(token_ids=prompt, generated_ids=empty, stats=stats)

        kv_cache = SpeculativeKVCache(num_layers)
        # Invariant at round start:
        # - accepted sequence has length `cur_seq_len`
        # - all N layers in `kv_cache` hold exact KV entries for positions [0 .. cur_seq_len - 2]
        # - `cur_token` is the last accepted token (at position `cur_seq_len - 1`)
        if prompt_len > 1:
            self.model.forward(prompt[:, :-1], kv_cache=kv_cache)

        cur_seq_len = prompt_len
        cur_token = prompt[:, -1:]
        generated_list: list[torch.Tensor] = []

        greedy = cfg.temperature == 0.0
        cur_gamma = cfg.gamma
        total_drafted = 0
        total_accepted_draft = 0
        verification_rounds = 0
        draft_layer_evals = 0
        verify_layer_evals = 0
        accepted_per_round: list[int] = []

        while len(generated_list) < max_new_tokens:
            remaining_budget = max_new_tokens - len(generated_list)
            # If only 1 token remains, run a single direct full-model step (zero speculative waste).
            if remaining_budget == 1:
                logits = self.model.forward(cur_token, kv_cache=kv_cache)
                assert isinstance(logits, torch.Tensor)
                probs = logits_to_probs(
                    logits[0, -1],
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                )
                next_tok = sample_from_probs(probs, greedy=greedy, generator=generator)
                generated_list.append(next_tok)
                cur_seq_len += 1
                cur_token = next_tok.view(1, 1)
                verification_rounds += 1
                verify_layer_evals += num_layers
                accepted_per_round.append(0)
                break

            # Cap k_steps so that even on full acceptance (k + 1 tokens), we do not overshoot needlessly.
            k_steps = min(cur_gamma, remaining_budget - 1)
            k_steps = max(1, k_steps)

            if model_cfg.draft_mode == "early_exit":
                draft_tokens, draft_probs, target_probs, d_evals, v_evals = self._round_early_exit(
                    cur_token=cur_token,
                    kv_cache=kv_cache,
                    k_steps=k_steps,
                    cfg=cfg,
                    greedy=greedy,
                    generator=generator,
                )
            else:
                draft_tokens, draft_probs, target_probs, d_evals, v_evals = (
                    self._round_selective_skip(
                        cur_token=cur_token,
                        kv_cache=kv_cache,
                        k_steps=k_steps,
                        cfg=cfg,
                        greedy=greedy,
                        generator=generator,
                    )
                )

            draft_layer_evals += d_evals
            verify_layer_evals += v_evals
            actual_k = int(draft_tokens.shape[0])

            ver_result = verify_draft_tokens(
                draft_tokens=draft_tokens,
                draft_probs=draft_probs,
                target_probs=target_probs,
                greedy=greedy,
                generator=generator,
            )

            total_drafted += ver_result.num_drafted
            total_accepted_draft += ver_result.num_accepted_draft
            verification_rounds += 1
            accepted_per_round.append(ver_result.num_accepted_draft)

            emitted = ver_result.accepted_tokens
            # Truncate if emitted exceeds remaining_budget (defensive) or contains EOS.
            stop_now = False
            if int(emitted.shape[0]) > remaining_budget:
                emitted = emitted[:remaining_budget]
                stop_now = True

            if cfg.eos_token_id is not None:
                eos_positions = (emitted == cfg.eos_token_id).nonzero(as_tuple=False)
                if eos_positions.numel() > 0:
                    first_eos = int(eos_positions[0].item())
                    emitted = emitted[: first_eos + 1]
                    stop_now = True

            for tok in emitted:
                generated_list.append(tok)

            # Restore exact KV invariant:
            # Valid processed positions are [0 .. cur_seq_len - 1 + num_accepted_draft],
            # whose length equals `cur_seq_len + num_accepted_draft`.
            # Wait: if we cropped `emitted` due to remaining_budget or EOS, loop ends immediately.
            valid_kv_len = cur_seq_len + ver_result.num_accepted_draft
            kv_cache.crop(valid_kv_len)
            cur_seq_len += int(emitted.shape[0])
            cur_token = emitted[-1].view(1, 1)

            if cfg.adaptive_gamma:
                if ver_result.all_accepted and actual_k == k_steps:
                    cur_gamma = min(cfg.max_gamma, cur_gamma + 1)
                elif ver_result.num_accepted_draft == 0:
                    cur_gamma = max(cfg.min_gamma, cur_gamma - 1)

            if stop_now:
                break

        gen_tensor = torch.stack(generated_list, dim=0).unsqueeze(0).to(dtype=torch.long)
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
            vanilla_equivalent_layer_evals=gen_count * num_layers,
            accepted_per_round=tuple(accepted_per_round),
        )
        return SpeculativeGenerationResult(
            token_ids=full_tokens,
            generated_ids=gen_tensor,
            stats=stats,
        )

    def _round_early_exit(
        self,
        *,
        cur_token: torch.Tensor,
        kv_cache: SpeculativeKVCache,
        k_steps: int,
        cfg: SpeculativeDecodeConfig,
        greedy: bool,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """LayerSkip early-exit draft + zero-redundancy remaining-layer parallel verification."""
        e_layer = self.model.config.exit_layer
        remaining_layers = self.model.config.num_layers - e_layer

        draft_tokens_list: list[torch.Tensor] = []
        draft_probs_list: list[torch.Tensor] = []
        exit_hidden_list: list[torch.Tensor] = []

        step_in = cur_token
        d_evals = 0

        for step_idx in range(k_steps):
            d_logits, h_exit = self.model.forward_early_exit(
                step_in, exit_layer=e_layer, kv_cache=kv_cache
            )
            d_evals += e_layer
            exit_hidden_list.append(h_exit)
            q_i = logits_to_probs(
                d_logits[0, -1],
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
            )
            d_tok = sample_from_probs(q_i, greedy=greedy, generator=generator)
            draft_tokens_list.append(d_tok)
            draft_probs_list.append(q_i)
            step_in = d_tok.view(1, 1)

            # Confidence-gated early stopping of drafting (only after at least 1 draft token).
            if (
                cfg.early_exit_confidence_threshold is not None
                and step_idx + 1 < k_steps
                and float(q_i.max().item()) < cfg.early_exit_confidence_threshold
            ):
                break

        # One additional early-exit pass for the last drafted token so verification produces p_K (bonus).
        _, h_bonus = self.model.forward_early_exit(step_in, exit_layer=e_layer, kv_cache=kv_cache)
        d_evals += e_layer
        exit_hidden_list.append(h_bonus)

        # Single parallel verification pass through ONLY remaining layers E .. N-1!
        stacked_exit_hidden = torch.cat(exit_hidden_list, dim=1)  # [1, actual_k + 1, D]
        target_logits = self.model.forward_remaining_layers(
            stacked_exit_hidden, exit_layer=e_layer, kv_cache=kv_cache
        )
        v_evals = remaining_layers  # One parallel step across remaining layers

        draft_tokens = torch.stack(draft_tokens_list, dim=0)  # [actual_k]
        draft_probs = torch.stack(draft_probs_list, dim=0)  # [actual_k, V]
        target_probs = logits_to_probs(
            target_logits[0],
            temperature=cfg.temperature,
            top_k=cfg.top_k,
            top_p=cfg.top_p,
        )  # [actual_k + 1, V]
        return draft_tokens, draft_probs, target_probs, d_evals, v_evals

    def _round_selective_skip(
        self,
        *,
        cur_token: torch.Tensor,
        kv_cache: SpeculativeKVCache,
        k_steps: int,
        cfg: SpeculativeDecodeConfig,
        greedy: bool,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Draft-&-Verify arbitrary intermediate layer skipping + parallel full verification."""
        active_layers = self.model.config.draft_active_layers
        num_active = len(active_layers)
        num_layers = self.model.config.num_layers

        # Fork a scratch KV view so draft mutations never pollute authoritative target KV entries.
        draft_kv = kv_cache.clone()
        draft_tokens_list: list[torch.Tensor] = []
        draft_probs_list: list[torch.Tensor] = []

        step_in = cur_token
        d_evals = 0

        for step_idx in range(k_steps):
            d_logits = self.model.forward_selective_skip(
                step_in, active_layers=active_layers, kv_cache=draft_kv
            )
            d_evals += num_active
            q_i = logits_to_probs(
                d_logits[0, -1],
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
            )
            d_tok = sample_from_probs(q_i, greedy=greedy, generator=generator)
            draft_tokens_list.append(d_tok)
            draft_probs_list.append(q_i)
            step_in = d_tok.view(1, 1)

            if (
                cfg.early_exit_confidence_threshold is not None
                and step_idx + 1 < k_steps
                and float(q_i.max().item()) < cfg.early_exit_confidence_threshold
            ):
                break

        draft_tokens = torch.stack(draft_tokens_list, dim=0)  # [actual_k]
        draft_probs = torch.stack(draft_probs_list, dim=0)  # [actual_k, V]

        # Single parallel full-model verification pass on [cur_token, d_0, ..., d_{actual_k - 1}].
        verify_input = torch.cat((cur_token, draft_tokens.unsqueeze(0)), dim=1)
        target_logits = self.model.forward(verify_input, kv_cache=kv_cache)
        assert isinstance(target_logits, torch.Tensor)
        v_evals = num_layers

        target_probs = logits_to_probs(
            target_logits[0],
            temperature=cfg.temperature,
            top_k=cfg.top_k,
            top_p=cfg.top_p,
        )
        return draft_tokens, draft_probs, target_probs, d_evals, v_evals
