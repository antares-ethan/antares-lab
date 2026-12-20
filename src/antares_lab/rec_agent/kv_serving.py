"""Long-history Sink-KIVI KV-cached serving for ``GenerativeRecTransformer`` & ``rec_agent``.

Connects ``antares_lab.generative.kv_quant`` (Sink-KIVI asymmetric grouped quantization)
directly with ``GenerativeRecTransformer`` and ``CompressedSemanticIDTrie`` for
long-horizon user behavior recommendation serving:

  - **Prompt anatomy matches Sink-KIVI's 3-segment layout**:
      1. Prefix attention sinks (``<BOS>`` + anchor tokens) -> exact FP16;
      2. Lifelong user behavior history (90%+ of tokens) -> bit-packed 4-bit/2-bit
         per-channel K + per-token V quantization;
      3. Trailing recent window (latest clicks + ``<THINK>...</THINK><REC>`` plan) -> exact FP16.
  - **Shared-prefix KV-cached constrained beam search**:
      Prefills the long user history once into a per-layer ``QuantizedKVCache`` and runs
      single-token incremental steps over only the ``sid_length`` generated SID tokens,
      avoiding ``O(beam_size * S^2)`` prefix recomputation while enforcing 100% catalog
      and runtime eligibility via ``CompressedSemanticIDTrie`` / ``CatalogBitset``.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from antares_lab.core.device import synchronize_device
from antares_lab.generative.kv_quant import (
    AsymmetricKVQuantizer,
    QuantizedKVCache,
    build_kv_quantizer,
    fp16_baseline,
)
from antares_lab.rec_agent.compressed_trie import CatalogBitset, CompressedSemanticIDTrie
from antares_lab.rec_agent.model import GenerativeRecTransformer
from antares_lab.rec_agent.trie import (
    DecodedCandidate,
    RecVocab,
    SemanticTrieProtocol,
    TrieConstrainedLogitsProcessor,
)


@dataclass(frozen=True)
class KVDecodeTelemetry:
    """Measured latency, exact KV memory accounting, and logit trace for one beam decode."""

    candidates: tuple[DecodedCandidate, ...]
    step_top_logits: tuple[torch.Tensor, ...]  # Step-0..L-1 top-beam raw logits (V,) on CPU float32
    prompt_len: int
    beam_size: int
    quantizer_name: str
    kv_memory_bytes: int
    kv_fp16_baseline_bytes: int
    kv_compression_ratio: float
    kv_effective_bits: float
    prefill_ms: float
    materialize_ms: float
    decode_steps_ms: float
    total_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_len": self.prompt_len,
            "beam_size": self.beam_size,
            "quantizer_name": self.quantizer_name,
            "kv_memory_bytes": self.kv_memory_bytes,
            "kv_fp16_baseline_bytes": self.kv_fp16_baseline_bytes,
            "kv_compression_ratio": round(self.kv_compression_ratio, 3),
            "kv_effective_bits": round(self.kv_effective_bits, 3),
            "prefill_ms": round(self.prefill_ms, 4),
            "materialize_ms": round(self.materialize_ms, 4),
            "decode_steps_ms": round(self.decode_steps_ms, 4),
            "total_ms": round(self.total_ms, 4),
        }


class RecTransformerKVCache:
    """Multi-layer quantized KV cache attached to ``GenerativeRecTransformer``."""

    def __init__(
        self,
        num_layers: int,
        *,
        quantizer: AsymmetricKVQuantizer | None = None,
        quantizer_name: str = "fp16_baseline",
    ) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {num_layers}.")
        self.quantizer = quantizer if quantizer is not None else fp16_baseline()
        self.quantizer_name = quantizer_name
        self.layers: list[QuantizedKVCache] = [
            QuantizedKVCache(self.quantizer) for _ in range(num_layers)
        ]

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def is_empty(self) -> bool:
        return all(layer.is_empty for layer in self.layers)

    @property
    def seq_len(self) -> int:
        return 0 if self.is_empty else self.layers[0].seq_len

    @property
    def batch_size(self) -> int:
        return 0 if self.is_empty else self.layers[0].batch_size

    def memory_bytes(self) -> int:
        """Exact byte footprint across all transformer layers (payload + scales/zeros + FP16)."""
        return sum(layer.memory_bytes() for layer in self.layers)

    def fp16_baseline_bytes(self) -> int:
        """Exact uncompressed FP16 baseline byte footprint across all transformer layers."""
        return sum(layer.fp16_baseline_bytes() for layer in self.layers)

    def compression_ratio(self) -> float:
        mem = self.memory_bytes()
        if mem == 0:
            return 1.0
        return self.fp16_baseline_bytes() / float(mem)

    def effective_bits_per_elem(self) -> float:
        base_bytes = self.fp16_baseline_bytes()
        if base_bytes == 0:
            return 0.0
        total_elems = base_bytes // 2
        return (self.memory_bytes() * 8.0) / float(total_elems)

    def materialize_all(
        self,
        *,
        dtype: torch.dtype | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Dequantize every layer's prefix cache once for shared-prefix beam decoding."""
        return [layer.materialize(dtype=dtype) for layer in self.layers]


def resolve_rec_quantizer(
    quantizer: AsymmetricKVQuantizer | str | None = None,
    *,
    group_size: int = 32,
    num_sink_tokens: int = 4,
    recent_window: int = 32,
) -> tuple[AsymmetricKVQuantizer, str]:
    """Resolve a preset name or explicit ``AsymmetricKVQuantizer`` instance."""
    if quantizer is None:
        return fp16_baseline(), "fp16_baseline"
    if isinstance(quantizer, str):
        name = quantizer.strip().lower()
        overrides: dict[str, object] = {"group_size": group_size}
        if "sink" in name:
            overrides["num_sink_tokens"] = num_sink_tokens
            overrides["recent_window"] = recent_window
        return (
            build_kv_quantizer(name, **overrides),
            name,
        )
    cfg = quantizer.config
    inferred_name = (
        "fp16_baseline"
        if not cfg.enabled
        else f"{cfg.key_quant_axis}_k_{cfg.value_quant_axis}_v_int{cfg.bits}"
    )
    return quantizer, inferred_name


@torch.no_grad()
def prefill_rec_kv_cache(
    model: GenerativeRecTransformer,
    prompt_ids: torch.Tensor,
    *,
    quantizer: AsymmetricKVQuantizer | str | None = None,
    quantizer_name: str | None = None,
    reserve_decode_tokens: int = 0,
) -> tuple[torch.Tensor, RecTransformerKVCache]:
    """Run one causal prefill pass over ``prompt_ids (B, S)`` and populate ``RecTransformerKVCache``.

    Args:
        model: ``GenerativeRecTransformer`` instance.
        prompt_ids: Long token IDs of shape ``(B, S)``.
        quantizer: Optional ``AsymmetricKVQuantizer`` or preset name (e.g. ``"sink_kivi_int4"``).
        quantizer_name: Optional explicit telemetry label for ``quantizer``.
        reserve_decode_tokens: Reserve trailing positional slots in ``[0, max_seq_len)`` so
            subsequent decode steps never overflow learned positional embeddings.

    Returns:
        Tuple ``(last_logits, kv_cache)`` where ``last_logits`` has shape ``(B, V)``.
    """
    if prompt_ids.ndim != 2:
        raise ValueError(f"Expected 2D prompt_ids (B, S), got shape {tuple(prompt_ids.shape)}.")

    max_allowed = max(1, model.config.max_seq_len - max(0, int(reserve_decode_tokens)))
    if prompt_ids.shape[1] > max_allowed:
        prompt_ids = prompt_ids[:, -max_allowed:]

    q_obj, auto_name = resolve_rec_quantizer(quantizer)
    q_label = quantizer_name if quantizer_name is not None else auto_name
    cache = RecTransformerKVCache(len(model.blocks), quantizer=q_obj, quantizer_name=q_label)

    bsz, seq_len = prompt_ids.shape
    device = prompt_ids.device
    pos = torch.arange(seq_len, device=device, dtype=torch.long)
    x = model.tok_emb(prompt_ids) + model.pos_emb(pos).unsqueeze(0)

    for layer_idx, block in enumerate(model.blocks):
        h = block.norm1(x)
        attn = block.attn
        qkv = attn.qkv_proj(h)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, attn.n_heads, attn.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, attn.n_heads, attn.head_dim).transpose(1, 2)

        cache.layers[layer_idx].prefill(k, v)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, attn.d_model)
        x = x + attn.out_proj(out)
        x = x + block.ffn(block.norm2(x))

    last_hidden = model.final_norm(x[:, -1:, :])
    last_logits = model.lm_head(last_hidden)[:, 0, :]
    return last_logits, cache


@torch.no_grad()
def kv_cached_decode_step(
    model: GenerativeRecTransformer,
    next_token_ids: torch.Tensor,
    prefix_cache: RecTransformerKVCache,
    *,
    suffix_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    materialized_prefix: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    beam_parent_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Execute one single-token incremental decode step against a quantized prefix KV cache.

    Supports shared-prefix beam search where ``prefix_cache.batch_size == 1`` and
    ``next_token_ids`` has shape ``(B_beam, 1)``, avoiding duplicating the long history
    prefix across beams.
    """
    if next_token_ids.ndim == 1:
        next_token_ids = next_token_ids.unsqueeze(-1)
    if next_token_ids.ndim != 2 or next_token_ids.shape[1] != 1:
        raise ValueError(
            f"Expected next_token_ids of shape (B, 1) or (B,), got {tuple(next_token_ids.shape)}."
        )

    bsz = int(next_token_ids.shape[0])
    device = next_token_ids.device
    compute_dtype = model.tok_emb.weight.dtype

    pref_kv = (
        materialized_prefix
        if materialized_prefix is not None
        else prefix_cache.materialize_all(dtype=compute_dtype)
    )
    suffix_len = 0 if suffix_kv is None else int(suffix_kv[0][0].shape[2])
    pos_idx = min(prefix_cache.seq_len + suffix_len, model.config.max_seq_len - 1)
    pos_t = torch.tensor([pos_idx], device=device, dtype=torch.long)

    x = model.tok_emb(next_token_ids) + model.pos_emb(pos_t).unsqueeze(0)
    new_suffix_kv: list[tuple[torch.Tensor, torch.Tensor]] = []

    for layer_idx, block in enumerate(model.blocks):
        h = block.norm1(x)
        attn = block.attn
        qkv = attn.qkv_proj(h)
        q, k_new, v_new = qkv.chunk(3, dim=-1)
        q = q.view(bsz, 1, attn.n_heads, attn.head_dim).transpose(1, 2)
        k_new = k_new.view(bsz, 1, attn.n_heads, attn.head_dim).transpose(1, 2)
        v_new = v_new.view(bsz, 1, attn.n_heads, attn.head_dim).transpose(1, 2)

        k_pref, v_pref = pref_kv[layer_idx]
        if k_pref.dtype != q.dtype:
            k_pref = k_pref.to(dtype=q.dtype)
            v_pref = v_pref.to(dtype=q.dtype)
        if k_pref.shape[0] == 1 and bsz > 1:
            k_pref_b = k_pref.expand(bsz, -1, -1, -1)
            v_pref_b = v_pref.expand(bsz, -1, -1, -1)
        elif k_pref.shape[0] == bsz:
            k_pref_b = k_pref
            v_pref_b = v_pref
        else:
            raise ValueError(
                f"Prefix batch {k_pref.shape[0]} incompatible with decode batch {bsz}."
            )

        if suffix_kv is not None:
            k_prev, v_prev = suffix_kv[layer_idx]
            if beam_parent_indices is not None:
                k_prev = k_prev.index_select(0, beam_parent_indices)
                v_prev = v_prev.index_select(0, beam_parent_indices)
            k_suf = torch.cat((k_prev, k_new), dim=2)
            v_suf = torch.cat((v_prev, v_new), dim=2)
        else:
            k_suf = k_new
            v_suf = v_new
        new_suffix_kv.append((k_suf, v_suf))

        k_full = torch.cat((k_pref_b, k_suf), dim=2)
        v_full = torch.cat((v_pref_b, v_suf), dim=2)

        out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False, dropout_p=0.0)
        out = out.transpose(1, 2).contiguous().view(bsz, 1, attn.d_model)
        x = x + attn.out_proj(out)
        x = x + block.ffn(block.norm2(x))

    hidden = model.final_norm(x)
    logits = model.lm_head(hidden)[:, 0, :]
    return logits, new_suffix_kv


def _allowed_tokens_for_trie(
    trie: SemanticTrieProtocol,
    prefix_tokens: Sequence[int],
    *,
    allowed_mask: int | None,
    allowed_bitset: CatalogBitset | None,
) -> list[int]:
    if isinstance(trie, CompressedSemanticIDTrie) and allowed_bitset is not None:
        return trie.allowed_next_tokens(prefix_tokens, allowed_bitset=allowed_bitset)
    return trie.allowed_next_tokens(prefix_tokens, allowed_mask=allowed_mask)


def _apply_trie_mask_fast(
    logits: torch.Tensor,
    prefixes: Sequence[Sequence[int]],
    trie: SemanticTrieProtocol,
    *,
    allowed_mask: int | None,
    allowed_bitset: CatalogBitset | None,
) -> tuple[torch.Tensor, list[list[int]]]:
    """Mask ``(B, V)`` logits using ``CatalogBitset`` when available, else ``TrieConstrainedLogitsProcessor``."""
    if isinstance(trie, CompressedSemanticIDTrie) and allowed_bitset is not None:
        bsz, vocab_size = logits.shape
        mask = torch.full((bsz, vocab_size), float("-inf"), dtype=torch.float32)
        valid_per_row: list[list[int]] = []
        for row_idx, pref in enumerate(prefixes):
            valid_toks = trie.allowed_next_tokens(pref, allowed_bitset=allowed_bitset)
            if not valid_toks:
                valid_toks = trie.allowed_next_tokens(pref)
            valid_per_row.append(valid_toks)
            if valid_toks:
                mask[row_idx, valid_toks] = 0.0
            else:
                lvl = min(len(pref), trie.vocab.sid_length - 1)
                lo, hi = trie.vocab.sid_level_token_range(lvl)
                mask[row_idx, lo:hi] = 0.0
        return logits + mask.to(device=logits.device, dtype=logits.dtype), valid_per_row

    processor = TrieConstrainedLogitsProcessor(trie)
    masked = processor(logits, prefixes, allowed_masks=allowed_mask)
    valid_per_row = [trie.allowed_next_tokens(pref, allowed_mask=allowed_mask) for pref in prefixes]
    return masked, valid_per_row


@torch.no_grad()
def kv_cached_constrained_beam_search(
    model: GenerativeRecTransformer,
    prompt_ids: Sequence[int],
    trie: SemanticTrieProtocol,
    vocab: RecVocab,
    *,
    quantizer: AsymmetricKVQuantizer | str | None = None,
    quantizer_name: str | None = None,
    beam_size: int = 12,
    top_k: int = 10,
    allowed_item_ids: Collection[int] | None = None,
    allowed_mask: int | None = None,
    allowed_bitset: CatalogBitset | None = None,
    prefix_boost_tokens: dict[tuple[int, ...], float] | None = None,
    boost_weight: float = 0.0,
    dequantize_once: bool = True,
    sync_timings: bool = False,
) -> KVDecodeTelemetry:
    """Prefill long user history into a quantized KV cache and run constrained SID beam search.

    Replaces ``O(beam_size * S^2)`` full-prefix recomputation with:
      1. One single prefill pass over ``prompt_ids`` -> ``RecTransformerKVCache`` (FP16 or Sink-KIVI).
      2. ``sid_length - 1`` single-token incremental beam decode steps against the shared cache.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    # Resolve runtime catalog eligibility filter (preferring O(1) CatalogBitset on compressed tries)
    eff_bitset: CatalogBitset | None = allowed_bitset
    eff_mask: int | None = allowed_mask
    if isinstance(trie, CompressedSemanticIDTrie):
        if eff_bitset is None and allowed_item_ids is not None:
            eff_bitset = trie.make_bitset(allowed_item_ids)
        if eff_bitset is not None and not trie.has_any_eligible(allowed_bitset=eff_bitset):
            eff_bitset = None
        if (
            eff_bitset is None
            and eff_mask is not None
            and not trie.has_any_eligible(allowed_mask=eff_mask)
        ):
            eff_mask = None
    else:
        eff_bitset = None
        if eff_mask is None and allowed_item_ids is not None:
            eff_mask = trie.make_item_mask(allowed_item_ids)
        if eff_mask is not None and not trie.has_any_eligible(allowed_mask=eff_mask):
            eff_mask = None

    effective_beam = max(beam_size, top_k)
    max_prompt_len = max(1, model.config.max_seq_len - vocab.sid_length)
    prompt_list = list(prompt_ids)[-max_prompt_len:]
    prompt_t = torch.tensor(prompt_list, dtype=torch.long, device=device).unsqueeze(0)

    if sync_timings:
        synchronize_device(device)
    t_total_start = time.perf_counter()

    # ── Stage 1: Single Prefill of History + <THINK> Context into Quantized KV Cache ──
    # When prompt has >= 2 tokens, prefill prompt[:-1] into the quantized KV cache and
    # evaluate the final trigger token (<REC>) through the quantized cache so ALL SID
    # steps (L0 .. Disambig) genuinely attend over quantized history KV states.
    t_pref = time.perf_counter()
    if prompt_t.shape[1] >= 2:
        _, prefix_cache = prefill_rec_kv_cache(
            model,
            prompt_t[:, :-1],
            quantizer=quantizer,
            quantizer_name=quantizer_name,
            reserve_decode_tokens=vocab.sid_length + 1,
        )
        trigger_tok = prompt_t[:, -1:]
        step0_logits_from_prefill: torch.Tensor | None = None
    else:
        step0_logits_from_prefill, prefix_cache = prefill_rec_kv_cache(
            model,
            prompt_t,
            quantizer=quantizer,
            quantizer_name=quantizer_name,
            reserve_decode_tokens=vocab.sid_length,
        )
        trigger_tok = None
    if sync_timings:
        synchronize_device(device)
    prefill_ms = (time.perf_counter() - t_pref) * 1000.0

    # ── Stage 2: Optional Shared-Prefix Materialization ─────────────────────────
    t_mat = time.perf_counter()
    mat_prefix: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    if dequantize_once and (trigger_tok is not None or vocab.sid_length > 1):
        mat_prefix = prefix_cache.materialize_all(dtype=model.tok_emb.weight.dtype)
    if sync_timings:
        synchronize_device(device)
    materialize_ms = (time.perf_counter() - t_mat) * 1000.0

    # ── Stage 3: Incremental Single-Token Constrained Beam Decode ───────────────
    t_dec = time.perf_counter()
    # Active beams: (cum_score, gen_tokens, per_step_log_probs, parent_row_in_prev_suffix)
    beams: list[tuple[float, list[int], list[float], int]] = [(0.0, [], [], 0)]
    suffix_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    step_top_logits: list[torch.Tensor] = []

    for step in range(vocab.sid_length):
        if step == 0:
            if trigger_tok is not None:
                logits, suffix_kv = kv_cached_decode_step(
                    model,
                    trigger_tok,
                    prefix_cache,
                    suffix_kv=None,
                    materialized_prefix=mat_prefix,
                )
            else:
                assert step0_logits_from_prefill is not None
                logits = step0_logits_from_prefill
        else:
            last_toks = torch.tensor([[b[1][-1]] for b in beams], dtype=torch.long, device=device)
            parent_idx = (
                torch.tensor([b[3] for b in beams], dtype=torch.long, device=device)
                if suffix_kv is not None
                else None
            )
            logits, suffix_kv = kv_cached_decode_step(
                model,
                last_toks,
                prefix_cache,
                suffix_kv=suffix_kv,
                materialized_prefix=mat_prefix,
                beam_parent_indices=parent_idx,
            )

        step_top_logits.append(logits[0].detach().float().cpu())
        prefixes = [b[1] for b in beams]
        masked_logits, valid_per_row = _apply_trie_mask_fast(
            logits,
            prefixes,
            trie,
            allowed_mask=eff_mask,
            allowed_bitset=eff_bitset,
        )
        log_probs = F.log_softmax(masked_logits.float(), dim=-1).cpu()

        next_beams: list[tuple[float, list[int], list[float], int]] = []
        for b_idx, (cum_score, gen_toks, step_lps, _prev_parent) in enumerate(beams):
            valid_toks = valid_per_row[b_idx]
            if not valid_toks:
                continue
            row_lp = log_probs[b_idx]
            for tok in valid_toks:
                lp = float(row_lp[tok].item())
                new_gen = [*gen_toks, tok]
                bonus = 0.0
                if prefix_boost_tokens and boost_weight > 0.0:
                    bonus = boost_weight * prefix_boost_tokens.get(tuple(new_gen), 0.0)
                next_beams.append((cum_score + lp + bonus, new_gen, [*step_lps, lp], b_idx))

        next_beams.sort(key=lambda item: item[0], reverse=True)
        beams = next_beams[:effective_beam]
        if not beams:
            break

    if sync_timings:
        synchronize_device(device)
    decode_steps_ms = (time.perf_counter() - t_dec) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    if was_training:
        model.train()

    results: list[DecodedCandidate] = []
    for score, gen_toks, step_lps, _ in beams[:top_k]:
        tok_tuple = tuple(gen_toks)
        item_id = trie.lookup_item(tok_tuple)
        raw_sid = vocab.decode_sid_tokens(tok_tuple)
        results.append(
            DecodedCandidate(
                item_id=item_id,
                sid_tokens=tok_tuple,
                raw_sid=raw_sid,
                score=float(score),
                token_log_probs=tuple(step_lps),
                is_valid=item_id is not None,
            )
        )

    return KVDecodeTelemetry(
        candidates=tuple(results),
        step_top_logits=tuple(step_top_logits),
        prompt_len=int(prompt_t.shape[1]),
        beam_size=effective_beam,
        quantizer_name=prefix_cache.quantizer_name,
        kv_memory_bytes=prefix_cache.memory_bytes(),
        kv_fp16_baseline_bytes=prefix_cache.fp16_baseline_bytes(),
        kv_compression_ratio=prefix_cache.compression_ratio(),
        kv_effective_bits=prefix_cache.effective_bits_per_elem(),
        prefill_ms=prefill_ms,
        materialize_ms=materialize_ms,
        decode_steps_ms=decode_steps_ms,
        total_ms=total_ms,
    )
