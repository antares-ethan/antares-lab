"""Dynamic Prefix-Trie constrained decoding, unified vocabulary, and GRPO group rollouts.

Provides:
  - ``RecVocab``: unified discrete token space spanning special control tokens,
    structured ``<THINK>`` intent/budget/category reasoning tokens, and disjoint
    per-level Semantic ID tokens.
  - ``SemanticIDTrie``: prefix trie over catalog Semantic IDs with O(1) subtree
    bitmask pruning for live runtime constraints (stock, budget, dislikes, dedup).
  - ``TrieConstrainedLogitsProcessor``: vectorized ``-inf`` masking on ``(B, V)`` logits.
  - ``constrained_beam_search``, ``unconstrained_beam_search``, and
    ``sample_constrained_group`` for deterministic serving and GRPO rollouts.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn.functional as F

from antares_lab.rec_agent.rq_vae import SemanticIDIndex


@runtime_checkable
class SemanticTrieProtocol(Protocol):
    """Shared structural interface implemented by ``SemanticIDTrie`` and compressed tries."""

    vocab: RecVocab

    @property
    def num_items(self) -> int: ...

    @staticmethod
    def make_item_mask(item_ids: Collection[int]) -> int: ...

    def has_any_eligible(
        self,
        *,
        allowed_item_ids: Collection[int] | None = None,
        allowed_mask: int | None = None,
    ) -> bool: ...

    def allowed_next_tokens(
        self,
        prefix_tokens: Sequence[int],
        *,
        allowed_item_ids: Collection[int] | None = None,
        allowed_mask: int | None = None,
    ) -> list[int]: ...

    def lookup_item(self, sid_tokens: Sequence[int]) -> int | None: ...

    def tokens_for_item(self, item_id: int) -> tuple[int, ...]: ...

    def is_valid_sid_tokens(
        self,
        sid_tokens: Sequence[int],
        *,
        allowed_item_ids: Collection[int] | None = None,
        allowed_mask: int | None = None,
    ) -> bool: ...


class RecVocab:
    """Unified token vocabulary for reasoning-conditioned generative recommendation.

    Token layout:
      - Special tokens: ``<PAD>``, ``<BOS>``, ``<EOS>``, ``<SEP>``,
        ``<THINK_START>``, ``<THINK_END>``, ``<REC>``
      - Structured reasoning tokens: intent modes, budget tiers, constraint modes,
        and category tokens ``<CAT_0> .. <CAT_{C-1}>``
      - Semantic ID tokens with disjoint offsets per residual level + disambiguation level
    """

    def __init__(
        self,
        *,
        num_levels: int = 3,
        codebook_size: int = 16,
        max_disambig_size: int = 8,
        num_categories: int = 8,
    ) -> None:
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.max_disambig_size = max_disambig_size
        self.num_categories = num_categories
        self.sid_length = num_levels + 1

        self.token_to_id: dict[str, int] = {}
        self.id_to_token: list[str] = []

        def _add(tok: str) -> int:
            idx = len(self.id_to_token)
            self.token_to_id[tok] = idx
            self.id_to_token.append(tok)
            return idx

        # Special tokens
        self.pad_id = _add("<PAD>")
        self.bos_id = _add("<BOS>")
        self.eos_id = _add("<EOS>")
        self.sep_id = _add("<SEP>")
        self.think_start_id = _add("<THINK_START>")
        self.think_end_id = _add("<THINK_END>")
        self.rec_id = _add("<REC>")

        # Intent, budget, and constraint reasoning tokens
        self.intent_ids: dict[str, int] = {
            "exploit": _add("<INTENT_EXPLOIT>"),
            "explore": _add("<INTENT_EXPLORE>"),
            "coldstart": _add("<INTENT_COLDSTART>"),
        }
        self.budget_ids: dict[int, int] = {
            0: _add("<BUDGET_LOW>"),
            1: _add("<BUDGET_MID>"),
            2: _add("<BUDGET_HIGH>"),
        }
        self.constraint_ids: dict[bool, int] = {
            False: _add("<CONSTR_NONE>"),
            True: _add("<CONSTR_STRICT>"),
        }
        self.category_ids: dict[int, int] = {
            c: _add(f"<CAT_{c}>") for c in range(max(1, num_categories))
        }

        # Disjoint Semantic ID token ranges per level
        self.sid_level_offsets: list[int] = []
        self.sid_level_sizes: list[int] = []
        for lvl in range(num_levels):
            self.sid_level_offsets.append(len(self.id_to_token))
            self.sid_level_sizes.append(codebook_size)
            for code in range(codebook_size):
                _add(f"<SID_L{lvl}_{code}>")

        # Disambiguation suffix token range
        self.sid_level_offsets.append(len(self.id_to_token))
        self.sid_level_sizes.append(max_disambig_size)
        for d_idx in range(max_disambig_size):
            _add(f"<SID_D_{d_idx}>")

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def level_offset(self, level: int) -> int:
        return self.sid_level_offsets[level]

    def sid_level_token_range(self, level: int) -> tuple[int, int]:
        start = self.sid_level_offsets[level]
        return start, start + self.sid_level_sizes[level]

    def encode_sid(self, raw_sid: Sequence[int]) -> list[int]:
        """Convert raw ``(c_0, ..., c_{L-1}, d)`` tuple to vocab token IDs."""
        if len(raw_sid) != self.sid_length:
            raise ValueError(f"Expected SID of length {self.sid_length}, got {len(raw_sid)}.")
        tokens: list[int] = []
        for lvl, code in enumerate(raw_sid):
            if code < 0 or code >= self.sid_level_sizes[lvl]:
                raise ValueError(
                    f"Code {code} at level {lvl} out of range [0, {self.sid_level_sizes[lvl]})."
                )
            tokens.append(self.sid_level_offsets[lvl] + int(code))
        return tokens

    def encode_prefix(self, raw_prefix: Sequence[int]) -> tuple[int, ...]:
        """Convert a partial raw Semantic ID prefix ``(c_0, ...)`` to vocab token IDs."""
        return tuple(self.sid_level_offsets[lvl] + int(code) for lvl, code in enumerate(raw_prefix))

    def decode_sid_tokens(self, token_ids: Sequence[int]) -> tuple[int, ...] | None:
        """Convert vocab token IDs back to raw ``(c_0, ..., d)``, or ``None`` if invalid."""
        if len(token_ids) != self.sid_length:
            return None
        raw: list[int] = []
        for lvl, tok in enumerate(token_ids):
            start, end = self.sid_level_token_range(lvl)
            if not (start <= tok < end):
                return None
            raw.append(int(tok) - start)
        return tuple(raw)

    def intent_token(self, mode: str) -> int:
        return self.intent_ids.get(mode, self.intent_ids["exploit"])

    def budget_token(self, tier: int) -> int:
        clamped = min(max(int(tier), 0), 2)
        return self.budget_ids[clamped]

    def constraint_token(self, strict: bool) -> int:
        return self.constraint_ids[bool(strict)]

    def category_token(self, category_id: int) -> int:
        return self.category_ids[int(category_id) % self.num_categories]


class _TrieNode:
    """Internal prefix-trie node with subtree bitmask for O(1) runtime filtering."""

    __slots__ = ("children", "item_id", "item_mask")

    def __init__(self) -> None:
        self.children: dict[int, _TrieNode] = {}
        self.item_id: int | None = None
        self.item_mask: int = 0


class SemanticIDTrie:
    """Prefix Trie over valid catalog Semantic IDs supporting dynamic runtime constraint masking.

    Every node maintains an integer bitmask ``item_mask`` recording the union of all
    catalog item IDs reachable in its subtree. At decode time, passing a runtime
    ``allowed_mask`` (or ``allowed_item_ids``) prunes forbidden, out-of-stock,
    over-budget, or already-interacted branches in O(1) bitwise AND per child edge.
    """

    def __init__(self, vocab: RecVocab) -> None:
        self.vocab = vocab
        self.root = _TrieNode()
        self._tokens_to_item: dict[tuple[int, ...], int] = {}
        self._item_to_tokens: dict[int, tuple[int, ...]] = {}
        self._all_items_mask: int = 0

    @classmethod
    def from_index(cls, sid_index: SemanticIDIndex, vocab: RecVocab) -> SemanticIDTrie:
        """Build a populated ``SemanticIDTrie`` from a ``SemanticIDIndex``."""
        trie = cls(vocab)
        for item_id, raw_sid in sorted(sid_index.item_to_sid.items()):
            trie.insert_item(item_id, raw_sid)
        return trie

    @property
    def num_items(self) -> int:
        return len(self._item_to_tokens)

    @property
    def all_items_mask(self) -> int:
        return self._all_items_mask

    @staticmethod
    def make_item_mask(item_ids: Collection[int]) -> int:
        """Encode a collection of non-negative item IDs into a compact integer bitmask."""
        mask = 0
        for item_id in item_ids:
            mask |= 1 << int(item_id)
        return mask

    def insert_item(self, item_id: int, raw_sid: Sequence[int]) -> tuple[int, ...]:
        """Insert (or incrementally onboard) one item's Semantic ID into the Trie."""
        tok_seq = tuple(self.vocab.encode_sid(raw_sid))
        bit = 1 << int(item_id)
        node = self.root
        node.item_mask |= bit
        for tok in tok_seq:
            child = node.children.get(tok)
            if child is None:
                child = _TrieNode()
                node.children[tok] = child
            child.item_mask |= bit
            node = child
        node.item_id = int(item_id)
        self._tokens_to_item[tok_seq] = int(item_id)
        self._item_to_tokens[int(item_id)] = tok_seq
        self._all_items_mask |= bit
        return tok_seq

    def _walk(self, prefix_tokens: Sequence[int]) -> _TrieNode | None:
        node = self.root
        for tok in prefix_tokens:
            child = node.children.get(int(tok))
            if child is None:
                return None
            node = child
        return node

    def has_any_eligible(
        self,
        *,
        allowed_item_ids: Collection[int] | None = None,
        allowed_mask: int | None = None,
    ) -> bool:
        """Return ``True`` if at least one catalog item satisfies the runtime filter."""
        if self.num_items == 0:
            return False
        mask = allowed_mask
        if mask is None and allowed_item_ids is not None:
            mask = self.make_item_mask(allowed_item_ids)
        if mask is None:
            return True
        return (self.root.item_mask & mask) != 0

    def allowed_next_tokens(
        self,
        prefix_tokens: Sequence[int],
        *,
        allowed_item_ids: Collection[int] | None = None,
        allowed_mask: int | None = None,
    ) -> list[int]:
        """Return valid next vocab token IDs continuing ``prefix_tokens``.

        When ``allowed_item_ids`` or ``allowed_mask`` is supplied, only branches
        containing at least one eligible item are returned.
        """
        node = self._walk(prefix_tokens)
        if node is None:
            return []

        mask = allowed_mask
        if mask is None and allowed_item_ids is not None:
            mask = self.make_item_mask(allowed_item_ids)

        if mask is None:
            return list(node.children.keys())

        return [tok for tok, child in node.children.items() if (child.item_mask & mask) != 0]

    def lookup_item(self, sid_tokens: Sequence[int]) -> int | None:
        """Return the catalog ``item_id`` for a full vocab-encoded SID, or ``None`` if invalid."""
        return self._tokens_to_item.get(tuple(int(t) for t in sid_tokens))

    def tokens_for_item(self, item_id: int) -> tuple[int, ...]:
        return self._item_to_tokens[int(item_id)]

    def is_valid_sid_tokens(
        self,
        sid_tokens: Sequence[int],
        *,
        allowed_item_ids: Collection[int] | None = None,
        allowed_mask: int | None = None,
    ) -> bool:
        """Check whether ``sid_tokens`` maps to a valid (and optionally eligible) catalog item."""
        item_id = self.lookup_item(sid_tokens)
        if item_id is None:
            return False
        mask = allowed_mask
        if mask is None and allowed_item_ids is not None:
            mask = self.make_item_mask(allowed_item_ids)
        if mask is None:
            return True
        return bool((mask >> item_id) & 1)


class TrieConstrainedLogitsProcessor:
    """Vectorized ``-inf`` logits masker enforcing Semantic ID Trie validity on ``(B, V)``."""

    def __init__(self, trie: SemanticTrieProtocol) -> None:
        self.trie = trie

    def __call__(
        self,
        logits: torch.Tensor,
        prefixes: Sequence[Sequence[int]],
        *,
        allowed_masks: Sequence[int | None] | int | None = None,
    ) -> torch.Tensor:
        """Mask out every token not permitted by ``self.trie`` for each row in ``logits (B, V)``."""
        if logits.ndim != 2:
            raise ValueError(f"Expected 2D logits (B, V), got {tuple(logits.shape)}.")
        batch_size, vocab_size = logits.shape
        if len(prefixes) != batch_size:
            raise ValueError(
                f"Number of prefixes ({len(prefixes)}) must match batch size ({batch_size})."
            )

        mask = torch.full((batch_size, vocab_size), float("-inf"), dtype=torch.float32)
        for row_idx, prefix in enumerate(prefixes):
            row_allowed_mask = (
                allowed_masks[row_idx] if isinstance(allowed_masks, Sequence) else allowed_masks
            )
            valid_tokens = self.trie.allowed_next_tokens(prefix, allowed_mask=row_allowed_mask)
            if not valid_tokens and row_allowed_mask is not None:
                # Graceful fallback to static catalog validity if runtime filter empties branch
                valid_tokens = self.trie.allowed_next_tokens(prefix)
            if valid_tokens:
                mask[row_idx, valid_tokens] = 0.0
            else:
                # Fallback to level range to guarantee finite softmax
                lvl = min(len(prefix), self.trie.vocab.sid_length - 1)
                lo, hi = self.trie.vocab.sid_level_token_range(lvl)
                mask[row_idx, lo:hi] = 0.0

        return logits + mask.to(device=logits.device, dtype=logits.dtype)


@dataclass(frozen=True)
class DecodedCandidate:
    """Single decoded recommendation candidate with catalog validity and exact log-prob."""

    item_id: int | None
    sid_tokens: tuple[int, ...]
    raw_sid: tuple[int, ...] | None
    score: float
    token_log_probs: tuple[float, ...]
    is_valid: bool


@dataclass(frozen=True)
class GroupRollout:
    """Batched stochastic trajectories sampled for GRPO policy optimization."""

    response_ids: torch.Tensor  # (B, G, L)
    old_log_probs: torch.Tensor  # (B, G, L)
    item_ids: list[list[int | None]]  # (B, G)
    valid_mask: torch.Tensor  # (B, G) bool


@torch.no_grad()
def constrained_beam_search(
    model: Any,
    prompt_ids: Sequence[int],
    trie: SemanticTrieProtocol,
    vocab: RecVocab,
    *,
    beam_size: int = 12,
    top_k: int = 10,
    allowed_item_ids: Collection[int] | None = None,
    allowed_mask: int | None = None,
    prefix_boost_tokens: dict[tuple[int, ...], float] | None = None,
    boost_weight: float = 0.0,
) -> list[DecodedCandidate]:
    """Decode top-K guaranteed-valid catalog Semantic IDs via Prefix-Trie constrained beam search."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    mask = allowed_mask
    if mask is None and allowed_item_ids is not None:
        mask = trie.make_item_mask(allowed_item_ids)
    # If dynamic mask has zero valid items, gracefully fall back to static catalog
    if mask is not None and not trie.has_any_eligible(allowed_mask=mask):
        mask = None

    effective_beam = max(beam_size, top_k)
    prompt_t = torch.tensor(list(prompt_ids), dtype=torch.long, device=device)
    processor = TrieConstrainedLogitsProcessor(trie)

    # Active beams: list of (cumulative_score, generated_tokens, per_step_log_probs)
    beams: list[tuple[float, list[int], list[float]]] = [(0.0, [], [])]

    for step in range(vocab.sid_length):
        cur_num = len(beams)
        seq_len = prompt_t.shape[0] + step
        batch_ids = torch.empty((cur_num, seq_len), dtype=torch.long, device=device)
        batch_ids[:, : prompt_t.shape[0]] = prompt_t.unsqueeze(0)
        if step > 0:
            gen_tensor = torch.tensor([b[1] for b in beams], dtype=torch.long, device=device)
            batch_ids[:, prompt_t.shape[0] :] = gen_tensor

        logits = model(batch_ids)[:, -1, :]  # (cur_num, V)
        prefixes = [b[1] for b in beams]
        masked_logits = processor(logits, prefixes, allowed_masks=mask)
        log_probs = F.log_softmax(masked_logits.float(), dim=-1).cpu()

        next_beams: list[tuple[float, list[int], list[float]]] = []
        for b_idx, (cum_score, gen_toks, step_lps) in enumerate(beams):
            valid_toks = trie.allowed_next_tokens(gen_toks, allowed_mask=mask)
            if not valid_toks:
                continue
            row_lp = log_probs[b_idx]
            for tok in valid_toks:
                lp = float(row_lp[tok].item())
                new_gen = [*gen_toks, tok]
                bonus = 0.0
                if prefix_boost_tokens and boost_weight > 0.0:
                    bonus = boost_weight * prefix_boost_tokens.get(tuple(new_gen), 0.0)
                next_beams.append((cum_score + lp + bonus, new_gen, [*step_lps, lp]))

        next_beams.sort(key=lambda item: item[0], reverse=True)
        beams = next_beams[:effective_beam]
        if not beams:
            break

    if was_training:
        model.train()

    results: list[DecodedCandidate] = []
    for score, gen_toks, step_lps in beams[:top_k]:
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
    return results


@torch.no_grad()
def unconstrained_beam_search(
    model: Any,
    prompt_ids: Sequence[int],
    trie: SemanticTrieProtocol,
    vocab: RecVocab,
    *,
    beam_size: int = 12,
    top_k: int = 10,
) -> list[DecodedCandidate]:
    """Decode top-K Semantic IDs WITHOUT Prefix-Trie constraints (level-range only).

    Restricts each step solely to that level's token range so outputs are syntactically
    formatted as SID tuples, allowing exact measurement of invalid-SID hallucinations
    when Prefix-Trie constraints are disabled.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    effective_beam = max(beam_size, top_k)
    prompt_t = torch.tensor(list(prompt_ids), dtype=torch.long, device=device)
    beams: list[tuple[float, list[int], list[float]]] = [(0.0, [], [])]

    for step in range(vocab.sid_length):
        cur_num = len(beams)
        seq_len = prompt_t.shape[0] + step
        batch_ids = torch.empty((cur_num, seq_len), dtype=torch.long, device=device)
        batch_ids[:, : prompt_t.shape[0]] = prompt_t.unsqueeze(0)
        if step > 0:
            gen_tensor = torch.tensor([b[1] for b in beams], dtype=torch.long, device=device)
            batch_ids[:, prompt_t.shape[0] :] = gen_tensor

        logits = model(batch_ids)[:, -1, :].float()  # (cur_num, V)
        lo, hi = vocab.sid_level_token_range(step)
        level_logits = logits[:, lo:hi]
        level_log_probs = F.log_softmax(level_logits, dim=-1).cpu()

        branch_k = min(effective_beam, hi - lo)
        next_beams: list[tuple[float, list[int], list[float]]] = []
        for b_idx, (cum_score, gen_toks, step_lps) in enumerate(beams):
            top_vals, top_idxs = torch.topk(level_log_probs[b_idx], k=branch_k)
            for lp_val, rel_idx in zip(top_vals.tolist(), top_idxs.tolist(), strict=True):
                tok = lo + int(rel_idx)
                next_beams.append((cum_score + lp_val, [*gen_toks, tok], [*step_lps, lp_val]))

        next_beams.sort(key=lambda item: item[0], reverse=True)
        beams = next_beams[:effective_beam]

    if was_training:
        model.train()

    results: list[DecodedCandidate] = []
    for score, gen_toks, step_lps in beams[:top_k]:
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
    return results


@torch.no_grad()
def sample_constrained_group(
    model: Any,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    trie: SemanticTrieProtocol,
    vocab: RecVocab,
    *,
    group_size: int = 8,
    temperature: float = 1.0,
    allowed_masks: Sequence[int | None] | None = None,
) -> GroupRollout:
    """Sample ``G`` valid catalog SID trajectories per prompt in parallel for GRPO.

    Args:
        model: ``GenerativeRecTransformer`` policy model.
        prompt_ids: Left-padded prompt token IDs of shape ``(B, P)``.
        prompt_mask: Binary prompt attention mask of shape ``(B, P)`` (1=valid, 0=pad).
        trie: ``SemanticIDTrie`` enforcing catalog (and optional runtime) validity.
        vocab: Shared ``RecVocab``.
        group_size: Number of rollout trajectories ``G`` per prompt.
        temperature: Sampling temperature (> 0).
        allowed_masks: Optional per-prompt integer bitmasks of length ``B``.

    Returns:
        ``GroupRollout`` containing ``response_ids (B, G, L)``, ``old_log_probs (B, G, L)``
        evaluated under the policy's full-vocabulary log-softmax (matching
        ``evaluate_sequence_log_probs`` so initial GRPO ratios equal 1.0), and resolved
        ``item_ids``.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")

    device = prompt_ids.device
    batch_size, prompt_len = prompt_ids.shape
    sid_len = vocab.sid_length
    total_seqs = batch_size * group_size

    was_training = model.training
    model.eval()

    # Expand prompts to (B*G, P)
    cur_ids = (
        prompt_ids.unsqueeze(1)
        .expand(batch_size, group_size, prompt_len)
        .reshape(total_seqs, prompt_len)
    )
    cur_mask = (
        prompt_mask.unsqueeze(1)
        .expand(batch_size, group_size, prompt_len)
        .reshape(total_seqs, prompt_len)
    )

    expanded_masks: list[int | None] | None = None
    if allowed_masks is not None:
        expanded_masks = []
        for m in allowed_masks:
            expanded_masks.extend([m] * group_size)

    processor = TrieConstrainedLogitsProcessor(trie)
    prefixes: list[list[int]] = [[] for _ in range(total_seqs)]
    response_cols: list[torch.Tensor] = []
    old_lp_cols: list[torch.Tensor] = []

    for _step in range(sid_len):
        raw_logits = model(cur_ids, attention_mask=cur_mask)[:, -1, :].float()  # (B*G, V)
        full_log_probs = F.log_softmax(raw_logits, dim=-1)

        masked_logits = processor(raw_logits / temperature, prefixes, allowed_masks=expanded_masks)
        sample_probs = F.softmax(masked_logits, dim=-1)
        next_tokens = torch.multinomial(sample_probs, num_samples=1).squeeze(-1)  # (B*G,)

        chosen_lps = full_log_probs.gather(dim=-1, index=next_tokens.unsqueeze(-1)).squeeze(-1)
        response_cols.append(next_tokens)
        old_lp_cols.append(chosen_lps)

        next_list = next_tokens.detach().cpu().tolist()
        for row_idx, tok in enumerate(next_list):
            prefixes[row_idx].append(int(tok))

        cur_ids = torch.cat([cur_ids, next_tokens.unsqueeze(-1)], dim=1)
        cur_mask = torch.cat(
            [cur_mask, torch.ones((total_seqs, 1), device=device, dtype=cur_mask.dtype)],
            dim=1,
        )

    if was_training:
        model.train()

    response_ids = torch.stack(response_cols, dim=-1).view(batch_size, group_size, sid_len)
    old_log_probs = torch.stack(old_lp_cols, dim=-1).view(batch_size, group_size, sid_len)

    item_ids: list[list[int | None]] = []
    valid_flags: list[list[bool]] = []
    for b in range(batch_size):
        row_items: list[int | None] = []
        row_valid: list[bool] = []
        for g in range(group_size):
            tok_seq = prefixes[b * group_size + g]
            iid = trie.lookup_item(tok_seq)
            row_items.append(iid)
            row_valid.append(iid is not None)
        item_ids.append(row_items)
        valid_flags.append(row_valid)

    return GroupRollout(
        response_ids=response_ids,
        old_log_probs=old_log_probs,
        item_ids=item_ids,
        valid_mask=torch.tensor(valid_flags, dtype=torch.bool, device=device),
    )
