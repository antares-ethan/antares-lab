"""Compressed CSR + Hierarchical Bitset Prefix-Trie for large-scale constrained decoding.

Inspired by production accelerator-friendly constrained decoding architectures
(STATIC, KDD 2026 / arXiv:2602.22647; RoutingTrie), this module flattens the
multi-level Semantic ID prefix trie into contiguous Compressed Sparse Row (CSR)
arrays with:

  - **Hybrid dense top-level lookup** (O(1) direct indexing on hot root / L1 layers)
    paired with a compact sorted CSR sparse tail (O(log deg) binary search);
  - **Contiguous lexicographical leaf intervals** ``[leaf_start[u], leaf_end[u])``
    per internal node (8 bytes/node instead of O(N) per-node bitmasks);
  - **3-level hierarchical ``uint64`` availability bitset** (``CatalogBitset``) enabling
    O(1) dynamic out-of-stock (OOS) / eligibility toggling and O(1) subtree pruning
    without ever rebuilding the trie;
  - **Drop-in compatibility** with ``SemanticIDTrie``, ``TrieConstrainedLogitsProcessor``,
    ``constrained_beam_search``, ``sample_constrained_group``, and ``GenerativeRecAgent``.
"""

from __future__ import annotations

import sys
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from antares_lab.rec_agent.rq_vae import SemanticIDIndex
from antares_lab.rec_agent.trie import RecVocab, SemanticIDTrie

_MASK64: int = (1 << 64) - 1
_POPCOUNT_LUT: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _pack_bool_to_u64(bits: np.ndarray) -> np.ndarray:
    """Pack a 1D boolean/uint8 indicator array into little-endian ``uint64`` words."""
    n = int(bits.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.uint64)
    packed_bytes = np.packbits(bits.astype(np.uint8, copy=False), bitorder="little")
    rem = int(packed_bytes.shape[0]) % 8
    if rem != 0:
        packed_bytes = np.pad(packed_bytes, (0, 8 - rem), mode="constant", constant_values=0)
    return np.ascontiguousarray(packed_bytes.view("<u8").astype(np.uint64, copy=False))


def _build_summary_u64(words: np.ndarray) -> np.ndarray:
    """Summarize each 64-word block of ``words`` into a single non-zero indicator bit."""
    if words.size == 0:
        return np.empty(0, dtype=np.uint64)
    return _pack_bool_to_u64(words != 0)


def _any_bit_in_range(
    levels: tuple[np.ndarray, ...],
    lvl: int,
    start: int,
    end: int,
) -> bool:
    """Check whether any bit in ``[start, end)`` is set using hierarchical summaries in O(1)."""
    if start >= end:
        return False
    arr = levels[lvl]
    w_lo = start >> 6
    b_lo = start & 63
    w_hi = (end - 1) >> 6
    b_hi = (end - 1) & 63

    if w_lo == w_hi:
        mask = ((1 << (b_hi - b_lo + 1)) - 1) << b_lo
        return (int(arr[w_lo]) & mask) != 0

    lo_mask = _MASK64 ^ ((1 << b_lo) - 1)
    if (int(arr[w_lo]) & lo_mask) != 0:
        return True

    hi_mask = (1 << (b_hi + 1)) - 1
    if (int(arr[w_hi]) & hi_mask) != 0:
        return True

    mid_lo = w_lo + 1
    mid_hi = w_hi
    if mid_lo >= mid_hi:
        return False

    if lvl + 1 < len(levels):
        return _any_bit_in_range(levels, lvl + 1, mid_lo, mid_hi)
    return bool(np.any(arr[mid_lo:mid_hi]))


class CatalogBitset:
    """Compact 3-level hierarchical ``uint64`` bitset for O(1) leaf-range eligibility queries.

    Layout over ``N`` sorted catalog leaves:
      - ``l0``: ``ceil(N / 64)`` uint64 words (1 bit per leaf)
      - ``l1``: ``ceil(len(l0) / 64)`` uint64 words (1 bit per 64 leaves)
      - ``l2``: ``ceil(len(l1) / 64)`` uint64 words (1 bit per 4,096 leaves)

    For ``N = 1,000,000`` items, the full 3-level bitset consumes only ~127 KB.
    """

    __slots__ = ("_levels", "l0", "l1", "l2", "size")

    def __init__(
        self,
        size: int,
        l0: np.ndarray,
        l1: np.ndarray | None = None,
        l2: np.ndarray | None = None,
    ) -> None:
        if size < 0:
            raise ValueError(f"size must be >= 0, got {size}.")
        expected_l0 = (size + 63) >> 6
        if l0.dtype != np.uint64 or l0.ndim != 1 or int(l0.shape[0]) != expected_l0:
            raise ValueError(
                f"Expected 1D uint64 l0 of length {expected_l0}, got {l0.shape} ({l0.dtype})."
            )
        self.size = int(size)
        self.l0 = np.ascontiguousarray(l0, dtype=np.uint64)
        # Ensure unused tail bits beyond self.size are always cleared
        tail_bits = self.size & 63
        if tail_bits != 0 and self.l0.size > 0:
            self.l0[-1] = np.uint64(int(self.l0[-1]) & ((1 << tail_bits) - 1))
        self.l1 = _build_summary_u64(self.l0) if l1 is None else np.ascontiguousarray(l1)
        self.l2 = _build_summary_u64(self.l1) if l2 is None else np.ascontiguousarray(l2)
        self._levels: tuple[np.ndarray, np.ndarray, np.ndarray] = (self.l0, self.l1, self.l2)

    @classmethod
    def all_ones(cls, size: int) -> CatalogBitset:
        """Create a bitset with all ``size`` leaves marked eligible."""
        n_words = (size + 63) >> 6
        l0 = np.full(n_words, np.uint64(_MASK64), dtype=np.uint64)
        tail = size & 63
        if tail != 0 and n_words > 0:
            l0[-1] = np.uint64((1 << tail) - 1)
        return cls(size, l0)

    @classmethod
    def all_zeros(cls, size: int) -> CatalogBitset:
        """Create an empty bitset with zero eligible leaves."""
        n_words = (size + 63) >> 6
        return cls(size, np.zeros(n_words, dtype=np.uint64))

    @classmethod
    def from_bool_mask(cls, mask: np.ndarray) -> CatalogBitset:
        """Construct a ``CatalogBitset`` from a 1D boolean array of length ``N``."""
        arr = np.asarray(mask, dtype=np.bool_)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D boolean mask, got shape {arr.shape}.")
        return cls(int(arr.shape[0]), _pack_bool_to_u64(arr))

    @classmethod
    def from_leaf_indices(
        cls, size: int, leaf_indices: np.ndarray | Sequence[int]
    ) -> CatalogBitset:
        """Construct a ``CatalogBitset`` marking only ``leaf_indices`` eligible."""
        idx = np.asarray(leaf_indices, dtype=np.int64)
        if idx.size == 0:
            return cls.all_zeros(size)
        if idx.min() < 0 or idx.max() >= size:
            raise IndexError(f"Leaf indices out of range [0, {size}).")
        bools = np.zeros(size, dtype=np.bool_)
        bools[idx] = True
        return cls(size, _pack_bool_to_u64(bools))

    def clone(self) -> CatalogBitset:
        """Return an independent deep copy of this bitset."""
        return CatalogBitset(
            self.size,
            self.l0.copy(),
            self.l1.copy(),
            self.l2.copy(),
        )

    def _sync_summary_for_word(self, w0: int) -> None:
        w1 = w0 >> 6
        b1 = w0 & 63
        if int(self.l0[w0]) != 0:
            self.l1[w1] = np.uint64(int(self.l1[w1]) | (1 << b1))
        else:
            self.l1[w1] = np.uint64(int(self.l1[w1]) & ~(1 << b1))

        w2 = w1 >> 6
        b2 = w1 & 63
        if int(self.l1[w1]) != 0:
            self.l2[w2] = np.uint64(int(self.l2[w2]) | (1 << b2))
        else:
            self.l2[w2] = np.uint64(int(self.l2[w2]) & ~(1 << b2))

    def set_leaf(self, leaf_idx: int, value: bool) -> None:
        """Toggle a single leaf bit in O(1) while maintaining L1/L2 summaries."""
        if leaf_idx < 0 or leaf_idx >= self.size:
            raise IndexError(f"leaf_idx {leaf_idx} out of bounds for size {self.size}.")
        w0 = leaf_idx >> 6
        b0 = leaf_idx & 63
        cur = int(self.l0[w0])
        nxt = (cur | (1 << b0)) if value else (cur & ~(1 << b0))
        if nxt == cur:
            return
        self.l0[w0] = np.uint64(nxt)
        self._sync_summary_for_word(w0)

    def set_leaves(self, leaf_indices: np.ndarray | Sequence[int], value: bool) -> None:
        """Vectorized batch toggle of leaf availability bits with exact summary sync."""
        idx = np.asarray(leaf_indices, dtype=np.int64)
        if idx.size == 0:
            return
        if idx.min() < 0 or idx.max() >= self.size:
            raise IndexError(f"Leaf indices out of range [0, {self.size}).")
        words = idx >> 6
        bits = np.uint64(1) << (idx & 63).astype(np.uint64)
        if value:
            np.bitwise_or.at(self.l0, words, bits)
        else:
            np.bitwise_and.at(self.l0, words, ~bits)
        # Recompute summaries fast in C if many words touched, else O(k) targeted sync
        unique_words = np.unique(words)
        if unique_words.size > max(64, self.l0.size // 16):
            self.l1 = _build_summary_u64(self.l0)
            self.l2 = _build_summary_u64(self.l1)
            self._levels = (self.l0, self.l1, self.l2)
        else:
            for w0 in unique_words.tolist():
                self._sync_summary_for_word(int(w0))

    def is_leaf_set(self, leaf_idx: int) -> bool:
        """Return whether leaf ``leaf_idx`` is eligible in O(1)."""
        if leaf_idx < 0 or leaf_idx >= self.size:
            return False
        return (int(self.l0[leaf_idx >> 6]) & (1 << (leaf_idx & 63))) != 0

    def any(self) -> bool:
        """Return ``True`` if at least one leaf is eligible."""
        return bool(self.l2.size > 0 and np.any(self.l2))

    def count(self) -> int:
        """Return the exact number of eligible leaves."""
        if self.l0.size == 0:
            return 0
        return int(_POPCOUNT_LUT[self.l0.view(np.uint8)].sum())

    def any_in_range(self, start: int, end: int) -> bool:
        """Return ``True`` iff at least one leaf in ``[start, end)`` is eligible (O(1))."""
        lo = max(0, start)
        hi = min(self.size, end)
        if lo >= hi:
            return False
        return _any_bit_in_range(self._levels, 0, lo, hi)

    def intersect(self, other: CatalogBitset) -> CatalogBitset:
        """Return a new bitset representing the bitwise intersection of two bitsets."""
        if self.size != other.size:
            raise ValueError(f"Bitset size mismatch: {self.size} vs {other.size}.")
        return CatalogBitset(self.size, np.bitwise_and(self.l0, other.l0))

    def memory_bytes(self) -> int:
        """Exact byte footprint of all underlying uint64 arrays."""
        return int(self.l0.nbytes + self.l1.nbytes + self.l2.nbytes)


@dataclass(frozen=True)
class CompressedTrieStats:
    """Memory and structural telemetry for a ``CompressedSemanticIDTrie``."""

    num_items: int
    sid_length: int
    num_internal_nodes: int
    num_edges: int
    vocab_size: int
    dense_top_levels: int
    total_bytes: int
    bytes_per_item: float
    memory_breakdown: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_items": self.num_items,
            "sid_length": self.sid_length,
            "num_internal_nodes": self.num_internal_nodes,
            "num_edges": self.num_edges,
            "vocab_size": self.vocab_size,
            "dense_top_levels": self.dense_top_levels,
            "total_bytes": self.total_bytes,
            "bytes_per_item": round(self.bytes_per_item, 3),
            "memory_breakdown": dict(self.memory_breakdown),
        }


class CompressedSemanticIDTrie:
    """STATIC-style Compressed Sparse Row (CSR) + Bitset Prefix-Trie for Semantic IDs.

    Replaces pointer-chasing Python ``_TrieNode`` / ``dict`` trees and quadratic
    per-node integer bitmasks with flat contiguous NumPy arrays:

      - ``indptr (M_int + 1,)``, ``edge_tokens (E,)``, ``edge_targets (E,)``
      - ``node_leaf_start (M_int,)``, ``node_leaf_end (M_int,)``
      - ``leaf_item_ids (N,)``, ``leaf_sids (N, L)``
      - Hybrid dense root (and optional L1) transition tables for O(1) hot-layer steps
      - Built-in 3-level ``CatalogBitset`` for instant O(1) live OOS toggling without rebuild
    """

    def __init__(
        self,
        *,
        vocab: RecVocab,
        indptr: np.ndarray,
        edge_tokens: np.ndarray,
        edge_targets: np.ndarray,
        node_leaf_start: np.ndarray,
        node_leaf_end: np.ndarray,
        level_offsets: tuple[int, ...],
        leaf_item_ids: np.ndarray,
        leaf_sids: np.ndarray,
        dense_item_to_leaf: np.ndarray | None,
        sorted_item_ids: np.ndarray | None,
        sorted_item_to_leaf: np.ndarray | None,
        root_dense_next: np.ndarray,
        l1_dense_next: np.ndarray | None,
    ) -> None:
        self.vocab = vocab
        self.sid_length = vocab.sid_length
        self.indptr = indptr
        self.edge_tokens = edge_tokens
        self.edge_targets = edge_targets
        self.node_leaf_start = node_leaf_start
        self.node_leaf_end = node_leaf_end
        self.level_offsets = level_offsets
        self.leaf_item_ids = leaf_item_ids
        self.leaf_sids = leaf_sids
        self._dense_item_to_leaf = dense_item_to_leaf
        self._sorted_item_ids = sorted_item_ids
        self._sorted_item_to_leaf = sorted_item_to_leaf
        self._root_dense_next = root_dense_next
        self._l1_dense_next = l1_dense_next

        self._num_items = int(leaf_item_ids.shape[0])
        self._availability = CatalogBitset.all_ones(self._num_items)
        self._all_available = True
        self._last_int_mask_cache: tuple[int, CatalogBitset] | None = None

        self._l0_offset = vocab.sid_level_offsets[0]
        self._l0_size = vocab.sid_level_sizes[0]
        self._l1_offset = vocab.sid_level_offsets[1] if self.sid_length >= 2 else 0
        self._l1_size = vocab.sid_level_sizes[1] if self.sid_length >= 2 else 0

    @classmethod
    def from_token_sids(
        cls,
        token_sids: np.ndarray,
        item_ids: np.ndarray | Sequence[int] | None,
        vocab: RecVocab,
        *,
        dense_l1_max_entries: int = 65_536,
    ) -> CompressedSemanticIDTrie:
        """Build a ``CompressedSemanticIDTrie`` from vocab-encoded SID arrays in vectorized NumPy.

        Args:
            token_sids: Integer array of shape ``(N, sid_length)`` containing vocab token IDs.
            item_ids: Optional unique non-negative item IDs of shape ``(N,)`` (defaults to ``0..N-1``).
            vocab: Shared ``RecVocab`` defining SID length and per-level token ranges.
            dense_l1_max_entries: Maximum ``V_0 * V_1`` table entries for optional O(1) L1 dense
                lookup table; set to ``0`` to keep only the root dense table.
        """
        sids_arr = np.asarray(token_sids)
        sid_len = vocab.sid_length
        if sids_arr.ndim != 2 or int(sids_arr.shape[1]) != sid_len:
            raise ValueError(
                f"Expected token_sids of shape (N, {sid_len}), got {tuple(sids_arr.shape)}."
            )

        n_items = int(sids_arr.shape[0])
        tok_dtype: Any = np.uint16 if vocab.vocab_size <= 65_535 else np.int32
        l0_size = vocab.sid_level_sizes[0]

        if n_items == 0:
            return cls(
                vocab=vocab,
                indptr=np.zeros(1, dtype=np.int32),
                edge_tokens=np.empty(0, dtype=tok_dtype),
                edge_targets=np.empty(0, dtype=np.int32),
                node_leaf_start=np.empty(0, dtype=np.int32),
                node_leaf_end=np.empty(0, dtype=np.int32),
                level_offsets=(0,) * (sid_len + 1),
                leaf_item_ids=np.empty(0, dtype=np.int32),
                leaf_sids=np.empty((0, sid_len), dtype=tok_dtype),
                dense_item_to_leaf=np.empty(0, dtype=np.int32),
                sorted_item_ids=None,
                sorted_item_to_leaf=None,
                root_dense_next=np.full(l0_size, -1, dtype=np.int32),
                l1_dense_next=None,
            )

        if int(sids_arr.min()) < 0 or int(sids_arr.max()) >= vocab.vocab_size:
            raise ValueError(f"token_sids entries must lie within [0, {vocab.vocab_size}).")

        if item_ids is None:
            ids_i64 = np.arange(n_items, dtype=np.int64)
        else:
            ids_i64 = np.asarray(item_ids, dtype=np.int64)
            if ids_i64.ndim != 1 or int(ids_i64.shape[0]) != n_items:
                raise ValueError(f"Expected 1D item_ids of length {n_items}, got {ids_i64.shape}.")
            if int(ids_i64.min()) < 0:
                raise ValueError("item_ids must be non-negative integers.")

        sids_typed = np.ascontiguousarray(sids_arr, dtype=tok_dtype)

        # Lexicographical sort by (t_0, t_1, ..., t_{L-1}) makes every trie subtree
        # correspond to a contiguous leaf slice [leaf_start, leaf_end).
        order = np.lexsort([sids_typed[:, col] for col in range(sid_len - 1, -1, -1)])
        sorted_sids = np.ascontiguousarray(sids_typed[order], dtype=tok_dtype)
        sorted_ids_i64 = ids_i64[order]

        if n_items > 1 and not bool(np.all(np.any(sorted_sids[1:] != sorted_sids[:-1], axis=1))):
            raise ValueError("Duplicate Semantic ID detected; catalog SIDs must be unique.")

        max_item_id = int(sorted_ids_i64.max())
        id_dtype: Any = np.int32 if max_item_id <= np.iinfo(np.int32).max else np.int64
        leaf_item_ids = np.ascontiguousarray(sorted_ids_i64, dtype=id_dtype)

        # Build compact item_id -> leaf_pos reverse index (zero Python dicts)
        dense_item_to_leaf: np.ndarray | None = None
        sorted_item_ids_map: np.ndarray | None = None
        sorted_item_to_leaf_map: np.ndarray | None = None
        if max_item_id < max(2 * n_items, 1024):
            dense_item_to_leaf = np.full(max_item_id + 1, -1, dtype=np.int32)
            # Detect duplicate item IDs cleanly
            if item_ids is not None:
                counts = np.bincount(sorted_ids_i64, minlength=max_item_id + 1)
                if int(counts.max()) > 1:
                    raise ValueError("Duplicate item_id detected; item_ids must be unique.")
            dense_item_to_leaf[sorted_ids_i64] = np.arange(n_items, dtype=np.int32)
        else:
            id_order = np.argsort(sorted_ids_i64, kind="mergesort")
            sorted_item_ids_map = np.ascontiguousarray(sorted_ids_i64[id_order], dtype=id_dtype)
            if n_items > 1 and bool(np.any(sorted_item_ids_map[1:] == sorted_item_ids_map[:-1])):
                raise ValueError("Duplicate item_id detected; item_ids must be unique.")
            sorted_item_to_leaf_map = np.ascontiguousarray(id_order, dtype=np.int32)

        # Vectorized level-by-level CSR assembly across internal depths 0 .. L - 1
        parent_starts = np.array([0], dtype=np.int32)
        parent_ends = np.array([n_items], dtype=np.int32)
        cum_prefix_change = np.zeros(max(0, n_items - 1), dtype=np.bool_)

        all_node_starts: list[np.ndarray] = [parent_starts]
        all_node_ends: list[np.ndarray] = [parent_ends]
        all_edge_counts: list[np.ndarray] = []
        all_edge_tokens: list[np.ndarray] = []
        all_edge_targets: list[np.ndarray] = []
        level_offsets_list: list[int] = [0]

        total_internal_nodes = 1
        for depth in range(sid_len):
            num_parents = int(parent_starts.shape[0])
            if n_items > 1:
                diff_d = sorted_sids[1:, depth] != sorted_sids[:-1, depth]
                cum_prefix_change = cum_prefix_change | diff_d
                change_idx = np.flatnonzero(cum_prefix_change)
                edge_leaf_starts = np.empty(change_idx.size + 1, dtype=np.int32)
                edge_leaf_starts[0] = 0
                edge_leaf_starts[1:] = (change_idx + 1).astype(np.int32)
            else:
                edge_leaf_starts = np.zeros(1, dtype=np.int32)

            edge_leaf_ends = np.empty_like(edge_leaf_starts)
            edge_leaf_ends[:-1] = edge_leaf_starts[1:]
            edge_leaf_ends[-1] = n_items

            edge_toks_d = np.ascontiguousarray(
                sorted_sids[edge_leaf_starts, depth], dtype=tok_dtype
            )
            parent_local_ids = np.searchsorted(parent_ends, edge_leaf_starts, side="right")
            edge_counts_d = np.bincount(parent_local_ids, minlength=num_parents).astype(
                np.int32, copy=False
            )

            num_edges_d = int(edge_toks_d.shape[0])
            if depth < sid_len - 1:
                next_offset = total_internal_nodes
                edge_targets_d = np.arange(next_offset, next_offset + num_edges_d, dtype=np.int32)
                level_offsets_list.append(total_internal_nodes)
                total_internal_nodes += num_edges_d
                all_node_starts.append(edge_leaf_starts)
                all_node_ends.append(edge_leaf_ends)
                parent_starts = edge_leaf_starts
                parent_ends = edge_leaf_ends
            else:
                # Final level: edges point directly to sorted leaf indices 0 .. N - 1
                edge_targets_d = np.arange(num_edges_d, dtype=np.int32)
                level_offsets_list.append(total_internal_nodes)

            all_edge_counts.append(edge_counts_d)
            all_edge_tokens.append(edge_toks_d)
            all_edge_targets.append(edge_targets_d)

        edge_counts_all = np.concatenate(all_edge_counts)
        indptr = np.empty(total_internal_nodes + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(edge_counts_all, out=indptr[1:])

        edge_tokens = np.ascontiguousarray(np.concatenate(all_edge_tokens), dtype=tok_dtype)
        edge_targets = np.ascontiguousarray(np.concatenate(all_edge_targets), dtype=np.int32)
        node_leaf_start = np.ascontiguousarray(np.concatenate(all_node_starts), dtype=np.int32)
        node_leaf_end = np.ascontiguousarray(np.concatenate(all_node_ends), dtype=np.int32)

        # Build STATIC-style hybrid dense top-layer lookup tables
        root_dense_next = np.full(l0_size, -1, dtype=np.int32)
        l0_offset = vocab.sid_level_offsets[0]
        r_start, r_end = int(indptr[0]), int(indptr[1])
        r_toks = edge_tokens[r_start:r_end].astype(np.int32) - l0_offset
        valid_r = (r_toks >= 0) & (r_toks < l0_size)
        root_dense_next[r_toks[valid_r]] = edge_targets[r_start:r_end][valid_r]

        l1_dense_next: np.ndarray | None = None
        if sid_len >= 3:
            l1_size = vocab.sid_level_sizes[1]
            l1_offset = vocab.sid_level_offsets[1]
            if l0_size * l1_size <= dense_l1_max_entries:
                l1_dense_next = np.full((l0_size, l1_size), -1, dtype=np.int32)
                for rel_c0 in range(l0_size):
                    child_node = int(root_dense_next[rel_c0])
                    if child_node < 0:
                        continue
                    e0, e1 = int(indptr[child_node]), int(indptr[child_node + 1])
                    if e0 == e1:
                        continue
                    c1_toks = edge_tokens[e0:e1].astype(np.int32) - l1_offset
                    valid_c1 = (c1_toks >= 0) & (c1_toks < l1_size)
                    l1_dense_next[rel_c0, c1_toks[valid_c1]] = edge_targets[e0:e1][valid_c1]

        return cls(
            vocab=vocab,
            indptr=indptr,
            edge_tokens=edge_tokens,
            edge_targets=edge_targets,
            node_leaf_start=node_leaf_start,
            node_leaf_end=node_leaf_end,
            level_offsets=tuple(level_offsets_list),
            leaf_item_ids=leaf_item_ids,
            leaf_sids=sorted_sids,
            dense_item_to_leaf=dense_item_to_leaf,
            sorted_item_ids=sorted_item_ids_map,
            sorted_item_to_leaf=sorted_item_to_leaf_map,
            root_dense_next=root_dense_next,
            l1_dense_next=l1_dense_next,
        )

    @classmethod
    def from_raw_sids(
        cls,
        raw_sids: np.ndarray,
        item_ids: np.ndarray | Sequence[int] | None,
        vocab: RecVocab,
        *,
        dense_l1_max_entries: int = 65_536,
    ) -> CompressedSemanticIDTrie:
        """Build a ``CompressedSemanticIDTrie`` directly from raw ``(c_0, ..., c_{L-1}, d)`` arrays."""
        raw_arr = np.asarray(raw_sids, dtype=np.int32)
        sid_len = vocab.sid_length
        if raw_arr.ndim != 2 or int(raw_arr.shape[1]) != sid_len:
            raise ValueError(
                f"Expected raw_sids of shape (N, {sid_len}), got {tuple(raw_arr.shape)}."
            )
        if raw_arr.shape[0] > 0:
            for lvl in range(sid_len):
                col = raw_arr[:, lvl]
                if int(col.min()) < 0 or int(col.max()) >= vocab.sid_level_sizes[lvl]:
                    raise ValueError(
                        f"Raw SID code at level {lvl} out of range [0, {vocab.sid_level_sizes[lvl]})."
                    )
        offsets = np.asarray(vocab.sid_level_offsets, dtype=np.int32).reshape(1, sid_len)
        token_sids = raw_arr + offsets
        return cls.from_token_sids(
            token_sids,
            item_ids,
            vocab,
            dense_l1_max_entries=dense_l1_max_entries,
        )

    @classmethod
    def from_index(
        cls,
        sid_index: SemanticIDIndex,
        vocab: RecVocab,
        *,
        dense_l1_max_entries: int = 65_536,
    ) -> CompressedSemanticIDTrie:
        """Build a ``CompressedSemanticIDTrie`` from an existing ``SemanticIDIndex``."""
        if not sid_index.item_to_sid:
            return cls.from_raw_sids(
                np.empty((0, vocab.sid_length), dtype=np.int32),
                np.empty(0, dtype=np.int64),
                vocab,
                dense_l1_max_entries=dense_l1_max_entries,
            )
        items_sorted = sorted(sid_index.item_to_sid.items())
        item_ids = np.array([iid for iid, _ in items_sorted], dtype=np.int64)
        raw_sids = np.array([sid for _, sid in items_sorted], dtype=np.int32)
        return cls.from_raw_sids(
            raw_sids,
            item_ids,
            vocab,
            dense_l1_max_entries=dense_l1_max_entries,
        )

    @classmethod
    def from_semantic_trie(
        cls,
        trie: SemanticIDTrie,
        *,
        dense_l1_max_entries: int = 65_536,
    ) -> CompressedSemanticIDTrie:
        """Convert an existing pointer-based ``SemanticIDTrie`` into a compressed CSR trie."""
        items_sorted = sorted(trie._item_to_tokens.items())
        if not items_sorted:
            return cls.from_token_sids(
                np.empty((0, trie.vocab.sid_length), dtype=np.int32),
                np.empty(0, dtype=np.int64),
                trie.vocab,
                dense_l1_max_entries=dense_l1_max_entries,
            )
        item_ids = np.array([iid for iid, _ in items_sorted], dtype=np.int64)
        token_sids = np.array([toks for _, toks in items_sorted], dtype=np.int32)
        return cls.from_token_sids(
            token_sids,
            item_ids,
            trie.vocab,
            dense_l1_max_entries=dense_l1_max_entries,
        )

    @property
    def num_items(self) -> int:
        return self._num_items

    @property
    def num_internal_nodes(self) -> int:
        return int(self.node_leaf_start.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_tokens.shape[0])

    @property
    def available_count(self) -> int:
        """Number of currently available (in-stock / globally eligible) items."""
        return self._num_items if self._all_available else self._availability.count()

    @property
    def all_items_mask(self) -> int:
        """Legacy integer bitmask union of all catalog item IDs (computed on demand)."""
        return self.make_item_mask(self.leaf_item_ids.tolist())

    @staticmethod
    def make_item_mask(item_ids: Collection[int]) -> int:
        """Encode non-negative item IDs into a Python integer bitmask (``SemanticIDTrie`` parity)."""
        mask = 0
        for item_id in item_ids:
            mask |= 1 << int(item_id)
        return mask

    def _item_id_to_leaf(self, item_id: int) -> int:
        iid = int(item_id)
        if iid < 0 or self._num_items == 0:
            return -1
        if self._dense_item_to_leaf is not None:
            if iid >= int(self._dense_item_to_leaf.shape[0]):
                return -1
            return int(self._dense_item_to_leaf[iid])
        assert self._sorted_item_ids is not None and self._sorted_item_to_leaf is not None
        pos = int(np.searchsorted(self._sorted_item_ids, iid))
        if pos < self._num_items and int(self._sorted_item_ids[pos]) == iid:
            return int(self._sorted_item_to_leaf[pos])
        return -1

    def _item_ids_to_leaves(self, item_ids: Collection[int]) -> np.ndarray:
        if self._num_items == 0 or not item_ids:
            return np.empty(0, dtype=np.int32)
        arr = np.fromiter((int(i) for i in item_ids), dtype=np.int64)
        valid_nonneg = arr[arr >= 0]
        if valid_nonneg.size == 0:
            return np.empty(0, dtype=np.int32)
        if self._dense_item_to_leaf is not None:
            in_bounds = valid_nonneg[valid_nonneg < int(self._dense_item_to_leaf.shape[0])]
            if in_bounds.size == 0:
                return np.empty(0, dtype=np.int32)
            leaves = self._dense_item_to_leaf[in_bounds]
            return leaves[leaves >= 0]
        assert self._sorted_item_ids is not None and self._sorted_item_to_leaf is not None
        pos = np.searchsorted(self._sorted_item_ids, valid_nonneg)
        in_range = pos < self._num_items
        pos_ok = pos[in_range]
        ids_ok = valid_nonneg[in_range]
        matched = self._sorted_item_ids[pos_ok] == ids_ok
        return self._sorted_item_to_leaf[pos_ok[matched]]

    def make_bitset(self, item_ids: Collection[int]) -> CatalogBitset:
        """Encode eligible ``item_ids`` into a compact ``CatalogBitset`` for fast filtering."""
        leaves = self._item_ids_to_leaves(item_ids)
        return CatalogBitset.from_leaf_indices(self._num_items, leaves)

    def _bitset_from_int_mask(self, allowed_mask: int) -> CatalogBitset:
        if allowed_mask < 0:
            raise ValueError("allowed_mask must be a non-negative integer bitmask.")
        if self._num_items == 0 or allowed_mask == 0:
            return CatalogBitset.all_zeros(self._num_items)

        cached = self._last_int_mask_cache
        if cached is not None and (cached[0] is allowed_mask or cached[0] == allowed_mask):
            return cached[1]

        bit_len = allowed_mask.bit_length()
        n_bytes = (bit_len + 7) >> 3
        raw_bytes = np.frombuffer(allowed_mask.to_bytes(n_bytes, "little"), dtype=np.uint8)
        unpacked = np.unpackbits(raw_bytes, bitorder="little")  # length = n_bytes * 8
        in_range = self.leaf_item_ids < unpacked.shape[0]
        leaf_bools = np.zeros(self._num_items, dtype=np.bool_)
        leaf_bools[in_range] = unpacked[self.leaf_item_ids[in_range]] != 0
        bitset = CatalogBitset.from_bool_mask(leaf_bools)
        self._last_int_mask_cache = (allowed_mask, bitset)
        return bitset

    # ── Dynamic OOS / Live Availability Controls (Zero Trie Rebuild) ──────────

    def set_item_available(self, item_id: int, available: bool) -> bool:
        """Toggle live availability for one item in O(1) without rebuilding the trie.

        Returns ``True`` if ``item_id`` exists in the trie, ``False`` otherwise.
        """
        leaf = self._item_id_to_leaf(item_id)
        if leaf < 0:
            return False
        self._availability.set_leaf(leaf, bool(available))
        self._all_available = self._availability.count() == self._num_items
        return True

    def set_items_available(self, item_ids: Collection[int], available: bool) -> int:
        """Batch-toggle live availability for multiple items without rebuilding the trie.

        Returns the number of catalog items matched.
        """
        leaves = self._item_ids_to_leaves(item_ids)
        if leaves.size == 0:
            return 0
        self._availability.set_leaves(leaves, bool(available))
        self._all_available = self._availability.count() == self._num_items
        return int(np.unique(leaves).size)

    def set_available_items(self, available_item_ids: Collection[int] | None) -> None:
        """Replace the live global availability bitset in-place (``None`` resets all available)."""
        if available_item_ids is None:
            self.reset_availability()
            return
        self._availability = self.make_bitset(available_item_ids)
        self._all_available = self._availability.count() == self._num_items

    def reset_availability(self) -> None:
        """Mark all catalog items available in-place without rebuilding the trie."""
        self._availability = CatalogBitset.all_ones(self._num_items)
        self._all_available = True

    def _resolve_effective_bitset(
        self,
        *,
        allowed_item_ids: Collection[int] | None = None,
        allowed_mask: int | None = None,
        allowed_bitset: CatalogBitset | None = None,
    ) -> CatalogBitset | None:
        """Combine optional per-request filter with live global OOS availability bitset."""
        req: CatalogBitset | None = allowed_bitset
        if req is None and allowed_mask is not None:
            req = self._bitset_from_int_mask(allowed_mask)
        elif req is None and allowed_item_ids is not None:
            req = self.make_bitset(allowed_item_ids)

        if req is None:
            return None if self._all_available else self._availability
        if self._all_available:
            return req
        return self._availability.intersect(req)

    # ── Core CSR Navigation & Constrained Decoding API ────────────────────────

    def step_node(self, node_id: int, depth: int, token: int) -> int:
        """Advance one transition from ``node_id`` at ``depth`` on ``token``.

        Returns the child internal node ID for ``depth < sid_length - 1``, the sorted
        leaf index for ``depth == sid_length - 1``, or ``-1`` if no such edge exists.
        """
        if node_id < 0 or depth < 0 or depth >= self.sid_length or self._num_items == 0:
            return -1
        tok = int(token)
        if depth == 0:
            rel = tok - self._l0_offset
            if 0 <= rel < self._l0_size:
                return int(self._root_dense_next[rel])
            return -1

        start = int(self.indptr[node_id])
        end = int(self.indptr[node_id + 1])
        if start >= end:
            return -1
        row_toks = self.edge_tokens[start:end]
        pos = int(np.searchsorted(row_toks, tok))
        if pos < (end - start) and int(row_toks[pos]) == tok:
            return int(self.edge_targets[start + pos])
        return -1

    def _walk_internal_node(self, prefix_tokens: Sequence[int]) -> int:
        """Walk ``prefix_tokens`` (length ``0 .. sid_length - 1``) to an internal node ID or ``-1``."""
        plen = len(prefix_tokens)
        if self._num_items == 0 or plen >= self.sid_length:
            return -1
        if plen == 0:
            return 0
        # Fast O(1) hybrid dense jump across L0 (+ L1 when dense table is enabled)
        t0 = int(prefix_tokens[0])
        rel0 = t0 - self._l0_offset
        if not (0 <= rel0 < self._l0_size):
            return -1
        if plen >= 2 and self._l1_dense_next is not None:
            rel1 = int(prefix_tokens[1]) - self._l1_offset
            if not (0 <= rel1 < self._l1_size):
                return -1
            node_id = int(self._l1_dense_next[rel0, rel1])
            start_depth = 2
        else:
            node_id = int(self._root_dense_next[rel0])
            start_depth = 1

        if node_id < 0:
            return -1
        for depth in range(start_depth, plen):
            node_id = self.step_node(node_id, depth, int(prefix_tokens[depth]))
            if node_id < 0:
                return -1
        return node_id

    def has_any_eligible(
        self,
        *,
        allowed_item_ids: Collection[int] | None = None,
        allowed_mask: int | None = None,
        allowed_bitset: CatalogBitset | None = None,
    ) -> bool:
        """Return ``True`` if at least one catalog item satisfies live + runtime filters."""
        if self._num_items == 0:
            return False
        bs = self._resolve_effective_bitset(
            allowed_item_ids=allowed_item_ids,
            allowed_mask=allowed_mask,
            allowed_bitset=allowed_bitset,
        )
        return True if bs is None else bs.any()

    def allowed_next_tokens_from_node(
        self,
        node_id: int,
        depth: int,
        *,
        allowed_bitset: CatalogBitset | None = None,
    ) -> list[int]:
        """Return valid outgoing vocab tokens from ``node_id`` at ``depth`` (zero prefix walk)."""
        if node_id < 0 or depth < 0 or depth >= self.sid_length or self._num_items == 0:
            return []
        start = int(self.indptr[node_id])
        end = int(self.indptr[node_id + 1])
        if start >= end:
            return []

        if allowed_bitset is None:
            return [int(t) for t in self.edge_tokens[start:end].tolist()]

        out: list[int] = []
        is_leaf_level = depth == self.sid_length - 1
        if is_leaf_level:
            for e in range(start, end):
                if allowed_bitset.is_leaf_set(int(self.edge_targets[e])):
                    out.append(int(self.edge_tokens[e]))
        else:
            for e in range(start, end):
                child = int(self.edge_targets[e])
                if allowed_bitset.any_in_range(
                    int(self.node_leaf_start[child]),
                    int(self.node_leaf_end[child]),
                ):
                    out.append(int(self.edge_tokens[e]))
        return out

    def allowed_next_tokens(
        self,
        prefix_tokens: Sequence[int],
        *,
        allowed_item_ids: Collection[int] | None = None,
        allowed_mask: int | None = None,
        allowed_bitset: CatalogBitset | None = None,
    ) -> list[int]:
        """Return valid next vocab token IDs continuing ``prefix_tokens``."""
        plen = len(prefix_tokens)
        if self._num_items == 0 or plen >= self.sid_length:
            return []
        node_id = self._walk_internal_node(prefix_tokens)
        if node_id < 0:
            return []
        effective_bs = self._resolve_effective_bitset(
            allowed_item_ids=allowed_item_ids,
            allowed_mask=allowed_mask,
            allowed_bitset=allowed_bitset,
        )
        return self.allowed_next_tokens_from_node(node_id, plen, allowed_bitset=effective_bs)

    def batch_allowed_mask(
        self,
        prefixes: Sequence[Sequence[int]],
        *,
        allowed_masks: Sequence[int | None] | int | None = None,
        allowed_bitsets: Sequence[CatalogBitset | None] | CatalogBitset | None = None,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Build a boolean ``(B, vocab_size)`` mask tensor marking allowed next tokens."""
        bsz = len(prefixes)
        mask = torch.zeros((bsz, self.vocab.vocab_size), dtype=torch.bool)
        for row_idx, prefix in enumerate(prefixes):
            row_int_mask = (
                allowed_masks[row_idx] if isinstance(allowed_masks, Sequence) else allowed_masks
            )
            row_bs = (
                allowed_bitsets[row_idx]
                if isinstance(allowed_bitsets, Sequence)
                else allowed_bitsets
            )
            valid = self.allowed_next_tokens(
                prefix, allowed_mask=row_int_mask, allowed_bitset=row_bs
            )
            if valid:
                mask[row_idx, valid] = True
        return mask.to(device=device)

    def lookup_item(self, sid_tokens: Sequence[int]) -> int | None:
        """Return the catalog ``item_id`` for a full vocab-encoded SID, or ``None`` if invalid."""
        if len(sid_tokens) != self.sid_length or self._num_items == 0:
            return None
        parent_node = self._walk_internal_node(sid_tokens[:-1])
        if parent_node < 0:
            return None
        leaf_idx = self.step_node(parent_node, self.sid_length - 1, int(sid_tokens[-1]))
        if leaf_idx < 0:
            return None
        return int(self.leaf_item_ids[leaf_idx])

    def tokens_for_item(self, item_id: int) -> tuple[int, ...]:
        """Return the vocab-encoded Semantic ID tuple for ``item_id``."""
        leaf = self._item_id_to_leaf(item_id)
        if leaf < 0:
            raise KeyError(f"item_id {item_id} not found in CompressedSemanticIDTrie.")
        return tuple(int(t) for t in self.leaf_sids[leaf].tolist())

    def is_valid_sid_tokens(
        self,
        sid_tokens: Sequence[int],
        *,
        allowed_item_ids: Collection[int] | None = None,
        allowed_mask: int | None = None,
        allowed_bitset: CatalogBitset | None = None,
    ) -> bool:
        """Check whether ``sid_tokens`` maps to a valid and eligible catalog item."""
        if len(sid_tokens) != self.sid_length or self._num_items == 0:
            return False
        parent_node = self._walk_internal_node(sid_tokens[:-1])
        if parent_node < 0:
            return False
        leaf_idx = self.step_node(parent_node, self.sid_length - 1, int(sid_tokens[-1]))
        if leaf_idx < 0:
            return False
        effective_bs = self._resolve_effective_bitset(
            allowed_item_ids=allowed_item_ids,
            allowed_mask=allowed_mask,
            allowed_bitset=allowed_bitset,
        )
        return True if effective_bs is None else effective_bs.is_leaf_set(leaf_idx)

    # ── Honest Memory Accounting & Telemetry ──────────────────────────────────

    def memory_breakdown(self) -> dict[str, int]:
        """Return exact byte sizes of every NumPy array held by this compressed trie."""
        reverse_map_bytes = 0
        if self._dense_item_to_leaf is not None:
            reverse_map_bytes += int(self._dense_item_to_leaf.nbytes)
        if self._sorted_item_ids is not None:
            reverse_map_bytes += int(self._sorted_item_ids.nbytes)
        if self._sorted_item_to_leaf is not None:
            reverse_map_bytes += int(self._sorted_item_to_leaf.nbytes)

        dense_top_bytes = int(self._root_dense_next.nbytes)
        if self._l1_dense_next is not None:
            dense_top_bytes += int(self._l1_dense_next.nbytes)

        return {
            "csr_indptr": int(self.indptr.nbytes),
            "csr_edge_tokens": int(self.edge_tokens.nbytes),
            "csr_edge_targets": int(self.edge_targets.nbytes),
            "node_leaf_intervals": int(self.node_leaf_start.nbytes + self.node_leaf_end.nbytes),
            "leaf_item_ids": int(self.leaf_item_ids.nbytes),
            "leaf_sids": int(self.leaf_sids.nbytes),
            "reverse_item_map": reverse_map_bytes,
            "dense_top_tables": dense_top_bytes,
            "availability_bitset": self._availability.memory_bytes(),
        }

    def memory_bytes(self) -> int:
        """Total exact byte footprint of all contiguous arrays in this compressed trie."""
        return sum(self.memory_breakdown().values())

    def stats(self) -> CompressedTrieStats:
        """Return structured memory and topology statistics."""
        breakdown = self.memory_breakdown()
        total = sum(breakdown.values())
        dense_levels = 2 if self._l1_dense_next is not None else 1
        return CompressedTrieStats(
            num_items=self._num_items,
            sid_length=self.sid_length,
            num_internal_nodes=self.num_internal_nodes,
            num_edges=self.num_edges,
            vocab_size=self.vocab.vocab_size,
            dense_top_levels=dense_levels,
            total_bytes=total,
            bytes_per_item=(total / float(self._num_items)) if self._num_items > 0 else 0.0,
            memory_breakdown=breakdown,
        )


def estimate_pointer_trie_bytes(trie: SemanticIDTrie) -> dict[str, int]:
    """Measure the real in-memory byte footprint of a pointer-based ``SemanticIDTrie``.

    Traverses every ``_TrieNode``, its ``children`` dict, its Python ``int`` subtree
    bitmask, and the ``_tokens_to_item`` / ``_item_to_tokens`` lookup tables using
    ``sys.getsizeof``. Separates ``structure_only_bytes`` (pointer-dict trie without
    per-node integer bitmasks) from ``total_bytes`` (actual full footprint) for
    transparent, honest compression-ratio reporting.
    """
    nodes_bytes = 0
    children_dicts_bytes = 0
    node_bitmasks_bytes = 0
    num_nodes = 0

    stack = [trie.root]
    while stack:
        node = stack.pop()
        num_nodes += 1
        nodes_bytes += sys.getsizeof(node)
        children_dicts_bytes += sys.getsizeof(node.children)
        node_bitmasks_bytes += sys.getsizeof(node.item_mask)
        if node.children:
            stack.extend(node.children.values())

    lookup_dicts_bytes = sys.getsizeof(trie._tokens_to_item) + sys.getsizeof(trie._item_to_tokens)
    seen_tuples: set[int] = set()
    for tok_tuple in trie._tokens_to_item:
        obj_id = id(tok_tuple)
        if obj_id not in seen_tuples:
            seen_tuples.add(obj_id)
            lookup_dicts_bytes += sys.getsizeof(tok_tuple)

    structure_only_bytes = nodes_bytes + children_dicts_bytes + lookup_dicts_bytes
    total_bytes = structure_only_bytes + node_bitmasks_bytes + sys.getsizeof(trie._all_items_mask)
    return {
        "num_nodes": num_nodes,
        "nodes_bytes": nodes_bytes,
        "children_dicts_bytes": children_dicts_bytes,
        "node_bitmasks_bytes": node_bitmasks_bytes,
        "lookup_dicts_bytes": lookup_dicts_bytes,
        "structure_only_bytes": structure_only_bytes,
        "total_bytes": total_bytes,
    }
