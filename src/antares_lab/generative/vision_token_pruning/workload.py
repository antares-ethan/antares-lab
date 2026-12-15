"""Reproducible VLM prefill transformer stack and structured visual scene workload."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PrefillTransformerBlock(nn.Module):
    """Standard Pre-Norm Multi-Head Attention + SwiGLU MLP block matching modern VLM decoders.

    Supports optional ``token_weights`` (proportional attention ``+ log(m_j)`` bias)
    for residual-merged visual tokens, while defaulting to standard unweighted drop-in
    VLM attention when ``token_weights is None``.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        ff_dim = int(hidden_dim * mlp_ratio)

        self.norm1 = nn.RMSNorm(hidden_dim) if hasattr(nn, "RMSNorm") else nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.norm2 = nn.RMSNorm(hidden_dim) if hasattr(nn, "RMSNorm") else nn.LayerNorm(hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, ff_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, ff_dim, bias=False)
        self.down_proj = nn.Linear(ff_dim, hidden_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        token_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, N, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_bias: torch.Tensor | None = None
        if token_weights is not None:
            # Proportional attention bias: log(m_j) broadcast across heads and queries
            log_w = torch.log(token_weights.to(dtype=q.dtype, device=q.device).clamp_min(1e-6))
            attn_bias = log_w[:, None, None, :]

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, hidden_dim)
        x = x + self.out_proj(attn_out)

        h2 = self.norm2(x)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp_out


class VLMPrefillStack(nn.Module):
    """Multi-layer Transformer decoder prefill stack for measuring real prefill speedup."""

    def __init__(
        self,
        num_layers: int = 8,
        hidden_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.layers = nn.ModuleList(
            [
                PrefillTransformerBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        token_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, token_weights=token_weights)
        return x


def estimate_kv_cache_mb(
    batch_size: int,
    num_tokens: int,
    num_layers: int,
    hidden_dim: int,
    *,
    num_kv_heads: int | None = None,
    num_heads: int = 12,
    bytes_per_element: int = 2,
) -> float:
    """Compute exact theoretical KV-cache footprint (MiB) for ``num_tokens`` visual tokens.

    Accounts for both K and V tensors across all decoder layers, supporting GQA via
    ``num_kv_heads`` (defaults to MHA ``num_kv_heads == num_heads``).
    """
    kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
    head_dim = hidden_dim // num_heads
    kv_dim = kv_heads * head_dim
    total_bytes = 2 * batch_size * num_layers * num_tokens * kv_dim * bytes_per_element
    return total_bytes / (1024.0 * 1024.0)


@dataclass(frozen=True)
class StructuredVisualScene:
    """Deterministic multi-region visual token grid modeling realistic UI/document/scene layouts.

    Constructs a 2D patch grid ``(H, W)`` containing:
      - Low-frequency redundant background regions (canvas/sky/margins, ~72% of patches)
      - Multiple distinct semantic foreground regions (header bar/title, chart panel,
        dense text block, focal badge/icon, secondary callout card) with unique semantic
        subspaces, realistic local variance, and distinct activation scales.
      - Realistic multi-query text-to-vision cross-attention queries (targeting BOTH the
        dominant focal object AND secondary UI/document regions) plus a simulated primary
        attention map exhibiting classic VLM hotspot concentration.
    """

    tokens: torch.Tensor  # (B, H*W, D)
    attention_scores: torch.Tensor  # (B, H*W)
    probe_queries: torch.Tensor  # (B, Q, D)
    foreground_mask: torch.Tensor  # (H, W) bool
    region_ids: torch.Tensor  # (H, W) long (0=bg, 1..5=distinct foreground regions)
    rgb_preview: np.ndarray  # (H*16, W*16, 3) uint8 clean visual rendering for heatmap figures
    spatial_shape: tuple[int, int]


def generate_structured_visual_scene(
    *,
    batch_size: int = 1,
    grid_size: int = 24,
    hidden_dim: int = 768,
    num_probe_queries: int = 24,
    seed: int = 42,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> StructuredVisualScene:
    """Build a reproducible structured UI/document visual scene with ground-truth regions.

    Models realistic ViT/SigLIP/Qwen2.5-VL spatial feature statistics:
      - ~68% of patches belong to a low-frequency redundant canvas background.
      - ~32% of patches span 5 distinct semantic foreground UI/document regions
        (title banner, dominant chart panel, dense OCR text block, compact status
        badge, and secondary KPI card), each combining region-level semantics with
        unique per-patch fine-grained detail features.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    height = width = grid_size
    seq_len = height * width

    # 0: low-frequency canvas background (~68%), 1..5: distinct foreground UI/doc elements (~32%)
    region_ids = torch.zeros((height, width), dtype=torch.long)

    def _rect(r0: float, r1: float, c0: float, c1: float, rid: int) -> None:
        i0 = round(r0 * height)
        i1 = max(i0 + 1, round(r1 * height))
        j0 = round(c0 * width)
        j1 = max(j0 + 1, round(c1 * width))
        region_ids[i0:i1, j0:j1] = rid

    _rect(0.06, 0.14, 0.08, 0.84, 1)  # Header / document title banner
    _rect(0.24, 0.58, 0.08, 0.44, 2)  # Primary focal chart card (dominant hotspot)
    _rect(0.24, 0.56, 0.56, 0.88, 3)  # Secondary dense OCR text / table column
    _rect(0.74, 0.86, 0.10, 0.24, 4)  # Compact high-contrast status badge / icon
    _rect(0.72, 0.86, 0.58, 0.88, 5)  # Secondary KPI / metric callout card

    foreground_mask = region_ids > 0

    # Orthonormal basis for 6 region prototypes + 2 positional axes + 24 fine-grained detail concepts
    num_basis = min(hidden_dim, 36)
    raw_basis = torch.randn((num_basis, hidden_dim), generator=gen)
    q_basis, _ = torch.linalg.qr(raw_basis.T)  # (D, num_basis)
    basis = q_basis.T  # (num_basis, D), orthonormal rows
    prototypes = basis[:6]  # 0=bg, 1..5=foreground region anchors
    pos_axes = basis[6:8]
    detail_concepts = basis[8 : min(num_basis, 32)]  # 24 orthogonal fine-grained visual concepts

    ys = torch.linspace(-1.0, 1.0, height)
    xs = torch.linspace(-1.0, 1.0, width)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    pos_vec = 0.08 * yy.reshape(-1, 1) * pos_axes[0:1] + 0.08 * xx.reshape(-1, 1) * pos_axes[1:2]

    # Region activation scales: primary chart & badge have high norm; dense text & KPI moderate; bg low
    region_scales = {0: 0.95, 1: 1.55, 2: 2.15, 3: 1.25, 4: 1.75, 5: 1.20}
    region_detail_weight = {0: 0.05, 1: 0.55, 2: 0.50, 3: 0.72, 4: 0.65, 5: 0.68}

    flat_regions = region_ids.reshape(-1)  # (N,)
    tokens_list: list[torch.Tensor] = []
    attn_list: list[torch.Tensor] = []
    query_list: list[torch.Tensor] = []

    for _ in range(batch_size):
        seq = torch.zeros((seq_len, hidden_dim), dtype=torch.float32)
        attn_logits = torch.zeros((seq_len,), dtype=torch.float32)

        local_noise = F.normalize(torch.randn((seq_len, hidden_dim), generator=gen), p=2, dim=-1)
        # Track salient fine-grained foreground patch vectors for downstream detail queries
        region_patch_indices: dict[int, torch.Tensor] = {}

        for rid in range(6):
            mask = flat_regions == rid
            idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            count = int(idx.numel())
            if count == 0:
                continue
            region_patch_indices[rid] = idx
            scale = region_scales[rid]
            detail_w = region_detail_weight[rid]
            base = prototypes[rid : rid + 1].expand(count, -1)

            if rid == 0:
                # Redundant low-frequency canvas background (high intra-cluster cosine similarity)
                emb = base + 0.06 * local_noise[mask]
                patch_vecs = scale * F.normalize(emb, p=2, dim=-1) + pos_vec[mask]
                # Realistic ViT/SigLIP high-norm background register/artifact patches (~6% of bg):
                # high activation norm but low semantic relevance (cf. Darcet et al., ICLR 2024).
                reg_count = max(1, count // 16)
                reg_positions = torch.randperm(count, generator=gen)[:reg_count]
                patch_vecs[reg_positions] = patch_vecs[reg_positions] * 2.45
                seq[mask] = patch_vecs
            else:
                # Each foreground patch encodes region identity + unique fine-grained detail concept
                concept_ids = (torch.arange(count) + rid * 5) % detail_concepts.shape[0]
                fine_detail = detail_concepts[concept_ids]
                emb = base + detail_w * fine_detail + 0.35 * local_noise[mask]
                seq[mask] = scale * F.normalize(emb, p=2, dim=-1) + pos_vec[mask]

        # Simulate realistic VLM first-pass attention map (FastV-style focal hotspot concentration):
        # Strongly concentrated on region 2 (chart), moderate on 1 & 4, weaker on 3 & 5, low on bg.
        attn_base = {0: -2.4, 1: 1.15, 2: 3.10, 3: 0.35, 4: 0.95, 5: 0.25}
        for rid, val in attn_base.items():
            mask = flat_regions == rid
            if mask.any():
                jitter = 0.22 * torch.randn((int(mask.sum().item()),), generator=gen)
                attn_logits[mask] = val + jitter
        attn_probs = torch.softmax(attn_logits, dim=-1)

        # Downstream multi-aspect evaluation queries (head-scaled for realistic sharp VLM attention):
        #   - 75% fine-grained queries probing specific patches across ALL 5 foreground regions
        #     (tests detail retention against UniformStride & secondary-object starvation against FastV)
        #   - 25% global scene / layout queries combining background and foreground semantics
        #     (tests global representation energy preservation against pure pruning)
        q_rows: list[torch.Tensor] = []
        n_detail_queries = max(1, round(num_probe_queries * 0.75))
        for q_idx in range(num_probe_queries):
            if q_idx < n_detail_queries:
                target_rid = (q_idx % 5) + 1
                r_idx = region_patch_indices.get(target_rid)
                if r_idx is not None and r_idx.numel() > 0:
                    pick = int(r_idx[(q_idx * 7 + target_rid * 3) % r_idx.numel()].item())
                    q_vec = F.normalize(seq[pick], p=2, dim=-1)
                else:
                    q_vec = prototypes[target_rid]
                # Sharp fine-grained query focusing on specific foreground detail (head_dim=64 scaled)
                q_rows.append(q_vec * 44.0)
            else:
                q_vec = 0.55 * prototypes[0] + 0.45 * prototypes[1:6].mean(dim=0)
                q_vec = F.normalize(q_vec, p=2, dim=-1)
                q_rows.append(q_vec * 16.0)

        tokens_list.append(seq)
        attn_list.append(attn_probs)
        query_list.append(torch.stack(q_rows, dim=0))

    tokens = torch.stack(tokens_list, dim=0).to(device=device, dtype=dtype)
    attention_scores = torch.stack(attn_list, dim=0).to(device=device, dtype=torch.float32)
    probe_queries = torch.stack(query_list, dim=0).to(device=device, dtype=dtype)
    rgb_preview = _render_scene_preview(region_ids)

    return StructuredVisualScene(
        tokens=tokens,
        attention_scores=attention_scores,
        probe_queries=probe_queries,
        foreground_mask=foreground_mask,
        region_ids=region_ids,
        rgb_preview=rgb_preview,
        spatial_shape=(height, width),
    )


def _render_scene_preview(region_ids: torch.Tensor, patch_px: int = 16) -> np.ndarray:
    """Render a crisp synthetic UI/document canvas matching ``region_ids`` for visual heatmaps."""
    height, width = region_ids.shape
    img = np.zeros((height * patch_px, width * patch_px, 3), dtype=np.uint8)

    # Clean light technical paper palette
    palette = {
        0: np.array([242, 245, 249], dtype=np.uint8),  # Soft slate-white canvas
        1: np.array([30, 41, 59], dtype=np.uint8),  # Dark slate header bar
        2: np.array([37, 99, 235], dtype=np.uint8),  # Primary cobalt chart panel
        3: np.array([71, 85, 105], dtype=np.uint8),  # Dense text column
        4: np.array([217, 119, 6], dtype=np.uint8),  # Amber status badge
        5: np.array([13, 148, 136], dtype=np.uint8),  # Teal KPI callout card
    }

    r_np = region_ids.numpy()
    for r in range(height):
        for c in range(width):
            rid = int(r_np[r, c])
            y0, y1 = r * patch_px, (r + 1) * patch_px
            x0, x1 = c * patch_px, (c + 1) * patch_px
            img[y0:y1, x0:x1] = palette[rid]

            # Add subtle structured visual texture inside foreground UI panels
            if rid == 1:
                img[y0 + 5 : y0 + 11, x0 + 2 : x1 - 2] = np.array([226, 232, 240], dtype=np.uint8)
            elif rid == 2:
                # Bar / waveform chart motif inside focal card
                bar_h = 4 + ((c * 5 + r * 3) % 9)
                img[y1 - bar_h : y1 - 2, x0 + 3 : x1 - 3] = np.array(
                    [147, 197, 253], dtype=np.uint8
                )
            elif rid == 3:
                # Document text lines
                img[y0 + 3 : y0 + 6, x0 + 2 : x1 - 2] = np.array([203, 213, 225], dtype=np.uint8)
                img[y0 + 9 : y0 + 12, x0 + 2 : x1 - 4] = np.array([148, 163, 184], dtype=np.uint8)
            elif rid == 4:
                img[y0 + 4 : y1 - 4, x0 + 4 : x1 - 4] = np.array([254, 243, 199], dtype=np.uint8)
            elif rid == 5:
                img[y0 + 3 : y0 + 8, x0 + 3 : x1 - 3] = np.array([204, 251, 241], dtype=np.uint8)
                img[y0 + 10 : y0 + 13, x0 + 3 : x1 - 5] = np.array([94, 234, 212], dtype=np.uint8)

    return img


@dataclass(frozen=True)
class FidelityMetrics:
    """Representation preservation metrics comparing compressed vs uncompressed visual tokens."""

    pooled_cosine_sim: float
    query_attn_cosine_sim: float
    query_attn_rel_l2_err: float
    foreground_recall: float


def evaluate_representation_fidelity(
    full_tokens: torch.Tensor,
    pruned_tokens: torch.Tensor,
    kept_indices: torch.Tensor,
    token_weights: torch.Tensor,
    probe_queries: torch.Tensor,
    foreground_mask: torch.Tensor,
    *,
    use_proportional_attention: bool = True,
    head_dim: int = 64,
) -> FidelityMetrics:
    """Evaluate representation fidelity between full ``(B, N, D)`` and compressed ``(B, K, D)`` tokens.

    Measures:
      1. ``pooled_cosine_sim``: Cosine similarity between full mean-pooled visual feature
         and weight-aware pooled compressed representation.
      2. ``query_attn_cosine_sim``: Mean cosine similarity between multi-region cross-attention
         outputs queried over full tokens vs compressed tokens (using ``sqrt(head_dim)``
         scaling matching multi-head Transformer cross-attention).
      3. ``query_attn_rel_l2_err``: Relative L2 reconstruction error of query cross-attention outputs.
      4. ``foreground_recall``: Fraction of ground-truth foreground visual tokens retained as anchors.
    """
    full_f = full_tokens.float()
    pruned_f = pruned_tokens.float()
    queries_f = probe_queries.float()
    weights_f = token_weights.float()

    # 1. Global pooled visual representation fidelity
    full_pool = full_f.mean(dim=1)  # (B, D)
    w_norm = weights_f / weights_f.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    pruned_pool = (pruned_f * w_norm.unsqueeze(-1)).sum(dim=1)  # (B, D)
    pooled_cos = float(F.cosine_similarity(full_pool, pruned_pool, dim=-1).mean().item())

    # 2 & 3. Cross-attention readout preservation over multi-region semantic queries
    scale = math.sqrt(max(head_dim, 1))
    full_logits = torch.bmm(queries_f, full_f.transpose(1, 2)) / scale  # (B, Q, N)
    full_attn_out = torch.bmm(torch.softmax(full_logits, dim=-1), full_f)  # (B, Q, D)

    pruned_logits = torch.bmm(queries_f, pruned_f.transpose(1, 2)) / scale  # (B, Q, K)
    if use_proportional_attention:
        pruned_logits = pruned_logits + torch.log(weights_f.clamp_min(1e-6)).unsqueeze(1)
    pruned_attn_out = torch.bmm(torch.softmax(pruned_logits, dim=-1), pruned_f)  # (B, Q, D)

    query_cos = float(F.cosine_similarity(full_attn_out, pruned_attn_out, dim=-1).mean().item())
    diff_norm = torch.linalg.vector_norm(full_attn_out - pruned_attn_out, ord=2, dim=-1)
    ref_norm = torch.linalg.vector_norm(full_attn_out, ord=2, dim=-1).clamp_min(1e-6)
    rel_l2 = float((diff_norm / ref_norm).mean().item())

    # 4. Foreground spatial patch recall
    flat_fg = foreground_mask.reshape(-1).to(device=kept_indices.device)  # (N,)
    total_fg = float(flat_fg.sum().item())
    if total_fg > 0:
        kept_fg = flat_fg[kept_indices].float().sum(dim=-1).mean().item()
        fg_recall = kept_fg / total_fg
    else:
        fg_recall = 1.0

    return FidelityMetrics(
        pooled_cosine_sim=pooled_cos,
        query_attn_cosine_sim=query_cos,
        query_attn_rel_l2_err=rel_l2,
        foreground_recall=fg_recall,
    )
