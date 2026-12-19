"""Residual-Quantized Variational Autoencoder (RQ-VAE) Semantic ID Tokenizer.

Implements a multi-level residual vector quantizer with:
  - K-Means++ sequential residual warm-start initialization,
  - EMA codebook updates (or straight-through gradient codebook loss),
  - Dead-code revival from high-error residuals to prevent codebook collapse,
  - Deterministic unique Semantic ID registry (``SemanticIDIndex``) with collision
    disambiguation suffix and multi-level prefix lookup for cold-start bridging.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class RQVAEConfig:
    """Architecture and quantization hyperparameters for ``RQVAE``."""

    input_dim: int = 64
    hidden_dim: int = 96
    embed_dim: int = 32
    num_levels: int = 3
    codebook_size: int = 16
    commitment_weight: float = 0.25
    ema_decay: float = 0.92
    use_ema: bool = True
    dead_code_threshold: float = 1.0
    kmeans_init: bool = True
    kmeans_iters: int = 10

    def __post_init__(self) -> None:
        if self.input_dim <= 0 or self.hidden_dim <= 0 or self.embed_dim <= 0:
            raise ValueError("input_dim, hidden_dim, and embed_dim must be positive.")
        if self.num_levels < 1:
            raise ValueError(f"num_levels must be >= 1, got {self.num_levels}.")
        if self.codebook_size < 2:
            raise ValueError(f"codebook_size must be >= 2, got {self.codebook_size}.")
        if not (0.0 < self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1), got {self.ema_decay}.")
        if self.commitment_weight < 0.0:
            raise ValueError(f"commitment_weight must be >= 0, got {self.commitment_weight}.")


@dataclass(frozen=True)
class RQVAEOutput:
    """Outputs and losses produced by a single ``RQVAE.forward`` call."""

    reconstructed: torch.Tensor
    z_e: torch.Tensor
    z_q: torch.Tensor
    codes: torch.Tensor
    total_loss: torch.Tensor
    recon_loss: torch.Tensor
    vq_loss: torch.Tensor
    perplexity_per_level: tuple[float, ...]


@dataclass(frozen=True)
class SemanticIDDiagnostics:
    """Codebook health, collision, and reconstruction metrics for a built SID index."""

    num_items: int
    unique_sids: int
    num_levels: int
    codebook_size: int
    max_disambig_size: int
    codebook_utilization: tuple[float, ...]
    mean_codebook_utilization: float
    raw_collision_rate: float
    max_bucket_size: int
    recon_mse: float
    revived_codes_total: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_items": self.num_items,
            "unique_sids": self.unique_sids,
            "num_levels": self.num_levels,
            "codebook_size": self.codebook_size,
            "max_disambig_size": self.max_disambig_size,
            "codebook_utilization": [round(u, 4) for u in self.codebook_utilization],
            "mean_codebook_utilization": round(self.mean_codebook_utilization, 4),
            "raw_collision_rate": round(self.raw_collision_rate, 4),
            "max_bucket_size": self.max_bucket_size,
            "recon_mse": round(self.recon_mse, 6),
            "revived_codes_total": self.revived_codes_total,
        }


def _squared_l2_distances(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute pairwise squared Euclidean distance matrix between ``x (N, D)`` and ``y (K, D)``."""
    x_norm = x.pow(2).sum(dim=-1, keepdim=True)
    y_norm = y.pow(2).sum(dim=-1).unsqueeze(0)
    dists = x_norm + y_norm - 2.0 * (x @ y.transpose(0, 1))
    return dists.clamp_min(0.0)


class ResidualQuantizerLayer(nn.Module):
    """Single residual vector quantization layer with EMA updates and dead-code revival."""

    def __init__(
        self,
        codebook_size: int,
        embed_dim: int,
        *,
        commitment_weight: float = 0.25,
        ema_decay: float = 0.92,
        use_ema: bool = True,
    ) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.embed_dim = embed_dim
        self.commitment_weight = commitment_weight
        self.ema_decay = ema_decay
        self.use_ema = use_ema

        self.codebook = nn.Parameter(
            torch.randn(codebook_size, embed_dim) * 0.1,
            requires_grad=not use_ema,
        )
        self.register_buffer("ema_cluster_size", torch.ones(codebook_size))
        self.register_buffer("ema_embed_sum", self.codebook.detach().clone())
        self.register_buffer("usage_count", torch.zeros(codebook_size))

    @torch.no_grad()
    def kmeans_plus_plus_init(
        self,
        residuals: torch.Tensor,
        *,
        seed: int = 42,
        iters: int = 10,
    ) -> None:
        """Warm-start codebook centroids using K-Means++ followed by Lloyd refinement."""
        x = residuals.detach().float().cpu()
        n = x.shape[0]
        k = self.codebook_size
        if n == 0:
            return

        rng = np.random.default_rng(seed)
        centroids = torch.empty((k, self.embed_dim), dtype=torch.float32)

        first_idx = int(rng.integers(0, n))
        centroids[0] = x[first_idx]
        min_sq_dists = (x - centroids[0].unsqueeze(0)).pow(2).sum(dim=-1)

        for c in range(1, k):
            total_dist = float(min_sq_dists.sum().item())
            if total_dist <= 1e-12:
                chosen = int(rng.integers(0, n))
            else:
                probs = (min_sq_dists / total_dist).numpy().astype(np.float64)
                probs = probs / probs.sum()
                chosen = int(rng.choice(n, p=probs))
            centroids[c] = x[chosen]
            new_dists = (x - centroids[c].unsqueeze(0)).pow(2).sum(dim=-1)
            min_sq_dists = torch.minimum(min_sq_dists, new_dists)

        # Lloyd refinement iterations
        for _ in range(max(1, iters)):
            dists = _squared_l2_distances(x, centroids)
            assign = dists.argmin(dim=-1)
            for c in range(k):
                mask = assign == c
                if mask.any():
                    centroids[c] = x[mask].mean(dim=0)

        target_device = self.codebook.device
        target_dtype = self.codebook.dtype
        centroids_dev = centroids.to(device=target_device, dtype=target_dtype)
        self.codebook.data.copy_(centroids_dev)
        self.ema_cluster_size.fill_(1.0)
        self.ema_embed_sum.copy_(centroids_dev)
        self.usage_count.zero_()

    def soft_log_probs(self, residual: torch.Tensor, *, temperature: float = 0.5) -> torch.Tensor:
        """Compute differentiable log-probabilities over codebook entries for ``residual (N, D)``.

        Uses negative squared Euclidean distances scaled by ``temperature`` so gradients
        flow cleanly to both the encoder residual and (when ``use_ema=False``) the codebook.
        """
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        x = residual.float()
        cb = self.codebook.float()
        dists = _squared_l2_distances(x, cb)
        return F.log_softmax(-dists / float(temperature), dim=-1)

    def forward(
        self, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Quantize ``residual (N, D)`` and return ``(z_q_st, codes, vq_loss, perplexity)``."""
        x = residual.float()
        cb = self.codebook.float()
        dists = _squared_l2_distances(x, cb)
        codes = dists.argmin(dim=-1)
        z_q = F.embedding(codes, cb)

        one_hot = F.one_hot(codes, num_classes=self.codebook_size).float()
        batch_counts = one_hot.sum(dim=0)

        if self.training:
            with torch.no_grad():
                self.usage_count.add_(batch_counts.to(self.usage_count.dtype))
                if self.use_ema:
                    embed_sum = one_hot.transpose(0, 1) @ x
                    self.ema_cluster_size.mul_(self.ema_decay).add_(
                        batch_counts.to(self.ema_cluster_size.dtype),
                        alpha=1.0 - self.ema_decay,
                    )
                    self.ema_embed_sum.mul_(self.ema_decay).add_(
                        embed_sum.to(self.ema_embed_sum.dtype),
                        alpha=1.0 - self.ema_decay,
                    )
                    n_total = self.ema_cluster_size.sum().clamp_min(1e-5)
                    smoothed = (
                        (self.ema_cluster_size + 1e-5)
                        / (n_total + self.codebook_size * 1e-5)
                        * n_total
                    )
                    updated_cb = self.ema_embed_sum / smoothed.unsqueeze(-1).clamp_min(1e-5)
                    self.codebook.data.copy_(updated_cb.to(self.codebook.dtype))

        if self.use_ema:
            vq_loss = self.commitment_weight * F.mse_loss(x, z_q.detach())
        else:
            vq_loss = F.mse_loss(z_q, x.detach()) + self.commitment_weight * F.mse_loss(
                x, z_q.detach()
            )

        # Straight-through estimator preserves encoder gradients
        z_q_st = x + (z_q - x).detach()

        avg_probs = one_hot.mean(dim=0)
        perplexity = float(torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10))).item())
        return z_q_st.to(residual.dtype), codes, vq_loss, perplexity

    @torch.no_grad()
    def revive_dead_codes(
        self,
        residuals: torch.Tensor,
        *,
        threshold: float = 1.0,
        seed: int = 42,
    ) -> int:
        """Re-seed underutilized codebook entries from highest-error residual vectors."""
        x = residuals.detach().float()
        if x.shape[0] == 0:
            return 0

        dead_mask = self.usage_count < threshold
        dead_indices = torch.nonzero(dead_mask, as_tuple=False).flatten()
        num_dead = int(dead_indices.numel())
        if num_dead == 0:
            self.usage_count.zero_()
            return 0

        dists = _squared_l2_distances(x, self.codebook.float())
        min_errors = dists.min(dim=-1).values
        order = torch.argsort(min_errors, descending=True)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        scale = float(x.std().item()) * 1e-2 + 1e-4

        for rank, code_idx in enumerate(dead_indices.tolist()):
            src_idx = int(order[rank % order.numel()].item())
            jitter = torch.randn(self.embed_dim, generator=gen, dtype=torch.float32) * scale
            new_vec = (x[src_idx].cpu() + jitter).to(
                device=self.codebook.device, dtype=self.codebook.dtype
            )
            self.codebook.data[code_idx].copy_(new_vec)
            self.ema_cluster_size[code_idx] = 1.0
            self.ema_embed_sum[code_idx].copy_(new_vec)

        self.usage_count.zero_()
        return num_dead


class RQVAE(nn.Module):
    """Multi-level Residual-Quantized VAE producing hierarchical Semantic IDs."""

    def __init__(self, config: RQVAEConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else RQVAEConfig()
        cfg = self.config

        self.encoder = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.embed_dim),
        )
        self.quantizers = nn.ModuleList(
            [
                ResidualQuantizerLayer(
                    codebook_size=cfg.codebook_size,
                    embed_dim=cfg.embed_dim,
                    commitment_weight=cfg.commitment_weight,
                    ema_decay=cfg.ema_decay,
                    use_ema=cfg.use_ema,
                )
                for _ in range(cfg.num_levels)
            ]
        )
        self.decoder = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.input_dim),
        )

    @torch.no_grad()
    def initialize_codebooks(self, x: torch.Tensor, *, seed: int = 42) -> None:
        """Sequentially initialize every residual quantizer level via K-Means++."""
        was_training = self.training
        self.eval()
        residual = self.encoder(x)
        for lvl, quantizer in enumerate(self.quantizers):
            quantizer.kmeans_plus_plus_init(
                residual,
                seed=seed + 31 * lvl,
                iters=self.config.kmeans_iters,
            )
            z_q_lvl, _, _, _ = quantizer(residual)
            residual = residual - z_q_lvl
        if was_training:
            self.train()

    def encode_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Project input item/query embeddings into the continuous RQ-VAE latent space."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> RQVAEOutput:
        """Encode, residually quantize across all levels, and reconstruct ``x``."""
        z_e = self.encoder(x)
        residual = z_e
        z_q_total = torch.zeros_like(z_e)
        vq_loss_total = z_e.new_zeros(())
        all_codes: list[torch.Tensor] = []
        perplexities: list[float] = []

        for quantizer in self.quantizers:
            z_q_lvl, codes_lvl, vq_loss_lvl, perp = quantizer(residual)
            z_q_total = z_q_total + z_q_lvl
            residual = residual - z_q_lvl.detach()
            vq_loss_total = vq_loss_total + vq_loss_lvl
            all_codes.append(codes_lvl)
            perplexities.append(perp)

        reconstructed = self.decoder(z_q_total)
        recon_loss = F.mse_loss(reconstructed, x)
        total_loss = recon_loss + vq_loss_total
        codes = torch.stack(all_codes, dim=-1)  # (N, L)
        return RQVAEOutput(
            reconstructed=reconstructed,
            z_e=z_e,
            z_q=z_q_total,
            codes=codes,
            total_loss=total_loss,
            recon_loss=recon_loss,
            vq_loss=vq_loss_total,
            perplexity_per_level=tuple(perplexities),
        )

    def forward_with_soft_probs(
        self,
        x: torch.Tensor,
        *,
        temperature: float = 0.5,
    ) -> tuple[RQVAEOutput, torch.Tensor]:
        """Run ``RQVAE`` and also return per-level soft code log-probabilities ``(N, L, K)``.

        Preserves exact residual quantization semantics while exposing differentiable
        per-level codebook assignment distributions for end-to-end tokenizer-policy
        alignment (e.g., ETEGRec Sequence-Item Alignment).
        """
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")

        z_e = self.encoder(x)
        residual = z_e
        z_q_total = torch.zeros_like(z_e)
        vq_loss_total = z_e.new_zeros(())
        all_codes: list[torch.Tensor] = []
        perplexities: list[float] = []
        level_log_probs: list[torch.Tensor] = []

        for quantizer in self.quantizers:
            level_log_probs.append(quantizer.soft_log_probs(residual, temperature=temperature))
            z_q_lvl, codes_lvl, vq_loss_lvl, perp = quantizer(residual)
            z_q_total = z_q_total + z_q_lvl
            residual = residual - z_q_lvl.detach()
            vq_loss_total = vq_loss_total + vq_loss_lvl
            all_codes.append(codes_lvl)
            perplexities.append(perp)

        reconstructed = self.decoder(z_q_total)
        recon_loss = F.mse_loss(reconstructed, x)
        total_loss = recon_loss + vq_loss_total
        codes = torch.stack(all_codes, dim=-1)
        out = RQVAEOutput(
            reconstructed=reconstructed,
            z_e=z_e,
            z_q=z_q_total,
            codes=codes,
            total_loss=total_loss,
            recon_loss=recon_loss,
            vq_loss=vq_loss_total,
            perplexity_per_level=tuple(perplexities),
        )
        return out, torch.stack(level_log_probs, dim=1)

    @torch.no_grad()
    def encode_codes(self, x: torch.Tensor) -> torch.Tensor:
        """Return discrete ``(N, num_levels)`` residual code indices in eval mode."""
        was_training = self.training
        self.eval()
        out = self.forward(x)
        if was_training:
            self.train()
        return out.codes

    @torch.no_grad()
    def revive_dead_codes(
        self,
        x: torch.Tensor,
        *,
        threshold: float | None = None,
        seed: int = 42,
    ) -> list[int]:
        """Inspect and revive dead/underutilized codes across all residual quantizer levels."""
        thresh = self.config.dead_code_threshold if threshold is None else threshold
        was_training = self.training
        self.eval()
        residual = self.encoder(x)
        revived: list[int] = []
        for lvl, quantizer in enumerate(self.quantizers):
            count = quantizer.revive_dead_codes(
                residual,
                threshold=thresh,
                seed=seed + 17 * lvl,
            )
            revived.append(count)
            z_q_lvl, _, _, _ = quantizer(residual)
            residual = residual - z_q_lvl
        if was_training:
            self.train()
        return revived

    @torch.no_grad()
    def nearest_prefixes(
        self,
        query_embedding: torch.Tensor,
        *,
        prefix_len: int = 2,
        top_k: int = 4,
    ) -> list[tuple[tuple[int, ...], float]]:
        """Beam-search nearest ``prefix_len``-level Semantic ID prefixes for a single embedding.

        Used by the online cold-start semantic bridge to map user intent vectors directly
        to relevant catalog Semantic ID subtrees without memorizing item IDs.
        """
        if prefix_len < 1 or prefix_len > len(self.quantizers):
            raise ValueError(
                f"prefix_len must be in [1, {len(self.quantizers)}], got {prefix_len}."
            )
        was_training = self.training
        self.eval()

        q = query_embedding.float()
        if q.ndim == 1:
            q = q.unsqueeze(0)
        z0 = self.encoder(q)[0]  # (D,)

        beams: list[tuple[float, tuple[int, ...], torch.Tensor]] = [(0.0, (), z0)]
        for lvl in range(prefix_len):
            cb = self.quantizers[lvl].codebook.float()  # (K, D)
            next_beams: list[tuple[float, tuple[int, ...], torch.Tensor]] = []
            for cum_dist, prefix, res in beams:
                dists = _squared_l2_distances(res.unsqueeze(0), cb)[0]  # (K,)
                k_take = min(top_k, cb.shape[0])
                top_vals, top_idxs = torch.topk(dists, k=k_take, largest=False)
                for dist_val, code_idx in zip(top_vals.tolist(), top_idxs.tolist(), strict=True):
                    next_res = res - cb[code_idx]
                    next_beams.append((cum_dist + dist_val, (*prefix, code_idx), next_res))
            next_beams.sort(key=lambda t: t[0])
            beams = next_beams[:top_k]

        if was_training:
            self.train()
        return [(prefix, dist) for dist, prefix, _ in beams]


class SemanticIDIndex:
    """Deterministic bijective mapping between catalog item IDs and unique Semantic IDs.

    Every item receives a unique tuple ``(c_0, ..., c_{L-1}, disambig_idx)`` where the
    final disambiguation suffix resolves any raw residual-code collisions cleanly.
    """

    def __init__(
        self,
        *,
        num_levels: int,
        codebook_size: int,
        item_to_sid: dict[int, tuple[int, ...]],
        sid_to_item: dict[tuple[int, ...], int],
        prefix_to_items: dict[tuple[int, ...], list[int]],
        max_disambig_size: int,
    ) -> None:
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.item_to_sid = item_to_sid
        self.sid_to_item = sid_to_item
        self.prefix_to_items = prefix_to_items
        self.max_disambig_size = max_disambig_size
        self.sid_length = num_levels + 1

    @classmethod
    def build(
        cls,
        rq_vae: RQVAE,
        embeddings: np.ndarray | torch.Tensor,
        item_ids: Sequence[int] | None = None,
        *,
        revived_codes_total: int = 0,
    ) -> tuple[SemanticIDIndex, SemanticIDDiagnostics]:
        """Encode all catalog embeddings with ``rq_vae`` and build a unique SID registry."""
        device = next(rq_vae.parameters()).device
        emb_tensor = (
            embeddings.to(device=device, dtype=torch.float32)
            if isinstance(embeddings, torch.Tensor)
            else torch.as_tensor(embeddings, device=device, dtype=torch.float32)
        )
        n_items = int(emb_tensor.shape[0])
        ids = list(range(n_items)) if item_ids is None else [int(i) for i in item_ids]
        if len(ids) != n_items:
            raise ValueError(f"Expected {n_items} item_ids, received {len(ids)}.")

        was_training = rq_vae.training
        rq_vae.eval()
        with torch.no_grad():
            out = rq_vae(emb_tensor)
            codes_np = out.codes.cpu().numpy()
            recon_mse = float(out.recon_loss.item())
        if was_training:
            rq_vae.train()

        num_levels = rq_vae.config.num_levels
        codebook_size = rq_vae.config.codebook_size

        raw_buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for row_idx, item_id in enumerate(ids):
            raw_code = tuple(int(c) for c in codes_np[row_idx].tolist())
            raw_buckets[raw_code].append(item_id)

        item_to_sid: dict[int, tuple[int, ...]] = {}
        sid_to_item: dict[tuple[int, ...], int] = {}
        prefix_to_items: dict[tuple[int, ...], list[int]] = defaultdict(list)

        colliding_items = 0
        max_bucket = 1
        for raw_code, bucket_items in sorted(raw_buckets.items()):
            bucket_sorted = sorted(bucket_items)
            bucket_size = len(bucket_sorted)
            if bucket_size > 1:
                colliding_items += bucket_size
            max_bucket = max(max_bucket, bucket_size)
            for disambig_idx, item_id in enumerate(bucket_sorted):
                full_sid = (*raw_code, disambig_idx)
                item_to_sid[item_id] = full_sid
                sid_to_item[full_sid] = item_id
                for plen in range(1, num_levels + 1):
                    prefix_to_items[raw_code[:plen]].append(item_id)

        util_per_level: list[float] = []
        for lvl in range(num_levels):
            unique_codes = len(set(codes_np[:, lvl].tolist())) if n_items > 0 else 0
            util_per_level.append(unique_codes / float(codebook_size))

        max_disambig_size = max(2, max_bucket + 2)
        index = cls(
            num_levels=num_levels,
            codebook_size=codebook_size,
            item_to_sid=item_to_sid,
            sid_to_item=sid_to_item,
            prefix_to_items=dict(prefix_to_items),
            max_disambig_size=max_disambig_size,
        )
        diagnostics = SemanticIDDiagnostics(
            num_items=n_items,
            unique_sids=len(sid_to_item),
            num_levels=num_levels,
            codebook_size=codebook_size,
            max_disambig_size=max_disambig_size,
            codebook_utilization=tuple(util_per_level),
            mean_codebook_utilization=float(np.mean(util_per_level)) if util_per_level else 0.0,
            raw_collision_rate=(colliding_items / float(n_items)) if n_items > 0 else 0.0,
            max_bucket_size=max_bucket,
            recon_mse=recon_mse,
            revived_codes_total=revived_codes_total,
        )
        return index, diagnostics

    def items_for_prefix(self, prefix: tuple[int, ...]) -> list[int]:
        """Return all catalog items whose raw Semantic ID starts with ``prefix``."""
        return list(self.prefix_to_items.get(prefix, ()))

    def register_new_item(
        self,
        item_id: int,
        embedding: np.ndarray | torch.Tensor,
        rq_vae: RQVAE,
    ) -> tuple[int, ...]:
        """Incrementally assign a unique Semantic ID to a newly onboarded cold-start item."""
        if item_id in self.item_to_sid:
            return self.item_to_sid[item_id]
        device = next(rq_vae.parameters()).device
        emb_t = (
            embedding.to(device=device, dtype=torch.float32)
            if isinstance(embedding, torch.Tensor)
            else torch.as_tensor(embedding, device=device, dtype=torch.float32)
        )
        if emb_t.ndim == 1:
            emb_t = emb_t.unsqueeze(0)
        raw_code = tuple(int(c) for c in rq_vae.encode_codes(emb_t)[0].cpu().tolist())
        disambig_idx = 0
        while (*raw_code, disambig_idx) in self.sid_to_item:
            disambig_idx += 1
        full_sid = (*raw_code, disambig_idx)
        self.item_to_sid[item_id] = full_sid
        self.sid_to_item[full_sid] = item_id
        for plen in range(1, self.num_levels + 1):
            self.prefix_to_items.setdefault(raw_code[:plen], []).append(item_id)
        self.max_disambig_size = max(self.max_disambig_size, disambig_idx + 1)
        return full_sid
