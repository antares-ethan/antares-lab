"""ETEGRec-style Joint End-to-End Tokenizer-Policy Alignment for Generative Recommendation.

Inspired by ETEGRec ("Generative Recommender with End-to-End Learnable Item
Tokenization", SIGIR 2025 / arXiv:2409.05546), this module tightly couples the
``RQVAE`` Semantic ID tokenizer and the ``GenerativeRecTransformer`` sequence policy
through differentiable alignment objectives and alternating/joint optimization:

  1. **Sequence-Item Alignment (``L_SIA``)**: symmetric KL divergence across all
     residual quantization levels aligning the recommender's contextual next-code
     distributions with the tokenizer's soft residual code distributions.
  2. **Preference-Semantic Alignment (``L_PSA``)**: bidirectional InfoNCE contrastive
     alignment between the recommender's user preference state (at ``<REC>``) and the
     tokenizer's straight-through quantized semantic representation, with duplicate-item
     false-negative masking.
  3. **Anti-Collapse Codebook Balance Regularization (``L_bal``)**: marginal uniform-KL
     entropy regularization paired with dead-code revival so joint gradients co-adapt
     Semantic IDs to collaborative signals without collapsing codebooks.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

from antares_lab.core.seed import seed_everything
from antares_lab.rec_agent.compressed_trie import CompressedSemanticIDTrie
from antares_lab.rec_agent.datasets import RecDatasetSplit, UserSession
from antares_lab.rec_agent.model import (
    GenerativeRecTransformer,
    build_default_think_tokens,
    build_session_prompt,
)
from antares_lab.rec_agent.rq_vae import (
    RQVAE,
    SemanticIDDiagnostics,
    SemanticIDIndex,
    _squared_l2_distances,
)
from antares_lab.rec_agent.trie import RecVocab


@dataclass(frozen=True)
class ETEGRecConfig:
    """Loss weights, temperatures, and optimization mode for ETEGRec joint alignment."""

    align_dim: int = 32
    sia_weight: float = 0.25
    psa_weight: float = 0.20
    balance_weight: float = 0.10
    tokenizer_temperature: float = 0.5
    recommender_temperature: float = 1.0
    psa_temperature: float = 0.2
    label_smoothing: float = 0.0
    mode: str = "alternating"

    def __post_init__(self) -> None:
        if self.align_dim <= 0:
            raise ValueError(f"align_dim must be > 0, got {self.align_dim}.")
        if self.sia_weight < 0.0 or self.psa_weight < 0.0 or self.balance_weight < 0.0:
            raise ValueError("sia_weight, psa_weight, and balance_weight must be >= 0.")
        if (
            self.tokenizer_temperature <= 0.0
            or self.recommender_temperature <= 0.0
            or self.psa_temperature <= 0.0
        ):
            raise ValueError("All alignment temperatures must be > 0.")
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {self.label_smoothing}.")
        if self.mode not in ("alternating", "joint"):
            raise ValueError(f"mode must be 'alternating' or 'joint', got {self.mode!r}.")


@dataclass(frozen=True)
class ETEGRecTrainConfig:
    """Alternating / joint training schedule hyperparameters for ``ETEGRecJointTrainer``."""

    num_rounds: int = 4
    tokenizer_steps_per_round: int = 8
    recommender_steps_per_round: int = 12
    batch_size: int = 64
    tokenizer_lr: float = 2e-3
    recommender_lr: float = 2e-3
    weight_decay: float = 1e-3
    max_grad_norm: float = 1.0
    revive_threshold: float = 1.0
    revive_min_utilization: float = 0.75
    refresh_index_every_round: bool = True

    def __post_init__(self) -> None:
        if self.num_rounds < 1:
            raise ValueError(f"num_rounds must be >= 1, got {self.num_rounds}.")
        if self.tokenizer_steps_per_round < 1 or self.recommender_steps_per_round < 1:
            raise ValueError(
                "tokenizer_steps_per_round and recommender_steps_per_round must be >= 1."
            )
        if self.batch_size < 2:
            raise ValueError(
                f"batch_size must be >= 2 for contrastive alignment, got {self.batch_size}."
            )
        if self.tokenizer_lr <= 0.0 or self.recommender_lr <= 0.0:
            raise ValueError("Learning rates must be > 0.")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {self.max_grad_norm}.")


@dataclass(frozen=True)
class JointAlignmentOutput:
    """Loss components produced by a single ``JointAlignmentLoss`` forward call."""

    total_loss: torch.Tensor
    it_loss: torch.Tensor
    gr_loss: torch.Tensor
    recon_loss: torch.Tensor
    vq_loss: torch.Tensor
    rec_loss: torch.Tensor
    sia_loss: torch.Tensor
    psa_loss: torch.Tensor
    balance_loss: torch.Tensor
    mean_perplexity: float


@dataclass(frozen=True)
class ETEGRecBatch:
    """Packed training mini-batch coupling user sequences with target item embeddings."""

    input_ids: torch.Tensor  # (B, T)
    attention_mask: torch.Tensor  # (B, T)
    loss_mask: torch.Tensor  # (B, T)
    target_start_positions: torch.Tensor  # (B,)
    target_embeddings: torch.Tensor  # (B, input_dim)
    target_item_ids: torch.Tensor  # (B,)


@dataclass(frozen=True)
class ETEGRecRoundLog:
    """Per-round telemetry recorded during ETEGRec joint/alternating optimization."""

    round_idx: int
    it_loss: float
    gr_loss: float
    recon_loss: float
    rec_loss: float
    sia_loss: float
    psa_loss: float
    balance_loss: float
    mean_codebook_utilization: float
    revived_codes: int
    sid_change_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": self.round_idx,
            "it_loss": round(self.it_loss, 5),
            "gr_loss": round(self.gr_loss, 5),
            "recon_loss": round(self.recon_loss, 5),
            "rec_loss": round(self.rec_loss, 5),
            "sia_loss": round(self.sia_loss, 5),
            "psa_loss": round(self.psa_loss, 5),
            "balance_loss": round(self.balance_loss, 5),
            "mean_codebook_utilization": round(self.mean_codebook_utilization, 4),
            "revived_codes": self.revived_codes,
            "sid_change_rate": round(self.sid_change_rate, 4),
        }


@dataclass(frozen=True)
class ETEGRecArtifacts:
    """Synchronized tokenizer, generative policy, compressed CSR trie, and alignment logs."""

    rq_vae: RQVAE
    model: GenerativeRecTransformer
    alignment_loss: JointAlignmentLoss
    sid_index: SemanticIDIndex
    vocab: RecVocab
    trie: CompressedSemanticIDTrie
    diagnostics: SemanticIDDiagnostics
    round_logs: list[ETEGRecRoundLog]


class JointAlignmentLoss(nn.Module):
    """Differentiable ETEGRec joint alignment objective (SIA + PSA + Codebook Balance).

    Computes:
      - ``L_SIA``: symmetric KL between tokenizer soft residual code distributions and
        recommender per-level Semantic ID distributions.
      - ``L_PSA``: bidirectional InfoNCE between projected user preference states and
        projected straight-through quantized item semantics.
      - ``L_bal``: marginal uniform-KL anti-collapse regularizer over batch code usage.
    """

    def __init__(
        self,
        d_model: int,
        embed_dim: int,
        config: ETEGRecConfig | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or embed_dim <= 0:
            raise ValueError(f"d_model and embed_dim must be > 0, got {d_model}, {embed_dim}.")
        self.config = config if config is not None else ETEGRecConfig()
        self.d_model = d_model
        self.embed_dim = embed_dim

        self.pref_proj = nn.Linear(d_model, self.config.align_dim, bias=False)
        self.sem_proj = nn.Linear(embed_dim, self.config.align_dim, bias=False)
        nn.init.normal_(self.pref_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.sem_proj.weight, mean=0.0, std=0.02)

    @staticmethod
    def sequence_item_alignment_loss(
        tok_log_probs: torch.Tensor,
        rec_log_probs: torch.Tensor,
    ) -> torch.Tensor:
        """Compute symmetric KL divergence across residual quantization levels ``(B, L, K)``."""
        if tok_log_probs.shape != rec_log_probs.shape:
            raise ValueError(
                f"tok_log_probs {tuple(tok_log_probs.shape)} must match "
                f"rec_log_probs {tuple(rec_log_probs.shape)}."
            )
        t_lp = tok_log_probs.float()
        r_lp = rec_log_probs.float()
        p_tok = t_lp.exp()
        p_rec = r_lp.exp()
        kl_t_r = (p_tok * (t_lp - r_lp)).sum(dim=-1)
        kl_r_t = (p_rec * (r_lp - t_lp)).sum(dim=-1)
        return (0.5 * (kl_t_r + kl_r_t)).clamp_min(0.0).mean()

    @staticmethod
    def codebook_balance_loss(tok_log_probs: torch.Tensor) -> torch.Tensor:
        """Compute marginal uniform-KL anti-collapse regularizer ``log(K) - H(mean_b P_b)``."""
        if tok_log_probs.ndim != 3:
            raise ValueError(
                f"Expected 3D tok_log_probs (B, L, K), got {tuple(tok_log_probs.shape)}."
            )
        k = int(tok_log_probs.shape[-1])
        avg_probs = tok_log_probs.float().exp().mean(dim=0)  # (L, K)
        entropy = -(avg_probs * torch.log(avg_probs.clamp_min(1e-12))).sum(dim=-1)
        return (math.log(k) - entropy).clamp_min(0.0).mean()

    def preference_semantic_alignment_loss(
        self,
        pref_hidden: torch.Tensor,
        sem_latent: torch.Tensor,
        *,
        target_item_ids: torch.Tensor | None = None,
        detach_pref: bool = False,
        detach_sem: bool = False,
    ) -> torch.Tensor:
        """Compute bidirectional InfoNCE between user preference states and item semantics."""
        bsz = int(pref_hidden.shape[0])
        if bsz < 2:
            return pref_hidden.new_zeros((), dtype=torch.float32)

        if detach_pref:
            with torch.no_grad():
                u = F.normalize(self.pref_proj(pref_hidden.float()), dim=-1, eps=1e-6)
        else:
            u = F.normalize(self.pref_proj(pref_hidden.float()), dim=-1, eps=1e-6)

        if detach_sem:
            with torch.no_grad():
                s = F.normalize(self.sem_proj(sem_latent.float()), dim=-1, eps=1e-6)
        else:
            s = F.normalize(self.sem_proj(sem_latent.float()), dim=-1, eps=1e-6)

        logits = (u @ s.transpose(0, 1)) / float(self.config.psa_temperature)
        if target_item_ids is not None:
            ids = target_item_ids.to(device=logits.device)
            eye = torch.eye(bsz, dtype=torch.bool, device=logits.device)
            false_neg = (ids.unsqueeze(1) == ids.unsqueeze(0)) & (~eye)
            logits = logits.masked_fill(false_neg, -1e4)

        labels = torch.arange(bsz, device=logits.device, dtype=torch.long)
        loss_u2s = F.cross_entropy(logits, labels)
        loss_s2u = F.cross_entropy(logits.transpose(0, 1), labels)
        return 0.5 * (loss_u2s + loss_s2u)

    def forward(
        self,
        rq_vae: RQVAE,
        model: GenerativeRecTransformer,
        vocab: RecVocab,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        target_start_positions: torch.Tensor,
        target_embeddings: torch.Tensor,
        target_item_ids: torch.Tensor | None = None,
        detach_recommender: bool = False,
        detach_tokenizer: bool = False,
    ) -> JointAlignmentOutput:
        """Compute coupled or phase-isolated ETEGRec tokenizer & recommender losses."""
        bsz = int(input_ids.shape[0])
        device = input_ids.device
        num_levels = rq_vae.config.num_levels
        cfg = self.config

        # 1. Recommender forward pass: next-SID logits + <REC> preference hidden states
        if detach_recommender:
            with torch.no_grad():
                logits, hidden = model.forward_with_hidden(
                    input_ids[:, :-1], attention_mask=attention_mask[:, :-1]
                )
        else:
            logits, hidden = model.forward_with_hidden(
                input_ids[:, :-1], attention_mask=attention_mask[:, :-1]
            )

        shift_len = int(logits.shape[1])
        targets = input_ids[:, 1:]
        shift_mask = loss_mask[:, 1:].float()
        token_ce = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
            label_smoothing=cfg.label_smoothing,
        ).view_as(targets)
        rec_loss = (token_ce * shift_mask).sum() / shift_mask.sum().clamp_min(1.0)

        batch_idx = torch.arange(bsz, device=device, dtype=torch.long)
        rec_pos = (target_start_positions.to(device=device, dtype=torch.long) - 1).clamp(
            min=0, max=shift_len - 1
        )
        pref_hidden = hidden[batch_idx, rec_pos, :]  # (B, d_model)

        rec_level_lps: list[torch.Tensor] = []
        for lvl in range(num_levels):
            pos_l = (rec_pos + lvl).clamp(max=shift_len - 1)
            lo, hi = vocab.sid_level_token_range(lvl)
            lvl_logits = logits[batch_idx, pos_l, lo:hi].float()
            rec_level_lps.append(
                F.log_softmax(lvl_logits / float(cfg.recommender_temperature), dim=-1)
            )
        rec_log_probs = torch.stack(rec_level_lps, dim=1)  # (B, L, K)

        # 2. Tokenizer forward pass: RQ-VAE reconstruction + differentiable soft distributions
        if detach_tokenizer:
            with torch.no_grad():
                rq_out, tok_log_probs = rq_vae.forward_with_soft_probs(
                    target_embeddings, temperature=cfg.tokenizer_temperature
                )
        else:
            rq_out, tok_log_probs = rq_vae.forward_with_soft_probs(
                target_embeddings, temperature=cfg.tokenizer_temperature
            )

        # 3. Recommendation-oriented alignment losses + anti-collapse codebook balance
        sia_loss = self.sequence_item_alignment_loss(tok_log_probs, rec_log_probs)
        psa_loss = self.preference_semantic_alignment_loss(
            pref_hidden,
            rq_out.z_q,
            target_item_ids=target_item_ids,
            detach_pref=detach_recommender,
            detach_sem=detach_tokenizer,
        )
        balance_loss = self.codebook_balance_loss(tok_log_probs)

        it_loss = (
            rq_out.total_loss
            + cfg.sia_weight * sia_loss
            + cfg.psa_weight * psa_loss
            + cfg.balance_weight * balance_loss
        )
        gr_loss = rec_loss + cfg.sia_weight * sia_loss + cfg.psa_weight * psa_loss
        total_loss = (
            rq_out.total_loss
            + rec_loss
            + cfg.sia_weight * sia_loss
            + cfg.psa_weight * psa_loss
            + cfg.balance_weight * balance_loss
        )
        mean_perp = float(np.mean(rq_out.perplexity_per_level))

        return JointAlignmentOutput(
            total_loss=total_loss,
            it_loss=it_loss,
            gr_loss=gr_loss,
            recon_loss=rq_out.recon_loss,
            vq_loss=rq_out.vq_loss,
            rec_loss=rec_loss,
            sia_loss=sia_loss,
            psa_loss=psa_loss,
            balance_loss=balance_loss,
            mean_perplexity=mean_perp,
        )


@torch.no_grad()
def build_capacity_bounded_sid_index(
    rq_vae: RQVAE,
    embeddings: np.ndarray | torch.Tensor,
    item_ids: Sequence[int] | None = None,
    *,
    max_disambig_size: int,
    revived_codes_total: int = 0,
) -> tuple[SemanticIDIndex, SemanticIDDiagnostics]:
    """Rebuild a bijective ``SemanticIDIndex`` guaranteed to fit within ``max_disambig_size``.

    When all raw residual buckets contain at most ``max_disambig_size`` items, the result
    is identical to ``SemanticIDIndex.build``. If an intermediate tokenizer step causes a
    single raw bucket to exceed ``max_disambig_size``, excess items are deterministically
    assigned to their nearest non-full code at the finest quantization level so the fixed
    ``RecVocab`` and ``CompressedSemanticIDTrie`` remain valid and bijective across rounds.
    """
    if max_disambig_size < 1:
        raise ValueError(f"max_disambig_size must be >= 1, got {max_disambig_size}.")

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

    num_levels = rq_vae.config.num_levels
    codebook_size = rq_vae.config.codebook_size
    capacity = (codebook_size**num_levels) * max_disambig_size
    if n_items > capacity:
        raise ValueError(
            f"Catalog size {n_items} exceeds fixed vocab capacity {capacity} "
            f"(codebook_size={codebook_size}, num_levels={num_levels}, "
            f"max_disambig_size={max_disambig_size})."
        )

    was_training = rq_vae.training
    rq_vae.eval()
    z_e = rq_vae.encoder(emb_tensor)
    residual = z_e
    all_codes: list[torch.Tensor] = []
    z_q_total = torch.zeros_like(z_e)
    last_dists: torch.Tensor | None = None
    for lvl, quantizer in enumerate(rq_vae.quantizers):
        if lvl == num_levels - 1:
            last_dists = _squared_l2_distances(residual.float(), quantizer.codebook.float()).cpu()
        z_q_lvl, codes_lvl, _, _ = quantizer(residual)
        z_q_total = z_q_total + z_q_lvl
        residual = residual - z_q_lvl.detach()
        all_codes.append(codes_lvl)
    reconstructed = rq_vae.decoder(z_q_total)
    recon_mse = float(F.mse_loss(reconstructed, emb_tensor).item()) if n_items > 0 else 0.0
    codes_np = (
        torch.stack(all_codes, dim=-1).cpu().numpy()
        if n_items > 0
        else np.empty((0, num_levels), dtype=np.int64)
    )
    if was_training:
        rq_vae.train()

    raw_buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
    row_by_item: dict[int, int] = {}
    for row_idx, item_id in enumerate(ids):
        row_by_item[item_id] = row_idx
        raw_code = tuple(int(c) for c in codes_np[row_idx].tolist())
        raw_buckets[raw_code].append(item_id)

    # Resolve any bucket exceeding max_disambig_size via nearest-code spillover
    assigned_buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
    overflow_items: list[tuple[tuple[int, ...], int]] = []
    for raw_code, bucket_items in sorted(raw_buckets.items()):
        bucket_sorted = sorted(bucket_items)
        assigned_buckets[raw_code].extend(bucket_sorted[:max_disambig_size])
        for extra_iid in bucket_sorted[max_disambig_size:]:
            overflow_items.append((raw_code, extra_iid))

    for orig_code, extra_iid in overflow_items:
        placed = False
        prefix = orig_code[:-1]
        if last_dists is not None:
            row_idx = row_by_item[extra_iid]
            alt_order = torch.argsort(last_dists[row_idx]).tolist()
        else:
            alt_order = list(range(codebook_size))
        for alt_last in alt_order:
            cand_code = (*prefix, int(alt_last))
            if len(assigned_buckets[cand_code]) < max_disambig_size:
                assigned_buckets[cand_code].append(extra_iid)
                placed = True
                break
        if not placed:
            # Deterministic fallback scan over all codebook tuples
            for flat_idx in range(codebook_size**num_levels):
                rem = flat_idx
                digits: list[int] = []
                for _ in range(num_levels):
                    digits.append(rem % codebook_size)
                    rem //= codebook_size
                cand_code = tuple(reversed(digits))
                if len(assigned_buckets[cand_code]) < max_disambig_size:
                    assigned_buckets[cand_code].append(extra_iid)
                    placed = True
                    break
        if not placed:  # pragma: no cover - guarded by capacity check above
            raise RuntimeError("Failed to place overflow item within vocab capacity.")

    item_to_sid: dict[int, tuple[int, ...]] = {}
    sid_to_item: dict[tuple[int, ...], int] = {}
    prefix_to_items: dict[tuple[int, ...], list[int]] = defaultdict(list)

    colliding_items = 0
    max_bucket = 1
    used_codes_per_level: list[set[int]] = [set() for _ in range(num_levels)]
    for raw_code, bucket_items in sorted(assigned_buckets.items()):
        if not bucket_items:
            continue
        bucket_sorted = sorted(bucket_items)
        bucket_size = len(bucket_sorted)
        if bucket_size > 1:
            colliding_items += bucket_size
        max_bucket = max(max_bucket, bucket_size)
        for lvl, code_val in enumerate(raw_code):
            used_codes_per_level[lvl].add(code_val)
        for disambig_idx, item_id in enumerate(bucket_sorted):
            full_sid = (*raw_code, disambig_idx)
            item_to_sid[item_id] = full_sid
            sid_to_item[full_sid] = item_id
            for plen in range(1, num_levels + 1):
                prefix_to_items[raw_code[:plen]].append(item_id)

    util_per_level = [len(s) / float(codebook_size) for s in used_codes_per_level]
    index = SemanticIDIndex(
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


def pack_etegrec_batch(
    sessions: Sequence[UserSession],
    sid_index: SemanticIDIndex,
    vocab: RecVocab,
    embeddings_by_id: dict[int, np.ndarray],
    device: torch.device,
) -> ETEGRecBatch:
    """Pack user sessions and target embeddings into tensors for ``JointAlignmentLoss``."""
    seqs: list[list[int]] = []
    lmasks: list[list[int]] = []
    start_positions: list[int] = []
    target_embs: list[np.ndarray] = []
    target_ids: list[int] = []

    for session in sessions:
        think_toks = build_default_think_tokens(
            session, vocab, include_secondary=False, strict_constraints=False
        )
        prompt = build_session_prompt(
            session.history_item_ids, sid_index, vocab, think_tokens=think_toks
        )
        target_iid = int(session.sft_target_item_id)
        target_raw = sid_index.item_to_sid[target_iid]
        target_toks = vocab.encode_sid(target_raw)
        seqs.append([*prompt, *target_toks])
        lmasks.append([0] * len(prompt) + [1] * len(target_toks))
        start_positions.append(len(prompt))
        target_embs.append(embeddings_by_id[target_iid])
        target_ids.append(target_iid)

    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), vocab.pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    loss_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for row_idx, (seq, lm) in enumerate(zip(seqs, lmasks, strict=True)):
        length = len(seq)
        input_ids[row_idx, :length] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row_idx, :length] = 1
        loss_mask[row_idx, :length] = torch.tensor(lm, dtype=torch.long)

    return ETEGRecBatch(
        input_ids=input_ids.to(device),
        attention_mask=attention_mask.to(device),
        loss_mask=loss_mask.to(device),
        target_start_positions=torch.tensor(start_positions, dtype=torch.long, device=device),
        target_embeddings=torch.as_tensor(
            np.stack(target_embs, axis=0), dtype=torch.float32, device=device
        ),
        target_item_ids=torch.tensor(target_ids, dtype=torch.long, device=device),
    )


class ETEGRecJointTrainer:
    """Alternating or coupled end-to-end trainer aligning ``RQVAE`` and ``GenerativeRecTransformer``.

    Maintains separate optimizers for the tokenizer phase (``rq_vae`` + ``sem_proj``) and
    the recommender phase (``model`` + ``pref_proj``), refreshes the capacity-bounded
    ``SemanticIDIndex`` after tokenizer updates, guards against codebook collapse via
    balance regularization + dead-code revival, and builds a synchronized
    ``CompressedSemanticIDTrie``.
    """

    def __init__(
        self,
        rq_vae: RQVAE,
        model: GenerativeRecTransformer,
        vocab: RecVocab,
        *,
        config: ETEGRecConfig | None = None,
        train_config: ETEGRecTrainConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.config = config if config is not None else ETEGRecConfig()
        self.train_config = train_config if train_config is not None else ETEGRecTrainConfig()
        self.vocab = vocab

        self.rq_vae = rq_vae.to(self.device)
        self.model = model.to(self.device)
        self.alignment_loss = JointAlignmentLoss(
            d_model=model.config.d_model,
            embed_dim=rq_vae.config.embed_dim,
            config=self.config,
        ).to(self.device)

        self._tok_params = [
            *list(self.rq_vae.parameters()),
            *list(self.alignment_loss.sem_proj.parameters()),
        ]
        self._rec_params = [
            *list(self.model.parameters()),
            *list(self.alignment_loss.pref_proj.parameters()),
        ]
        self.tok_optimizer = AdamW(
            [p for p in self._tok_params if p.requires_grad],
            lr=self.train_config.tokenizer_lr,
            weight_decay=self.train_config.weight_decay,
        )
        self.rec_optimizer = AdamW(
            [p for p in self._rec_params if p.requires_grad],
            lr=self.train_config.recommender_lr,
            weight_decay=self.train_config.weight_decay,
        )

    def tokenizer_step(self, batch: ETEGRecBatch) -> JointAlignmentOutput:
        """Execute one tokenizer-alignment step minimizing ``L_IT`` with recommender frozen."""
        self.rq_vae.train()
        self.model.eval()
        self.tok_optimizer.zero_grad(set_to_none=True)
        out = self.alignment_loss(
            self.rq_vae,
            self.model,
            self.vocab,
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            loss_mask=batch.loss_mask,
            target_start_positions=batch.target_start_positions,
            target_embeddings=batch.target_embeddings,
            target_item_ids=batch.target_item_ids,
            detach_recommender=True,
            detach_tokenizer=False,
        )
        out.it_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self._tok_params if p.requires_grad],
            self.train_config.max_grad_norm,
        )
        self.tok_optimizer.step()
        return out

    def recommender_step(self, batch: ETEGRecBatch) -> JointAlignmentOutput:
        """Execute one recommender-alignment step minimizing ``L_GR`` with tokenizer frozen."""
        self.rq_vae.eval()
        self.model.train()
        self.rec_optimizer.zero_grad(set_to_none=True)
        out = self.alignment_loss(
            self.rq_vae,
            self.model,
            self.vocab,
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            loss_mask=batch.loss_mask,
            target_start_positions=batch.target_start_positions,
            target_embeddings=batch.target_embeddings,
            target_item_ids=batch.target_item_ids,
            detach_recommender=False,
            detach_tokenizer=True,
        )
        out.gr_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self._rec_params if p.requires_grad],
            self.train_config.max_grad_norm,
        )
        self.rec_optimizer.step()
        return out

    def joint_step(self, batch: ETEGRecBatch) -> JointAlignmentOutput:
        """Execute one coupled joint step updating tokenizer and recommender simultaneously."""
        self.rq_vae.train()
        self.model.train()
        self.tok_optimizer.zero_grad(set_to_none=True)
        self.rec_optimizer.zero_grad(set_to_none=True)
        out = self.alignment_loss(
            self.rq_vae,
            self.model,
            self.vocab,
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            loss_mask=batch.loss_mask,
            target_start_positions=batch.target_start_positions,
            target_embeddings=batch.target_embeddings,
            target_item_ids=batch.target_item_ids,
            detach_recommender=False,
            detach_tokenizer=False,
        )
        out.total_loss.backward()
        all_params = [p for p in (*self._tok_params, *self._rec_params) if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(all_params, self.train_config.max_grad_norm)
        self.tok_optimizer.step()
        self.rec_optimizer.step()
        return out

    def fit(
        self,
        dataset: RecDatasetSplit,
        sid_index: SemanticIDIndex,
        *,
        seed: int = 42,
    ) -> ETEGRecArtifacts:
        """Run multi-round ETEGRec alternating/joint training and return synchronized artifacts."""
        seed_everything(seed)
        rng = np.random.default_rng(seed)

        catalog_ids = [it.item_id for it in dataset.catalog]
        embeddings_by_id = {it.item_id: it.embedding for it in dataset.catalog}
        emb_tensor = torch.as_tensor(dataset.embeddings, dtype=torch.float32, device=self.device)
        train_sessions = list(dataset.train_sessions)
        n_train = len(train_sessions)
        if n_train < 2:
            raise ValueError(f"Need at least 2 training sessions, got {n_train}.")

        current_index = sid_index
        revived_total = 0
        round_logs: list[ETEGRecRoundLog] = []
        last_diag: SemanticIDDiagnostics | None = None

        def _sample_batch(cur_idx: SemanticIDIndex) -> ETEGRecBatch:
            bsize = min(self.train_config.batch_size, n_train)
            chosen = rng.choice(n_train, size=bsize, replace=False)
            return pack_etegrec_batch(
                [train_sessions[int(i)] for i in chosen],
                cur_idx,
                self.vocab,
                embeddings_by_id,
                self.device,
            )

        for r_idx in range(1, self.train_config.num_rounds + 1):
            prev_raw_codes = {iid: sid[:-1] for iid, sid in current_index.item_to_sid.items()}
            it_vals: list[float] = []
            gr_vals: list[float] = []
            recon_vals: list[float] = []
            rec_vals: list[float] = []
            sia_vals: list[float] = []
            psa_vals: list[float] = []
            bal_vals: list[float] = []
            revived_this_round = 0

            if self.config.mode == "alternating":
                # Phase 1: Tokenizer alignment (L_IT)
                for _ in range(self.train_config.tokenizer_steps_per_round):
                    out = self.tokenizer_step(_sample_batch(current_index))
                    it_vals.append(float(out.it_loss.item()))
                    recon_vals.append(float(out.recon_loss.item()))
                    sia_vals.append(float(out.sia_loss.item()))
                    psa_vals.append(float(out.psa_loss.item()))
                    bal_vals.append(float(out.balance_loss.item()))

                # Codebook health check + dead-code revival guard
                with torch.no_grad():
                    codes_check = self.rq_vae.encode_codes(emb_tensor).cpu().numpy()
                utils = [
                    len(set(codes_check[:, lvl].tolist())) / float(self.rq_vae.config.codebook_size)
                    for lvl in range(self.rq_vae.config.num_levels)
                ]
                if float(np.mean(utils)) < self.train_config.revive_min_utilization:
                    revived = self.rq_vae.revive_dead_codes(
                        emb_tensor,
                        threshold=self.train_config.revive_threshold,
                        seed=seed + 37 * r_idx,
                    )
                    revived_this_round = sum(revived)
                    revived_total += revived_this_round

                # Synchronize SemanticIDIndex with updated tokenizer before Phase 2
                if self.train_config.refresh_index_every_round:
                    current_index, last_diag = build_capacity_bounded_sid_index(
                        self.rq_vae,
                        dataset.embeddings,
                        item_ids=catalog_ids,
                        max_disambig_size=self.vocab.max_disambig_size,
                        revived_codes_total=revived_total,
                    )

                # Phase 2: Recommender policy alignment (L_GR)
                for _ in range(self.train_config.recommender_steps_per_round):
                    out = self.recommender_step(_sample_batch(current_index))
                    gr_vals.append(float(out.gr_loss.item()))
                    rec_vals.append(float(out.rec_loss.item()))
                    sia_vals.append(float(out.sia_loss.item()))
                    psa_vals.append(float(out.psa_loss.item()))
            else:
                # Coupled joint mode
                steps = max(
                    self.train_config.tokenizer_steps_per_round,
                    self.train_config.recommender_steps_per_round,
                )
                for _ in range(steps):
                    out = self.joint_step(_sample_batch(current_index))
                    it_vals.append(float(out.it_loss.item()))
                    gr_vals.append(float(out.gr_loss.item()))
                    recon_vals.append(float(out.recon_loss.item()))
                    rec_vals.append(float(out.rec_loss.item()))
                    sia_vals.append(float(out.sia_loss.item()))
                    psa_vals.append(float(out.psa_loss.item()))
                    bal_vals.append(float(out.balance_loss.item()))

                with torch.no_grad():
                    codes_check = self.rq_vae.encode_codes(emb_tensor).cpu().numpy()
                utils = [
                    len(set(codes_check[:, lvl].tolist())) / float(self.rq_vae.config.codebook_size)
                    for lvl in range(self.rq_vae.config.num_levels)
                ]
                if float(np.mean(utils)) < self.train_config.revive_min_utilization:
                    revived = self.rq_vae.revive_dead_codes(
                        emb_tensor,
                        threshold=self.train_config.revive_threshold,
                        seed=seed + 37 * r_idx,
                    )
                    revived_this_round = sum(revived)
                    revived_total += revived_this_round

                if self.train_config.refresh_index_every_round:
                    current_index, last_diag = build_capacity_bounded_sid_index(
                        self.rq_vae,
                        dataset.embeddings,
                        item_ids=catalog_ids,
                        max_disambig_size=self.vocab.max_disambig_size,
                        revived_codes_total=revived_total,
                    )

            if last_diag is None:
                current_index, last_diag = build_capacity_bounded_sid_index(
                    self.rq_vae,
                    dataset.embeddings,
                    item_ids=catalog_ids,
                    max_disambig_size=self.vocab.max_disambig_size,
                    revived_codes_total=revived_total,
                )

            changed = sum(
                1
                for iid, sid in current_index.item_to_sid.items()
                if prev_raw_codes.get(iid) != sid[:-1]
            )
            sid_change_rate = changed / float(max(1, len(current_index.item_to_sid)))

            round_logs.append(
                ETEGRecRoundLog(
                    round_idx=r_idx,
                    it_loss=float(np.mean(it_vals)) if it_vals else 0.0,
                    gr_loss=float(np.mean(gr_vals)) if gr_vals else 0.0,
                    recon_loss=float(np.mean(recon_vals)) if recon_vals else 0.0,
                    rec_loss=float(np.mean(rec_vals)) if rec_vals else 0.0,
                    sia_loss=float(np.mean(sia_vals)) if sia_vals else 0.0,
                    psa_loss=float(np.mean(psa_vals)) if psa_vals else 0.0,
                    balance_loss=float(np.mean(bal_vals)) if bal_vals else 0.0,
                    mean_codebook_utilization=last_diag.mean_codebook_utilization,
                    revived_codes=revived_this_round,
                    sid_change_rate=sid_change_rate,
                )
            )

        self.rq_vae.eval()
        self.model.eval()
        assert last_diag is not None
        compressed_trie = CompressedSemanticIDTrie.from_index(current_index, self.vocab)
        return ETEGRecArtifacts(
            rq_vae=self.rq_vae,
            model=self.model,
            alignment_loss=self.alignment_loss,
            sid_index=current_index,
            vocab=self.vocab,
            trie=compressed_trie,
            diagnostics=last_diag,
            round_logs=round_logs,
        )
