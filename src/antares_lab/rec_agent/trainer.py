"""Three-stage training pipeline: RQ-VAE -> SFT -> GRPO RL Post-Training.

Directly integrates ``antares_lab.decision.GRPOOptimizer`` and
``antares_lab.decision.TrajectoryBatch`` to post-train ``GenerativeRecTransformer``
with verifiable multi-objective recommendation rewards and Schulman-k3 KL anchoring.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from antares_lab.core.seed import seed_everything
from antares_lab.decision.grpo import GRPOConfig, GRPOOptimizer
from antares_lab.decision.types import TrajectoryBatch
from antares_lab.rec_agent.datasets import RecDatasetSplit, UserSession
from antares_lab.rec_agent.model import (
    GenerativeRecTransformer,
    RecModelConfig,
    build_default_think_tokens,
    build_session_prompt,
    left_pad_sequences,
)
from antares_lab.rec_agent.rewards import (
    RecRewardConfig,
    cold_start_recall_at_k,
    compute_rec_trajectory_rewards,
    constraint_compliance_rate,
    ndcg_at_k,
)
from antares_lab.rec_agent.rq_vae import (
    RQVAE,
    RQVAEConfig,
    SemanticIDDiagnostics,
    SemanticIDIndex,
)
from antares_lab.rec_agent.trie import (
    RecVocab,
    SemanticIDTrie,
    constrained_beam_search,
    sample_constrained_group,
)


@dataclass(frozen=True)
class RQVAETrainConfig:
    """Hyperparameters for Stage 1 RQ-VAE Semantic ID training."""

    epochs: int = 120
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    revive_every: int = 15


@dataclass(frozen=True)
class SFTTrainConfig:
    """Hyperparameters for Stage 2 supervised next-SID pre-training."""

    epochs: int = 14
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    max_grad_norm: float = 1.0


@dataclass(frozen=True)
class GRPOTrainConfig:
    """Hyperparameters for Stage 3 GRPO RL post-training via ``GRPOOptimizer``."""

    num_steps: int = 44
    batch_size: int = 32
    group_size: int = 8
    ppo_epochs: int = 2
    lr: float = 4.5e-4
    weight_decay: float = 1e-3
    rollout_temperature: float = 1.10
    clip_eps_low: float = 0.2
    clip_eps_high: float = 0.28  # Asymmetric Clip-Higher (DAPO-style) for exploration
    kl_coef: float = 0.05
    max_grad_norm: float = 1.0
    eval_every: int = 4
    val_eval_sessions: int = 64
    val_beam_size: int = 10


@dataclass(frozen=True)
class Stage1Artifacts:
    """Trained Stage 1 RQ-VAE tokenizer, unique SID index, vocab, and Prefix-Trie."""

    rq_vae: RQVAE
    sid_index: SemanticIDIndex
    vocab: RecVocab
    trie: SemanticIDTrie
    diagnostics: SemanticIDDiagnostics
    loss_history: list[dict[str, float]]


@dataclass(frozen=True)
class GRPOStepLog:
    """Per-step telemetry captured during GRPO RL post-training."""

    step: int
    mean_reward: float
    loss: float
    policy_loss: float
    kl_divergence: float
    clip_fraction: float
    policy_entropy: float
    rollout_compliance: float
    rollout_exact_hit: float
    val_ndcg_at_10: float | None = None
    val_compliance: float | None = None
    val_cold_start_recall: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "mean_reward": round(self.mean_reward, 4),
            "loss": round(self.loss, 5),
            "policy_loss": round(self.policy_loss, 5),
            "kl_divergence": round(self.kl_divergence, 5),
            "clip_fraction": round(self.clip_fraction, 4),
            "policy_entropy": round(self.policy_entropy, 4),
            "rollout_compliance": round(self.rollout_compliance, 4),
            "rollout_exact_hit": round(self.rollout_exact_hit, 4),
            "val_ndcg_at_10": (
                round(self.val_ndcg_at_10, 4) if self.val_ndcg_at_10 is not None else None
            ),
            "val_compliance": (
                round(self.val_compliance, 4) if self.val_compliance is not None else None
            ),
            "val_cold_start_recall": (
                round(self.val_cold_start_recall, 4)
                if self.val_cold_start_recall is not None
                else None
            ),
        }


def train_rq_vae(
    dataset: RecDatasetSplit,
    *,
    rq_config: RQVAEConfig | None = None,
    train_config: RQVAETrainConfig | None = None,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> Stage1Artifacts:
    """Stage 1: Train ``RQVAE`` with K-Means++ warm-start + dead-code revival and build Trie."""
    seed_everything(seed)
    dev = torch.device(device)
    rcfg = rq_config if rq_config is not None else RQVAEConfig(input_dim=dataset.embed_dim)
    tcfg = train_config if train_config is not None else RQVAETrainConfig()

    rq_vae = RQVAE(rcfg).to(dev)
    emb_tensor = torch.as_tensor(dataset.embeddings, dtype=torch.float32, device=dev)
    n_items = emb_tensor.shape[0]

    if rcfg.kmeans_init:
        rq_vae.initialize_codebooks(emb_tensor, seed=seed)

    optimizer = AdamW(rq_vae.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, tcfg.epochs), eta_min=tcfg.lr * 0.1)

    rng = np.random.default_rng(seed)
    loss_history: list[dict[str, float]] = []
    revived_total = 0

    for epoch in range(1, tcfg.epochs + 1):
        rq_vae.train()
        perm = rng.permutation(n_items)
        epoch_loss = 0.0
        epoch_recon = 0.0
        n_batches = 0

        for start in range(0, n_items, tcfg.batch_size):
            batch_idx = torch.as_tensor(perm[start : start + tcfg.batch_size], device=dev)
            batch_x = emb_tensor[batch_idx]
            optimizer.zero_grad(set_to_none=True)
            out = rq_vae(batch_x)
            out.total_loss.backward()
            torch.nn.utils.clip_grad_norm_(rq_vae.parameters(), 2.0)
            optimizer.step()

            epoch_loss += float(out.total_loss.item())
            epoch_recon += float(out.recon_loss.item())
            n_batches += 1

        scheduler.step()

        if tcfg.revive_every > 0 and epoch % tcfg.revive_every == 0 and epoch < tcfg.epochs:
            revived = rq_vae.revive_dead_codes(emb_tensor, seed=seed + epoch)
            revived_total += sum(revived)

        if epoch == 1 or epoch % 20 == 0 or epoch == tcfg.epochs:
            loss_history.append(
                {
                    "epoch": float(epoch),
                    "total_loss": round(epoch_loss / max(1, n_batches), 6),
                    "recon_mse": round(epoch_recon / max(1, n_batches), 6),
                }
            )

    item_ids = [it.item_id for it in dataset.catalog]
    sid_index, diagnostics = SemanticIDIndex.build(
        rq_vae,
        dataset.embeddings,
        item_ids=item_ids,
        revived_codes_total=revived_total,
    )
    vocab = RecVocab(
        num_levels=rcfg.num_levels,
        codebook_size=rcfg.codebook_size,
        max_disambig_size=sid_index.max_disambig_size,
        num_categories=dataset.num_categories,
    )
    trie = SemanticIDTrie.from_index(sid_index, vocab)
    return Stage1Artifacts(
        rq_vae=rq_vae,
        sid_index=sid_index,
        vocab=vocab,
        trie=trie,
        diagnostics=diagnostics,
        loss_history=loss_history,
    )


def _pack_sft_tensors(
    sessions: Sequence[UserSession],
    sid_index: SemanticIDIndex,
    vocab: RecVocab,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack SFT training sequences into right-padded ``(input_ids, attn_mask, loss_mask)``."""
    seqs: list[list[int]] = []
    lmasks: list[list[int]] = []

    for session in sessions:
        think_toks = build_default_think_tokens(
            session, vocab, include_secondary=False, strict_constraints=False
        )
        prompt = build_session_prompt(
            session.history_item_ids, sid_index, vocab, think_tokens=think_toks
        )
        target_raw = sid_index.item_to_sid[session.sft_target_item_id]
        target = vocab.encode_sid(target_raw)
        seqs.append([*prompt, *target])
        lmasks.append([0] * len(prompt) + [1] * len(target))

    max_len = max(len(s) for s in seqs)
    n = len(seqs)
    input_ids = torch.full((n, max_len), vocab.pad_id, dtype=torch.long)
    attn_mask = torch.zeros((n, max_len), dtype=torch.long)
    loss_mask = torch.zeros((n, max_len), dtype=torch.long)
    for row_idx, (seq, lm) in enumerate(zip(seqs, lmasks, strict=True)):
        length = len(seq)
        input_ids[row_idx, :length] = torch.tensor(seq, dtype=torch.long)
        attn_mask[row_idx, :length] = 1
        loss_mask[row_idx, :length] = torch.tensor(lm, dtype=torch.long)
    return input_ids, attn_mask, loss_mask


def train_sft(
    dataset: RecDatasetSplit,
    sid_index: SemanticIDIndex,
    vocab: RecVocab,
    *,
    model_config: RecModelConfig | None = None,
    train_config: SFTTrainConfig | None = None,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> tuple[GenerativeRecTransformer, list[dict[str, float]]]:
    """Stage 2: Train ``GenerativeRecTransformer`` via supervised next-SID cross-entropy."""
    seed_everything(seed)
    dev = torch.device(device)
    mcfg = model_config if model_config is not None else RecModelConfig(vocab_size=vocab.vocab_size)
    tcfg = train_config if train_config is not None else SFTTrainConfig()

    model = GenerativeRecTransformer(mcfg).to(dev)
    tr_ids, tr_attn, tr_loss_mask = _pack_sft_tensors(dataset.train_sessions, sid_index, vocab)
    val_ids, val_attn, val_loss_mask = _pack_sft_tensors(dataset.val_sessions, sid_index, vocab)

    tr_ids = tr_ids.to(dev)
    tr_attn = tr_attn.to(dev)
    tr_loss_mask = tr_loss_mask.to(dev)
    val_ids = val_ids.to(dev)
    val_attn = val_attn.to(dev)
    val_loss_mask = val_loss_mask.to(dev)

    optimizer = AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, tcfg.epochs), eta_min=tcfg.lr * 0.1)

    n_train = tr_ids.shape[0]
    rng = np.random.default_rng(seed + 7)
    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        perm = rng.permutation(n_train)
        running_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, tcfg.batch_size):
            b_idx = torch.as_tensor(perm[start : start + tcfg.batch_size], device=dev)
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_sft_loss(
                tr_ids[b_idx],
                tr_attn[b_idx],
                tr_loss_mask[b_idx],
                label_smoothing=tcfg.label_smoothing,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.max_grad_norm)
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(model.compute_sft_loss(val_ids, val_attn, val_loss_mask).item())

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(running_loss / max(1, n_batches), 5),
                "val_loss": round(val_loss, 5),
            }
        )

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, history


@torch.no_grad()
def _evaluate_policy_val_snapshot(
    model: GenerativeRecTransformer,
    val_sessions: Sequence[UserSession],
    dataset: RecDatasetSplit,
    sid_index: SemanticIDIndex,
    trie: SemanticIDTrie,
    vocab: RecVocab,
    *,
    beam_size: int = 10,
    top_k: int = 10,
) -> tuple[float, float, float]:
    """Quick validation snapshot (NDCG@10, Constraint Compliance, Cold-Start Recall@10)."""
    ndcgs: list[float] = []
    compliances: list[float] = []
    cold_recalls: list[float] = []
    for session in val_sessions:
        think_toks = build_default_think_tokens(
            session, vocab, include_secondary=False, strict_constraints=False
        )
        prompt = build_session_prompt(
            session.history_item_ids, sid_index, vocab, think_tokens=think_toks
        )
        cands = constrained_beam_search(
            model, prompt, trie, vocab, beam_size=beam_size, top_k=top_k
        )
        ranked = [c.item_id if c.is_valid else None for c in cands]
        ndcgs.append(ndcg_at_k(ranked, session.relevant_item_ids, k=top_k))
        compliances.append(
            constraint_compliance_rate(ranked, session, dataset.catalog_by_id, k=top_k)
        )
        if session.relevant_cold_start_ids:
            cold_recalls.append(
                cold_start_recall_at_k(ranked, session.relevant_cold_start_ids, k=top_k)
            )
    return (
        float(np.mean(ndcgs)) if ndcgs else 0.0,
        float(np.mean(compliances)) if compliances else 0.0,
        float(np.mean(cold_recalls)) if cold_recalls else 0.0,
    )


def train_grpo(
    sft_model: GenerativeRecTransformer,
    dataset: RecDatasetSplit,
    sid_index: SemanticIDIndex,
    trie: SemanticIDTrie,
    vocab: RecVocab,
    *,
    train_config: GRPOTrainConfig | None = None,
    reward_config: RecRewardConfig | None = None,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> tuple[GenerativeRecTransformer, list[GRPOStepLog]]:
    """Stage 3: Optimize ``sft_model`` using ``antares_lab.decision.GRPOOptimizer``."""
    seed_everything(seed)
    dev = torch.device(device)
    tcfg = train_config if train_config is not None else GRPOTrainConfig()
    rcfg = reward_config if reward_config is not None else RecRewardConfig()

    ref_model = copy.deepcopy(sft_model).to(dev)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    policy_model = copy.deepcopy(sft_model).to(dev)
    policy_model.train()

    grpo = GRPOOptimizer(
        GRPOConfig(
            clip_eps_low=tcfg.clip_eps_low,
            clip_eps_high=tcfg.clip_eps_high,
            kl_coef=tcfg.kl_coef,
            normalize_std=True,
            max_grad_norm=tcfg.max_grad_norm,
        )
    )
    optimizer = AdamW(policy_model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, tcfg.num_steps), eta_min=tcfg.lr * 0.25)

    val_subset = dataset.val_sessions[: min(tcfg.val_eval_sessions, len(dataset.val_sessions))]
    train_pool = dataset.train_sessions
    rng = np.random.default_rng(seed + 19)

    # Pre-format training prompts once for fast GRPO mini-batch sampling
    train_prompts = [
        build_session_prompt(
            s.history_item_ids,
            sid_index,
            vocab,
            think_tokens=build_default_think_tokens(
                s, vocab, include_secondary=False, strict_constraints=False
            ),
        )
        for s in train_pool
    ]

    logs: list[GRPOStepLog] = []

    # Step 0 baseline snapshot (exact SFT policy before RL updates)
    init_batch_idx = rng.choice(
        len(train_pool), size=min(tcfg.batch_size, len(train_pool)), replace=False
    )
    init_sessions = [train_pool[int(i)] for i in init_batch_idx]
    init_p_ids, init_p_mask = left_pad_sequences(
        [train_prompts[int(i)] for i in init_batch_idx], vocab.pad_id, dev
    )
    init_rollout = sample_constrained_group(
        policy_model,
        init_p_ids,
        init_p_mask,
        trie,
        vocab,
        group_size=tcfg.group_size,
        temperature=tcfg.rollout_temperature,
    )
    _, init_r_diag = compute_rec_trajectory_rewards(
        init_rollout.item_ids,
        init_sessions,
        dataset.catalog_by_id,
        rcfg,
        device=dev,
    )
    with torch.no_grad():
        _, init_ent = policy_model.evaluate_sequence_log_probs(
            init_p_ids, init_rollout.response_ids, init_p_mask
        )
    v_ndcg0, v_comp0, v_cold0 = _evaluate_policy_val_snapshot(
        policy_model,
        val_subset,
        dataset,
        sid_index,
        trie,
        vocab,
        beam_size=tcfg.val_beam_size,
    )
    logs.append(
        GRPOStepLog(
            step=0,
            mean_reward=init_r_diag["mean_reward"],
            loss=0.0,
            policy_loss=0.0,
            kl_divergence=0.0,
            clip_fraction=0.0,
            policy_entropy=float(init_ent.mean().item()),
            rollout_compliance=init_r_diag["compliance_rate"],
            rollout_exact_hit=init_r_diag["exact_hit_rate"],
            val_ndcg_at_10=v_ndcg0,
            val_compliance=v_comp0,
            val_cold_start_recall=v_cold0,
        )
    )

    for step in range(1, tcfg.num_steps + 1):
        batch_idx = rng.choice(
            len(train_pool), size=min(tcfg.batch_size, len(train_pool)), replace=False
        )
        batch_sessions = [train_pool[int(i)] for i in batch_idx]
        prompt_ids, prompt_mask = left_pad_sequences(
            [train_prompts[int(i)] for i in batch_idx], vocab.pad_id, dev
        )

        # 1. Sample G valid SID trajectories per user context
        rollout = sample_constrained_group(
            policy_model,
            prompt_ids,
            prompt_mask,
            trie,
            vocab,
            group_size=tcfg.group_size,
            temperature=tcfg.rollout_temperature,
        )

        # 2. Verifiable multi-objective rewards
        rewards, reward_diag = compute_rec_trajectory_rewards(
            rollout.item_ids,
            batch_sessions,
            dataset.catalog_by_id,
            rcfg,
            device=dev,
        )

        # 3. Frozen SFT reference log-probs for Schulman-k3 KL regularization
        with torch.no_grad():
            ref_log_probs, _ = ref_model.evaluate_sequence_log_probs(
                prompt_ids, rollout.response_ids, prompt_mask
            )

        # 4. Inner GRPO policy optimization epochs via antares_lab.decision.GRPOOptimizer
        policy_model.train()
        last_metrics = None
        last_entropy = 0.0
        response_mask = torch.ones_like(rollout.old_log_probs, dtype=torch.float32)

        for _inner in range(max(1, tcfg.ppo_epochs)):
            new_log_probs, token_entropies = policy_model.evaluate_sequence_log_probs(
                prompt_ids, rollout.response_ids, prompt_mask
            )
            batch = TrajectoryBatch(
                rewards=rewards,
                old_log_probs=rollout.old_log_probs.detach(),
                new_log_probs=new_log_probs,
                ref_log_probs=ref_log_probs.detach(),
                response_mask=response_mask,
            )
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = grpo.compute_loss(batch)
            loss.backward()
            if grpo.config.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(policy_model.parameters(), grpo.config.max_grad_norm)
            optimizer.step()
            last_metrics = metrics
            last_entropy = float(token_entropies.detach().mean().item())

        scheduler.step()

        assert last_metrics is not None
        val_ndcg: float | None = None
        val_comp: float | None = None
        val_cold: float | None = None
        if step % tcfg.eval_every == 0 or step == tcfg.num_steps:
            val_ndcg, val_comp, val_cold = _evaluate_policy_val_snapshot(
                policy_model,
                val_subset,
                dataset,
                sid_index,
                trie,
                vocab,
                beam_size=tcfg.val_beam_size,
            )

        logs.append(
            GRPOStepLog(
                step=step,
                mean_reward=reward_diag["mean_reward"],
                loss=last_metrics.loss,
                policy_loss=last_metrics.policy_loss,
                kl_divergence=last_metrics.kl_divergence,
                clip_fraction=last_metrics.clip_fraction,
                policy_entropy=last_entropy,
                rollout_compliance=reward_diag["compliance_rate"],
                rollout_exact_hit=reward_diag["exact_hit_rate"],
                val_ndcg_at_10=val_ndcg,
                val_compliance=val_comp,
                val_cold_start_recall=val_cold,
            )
        )

    policy_model.eval()
    return policy_model, logs
