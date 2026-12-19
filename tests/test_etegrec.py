"""Comprehensive TDD tests for ETEGRec Joint End-to-End Tokenizer-Policy Alignment."""

from __future__ import annotations

import copy
import itertools

import numpy as np
import pytest
import torch

from antares_lab.core import is_mps_available, seed_everything
from antares_lab.rec_agent.compressed_trie import CompressedSemanticIDTrie
from antares_lab.rec_agent.datasets import StructuredBenchmarkConfig, StructuredRecBenchmark
from antares_lab.rec_agent.etegrec import (
    ETEGRecConfig,
    ETEGRecJointTrainer,
    ETEGRecTrainConfig,
    JointAlignmentLoss,
    build_capacity_bounded_sid_index,
    pack_etegrec_batch,
)
from antares_lab.rec_agent.model import (
    GenerativeRecTransformer,
    RecModelConfig,
    build_default_think_tokens,
    build_session_prompt,
)
from antares_lab.rec_agent.rq_vae import RQVAE, RQVAEConfig
from antares_lab.rec_agent.trie import RecVocab, constrained_beam_search


@pytest.fixture(scope="module")
def etegrec_fixture():
    seed_everything(42)
    ds = StructuredRecBenchmark(
        StructuredBenchmarkConfig(
            num_items=72,
            num_categories=4,
            subclusters_per_category=3,
            embed_dim=24,
            cold_start_ratio=0.15,
            out_of_stock_ratio=0.10,
            num_train_sessions=96,
            num_val_sessions=16,
            num_test_sessions=16,
            history_len=4,
            max_relevant_items=6,
            seed=42,
        )
    ).build()

    rq_cfg = RQVAEConfig(
        input_dim=ds.embed_dim,
        hidden_dim=32,
        embed_dim=16,
        num_levels=3,
        codebook_size=8,
        use_ema=False,
        kmeans_init=True,
    )
    rq_vae = RQVAE(rq_cfg)
    emb_t = torch.as_tensor(ds.embeddings, dtype=torch.float32)
    rq_vae.initialize_codebooks(emb_t, seed=42)

    sid_index, _ = build_capacity_bounded_sid_index(
        rq_vae,
        ds.embeddings,
        item_ids=[it.item_id for it in ds.catalog],
        max_disambig_size=12,
    )
    vocab = RecVocab(
        num_levels=rq_cfg.num_levels,
        codebook_size=rq_cfg.codebook_size,
        max_disambig_size=12,
        num_categories=ds.num_categories,
    )
    model_cfg = RecModelConfig(
        vocab_size=vocab.vocab_size,
        d_model=32,
        n_heads=4,
        n_layers=2,
        max_seq_len=64,
        dropout=0.0,
    )
    model = GenerativeRecTransformer(model_cfg)
    return ds, rq_vae, model, sid_index, vocab


# ── 1. Config Validation & Mathematical Loss Primitives ───────────────────────


def test_etegrec_config_validation() -> None:
    with pytest.raises(ValueError, match="align_dim"):
        ETEGRecConfig(align_dim=0)
    with pytest.raises(ValueError, match="mode"):
        ETEGRecConfig(mode="invalid")
    with pytest.raises(ValueError, match="temperatures"):
        ETEGRecConfig(tokenizer_temperature=0.0)
    with pytest.raises(ValueError, match="batch_size"):
        ETEGRecTrainConfig(batch_size=1)


def test_alignment_loss_mathematical_properties() -> None:
    seed_everything(42)
    logits_a = torch.randn(8, 3, 12)
    logits_b = torch.randn(8, 3, 12)
    lp_a = torch.log_softmax(logits_a, dim=-1)
    lp_b = torch.log_softmax(logits_b, dim=-1)

    # SIA symmetric KL: 0 iff equal, strictly > 0 when distinct, strictly symmetric
    sia_same = JointAlignmentLoss.sequence_item_alignment_loss(lp_a, lp_a)
    sia_ab = JointAlignmentLoss.sequence_item_alignment_loss(lp_a, lp_b)
    sia_ba = JointAlignmentLoss.sequence_item_alignment_loss(lp_b, lp_a)
    assert float(sia_same.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(sia_ab.item()) > 0.0
    assert float(sia_ab.item()) == pytest.approx(float(sia_ba.item()), rel=1e-6, abs=1e-6)

    # Codebook balance loss: 0 on uniform marginal, strictly > 0 on collapsed codes
    uniform_lp = torch.full((16, 3, 8), -float(np.log(8.0)))
    collapsed_logits = torch.full((16, 3, 8), -20.0)
    collapsed_logits[:, :, 0] = 20.0
    collapsed_lp = torch.log_softmax(collapsed_logits, dim=-1)
    assert float(JointAlignmentLoss.codebook_balance_loss(uniform_lp).item()) == pytest.approx(
        0.0, abs=1e-5
    )
    assert float(JointAlignmentLoss.codebook_balance_loss(collapsed_lp).item()) > 1.5

    # PSA InfoNCE: aligned positive pairs score much lower loss than shuffled pairs
    loss_mod = JointAlignmentLoss(
        d_model=16, embed_dim=16, config=ETEGRecConfig(align_dim=16, psa_temperature=0.1)
    )
    with torch.no_grad():
        loss_mod.pref_proj.weight.copy_(torch.eye(16))
        loss_mod.sem_proj.weight.copy_(torch.eye(16))

    vecs = torch.randn(12, 16)
    psa_aligned = loss_mod.preference_semantic_alignment_loss(vecs, vecs)
    perm = torch.roll(vecs, shifts=1, dims=0)
    psa_mismatched = loss_mod.preference_semantic_alignment_loss(vecs, perm)
    assert float(psa_aligned.item()) < float(psa_mismatched.item())

    # Duplicate target item IDs masked cleanly without NaN; B=1 returns 0 cleanly
    dup_ids = torch.tensor([1, 1, 2, 3, 2, 4], dtype=torch.long)
    psa_dup = loss_mod.preference_semantic_alignment_loss(
        vecs[:6], vecs[:6], target_item_ids=dup_ids
    )
    assert torch.isfinite(psa_dup) and float(psa_dup.item()) >= 0.0
    psa_b1 = loss_mod.preference_semantic_alignment_loss(vecs[:1], vecs[:1])
    assert float(psa_b1.item()) == 0.0


# ── 2. Non-Zero Finite Gradients & Strict Alternating Phase Isolation ─────────


@pytest.mark.parametrize("use_ema", [False, True])
def test_joint_and_alternating_gradient_flow_and_phase_isolation(
    etegrec_fixture, use_ema: bool
) -> None:
    ds, base_rq, base_model, sid_index, vocab = etegrec_fixture
    seed_everything(42)

    rq_cfg = RQVAEConfig(
        input_dim=ds.embed_dim,
        hidden_dim=32,
        embed_dim=16,
        num_levels=3,
        codebook_size=8,
        use_ema=use_ema,
        kmeans_init=True,
    )
    rq_vae = RQVAE(rq_cfg)
    rq_vae.load_state_dict(base_rq.state_dict())
    model = copy.deepcopy(base_model)
    align = JointAlignmentLoss(
        d_model=model.config.d_model,
        embed_dim=rq_cfg.embed_dim,
        config=ETEGRecConfig(align_dim=16, mode="joint"),
    )

    emb_by_id = {it.item_id: it.embedding for it in ds.catalog}
    batch = pack_etegrec_batch(
        ds.train_sessions[:16], sid_index, vocab, emb_by_id, torch.device("cpu")
    )

    # A) Coupled joint pass: gradients flow into BOTH tokenizer & recommender + both projections
    rq_vae.train()
    model.train()
    rq_vae.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    align.zero_grad(set_to_none=True)

    out_joint = align(
        rq_vae,
        model,
        vocab,
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        loss_mask=batch.loss_mask,
        target_start_positions=batch.target_start_positions,
        target_embeddings=batch.target_embeddings,
        target_item_ids=batch.target_item_ids,
    )
    assert torch.isfinite(out_joint.total_loss)
    out_joint.total_loss.backward()

    for name, p in rq_vae.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad on rq_vae.{name}"
            assert torch.isfinite(p.grad).all()
            assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad on rq_vae.{name}"
    if not use_ema:
        for lvl, q in enumerate(rq_vae.quantizers):
            assert (
                q.codebook.grad is not None and float(q.codebook.grad.abs().max().item()) > 0.0
            ), f"Codebook level {lvl} must receive non-zero alignment/VQ gradients"
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad on model.{name}"
            assert torch.isfinite(p.grad).all()
            assert float(p.grad.abs().max().item()) > 0.0
    assert (
        align.pref_proj.weight.grad is not None
        and float(align.pref_proj.weight.grad.abs().max().item()) > 0.0
    )
    assert (
        align.sem_proj.weight.grad is not None
        and float(align.sem_proj.weight.grad.abs().max().item()) > 0.0
    )

    # B) Tokenizer phase (detach_recommender=True): strictly isolates recommender & pref_proj
    rq_vae.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    align.zero_grad(set_to_none=True)
    out_it = align(
        rq_vae,
        model,
        vocab,
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        loss_mask=batch.loss_mask,
        target_start_positions=batch.target_start_positions,
        target_embeddings=batch.target_embeddings,
        target_item_ids=batch.target_item_ids,
        detach_recommender=True,
        detach_tokenizer=False,
    )
    out_it.it_loss.backward()
    assert all(p.grad is None for p in model.parameters())
    assert align.pref_proj.weight.grad is None
    assert align.sem_proj.weight.grad is not None
    assert any(
        p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in rq_vae.parameters()
    )

    # C) Recommender phase (detach_tokenizer=True): strictly isolates rq_vae & sem_proj
    rq_vae.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    align.zero_grad(set_to_none=True)
    out_gr = align(
        rq_vae,
        model,
        vocab,
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        loss_mask=batch.loss_mask,
        target_start_positions=batch.target_start_positions,
        target_embeddings=batch.target_embeddings,
        target_item_ids=batch.target_item_ids,
        detach_recommender=False,
        detach_tokenizer=True,
    )
    out_gr.gr_loss.backward()
    assert all(p.grad is None for p in rq_vae.parameters())
    assert align.sem_proj.weight.grad is None
    assert align.pref_proj.weight.grad is not None
    assert any(
        p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in model.parameters()
    )


# ── 3. Deterministic Monotonic Convergence (seed=42) ──────────────────────────


@pytest.mark.parametrize("mode", ["joint", "alternating"])
def test_deterministic_monotonic_joint_alignment_loss_decrease(etegrec_fixture, mode: str) -> None:
    ds, base_rq, base_model, sid_index, vocab = etegrec_fixture
    seed_everything(42)

    rq_vae = copy.deepcopy(base_rq)
    model = copy.deepcopy(base_model)
    trainer = ETEGRecJointTrainer(
        rq_vae,
        model,
        vocab,
        config=ETEGRecConfig(
            align_dim=16,
            sia_weight=0.30,
            psa_weight=0.25,
            balance_weight=0.10,
            mode=mode,
        ),
        train_config=ETEGRecTrainConfig(
            tokenizer_lr=3e-3,
            recommender_lr=3e-3,
            weight_decay=0.0,
        ),
        device="cpu",
    )

    emb_by_id = {it.item_id: it.embedding for it in ds.catalog}
    fixed_batch = pack_etegrec_batch(
        ds.train_sessions[:24], sid_index, vocab, emb_by_id, torch.device("cpu")
    )

    losses: list[float] = []
    sia_losses: list[float] = []
    psa_losses: list[float] = []
    for _step in range(20):
        if mode == "joint":
            out = trainer.joint_step(fixed_batch)
            losses.append(float(out.total_loss.item()))
            sia_losses.append(float(out.sia_loss.item()))
            psa_losses.append(float(out.psa_loss.item()))
        else:
            trainer.tokenizer_step(fixed_batch)
            out_gr = trainer.recommender_step(fixed_batch)
            losses.append(float(out_gr.total_loss.item()))
            sia_losses.append(float(out_gr.sia_loss.item()))
            psa_losses.append(float(out_gr.psa_loss.item()))

    # Verify strictly decreasing monotonic checkpoints across deterministic optimization steps
    assert losses[-1] < losses[0] * 0.65, (
        f"Expected >=35% drop, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    )
    assert sia_losses[-1] < sia_losses[0], (
        f"Expected SIA loss to decrease: {sia_losses[0]:.4f} -> {sia_losses[-1]:.4f}"
    )
    assert psa_losses[-1] < psa_losses[0], (
        f"Expected PSA loss to decrease: {psa_losses[0]:.4f} -> {psa_losses[-1]:.4f}"
    )
    checkpoints = [losses[0], losses[5], losses[10], losses[15], losses[19]]
    for prev, nxt in itertools.pairwise(checkpoints):
        assert nxt < prev, f"Expected monotonic decrease across checkpoints, got {checkpoints}"


# ── 4. Codebook Health & Anti-Collapse Guard ──────────────────────────────────


def test_etegrec_anti_collapse_preserves_and_revives_codebook_utilization(etegrec_fixture) -> None:
    ds, _, base_model, sid_index, vocab = etegrec_fixture
    seed_everything(42)

    # Start with a deliberately collapsed level-0 codebook (only 1 of 8 codes active!)
    rq_vae = RQVAE(
        RQVAEConfig(
            input_dim=ds.embed_dim,
            hidden_dim=32,
            embed_dim=16,
            num_levels=3,
            codebook_size=8,
            use_ema=True,
            kmeans_init=False,
        )
    )
    with torch.no_grad():
        rq_vae.quantizers[0].codebook.data[0].zero_()
        rq_vae.quantizers[0].codebook.data[1:].fill_(500.0)
        rq_vae.quantizers[0].usage_count.zero_()

    emb_t = torch.as_tensor(ds.embeddings, dtype=torch.float32)
    used_before = len(set(rq_vae.encode_codes(emb_t)[:, 0].tolist()))
    assert used_before == 1

    model = copy.deepcopy(base_model)
    trainer = ETEGRecJointTrainer(
        rq_vae,
        model,
        vocab,
        config=ETEGRecConfig(
            align_dim=16,
            sia_weight=0.20,
            psa_weight=0.20,
            balance_weight=0.20,
            mode="alternating",
        ),
        train_config=ETEGRecTrainConfig(
            num_rounds=3,
            tokenizer_steps_per_round=6,
            recommender_steps_per_round=6,
            batch_size=32,
            revive_threshold=1.0,
            revive_min_utilization=0.90,
        ),
        device="cpu",
    )
    artifacts = trainer.fit(ds, sid_index, seed=42)
    used_after = len(set(artifacts.rq_vae.encode_codes(emb_t)[:, 0].tolist()))
    assert used_after > used_before
    assert artifacts.diagnostics.mean_codebook_utilization >= 0.75
    assert sum(log.revived_codes for log in artifacts.round_logs) > 0


# ── 5. Capacity-Bounded Index Refresh & End-to-End Pipeline Integration ───────


def test_capacity_bounded_sid_index_handles_forced_collision_overflow() -> None:
    seed_everything(7)
    rq = RQVAE(
        RQVAEConfig(
            input_dim=16,
            hidden_dim=16,
            embed_dim=8,
            num_levels=2,
            codebook_size=4,
            kmeans_init=False,
        )
    )
    # Force all 20 items to collapse onto raw code (0, 0)
    with torch.no_grad():
        for q in rq.quantizers:
            q.codebook.data[0].zero_()
            q.codebook.data[1:].fill_(1e3)
    embs = torch.randn(20, 16)
    max_disambig = 4

    index, diag = build_capacity_bounded_sid_index(rq, embs, max_disambig_size=max_disambig)
    assert diag.num_items == 20
    assert diag.unique_sids == 20
    assert diag.max_bucket_size <= max_disambig
    for iid, sid in index.item_to_sid.items():
        assert index.sid_to_item[sid] == iid
        assert 0 <= sid[-1] < max_disambig

    # Verify CompressedSemanticIDTrie builds cleanly on the capacity-bounded index
    vocab = RecVocab(
        num_levels=2, codebook_size=4, max_disambig_size=max_disambig, num_categories=2
    )
    trie = CompressedSemanticIDTrie.from_index(index, vocab)
    assert trie.num_items == 20


@pytest.mark.parametrize("mode", ["alternating", "joint"])
def test_etegrec_full_fit_returns_synchronized_compressed_trie_and_valid_decoding(
    etegrec_fixture,
    mode: str,
) -> None:
    ds, base_rq, base_model, sid_index, vocab = etegrec_fixture
    seed_everything(42)

    trainer = ETEGRecJointTrainer(
        copy.deepcopy(base_rq),
        copy.deepcopy(base_model),
        vocab,
        config=ETEGRecConfig(
            align_dim=16,
            sia_weight=0.25,
            psa_weight=0.20,
            balance_weight=0.10,
            mode=mode,
        ),
        train_config=ETEGRecTrainConfig(
            num_rounds=3,
            tokenizer_steps_per_round=5,
            recommender_steps_per_round=8,
            batch_size=32,
        ),
        device="cpu",
    )
    artifacts = trainer.fit(ds, sid_index, seed=42)

    assert len(artifacts.round_logs) == 3
    assert isinstance(artifacts.trie, CompressedSemanticIDTrie)
    assert artifacts.trie.num_items == ds.num_items
    assert artifacts.diagnostics.unique_sids == ds.num_items
    assert artifacts.diagnostics.mean_codebook_utilization >= 0.75
    assert artifacts.round_logs[-1].gr_loss < artifacts.round_logs[0].gr_loss

    # Verify to_dict serialization & 100% valid constrained decoding on synchronized trie
    log_dict = artifacts.round_logs[-1].to_dict()
    for key in ("round_idx", "it_loss", "gr_loss", "sia_loss", "psa_loss", "sid_change_rate"):
        assert key in log_dict

    session = ds.test_sessions[0]
    prompt = build_session_prompt(
        session.history_item_ids,
        artifacts.sid_index,
        vocab,
        think_tokens=build_default_think_tokens(session, vocab),
    )
    cands = constrained_beam_search(
        artifacts.model, prompt, artifacts.trie, vocab, beam_size=10, top_k=8
    )
    assert len(cands) == 8
    assert all(c.is_valid and c.item_id is not None for c in cands)


# ── 6. CPU vs PyTorch MPS Numerical Parity (Forward & Gradients) ──────────────


def test_etegrec_cpu_mps_numerical_parity_and_gradients(etegrec_fixture) -> None:
    if not is_mps_available():
        pytest.skip("MPS accelerator unavailable on this host")

    ds, base_rq, base_model, sid_index, vocab = etegrec_fixture
    seed_everything(42)

    cpu_dev = torch.device("cpu")
    mps_dev = torch.device("mps")

    rq_cpu = copy.deepcopy(base_rq).to(cpu_dev).train()
    model_cpu = copy.deepcopy(base_model).to(cpu_dev).train()
    align_cpu = JointAlignmentLoss(
        d_model=model_cpu.config.d_model,
        embed_dim=rq_cpu.config.embed_dim,
        config=ETEGRecConfig(align_dim=16, mode="joint"),
    ).to(cpu_dev)

    rq_mps = copy.deepcopy(rq_cpu).to(mps_dev).train()
    model_mps = copy.deepcopy(model_cpu).to(mps_dev).train()
    align_mps = copy.deepcopy(align_cpu).to(mps_dev)

    emb_by_id = {it.item_id: it.embedding for it in ds.catalog}
    batch_cpu = pack_etegrec_batch(ds.train_sessions[:12], sid_index, vocab, emb_by_id, cpu_dev)
    batch_mps = pack_etegrec_batch(ds.train_sessions[:12], sid_index, vocab, emb_by_id, mps_dev)

    out_cpu = align_cpu(
        rq_cpu,
        model_cpu,
        vocab,
        input_ids=batch_cpu.input_ids,
        attention_mask=batch_cpu.attention_mask,
        loss_mask=batch_cpu.loss_mask,
        target_start_positions=batch_cpu.target_start_positions,
        target_embeddings=batch_cpu.target_embeddings,
        target_item_ids=batch_cpu.target_item_ids,
    )
    out_mps = align_mps(
        rq_mps,
        model_mps,
        vocab,
        input_ids=batch_mps.input_ids,
        attention_mask=batch_mps.attention_mask,
        loss_mask=batch_mps.loss_mask,
        target_start_positions=batch_mps.target_start_positions,
        target_embeddings=batch_mps.target_embeddings,
        target_item_ids=batch_mps.target_item_ids,
    )

    for attr in (
        "total_loss",
        "it_loss",
        "gr_loss",
        "recon_loss",
        "vq_loss",
        "rec_loss",
        "sia_loss",
        "psa_loss",
        "balance_loss",
    ):
        v_cpu = getattr(out_cpu, attr)
        v_mps = getattr(out_mps, attr).cpu()
        assert torch.allclose(v_cpu, v_mps, atol=1e-4, rtol=1e-4), (
            f"CPU/MPS mismatch on {attr}: cpu={v_cpu.item():.6f} vs mps={v_mps.item():.6f}"
        )

    out_cpu.total_loss.backward()
    out_mps.total_loss.backward()

    for (name, p_cpu), (_, p_mps) in zip(
        rq_cpu.named_parameters(), rq_mps.named_parameters(), strict=True
    ):
        if p_cpu.requires_grad:
            assert p_cpu.grad is not None and p_mps.grad is not None
            assert torch.allclose(p_cpu.grad, p_mps.grad.cpu(), atol=1e-3, rtol=1e-3), (
                f"Grad mismatch on rq_vae.{name}"
            )
    for (name, p_cpu), (_, p_mps) in zip(
        align_cpu.named_parameters(), align_mps.named_parameters(), strict=True
    ):
        assert p_cpu.grad is not None and p_mps.grad is not None
        assert torch.allclose(p_cpu.grad, p_mps.grad.cpu(), atol=1e-3, rtol=1e-3), (
            f"Grad mismatch on align.{name}"
        )
    for (name, p_cpu), (_, p_mps) in zip(
        model_cpu.named_parameters(), model_mps.named_parameters(), strict=True
    ):
        if p_cpu.requires_grad:
            assert p_cpu.grad is not None and p_mps.grad is not None
            assert torch.allclose(p_cpu.grad, p_mps.grad.cpu(), atol=1e-3, rtol=1e-3), (
                f"Grad mismatch on model.{name}"
            )
