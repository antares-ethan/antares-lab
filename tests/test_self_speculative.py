"""Comprehensive TDD tests for Layer-Skip Self-Speculative Decoding & lossless verification."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from antares_lab.core import is_mps_available, seed_everything
from antares_lab.generative.speculative import (
    LayerSkipCausalLM,
    LayerSkipSpecConfig,
    SelfSpeculativeDecoder,
    SpeculativeDecodeConfig,
    SpeculativeKVCache,
    exact_speculative_marginal_distribution,
    expected_acceptance_rate,
    logits_to_probs,
    residual_distribution,
    verify_draft_tokens,
)


def test_layer_skip_config_validation_and_derived_ratios() -> None:
    """LayerSkipSpecConfig validates invariants for both early-exit and selective-skip modes."""
    cfg_ee = LayerSkipSpecConfig(
        vocab_size=64,
        hidden_dim=64,
        num_layers=8,
        num_heads=4,
        num_kv_heads=2,
        exit_layer=2,
        draft_mode="early_exit",
    )
    assert cfg_ee.resolved_num_kv_heads == 2
    assert cfg_ee.resolved_head_dim == 16
    assert cfg_ee.gqa_group_size == 2
    assert cfg_ee.draft_active_layers == (0, 1)
    assert cfg_ee.draft_layer_ratio == pytest.approx(0.25)
    assert cfg_ee.skip_ratio == pytest.approx(0.75)

    cfg_sel = LayerSkipSpecConfig(
        vocab_size=64,
        hidden_dim=64,
        num_layers=6,
        num_heads=4,
        draft_mode="selective_skip",
        skip_layers=(1, 3, 4),
    )
    assert cfg_sel.draft_active_layers == (0, 2, 5)
    assert cfg_sel.skip_ratio == pytest.approx(0.5)

    with pytest.raises(ValueError, match="vocab_size"):
        LayerSkipSpecConfig(vocab_size=2)
    with pytest.raises(ValueError, match="num_layers"):
        LayerSkipSpecConfig(num_layers=1)
    with pytest.raises(ValueError, match="divisible by num_kv_heads"):
        LayerSkipSpecConfig(num_heads=6, num_kv_heads=4)
    with pytest.raises(ValueError, match="even integer"):
        LayerSkipSpecConfig(hidden_dim=60, num_heads=4, head_dim=15)
    with pytest.raises(ValueError, match="exit_layer"):
        LayerSkipSpecConfig(num_layers=6, exit_layer=6, draft_mode="early_exit")
    with pytest.raises(ValueError, match="skip_layers must be non-empty"):
        LayerSkipSpecConfig(num_layers=6, draft_mode="selective_skip", skip_layers=())
    with pytest.raises(ValueError, match="Cannot skip all"):
        LayerSkipSpecConfig(num_layers=2, draft_mode="selective_skip", skip_layers=(0, 1))
    with pytest.raises(ValueError, match="duplicates"):
        LayerSkipSpecConfig(num_layers=4, draft_mode="selective_skip", skip_layers=(1, 1))


def test_speculative_decode_config_validation() -> None:
    """SpeculativeDecodeConfig rejects out-of-range sampling and adaptive-gamma parameters."""
    cfg = SpeculativeDecodeConfig(
        gamma=4,
        temperature=0.7,
        top_k=20,
        top_p=0.9,
        adaptive_gamma=True,
        min_gamma=2,
        max_gamma=6,
        early_exit_confidence_threshold=0.4,
    )
    assert cfg.gamma == 4

    with pytest.raises(ValueError, match="gamma"):
        SpeculativeDecodeConfig(gamma=0)
    with pytest.raises(ValueError, match="temperature"):
        SpeculativeDecodeConfig(temperature=-0.1)
    with pytest.raises(ValueError, match="top_p"):
        SpeculativeDecodeConfig(top_p=0.0)
    with pytest.raises(ValueError, match="Initial gamma"):
        SpeculativeDecodeConfig(gamma=1, adaptive_gamma=True, min_gamma=2, max_gamma=6)
    with pytest.raises(ValueError, match="early_exit_confidence_threshold"):
        SpeculativeDecodeConfig(early_exit_confidence_threshold=1.2)


def test_exact_lossless_marginal_distribution_invariance_analytical() -> None:
    """Analytically prove ||P_spec - P_target||_1 == 0 across random and adversarial pairs."""
    seed_everything(7)
    vocab = 32
    p_rand = F.softmax(torch.randn(16, vocab) * 2.0, dim=-1)
    q_rand = F.softmax(torch.randn(16, vocab) * 1.5, dim=-1)

    marginal = exact_speculative_marginal_distribution(p_rand, q_rand)
    assert torch.allclose(marginal, p_rand, atol=1e-6, rtol=1e-5)

    # Identical distributions p == q -> acceptance == 1.0 and residual fallback stays finite.
    marginal_same = exact_speculative_marginal_distribution(p_rand, p_rand)
    assert torch.allclose(marginal_same, p_rand, atol=1e-6)
    assert torch.allclose(expected_acceptance_rate(p_rand, p_rand), torch.ones(16), atol=1e-6)
    res_same = residual_distribution(p_rand, p_rand)
    assert torch.isfinite(res_same).all()
    assert torch.allclose(res_same.sum(dim=-1), torch.ones(16), atol=1e-6)

    # Adversarial disjoint support: p puts all mass on [0..3], q puts all mass on [4..7].
    p_disjoint = torch.tensor([[0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0]])
    q_disjoint = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25]])
    marginal_disjoint = exact_speculative_marginal_distribution(p_disjoint, q_disjoint)
    assert torch.allclose(marginal_disjoint, p_disjoint, atol=1e-6)
    assert float(expected_acceptance_rate(p_disjoint, q_disjoint).item()) == pytest.approx(0.0)

    # Partial zero-support in draft where target has positive mass (p(x) > 0, q(x) == 0).
    p_partial = torch.tensor([[0.5, 0.3, 0.2, 0.0]])
    q_partial = torch.tensor([[0.0, 0.6, 0.3, 0.1]])
    marginal_partial = exact_speculative_marginal_distribution(p_partial, q_partial)
    assert torch.allclose(marginal_partial, p_partial, atol=1e-6)


def test_stochastic_rejection_sampling_monte_carlo_lossless() -> None:
    """Empirical Monte Carlo draws from verify_draft_tokens match target p(x) losslessly."""
    # Deliberately mismatched target p vs draft q (TV(p, q) = 0.45).
    p = torch.tensor([0.50, 0.25, 0.15, 0.07, 0.03], dtype=torch.float32)
    q = torch.tensor([0.10, 0.20, 0.35, 0.25, 0.10], dtype=torch.float32)
    tv_pq = 0.5 * float(torch.abs(p - q).sum().item())
    assert tv_pq == pytest.approx(0.45, abs=1e-6)

    num_samples = 12_000
    gen = torch.Generator().manual_seed(2026)
    draft_draws = torch.multinomial(q, num_samples=num_samples, replacement=True, generator=gen)
    uniforms = torch.rand(num_samples, generator=gen)

    counts = torch.zeros_like(p)
    accepted_total = 0
    q_batch = q.unsqueeze(0)
    p_batch = torch.stack((p, p), dim=0)

    for idx in range(num_samples):
        res = verify_draft_tokens(
            draft_tokens=draft_draws[idx : idx + 1],
            draft_probs=q_batch,
            target_probs=p_batch,
            greedy=False,
            generator=gen,
            uniform_draws=uniforms[idx : idx + 1],
        )
        emitted_first = int(res.accepted_tokens[0].item())
        counts[emitted_first] += 1.0
        accepted_total += res.num_accepted_draft

    empirical = counts / float(num_samples)
    tv_empirical_vs_p = 0.5 * float(torch.abs(empirical - p).sum().item())
    expected_beta = float(expected_acceptance_rate(p, q).item())
    empirical_beta = accepted_total / float(num_samples)

    assert tv_empirical_vs_p < 0.02, f"TV(empirical, p)={tv_empirical_vs_p:.4f} too large!"
    assert abs(empirical_beta - expected_beta) < 0.02


def test_verify_draft_tokens_all_branches_and_bonus_token() -> None:
    """Verify full acceptance (bonus token), immediate rejection, and mid-round rejection."""
    # 3 draft tokens -> target has 4 positions (3 verify + 1 bonus).
    p = torch.tensor(
        [
            [0.9, 0.1, 0.0, 0.0],  # argmax 0
            [0.0, 0.8, 0.2, 0.0],  # argmax 1
            [0.0, 0.0, 0.95, 0.05],  # argmax 2
            [0.0, 0.0, 0.1, 0.9],  # bonus argmax 3
        ],
        dtype=torch.float32,
    )
    q = p[:3].clone()

    # Case 1: Greedy all-accepted emits K + 1 = 4 tokens including bonus token 3.
    res_all = verify_draft_tokens(
        draft_tokens=torch.tensor([0, 1, 2]),
        draft_probs=q,
        target_probs=p,
        greedy=True,
    )
    assert res_all.all_accepted is True
    assert res_all.bonus_token_used is True
    assert res_all.num_accepted_draft == 3
    assert res_all.emitted_count == 4
    assert res_all.rejection_position is None
    assert res_all.accepted_tokens.tolist() == [0, 1, 2, 3]

    # Case 2: Greedy rejection at position 1 emits [0, 1] (prefix 0 + corrected 1).
    res_mid = verify_draft_tokens(
        draft_tokens=torch.tensor([0, 3, 2]),
        draft_probs=q,
        target_probs=p,
        greedy=True,
    )
    assert res_mid.all_accepted is False
    assert res_mid.bonus_token_used is False
    assert res_mid.num_accepted_draft == 1
    assert res_mid.emitted_count == 2
    assert res_mid.rejection_position == 1
    assert res_mid.accepted_tokens.tolist() == [0, 1]

    # Case 3: Immediate rejection at position 0 emits [0] only.
    res_zero = verify_draft_tokens(
        draft_tokens=torch.tensor([2, 1, 2]),
        draft_probs=q,
        target_probs=p,
        greedy=True,
    )
    assert res_zero.num_accepted_draft == 0
    assert res_zero.emitted_count == 1
    assert res_zero.rejection_position == 0
    assert res_zero.accepted_tokens.tolist() == [0]


def test_logits_to_probs_temperature_topk_topp() -> None:
    """logits_to_probs handles greedy one-hot, top-k, and top-p truncation cleanly."""
    logits = torch.tensor([1.0, 4.0, 2.0, 0.5, -1.0])
    p_greedy = logits_to_probs(logits, temperature=0.0)
    assert p_greedy.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]

    p_topk = logits_to_probs(logits, temperature=1.0, top_k=2)
    assert float(p_topk.sum().item()) == pytest.approx(1.0, abs=1e-6)
    assert int((p_topk > 0).sum().item()) == 2
    assert p_topk[1] > p_topk[2] > 0.0

    p_topp = logits_to_probs(logits, temperature=0.5, top_p=0.5)
    assert float(p_topp.sum().item()) == pytest.approx(1.0, abs=1e-6)
    assert p_topp[1] > 0.99


def test_kv_cache_split_layer_reuse_and_crop_equivalence() -> None:
    """Early-exit split (0..E-1 then E..N-1) with KV reuse equals full-model forward exactly."""
    seed_everything(13)
    cfg = LayerSkipSpecConfig(
        vocab_size=48,
        hidden_dim=64,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        exit_layer=2,
    )
    model = LayerSkipCausalLM(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 10))

    with torch.inference_mode():
        # Reference: single uncached full forward pass.
        ref_logits = model.forward(tokens)
        assert isinstance(ref_logits, torch.Tensor)

        # Split execution with KV cache: prefill 6 tokens, then early-exit 4 tokens one-by-one,
        # then verify remaining layers in one parallel pass!
        kv = SpeculativeKVCache(cfg.num_layers)
        model.forward(tokens[:, :6], kv_cache=kv)
        assert kv.min_seq_len == 6 and kv.max_seq_len == 6

        exits = []
        for pos in range(6, 10):
            _, h_e = model.forward_early_exit(tokens[:, pos : pos + 1], kv_cache=kv)
            exits.append(h_e)
        # Early layers advanced to 10, late layers still at 6.
        assert kv.layer_seq_len(0) == 10
        assert kv.layer_seq_len(1) == 10
        assert kv.layer_seq_len(2) == 6
        assert kv.layer_seq_len(5) == 6

        stacked_exit = torch.cat(exits, dim=1)
        tail_logits = model.forward_remaining_layers(stacked_exit, kv_cache=kv)
        assert kv.min_seq_len == 10 and kv.max_seq_len == 10
        assert torch.allclose(tail_logits, ref_logits[:, 6:, :], atol=1e-5, rtol=1e-4)

        # Rollback KV cache to 7 and re-run tail [7..9]: must still match reference exactly.
        kv.crop(7)
        assert kv.min_seq_len == 7 and kv.max_seq_len == 7
        recomputed = model.forward(tokens[:, 7:], kv_cache=kv)
        assert isinstance(recomputed, torch.Tensor)
        assert torch.allclose(recomputed, ref_logits[:, 7:, :], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("gamma", [1, 3, 5])
@pytest.mark.parametrize("exit_layer", [1, 3, 5])
def test_greedy_early_exit_speculative_matches_vanilla_bit_exact(
    gamma: int,
    exit_layer: int,
) -> None:
    """LayerSkip early-exit greedy decoding matches vanilla KV-cached decoding token-for-token."""
    seed_everything(42 + gamma * 10 + exit_layer)
    cfg = LayerSkipSpecConfig(
        vocab_size=64,
        hidden_dim=64,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        exit_layer=exit_layer,
        draft_mode="early_exit",
    )
    model = LayerSkipCausalLM(cfg).eval()
    decoder = SelfSpeculativeDecoder(model)
    prompt = torch.randint(0, cfg.vocab_size, (1, 7))

    vanilla = decoder.generate_vanilla(prompt, max_new_tokens=20, temperature=0.0)
    spec = decoder.generate_speculative(
        prompt,
        max_new_tokens=20,
        config=SpeculativeDecodeConfig(gamma=gamma, temperature=0.0),
    )

    assert torch.equal(spec.token_ids, vanilla.token_ids)
    assert torch.equal(spec.generated_ids, vanilla.generated_ids)
    assert spec.stats.generated_tokens == 20
    assert spec.stats.verification_rounds <= 20
    assert 0.0 <= spec.stats.acceptance_rate <= 1.0


def test_greedy_selective_skip_and_adaptive_options_match_vanilla_bit_exact() -> None:
    """Draft-&-Verify selective skip, adaptive gamma, and confidence threshold match vanilla."""
    seed_everything(99)
    cfg = LayerSkipSpecConfig(
        vocab_size=64,
        hidden_dim=64,
        num_layers=6,
        num_heads=4,
        draft_mode="selective_skip",
        skip_layers=(1, 3, 4),
    )
    model = LayerSkipCausalLM(cfg).eval()
    decoder = SelfSpeculativeDecoder(model)
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))

    vanilla = decoder.generate_vanilla(prompt, max_new_tokens=18, temperature=0.0)
    spec_sel = decoder.generate_speculative(
        prompt,
        max_new_tokens=18,
        config=SpeculativeDecodeConfig(
            gamma=4,
            temperature=0.0,
            adaptive_gamma=True,
            min_gamma=1,
            max_gamma=6,
            early_exit_confidence_threshold=0.15,
        ),
    )
    assert torch.equal(spec_sel.token_ids, vanilla.token_ids)
    assert spec_sel.stats.generated_tokens == 18

    # Verify EOS stopping matches vanilla exactly (stopping at first occurrence of eos_id).
    eos_id = int(vanilla.generated_ids[0, 6].item())
    expected_eos_len = (
        int((vanilla.generated_ids[0] == eos_id).nonzero(as_tuple=False)[0].item()) + 1
    )
    vanilla_eos = decoder.generate_vanilla(
        prompt, max_new_tokens=18, temperature=0.0, eos_token_id=eos_id
    )
    spec_eos = decoder.generate_speculative(
        prompt,
        max_new_tokens=18,
        config=SpeculativeDecodeConfig(gamma=4, temperature=0.0, eos_token_id=eos_id),
    )
    assert torch.equal(spec_eos.token_ids, vanilla_eos.token_ids)
    assert spec_eos.stats.generated_tokens == expected_eos_len
    assert vanilla_eos.stats.generated_tokens == expected_eos_len


def test_stochastic_speculative_generation_with_topk_topp_and_zero_tokens() -> None:
    """Stochastic self-speculative generation respects budget, top-k/top-p, and 0-token edge case."""
    seed_everything(101)
    cfg = LayerSkipSpecConfig(vocab_size=64, hidden_dim=64, num_layers=6, num_heads=4, exit_layer=2)
    model = LayerSkipCausalLM(cfg).eval()
    decoder = SelfSpeculativeDecoder(model)
    prompt = torch.randint(0, cfg.vocab_size, (1, 6))

    # Zero-token generation edge case.
    res_zero = decoder.generate_speculative(prompt, max_new_tokens=0)
    assert res_zero.generated_ids.shape == (1, 0)
    assert torch.equal(res_zero.token_ids, prompt)

    gen = torch.Generator().manual_seed(777)
    res_stoch = decoder.generate_speculative(
        prompt,
        max_new_tokens=16,
        config=SpeculativeDecodeConfig(gamma=4, temperature=0.8, top_k=16, top_p=0.9),
        generator=gen,
    )
    assert res_stoch.generated_ids.shape == (1, 16)
    assert res_stoch.stats.generated_tokens == 16
    assert res_stoch.stats.total_drafted > 0
    stats_dict = res_stoch.stats.to_dict()
    assert stats_dict["generated_tokens"] == 16


def test_early_exit_self_distillation_improves_acceptance_and_cuts_layer_evals() -> None:
    """LayerSkip early-exit self-distillation aligns early layers and boosts acceptance rate."""
    seed_everything(2026)
    cfg = LayerSkipSpecConfig(
        vocab_size=32,
        hidden_dim=64,
        num_layers=8,
        num_heads=4,
        num_kv_heads=2,
        exit_layer=2,
        draft_mode="early_exit",
    )
    model = LayerSkipCausalLM(cfg)
    decoder = SelfSpeculativeDecoder(model)

    # Structured periodic corpus: next token = (token + 3) % vocab.
    seq = torch.tensor([[(i * 3) % cfg.vocab_size for i in range(48)]], dtype=torch.long)
    inputs = seq[:, :-1]
    targets = seq[:, 1:]
    prompt = seq[:, :8]

    model.eval()
    before_spec = decoder.generate_speculative(
        prompt,
        max_new_tokens=24,
        config=SpeculativeDecodeConfig(gamma=4, temperature=0.0),
    )

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses: list[float] = []
    for _ in range(45):
        opt.zero_grad()
        loss, metrics = model.compute_early_exit_loss(
            inputs,
            targets,
            exit_layers=(2, 4),
            early_ce_weight=0.7,
            kl_distill_weight=0.5,
        )
        loss.backward()
        opt.step()
        losses.append(metrics["total_loss"])

    assert losses[-1] < losses[0] * 0.25

    model.eval()
    vanilla_after = decoder.generate_vanilla(prompt, max_new_tokens=24, temperature=0.0)
    after_spec = decoder.generate_speculative(
        prompt,
        max_new_tokens=24,
        config=SpeculativeDecodeConfig(gamma=4, temperature=0.0),
    )
    assert torch.equal(after_spec.token_ids, vanilla_after.token_ids)
    assert after_spec.stats.acceptance_rate > before_spec.stats.acceptance_rate
    assert after_spec.stats.acceptance_rate >= 0.75
    assert after_spec.stats.mean_tokens_per_round > 2.5
    assert after_spec.stats.layer_eval_ratio < 0.85


@pytest.mark.skipif(not is_mps_available(), reason="MPS backend not available on this host")
def test_layer_skip_cpu_vs_mps_parity() -> None:
    """LayerSkip forward pass and greedy self-speculative decoding match across CPU and MPS."""
    seed_everything(314)
    cfg = LayerSkipSpecConfig(
        vocab_size=48,
        hidden_dim=64,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        exit_layer=2,
    )
    model_cpu = LayerSkipCausalLM(cfg).eval()
    model_mps = LayerSkipCausalLM(cfg).eval()
    model_mps.load_state_dict(model_cpu.state_dict())
    model_mps.to(torch.device("mps"))

    prompt_cpu = torch.randint(0, cfg.vocab_size, (1, 6))
    prompt_mps = prompt_cpu.to(torch.device("mps"))

    with torch.inference_mode():
        logits_cpu, early_cpu = model_cpu.forward(prompt_cpu, return_early_exit_logits=True)
        logits_mps, early_mps = model_mps.forward(prompt_mps, return_early_exit_logits=True)
        assert torch.allclose(logits_cpu, logits_mps.cpu(), atol=1e-4, rtol=1e-4)
        assert torch.allclose(early_cpu, early_mps.cpu(), atol=1e-4, rtol=1e-4)

    res_cpu = SelfSpeculativeDecoder(model_cpu).generate_speculative(
        prompt_cpu,
        max_new_tokens=14,
        config=SpeculativeDecodeConfig(gamma=4, temperature=0.0),
    )
    res_mps = SelfSpeculativeDecoder(model_mps).generate_speculative(
        prompt_mps,
        max_new_tokens=14,
        config=SpeculativeDecodeConfig(gamma=4, temperature=0.0),
    )
    assert torch.equal(res_cpu.token_ids, res_mps.token_ids.cpu())
