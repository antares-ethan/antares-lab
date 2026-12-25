"""TDD tests for GLM-5.4-style Loop Transformer, Hybrid Loop KV, and Loop Self-Speculation."""

from __future__ import annotations

import pytest
import torch

from antares_lab.core import resolve_device, seed_everything
from antares_lab.generative.speculative import (
    LoopKVCache,
    LoopSelfSpeculativeDecoder,
    LoopTransformerCausalLM,
    LoopTransformerConfig,
    SpeculativeDecodeConfig,
    analyze_glm54_scale_profile,
)


def test_loop_config_glm54_topology_and_validation() -> None:
    full_cfg = LoopTransformerConfig.glm54_scaled(
        scale="full_topology", hidden_dim=128, num_heads=4, num_kv_heads=2
    )
    assert full_cfg.physical_layers == 78
    assert full_cfg.effective_layers == 106
    assert full_cfg.extra_loop_layers == 28
    assert pytest.approx(full_cfg.depth_expansion_ratio, rel=1e-4) == 106 / 78

    half_cfg = LoopTransformerConfig.glm54_scaled(
        scale="half", hidden_dim=128, num_heads=4, num_kv_heads=2
    )
    assert half_cfg.physical_layers == 39
    assert half_cfg.effective_layers == 53
    assert pytest.approx(half_cfg.depth_expansion_ratio, rel=1e-4) == 106 / 78

    with pytest.raises(ValueError, match="loop_sliding_window"):
        LoopTransformerConfig(kv_cache_mode="hybrid_window", loop_sliding_window=0)
    with pytest.raises(ValueError, match="gate_init_biases"):
        LoopTransformerConfig(num_loops=2, gate_init_biases=(0.0,))


@pytest.mark.parametrize("kv_mode", ["separate", "cross_loop_share", "hybrid_window"])
def test_prefill_matches_incremental_kv_decode_all_modes(kv_mode: str) -> None:
    """Prefill (S=L) and token-by-token KV decode must be numerically identical in all 3 modes."""
    seed_everything(101)
    cfg = LoopTransformerConfig(
        vocab_size=64,
        hidden_dim=48,
        num_open_layers=2,
        num_loop_layers=3,
        num_close_layers=2,
        num_loops=2,
        num_heads=4,
        num_kv_heads=2,
        kv_cache_mode=kv_mode,  # type: ignore[arg-type]
        loop_sliding_window=6,
        use_progressive_gates=True,
    )
    model = LoopTransformerCausalLM(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 18), dtype=torch.long)

    with torch.inference_mode():
        full_logits = model.forward(tokens, kv_cache=None)
        assert isinstance(full_logits, torch.Tensor)

        cache = LoopKVCache(cfg, rollback_slack=0)
        step_logits = []
        for t in range(tokens.shape[1]):
            out = model.forward(tokens[:, t : t + 1], kv_cache=cache)
            assert isinstance(out, torch.Tensor)
            step_logits.append(out)
        inc_logits = torch.cat(step_logits, dim=1)

    max_diff = float((full_logits - inc_logits).abs().max().item())
    assert max_diff < 1e-4, f"mode={kv_mode} prefill vs decode max_diff={max_diff}"


def test_kv_memory_footprint_separate_vs_hybrid_vs_shared() -> None:
    """Hybrid window bounds extra KV at O(W); cross_loop_share achieves 0 extra KV bytes."""
    seed_everything(7)
    seq_len = 64
    window = 8
    tokens = torch.randint(0, 64, (1, seq_len), dtype=torch.long)

    bytes_by_mode: dict[str, dict[str, int]] = {}
    for mode in ("separate", "hybrid_window", "cross_loop_share"):
        cfg = LoopTransformerConfig(
            vocab_size=64,
            hidden_dim=32,
            num_open_layers=2,
            num_loop_layers=3,
            num_close_layers=2,
            num_loops=2,
            num_heads=4,
            num_kv_heads=2,
            kv_cache_mode=mode,  # type: ignore[arg-type]
            loop_sliding_window=window,
        )
        model = LoopTransformerCausalLM(cfg).eval()
        cache = LoopKVCache(cfg, rollback_slack=0)
        with torch.inference_mode():
            model.forward(tokens, kv_cache=cache)
        bytes_by_mode[mode] = cache.breakdown_bytes()

    assert bytes_by_mode["cross_loop_share"]["loop_extra_bytes"] == 0
    # hybrid_window stores exactly window tokens per extra loop layer (W / S = 8 / 64 = 1/8 of separate)
    sep_extra = bytes_by_mode["separate"]["loop_extra_bytes"]
    hyb_extra = bytes_by_mode["hybrid_window"]["loop_extra_bytes"]
    assert sep_extra > 0
    assert hyb_extra == sep_extra * window // seq_len
    assert (
        bytes_by_mode["cross_loop_share"]["total_bytes"]
        < bytes_by_mode["hybrid_window"]["total_bytes"]
        < bytes_by_mode["separate"]["total_bytes"]
    )


def test_progressive_gates_stabilize_multi_loop_activation_norms() -> None:
    """Progressive residual gates dampen activation norm growth vs naive ungated looping."""
    seed_everything(23)
    base_kwargs = dict(
        vocab_size=64,
        hidden_dim=64,
        num_open_layers=2,
        num_loop_layers=4,
        num_close_layers=2,
        num_loops=4,
        num_heads=4,
        num_kv_heads=2,
        kv_cache_mode="hybrid_window",
        loop_sliding_window=8,
    )
    ungated = LoopTransformerCausalLM(
        LoopTransformerConfig(**base_kwargs, use_progressive_gates=False)
    ).eval()
    gated = LoopTransformerCausalLM(
        LoopTransformerConfig(**base_kwargs, use_progressive_gates=True)
    ).eval()
    # Amplify loop weights slightly to stress multi-pass residual drift
    with torch.no_grad():
        for blk_u, blk_g in zip(ungated.loop_layers, gated.loop_layers, strict=True):
            for p_u, p_g in zip(blk_u.parameters(), blk_g.parameters(), strict=True):
                p_u.mul_(3.0)
                p_g.copy_(p_u)
        for p_u, p_g in zip(
            ungated.open_layers.parameters(), gated.open_layers.parameters(), strict=True
        ):
            p_g.copy_(p_u)
        gated.embed_tokens.weight.copy_(ungated.embed_tokens.weight)

    tokens = torch.randint(0, 64, (2, 16), dtype=torch.long)
    with torch.inference_mode():
        _, norms_u = ungated.forward(tokens, return_iteration_norms=True)
        _, norms_g = gated.forward(tokens, return_iteration_norms=True)

    assert len(norms_u) == 4 and len(norms_g) == 4
    growth_u = norms_u[-1] / norms_u[0]
    growth_g = norms_g[-1] / norms_g[0]
    assert growth_g < growth_u


@pytest.mark.parametrize("kv_mode", ["separate", "cross_loop_share", "hybrid_window"])
@pytest.mark.parametrize("draft_mode", ["one_loop_full", "post_loop1_exit"])
def test_loop_self_speculative_greedy_exact_match_all_modes(kv_mode: str, draft_mode: str) -> None:
    """1-loop draft -> R-loop verify must match vanilla R-loop decoding bit-for-bit."""
    seed_everything(42)
    cfg = LoopTransformerConfig(
        vocab_size=48,
        hidden_dim=48,
        num_open_layers=2,
        num_loop_layers=3,
        num_close_layers=2,
        num_loops=2,
        num_heads=4,
        num_kv_heads=2,
        kv_cache_mode=kv_mode,  # type: ignore[arg-type]
        loop_sliding_window=6,
        use_progressive_gates=True,
    )
    model = LoopTransformerCausalLM(cfg).eval()
    decoder = LoopSelfSpeculativeDecoder(model, draft_mode=draft_mode)  # type: ignore[arg-type]
    prompt = torch.randint(0, cfg.vocab_size, (1, 10), dtype=torch.long)

    van = decoder.generate_vanilla(prompt, max_new_tokens=14, temperature=0.0)
    spec = decoder.generate_speculative(
        prompt,
        max_new_tokens=14,
        config=SpeculativeDecodeConfig(
            gamma=4, temperature=0.0, adaptive_gamma=True, min_gamma=1, max_gamma=6
        ),
    )
    assert torch.equal(van.generated_ids, spec.generated_ids), (
        f"Mismatch for kv_mode={kv_mode}, draft_mode={draft_mode}"
    )
    assert spec.stats.generated_tokens == 14
    assert spec.stats.verification_rounds >= 1


def test_loop_self_distillation_lifts_acceptance_and_preserves_greedy_identity() -> None:
    """Brief 1-loop self-distillation raises acceptance rate while preserving 100% greedy match."""
    seed_everything(99)
    cfg = LoopTransformerConfig(
        vocab_size=32,
        hidden_dim=48,
        num_open_layers=2,
        num_loop_layers=3,
        num_close_layers=2,
        num_loops=2,
        num_heads=4,
        num_kv_heads=2,
        kv_cache_mode="hybrid_window",
        loop_sliding_window=8,
        use_progressive_gates=True,
    )
    model = LoopTransformerCausalLM(cfg)
    # Structured periodic sequences so 1-loop quickly aligns with 2-loop
    pattern = torch.arange(24, dtype=torch.long) % 16
    batch = torch.stack([(pattern + i) % 16 for i in range(8)], dim=0)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3)

    for _ in range(30):
        opt.zero_grad()
        loss, _ = model.compute_loop_distillation_loss(batch)
        loss.backward()
        opt.step()

    model.eval()
    decoder = LoopSelfSpeculativeDecoder(model, draft_mode="one_loop_full")
    prompt = batch[0:1, :8]
    van = decoder.generate_vanilla(prompt, max_new_tokens=12, temperature=0.0)
    spec = decoder.generate_speculative(
        prompt,
        max_new_tokens=12,
        config=SpeculativeDecodeConfig(gamma=4, temperature=0.0),
    )
    assert torch.equal(van.generated_ids, spec.generated_ids)
    assert spec.stats.acceptance_rate >= 0.50


def test_glm54_analytical_scale_profile_1m_context() -> None:
    rows = analyze_glm54_scale_profile()
    assert len(rows) == 4
    row_1m = rows[-1]
    assert row_1m["context_length"] == 1_048_576
    assert pytest.approx(row_1m["separate_overhead_vs_78l_pct"], abs=0.05) == (28 / 78) * 100.0
    assert row_1m["hybrid_overhead_vs_78l_pct"] < 0.20
    assert row_1m["hybrid_savings_vs_separate_pct"] > 26.0


def test_loop_transformer_accelerator_parity() -> None:
    """CPU and available accelerator (CUDA / MPS) agree tightly on hybrid-window forward."""
    device = resolve_device("auto")
    if device.type == "cpu":
        pytest.skip("No GPU accelerator available on this host")
    seed_everything(13)
    cfg = LoopTransformerConfig(
        vocab_size=32,
        hidden_dim=48,
        num_open_layers=2,
        num_loop_layers=2,
        num_close_layers=2,
        num_loops=2,
        num_heads=4,
        num_kv_heads=2,
        kv_cache_mode="hybrid_window",
        loop_sliding_window=6,
    )
    model_cpu = LoopTransformerCausalLM(cfg).eval()
    model_acc = LoopTransformerCausalLM(cfg).eval()
    model_acc.load_state_dict(model_cpu.state_dict())
    model_acc = model_acc.to(device)

    tokens = torch.randint(0, cfg.vocab_size, (1, 16), dtype=torch.long)
    with torch.inference_mode():
        out_cpu = model_cpu.forward(tokens)
        out_acc = model_acc.forward(tokens.to(device)).cpu()
    assert isinstance(out_cpu, torch.Tensor) and isinstance(out_acc, torch.Tensor)
    assert float((out_cpu - out_acc).abs().max().item()) < 5e-4
