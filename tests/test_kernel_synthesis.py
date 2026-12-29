"""TDD test suite for Sprint 5 Day 1: AI-driven HW/SW co-design kernel synthesis & verification.

Covers:
  1. Hardware profiles, schedule IR validation, and analytical HBM/Split-KV roofline model.
  2. Fused tiled online-softmax SDPA forward + FlashAttention-2 recomputation backward (dQ, dK, dV).
  3. Zero-materialization bit-packed Sink-KIVI decode attention (2/4/8-bit, packed/unpacked,
     algebraic dot-FMA fusion, Split-KV, DivMerge token weights, streaming append, dQ backward).
  4. Schedule-specialized Triton @triton.jit kernel synthesis and negative AST safety linting.
  5. Differential equivalence verification (including injected-bug & cross-kernel argmax probes).
  6. Arbor verifier-gated UCB1 optimization-tree search.
  7. CPU vs MPS forward and backward numerical parity.
"""

from __future__ import annotations

import pytest
import torch

from antares_lab.generative.kv_quant import (
    AsymmetricKVQuantizer,
    KVQuantConfig,
    QuantizedKVCache,
    decode_attention_with_kv_cache,
)
from antares_lab.kernels import (
    HARDWARE_PROFILES,
    ArborKernelSearchOptimizer,
    EquivalenceTolerances,
    FusedAttentionSchedule,
    KernelBackendRegistry,
    KernelEquivalenceVerifier,
    build_default_kernel_registry,
    compare_tensor_equivalence,
    estimate_fused_attention_roofline,
    fused_online_sdpa,
    fused_sink_kivi_decode_attention,
    get_hardware_profile,
    lint_triton_kernel_source,
    synthesize_triton_sink_kivi_kernel,
)

# ---------------------------------------------------------------------------
# 1. Hardware Profiles, Schedule IR & Roofline Model
# ---------------------------------------------------------------------------


def test_hardware_profiles_and_schedule_validation() -> None:
    h100 = get_hardware_profile("h100_sxm")
    b200 = get_hardware_profile("b200_sxm")
    assert b200.hbm_bandwidth_gb_s > h100.hbm_bandwidth_gb_s
    assert "a100_sxm" in HARDWARE_PROFILES

    with pytest.raises(ValueError, match="Unknown hardware profile"):
        get_hardware_profile("nonexistent_chip")

    with pytest.raises(ValueError, match="power of two"):
        FusedAttentionSchedule(block_n=48)

    sched = FusedAttentionSchedule(block_m=16, block_n=64, block_d=64, num_warps=4, num_stages=2)
    assert sched.validate_for_workload(head_dim=64, hardware=h100) == []

    # block_d < head_dim must be flagged.
    issues_d = sched.validate_for_workload(head_dim=128, hardware=h100)
    assert any("block_d" in msg for msg in issues_d)

    # Oversized tile/stages must trigger SRAM limit check on smaller SRAM profile.
    huge = FusedAttentionSchedule(block_m=64, block_n=256, block_d=128, num_warps=8, num_stages=4)
    issues_smem = huge.validate_for_workload(
        head_dim=128, hardware=get_hardware_profile("a100_sxm")
    )
    assert any("shared memory" in msg for msg in issues_smem)


def test_roofline_models_hbm_savings_and_split_kv_parallelism() -> None:
    sched_single = FusedAttentionSchedule(
        block_m=16, block_n=64, block_d=64, num_warps=4, num_stages=2, split_kv=1, fuse_dequant=True
    )
    sched_split = sched_single.with_updates(split_kv=8, use_dot_fma_fusion=True)

    r4_single = estimate_fused_attention_roofline(
        sched_single,
        batch_size=2,
        num_q_heads=32,
        num_kv_heads=4,
        q_len=1,
        seq_len=4096,
        head_dim=64,
        bits=4,
        hardware="h100_sxm",
    )
    r4_split = estimate_fused_attention_roofline(
        sched_split,
        batch_size=2,
        num_q_heads=32,
        num_kv_heads=4,
        q_len=1,
        seq_len=4096,
        head_dim=64,
        bits=4,
        hardware="h100_sxm",
    )
    r2_split = estimate_fused_attention_roofline(
        sched_split,
        batch_size=2,
        num_q_heads=32,
        num_kv_heads=4,
        q_len=1,
        seq_len=4096,
        head_dim=64,
        bits=2,
        hardware="h100_sxm",
    )

    assert r4_single.regime == "memory_bound"
    # Fused 4-bit avoids writing & re-reading FP16 KV: >4x HBM traffic cut vs unfused materialize.
    assert r4_single.hbm_traffic_reduction > 4.0
    assert r2_split.hbm_traffic_reduction > r4_split.hbm_traffic_reduction > 4.0
    # Split-KV=8 fills 64 CTAs instead of 8 on 132-SM H100 -> substantially faster estimated latency.
    assert r4_split.active_ctas == 8 * r4_single.active_ctas
    assert r4_split.sm_wave_efficiency > r4_single.sm_wave_efficiency
    assert r4_split.estimated_latency_us < r4_single.estimated_latency_us
    assert r4_split.estimated_speedup_vs_unfused > r4_single.estimated_speedup_vs_unfused > 1.0


# ---------------------------------------------------------------------------
# 2. Fused Online SDPA Forward & FlashAttention-2 Recomputation Backward
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split_kv", [1, 2, 4, 8])
def test_fused_online_sdpa_forward_and_backward_equivalence(split_kv: int) -> None:
    sched = FusedAttentionSchedule(
        block_m=16, block_n=32, block_d=64, num_warps=4, num_stages=2, split_kv=split_kv
    )
    verifier = KernelEquivalenceVerifier(seed=101, device="cpu")
    report = verifier.verify_fused_sdpa(sched, dtype=torch.float32, check_gradients=True)

    assert report.passed, f"Failed cases: {[c for c in report.cases if not c.passed]}"
    assert report.num_cases == report.num_passed == 4
    assert report.worst_max_abs_err < 1e-4
    assert report.worst_rel_l2_err < 1e-4
    assert report.min_cosine_sim > 0.999999
    for case in report.cases:
        assert case.grad_checked
        assert case.grad_max_abs_err is not None
        assert case.grad_rel_l2_err is not None
        if case.name == "extreme_logit_spike_overflow_guard":
            # Logits reach ~150 and |k| ~ 12; float32 ULP at 150 (~1.5e-5) x |k| bounds cross-arch diff.
            assert case.max_abs_err < 1e-4
            assert case.grad_max_abs_err < 1e-3
            assert case.grad_rel_l2_err < 1e-4
        else:
            assert case.max_abs_err < 1e-5
            assert case.grad_max_abs_err < 2e-5
            assert case.grad_rel_l2_err < 2e-5


def test_fused_online_sdpa_split_kv_matches_single_pass_lse() -> None:
    gen = torch.Generator().manual_seed(7)
    q = torch.randn((2, 8, 5, 32), generator=gen)
    k = torch.randn((2, 2, 113, 32), generator=gen)
    v = torch.randn((2, 2, 113, 32), generator=gen)
    w = torch.rand((2, 113), generator=gen) * 8.0 + 1.0

    s1 = FusedAttentionSchedule(block_m=16, block_n=32, block_d=32, split_kv=1)
    s8 = FusedAttentionSchedule(block_m=16, block_n=32, block_d=32, split_kv=8)

    out1, lse1 = fused_online_sdpa(q, k, v, causal=True, token_weights=w, schedule=s1)
    out8, lse8 = fused_online_sdpa(q, k, v, causal=True, token_weights=w, schedule=s8)

    assert (out1 - out8).abs().max().item() < 1e-5
    assert (lse1 - lse8).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 3. Zero-Materialization Sink-KIVI Decode Attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split_kv", [1, 4])
@pytest.mark.parametrize("use_dot_fma_fusion", [False, True])
def test_fused_sink_kivi_decode_equivalence_and_gradients(
    split_kv: int, use_dot_fma_fusion: bool
) -> None:
    sched = FusedAttentionSchedule(
        block_m=16,
        block_n=32,
        block_d=64,
        split_kv=split_kv,
        use_dot_fma_fusion=use_dot_fma_fusion,
    )
    verifier = KernelEquivalenceVerifier(seed=202, device="cpu")
    report = verifier.verify_fused_sink_kivi(
        sched,
        bits_list=(8, 4, 2),
        dtype=torch.float32,
        check_gradients=True,
    )

    assert report.passed, f"Failed cases: {[c for c in report.cases if not c.passed]}"
    assert report.num_cases == 15  # 3 bitwidths x 5 adversarial scenarios
    assert report.worst_max_abs_err < 1e-5
    assert report.min_cosine_sim > 0.999999
    assert report.min_argmax_match_rate == 1.0


def test_fused_sink_kivi_never_calls_materialize_and_reduces_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gen = torch.Generator().manual_seed(303)
    q = torch.randn((2, 8, 1, 64), generator=gen)
    k = torch.randn((2, 2, 512, 64), generator=gen).to(torch.float16)
    v = torch.randn((2, 2, 512, 64), generator=gen).to(torch.float16)
    weights = torch.rand((2, 512), generator=gen) * 5.0 + 1.0

    quantizer = AsymmetricKVQuantizer(
        KVQuantConfig(bits=4, group_size=32, num_sink_tokens=4, recent_window=32, pack_bits=True)
    )
    cache = QuantizedKVCache(quantizer)
    cache.prefill(k, v)

    # Capture reference BEFORE forbidding materialize().
    ref_out, _ = decode_attention_with_kv_cache(q, cache, token_weights=weights)

    def _forbid_materialize(*args: object, **kwargs: object) -> None:
        raise AssertionError("Fused kernel must never call cache.materialize()!")

    monkeypatch.setattr(QuantizedKVCache, "materialize", _forbid_materialize)

    sched = FusedAttentionSchedule(
        block_m=16, block_n=32, block_d=64, split_kv=4, use_dot_fma_fusion=True
    )
    fused_out, lse, telemetry = fused_sink_kivi_decode_attention(
        q, cache, token_weights=weights, schedule=sched, return_telemetry=True
    )

    assert (ref_out - fused_out).abs().max().item() < 1e-5
    assert torch.isfinite(lse).all().item()
    assert telemetry.backend == "pytorch_split_kv"
    assert telemetry.seq_len == 512
    assert telemetry.sink_tokens == 4
    assert telemetry.recent_tokens == 32
    assert telemetry.mid_tokens == 476
    # Tile scratchpad for block_n=32 must be far smaller than materializing all 512 tokens.
    assert telemetry.scratch_memory_reduction > 8.0


def test_fused_sink_kivi_accepts_quantized_kv_block_and_unpacked_mode() -> None:
    gen = torch.Generator().manual_seed(404)
    q = torch.randn((1, 4, 2, 32), generator=gen)
    k = torch.randn((1, 2, 105, 32), generator=gen).to(torch.float16)
    v = torch.randn((1, 2, 105, 32), generator=gen).to(torch.float16)

    for pack_bits in (True, False):
        quantizer = AsymmetricKVQuantizer(
            KVQuantConfig(
                bits=2, group_size=32, num_sink_tokens=4, recent_window=16, pack_bits=pack_bits
            )
        )
        block = quantizer.quantize(k, v)
        ref_out, _ = decode_attention_with_kv_cache(q, block)
        sched = FusedAttentionSchedule(block_n=32, block_d=32, split_kv=2, use_dot_fma_fusion=True)
        cand_out, _ = fused_sink_kivi_decode_attention(q, block, schedule=sched)
        assert (ref_out - cand_out).abs().max().item() < 1e-5


def test_fused_sink_kivi_fp16_equivalence() -> None:
    sched = FusedAttentionSchedule(
        block_m=16, block_n=64, block_d=64, split_kv=2, use_dot_fma_fusion=True
    )
    verifier = KernelEquivalenceVerifier(seed=505, device="cpu")
    report = verifier.verify_fused_sink_kivi(
        sched,
        bits_list=(4, 2),
        dtype=torch.float16,
        check_gradients=False,
    )
    assert report.passed, f"FP16 failures: {[c for c in report.cases if not c.passed]}"
    assert report.min_cosine_sim > 0.9999


# ---------------------------------------------------------------------------
# 4. Triton Kernel Synthesizer, Static Safety Linter & Backend Registry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("split_kv", [1, 4])
@pytest.mark.parametrize("dot_fma", [False, True])
def test_synthesize_triton_sink_kivi_passes_static_lint(
    bits: int, split_kv: int, dot_fma: bool
) -> None:
    sched = FusedAttentionSchedule(
        block_m=16,
        block_n=64,
        block_d=64,
        num_warps=4,
        num_stages=2,
        split_kv=split_kv,
        use_dot_fma_fusion=dot_fma,
    )
    artifact = synthesize_triton_sink_kivi_kernel(
        sched,
        bits=bits,
        head_dim=64,
        group_size=32,
        hardware="h100_sxm",  # type: ignore[arg-type]
    )
    rep = artifact.lint_report
    assert rep.passed, f"Lint errors: {rep.errors}"
    assert rep.unmasked_loads == 0
    assert rep.masked_loads >= 7
    if split_kv > 1:
        assert "_fused_sink_kivi_split_reduce_kernel" in rep.jit_functions
        assert len(rep.jit_functions) == 2
    else:
        assert rep.jit_functions == ("_fused_sink_kivi_decode_kernel",)
    assert "KERNEL_META" in artifact.source


def test_triton_linter_catches_unsafe_or_illegal_kernels() -> None:
    sched = FusedAttentionSchedule(block_n=64, block_d=64, split_kv=1)

    # 1. Unmasked tl.load (OOB memory hazard).
    unmasked_src = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef bad_k(ptr):\n    x = tl.load(ptr)\n    return x\n"
    )
    r_unmasked = lint_triton_kernel_source(unmasked_src, schedule=sched, head_dim=64)
    assert not r_unmasked.passed
    assert r_unmasked.unmasked_loads == 1
    assert any("unmasked" in e for e in r_unmasked.errors)

    # 2. Forbidden host call (`torch.*` and `.item()`) + unbounded `while` loop.
    host_src = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef bad_host(ptr):\n"
        "    while True:\n"
        "        y = torch.zeros(1).item()\n"
        "        break\n"
    )
    r_host = lint_triton_kernel_source(host_src, schedule=sched, head_dim=64)
    assert not r_host.passed
    assert any("while" in e for e in r_host.errors)
    assert any("torch." in e for e in r_host.errors)
    assert any(".item()" in e for e in r_host.errors)

    # 3. Syntax error.
    r_syntax = lint_triton_kernel_source("def broken(:\n", schedule=sched, head_dim=64)
    assert not r_syntax.passed
    assert any("SyntaxError" in e for e in r_syntax.errors)

    # 4. Missing split-reduce kernel when split_kv > 1.
    sched_split = sched.with_updates(split_kv=4)
    single_fn_src = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef only_one(ptr, m):\n    return tl.load(ptr, mask=m)\n"
    )
    r_missing = lint_triton_kernel_source(single_fn_src, schedule=sched_split, head_dim=64)
    assert not r_missing.passed
    assert any("Split-KV reduction" in e for e in r_missing.errors)


def test_kernel_backend_registry() -> None:
    reg = build_default_kernel_registry()
    assert reg.has("pytorch_tiled_sdpa")
    assert reg.has("pytorch_sink_kivi")
    assert reg.get("pytorch_sink_kivi") is fused_sink_kivi_decode_attention

    custom = KernelBackendRegistry()
    custom.register("my_custom", lambda x: x)
    assert custom.available() == ("my_custom",)
    with pytest.raises(KeyError, match="Unknown kernel backend"):
        custom.get("does_not_exist")


# ---------------------------------------------------------------------------
# 5. Negative Bug-Catching Tests for Differential Equivalence Verifier
# ---------------------------------------------------------------------------


def test_verifier_catches_injected_numerical_nan_weight_and_gradient_bugs() -> None:
    verifier = KernelEquivalenceVerifier(seed=606, device="cpu")
    sched = FusedAttentionSchedule(block_n=32, block_d=64, split_kv=2)

    # Bug A: Candidate drops DivMerge token_weights silently.
    def _buggy_drop_weights(
        q: torch.Tensor,
        cache: QuantizedKVCache,
        *,
        token_weights: torch.Tensor | None = None,
        schedule: FusedAttentionSchedule | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del token_weights
        return fused_sink_kivi_decode_attention(q, cache, token_weights=None, schedule=schedule)  # type: ignore[return-value]

    rep_drop = verifier.verify_fused_sink_kivi(
        sched, candidate_fn=_buggy_drop_weights, bits_list=(4,), check_gradients=False
    )
    assert not rep_drop.passed
    assert rep_drop.num_passed < rep_drop.num_cases

    # Bug B: Candidate injects NaN.
    def _buggy_nan(
        q: torch.Tensor,
        cache: QuantizedKVCache,
        *,
        token_weights: torch.Tensor | None = None,
        schedule: FusedAttentionSchedule | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, lse = fused_sink_kivi_decode_attention(
            q, cache, token_weights=token_weights, schedule=schedule
        )  # type: ignore[misc]
        bad = out.clone()
        bad.reshape(-1)[0] = float("nan")
        return bad, lse

    rep_nan = verifier.verify_fused_sink_kivi(
        sched, candidate_fn=_buggy_nan, bits_list=(4,), check_gradients=False
    )
    assert not rep_nan.passed
    assert any(not c.nan_inf_free for c in rep_nan.cases)

    # Bug C: Cross-kernel Top-1 argmax divergence ("The Integer Alibi") even under small L2.
    ref_vec = torch.tensor([[[[1.000, 0.999, 0.100, 0.050]]]])
    cand_vec = torch.tensor([[[[0.999, 1.001, 0.100, 0.050]]]])
    case_div = compare_tensor_equivalence(
        ref_vec,
        cand_vec,
        name="integer_alibi_probe",
        tolerances=EquivalenceTolerances(
            max_abs_err=1e-2, rel_l2_err=1e-2, min_cosine_sim=0.999, require_argmax_match=True
        ),
    )
    assert not case_div.passed
    assert case_div.argmax_match_rate == 0.0
    assert case_div.failure_reason is not None and "argmax" in case_div.failure_reason

    # Bug D: Corrupted backward gradient (dQ off by 0.5x).
    ref_x = torch.randn((1, 2, 1, 8))
    case_grad = compare_tensor_equivalence(
        ref_x,
        ref_x.clone(),
        name="broken_grad_probe",
        tolerances=EquivalenceTolerances.for_dtype(torch.float32),
        grad_ref=(ref_x,),
        grad_cand=(ref_x * 0.5,),
    )
    assert not case_grad.passed
    assert case_grad.grad_checked
    assert case_grad.failure_reason is not None and "grad" in case_grad.failure_reason


# ---------------------------------------------------------------------------
# 6. Arbor Verifier-Gated UCB1 Tree Search
# ---------------------------------------------------------------------------


def test_arbor_verifier_gated_search_discovers_faster_verified_schedule() -> None:
    optimizer = ArborKernelSearchOptimizer(hardware="h100_sxm", device="cpu", seed=77)
    root = FusedAttentionSchedule(
        block_m=16, block_n=64, block_d=64, num_warps=4, num_stages=2, split_kv=1
    )
    result = optimizer.search(
        batch_size=2,
        num_q_heads=32,
        num_kv_heads=4,
        q_len=1,
        seq_len=4096,
        head_dim=64,
        bits=4,
        group_size=32,
        budget=10,
        measure_local=True,
        seed_schedule=root,
    )

    assert result.nodes_evaluated == 10
    assert result.nodes_verified >= 1
    assert result.best_lint_report.passed
    assert result.best_equivalence_report.passed
    assert result.best_reward >= result.history[0].reward
    # On small B*H_kv=8 with H100 132 SMs, search should discover split_kv > 1 improvement.
    assert result.best_roofline.estimated_speedup_vs_unfused > 1.0
    assert all(
        (n.reward == 0.0 and not (n.lint_passed and n.equivalence_passed))
        or (n.reward > 0.0 and n.lint_passed and n.equivalence_passed)
        for n in result.history
    )


def test_arbor_search_prunes_illegal_sram_mutations_with_zero_reward() -> None:
    # Tight SRAM profile (`cpu_ref` = 64 KB) ensures large block_n + num_stages mutations fail lint.
    optimizer = ArborKernelSearchOptimizer(hardware="cpu_ref", device="cpu", seed=123)
    root = FusedAttentionSchedule(
        block_m=16, block_n=32, block_d=64, num_warps=4, num_stages=2, split_kv=1
    )
    result = optimizer.search(
        batch_size=1,
        num_q_heads=8,
        num_kv_heads=2,
        q_len=1,
        seq_len=1024,
        head_dim=64,
        bits=4,
        budget=12,
        seed_schedule=root,
    )
    assert result.best_lint_report.passed
    assert result.best_equivalence_report.passed
    # Any rejected node must receive strictly 0.0 reward (zero reward hacking).
    for node in result.history:
        if not node.lint_passed or not node.equivalence_passed:
            assert node.reward == 0.0
            assert node.rejection_reason is not None


# ---------------------------------------------------------------------------
# 7. CPU vs MPS Cross-Device Parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device unavailable")
def test_cpu_vs_mps_forward_and_backward_parity() -> None:
    gen = torch.Generator(device="cpu").manual_seed(808)
    q_cpu = torch.randn((2, 8, 5, 32), generator=gen, requires_grad=True)
    k_cpu = torch.randn((2, 2, 137, 32), generator=gen, requires_grad=True)
    v_cpu = torch.randn((2, 2, 137, 32), generator=gen, requires_grad=True)
    w_cpu = torch.rand((2, 137), generator=gen) * 6.0 + 1.0
    go_cpu = torch.randn((2, 8, 5, 32), generator=gen)

    sched = FusedAttentionSchedule(
        block_m=16, block_n=32, block_d=32, split_kv=4, use_dot_fma_fusion=True
    )

    # 1) Fused online SDPA CPU vs MPS (forward + dQ, dK, dV).
    out_cpu, lse_cpu = fused_online_sdpa(
        q_cpu, k_cpu, v_cpu, causal=True, token_weights=w_cpu, schedule=sched
    )
    dq_c, dk_c, dv_c = torch.autograd.grad(out_cpu, (q_cpu, k_cpu, v_cpu), grad_outputs=go_cpu)

    mps = torch.device("mps")
    q_m = q_cpu.detach().to(mps).requires_grad_(True)
    k_m = k_cpu.detach().to(mps).requires_grad_(True)
    v_m = v_cpu.detach().to(mps).requires_grad_(True)
    w_m = w_cpu.to(mps)
    go_m = go_cpu.to(mps)

    out_m, lse_m = fused_online_sdpa(q_m, k_m, v_m, causal=True, token_weights=w_m, schedule=sched)
    dq_m, dk_m, dv_m = torch.autograd.grad(out_m, (q_m, k_m, v_m), grad_outputs=go_m)

    assert (out_cpu.detach() - out_m.detach().cpu()).abs().max().item() < 1e-4
    assert (lse_cpu.detach() - lse_m.detach().cpu()).abs().max().item() < 1e-4
    assert (dq_c - dq_m.cpu()).abs().max().item() < 1e-4
    assert (dk_c - dk_m.cpu()).abs().max().item() < 1e-4
    assert (dv_c - dv_m.cpu()).abs().max().item() < 1e-4

    # 2) Fused Sink-KIVI 4-bit & 2-bit decode CPU vs MPS (forward + dQ).
    for bits in (4, 2):
        cfg = KVQuantConfig(bits=bits, group_size=32, num_sink_tokens=4, recent_window=16)  # type: ignore[arg-type]
        cache_cpu = QuantizedKVCache(AsymmetricKVQuantizer(cfg))
        cache_cpu.prefill(k_cpu.detach().to(torch.float16), v_cpu.detach().to(torch.float16))
        cache_mps = QuantizedKVCache(AsymmetricKVQuantizer(cfg))
        cache_mps.prefill(
            k_cpu.detach().to(device=mps, dtype=torch.float16),
            v_cpu.detach().to(device=mps, dtype=torch.float16),
        )

        qd_c = q_cpu.detach()[:, :, :1, :].clone().requires_grad_(True)
        qd_m = q_cpu.detach()[:, :, :1, :].to(mps).requires_grad_(True)
        god = go_cpu[:, :, :1, :]

        o_c, _ = fused_sink_kivi_decode_attention(
            qd_c, cache_cpu, token_weights=w_cpu, schedule=sched
        )
        o_m, _ = fused_sink_kivi_decode_attention(
            qd_m, cache_mps, token_weights=w_m, schedule=sched
        )
        (g_c,) = torch.autograd.grad(o_c, (qd_c,), grad_outputs=god)
        (g_m,) = torch.autograd.grad(o_m, (qd_m,), grad_outputs=god.to(mps))

        assert (o_c.detach() - o_m.detach().cpu()).abs().max().item() < 1e-4
        assert (g_c - g_m.cpu()).abs().max().item() < 1e-4
