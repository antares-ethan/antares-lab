"""Comprehensive unit, numerical parity, and smoke tests for sink-aware KV-cache quantization."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from antares_lab.core import is_mps_available, seed_everything
from antares_lab.generative.kv_quant import (
    KV_QUANT_PRESETS,
    AsymmetricKVQuantizer,
    KVQuantConfig,
    QuantizedKVCache,
    build_kv_quantizer,
    decode_attention_with_kv_cache,
    evaluate_attention_fidelity,
    fp16_baseline,
    generate_realistic_kv_workload,
    kivi_int2,
    kivi_int4,
    load_kv_quant_config,
    naive_token_int2,
    naive_token_int4,
    pack_uint_tensor,
    run_kv_quant_benchmark,
    sink_kivi_int2,
    sink_kivi_int4,
    unpack_uint_tensor,
)
from antares_lab.generative.vision_token_pruning import (
    DivMergePruner,
    TokenBudget,
    generate_structured_visual_scene,
)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("last_dim", [0, 1, 2, 3, 4, 5, 7, 13, 63, 64, 65, 100])
def test_bit_packing_round_trip_exactness(bits: int, last_dim: int) -> None:
    """Bit-packing & unpacking must be bit-exact for 2/4/8-bit across all trailing lengths."""
    seed_everything(100 + bits * 17 + last_dim)
    max_val = (1 << bits) - 1
    shape = (2, 3, last_dim)
    raw = torch.randint(0, max_val + 1, shape, dtype=torch.uint8)
    if last_dim >= 2:
        # Force explicit boundary values (0 and max_val)
        raw[..., 0] = 0
        raw[..., -1] = max_val

    packed = pack_uint_tensor(raw, bits)  # type: ignore[arg-type]
    assert packed.dtype == torch.uint8
    vals_per_byte = 8 // bits
    expected_packed_last = 0 if last_dim == 0 else math.ceil(last_dim / vals_per_byte)
    assert packed.shape == (2, 3, expected_packed_last)

    unpacked = unpack_uint_tensor(packed, bits, last_dim)  # type: ignore[arg-type]
    assert unpacked.dtype == torch.uint8
    assert unpacked.shape == shape
    assert torch.equal(raw, unpacked)


def test_config_and_packing_validation_errors() -> None:
    with pytest.raises(ValueError, match="bits"):
        KVQuantConfig(bits=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="group_size"):
        KVQuantConfig(group_size=0)
    with pytest.raises(ValueError, match="num_sink_tokens"):
        KVQuantConfig(num_sink_tokens=-1)
    with pytest.raises(ValueError, match="recent_window"):
        KVQuantConfig(recent_window=-2)
    with pytest.raises(ValueError, match="key_quant_axis"):
        KVQuantConfig(key_quant_axis="head")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="value_quant_axis"):
        KVQuantConfig(value_quant_axis="batch")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown KV quantizer preset"):
        build_kv_quantizer("does_not_exist")
    with pytest.raises(ValueError, match="bits"):
        pack_uint_tensor(torch.zeros((4,), dtype=torch.uint8), 3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="orig_last_dim"):
        unpack_uint_tensor(torch.zeros((4,), dtype=torch.uint8), 4, -1)


@pytest.mark.parametrize("preset_fn", [sink_kivi_int4, sink_kivi_int2])
def test_sink_and_recent_window_fp16_exact_identity(preset_fn: object) -> None:
    """Prefix sink tokens and trailing recent tokens must be preserved bit-exact in FP16."""
    seed_everything(7)
    num_sink, recent_win = 4, 16
    qzr: AsymmetricKVQuantizer = preset_fn(  # type: ignore[operator]
        group_size=32, num_sink_tokens=num_sink, recent_window=recent_win
    )
    k = torch.randn((2, 4, 97, 64), dtype=torch.float16)
    v = torch.randn((2, 4, 97, 64), dtype=torch.float16)

    block = qzr.quantize(k, v)
    assert block.num_sink_tokens == num_sink
    assert block.num_recent_tokens == recent_win
    assert block.num_mid_tokens == 97 - num_sink - recent_win
    assert block.total_tokens == 97
    assert block.sink_k.dtype == torch.float16
    assert block.recent_k.dtype == torch.float16

    dk, dv = qzr.dequantize(block)
    assert dk.shape == k.shape
    assert dv.shape == v.shape
    assert dk.dtype == torch.float16
    assert torch.equal(dk[:, :, :num_sink, :], k[:, :, :num_sink, :])
    assert torch.equal(dv[:, :, :num_sink, :], v[:, :, :num_sink, :])
    assert torch.equal(dk[:, :, -recent_win:, :], k[:, :, -recent_win:, :])
    assert torch.equal(dv[:, :, -recent_win:, :], v[:, :, -recent_win:, :])


def test_memory_accounting_and_edge_cases() -> None:
    """Exact byte accounting for payload + FP16 metadata, short sequences, and constant groups."""
    seed_everything(13)
    k = torch.randn((1, 4, 256, 64), dtype=torch.float16)
    v = torch.randn((1, 4, 256, 64), dtype=torch.float16)

    base_blk = fp16_baseline().quantize(k, v)
    assert base_blk.memory_bytes() == base_blk.fp16_baseline_bytes()
    assert math.isclose(base_blk.compression_ratio(), 1.0, rel_tol=1e-6)
    assert math.isclose(base_blk.effective_bits_per_elem(), 16.0, rel_tol=1e-6)

    packed_blk = sink_kivi_int2(group_size=32, pack_bits=True).quantize(k, v)
    unpacked_blk = sink_kivi_int2(group_size=32, pack_bits=False).quantize(k, v)
    assert packed_blk.memory_bytes() < unpacked_blk.memory_bytes()
    assert packed_blk.compression_ratio() > 3.0
    assert math.isclose(
        packed_blk.compression_ratio(),
        16.0 / packed_blk.effective_bits_per_elem(),
        rel_tol=1e-6,
    )
    assert packed_blk.mid_k is not None
    assert packed_blk.mid_k.memory_bytes() == (
        packed_blk.mid_k.payload_bytes() + packed_blk.mid_k.metadata_bytes()
    )

    # Constant tensor (zero dynamic range) and ultra-short sequence (S=1, S=3) must stay finite
    for seq_len in (1, 3, 12):
        kc = torch.full((1, 2, seq_len, 32), 2.5, dtype=torch.float32)
        vc = torch.zeros((1, 2, seq_len, 32), dtype=torch.float32)
        qzr = sink_kivi_int2(group_size=16, num_sink_tokens=4, recent_window=8)
        blk = qzr.quantize(kc, vc)
        dk, dv = qzr.dequantize(blk)
        assert dk.shape == kc.shape and dv.shape == vc.shape
        assert torch.isfinite(dk).all() and torch.isfinite(dv).all()
        assert torch.allclose(dk, kc, atol=1e-2)
        assert torch.allclose(dv, vc, atol=1e-5)


def test_per_channel_key_beats_per_token_key_on_channel_outliers() -> None:
    """Per-channel K quantization must achieve strictly lower error than per-token K on outliers."""
    seed_everything(21)
    k = torch.randn((1, 4, 256, 64), dtype=torch.float32) * 0.6
    v = torch.randn((1, 4, 256, 64), dtype=torch.float32) * 0.6
    # Inject strong persistent channel outliers on 6 channels
    k[:, :, :, [2, 11, 19, 31, 44, 59]] += 16.0

    for kivi_q, naive_q in [
        (kivi_int4(group_size=32), naive_token_int4(group_size=32)),
        (kivi_int2(group_size=32), naive_token_int2(group_size=32)),
    ]:
        dk_kivi, _ = kivi_q.dequantize(kivi_q.quantize(k, v))
        dk_naive, _ = naive_q.dequantize(naive_q.quantize(k, v))
        err_kivi = torch.linalg.vector_norm((k - dk_kivi).reshape(-1)).item()
        err_naive = torch.linalg.vector_norm((k - dk_naive).reshape(-1)).item()
        assert err_kivi < err_naive * 0.5


def test_sink_protection_strictly_improves_2bit_attention_fidelity() -> None:
    """Sink-KIVI 2-bit must strictly lower KL divergence and raise cosine sim vs KIVI & Naive 2-bit."""
    wl = generate_realistic_kv_workload(
        batch_size=1,
        num_heads=8,
        num_kv_heads=2,
        seq_len=512,
        head_dim=64,
        num_queries=12,
        num_sink_tokens=4,
        recent_window=32,
        seed=42,
        device="cpu",
        dtype=torch.float32,
    )

    ref_cache = QuantizedKVCache(fp16_baseline())
    ref_cache.prefill(wl.k, wl.v)
    ref_out, ref_probs = decode_attention_with_kv_cache(wl.q, ref_cache)

    sink_mass = float(ref_probs[..., :4].sum(dim=-1).mean().item())
    assert 0.30 <= sink_mass <= 0.55

    metrics = {}
    for name in ("naive_token_int2", "kivi_int2", "sink_kivi_int2", "sink_kivi_int4"):
        cache = QuantizedKVCache(build_kv_quantizer(name, group_size=32))
        cache.prefill(wl.k, wl.v)
        out, probs = decode_attention_with_kv_cache(wl.q, cache)
        metrics[name] = evaluate_attention_fidelity(ref_out, ref_probs, out, probs)

    assert metrics["kivi_int2"].cosine_sim > metrics["naive_token_int2"].cosine_sim
    assert metrics["sink_kivi_int2"].cosine_sim > metrics["kivi_int2"].cosine_sim
    assert metrics["sink_kivi_int2"].kl_div < metrics["kivi_int2"].kl_div
    assert metrics["sink_kivi_int2"].rel_l2_err < metrics["kivi_int2"].rel_l2_err
    assert metrics["sink_kivi_int4"].cosine_sim > metrics["sink_kivi_int2"].cosine_sim


def test_streaming_kv_cache_prefill_and_append_group_flushing() -> None:
    """Streaming prefill + append must flush full group_size chunks and preserve exact sink/recent."""
    seed_everything(55)
    B, H_kv, D_head = 1, 2, 32
    qzr = sink_kivi_int2(group_size=16, num_sink_tokens=4, recent_window=8)
    cache = QuantizedKVCache(qzr)

    # Start with a tiny prefill shorter than num_sink_tokens (S=2 < 4)
    k_all = torch.randn((B, H_kv, 62, D_head), dtype=torch.float16)
    v_all = torch.randn((B, H_kv, 62, D_head), dtype=torch.float16)

    cache.prefill(k_all[:, :, :2, :], v_all[:, :, :2, :])
    assert cache.total_tokens == 2
    assert cache.num_sink_tokens == 2
    assert cache.num_mid_tokens == 0

    # Append 2 tokens -> fills sink to 4
    cache.append(k_all[:, :, 2:4, :], v_all[:, :, 2:4, :])
    assert cache.num_sink_tokens == 4
    assert cache.num_recent_tokens == 0
    assert cache.total_tokens == 4

    # Stream-append 1 token at a time across multiple group flushes (58 more tokens -> total 62)
    for step in range(4, 62):
        cache.append(k_all[:, :, step : step + 1, :], v_all[:, :, step : step + 1, :])
        assert cache.total_tokens == step + 1
        assert cache.num_recent_tokens < qzr.config.recent_window + qzr.config.group_size

    assert cache.total_tokens == 62
    assert cache.num_sink_tokens == 4
    assert cache.num_mid_tokens == 48  # 3 flushed groups of 16 tokens
    assert cache.num_mid_blocks == 3
    assert cache.num_recent_tokens == 10  # 62 - 4 - 48 = 10 (in [8, 23])

    mk, mv = cache.materialize()
    assert mk.shape == k_all.shape and mv.shape == v_all.shape
    assert torch.isfinite(mk).all() and torch.isfinite(mv).all()
    assert torch.equal(mk[:, :, :4, :], k_all[:, :, :4, :])
    assert torch.equal(mv[:, :, :4, :], v_all[:, :, :4, :])
    assert torch.equal(mk[:, :, -10:, :], k_all[:, :, -10:, :])
    assert torch.equal(mv[:, :, -10:, :], v_all[:, :, -10:, :])

    # Verify reset() and direct append without prefill()
    cache.reset()
    assert cache.is_empty
    cache.append(k_all[:, :, :20, :], v_all[:, :, :20, :])
    assert cache.total_tokens == 20


def test_proportional_attention_and_divmerge_integration() -> None:
    """log(token_weights) bias must match duplicated-token attention and integrate with DivMerge."""
    seed_everything(77)
    # 1. Mathematical exactness: a token duplicated 4x equals 1 token with weight=4.0
    k_a = torch.randn((1, 2, 1, 32))
    k_b = torch.randn((1, 2, 1, 32))
    v_a = torch.randn((1, 2, 1, 32))
    v_b = torch.randn((1, 2, 1, 32))
    q = torch.randn((1, 4, 3, 32))

    k_dup = torch.cat([k_a.repeat(1, 1, 4, 1), k_b], dim=2)
    v_dup = torch.cat([v_a.repeat(1, 1, 4, 1), v_b], dim=2)
    c_dup = QuantizedKVCache(fp16_baseline())
    c_dup.prefill(k_dup, v_dup)
    out_dup, _ = decode_attention_with_kv_cache(q, c_dup)

    k_comp = torch.cat([k_a, k_b], dim=2)
    v_comp = torch.cat([v_a, v_b], dim=2)
    c_comp = QuantizedKVCache(fp16_baseline())
    c_comp.prefill(k_comp, v_comp)
    weights = torch.tensor([[4.0, 1.0]])
    out_weighted, probs_weighted = decode_attention_with_kv_cache(q, c_comp, token_weights=weights)

    assert torch.allclose(out_dup, out_weighted, atol=1e-3, rtol=1e-3)
    assert torch.allclose(probs_weighted.sum(dim=-1), torch.ones((1, 4, 3)), atol=1e-5)

    # 2. End-to-end integration with DivMergePruner + Sink-KIVI 4-bit
    scene = generate_structured_visual_scene(
        batch_size=1,
        grid_size=8,
        hidden_dim=128,
        num_probe_queries=6,
        seed=42,
        device="cpu",
        dtype=torch.float32,
    )
    pruner = DivMergePruner()
    pout = pruner.prune(
        scene.tokens,
        TokenBudget(keep_ratio=0.5),
        attention_scores=scene.attention_scores,
        spatial_shape=scene.spatial_shape,
    )
    # Reshape pruned (1, 32, 128) -> (1, 2, 32, 64) GQA KV tensors
    k_vis = pout.tokens.reshape(1, pout.tokens.shape[1], 2, 64).transpose(1, 2)
    v_vis = k_vis.clone()
    q_vis = scene.probe_queries.reshape(1, 6, 2, 64).transpose(1, 2).repeat_interleave(2, dim=1)

    q_cache = QuantizedKVCache(sink_kivi_int4(group_size=16, num_sink_tokens=4, recent_window=4))
    q_cache.prefill(k_vis, v_vis)
    attn_out, attn_probs = decode_attention_with_kv_cache(
        q_vis, q_cache, token_weights=pout.token_weights
    )
    assert attn_out.shape == q_vis.shape
    assert attn_probs.shape == (1, 4, 6, pout.tokens.shape[1])
    assert torch.isfinite(attn_out).all()
    assert torch.allclose(attn_probs.sum(dim=-1), torch.ones((1, 4, 6)), atol=1e-5)


@pytest.mark.skipif(not is_mps_available(), reason="PyTorch MPS backend not available")
def test_mps_cpu_numerical_parity() -> None:
    """Bit-packing and Sink-KIVI quantization + GQA attention must match between MPS and CPU."""
    wl_cpu = generate_realistic_kv_workload(
        batch_size=1,
        num_heads=8,
        num_kv_heads=2,
        seq_len=256,
        head_dim=64,
        num_queries=8,
        seed=42,
        device="cpu",
        dtype=torch.float32,
    )
    mps = torch.device("mps")

    # Exact bit-packing parity on MPS vs CPU
    codes_cpu = torch.randint(0, 4, (2, 3, 67), dtype=torch.uint8)
    packed_cpu = pack_uint_tensor(codes_cpu, 2)
    packed_mps = pack_uint_tensor(codes_cpu.to(mps), 2)
    assert torch.equal(packed_cpu, packed_mps.cpu())
    assert torch.equal(codes_cpu, unpack_uint_tensor(packed_mps, 2, 67).cpu())

    # Quantization + attention parity (CPU float32 vs MPS float16)
    for preset in ("sink_kivi_int4", "sink_kivi_int2"):
        qzr = build_kv_quantizer(preset, group_size=32)
        c_cpu = QuantizedKVCache(qzr)
        c_cpu.prefill(wl_cpu.k, wl_cpu.v)
        out_cpu, _ = decode_attention_with_kv_cache(wl_cpu.q, c_cpu)

        c_mps = QuantizedKVCache(qzr)
        c_mps.prefill(wl_cpu.k.to(mps, dtype=torch.float16), wl_cpu.v.to(mps, dtype=torch.float16))
        out_mps, _ = decode_attention_with_kv_cache(wl_cpu.q.to(mps, dtype=torch.float16), c_mps)

        assert c_cpu.memory_bytes() == c_mps.memory_bytes()
        cos = float(
            F.cosine_similarity(out_cpu.float(), out_mps.float().cpu(), dim=-1).mean().item()
        )
        assert cos > 0.999


def test_mini_benchmark_and_chart_smoke_on_cpu(tmp_path: Path) -> None:
    """End-to-end smoke test for Suite A, Suite B, JSON export, and PNG figure on CPU."""
    mini_cfg = {
        "suite_name": "kv_quant_smoke",
        "seed": 42,
        "hardware": {"device": "cpu", "dtype": "float32"},
        "profiling": {"warmup_runs": 1, "timed_runs": 2},
        "suite_a": {
            "batch_size": 1,
            "seq_len": 128,
            "num_heads": 4,
            "num_kv_heads": 2,
            "head_dim": 32,
            "num_layers": 2,
            "num_queries": 4,
            "group_size": 16,
            "num_sink_tokens": 4,
            "recent_window": 16,
            "num_outlier_channels": 4,
            "methods": list(KV_QUANT_PRESETS.keys()),
        },
        "suite_b": {
            "batch_size": 1,
            "grid_size": 8,
            "hidden_dim": 128,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "mlp_ratio": 2.0,
            "num_probe_queries": 6,
            "group_size": 32,
            "num_sink_tokens": 4,
            "recent_window": 4,
        },
        "div_merge": {
            "saliency_weight": 0.55,
            "merge_threshold": 0.35,
            "merge_alpha": 1.0,
            "diversity_rounds": 4,
            "density_weight": 0.30,
        },
        "outputs": {
            "json_path": "results/kv_quant_smoke.json",
            "chart_path": "figs/kv_quant_smoke.png",
        },
    }

    report = run_kv_quant_benchmark(
        mini_cfg,
        device_override="cpu",
        generate_plots=True,
        root_dir=tmp_path,
    )

    assert len(report.suite_a_records) == 7
    assert len(report.suite_b_records) == 7
    assert "| Method |" in report.to_markdown_suite_a()
    assert "| Co-Design Configuration |" in report.to_markdown_suite_b()

    json_file = tmp_path / "results/kv_quant_smoke.json"
    chart_file = tmp_path / "figs/kv_quant_smoke.png"
    assert json_file.exists() and json_file.stat().st_size > 200
    assert chart_file.exists() and chart_file.stat().st_size > 10_000

    payload = json.loads(json_file.read_text(encoding="utf-8"))
    assert len(payload["suite_a"]["records"]) == 7
    assert len(payload["suite_b"]["records"]) == 7

    # Also verify the real repository config YAML parses cleanly
    repo_cfg = Path(__file__).resolve().parents[1] / "configs" / "kv_quant_local.yaml"
    parsed = load_kv_quant_config(repo_cfg)
    assert parsed["suite_name"] == "kv_quant_local"
