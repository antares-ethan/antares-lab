"""TDD tests for multi-image entropy-aware dynamic token budgeting & progressive pruning."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from antares_lab.core import is_mps_available, seed_everything
from antares_lab.generative.vision_token_pruning import (
    DivMergePruner,
    DynamicBudgetConfig,
    EntropyDynamicBudgetAllocator,
    MultiSliceVisionPruner,
    ProgressiveScheduleConfig,
    ProgressiveStageSpec,
    ProgressiveVLMPrefillStack,
    TokenBudget,
    VisualSliceSpec,
    build_progressive_schedule,
    build_pruner,
    compute_native_resolution_grid,
    evaluate_representation_fidelity,
    generate_multi_image_workload,
    plan_dynamic_image_slices,
    waterfill_integer_allocation,
)


def test_native_resolution_grid_and_slice_tiling() -> None:
    # Standard 16:9 image fits directly within [64*784, 1280*784]
    h_tok, w_tok = compute_native_resolution_grid(720, 1280)
    assert h_tok >= 1 and w_tok >= 1
    assert 64 <= h_tok * w_tok <= 1280
    assert abs((w_tok / h_tok) - (1280 / 720)) < 0.25

    # Ultra-high-resolution 4K page scales down to stay <= max_pixels
    h_4k, w_4k = compute_native_resolution_grid(2160, 3840, max_pixels=512 * 28 * 28)
    assert h_4k * w_4k <= 512

    # Tiny icon scales up to meet min_pixels
    h_tiny, w_tiny = compute_native_resolution_grid(56, 56, min_pixels=64 * 28 * 28)
    assert h_tiny * w_tiny >= 64

    with pytest.raises(ValueError, match="Image dimensions"):
        compute_native_resolution_grid(0, 256)
    with pytest.raises(ValueError, match="aspect ratio"):
        compute_native_resolution_grid(10, 5000, max_aspect_ratio=100.0)

    # Multi-image tiling plan: image 0 stays native, image 1 splits into thumbnail + tiles
    specs = plan_dynamic_image_slices(
        [(224, 224), (1120, 1120)],
        min_pixels=64 * 28 * 28,
        max_pixels=1600 * 28 * 28,
        tile_max_tokens=256,
        include_thumbnail=True,
        thumbnail_grid=(6, 6),
    )
    img0_specs = [s for s in specs if s.image_index == 0]
    img1_specs = [s for s in specs if s.image_index == 1]
    assert len(img0_specs) == 1 and not img0_specs[0].is_thumbnail
    assert len(img1_specs) >= 5  # 1 thumbnail + at least 2x2 high-res tiles
    assert img1_specs[0].is_thumbnail and img1_specs[0].spatial_shape == (6, 6)
    for tile in img1_specs[1:]:
        assert not tile.is_thumbnail
        assert tile.num_tokens <= 256


def test_waterfill_integer_allocation_exactness_and_bounds() -> None:
    alloc = waterfill_integer_allocation(
        weights=[10.0, 2.0, 1.0, 5.0],
        lower_bounds=[4, 4, 4, 4],
        upper_bounds=[100, 100, 100, 100],
        target_total=120,
    )
    assert sum(alloc) == 120
    assert alloc[0] > alloc[3] > alloc[1] >= alloc[2] >= 4

    # Upper-bound clamping: dominant weight hits cap 50, excess overflows proportionally
    clamped = waterfill_integer_allocation(
        weights=[1000.0, 10.0, 10.0],
        lower_bounds=[1, 1, 1],
        upper_bounds=[50, 80, 80],
        target_total=120,
    )
    assert sum(clamped) == 120
    assert clamped[0] == 50
    assert clamped[1] == 35 and clamped[2] == 35

    # Out-of-range targets clamp safely to [sum(lower), sum(upper)]
    assert waterfill_integer_allocation([1.0, 2.0], [5, 5], [10, 10], target_total=3) == [5, 5]
    assert waterfill_integer_allocation([1.0, 2.0], [5, 5], [10, 10], target_total=99) == [10, 10]


def test_entropy_allocator_prioritizes_dense_slices_and_suppresses_duplicates() -> None:
    workload = generate_multi_image_workload(batch_size=2, hidden_dim=96, seed=42)
    allocator = EntropyDynamicBudgetAllocator()
    total_n = workload.tokens.shape[1]
    target_k = round(total_n * 0.40)

    res = allocator.allocate(
        workload.tokens,
        workload.slices,
        target_k,
        attention_scores=workload.attention_scores,
    )
    assert res.total_original_tokens == total_n
    assert res.total_allocated_tokens == target_k
    assert sum(res.allocations) == target_k

    m_doc, m_sparse, m_dup, m_code = res.slice_metrics
    # Dense document & dense code must exhibit much higher spectral entropy & spatial variation
    assert m_doc.spectral_entropy > m_sparse.spectral_entropy + 0.15
    assert m_code.spectral_entropy > m_sparse.spectral_entropy + 0.15
    assert m_doc.spatial_variation > m_sparse.spatial_variation + 0.20

    # Causal inter-slice novelty suppresses near-duplicate frame while keeping original slide novel
    assert m_sparse.inter_slice_novelty > 0.90
    assert m_dup.inter_slice_novelty < 0.20
    assert m_dup.allocated_tokens < m_sparse.allocated_tokens

    # Dense high-information slices receive strictly higher keep ratios than sparse & duplicate slices
    assert m_doc.keep_ratio > m_sparse.keep_ratio + 0.20
    assert m_code.keep_ratio > m_sparse.keep_ratio + 0.20

    # Uniform baseline allocates proportionally to raw area regardless of entropy
    uni = EntropyDynamicBudgetAllocator.uniform().allocate(
        workload.tokens, workload.slices, target_k
    )
    assert uni.total_allocated_tokens == target_k
    assert abs(uni.slice_metrics[0].keep_ratio - uni.slice_metrics[1].keep_ratio) < 0.02
    assert abs(uni.slice_metrics[1].keep_ratio - uni.slice_metrics[2].keep_ratio) < 0.02


def test_entropy_allocator_query_guidance_shifts_budget_to_relevant_slice() -> None:
    seed_everything(7)
    # Two identical-complexity slices in orthogonal subspaces
    d = 64
    q_basis, _ = torch.linalg.qr(torch.randn((32, d)).T)
    basis = q_basis.T
    s0 = F.normalize(torch.randn((1, 36, 16)) @ basis[:16], p=2, dim=-1)
    s1 = F.normalize(torch.randn((1, 36, 16)) @ basis[16:32], p=2, dim=-1)
    slices = (
        VisualSliceSpec("slice_a", 0, 36, (6, 6)),
        VisualSliceSpec("slice_b", 1, 36, (6, 6)),
    )
    packed = torch.cat([s0, s1], dim=1)

    allocator = EntropyDynamicBudgetAllocator(
        DynamicBudgetConfig(
            spectral_weight=0.20,
            spatial_weight=0.10,
            novelty_weight=0.0,
            query_weight=0.70,
            entropy_exponent=2.0,
        )
    )
    # Queries strongly aligned with slice_b subspace
    queries_b = s1[:, :4, :].clone()
    res_b = allocator.allocate(packed, slices, 36, query_embeddings=queries_b)
    assert res_b.slice_metrics[1].query_relevance > res_b.slice_metrics[0].query_relevance + 0.5
    assert res_b.allocations[1] > res_b.allocations[0]


@pytest.mark.parametrize("keep_ratio", [0.25, 0.35, 0.50])
def test_multi_slice_pruner_beats_uniform_under_equal_budget(keep_ratio: float) -> None:
    workload = generate_multi_image_workload(batch_size=1, hidden_dim=128, seed=123)
    budget = TokenBudget(keep_ratio=keep_ratio)

    dyn_pruner = MultiSliceVisionPruner(
        pruner=DivMergePruner(),
        allocator=EntropyDynamicBudgetAllocator(),
    )
    uni_pruner = MultiSliceVisionPruner(
        pruner=DivMergePruner(),
        allocator=EntropyDynamicBudgetAllocator.uniform(),
    )

    dyn_out = dyn_pruner.prune_slices(
        workload.tokens,
        workload.slices,
        budget,
        attention_scores=workload.attention_scores,
    )
    uni_out = uni_pruner.prune_slices(
        workload.tokens,
        workload.slices,
        budget,
        attention_scores=workload.attention_scores,
    )

    p_dyn = dyn_out.pruning_output
    p_uni = uni_out.pruning_output
    assert p_dyn.tokens.shape == p_uni.tokens.shape
    assert torch.isfinite(p_dyn.tokens).all()
    assert (p_dyn.kept_indices[0, 1:] > p_dyn.kept_indices[0, :-1]).all()

    # Verify output_slice_spans partition packed output cleanly and merge_map remaps anchors
    total_k = p_dyn.tokens.shape[1]
    assert dyn_out.output_slice_spans[0][0] == 0
    assert dyn_out.output_slice_spans[-1][1] == total_k
    assert p_dyn.merge_map is not None
    assert torch.equal(p_dyn.merge_map[0, p_dyn.kept_indices[0]], torch.arange(total_k))

    dyn_fid = evaluate_representation_fidelity(
        workload.tokens,
        p_dyn.tokens,
        p_dyn.kept_indices,
        p_dyn.token_weights,
        workload.probe_queries,
        workload.foreground_mask,
        use_proportional_attention=True,
    )
    uni_fid = evaluate_representation_fidelity(
        workload.tokens,
        p_uni.tokens,
        p_uni.kept_indices,
        p_uni.token_weights,
        workload.probe_queries,
        workload.foreground_mask,
        use_proportional_attention=True,
    )

    assert dyn_fid.foreground_recall > uni_fid.foreground_recall + 0.10
    assert dyn_fid.query_attn_cosine_sim > uni_fid.query_attn_cosine_sim
    assert dyn_fid.query_attn_rel_l2_err < uni_fid.query_attn_rel_l2_err * 0.70


def test_div_merge_cumulative_prior_token_weights_conservation() -> None:
    """Two-stage progressive DivMerge with prior_token_weights must conserve total token mass."""
    seed_everything(5)
    anchor_a = torch.randn((1, 1, 32))
    anchor_b = -anchor_a
    tokens = torch.cat([anchor_a.repeat(1, 6, 1), anchor_b.repeat(1, 6, 1)], dim=1)
    pruner = DivMergePruner(
        saliency_weight=0.2,
        merge_threshold=0.5,
        merge_alpha=1.0,
        diversity_block_size=1,
    )

    # Stage 1: 12 -> 4 tokens
    stage1 = pruner.prune(tokens, TokenBudget(keep_ratio=4 / 12))
    assert stage1.tokens.shape == (1, 4, 32)
    assert torch.allclose(stage1.token_weights.sum(), torch.tensor(12.0), atol=1e-4)

    # Stage 2: 4 -> 2 tokens passing stage1.token_weights as prior mass
    stage2 = pruner.prune(
        stage1.tokens,
        TokenBudget(keep_ratio=0.5),
        prior_token_weights=stage1.token_weights,
    )
    assert stage2.tokens.shape == (1, 2, 32)
    assert torch.allclose(stage2.token_weights.sum(), torch.tensor(12.0), atol=1e-4)
    assert (stage2.token_weights >= 5.99).all()
    assert float(F.cosine_similarity(stage2.tokens[0, 0], anchor_a[0, 0], dim=0).abs()) > 0.9999
    assert float(F.cosine_similarity(stage2.tokens[0, 1], anchor_b[0, 0], dim=0).abs()) > 0.9999

    # Validation checks on prior_token_weights
    with pytest.raises(ValueError, match="prior_token_weights shape"):
        pruner.prune(tokens, TokenBudget(0.5), prior_token_weights=torch.ones((1, 5)))
    with pytest.raises(ValueError, match="strictly positive"):
        pruner.prune(tokens, TokenBudget(0.5), prior_token_weights=torch.zeros((1, 12)))


def test_progressive_schedule_presets_and_analytical_metrics() -> None:
    dense = build_progressive_schedule(12, 1.0, preset="dense")
    assert dense.stages == ()
    assert dense.effective_avg_keep_ratio() == pytest.approx(1.0)
    assert dense.estimate_prefill_flops_ratio(576, 64, 768) == pytest.approx(1.0)

    single = build_progressive_schedule(12, 0.25, preset="single_shot_early", first_prune_layer=2)
    assert len(single.stages) == 1
    assert single.stages[0].prune_after_layer == 2
    assert single.per_layer_keep_ratios()[:3] == (1.0, 1.0, 1.0)
    assert single.per_layer_keep_ratios()[3:] == (0.25,) * 9

    for curve in ("geometric", "cosine", "linear"):
        pyr = build_progressive_schedule(
            12, 0.25, preset="pyramid_drop", num_stages=3, horizon_ratio=0.75, curve=curve
        )
        assert len(pyr.stages) == 3
        assert pyr.stages[-1].prune_after_layer <= pyr.horizon_layer_limit
        assert pyr.stages[-1].target_keep_ratio == pytest.approx(0.25)
        ratios = pyr.per_layer_keep_ratios()
        assert all(ratios[i] >= ratios[i + 1] - 1e-9 for i in range(len(ratios) - 1))

    hybrid = build_progressive_schedule(
        12, 0.25, preset="hybrid_dynamic_pyramid", num_stages=3, horizon_ratio=0.75
    )
    assert hybrid.stages[0].prune_after_layer == -1
    assert hybrid.stages[-1].target_keep_ratio == pytest.approx(0.25)
    # Hybrid starts compressing before layer 0 -> lower FLOPs than mid-layer-only pyramid
    pyr_geo = build_progressive_schedule(
        12, 0.25, preset="pyramid_drop", num_stages=3, horizon_ratio=0.75
    )
    assert hybrid.estimate_prefill_flops_ratio(576, 64, 768) < pyr_geo.estimate_prefill_flops_ratio(
        576, 64, 768
    )

    # Invalid schedule configs raise ValueError
    with pytest.raises(ValueError, match="monotonically non-increasing"):
        ProgressiveScheduleConfig(
            num_layers=6,
            stages=(
                ProgressiveStageSpec(prune_after_layer=1, target_keep_ratio=0.5),
                ProgressiveStageSpec(prune_after_layer=3, target_keep_ratio=0.7),
            ),
        )
    with pytest.raises(ValueError, match="strictly sorted"):
        ProgressiveScheduleConfig(
            num_layers=6,
            stages=(
                ProgressiveStageSpec(prune_after_layer=2, target_keep_ratio=0.5),
                ProgressiveStageSpec(prune_after_layer=2, target_keep_ratio=0.25),
            ),
        )
    with pytest.raises(ValueError, match="num_layers - 1"):
        ProgressiveScheduleConfig(
            num_layers=4,
            stages=(ProgressiveStageSpec(prune_after_layer=3, target_keep_ratio=0.5),),
        )


def test_progressive_stack_dense_identity_and_multimodal_mask_causality() -> None:
    seed_everything(19)
    stack = ProgressiveVLMPrefillStack(
        num_layers=4, hidden_dim=64, num_heads=4, mlp_ratio=2.0
    ).eval()
    prefix = torch.randn((1, 4, 64))
    vis = torch.randn((1, 16, 64))
    suffix = torch.randn((1, 6, 64))

    with torch.no_grad():
        out_none = stack(vis, text_prefix=prefix, text_suffix=suffix, schedule=None)
        out_dense = stack(
            vis,
            text_prefix=prefix,
            text_suffix=suffix,
            schedule=build_progressive_schedule(4, 1.0, preset="dense"),
        )
        out_noop_stage = stack(
            vis,
            text_prefix=prefix,
            text_suffix=suffix,
            schedule=ProgressiveScheduleConfig(
                num_layers=4,
                stages=(ProgressiveStageSpec(prune_after_layer=1, target_keep_ratio=1.0),),
            ),
        )

    assert torch.allclose(out_none.hidden_states, out_dense.hidden_states, atol=1e-6)
    assert torch.allclose(out_none.hidden_states, out_noop_stage.hidden_states, atol=1e-6)
    assert out_dense.kv_cache_compression_ratio == pytest.approx(1.0)
    assert torch.equal(out_dense.kept_original_indices, torch.arange(16).unsqueeze(0))
    assert torch.allclose(out_dense.token_weights, torch.ones((1, 16)))

    # Causality & vision_bidirectional verification: perturb last visual token
    vis_pert = vis.clone()
    vis_pert[:, -1, :] += 5.0

    bidir_sched = ProgressiveScheduleConfig(num_layers=4, vision_bidirectional=True)
    causal_sched = ProgressiveScheduleConfig(num_layers=4, vision_bidirectional=False)
    with torch.no_grad():
        b0 = stack(vis, text_prefix=prefix, text_suffix=suffix, schedule=bidir_sched)
        b1 = stack(vis_pert, text_prefix=prefix, text_suffix=suffix, schedule=bidir_sched)
        c0 = stack(vis, text_prefix=prefix, text_suffix=suffix, schedule=causal_sched)
        c1 = stack(vis_pert, text_prefix=prefix, text_suffix=suffix, schedule=causal_sched)

    # Text prefix must NEVER see visual tokens in either mode
    assert torch.allclose(b0.hidden_states[:, :4], b1.hidden_states[:, :4], atol=1e-5)
    assert torch.allclose(c0.hidden_states[:, :4], c1.hidden_states[:, :4], atol=1e-5)
    # Earlier visual token 0 sees last visual token ONLY when vision_bidirectional=True
    assert not torch.allclose(b0.vision_states[:, 0], b1.vision_states[:, 0], atol=1e-4)
    assert torch.allclose(c0.vision_states[:, 0], c1.vision_states[:, 0], atol=1e-5)


@pytest.mark.parametrize("preset", ["single_shot_early", "pyramid_drop", "hybrid_dynamic_pyramid"])
@pytest.mark.parametrize("strategy", ["div_merge", "attention_saliency"])
def test_progressive_stack_multi_slice_lineage_and_kv_reduction(
    preset: str,
    strategy: str,
) -> None:
    seed_everything(31)
    workload = generate_multi_image_workload(
        batch_size=2,
        hidden_dim=64,
        dense_grid=(8, 8),
        sparse_grid=(8, 8),
        compact_grid=(6, 6),
        seed=31,
    )
    orig_vis_n = workload.tokens.shape[1]
    prefix = torch.randn((2, 4, 64))
    suffix = workload.probe_queries[:, :6, :] / 32.0

    stack = ProgressiveVLMPrefillStack(
        num_layers=8, hidden_dim=64, num_heads=4, mlp_ratio=2.0
    ).eval()
    sched = build_progressive_schedule(
        num_layers=8,
        final_keep_ratio=0.30,
        preset=preset,  # type: ignore[arg-type]
        num_stages=3,
        horizon_ratio=0.75,
        strategy_name=strategy,
        use_dynamic_slice_budget=True,
    )

    with torch.no_grad():
        out = stack(
            workload.tokens,
            text_prefix=prefix,
            text_suffix=suffix,
            schedule=sched,
            slices=workload.slices,
            initial_attention_scores=workload.attention_scores,
        )

    expected_final_k = round(orig_vis_n * 0.30)
    assert out.vision_states.shape == (2, expected_final_k, 64)
    assert out.text_suffix_states.shape == (2, 6, 64)
    assert out.hidden_states.shape == (2, 4 + expected_final_k + 6, 64)
    assert torch.isfinite(out.hidden_states).all()
    assert torch.isfinite(out.token_weights).all()
    assert (out.token_weights >= 1.0 - 1e-6).all()

    # Original index lineage must stay strictly ascending and unique in [0, orig_vis_n)
    for b in range(2):
        idx = out.kept_original_indices[b]
        assert idx.shape == (expected_final_k,)
        assert int(idx.min()) >= 0 and int(idx.max()) < orig_vis_n
        assert (idx[1:] > idx[:-1]).all()

    # KV compression ratio must show substantial savings and match layer traces
    assert out.kv_cache_compression_ratio < 0.78
    assert len(out.layer_traces) == 8
    for i in range(7):
        assert out.layer_traces[i].visual_tokens_out >= out.layer_traces[i + 1].visual_tokens_out

    # Pruning layers that used text-to-vision attention must log finite entropy in [0, 1]
    pruned_traces = [t for t in out.layer_traces if t.pruned_at_layer]
    assert len(pruned_traces) >= 1
    for tr in pruned_traces:
        assert tr.strategy_used == strategy
        assert tr.text_to_vision_attn_entropy is not None
        assert 0.0 <= tr.text_to_vision_attn_entropy <= 1.0

    # Final slice allocations sum to final visual token count and favor dense over duplicate
    assert out.final_slice_allocations is not None
    assert sum(out.final_slice_allocations) == expected_final_k
    assert out.final_slice_allocations[0] > out.final_slice_allocations[2]


def test_progressive_edge_cases_zero_norm_no_text_and_single_layer() -> None:
    seed_everything(55)
    # Single-layer stack with pre-layer-0 pruning and zero text prefix/suffix
    stack1 = ProgressiveVLMPrefillStack(
        num_layers=1, hidden_dim=32, num_heads=4, mlp_ratio=2.0
    ).eval()
    sched1 = build_progressive_schedule(1, 0.5, preset="hybrid_dynamic_pyramid")
    x_zero = torch.zeros((1, 16, 32))
    x_zero[:, :4, :] = torch.randn((1, 4, 32))
    slices = (
        VisualSliceSpec("s0", 0, 8, (2, 4)),
        VisualSliceSpec("s1", 1, 8, (2, 4)),
    )
    with torch.no_grad():
        out = stack1(x_zero, schedule=sched1, slices=slices)
    assert out.vision_states.shape == (1, 8, 32)
    assert out.text_suffix_states.shape == (1, 0, 32)
    assert torch.isfinite(out.hidden_states).all()
    assert torch.isfinite(out.token_weights).all()

    # Non-slice flat progressive run with uniform_stride pruner
    stack4 = ProgressiveVLMPrefillStack(
        num_layers=4, hidden_dim=32, num_heads=4, mlp_ratio=2.0
    ).eval()
    sched_flat = build_progressive_schedule(
        4, 0.5, preset="pyramid_drop", num_stages=2, strategy_name="uniform_stride"
    )
    with torch.no_grad():
        out_flat = stack4(torch.randn((2, 20, 32)), schedule=sched_flat)
    assert out_flat.vision_states.shape == (2, 10, 32)
    assert out_flat.final_slice_allocations is None
    assert torch.isfinite(out_flat.hidden_states).all()


@pytest.mark.skipif(not is_mps_available(), reason="PyTorch MPS backend not available")
def test_mps_cpu_parity_dynamic_budget_and_progressive_stack() -> None:
    seed_everything(101)
    workload_cpu = generate_multi_image_workload(
        batch_size=1,
        hidden_dim=64,
        dense_grid=(8, 8),
        sparse_grid=(8, 8),
        compact_grid=(6, 6),
        seed=101,
        device="cpu",
        dtype=torch.float32,
    )
    prefix_cpu = torch.randn((1, 4, 64))
    suffix_cpu = workload_cpu.probe_queries[:, :6, :] / 32.0

    # 1. Dynamic allocator parity
    alloc = EntropyDynamicBudgetAllocator()
    res_cpu = alloc.allocate(
        workload_cpu.tokens,
        workload_cpu.slices,
        72,
        attention_scores=workload_cpu.attention_scores,
    )
    res_mps = alloc.allocate(
        workload_cpu.tokens.to("mps"),
        workload_cpu.slices,
        72,
        attention_scores=workload_cpu.attention_scores.to("mps"),
    )
    assert res_cpu.allocations == res_mps.allocations

    # 2. Progressive prefill stack parity
    stack_cpu = ProgressiveVLMPrefillStack(
        num_layers=6, hidden_dim=64, num_heads=4, mlp_ratio=2.0
    ).eval()
    stack_mps = ProgressiveVLMPrefillStack(
        num_layers=6, hidden_dim=64, num_heads=4, mlp_ratio=2.0
    ).eval()
    stack_mps.load_state_dict(stack_cpu.state_dict())
    stack_mps = stack_mps.to("mps")

    sched = build_progressive_schedule(
        6, 0.35, preset="hybrid_dynamic_pyramid", num_stages=3, strategy_name="div_merge"
    )
    with torch.no_grad():
        out_cpu = stack_cpu(
            workload_cpu.tokens,
            text_prefix=prefix_cpu,
            text_suffix=suffix_cpu,
            schedule=sched,
            slices=workload_cpu.slices,
            initial_attention_scores=workload_cpu.attention_scores,
        )
        out_mps = stack_mps(
            workload_cpu.tokens.to("mps"),
            text_prefix=prefix_cpu.to("mps"),
            text_suffix=suffix_cpu.to("mps"),
            schedule=sched,
            slices=workload_cpu.slices,
            initial_attention_scores=workload_cpu.attention_scores.to("mps"),
        )

    assert out_mps.hidden_states.device.type == "mps"
    assert out_mps.hidden_states.shape == out_cpu.hidden_states.shape
    assert torch.isfinite(out_mps.hidden_states).all()
    assert out_mps.final_slice_allocations == out_cpu.final_slice_allocations

    cos_suffix = float(
        F.cosine_similarity(
            out_cpu.text_suffix_states,
            out_mps.text_suffix_states.cpu(),
            dim=-1,
        )
        .mean()
        .item()
    )
    assert cos_suffix > 0.999


def test_pruner_override_integration_in_progressive_stack() -> None:
    """Custom DivMergePruner hyperparameters can be injected via pruner_overrides."""
    seed_everything(77)
    stack = ProgressiveVLMPrefillStack(
        num_layers=4, hidden_dim=48, num_heads=4, mlp_ratio=2.0
    ).eval()
    custom_dm = DivMergePruner(saliency_weight=0.75, merge_threshold=0.25, diversity_rounds=4)
    sched = build_progressive_schedule(4, 0.5, preset="pyramid_drop", num_stages=2)
    vis = torch.randn((1, 24, 48))
    suffix = torch.randn((1, 4, 48))
    with torch.no_grad():
        out = stack(
            vis,
            text_suffix=suffix,
            schedule=sched,
            pruner_overrides={"div_merge": custom_dm},
        )
    assert out.vision_states.shape == (1, 12, 48)
    assert torch.isfinite(out.hidden_states).all()
    assert build_pruner("div_merge").name == "div_merge"
