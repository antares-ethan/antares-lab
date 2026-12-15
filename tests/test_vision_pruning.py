"""Comprehensive tests for multimodal vision token pruning, residual merging, and HF hook."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from antares_lab.core import is_mps_available, seed_everything
from antares_lab.generative.vision_token_pruning import (
    AttentionSaliencyPruner,
    BaseVisionTokenPruner,
    DivMergePruner,
    HuggingFaceVisionPrunerHook,
    NormSaliencyPruner,
    TokenBudget,
    UniformStridePruner,
    build_pruner,
    evaluate_representation_fidelity,
    generate_structured_visual_scene,
)

ALL_PRUNER_NAMES = ["uniform_stride", "norm_saliency", "attention_saliency", "div_merge"]


def test_token_budget_validation_and_resolution() -> None:
    assert TokenBudget(1.0).resolve_num_tokens(576) == 576
    assert TokenBudget(0.5).resolve_num_tokens(576) == 288
    assert TokenBudget(0.01, min_tokens=4).resolve_num_tokens(100) == 4
    assert TokenBudget(0.8, max_tokens=50).resolve_num_tokens(100) == 50
    assert TokenBudget(0.5, min_tokens=10).resolve_num_tokens(5) == 5

    with pytest.raises(ValueError, match="keep_ratio"):
        TokenBudget(0.0)
    with pytest.raises(ValueError, match="keep_ratio"):
        TokenBudget(1.2)
    with pytest.raises(ValueError, match="min_tokens"):
        TokenBudget(0.5, min_tokens=0)
    with pytest.raises(ValueError, match="max_tokens"):
        TokenBudget(0.5, min_tokens=8, max_tokens=4)


@pytest.mark.parametrize("name", ALL_PRUNER_NAMES)
@pytest.mark.parametrize("keep_ratio", [1.0, 0.75, 0.50, 0.25])
def test_all_strategies_invariants_and_shapes(name: str, keep_ratio: float) -> None:
    seed_everything(7)
    pruner: BaseVisionTokenPruner = build_pruner(name)
    batch_size, grid = 2, 12
    seq_len, hidden_dim = grid * grid, 64
    tokens = torch.randn((batch_size, seq_len, hidden_dim))
    attn_4d = torch.rand((batch_size, 4, 3, seq_len))
    budget = TokenBudget(keep_ratio=keep_ratio)

    out = pruner.prune(
        tokens,
        budget,
        attention_scores=attn_4d,
        spatial_shape=(grid, grid),
    )
    expected_k = budget.resolve_num_tokens(seq_len)

    assert out.tokens.shape == (batch_size, expected_k, hidden_dim)
    assert out.kept_indices.shape == (batch_size, expected_k)
    assert out.token_weights.shape == (batch_size, expected_k)
    assert torch.isfinite(out.tokens).all()
    assert torch.isfinite(out.token_weights).all()
    assert (out.token_weights >= 1.0 - 1e-6).all()

    # Kept indices must be strictly sorted ascending and unique within [0, N)
    for b in range(batch_size):
        idx = out.kept_indices[b]
        assert int(idx.min()) >= 0
        assert int(idx.max()) < seq_len
        if expected_k > 1:
            assert (idx[1:] > idx[:-1]).all()

    # Verify merge_map maps every kept anchor to its exact output slot 0..K-1
    assert out.merge_map is not None
    assert out.merge_map.shape == (batch_size, seq_len)
    for b in range(batch_size):
        gathered_slots = out.merge_map[b, out.kept_indices[b]]
        assert torch.equal(gathered_slots, torch.arange(expected_k))


@pytest.mark.parametrize("name", ALL_PRUNER_NAMES)
def test_edge_cases_zero_norm_and_single_token(name: str) -> None:
    pruner = build_pruner(name)

    # Single token sequence (N=1)
    x1 = torch.randn((1, 1, 32))
    out1 = pruner.prune(x1, TokenBudget(0.5))
    assert out1.tokens.shape == (1, 1, 32)
    assert torch.isfinite(out1.tokens).all()

    # Zero-norm tokens mixed with normal tokens (must never emit NaN/Inf)
    x_zero = torch.zeros((2, 16, 32))
    x_zero[:, :4, :] = torch.randn((2, 4, 32))
    out_z = pruner.prune(x_zero, TokenBudget(0.5), attention_scores=None)
    assert out_z.tokens.shape == (2, 8, 32)
    assert torch.isfinite(out_z.tokens).all()
    assert torch.isfinite(out_z.token_weights).all()


def test_div_merge_residual_weight_normalization_exactness() -> None:
    """When pruned tokens are exact copies of an anchor, normalized residual merge is exact."""
    seed_everything(99)
    anchor_a = torch.randn((1, 1, 32))
    anchor_b = -anchor_a  # Opposite direction, cos = -1.0
    # 6 copies of anchor_a + 6 copies of anchor_b -> 12 tokens compressed to 2 anchors
    tokens = torch.cat([anchor_a.repeat(1, 6, 1), anchor_b.repeat(1, 6, 1)], dim=1)
    pruner = DivMergePruner(
        saliency_weight=0.2,
        merge_threshold=0.5,
        merge_alpha=1.0,
        diversity_block_size=1,
    )
    out = pruner.prune(tokens, TokenBudget(keep_ratio=2 / 12))

    assert out.tokens.shape == (1, 2, 32)
    # Each cluster of 6 identical vectors should merge 5 redundant tokens into 1 anchor -> weight 6.0
    assert torch.allclose(out.token_weights.sum(), torch.tensor(12.0), atol=1e-4)
    assert (out.token_weights >= 5.99).all()
    # Normalized weighted average of identical vectors equals the exact vector
    cos_0 = F.cosine_similarity(out.tokens[0, 0], anchor_a[0, 0], dim=0).abs()
    cos_1 = F.cosine_similarity(out.tokens[0, 1], anchor_b[0, 0], dim=0).abs()
    assert float(cos_0) > 0.9999
    assert float(cos_1) > 0.9999


def test_div_merge_threshold_blocks_orthogonal_noise_merging() -> None:
    """Orthogonal pruned tokens (cos == 0 < merge_threshold) must NOT corrupt anchors."""
    eye = torch.eye(16).unsqueeze(0)  # 16 mutually orthogonal unit vectors, (1, 16, 16)
    pruner = DivMergePruner(merge_threshold=0.5, merge_alpha=1.0, diversity_block_size=1)
    out = pruner.prune(eye, TokenBudget(keep_ratio=0.5))

    assert out.tokens.shape == (1, 8, 16)
    # Zero tokens should be merged since all off-diagonal cosine similarities are 0.0 < 0.5
    assert torch.allclose(out.token_weights, torch.ones_like(out.token_weights))
    assert out.stats["merged_tokens_avg"] == 0.0
    assert out.merge_map is not None
    assert int((out.merge_map == -1).sum().item()) == 8


def test_div_merge_outperforms_pure_pruning_on_structured_scene() -> None:
    """DivMerge must substantially outperform pure Attention/Norm pruning at 50%-75% reduction."""
    scene = generate_structured_visual_scene(
        batch_size=1,
        grid_size=16,
        hidden_dim=128,
        num_probe_queries=20,
        seed=42,
        device="cpu",
        dtype=torch.float32,
    )
    budget = TokenBudget(keep_ratio=0.25)

    att_out = AttentionSaliencyPruner().prune(
        scene.tokens, budget, attention_scores=scene.attention_scores
    )
    norm_out = NormSaliencyPruner().prune(scene.tokens, budget)
    uni_out = UniformStridePruner().prune(scene.tokens, budget, spatial_shape=scene.spatial_shape)
    dm_out = DivMergePruner().prune(scene.tokens, budget, attention_scores=scene.attention_scores)

    att_fid = evaluate_representation_fidelity(
        scene.tokens,
        att_out.tokens,
        att_out.kept_indices,
        att_out.token_weights,
        scene.probe_queries,
        scene.foreground_mask,
        use_proportional_attention=False,
    )
    norm_fid = evaluate_representation_fidelity(
        scene.tokens,
        norm_out.tokens,
        norm_out.kept_indices,
        norm_out.token_weights,
        scene.probe_queries,
        scene.foreground_mask,
        use_proportional_attention=False,
    )
    uni_fid = evaluate_representation_fidelity(
        scene.tokens,
        uni_out.tokens,
        uni_out.kept_indices,
        uni_out.token_weights,
        scene.probe_queries,
        scene.foreground_mask,
        use_proportional_attention=False,
    )
    dm_fid = evaluate_representation_fidelity(
        scene.tokens,
        dm_out.tokens,
        dm_out.kept_indices,
        dm_out.token_weights,
        scene.probe_queries,
        scene.foreground_mask,
        use_proportional_attention=True,
    )

    assert dm_fid.pooled_cosine_sim > att_fid.pooled_cosine_sim + 0.15
    assert dm_fid.pooled_cosine_sim > norm_fid.pooled_cosine_sim + 0.10
    assert dm_fid.query_attn_cosine_sim > att_fid.query_attn_cosine_sim + 0.05
    assert dm_fid.foreground_recall > uni_fid.foreground_recall + 0.25


@pytest.mark.skipif(not is_mps_available(), reason="Apple Silicon MPS backend not available")
@pytest.mark.parametrize("name", ALL_PRUNER_NAMES)
def test_mps_cpu_parity(name: str) -> None:
    """Verify numerical parity and finite outputs between Apple Silicon MPS and CPU."""
    scene_cpu = generate_structured_visual_scene(
        batch_size=1,
        grid_size=16,
        hidden_dim=128,
        seed=42,
        device="cpu",
        dtype=torch.float32,
    )
    pruner = build_pruner(name)
    budget = TokenBudget(keep_ratio=0.50)

    out_cpu = pruner.prune(
        scene_cpu.tokens,
        budget,
        attention_scores=scene_cpu.attention_scores,
        spatial_shape=scene_cpu.spatial_shape,
    )
    out_mps = pruner.prune(
        scene_cpu.tokens.to("mps"),
        budget,
        attention_scores=scene_cpu.attention_scores.to("mps"),
        spatial_shape=scene_cpu.spatial_shape,
    )

    assert out_mps.tokens.device.type == "mps"
    assert out_mps.tokens.shape == out_cpu.tokens.shape
    assert torch.isfinite(out_mps.tokens).all()
    assert torch.isfinite(out_mps.token_weights).all()

    # Compare global weighted representation parity between CPU and MPS
    w_cpu = out_cpu.token_weights / out_cpu.token_weights.sum(dim=-1, keepdim=True)
    w_mps = out_mps.token_weights.cpu() / out_mps.token_weights.cpu().sum(dim=-1, keepdim=True)
    rep_cpu = (out_cpu.tokens * w_cpu.unsqueeze(-1)).sum(dim=1)
    rep_mps = (out_mps.tokens.cpu() * w_mps.unsqueeze(-1)).sum(dim=1)
    cos = float(F.cosine_similarity(rep_cpu, rep_mps, dim=-1).mean().item())
    assert cos > 0.999


@dataclass
class _MockHFOutput:
    last_hidden_state: torch.Tensor
    pooler_output: torch.Tensor


class _MockVisionTower(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.proj = nn.Linear(32, 32, bias=False)

    def forward(self, x: torch.Tensor) -> object:
        y = self.proj(x)
        if self.mode == "tensor":
            return y
        if self.mode == "tuple":
            return (y, y.mean(dim=1))
        return _MockHFOutput(last_hidden_state=y, pooler_output=y[:, 0])


@pytest.mark.parametrize("mode", ["tensor", "tuple", "hf_output"])
def test_huggingface_vision_pruner_hook_all_output_types(mode: str) -> None:
    seed_everything(11)
    tower = _MockVisionTower(mode)
    x = torch.randn((2, 65, 32))  # 1 [CLS] prefix + 64 spatial patches
    hook = HuggingFaceVisionPrunerHook(
        DivMergePruner(),
        TokenBudget(keep_ratio=0.5),
        preserve_prefix_tokens=1,
        spatial_shape=(8, 8),
    )

    with hook.attach(tower):
        hook.set_attention_scores(torch.rand((2, 65)))
        out = tower(x)

    if mode == "tensor":
        assert isinstance(out, torch.Tensor)
        pruned_tensor = out
    elif mode == "tuple":
        assert isinstance(out, tuple)
        pruned_tensor = out[0]
    else:
        assert isinstance(out, _MockHFOutput)
        pruned_tensor = out.last_hidden_state

    # 1 preserved [CLS] + 32 kept spatial anchors = 33 tokens
    assert pruned_tensor.shape == (2, 33, 32)
    assert hook.last_output is not None
    assert hook.last_output.tokens.shape == (2, 33, 32)

    # After context exit (detach), module returns full uncompressed 65 tokens again
    full_out = tower(x)
    full_tensor = (
        full_out
        if mode == "tensor"
        else full_out[0]
        if mode == "tuple"
        else full_out.last_hidden_state
    )
    assert full_tensor.shape == (2, 65, 32)
