"""PyTorch modules for Native Sparse Attention (NSA): compressor, gating, and 3-branch attention."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from antares_lab.generative.sparse_attention.config import (
    CompressMode,
    NSAConfig,
    NSAOutput,
)
from antares_lab.generative.sparse_attention.ops import (
    _expand_kv_for_gqa,
    _validate_qkv_tensors,
    compute_nsa_sparsity_stats,
    compute_selection_block_indices,
    selected_block_attention,
    sliding_window_attention,
)


class TokenCompressor(nn.Module):
    """Compresses sliding token blocks ``(l, d)`` into coarse block-level KV tokens.

    Implements NSA's learnable block compression operator
    ``phi(X_{i*d : i*d + l} + P_intra)`` with three modes:
      - ``"mlp_residual"`` (default): exact block mean plus a small-initialized learnable
        intra-block positional MLP, preserving key/value geometry at init while allowing
        full end-to-end training from step 1.
      - ``"mlp"``: pure learnable intra-block positional MLP.
      - ``"mean"``: parameter-free exact arithmetic block mean.
    """

    def __init__(
        self,
        head_dim: int,
        block_size: int,
        stride: int,
        *,
        mode: CompressMode = "mlp_residual",
        mlp_hidden_mult: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {head_dim}.")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}.")
        if stride <= 0 or stride > block_size:
            raise ValueError(f"stride ({stride}) must lie in [1, block_size={block_size}].")
        if mode not in ("mlp_residual", "mlp", "mean"):
            raise ValueError(f"Unsupported compress mode: {mode!r}.")

        self.head_dim = head_dim
        self.block_size = block_size
        self.stride = stride
        self.mode = mode

        if mode in ("mlp_residual", "mlp"):
            self.pos_embed: nn.Parameter | None = nn.Parameter(torch.empty(block_size, head_dim))
            nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)

            in_features = block_size * head_dim
            hidden_features = max(head_dim, head_dim * mlp_hidden_mult)
            self.fc1: nn.Linear | None = nn.Linear(in_features, hidden_features, bias=bias)
            self.fc2: nn.Linear | None = nn.Linear(hidden_features, head_dim, bias=bias)
            nn.init.xavier_uniform_(self.fc1.weight)
            if self.fc1.bias is not None:
                nn.init.zeros_(self.fc1.bias)
            if mode == "mlp_residual":
                # Small non-zero init preserves block-mean geometry at init AND enables step-1 grads
                nn.init.normal_(self.fc2.weight, mean=0.0, std=0.01 / math.sqrt(hidden_features))
            else:
                nn.init.xavier_uniform_(self.fc2.weight)
            if self.fc2.bias is not None:
                nn.init.zeros_(self.fc2.bias)
        else:
            self.pos_embed = None
            self.fc1 = None
            self.fc2 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compress ``x`` of shape ``(B, H_kv, S, D_h)`` into ``(B, H_kv, N_cmp, D_h)``."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D (B, H_kv, S, D_h) tensor, got {tuple(x.shape)}.")
        batch, h_kv, seq_len, d_head = x.shape
        if d_head != self.head_dim:
            raise ValueError(f"Expected head_dim={self.head_dim}, got {d_head}.")

        if seq_len < self.block_size:
            return x.new_empty((batch, h_kv, 0, d_head))

        # (B, H_kv, N_cmp, D_h, l) -> (B, H_kv, N_cmp, l, D_h)
        blocks = x.unfold(dimension=2, size=self.block_size, step=self.stride).transpose(-2, -1)
        if self.mode == "mean":
            return blocks.mean(dim=-2)

        assert self.pos_embed is not None and self.fc1 is not None and self.fc2 is not None
        n_cmp = blocks.shape[2]
        positioned = blocks + self.pos_embed.view(1, 1, 1, self.block_size, d_head)
        flat = positioned.reshape(batch, h_kv, n_cmp, self.block_size * d_head)
        delta = self.fc2(F.silu(self.fc1(flat)))
        if self.mode == "mlp_residual":
            return blocks.mean(dim=-2) + delta
        return delta


class BranchGateMLP(nn.Module):
    """Learnable per-token / per-query sigmoid gate across the three NSA branches."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        hidden_dim: int | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        width = hidden_dim if hidden_dim is not None else max(16, in_dim // 2)
        self.fc1 = nn.Linear(in_dim, width, bias=bias)
        self.fc2 = nn.Linear(width, out_dim, bias=bias)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        if self.fc1.bias is not None:
            nn.init.zeros_(self.fc1.bias)
        if self.fc2.bias is not None:
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc2(F.silu(self.fc1(x))))


class NSACoreAttention(nn.Module):
    """Three-branch Native Sparse Attention operating directly on GQA ``(Q, K, V)`` tensors.

    Computes:
      1. Compressed coarse global branch ``o_t^{cmp}`` + probabilities ``p_t^{cmp}``
      2. Selected fine block branch ``o_t^{slc}`` using GQA-shared indices derived from ``p_t^{cmp}``
      3. Sliding window local branch ``o_t^{win}``
      4. Gated fusion ``o_t = g_t^{cmp} o_t^{cmp} + g_t^{slc} o_t^{slc} + g_t^{win} o_t^{win}``
    """

    def __init__(self, config: NSAConfig, *, use_internal_gate: bool = True) -> None:
        super().__init__()
        self.config = config
        d_head = config.resolved_head_dim
        self.scale = 1.0 / math.sqrt(d_head)

        self.k_compressor = TokenCompressor(
            head_dim=d_head,
            block_size=config.compress_block_size,
            stride=config.compress_stride,
            mode=config.compress_mode,
            mlp_hidden_mult=config.compress_mlp_hidden_mult,
            bias=config.bias,
        )
        self.v_compressor = TokenCompressor(
            head_dim=d_head,
            block_size=config.compress_block_size,
            stride=config.compress_stride,
            mode=config.compress_mode,
            mlp_hidden_mult=config.compress_mlp_hidden_mult,
            bias=config.bias,
        )
        self.query_gate: BranchGateMLP | None = (
            BranchGateMLP(
                in_dim=d_head,
                out_dim=3,
                hidden_dim=config.gate_hidden_dim,
                bias=True,
            )
            if use_internal_gate
            else None
        )

    def compress_kv(
        self,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute compressed coarse ``(K^cmp, V^cmp)`` cache for reuse across decode steps."""
        return self.k_compressor(k_src), self.v_compressor(v_src)

    def _compressed_branch(
        self,
        q: torch.Tensor,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
        *,
        compressed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, h_q, s_q, _ = q.shape
        h_kv = k_src.shape[1]
        s_kv = k_src.shape[2]
        group = h_q // h_kv
        q_offset = s_kv - s_q

        if compressed_kv is None:
            k_cmp, v_cmp = self.compress_kv(k_src, v_src)
        else:
            k_cmp, v_cmp = compressed_kv
        n_cmp = k_cmp.shape[2]

        if n_cmp == 0:
            zero_out = torch.zeros_like(q)
            empty_probs = q.new_zeros((batch, h_q, s_q, 0), dtype=torch.float32)
            return zero_out, empty_probs

        k_cmp_exp = _expand_kv_for_gqa(k_cmp, group)
        v_cmp_exp = _expand_kv_for_gqa(v_cmp, group)

        logits = torch.matmul(q, k_cmp_exp.transpose(-2, -1)).float() * self.scale
        device = q.device
        cmp_end_pos = (
            torch.arange(n_cmp, device=device, dtype=torch.long) * self.config.compress_stride
            + self.config.compress_block_size
            - 1
        )
        q_pos = (q_offset + torch.arange(s_q, device=device, dtype=torch.long))[:, None]
        cmp_valid = cmp_end_pos[None, :] <= q_pos  # (S_q, N_cmp)
        has_any = cmp_valid.any(dim=-1, keepdim=True)  # (S_q, 1)

        safe_logits = torch.where(
            has_any[None, None, :, :],
            logits.masked_fill(~cmp_valid[None, None, :, :], float("-inf")),
            torch.zeros_like(logits),
        )
        p_cmp = F.softmax(safe_logits, dim=-1) * has_any[None, None, :, :].to(logits.dtype)
        p_attn = (
            F.dropout(p_cmp, p=self.config.dropout, training=True)
            if (self.training and self.config.dropout > 0.0)
            else p_cmp
        )
        out_cmp = torch.matmul(p_attn.to(q.dtype), v_cmp_exp)
        return out_cmp, p_cmp

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        k_cmp_src: torch.Tensor | None = None,
        v_cmp_src: torch.Tensor | None = None,
        k_win_src: torch.Tensor | None = None,
        v_win_src: torch.Tensor | None = None,
        compressed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        gates: torch.Tensor | None = None,
        return_details: bool = False,
    ) -> NSAOutput:
        """Run three-branch NSA over ``q: (B, H_q, S_q, D_h)`` and ``k, v: (B, H_kv, S_kv, D_h)``."""
        batch, h_q, h_kv, s_q, s_kv, d_head = _validate_qkv_tensors(q, k, v)
        if (
            h_q != self.config.num_heads
            or h_kv != self.config.num_kv_heads
            or d_head != self.config.resolved_head_dim
        ):
            raise ValueError(
                f"Input head geometry (H_q={h_q}, H_kv={h_kv}, D_h={d_head}) does not match "
                f"NSAConfig (H_q={self.config.num_heads}, H_kv={self.config.num_kv_heads}, "
                f"D_h={self.config.resolved_head_dim})."
            )

        k_cmp_in = k if k_cmp_src is None else k_cmp_src
        v_cmp_in = v if v_cmp_src is None else v_cmp_src
        k_win_in = k if k_win_src is None else k_win_src
        v_win_in = v if v_win_src is None else v_win_src
        _validate_qkv_tensors(q, k_cmp_in, v_cmp_in)
        _validate_qkv_tensors(q, k_win_in, v_win_in)

        drop_p = self.config.dropout if self.training else 0.0

        # Branch 1: Compressed coarse global attention
        out_cmp, p_cmp = self._compressed_branch(q, k_cmp_in, v_cmp_in, compressed_kv=compressed_kv)

        # Branch 2: GQA-shared block selection derived from compression attention scores
        sel_idx, sel_valid, _ = compute_selection_block_indices(
            compression_probs=p_cmp,
            seq_len=s_kv,
            compress_block_size=self.config.compress_block_size,
            compress_stride=self.config.compress_stride,
            select_block_size=self.config.select_block_size,
            num_selected_blocks=self.config.num_selected_blocks,
            num_initial_blocks=self.config.num_initial_blocks,
            num_local_blocks=self.config.num_local_blocks,
            num_kv_heads=h_kv,
        )
        out_slc = selected_block_attention(
            q,
            k,
            v,
            sel_idx,
            sel_valid,
            select_block_size=self.config.select_block_size,
            scale=self.scale,
            query_chunk_size=self.config.query_chunk_size,
            dropout_p=drop_p,
        )

        # Branch 3: Local sliding window attention
        out_win = sliding_window_attention(
            q,
            k_win_in,
            v_win_in,
            window_size=self.config.window_size,
            scale=self.scale,
            dropout_p=drop_p,
        )

        # Learnable gate fusion
        if gates is None:
            if self.query_gate is None:
                raise ValueError(
                    "gates must be supplied when NSACoreAttention is constructed with "
                    "use_internal_gate=False."
                )
            branch_gates = self.query_gate(q).to(q.dtype)
        else:
            if gates.shape != (batch, h_q, s_q, 3):
                raise ValueError(
                    f"Expected gates shape {(batch, h_q, s_q, 3)}, got {tuple(gates.shape)}."
                )
            branch_gates = gates.to(device=q.device, dtype=q.dtype)

        fused = (
            branch_gates[..., 0:1] * out_cmp
            + branch_gates[..., 1:2] * out_slc
            + branch_gates[..., 2:3] * out_win
        )

        if not return_details:
            return NSAOutput(output=fused)

        return NSAOutput(
            output=fused,
            gates=branch_gates,
            branch_outputs={
                "compressed": out_cmp,
                "selected": out_slc,
                "sliding": out_win,
            },
            selected_block_indices=sel_idx,
            selected_valid_mask=sel_valid,
            compression_probs=p_cmp,
            sparsity_stats=compute_nsa_sparsity_stats(s_kv, self.config),
        )


class NativeSparseAttention(nn.Module):
    """Drop-in Transformer self-attention layer implementing three-branch NSA.

    Supports both:
      - ``use_branch_specific_kv=True`` (NSA paper default): independent KV projections
        for compressed, selected, and sliding-window branches to prevent local-shortcut
        gradient interference.
      - ``use_branch_specific_kv=False``: shared GQA KV projections across all branches
        for minimum parameter and KV-cache overhead.
    """

    def __init__(self, config: NSAConfig) -> None:
        super().__init__()
        self.config = config
        d_model = config.hidden_dim
        h_q = config.num_heads
        h_kv = config.num_kv_heads
        d_head = config.resolved_head_dim

        self.q_proj = nn.Linear(d_model, h_q * d_head, bias=config.bias)
        if config.use_branch_specific_kv:
            self.k_cmp_proj: nn.Linear | None = nn.Linear(d_model, h_kv * d_head, bias=config.bias)
            self.v_cmp_proj: nn.Linear | None = nn.Linear(d_model, h_kv * d_head, bias=config.bias)
            self.k_slc_proj: nn.Linear | None = nn.Linear(d_model, h_kv * d_head, bias=config.bias)
            self.v_slc_proj: nn.Linear | None = nn.Linear(d_model, h_kv * d_head, bias=config.bias)
            self.k_win_proj: nn.Linear | None = nn.Linear(d_model, h_kv * d_head, bias=config.bias)
            self.v_win_proj: nn.Linear | None = nn.Linear(d_model, h_kv * d_head, bias=config.bias)
            self.k_proj: nn.Linear | None = None
            self.v_proj: nn.Linear | None = None
        else:
            self.k_proj = nn.Linear(d_model, h_kv * d_head, bias=config.bias)
            self.v_proj = nn.Linear(d_model, h_kv * d_head, bias=config.bias)
            self.k_cmp_proj = None
            self.v_cmp_proj = None
            self.k_slc_proj = None
            self.v_slc_proj = None
            self.k_win_proj = None
            self.v_win_proj = None

        self.gate_mlp = BranchGateMLP(
            in_dim=d_model,
            out_dim=3 * h_q,
            hidden_dim=config.gate_hidden_dim,
            bias=True,
        )
        self.core = NSACoreAttention(config, use_internal_gate=False)
        self.o_proj = nn.Linear(h_q * d_head, d_model, bias=config.bias)

    def _project_heads(self, proj: torch.Tensor, num_heads: int) -> torch.Tensor:
        batch, seq_len, _ = proj.shape
        d_head = self.config.resolved_head_dim
        return proj.view(batch, seq_len, num_heads, d_head).transpose(1, 2).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_details: bool = False,
    ) -> NSAOutput:
        """Apply Native Sparse Attention to hidden states ``x`` of shape ``(B, S, D)``."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D (B, S, D) hidden states, got {tuple(x.shape)}.")
        batch, seq_len, d_model = x.shape
        if d_model != self.config.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.config.hidden_dim}, got {d_model}.")

        h_q = self.config.num_heads
        h_kv = self.config.num_kv_heads

        q = self._project_heads(self.q_proj(x), h_q)
        gates = self.gate_mlp(x).view(batch, seq_len, h_q, 3).transpose(1, 2).contiguous()

        if self.config.use_branch_specific_kv:
            assert (
                self.k_cmp_proj is not None
                and self.v_cmp_proj is not None
                and self.k_slc_proj is not None
                and self.v_slc_proj is not None
                and self.k_win_proj is not None
                and self.v_win_proj is not None
            )
            k_cmp = self._project_heads(self.k_cmp_proj(x), h_kv)
            v_cmp = self._project_heads(self.v_cmp_proj(x), h_kv)
            k_slc = self._project_heads(self.k_slc_proj(x), h_kv)
            v_slc = self._project_heads(self.v_slc_proj(x), h_kv)
            k_win = self._project_heads(self.k_win_proj(x), h_kv)
            v_win = self._project_heads(self.v_win_proj(x), h_kv)
            core_out = self.core(
                q,
                k_slc,
                v_slc,
                k_cmp_src=k_cmp,
                v_cmp_src=v_cmp,
                k_win_src=k_win,
                v_win_src=v_win,
                gates=gates,
                return_details=return_details,
            )
        else:
            assert self.k_proj is not None and self.v_proj is not None
            k = self._project_heads(self.k_proj(x), h_kv)
            v = self._project_heads(self.v_proj(x), h_kv)
            core_out = self.core(
                q,
                k,
                v,
                gates=gates,
                return_details=return_details,
            )

        merged = (
            core_out.output.transpose(1, 2)
            .contiguous()
            .view(batch, seq_len, h_q * self.config.resolved_head_dim)
        )
        projected = self.o_proj(merged)

        return NSAOutput(
            output=projected,
            gates=core_out.gates,
            branch_outputs=core_out.branch_outputs,
            selected_block_indices=core_out.selected_block_indices,
            selected_valid_mask=core_out.selected_valid_mask,
            compression_probs=core_out.compression_probs,
            sparsity_stats=core_out.sparsity_stats,
        )


NSA_PRESETS: dict[str, dict[str, Any]] = {
    "nsa": {
        "compress_block_size": 32,
        "compress_stride": 16,
        "select_block_size": 64,
        "num_selected_blocks": 16,
        "num_initial_blocks": 1,
        "num_local_blocks": 2,
        "window_size": 512,
        "use_branch_specific_kv": True,
    },
    "nsa_shared_kv": {
        "compress_block_size": 32,
        "compress_stride": 16,
        "select_block_size": 64,
        "num_selected_blocks": 16,
        "num_initial_blocks": 1,
        "num_local_blocks": 2,
        "window_size": 512,
        "use_branch_specific_kv": False,
    },
    "nsa_compact": {
        "compress_block_size": 16,
        "compress_stride": 8,
        "select_block_size": 32,
        "num_selected_blocks": 6,
        "num_initial_blocks": 1,
        "num_local_blocks": 2,
        "window_size": 128,
        "use_branch_specific_kv": True,
    },
}


def build_sparse_attention(preset: str = "nsa", **overrides: Any) -> NativeSparseAttention:
    """Construct a :class:`NativeSparseAttention` module from a named preset."""
    if preset not in NSA_PRESETS:
        known = ", ".join(sorted(NSA_PRESETS.keys()))
        raise ValueError(f"Unknown sparse attention preset {preset!r}. Expected one of: {known}.")
    params = {**NSA_PRESETS[preset], **overrides}
    return NativeSparseAttention(NSAConfig(**params))
