"""Compact decoder-only Causal Transformer for Generative Recommendation & GRPO.

Implements RMSNorm + Multi-Head Causal Self-Attention + SwiGLU FFN over the unified
``RecVocab`` token space (history Semantic IDs, structured ``<THINK>`` reasoning tokens,
and target Semantic IDs). Supports:
  - Masked next-token SFT loss (``compute_sft_loss``),
  - Batched per-token log-probability & entropy evaluation (``evaluate_sequence_log_probs``)
    for ``antares_lab.decision.GRPOOptimizer``,
  - Prompt formatting and left-padding utilities for batched rollouts and decoding.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from antares_lab.rec_agent.datasets import UserSession
from antares_lab.rec_agent.rq_vae import SemanticIDIndex
from antares_lab.rec_agent.trie import RecVocab


@dataclass(frozen=True)
class RecModelConfig:
    """Architecture hyperparameters for ``GenerativeRecTransformer``."""

    vocab_size: int
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 3
    ffn_mult: float = 2.5
    max_seq_len: int = 96
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be > 0, got {self.vocab_size}.")
        if self.d_model <= 0 or self.n_heads <= 0 or self.n_layers <= 0:
            raise ValueError("d_model, n_heads, and n_layers must be positive.")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.max_seq_len < 8:
            raise ValueError(f"max_seq_len must be >= 8, got {self.max_seq_len}.")


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight


class SwiGLUFFN(nn.Module):
    """Gated SwiGLU feed-forward sublayer."""

    def __init__(self, d_model: int, ffn_mult: float = 2.5, dropout: float = 0.0) -> None:
        super().__init__()
        raw_hidden = round(d_model * ffn_mult)
        hidden_dim = max(16, ((raw_hidden + 15) // 16) * 16)
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with padding-safe attention masking."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # PyTorch MPS SDPA kernel does not support non-zero attention dropout
        drop_p = self.dropout_p if (self.training and q.device.type != "mps") else 0.0
        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop_p)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False, dropout_p=drop_p
            )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class RecTransformerBlock(nn.Module):
    """Pre-norm decoder block combining RMSNorm, causal attention, and SwiGLU FFN."""

    def __init__(self, config: RecModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config.d_model, config.n_heads, dropout=config.dropout)
        self.norm2 = RMSNorm(config.d_model)
        self.ffn = SwiGLUFFN(config.d_model, ffn_mult=config.ffn_mult, dropout=config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.resid_drop(self.attn(self.norm1(x), attn_mask=attn_mask))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


class GenerativeRecTransformer(nn.Module):
    """Causal generative recommendation Transformer over reasoning + Semantic ID tokens."""

    def __init__(self, config: RecModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([RecTransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Tie output projection to token embeddings for parameter efficiency
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _build_causal_pad_mask(
        attention_mask: torch.Tensor,
        seq_len: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build an additive ``(B, 1, T, T)`` causal + key-padding mask safe against NaN rows."""
        device = attention_mask.device
        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        key_ok = attention_mask.bool().unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
        eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
        allow = (causal.unsqueeze(0).unsqueeze(0) & key_ok) | eye
        mask = torch.zeros(allow.shape, dtype=dtype, device=device)
        return mask.masked_fill(~allow, -1e9)

    def forward_with_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute next-token logits ``(B, T, V)`` and final hidden states ``(B, T, D)``."""
        _bsz, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            input_ids = input_ids[:, -self.config.max_seq_len :]
            if attention_mask is not None:
                attention_mask = attention_mask[:, -self.config.max_seq_len :]
            seq_len = self.config.max_seq_len

        pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
        x = self.emb_drop(self.tok_emb(input_ids) + self.pos_emb(pos).unsqueeze(0))

        attn_mask: torch.Tensor | None = None
        if attention_mask is not None and not bool(attention_mask.bool().all().item()):
            attn_mask = self._build_causal_pad_mask(attention_mask, seq_len, x.dtype)

        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)

        hidden = self.final_norm(x)
        return self.lm_head(hidden), hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute next-token logits of shape ``(B, T, V)``."""
        logits, _ = self.forward_with_hidden(input_ids, attention_mask=attention_mask)
        return logits

    def compute_sft_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        *,
        label_smoothing: float = 0.0,
    ) -> torch.Tensor:
        """Compute shifted next-token cross-entropy loss over positions with ``loss_mask == 1``.

        Args:
            input_ids: Full sequences ``(B, T)`` containing prompt + target tokens.
            attention_mask: Binary non-padding mask ``(B, T)``.
            loss_mask: Binary mask ``(B, T)`` marking target tokens to supervise (aligned with
                ``input_ids``; internally shifted by 1 for autoregressive next-token prediction).
            label_smoothing: Optional cross-entropy label smoothing factor in ``[0, 1)``.
        """
        logits = self.forward(
            input_ids[:, :-1], attention_mask=attention_mask[:, :-1]
        )  # (B, T-1, V)
        targets = input_ids[:, 1:]  # (B, T-1)
        shift_mask = loss_mask[:, 1:].float()  # (B, T-1)

        token_losses = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
            label_smoothing=label_smoothing,
        ).view_as(targets)

        denom = shift_mask.sum().clamp_min(1.0)
        return (token_losses * shift_mask).sum() / denom

    def evaluate_sequence_log_probs(
        self,
        prompt_ids: torch.Tensor,
        response_ids: torch.Tensor,
        prompt_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact per-token log-probs and policy entropies for GRPO response groups.

        Args:
            prompt_ids: Left-padded prompt token IDs, shape ``(B, P)``.
            response_ids: Generated SID token IDs, shape ``(B, G, R)``.
            prompt_mask: Optional binary prompt mask ``(B, P)`` (1=valid, 0=pad).

        Returns:
            Tuple ``(log_probs, entropies)``, each of shape ``(B, G, R)`` in float32.
        """
        bsz, group_size, resp_len = response_ids.shape
        prompt_len = prompt_ids.shape[1]
        total = bsz * group_size

        p_exp = (
            prompt_ids.unsqueeze(1).expand(bsz, group_size, prompt_len).reshape(total, prompt_len)
        )
        r_flat = response_ids.reshape(total, resp_len)
        full_ids = torch.cat([p_exp, r_flat], dim=1)  # (B*G, P+R)

        if prompt_mask is not None:
            pm_exp = (
                prompt_mask.unsqueeze(1)
                .expand(bsz, group_size, prompt_len)
                .reshape(total, prompt_len)
            )
            rm_ones = torch.ones((total, resp_len), dtype=pm_exp.dtype, device=pm_exp.device)
            full_mask: torch.Tensor | None = torch.cat([pm_exp, rm_ones], dim=1)
        else:
            full_mask = None

        # Predict positions [P-1 .. P+R-2] -> targets are response_ids[:, 0 .. R-1]
        logits = self.forward(
            full_ids[:, :-1], attention_mask=None if full_mask is None else full_mask[:, :-1]
        )
        resp_logits = logits[
            :, prompt_len - 1 : prompt_len - 1 + resp_len, :
        ].float()  # (B*G, R, V)

        log_probs_all = F.log_softmax(resp_logits, dim=-1)
        probs_all = log_probs_all.exp()
        entropies = -(probs_all * log_probs_all).sum(dim=-1)  # (B*G, R)
        chosen_lp = log_probs_all.gather(dim=-1, index=r_flat.unsqueeze(-1)).squeeze(-1)  # (B*G, R)

        return (
            chosen_lp.view(bsz, group_size, resp_len),
            entropies.view(bsz, group_size, resp_len),
        )


def build_session_prompt(
    history_item_ids: Sequence[int],
    sid_index: SemanticIDIndex,
    vocab: RecVocab,
    *,
    think_tokens: Sequence[int] | None = None,
    max_history: int = 6,
) -> list[int]:
    """Serialize user history SIDs and optional ``<THINK>`` reasoning trace into a prompt."""
    tokens: list[int] = [vocab.bos_id]
    recent = list(history_item_ids)[-max_history:]
    for idx, item_id in enumerate(recent):
        raw_sid = sid_index.item_to_sid.get(int(item_id))
        if raw_sid is None:
            continue
        if idx > 0:
            tokens.append(vocab.sep_id)
        tokens.extend(vocab.encode_sid(raw_sid))

    if think_tokens:
        tokens.extend(int(t) for t in think_tokens)

    tokens.append(vocab.rec_id)
    return tokens


def build_default_think_tokens(
    session: UserSession,
    vocab: RecVocab,
    *,
    include_secondary: bool = False,
    strict_constraints: bool = False,
) -> list[int]:
    """Build structured ``<THINK>...</THINK>`` control tokens describing session context."""
    toks = [
        vocab.think_start_id,
        vocab.intent_token(session.intent_mode),
        vocab.budget_token(session.budget_tier),
        vocab.category_token(session.primary_category),
    ]
    if include_secondary:
        toks.append(vocab.category_token(session.secondary_category))
    toks.append(vocab.constraint_token(strict_constraints))
    toks.append(vocab.think_end_id)
    return toks


def left_pad_sequences(
    sequences: Sequence[Sequence[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad variable-length prompt sequences to ``(B, P_max)`` with matching mask."""
    max_len = max(len(seq) for seq in sequences)
    bsz = len(sequences)
    ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for row_idx, seq in enumerate(sequences):
        n = len(seq)
        ids[row_idx, max_len - n :] = torch.tensor(list(seq), dtype=torch.long)
        mask[row_idx, max_len - n :] = 1
    return ids.to(device), mask.to(device)
