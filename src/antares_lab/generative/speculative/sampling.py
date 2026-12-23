"""Exact lossless speculative rejection sampling and analytical distribution verification."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from antares_lab.generative.speculative.config import VerificationStepResult


def logits_to_probs(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Convert raw logits ``[..., V]`` into a normalized float32 probability distribution.

    When ``temperature == 0.0``, returns a deterministic one-hot distribution on
    the argmax token (breaking ties by lowest token index, matching ``torch.argmax``).
    Otherwise applies temperature scaling, optional top-k, and optional nucleus
    (top-p) truncation identically so draft and target distributions remain aligned.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must lie in (0, 1], got {top_p}")

    vocab_size = logits.shape[-1]
    logits_f32 = logits.float()

    if temperature == 0.0:
        argmax_idx = torch.argmax(logits_f32, dim=-1, keepdim=True)
        one_hot = torch.zeros_like(logits_f32)
        one_hot.scatter_(-1, argmax_idx, 1.0)
        return one_hot

    scaled = logits_f32 / float(temperature)

    if top_k is not None and top_k < vocab_size:
        kth_vals = torch.topk(scaled, k=top_k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < kth_vals, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the smallest prefix whose cumulative mass >= top_p (always keep rank 0).
        remove_mask = cumulative_probs - sorted_probs > top_p
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        unsorted = torch.empty_like(sorted_logits)
        unsorted.scatter_(-1, sorted_indices, sorted_logits)
        scaled = unsorted

    return F.softmax(scaled, dim=-1)


def sample_from_probs(
    probs: torch.Tensor,
    *,
    greedy: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a single token index along the last dimension of ``probs``."""
    probs_f32 = probs.float()
    if greedy:
        return torch.argmax(probs_f32, dim=-1)
    # Clamp numerical noise and renormalize for safe multinomial sampling.
    probs_clean = probs_f32.clamp_min(0.0)
    mass = probs_clean.sum(dim=-1, keepdim=True)
    probs_clean = probs_clean / mass.clamp_min(1e-12)
    flat = probs_clean.reshape(-1, probs_clean.shape[-1])
    drawn = torch.multinomial(flat, num_samples=1, generator=generator).squeeze(-1)
    return drawn.reshape(probs_clean.shape[:-1])


def residual_distribution(
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute the exact normalized residual distribution ``norm(max(0, p - q))``.

    In lossless speculative decoding (Leviathan et al., 2023; Chen et al., 2023),
    whenever a draft token drawn from ``q`` is rejected, resampling from
    ``norm(max(0, p - q))`` guarantees the final emitted token distribution
    equals ``p`` identically.

    If ``sum(max(0, p - q)) <= eps`` (which occurs only when ``p == q`` up to
    floating-point precision, where rejection probability is zero), safely falls
    back to ``target_probs`` to prevent NaN division.
    """
    p = target_probs.float()
    q = draft_probs.float()
    if p.shape != q.shape:
        raise ValueError(
            f"target_probs {tuple(p.shape)} and draft_probs {tuple(q.shape)} must match"
        )

    diff = torch.clamp(p - q, min=0.0)
    mass = diff.sum(dim=-1, keepdim=True)
    fallback = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
    normalized = diff / mass.clamp_min(eps)
    return torch.where(mass > eps, normalized, fallback)


def exact_speculative_marginal_distribution(
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Analytically compute the exact single-step marginal distribution emitted by rejection sampling.

    For any distributions ``p`` (target) and ``q`` (draft):
        ``P_emit(x) = q(x) * min(1, p(x) / q(x)) + P_reject * residual(x)``
    where ``P_reject = 1 - sum_y min(p(y), q(y))``.

    This function is useful both for theoretical unit verification (confirming
    ``||P_emit - p||_1 == 0`` across arbitrary/adversarial distributions) and for
    computing the exact expected acceptance probability ``sum_y min(p(y), q(y))``.
    """
    p = target_probs.float()
    q = draft_probs.float()
    if p.shape != q.shape:
        raise ValueError(
            f"target_probs {tuple(p.shape)} and draft_probs {tuple(q.shape)} must match"
        )

    # Normalize inputs defensively.
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
    q = q / q.sum(dim=-1, keepdim=True).clamp_min(eps)

    accept_prob = torch.where(q > 0.0, torch.minimum(torch.ones_like(p), p / q.clamp_min(eps)), 0.0)
    accepted_mass_per_token = q * accept_prob  # == min(p, q)
    total_accept_prob = accepted_mass_per_token.sum(dim=-1, keepdim=True)
    total_reject_prob = (1.0 - total_accept_prob).clamp_min(0.0)
    res_dist = residual_distribution(p, q, eps=eps)
    return accepted_mass_per_token + total_reject_prob * res_dist


def expected_acceptance_rate(
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
) -> torch.Tensor:
    """Exact theoretical single-step acceptance probability ``beta = 1 - TV(p, q) = sum min(p, q)``."""
    p = target_probs.float()
    q = draft_probs.float()
    return torch.minimum(p, q).sum(dim=-1)


def verify_draft_tokens(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    greedy: bool = False,
    generator: torch.Generator | None = None,
    uniform_draws: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> VerificationStepResult:
    """Verify ``K`` drafted tokens against ``K + 1`` target distributions losslessly.

    Args:
        draft_tokens: 1D integer tensor ``[K]`` of candidate tokens drafted sequentially.
        draft_probs: 2D float tensor ``[K, V]`` of draft probabilities ``q_0 .. q_{K-1}``.
        target_probs: 2D float tensor ``[K + 1, V]`` of target probabilities ``p_0 .. p_K``,
            where ``p_i`` verifies ``draft_tokens[i]`` and ``p_K`` supplies the bonus token
            when all ``K`` draft tokens are accepted.
        greedy: If True, uses exact deterministic argmax verification (matches vanilla
            greedy decoding token-for-token).
        generator: Optional ``torch.Generator`` for deterministic stochastic verification.
        uniform_draws: Optional pre-drawn 1D uniform tensor ``[K]`` in ``[0, 1)`` for
            deterministic unit testing of rejection branches.
        eps: Numerical guard against division by zero.

    Returns:
        ``VerificationStepResult`` containing the accepted prefix plus the exact
        correction (or bonus) token — always between ``1`` and ``K + 1`` tokens.
    """
    if draft_tokens.ndim != 1:
        raise ValueError(f"draft_tokens must be 1D [K], got shape {tuple(draft_tokens.shape)}")
    k_steps = int(draft_tokens.shape[0])
    if k_steps < 1:
        raise ValueError("draft_tokens must contain at least 1 token")
    if draft_probs.ndim != 2 or draft_probs.shape[0] != k_steps:
        raise ValueError(
            f"draft_probs must have shape [{k_steps}, V], got {tuple(draft_probs.shape)}"
        )
    if target_probs.ndim != 2 or target_probs.shape[0] != k_steps + 1:
        raise ValueError(
            f"target_probs must have shape [{k_steps + 1}, V], got {tuple(target_probs.shape)}"
        )
    if draft_probs.shape[1] != target_probs.shape[1]:
        raise ValueError(
            f"Vocab size mismatch: draft={draft_probs.shape[1]} vs target={target_probs.shape[1]}"
        )
    if uniform_draws is not None and uniform_draws.shape != (k_steps,):
        raise ValueError(
            f"uniform_draws must have shape ({k_steps},), got {tuple(uniform_draws.shape)}"
        )

    device = draft_tokens.device
    p_all = target_probs.float()
    q_all = draft_probs.float()

    if greedy:
        target_argmax = torch.argmax(p_all, dim=-1).to(dtype=torch.long)
        matches = (draft_tokens == target_argmax[:k_steps]).tolist()
        for i, matched in enumerate(matches):
            if not matched:
                out_tokens = torch.cat(
                    (draft_tokens[:i], target_argmax[i : i + 1]),
                    dim=0,
                ).to(dtype=torch.long, device=device)
                return VerificationStepResult(
                    accepted_tokens=out_tokens,
                    num_drafted=k_steps,
                    num_accepted_draft=i,
                    emitted_count=i + 1,
                    all_accepted=False,
                    bonus_token_used=False,
                    rejection_position=i,
                )

        out_tokens = torch.cat((draft_tokens, target_argmax[k_steps : k_steps + 1]), dim=0).to(
            dtype=torch.long, device=device
        )
        return VerificationStepResult(
            accepted_tokens=out_tokens,
            num_drafted=k_steps,
            num_accepted_draft=k_steps,
            emitted_count=k_steps + 1,
            all_accepted=True,
            bonus_token_used=True,
            rejection_position=None,
        )

    if uniform_draws is None:
        uniform_draws = torch.rand(k_steps, device=device, generator=generator, dtype=torch.float32)

    idx_col = draft_tokens.to(dtype=torch.long).unsqueeze(-1)
    p_tok = p_all[:k_steps].gather(-1, idx_col).squeeze(-1)
    q_tok = q_all[:k_steps].gather(-1, idx_col).squeeze(-1)
    ones = torch.ones_like(p_tok)
    zeros = torch.zeros_like(p_tok)
    ratio_accept = torch.minimum(ones, p_tok / q_tok.clamp_min(eps))
    zero_q_accept = torch.where(p_tok > 0.0, ones, zeros)
    accept_probs = torch.where(q_tok > 0.0, ratio_accept, zero_q_accept)
    accepted_flags = (uniform_draws.to(device=device, dtype=torch.float32) <= accept_probs).tolist()

    for i, accepted_flag in enumerate(accepted_flags):
        if not accepted_flag:
            res_p = residual_distribution(p_all[i], q_all[i], eps=eps)
            correction_tok = sample_from_probs(res_p, greedy=False, generator=generator)
            out_tokens = torch.cat(
                (draft_tokens[:i], correction_tok.view(1).to(dtype=torch.long, device=device)),
                dim=0,
            ).to(dtype=torch.long, device=device)
            return VerificationStepResult(
                accepted_tokens=out_tokens,
                num_drafted=k_steps,
                num_accepted_draft=i,
                emitted_count=i + 1,
                all_accepted=False,
                bonus_token_used=False,
                rejection_position=i,
            )

    # All K drafted tokens accepted -> emit bonus token from p_K!
    bonus_tok = sample_from_probs(p_all[k_steps], greedy=False, generator=generator)
    out_tokens = torch.cat(
        (draft_tokens, bonus_tok.view(1).to(dtype=torch.long, device=device)),
        dim=0,
    ).to(dtype=torch.long, device=device)
    return VerificationStepResult(
        accepted_tokens=out_tokens,
        num_drafted=k_steps,
        num_accepted_draft=k_steps,
        emitted_count=k_steps + 1,
        all_accepted=True,
        bonus_token_used=True,
        rejection_position=None,
    )
