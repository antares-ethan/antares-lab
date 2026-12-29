"""Differential numerical equivalence verification and Arbor-style verifier-gated search.

Implements:
  1. :class:`KernelEquivalenceVerifier`: Multi-regime differential verifier comparing
     candidate fused attention / Sink-KIVI kernels against high-precision references
     across adversarial shapes, extreme logit spikes, zero-variance quantization groups,
     DivMerge token weights, backward gradients, and cross-kernel Top-1 divergence checks
     (inspired by LARK, Volta, and *The Integer Alibi*).
  2. :class:`ArborKernelSearchOptimizer`: Verifier-gated structured optimization-tree
     search with UCB1 bandit selection over :class:`FusedAttentionSchedule` (inspired by
     Arbor and TritonForge). Every candidate must clear static Triton linting AND live
     numerical equivalence before receiving a performance reward (zero reward hacking).
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from antares_lab.generative.kv_quant.attention import (
    QuantizedKVCache,
    decode_attention_with_kv_cache,
)
from antares_lab.generative.kv_quant.quantizer import AsymmetricKVQuantizer, KVQuantConfig
from antares_lab.kernels.fused_sink_kivi import (
    fused_online_sdpa,
    fused_sink_kivi_decode_attention,
)
from antares_lab.kernels.specs import (
    FusedAttentionSchedule,
    HardwareProfile,
    QuantBits,
    RooflineEstimate,
    estimate_fused_attention_roofline,
    get_hardware_profile,
)
from antares_lab.kernels.triton_codegen import (
    TritonLintReport,
    synthesize_triton_sink_kivi_kernel,
)


@dataclass(frozen=True)
class EquivalenceTolerances:
    """Numerical tolerance gates for forward outputs, gradients, and argmax stability."""

    max_abs_err: float = 1e-4
    rel_l2_err: float = 1e-4
    min_cosine_sim: float = 0.9999
    grad_max_abs_err: float = 5e-4
    grad_rel_l2_err: float = 5e-4
    require_argmax_match: bool = True

    @classmethod
    def for_dtype(cls, dtype: torch.dtype) -> EquivalenceTolerances:
        if dtype == torch.float32:
            return cls(
                max_abs_err=1e-4,
                rel_l2_err=1e-4,
                min_cosine_sim=0.99995,
                grad_max_abs_err=5e-4,
                grad_rel_l2_err=5e-4,
                require_argmax_match=True,
            )
        # FP16 / BF16 tolerances reflect reduced mantissa precision while remaining strict.
        return cls(
            max_abs_err=1.5e-2,
            rel_l2_err=1.5e-2,
            min_cosine_sim=0.999,
            grad_max_abs_err=3e-2,
            grad_rel_l2_err=3e-2,
            require_argmax_match=True,
        )


@dataclass(frozen=True)
class EquivalenceCaseResult:
    """Detailed verification outcome for a single differential test case."""

    name: str
    passed: bool
    max_abs_err: float
    rel_l2_err: float
    cosine_sim: float
    nan_inf_free: bool
    argmax_match_rate: float
    grad_checked: bool = False
    grad_max_abs_err: float | None = None
    grad_rel_l2_err: float | None = None
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "passed": self.passed,
            "max_abs_err": self.max_abs_err,
            "rel_l2_err": self.rel_l2_err,
            "cosine_sim": self.cosine_sim,
            "nan_inf_free": self.nan_inf_free,
            "argmax_match_rate": self.argmax_match_rate,
            "grad_checked": self.grad_checked,
            "grad_max_abs_err": self.grad_max_abs_err,
            "grad_rel_l2_err": self.grad_rel_l2_err,
            "failure_reason": self.failure_reason,
        }


@dataclass(frozen=True)
class EquivalenceReport:
    """Aggregate report across a multi-regime differential verification suite."""

    suite_name: str
    passed: bool
    num_cases: int
    num_passed: int
    worst_max_abs_err: float
    worst_rel_l2_err: float
    min_cosine_sim: float
    min_argmax_match_rate: float
    cases: tuple[EquivalenceCaseResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "suite_name": self.suite_name,
            "passed": self.passed,
            "num_cases": self.num_cases,
            "num_passed": self.num_passed,
            "worst_max_abs_err": self.worst_max_abs_err,
            "worst_rel_l2_err": self.worst_rel_l2_err,
            "min_cosine_sim": self.min_cosine_sim,
            "min_argmax_match_rate": self.min_argmax_match_rate,
            "cases": [c.to_dict() for c in self.cases],
        }


def _reference_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    token_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact high-precision reference GQA SDPA for differential verification."""
    b, h_q, q_len, d = q.shape
    h_kv = k.shape[1]
    seq_len = k.shape[2]
    kv_repeat = h_q // h_kv
    k_exp = k.repeat_interleave(kv_repeat, dim=1) if kv_repeat > 1 else k
    v_exp = v.repeat_interleave(kv_repeat, dim=1) if kv_repeat > 1 else v

    # Use float64 on CPU for gold-standard accuracy; float32 on MPS/accelerators without FP64.
    ref_dtype = torch.float64 if q.device.type == "cpu" else torch.float32
    scale = 1.0 / math.sqrt(float(d))
    logits = torch.matmul(q.to(ref_dtype), k_exp.to(ref_dtype).transpose(-2, -1)) * scale

    if token_weights is not None:
        w = token_weights.to(device=q.device, dtype=ref_dtype)
        if w.ndim == 1:
            w = w.unsqueeze(0).expand(b, -1)
        logits = logits + torch.log(w.clamp_min(1e-6))[:, None, None, :]

    if causal:
        offset = seq_len - q_len
        q_pos = torch.arange(q_len, device=q.device) + offset
        k_pos = torch.arange(seq_len, device=q.device)
        mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
        logits = logits.masked_fill(~mask[None, None, :, :], float("-inf"))

    probs = torch.softmax(logits, dim=-1)
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    out = torch.matmul(probs, v_exp.to(ref_dtype))
    return out.to(dtype=q.dtype)


def compare_tensor_equivalence(
    ref: torch.Tensor,
    cand: torch.Tensor,
    *,
    name: str,
    tolerances: EquivalenceTolerances,
    proj_weight: torch.Tensor | None = None,
    grad_ref: tuple[torch.Tensor, ...] | None = None,
    grad_cand: tuple[torch.Tensor, ...] | None = None,
) -> EquivalenceCaseResult:
    """Compare candidate vs reference tensors with strict error, NaN/Inf, and argmax checks."""
    if ref.shape != cand.shape:
        return EquivalenceCaseResult(
            name=name,
            passed=False,
            max_abs_err=float("inf"),
            rel_l2_err=float("inf"),
            cosine_sim=0.0,
            nan_inf_free=False,
            argmax_match_rate=0.0,
            failure_reason=f"Shape mismatch: ref={tuple(ref.shape)} vs cand={tuple(cand.shape)}.",
        )

    nan_inf_free = bool(torch.isfinite(cand).all().item() and torch.isfinite(ref).all().item())
    if not nan_inf_free:
        return EquivalenceCaseResult(
            name=name,
            passed=False,
            max_abs_err=float("inf"),
            rel_l2_err=float("inf"),
            cosine_sim=0.0,
            nan_inf_free=False,
            argmax_match_rate=0.0,
            failure_reason="Non-finite (NaN or Inf) values detected in output.",
        )

    ref_f = ref.float()
    cand_f = cand.float()
    diff = (ref_f - cand_f).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0

    diff_norm = torch.linalg.vector_norm(ref_f - cand_f, ord=2, dim=-1)
    ref_norm = torch.linalg.vector_norm(ref_f, ord=2, dim=-1).clamp_min(1e-6)
    rel_l2 = float((diff_norm / ref_norm).max().item()) if diff_norm.numel() > 0 else 0.0

    cos = (
        float(
            F.cosine_similarity(
                ref_f.reshape(-1, ref_f.shape[-1]), cand_f.reshape(-1, cand_f.shape[-1]), dim=-1
            )
            .min()
            .item()
        )
        if ref_f.numel() > 0
        else 1.0
    )

    # Cross-kernel Top-1 divergence probe ("The Integer Alibi" check): project output to vocab
    # logits (or compare argmax over head dim if no projection matrix supplied).
    if proj_weight is not None:
        ref_logits = torch.matmul(ref_f, proj_weight.to(device=ref_f.device, dtype=torch.float32))
        cand_logits = torch.matmul(
            cand_f, proj_weight.to(device=cand_f.device, dtype=torch.float32)
        )
        argmax_match = float(
            (ref_logits.argmax(dim=-1) == cand_logits.argmax(dim=-1)).float().mean().item()
        )
    else:
        argmax_match = float((ref_f.argmax(dim=-1) == cand_f.argmax(dim=-1)).float().mean().item())

    reasons: list[str] = []
    if max_abs > tolerances.max_abs_err:
        reasons.append(f"max_abs_err {max_abs:.2e} > {tolerances.max_abs_err:.2e}")
    if rel_l2 > tolerances.rel_l2_err:
        reasons.append(f"rel_l2_err {rel_l2:.2e} > {tolerances.rel_l2_err:.2e}")
    if cos < tolerances.min_cosine_sim:
        reasons.append(f"cosine_sim {cos:.6f} < {tolerances.min_cosine_sim:.6f}")
    if tolerances.require_argmax_match and argmax_match < 1.0:
        reasons.append(f"argmax_match_rate {argmax_match:.4f} < 1.0 (cross-kernel divergence)")

    grad_checked = False
    grad_max_abs: float | None = None
    grad_rel_l2: float | None = None

    if grad_ref is not None and grad_cand is not None:
        grad_checked = True
        g_abs_worst = 0.0
        g_rel_worst = 0.0
        for idx, (gr, gc) in enumerate(zip(grad_ref, grad_cand, strict=True)):
            if not (torch.isfinite(gr).all().item() and torch.isfinite(gc).all().item()):
                reasons.append(f"grad[{idx}] contains NaN/Inf")
                g_abs_worst = float("inf")
                g_rel_worst = float("inf")
                continue
            gr_f = gr.float()
            gc_f = gc.float()
            g_abs = float((gr_f - gc_f).abs().max().item())
            g_rel = float(
                (
                    torch.linalg.vector_norm(gr_f - gc_f)
                    / torch.linalg.vector_norm(gr_f).clamp_min(1e-6)
                ).item()
            )
            g_abs_worst = max(g_abs_worst, g_abs)
            g_rel_worst = max(g_rel_worst, g_rel)
        grad_max_abs = g_abs_worst
        grad_rel_l2 = g_rel_worst
        if g_abs_worst > tolerances.grad_max_abs_err:
            reasons.append(
                f"grad_max_abs_err {g_abs_worst:.2e} > {tolerances.grad_max_abs_err:.2e}"
            )
        if g_rel_worst > tolerances.grad_rel_l2_err:
            reasons.append(f"grad_rel_l2_err {g_rel_worst:.2e} > {tolerances.grad_rel_l2_err:.2e}")

    return EquivalenceCaseResult(
        name=name,
        passed=len(reasons) == 0,
        max_abs_err=max_abs,
        rel_l2_err=rel_l2,
        cosine_sim=cos,
        nan_inf_free=True,
        argmax_match_rate=argmax_match,
        grad_checked=grad_checked,
        grad_max_abs_err=grad_max_abs,
        grad_rel_l2_err=grad_rel_l2,
        failure_reason="; ".join(reasons) if reasons else None,
    )


def _aggregate_report(suite_name: str, cases: list[EquivalenceCaseResult]) -> EquivalenceReport:
    return EquivalenceReport(
        suite_name=suite_name,
        passed=all(c.passed for c in cases),
        num_cases=len(cases),
        num_passed=sum(1 for c in cases if c.passed),
        worst_max_abs_err=max((c.max_abs_err for c in cases), default=0.0),
        worst_rel_l2_err=max((c.rel_l2_err for c in cases), default=0.0),
        min_cosine_sim=min((c.cosine_sim for c in cases), default=1.0),
        min_argmax_match_rate=min((c.argmax_match_rate for c in cases), default=1.0),
        cases=tuple(cases),
    )


class KernelEquivalenceVerifier:
    """Multi-regime differential equivalence verifier for fused attention & Sink-KIVI kernels."""

    def __init__(self, *, seed: int = 42, device: torch.device | str = "cpu") -> None:
        self.seed = seed
        self.device = torch.device(device)

    def _make_generator(self, offset: int) -> torch.Generator:
        # Always sample on CPU for cross-device bit-identical test fixtures, then move to device.
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed + offset)
        return g

    def verify_fused_sdpa(
        self,
        schedule: FusedAttentionSchedule,
        *,
        candidate_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] = fused_online_sdpa,
        dtype: torch.dtype = torch.float32,
        check_gradients: bool = True,
        tolerances: EquivalenceTolerances | None = None,
    ) -> EquivalenceReport:
        """Verify tiled online-softmax SDPA (forward + backward) across adversarial edge cases."""
        tols = tolerances if tolerances is not None else EquivalenceTolerances.for_dtype(dtype)
        cases: list[EquivalenceCaseResult] = []

        configs = [
            # (name, B, H_q, H_kv, Q_len, S, D, causal, use_weights, logit_spike)
            ("non_pow2_gqa_causal", 2, 8, 2, 13, 71, 32, True, False, 1.0),
            ("decode_single_token_with_weights", 2, 8, 2, 1, 97, 32, False, True, 1.0),
            ("extreme_logit_spike_overflow_guard", 1, 4, 2, 7, 65, 32, True, False, 12.0),
            ("tiny_seq_smaller_than_tile", 2, 4, 4, 3, 5, 16, True, True, 1.0),
        ]

        for idx, (name, b, h_q, h_kv, q_len, s, d, causal, use_w, spike) in enumerate(configs):
            gen = self._make_generator(100 + idx)
            q_cpu = torch.randn((b, h_q, q_len, d), generator=gen) * (spike if spike > 1.0 else 0.7)
            k_cpu = torch.randn((b, h_kv, s, d), generator=gen) * (spike if spike > 1.0 else 0.7)
            v_cpu = torch.randn((b, h_kv, s, d), generator=gen) * 0.7
            w_cpu = torch.rand((b, s), generator=gen) * 12.0 + 0.5 if use_w else None
            proj_cpu = torch.randn((d, 64), generator=gen) * 0.5

            q_ref = q_cpu.to(device=self.device, dtype=dtype).requires_grad_(check_gradients)
            k_ref = k_cpu.to(device=self.device, dtype=dtype).requires_grad_(check_gradients)
            v_ref = v_cpu.to(device=self.device, dtype=dtype).requires_grad_(check_gradients)

            q_cand = q_cpu.to(device=self.device, dtype=dtype).requires_grad_(check_gradients)
            k_cand = k_cpu.to(device=self.device, dtype=dtype).requires_grad_(check_gradients)
            v_cand = v_cpu.to(device=self.device, dtype=dtype).requires_grad_(check_gradients)
            w_dev = w_cpu.to(device=self.device) if w_cpu is not None else None

            ref_out = _reference_sdpa(q_ref, k_ref, v_ref, causal=causal, token_weights=w_dev)
            cand_out, _ = candidate_fn(
                q_cand,
                k_cand,
                v_cand,
                causal=causal,
                token_weights=w_dev,
                schedule=schedule,
            )

            grad_ref: tuple[torch.Tensor, ...] | None = None
            grad_cand: tuple[torch.Tensor, ...] | None = None
            if check_gradients:
                go = torch.randn(ref_out.shape, generator=gen).to(device=self.device, dtype=dtype)
                grad_ref = torch.autograd.grad(ref_out, (q_ref, k_ref, v_ref), grad_outputs=go)
                grad_cand = torch.autograd.grad(cand_out, (q_cand, k_cand, v_cand), grad_outputs=go)

            # On spike regime with FP16, argmax can tie on extreme saturated rows; keep check
            # strict for standard cases and always check finite + accuracy bounds.
            case_tols = (
                tols
                if spike == 1.0
                else EquivalenceTolerances(
                    max_abs_err=tols.max_abs_err * 2.0,
                    rel_l2_err=tols.rel_l2_err * 2.0,
                    min_cosine_sim=tols.min_cosine_sim,
                    grad_max_abs_err=tols.grad_max_abs_err * 2.0,
                    grad_rel_l2_err=tols.grad_rel_l2_err * 2.0,
                    require_argmax_match=False,
                )
            )
            cases.append(
                compare_tensor_equivalence(
                    ref_out.detach(),
                    cand_out.detach(),
                    name=name,
                    tolerances=case_tols,
                    proj_weight=proj_cpu,
                    grad_ref=grad_ref,
                    grad_cand=grad_cand,
                )
            )

        return _aggregate_report("fused_online_sdpa", cases)

    def verify_fused_sink_kivi(
        self,
        schedule: FusedAttentionSchedule,
        *,
        candidate_fn: Callable[
            ..., tuple[torch.Tensor, torch.Tensor]
        ] = fused_sink_kivi_decode_attention,
        bits_list: tuple[QuantBits, ...] = (4, 2),
        dtype: torch.dtype = torch.float32,
        check_gradients: bool = True,
        tolerances: EquivalenceTolerances | None = None,
    ) -> EquivalenceReport:
        """Verify zero-materialization Sink-KIVI decode kernel against materialized reference.

        Covers:
          - 2-bit and 4-bit bit-packed asymmetric K(channel)/V(token)
          - Non-divisible middle lengths & multi-block streaming ``append()`` caches
          - Zero-variance / constant quantization groups (``scale == 0`` guard)
          - Outlier channels + heavy DivMerge ``token_weights``
          - Edge cases: ``num_sink_tokens=0``, ``recent_window=0``, and all-FP16 short caches
          - Exact ``dQ`` autograd gradient equivalence
        """
        tols = tolerances if tolerances is not None else EquivalenceTolerances.for_dtype(dtype)
        cases: list[EquivalenceCaseResult] = []

        scenarios = [
            # (name, B, H_q, H_kv, Q_len, S, D, group_size, sink, recent, use_w, zero_var, stream)
            ("gqa_non_divisible_mid_weights", 2, 8, 2, 2, 139, 32, 32, 4, 19, True, False, False),
            ("streaming_multi_block_append", 1, 4, 2, 1, 165, 32, 32, 4, 24, True, False, True),
            ("zero_variance_group_guard", 1, 4, 2, 1, 96, 32, 32, 2, 12, False, True, False),
            ("no_sink_no_recent_edge", 1, 4, 4, 3, 73, 32, 16, 0, 0, False, False, False),
            ("short_cache_no_mid_segment", 2, 4, 2, 1, 12, 32, 32, 4, 16, True, False, False),
        ]

        case_counter = 0
        for bits in bits_list:
            for (
                sc_name,
                b,
                h_q,
                h_kv,
                q_len,
                s,
                d,
                group_size,
                sink,
                recent,
                use_w,
                zero_var,
                stream,
            ) in scenarios:
                case_counter += 1
                gen = self._make_generator(500 + case_counter)
                q_cpu = torch.randn((b, h_q, q_len, d), generator=gen) * 0.6
                k_cpu = torch.randn((b, h_kv, s, d), generator=gen) * 0.6
                v_cpu = torch.randn((b, h_kv, s, d), generator=gen) * 0.6

                # Inject realistic Sink-KIVI persistent channel outliers.
                k_cpu[:, :, :, 0] *= 8.0
                if s > sink and sink > 0:
                    k_cpu[:, :, :sink, :] *= 3.0
                if zero_var and s >= 64:
                    # Force an entire middle quantization group to constant values (scale == 0).
                    k_cpu[:, :, 16:48, :] = 1.25
                    v_cpu[:, :, 16:48, :] = -0.5

                w_cpu = torch.rand((b, s), generator=gen) * 15.0 + 1.0 if use_w else None
                proj_cpu = torch.randn((d, 64), generator=gen) * 0.5

                cfg = KVQuantConfig(
                    bits=bits,
                    group_size=group_size,
                    num_sink_tokens=sink,
                    recent_window=recent,
                    pack_bits=True,
                )
                cache = QuantizedKVCache(AsymmetricKVQuantizer(cfg))
                k_dev = k_cpu.to(device=self.device, dtype=torch.float16)
                v_dev = v_cpu.to(device=self.device, dtype=torch.float16)
                if stream:
                    prefill_len = max(1, s // 2)
                    cache.prefill(k_dev[:, :, :prefill_len, :], v_dev[:, :, :prefill_len, :])
                    pos = prefill_len
                    while pos < s:
                        step = min(19, s - pos)
                        cache.append(
                            k_dev[:, :, pos : pos + step, :], v_dev[:, :, pos : pos + step, :]
                        )
                        pos += step
                else:
                    cache.prefill(k_dev, v_dev)

                w_dev = w_cpu.to(device=self.device) if w_cpu is not None else None
                q_ref = q_cpu.to(device=self.device, dtype=dtype).requires_grad_(check_gradients)
                q_cand = q_cpu.to(device=self.device, dtype=dtype).requires_grad_(check_gradients)

                ref_out, _ = decode_attention_with_kv_cache(q_ref, cache, token_weights=w_dev)
                cand_out, _ = candidate_fn(q_cand, cache, token_weights=w_dev, schedule=schedule)

                grad_ref: tuple[torch.Tensor, ...] | None = None
                grad_cand: tuple[torch.Tensor, ...] | None = None
                if check_gradients:
                    go = torch.randn(ref_out.shape, generator=gen).to(
                        device=self.device, dtype=dtype
                    )
                    grad_ref = torch.autograd.grad(ref_out, (q_ref,), grad_outputs=go)
                    grad_cand = torch.autograd.grad(cand_out, (q_cand,), grad_outputs=go)

                cases.append(
                    compare_tensor_equivalence(
                        ref_out.detach(),
                        cand_out.detach(),
                        name=f"b{bits}_{sc_name}",
                        tolerances=tols,
                        proj_weight=proj_cpu,
                        grad_ref=grad_ref,
                        grad_cand=grad_cand,
                    )
                )

        return _aggregate_report("fused_sink_kivi_decode", cases)


@dataclass(frozen=True)
class SearchNodeRecord:
    """Immutable audit record of a single candidate schedule evaluated in the Arbor search tree."""

    node_id: int
    parent_id: int | None
    mutation: str
    schedule: FusedAttentionSchedule
    lint_passed: bool
    equivalence_passed: bool
    roofline: RooflineEstimate
    measured_local_ms: float | None
    reward: float
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "mutation": self.mutation,
            "schedule_id": self.schedule.schedule_id(),
            "lint_passed": self.lint_passed,
            "equivalence_passed": self.equivalence_passed,
            "reward": round(self.reward, 4),
            "measured_local_ms": (
                round(self.measured_local_ms, 4) if self.measured_local_ms is not None else None
            ),
            "estimated_speedup_vs_unfused": round(self.roofline.estimated_speedup_vs_unfused, 3),
            "hbm_traffic_reduction": round(self.roofline.hbm_traffic_reduction, 3),
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True)
class ArborSearchResult:
    """Result of verifier-gated Arbor optimization-tree schedule synthesis."""

    best_schedule: FusedAttentionSchedule
    best_reward: float
    best_roofline: RooflineEstimate
    best_lint_report: TritonLintReport
    best_equivalence_report: EquivalenceReport
    nodes_evaluated: int
    nodes_verified: int
    nodes_rejected: int
    history: tuple[SearchNodeRecord, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "best_schedule": self.best_schedule.to_dict(),
            "best_schedule_id": self.best_schedule.schedule_id(),
            "best_reward": round(self.best_reward, 4),
            "best_roofline": self.best_roofline.to_dict(),
            "nodes_evaluated": self.nodes_evaluated,
            "nodes_verified": self.nodes_verified,
            "nodes_rejected": self.nodes_rejected,
            "history": [n.to_dict() for n in self.history],
        }


class ArborKernelSearchOptimizer:
    """Verifier-gated UCB1 optimization-tree search over :class:`FusedAttentionSchedule`.

    Every proposed mutation is checked against:
      1. Hardware legality & static Triton AST safety linting.
      2. Live numerical equivalence verification against the exact reference.

    Only schedules that pass BOTH gates receive a positive reward (zero reward hacking).
    """

    def __init__(
        self,
        *,
        hardware: HardwareProfile | str = "h100_sxm",
        device: torch.device | str = "cpu",
        ucb_c: float = 1.2,
        seed: int = 42,
    ) -> None:
        self.hardware = get_hardware_profile(hardware) if isinstance(hardware, str) else hardware
        self.device = torch.device(device)
        self.ucb_c = ucb_c
        self.seed = seed
        self.verifier = KernelEquivalenceVerifier(seed=seed, device=self.device)

    @staticmethod
    def propose_mutations(
        schedule: FusedAttentionSchedule,
    ) -> list[tuple[str, FusedAttentionSchedule]]:
        """Generate structured single-step schedule mutations in the optimization tree."""
        candidates: list[tuple[str, FusedAttentionSchedule]] = []
        for bn in (32, 64, 128, 256):
            if bn != schedule.block_n:
                candidates.append((f"set_block_n={bn}", schedule.with_updates(block_n=bn)))
        for skv in (1, 2, 4, 8, 16):
            if skv != schedule.split_kv:
                candidates.append((f"set_split_kv={skv}", schedule.with_updates(split_kv=skv)))
        for warps in (2, 4, 8):
            if warps != schedule.num_warps:
                candidates.append(
                    (f"set_num_warps={warps}", schedule.with_updates(num_warps=warps))
                )
        for stages in (1, 2, 3, 4):
            if stages != schedule.num_stages:
                candidates.append(
                    (f"set_num_stages={stages}", schedule.with_updates(num_stages=stages))
                )
        candidates.append(
            (
                f"toggle_dot_fma={not schedule.use_dot_fma_fusion}",
                schedule.with_updates(use_dot_fma_fusion=not schedule.use_dot_fma_fusion),
            )
        )
        if not schedule.fuse_dequant:
            candidates.append(("enable_fuse_dequant", schedule.with_updates(fuse_dequant=True)))
        return candidates

    def search(
        self,
        *,
        batch_size: int = 4,
        num_q_heads: int = 32,
        num_kv_heads: int = 4,
        q_len: int = 1,
        seq_len: int = 4096,
        head_dim: int = 64,
        bits: QuantBits = 4,
        group_size: int = 32,
        budget: int = 12,
        measure_local: bool = False,
        seed_schedule: FusedAttentionSchedule | None = None,
    ) -> ArborSearchResult:
        """Run verifier-gated UCB1 tree search for up to ``budget`` candidate evaluations."""
        if budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}.")

        rng = random.Random(self.seed)
        block_d = max(16, 1 << (head_dim - 1).bit_length())
        root_sched = (
            seed_schedule
            if seed_schedule is not None
            else FusedAttentionSchedule(
                block_m=16,
                block_n=64,
                block_d=block_d,
                num_warps=4,
                num_stages=2,
                split_kv=1,
                fuse_dequant=True,
                fuse_token_weights=True,
                online_softmax_fp32=True,
                use_dot_fma_fusion=False,
            )
        )

        # Optional lightweight local timing fixture when measure_local=True.
        local_q: torch.Tensor | None = None
        local_cache: QuantizedKVCache | None = None
        if measure_local:
            g = torch.Generator(device="cpu").manual_seed(self.seed)
            local_s = min(seq_len, 256)
            local_q = torch.randn((1, 4, 1, head_dim), generator=g).to(self.device)
            k_loc = torch.randn((1, 2, local_s, head_dim), generator=g).to(
                device=self.device, dtype=torch.float16
            )
            v_loc = torch.randn((1, 2, local_s, head_dim), generator=g).to(
                device=self.device, dtype=torch.float16
            )
            local_cache = QuantizedKVCache(
                AsymmetricKVQuantizer(KVQuantConfig(bits=bits, group_size=group_size))
            )
            local_cache.prefill(k_loc, v_loc)

        seen_ids: set[str] = set()
        history: list[SearchNodeRecord] = []
        valid_nodes: list[SearchNodeRecord] = []
        visits: dict[int, int] = {}
        value_sums: dict[int, float] = {}

        best_node: SearchNodeRecord | None = None
        best_lint: TritonLintReport | None = None
        best_eq: EquivalenceReport | None = None

        def evaluate_candidate(
            sched: FusedAttentionSchedule, parent_id: int | None, mutation: str
        ) -> SearchNodeRecord:
            nonlocal best_node, best_lint, best_eq
            node_id = len(history)
            seen_ids.add(sched.schedule_id())

            roof = estimate_fused_attention_roofline(
                sched,
                batch_size=batch_size,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                q_len=q_len,
                seq_len=seq_len,
                head_dim=head_dim,
                bits=bits,
                group_size=group_size,
                hardware=self.hardware,
            )
            synth = synthesize_triton_sink_kivi_kernel(
                sched,
                bits=bits,
                head_dim=head_dim,
                group_size=group_size,
                hardware=self.hardware,
            )
            lint_rep = synth.lint_report
            if not lint_rep.passed:
                rec = SearchNodeRecord(
                    node_id=node_id,
                    parent_id=parent_id,
                    mutation=mutation,
                    schedule=sched,
                    lint_passed=False,
                    equivalence_passed=False,
                    roofline=roof,
                    measured_local_ms=None,
                    reward=0.0,
                    rejection_reason="; ".join(lint_rep.errors),
                )
                history.append(rec)
                return rec

            eq_rep = self.verifier.verify_fused_sink_kivi(
                sched,
                bits_list=(bits,),
                dtype=torch.float32,
                check_gradients=False,
            )
            if not eq_rep.passed:
                failed = [c.failure_reason or c.name for c in eq_rep.cases if not c.passed]
                rec = SearchNodeRecord(
                    node_id=node_id,
                    parent_id=parent_id,
                    mutation=mutation,
                    schedule=sched,
                    lint_passed=True,
                    equivalence_passed=False,
                    roofline=roof,
                    measured_local_ms=None,
                    reward=0.0,
                    rejection_reason="; ".join(failed[:2]),
                )
                history.append(rec)
                return rec

            measured_ms: float | None = None
            if measure_local and local_q is not None and local_cache is not None:
                t0 = time.perf_counter()
                with torch.no_grad():
                    for _ in range(3):
                        fused_sink_kivi_decode_attention(local_q, local_cache, schedule=sched)
                measured_ms = ((time.perf_counter() - t0) / 3.0) * 1000.0

            # Reward combines roofline speedup vs unfused with a small tie-breaker for HBM savings.
            reward = roof.estimated_speedup_vs_unfused + 0.05 * roof.hbm_traffic_reduction
            rec = SearchNodeRecord(
                node_id=node_id,
                parent_id=parent_id,
                mutation=mutation,
                schedule=sched,
                lint_passed=True,
                equivalence_passed=True,
                roofline=roof,
                measured_local_ms=measured_ms,
                reward=reward,
            )
            history.append(rec)
            valid_nodes.append(rec)
            visits[node_id] = 1
            value_sums[node_id] = reward

            if best_node is None or rec.reward > best_node.reward:
                best_node = rec
                best_lint = lint_rep
                best_eq = eq_rep
            return rec

        evaluate_candidate(root_sched, parent_id=None, mutation="root")

        while len(history) < budget and valid_nodes:
            total_visits = sum(visits.values())
            # Select parent via UCB1 across verified tree nodes.
            best_parent = max(
                valid_nodes,
                key=lambda n: (
                    (value_sums[n.node_id] / visits[n.node_id])
                    + self.ucb_c
                    * math.sqrt(math.log(max(total_visits, 1) + 1.0) / visits[n.node_id])
                ),
            )
            mutations = [
                (m, s)
                for m, s in self.propose_mutations(best_parent.schedule)
                if s.schedule_id() not in seen_ids
            ]
            if not mutations:
                # Exhausted unvisited mutations of this parent; pick any node with unvisited neighbors.
                found = False
                for node in valid_nodes:
                    rem = [
                        (m, s)
                        for m, s in self.propose_mutations(node.schedule)
                        if s.schedule_id() not in seen_ids
                    ]
                    if rem:
                        best_parent = node
                        mutations = rem
                        found = True
                        break
                if not found:
                    break

            mut_name, child_sched = rng.choice(mutations)
            child_rec = evaluate_candidate(child_sched, best_parent.node_id, mut_name)
            # Backpropagate reward to parent node for UCB1 exploitation.
            visits[best_parent.node_id] += 1
            value_sums[best_parent.node_id] += child_rec.reward

        assert best_node is not None and best_lint is not None and best_eq is not None
        return ArborSearchResult(
            best_schedule=best_node.schedule,
            best_reward=best_node.reward,
            best_roofline=best_node.roofline,
            best_lint_report=best_lint,
            best_equivalence_report=best_eq,
            nodes_evaluated=len(history),
            nodes_verified=len(valid_nodes),
            nodes_rejected=len(history) - len(valid_nodes),
            history=tuple(history),
        )
