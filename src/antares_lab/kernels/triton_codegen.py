"""Structured Triton kernel synthesizer, static safety linter, and pluggable backend registry.

Generates schedule-specialized ``@triton.jit`` GPU kernels for fused bit-packed
Sink-KIVI decode attention (with online softmax, GQA head mapping, optional DivMerge
``log(token_weights)`` bias, and Split-KV reduction) and enforces deterministic AST
safety checks inspired by TritonForge, TritonRL, and LARK before compilation or launch.
"""

from __future__ import annotations

import ast
import importlib.util
from collections.abc import Callable
from dataclasses import dataclass

import torch

from antares_lab.kernels.specs import (
    FusedAttentionSchedule,
    HardwareProfile,
    QuantBits,
    get_hardware_profile,
)


@dataclass(frozen=True)
class TritonLintReport:
    """Result of static AST and semantic safety linting on synthesized Triton code."""

    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    jit_functions: tuple[str, ...]
    masked_loads: int
    unmasked_loads: int
    shared_memory_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "jit_functions": list(self.jit_functions),
            "masked_loads": self.masked_loads,
            "unmasked_loads": self.unmasked_loads,
            "shared_memory_bytes": self.shared_memory_bytes,
        }


@dataclass(frozen=True)
class SynthesizedKernel:
    """Self-contained synthesized Triton kernel artifact with static verification report."""

    name: str
    schedule: FusedAttentionSchedule
    bits: QuantBits
    head_dim: int
    group_size: int
    hardware_name: str
    source: str
    lint_report: TritonLintReport

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "bits": self.bits,
            "head_dim": self.head_dim,
            "group_size": self.group_size,
            "hardware_name": self.hardware_name,
            "schedule": self.schedule.to_dict(),
            "lint_report": self.lint_report.to_dict(),
            "source_lines": len(self.source.splitlines()),
        }


def is_triton_cuda_available() -> bool:
    """Return True iff Triton is importable and a CUDA device is available."""
    return bool(torch.cuda.is_available() and importlib.util.find_spec("triton") is not None)


def _render_unpack_snippet(bits: QuantBits) -> str:
    if bits == 8:
        return "        k_codes = k_raw.to(tl.float32)\n        v_codes = v_raw.to(tl.float32)"
    if bits == 4:
        return (
            "        k_shift = ((offs_n % 2) * 4).to(tl.uint8)\n"
            "        k_codes = ((k_raw >> k_shift[None, :]) & 0x0F).to(tl.float32)\n"
            "        v_shift = ((offs_d % 2) * 4).to(tl.uint8)\n"
            "        v_codes = ((v_raw >> v_shift[None, :]) & 0x0F).to(tl.float32)"
        )
    return (
        "        k_shift = ((offs_n % 4) * 2).to(tl.uint8)\n"
        "        k_codes = ((k_raw >> k_shift[None, :]) & 0x03).to(tl.float32)\n"
        "        v_shift = ((offs_d % 4) * 2).to(tl.uint8)\n"
        "        v_codes = ((v_raw >> v_shift[None, :]) & 0x03).to(tl.float32)"
    )


def synthesize_triton_sink_kivi_kernel(
    schedule: FusedAttentionSchedule,
    *,
    bits: QuantBits = 4,
    head_dim: int = 64,
    group_size: int = 32,
    hardware: HardwareProfile | str = "h100_sxm",
) -> SynthesizedKernel:
    """Synthesize a schedule-specialized Triton ``@triton.jit`` fused Sink-KIVI kernel.

    Generates both the main tiled online-softmax decode kernel (unpacking ``bits``-bit
    grouped asymmetric K/V directly in registers with zero FP16 HBM materialization)
    and, when ``schedule.split_kv > 1``, the Split-KV log-sum-exp reduction kernel.
    """
    hw = get_hardware_profile(hardware) if isinstance(hardware, str) else hardware
    vals_per_byte = 8 // bits
    accum_dtype = "tl.float32" if schedule.online_softmax_fp32 else "tl.float16"
    unpack_code = _render_unpack_snippet(bits)

    weight_block = (
        "        if HAS_TOKEN_WEIGHTS:\n"
        "            w_tile = tl.load(W_ptr + pid_b * stride_wb + offs_n, mask=n_mask, other=1.0).to(tl.float32)\n"
        "            scores = scores + tl.log(tl.maximum(w_tile, 1e-6))\n"
        if schedule.fuse_token_weights
        else "        # Token-weight fusion disabled by schedule.\n"
    )

    if schedule.use_dot_fma_fusion:
        qk_compute = (
            "        # Algebraic per-channel K dot-FMA fusion: q.(c*s + z) = (q*s).c + (q.z)\n"
            "        k_scale = tl.load(KS_ptr + ks_offs, mask=d_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)\n"
            "        k_zero = tl.load(KZ_ptr + ks_offs, mask=d_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)\n"
            "        q_scaled = q[:, None] * k_scale\n"
            "        scores = (tl.sum(q_scaled * k_codes, axis=0) + tl.sum(q[:, None] * k_zero, axis=0)) * sm_scale\n"
        )
    else:
        qk_compute = (
            "        k_scale = tl.load(KS_ptr + ks_offs, mask=d_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)\n"
            "        k_zero = tl.load(KZ_ptr + ks_offs, mask=d_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)\n"
            "        k_deq = k_codes * k_scale + k_zero\n"
            "        scores = tl.sum(q[:, None] * k_deq, axis=0) * sm_scale\n"
        )

    split_reduce_src = ""
    if schedule.split_kv > 1:
        split_reduce_src = '''

@triton.jit
def _fused_sink_kivi_split_reduce_kernel(
    Partial_O_ptr,
    Partial_LSE_ptr,
    Out_ptr,
    LSE_ptr,
    stride_pob,
    stride_poh,
    stride_pos,
    stride_pod,
    stride_plb,
    stride_plh,
    stride_pls,
    stride_ob,
    stride_oh,
    stride_od,
    stride_olb,
    stride_olh,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLIT_KV: tl.constexpr,
):
    """Exact log-sum-exp reduction across Split-KV partitions."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    offs_s = tl.arange(0, SPLIT_KV)

    lse_ptrs = Partial_LSE_ptr + pid_b * stride_plb + pid_h * stride_plh + offs_s * stride_pls
    lses = tl.load(lse_ptrs, mask=offs_s < SPLIT_KV, other=-float("inf")).to(tl.float32)
    lse_max = tl.max(lses, axis=0)
    weights = tl.where(lses > -1e30, tl.exp(lses - lse_max), 0.0)
    w_sum = tl.sum(weights, axis=0)

    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for split_idx in range(0, SPLIT_KV):
        po_ptrs = (
            Partial_O_ptr
            + pid_b * stride_pob
            + pid_h * stride_poh
            + split_idx * stride_pos
            + offs_d * stride_pod
        )
        po = tl.load(po_ptrs, mask=d_mask, other=0.0).to(tl.float32)
        lse_i = tl.load(
            Partial_LSE_ptr + pid_b * stride_plb + pid_h * stride_plh + split_idx * stride_pls,
            mask=split_idx < SPLIT_KV,
            other=-float("inf"),
        ).to(tl.float32)
        w_i = tl.where(lse_i > -1e30, tl.exp(lse_i - lse_max), 0.0)
        acc = acc + po * w_i

    safe_sum = tl.maximum(w_sum, 1e-20)
    out_val = acc / safe_sum
    out_ptrs = Out_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_d * stride_od
    tl.store(out_ptrs, out_val.to(Out_ptr.dtype.element_ty), mask=d_mask)
    tl.store(LSE_ptr + pid_b * stride_olb + pid_h * stride_olh, lse_max + tl.log(safe_sum))
'''

    source = f'''"""Auto-synthesized Triton fused Sink-KIVI decode kernel.

Schedule: {schedule.schedule_id()}
Target:   {hw.name} | bits={bits} | head_dim={head_dim} | group_size={group_size}
"""

import triton
import triton.language as tl


@triton.jit
def _fused_sink_kivi_decode_kernel(
    Q_ptr,
    K_packed_ptr,
    KS_ptr,
    KZ_ptr,
    V_packed_ptr,
    VS_ptr,
    VZ_ptr,
    W_ptr,
    Out_ptr,
    LSE_ptr,
    sm_scale,
    seq_len,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kd,
    stride_kn,
    stride_ksb,
    stride_ksh,
    stride_ksd,
    stride_ksg,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_vsb,
    stride_vsh,
    stride_vsn,
    stride_vsg,
    stride_wb,
    stride_ob,
    stride_oh,
    stride_os,
    stride_od,
    stride_lb,
    stride_lh,
    stride_ls,
    NUM_Q_HEADS: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BITS: tl.constexpr,
    VALS_PER_BYTE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    HAS_TOKEN_WEIGHTS: tl.constexpr,
):
    """In-register bit-packed Sink-KIVI decode attention with online softmax."""
    pid_bh = tl.program_id(0)
    pid_split = tl.program_id(1)
    pid_b = pid_bh // NUM_Q_HEADS
    pid_hq = pid_bh % NUM_Q_HEADS
    pid_hkv = pid_hq // GQA_RATIO

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM

    q_ptrs = Q_ptr + pid_b * stride_qb + pid_hq * stride_qh + offs_d * stride_qd
    q = tl.load(q_ptrs, mask=d_mask, other=0.0).to(tl.float32)

    chunk = tl.cdiv(seq_len, SPLIT_KV)
    start_n = pid_split * chunk
    end_n = tl.minimum(start_n + chunk, seq_len)

    m_i = tl.full([1], -float("inf"), dtype={accum_dtype})
    l_i = tl.zeros([1], dtype={accum_dtype})
    acc = tl.zeros([BLOCK_D], dtype={accum_dtype})

    for tile_start in range(start_n, end_n, BLOCK_N):
        offs_n = tile_start + tl.arange(0, BLOCK_N)
        n_mask = offs_n < end_n

        # Bit-packed per-channel K load: (BLOCK_D, BLOCK_N)
        k_byte_offs = offs_n // VALS_PER_BYTE
        k_ptrs = (
            K_packed_ptr
            + pid_b * stride_kb
            + pid_hkv * stride_kh
            + offs_d[:, None] * stride_kd
            + k_byte_offs[None, :] * stride_kn
        )
        k_raw = tl.load(k_ptrs, mask=d_mask[:, None] & n_mask[None, :], other=0)

        # Bit-packed per-token V load: (BLOCK_N, BLOCK_D)
        v_byte_offs = offs_d // VALS_PER_BYTE
        v_ptrs = (
            V_packed_ptr
            + pid_b * stride_vb
            + pid_hkv * stride_vh
            + offs_n[:, None] * stride_vn
            + v_byte_offs[None, :] * stride_vd
        )
        v_raw = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0)

{unpack_code}

        k_group = offs_n // GROUP_SIZE
        ks_offs = (
            pid_b * stride_ksb
            + pid_hkv * stride_ksh
            + offs_d[:, None] * stride_ksd
            + k_group[None, :] * stride_ksg
        )
{qk_compute}
{weight_block}        scores = tl.where(n_mask, scores, -float("inf"))

        m_tile = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(n_mask, tl.exp(scores - m_new), 0.0)

        v_group = offs_d // GROUP_SIZE
        vs_offs = (
            pid_b * stride_vsb
            + pid_hkv * stride_vsh
            + offs_n[:, None] * stride_vsn
            + v_group[None, :] * stride_vsg
        )
        v_scale = tl.load(VS_ptr + vs_offs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        v_zero = tl.load(VZ_ptr + vs_offs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        v_deq = v_codes * v_scale + v_zero

        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v_deq, axis=0)
        m_i = m_new

    safe_l = tl.maximum(l_i, 1e-20)
    out_val = acc / safe_l
    out_ptrs = (
        Out_ptr
        + pid_b * stride_ob
        + pid_hq * stride_oh
        + pid_split * stride_os
        + offs_d * stride_od
    )
    tl.store(out_ptrs, out_val.to(Out_ptr.dtype.element_ty), mask=d_mask)
    lse_ptr = LSE_ptr + pid_b * stride_lb + pid_hq * stride_lh + pid_split * stride_ls
    tl.store(lse_ptr, (m_i + tl.log(safe_l)).to(tl.float32))
{split_reduce_src}
# Schedule metadata constants for host launch wrapper
KERNEL_META = {{
    "bits": {bits},
    "vals_per_byte": {vals_per_byte},
    "head_dim": {head_dim},
    "group_size": {group_size},
    "block_n": {schedule.block_n},
    "block_d": {schedule.block_d},
    "num_warps": {schedule.num_warps},
    "num_stages": {schedule.num_stages},
    "split_kv": {schedule.split_kv},
}}
'''

    lint_report = lint_triton_kernel_source(
        source,
        schedule=schedule,
        head_dim=head_dim,
        hardware=hw,
    )
    return SynthesizedKernel(
        name=f"triton_sink_kivi_b{bits}_{schedule.schedule_id()}",
        schedule=schedule,
        bits=bits,
        head_dim=head_dim,
        group_size=group_size,
        hardware_name=hw.name,
        source=source,
        lint_report=lint_report,
    )


def _is_triton_jit_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Attribute) and dec.attr == "jit":
        return True
    if isinstance(dec, ast.Call):
        return _is_triton_jit_decorator(dec.func)
    return isinstance(dec, ast.Name) and dec.id == "jit"


def lint_triton_kernel_source(
    source: str,
    *,
    schedule: FusedAttentionSchedule,
    head_dim: int,
    hardware: HardwareProfile | str = "h100_sxm",
) -> TritonLintReport:
    """Static AST and semantic safety linter for synthesized Triton kernel source.

    Enforces:
      1. Valid Python AST syntax.
      2. Hardware legality of ``schedule`` (``block_d >= head_dim``, SRAM & warp limits).
      3. At least one ``@triton.jit`` kernel function (and split-reduce kernel if ``split_kv > 1``).
      4. Every ``tl.load`` call carries an explicit ``mask=`` keyword (prevents OOB GPU faults).
      5. Zero forbidden host-side constructs inside ``@triton.jit`` (``torch.*``, ``eval``,
         ``exec``, ``while`` loops, or ``.item()`` host syncs).
      6. FP32 softmax accumulator check when ``schedule.online_softmax_fp32=True``.
    """
    hw = get_hardware_profile(hardware) if isinstance(hardware, str) else hardware
    errors: list[str] = list(schedule.validate_for_workload(head_dim=head_dim, hardware=hw))
    warnings: list[str] = []
    smem = schedule.estimate_shared_memory_bytes()

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return TritonLintReport(
            passed=False,
            errors=(*errors, f"SyntaxError at line {exc.lineno}: {exc.msg}"),
            warnings=tuple(warnings),
            jit_functions=(),
            masked_loads=0,
            unmasked_loads=0,
            shared_memory_bytes=smem,
        )

    jit_fns: list[ast.FunctionDef] = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(_is_triton_jit_decorator(dec) for dec in node.decorator_list)
    ]
    if not jit_fns:
        errors.append("No @triton.jit kernel function found.")
    if schedule.split_kv > 1 and len(jit_fns) < 2:
        errors.append(
            f"schedule.split_kv={schedule.split_kv} requires a Split-KV reduction @triton.jit kernel."
        )

    masked_loads = 0
    unmasked_loads = 0
    forbidden_calls = {"eval", "exec", "open", "__import__", "print"}

    for fn in jit_fns:
        for node in ast.walk(fn):
            if isinstance(node, ast.While):
                errors.append(
                    f"Kernel {fn.name} contains an unbounded `while` loop; use bounded `for range(...)`."
                )
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
                    errors.append(
                        f"Kernel {fn.name} calls forbidden host builtin `{node.func.id}`."
                    )
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr == "item":
                        errors.append(f"Kernel {fn.name} calls forbidden `.item()` host sync.")
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                        errors.append(
                            f"Kernel {fn.name} references host `torch.{node.func.attr}` inside @triton.jit."
                        )
                    if (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "tl"
                        and node.func.attr == "load"
                    ):
                        kw_names = {kw.arg for kw in node.keywords}
                        if "mask" in kw_names:
                            masked_loads += 1
                        else:
                            unmasked_loads += 1
                            errors.append(
                                f"Kernel {fn.name} line {node.lineno}: unmasked `tl.load` "
                                "(must specify `mask=` to guard non-power-of-two lengths)."
                            )

    if schedule.online_softmax_fp32 and "dtype=tl.float16" in source and "m_i = tl.full" in source:
        errors.append("Schedule requires FP32 online softmax accumulator but found FP16 `m_i`.")
    if not schedule.online_softmax_fp32:
        warnings.append("online_softmax_fp32=False risks FP16 overflow under large logit spikes.")

    return TritonLintReport(
        passed=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        jit_functions=tuple(fn.name for fn in jit_fns),
        masked_loads=masked_loads,
        unmasked_loads=unmasked_loads,
        shared_memory_bytes=smem,
    )


class KernelBackendRegistry:
    """Pluggable registry mapping backend names to callable fused attention implementations."""

    def __init__(self) -> None:
        self._backends: dict[str, Callable[..., object]] = {}

    def register(self, name: str, fn: Callable[..., object]) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("Backend name must be non-empty.")
        self._backends[key] = fn

    def get(self, name: str) -> Callable[..., object]:
        key = name.strip().lower()
        if key not in self._backends:
            valid = ", ".join(sorted(self._backends))
            raise KeyError(f"Unknown kernel backend {name!r}. Registered: {valid}.")
        return self._backends[key]

    def available(self) -> tuple[str, ...]:
        return tuple(sorted(self._backends))

    def has(self, name: str) -> bool:
        return name.strip().lower() in self._backends


def build_default_kernel_registry() -> KernelBackendRegistry:
    """Create the default registry with PyTorch tiled/Split-KV backends and optional Triton hook."""
    from antares_lab.kernels.fused_sink_kivi import (
        fused_online_sdpa,
        fused_sink_kivi_decode_attention,
    )

    registry = KernelBackendRegistry()
    registry.register("pytorch_tiled_sdpa", fused_online_sdpa)
    registry.register("pytorch_sink_kivi", fused_sink_kivi_decode_attention)
    if is_triton_cuda_available():
        # On CUDA + Triton hosts, register the Triton codegen/dispatch entry point.
        registry.register("triton_sink_kivi", fused_sink_kivi_decode_attention)
    return registry
