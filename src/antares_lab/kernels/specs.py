"""Hardware profiles, structured kernel schedule IR, and analytical roofline modeling.

Provides a hardware-neutral performance and legality model for fused attention and
bit-packed Sink-KIVI decode kernels. Designed for AI-driven HW/SW co-design search
(inspired by Arbor, TritonForge, and KernelOPT) where candidate schedules are checked
against shared-memory/register constraints before compilation or execution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

QuantBits = Literal[2, 4, 8]
HardwarePresetName = Literal["h100_sxm", "b200_sxm", "a100_sxm", "generic_gpu", "cpu_ref"]


@dataclass(frozen=True)
class HardwareProfile:
    """Hardware-neutral architectural parameters for analytical roofline modeling."""

    name: str
    hbm_bandwidth_gb_s: float
    fp16_tflops: float
    fp32_tflops: float
    sram_per_sm_bytes: int
    num_sms: int
    warp_size: int = 32
    max_warps_per_block: int = 16
    l2_cache_bytes: int = 50 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.hbm_bandwidth_gb_s <= 0:
            raise ValueError(f"hbm_bandwidth_gb_s must be > 0, got {self.hbm_bandwidth_gb_s}.")
        if self.fp16_tflops <= 0 or self.fp32_tflops <= 0:
            raise ValueError("fp16_tflops and fp32_tflops must be > 0.")
        if self.sram_per_sm_bytes <= 0 or self.num_sms <= 0:
            raise ValueError("sram_per_sm_bytes and num_sms must be > 0.")

    @property
    def ridge_point_fp16(self) -> float:
        """Operational intensity ridge point (FLOPs/byte) for FP16 tensor compute."""
        return (self.fp16_tflops * 1e12) / (self.hbm_bandwidth_gb_s * 1e9)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "hbm_bandwidth_gb_s": self.hbm_bandwidth_gb_s,
            "fp16_tflops": self.fp16_tflops,
            "fp32_tflops": self.fp32_tflops,
            "sram_per_sm_bytes": self.sram_per_sm_bytes,
            "num_sms": self.num_sms,
            "warp_size": self.warp_size,
            "max_warps_per_block": self.max_warps_per_block,
            "ridge_point_fp16": round(self.ridge_point_fp16, 2),
        }


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "h100_sxm": HardwareProfile(
        name="h100_sxm",
        hbm_bandwidth_gb_s=3350.0,
        fp16_tflops=989.0,
        fp32_tflops=67.0,
        sram_per_sm_bytes=228 * 1024,
        num_sms=132,
        warp_size=32,
        max_warps_per_block=16,
        l2_cache_bytes=50 * 1024 * 1024,
    ),
    "b200_sxm": HardwareProfile(
        name="b200_sxm",
        hbm_bandwidth_gb_s=8000.0,
        fp16_tflops=2250.0,
        fp32_tflops=90.0,
        sram_per_sm_bytes=256 * 1024,
        num_sms=148,
        warp_size=32,
        max_warps_per_block=16,
        l2_cache_bytes=96 * 1024 * 1024,
    ),
    "a100_sxm": HardwareProfile(
        name="a100_sxm",
        hbm_bandwidth_gb_s=2039.0,
        fp16_tflops=312.0,
        fp32_tflops=19.5,
        sram_per_sm_bytes=164 * 1024,
        num_sms=108,
        warp_size=32,
        max_warps_per_block=16,
        l2_cache_bytes=40 * 1024 * 1024,
    ),
    "generic_gpu": HardwareProfile(
        name="generic_gpu",
        hbm_bandwidth_gb_s=600.0,
        fp16_tflops=80.0,
        fp32_tflops=20.0,
        sram_per_sm_bytes=96 * 1024,
        num_sms=64,
        warp_size=32,
        max_warps_per_block=16,
        l2_cache_bytes=16 * 1024 * 1024,
    ),
    "cpu_ref": HardwareProfile(
        name="cpu_ref",
        hbm_bandwidth_gb_s=100.0,
        fp16_tflops=2.0,
        fp32_tflops=1.0,
        sram_per_sm_bytes=64 * 1024,
        num_sms=16,
        warp_size=16,
        max_warps_per_block=8,
        l2_cache_bytes=16 * 1024 * 1024,
    ),
}


def get_hardware_profile(name: str) -> HardwareProfile:
    """Lookup a built-in hardware-neutral architecture profile by name."""
    key = name.strip().lower()
    if key not in HARDWARE_PROFILES:
        valid = ", ".join(sorted(HARDWARE_PROFILES))
        raise ValueError(f"Unknown hardware profile {name!r}. Valid options: {valid}.")
    return HARDWARE_PROFILES[key]


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@dataclass(frozen=True)
class FusedAttentionSchedule:
    """Structured kernel schedule IR for fused online-softmax / Sink-KIVI attention.

    Captures tile geometry, software pipelining, Split-KV parallelism, and algebraic
    fusion switches explored during AI-driven kernel synthesis.
    """

    block_m: int = 16
    block_n: int = 64
    block_d: int = 64
    num_warps: int = 4
    num_stages: int = 2
    split_kv: int = 1
    fuse_dequant: bool = True
    fuse_token_weights: bool = True
    online_softmax_fp32: bool = True
    use_dot_fma_fusion: bool = False

    def __post_init__(self) -> None:
        for field_name, val in (
            ("block_m", self.block_m),
            ("block_n", self.block_n),
            ("block_d", self.block_d),
            ("num_warps", self.num_warps),
            ("split_kv", self.split_kv),
        ):
            if not _is_power_of_two(val):
                raise ValueError(f"{field_name} must be a positive power of two, got {val}.")
        if self.block_m < 1 or self.block_m > 256:
            raise ValueError(f"block_m must be in [1, 256], got {self.block_m}.")
        if self.block_n < 16 or self.block_n > 512:
            raise ValueError(f"block_n must be in [16, 512], got {self.block_n}.")
        if self.block_d < 16 or self.block_d > 256:
            raise ValueError(f"block_d must be in [16, 256], got {self.block_d}.")
        if self.num_warps < 1 or self.num_warps > 16:
            raise ValueError(f"num_warps must be in [1, 16], got {self.num_warps}.")
        if self.num_stages < 1 or self.num_stages > 6:
            raise ValueError(f"num_stages must be in [1, 6], got {self.num_stages}.")
        if self.split_kv < 1 or self.split_kv > 64:
            raise ValueError(f"split_kv must be in [1, 64], got {self.split_kv}.")

    def with_updates(self, **kwargs: object) -> FusedAttentionSchedule:
        """Return a new validated schedule with selected fields updated."""
        return replace(self, **kwargs)  # type: ignore[arg-type]

    def estimate_shared_memory_bytes(self, *, dtype_bytes: int = 2) -> int:
        """Estimate per-CTA shared memory usage (bytes) for double/multi-buffered tiles."""
        q_tile = self.block_m * self.block_d * dtype_bytes
        # K and V tiles staged across num_stages software pipeline buffers.
        kv_tiles = 2 * self.num_stages * self.block_n * self.block_d * dtype_bytes
        # Running softmax metadata (m, l) + scale/zero metadata scratchpad.
        meta = (2 * self.block_m * 4) + (2 * self.block_n * 4)
        return int(q_tile + kv_tiles + meta)

    def validate_for_workload(
        self,
        *,
        head_dim: int,
        hardware: HardwareProfile | None = None,
        dtype_bytes: int = 2,
    ) -> list[str]:
        """Return a list of constraint violations (empty list means legally launchable)."""
        issues: list[str] = []
        if self.block_d < head_dim:
            issues.append(f"block_d ({self.block_d}) must be >= head_dim ({head_dim}).")
        if hardware is not None:
            if self.num_warps > hardware.max_warps_per_block:
                issues.append(
                    f"num_warps ({self.num_warps}) exceeds hardware max "
                    f"({hardware.max_warps_per_block})."
                )
            smem = self.estimate_shared_memory_bytes(dtype_bytes=dtype_bytes)
            if smem > hardware.sram_per_sm_bytes:
                issues.append(
                    f"estimated shared memory ({smem} B) exceeds {hardware.name} "
                    f"SRAM limit ({hardware.sram_per_sm_bytes} B)."
                )
        return issues

    def schedule_id(self) -> str:
        """Compact canonical identifier for logging and search-tree deduplication."""
        return (
            f"bm{self.block_m}_bn{self.block_n}_bd{self.block_d}_"
            f"w{self.num_warps}_st{self.num_stages}_skv{self.split_kv}_"
            f"fd{int(self.fuse_dequant)}_ftw{int(self.fuse_token_weights)}_"
            f"fp32{int(self.online_softmax_fp32)}_fma{int(self.use_dot_fma_fusion)}"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "block_m": self.block_m,
            "block_n": self.block_n,
            "block_d": self.block_d,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "split_kv": self.split_kv,
            "fuse_dequant": self.fuse_dequant,
            "fuse_token_weights": self.fuse_token_weights,
            "online_softmax_fp32": self.online_softmax_fp32,
            "use_dot_fma_fusion": self.use_dot_fma_fusion,
        }


@dataclass(frozen=True)
class RooflineEstimate:
    """Analytical HBM traffic, FLOPs, and latency breakdown for a schedule and workload."""

    hardware_name: str
    schedule_id: str
    total_flops: float
    fused_hbm_bytes: float
    unfused_hbm_bytes: float
    hbm_traffic_reduction: float
    arithmetic_intensity: float
    shared_memory_bytes: int
    active_ctas: int
    sm_wave_efficiency: float
    memory_bound_us: float
    compute_bound_us: float
    estimated_latency_us: float
    unfused_latency_us: float
    estimated_speedup_vs_unfused: float
    regime: Literal["memory_bound", "compute_bound"]

    def to_dict(self) -> dict[str, object]:
        return {
            "hardware_name": self.hardware_name,
            "schedule_id": self.schedule_id,
            "total_flops": self.total_flops,
            "fused_hbm_bytes": self.fused_hbm_bytes,
            "unfused_hbm_bytes": self.unfused_hbm_bytes,
            "hbm_traffic_reduction": round(self.hbm_traffic_reduction, 3),
            "arithmetic_intensity": round(self.arithmetic_intensity, 3),
            "shared_memory_bytes": self.shared_memory_bytes,
            "active_ctas": self.active_ctas,
            "sm_wave_efficiency": round(self.sm_wave_efficiency, 4),
            "memory_bound_us": round(self.memory_bound_us, 3),
            "compute_bound_us": round(self.compute_bound_us, 3),
            "estimated_latency_us": round(self.estimated_latency_us, 3),
            "unfused_latency_us": round(self.unfused_latency_us, 3),
            "estimated_speedup_vs_unfused": round(self.estimated_speedup_vs_unfused, 3),
            "regime": self.regime,
        }


def estimate_fused_attention_roofline(
    schedule: FusedAttentionSchedule,
    *,
    batch_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    q_len: int,
    seq_len: int,
    head_dim: int,
    bits: QuantBits = 4,
    group_size: int = 32,
    num_sink_tokens: int = 4,
    recent_window: int = 32,
    hardware: HardwareProfile | str = "h100_sxm",
    dtype_bytes: int = 2,
) -> RooflineEstimate:
    """Compute analytical HBM traffic and roofline latency for Sink-KIVI decode attention.

    Models both:
      - **Unfused materialize + SDPA**: reads packed middle KV + FP16 metadata, writes
        full dequantized FP16 K/V back to HBM, then re-reads full FP16 K/V in SDPA.
      - **Fused in-register Sink-KIVI online softmax**: reads Q once, streams FP16 sinks,
        packed uint8 middle K/V + FP16 group metadata, and FP16 recent K/V directly into
        registers/SRAM with zero intermediate FP16 K/V HBM writes.
    """
    hw = get_hardware_profile(hardware) if isinstance(hardware, str) else hardware
    if batch_size < 1 or num_q_heads < 1 or num_kv_heads < 1 or q_len < 1 or seq_len < 1:
        raise ValueError("Workload dimensions must all be positive.")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
        )

    s_sink = min(num_sink_tokens, seq_len)
    rem = max(0, seq_len - s_sink)
    s_recent = min(recent_window, rem)
    s_mid = max(0, rem - s_recent)

    # Exact FLOPs for QK^T and PV matmuls (2*B*H_q*Q*S*D each = 4*B*H_q*Q*S*D).
    attn_flops = 4.0 * batch_size * num_q_heads * q_len * seq_len * head_dim
    # On-the-fly dequantization ALU cost (2 ops/elem for K and V, reduced when FMA-fused on K).
    k_dequant_ops = 1.0 if schedule.use_dot_fma_fusion else 2.0
    dequant_flops = (
        (k_dequant_ops + 2.0) * batch_size * num_kv_heads * s_mid * head_dim
        if schedule.fuse_dequant
        else 4.0 * batch_size * num_kv_heads * s_mid * head_dim
    )
    total_flops = attn_flops + dequant_flops

    # Exact byte accounting for stored Sink-KIVI segments.
    q_bytes = float(batch_size * num_q_heads * q_len * head_dim * dtype_bytes)
    out_bytes = q_bytes
    fp16_edge_kv_bytes = float(
        2 * batch_size * num_kv_heads * (s_sink + s_recent) * head_dim * dtype_bytes
    )

    if s_mid > 0:
        # Packed payload for K and V.
        mid_payload_bytes = float(2 * batch_size * num_kv_heads * s_mid * head_dim * bits / 8.0)
        # Per-channel K metadata + per-token V metadata (each has FP16 scale + FP16 zero = 4 B).
        k_groups = math.ceil(s_mid / group_size)
        v_groups = math.ceil(head_dim / min(group_size, head_dim))
        k_meta_bytes = float(batch_size * num_kv_heads * head_dim * k_groups * 4)
        v_meta_bytes = float(batch_size * num_kv_heads * s_mid * v_groups * 4)
        mid_quant_bytes = mid_payload_bytes + k_meta_bytes + v_meta_bytes
        mid_fp16_bytes = float(2 * batch_size * num_kv_heads * s_mid * head_dim * dtype_bytes)
    else:
        mid_quant_bytes = 0.0
        mid_fp16_bytes = 0.0

    # Split-KV intermediate partial (acc + lse) traffic when split_kv > 1.
    split_kv_overhead_bytes = (
        float(2 * batch_size * num_q_heads * q_len * schedule.split_kv * (head_dim * 4 + 4))
        if schedule.split_kv > 1
        else 0.0
    )

    # Unfused baseline: read quantized mid + write FP16 mid + read full FP16 K/V + Q/O.
    unfused_hbm_bytes = (
        q_bytes
        + out_bytes
        + mid_quant_bytes
        + 2.0 * mid_fp16_bytes  # write materialized mid + re-read in SDPA
        + fp16_edge_kv_bytes
    )

    if schedule.fuse_dequant:
        fused_hbm_bytes = (
            q_bytes + out_bytes + fp16_edge_kv_bytes + mid_quant_bytes + split_kv_overhead_bytes
        )
    else:
        fused_hbm_bytes = unfused_hbm_bytes + split_kv_overhead_bytes

    # Parallelism & SM wave efficiency (FlashDecoding benefits strongly when B*H_kv is small).
    q_tiles = math.ceil(q_len / schedule.block_m)
    active_ctas = batch_size * num_kv_heads * q_tiles * schedule.split_kv
    waves = math.ceil(active_ctas / hw.num_sms)
    # Fraction of SM slots filled on average across waves, damped by stage/warp occupancy.
    sm_fill = active_ctas / float(waves * hw.num_sms)
    smem = schedule.estimate_shared_memory_bytes(dtype_bytes=dtype_bytes)
    smem_pressure = min(1.0, hw.sram_per_sm_bytes / float(max(smem, 1)))
    warp_factor = min(1.0, schedule.num_warps / 4.0)
    sm_wave_efficiency = max(0.08, min(1.0, sm_fill * smem_pressure * (0.7 + 0.3 * warp_factor)))

    effective_bw_bytes_per_s = hw.hbm_bandwidth_gb_s * 1e9 * sm_wave_efficiency
    effective_flops_per_s = hw.fp16_tflops * 1e12 * sm_wave_efficiency

    memory_bound_us = (fused_hbm_bytes / effective_bw_bytes_per_s) * 1e6
    compute_bound_us = (total_flops / effective_flops_per_s) * 1e6
    # Include modest kernel-launch / split-reduce synchronization overhead (~3.5 us per launch).
    launch_overhead_us = 3.5 * (2.0 if schedule.split_kv > 1 else 1.0)
    estimated_latency_us = max(memory_bound_us, compute_bound_us) + launch_overhead_us

    # Unfused baseline runs at least 2 launches (dequantize/materialize + SDPA) with split_kv=1.
    unfused_ctas = batch_size * num_kv_heads * q_tiles
    unfused_waves = math.ceil(unfused_ctas / hw.num_sms)
    unfused_eff = max(0.08, min(1.0, unfused_ctas / float(unfused_waves * hw.num_sms)))
    unfused_mem_us = (unfused_hbm_bytes / (hw.hbm_bandwidth_gb_s * 1e9 * unfused_eff)) * 1e6
    unfused_cmp_us = (total_flops / (hw.fp16_tflops * 1e12 * unfused_eff)) * 1e6
    unfused_latency_us = max(unfused_mem_us, unfused_cmp_us) + 7.0

    regime: Literal["memory_bound", "compute_bound"] = (
        "memory_bound" if memory_bound_us >= compute_bound_us else "compute_bound"
    )
    hbm_reduction = unfused_hbm_bytes / max(fused_hbm_bytes, 1.0)
    speedup = unfused_latency_us / max(estimated_latency_us, 1e-6)
    ai = total_flops / max(fused_hbm_bytes, 1.0)

    return RooflineEstimate(
        hardware_name=hw.name,
        schedule_id=schedule.schedule_id(),
        total_flops=total_flops,
        fused_hbm_bytes=fused_hbm_bytes,
        unfused_hbm_bytes=unfused_hbm_bytes,
        hbm_traffic_reduction=hbm_reduction,
        arithmetic_intensity=ai,
        shared_memory_bytes=smem,
        active_ctas=active_ctas,
        sm_wave_efficiency=sm_wave_efficiency,
        memory_bound_us=memory_bound_us,
        compute_bound_us=compute_bound_us,
        estimated_latency_us=estimated_latency_us,
        unfused_latency_us=unfused_latency_us,
        estimated_speedup_vs_unfused=speedup,
        regime=regime,
    )
