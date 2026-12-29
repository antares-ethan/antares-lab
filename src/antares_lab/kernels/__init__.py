"""AI-driven HW/SW Co-design: fused attention / Sink-KIVI kernel synthesis & verification."""

from antares_lab.kernels.fused_sink_kivi import (
    FusedDecodeTelemetry,
    fused_online_sdpa,
    fused_sink_kivi_decode_attention,
)
from antares_lab.kernels.specs import (
    HARDWARE_PROFILES,
    FusedAttentionSchedule,
    HardwarePresetName,
    HardwareProfile,
    RooflineEstimate,
    estimate_fused_attention_roofline,
    get_hardware_profile,
)
from antares_lab.kernels.triton_codegen import (
    KernelBackendRegistry,
    SynthesizedKernel,
    TritonLintReport,
    build_default_kernel_registry,
    is_triton_cuda_available,
    lint_triton_kernel_source,
    synthesize_triton_sink_kivi_kernel,
)
from antares_lab.kernels.verifier import (
    ArborKernelSearchOptimizer,
    ArborSearchResult,
    EquivalenceCaseResult,
    EquivalenceReport,
    EquivalenceTolerances,
    KernelEquivalenceVerifier,
    SearchNodeRecord,
    compare_tensor_equivalence,
)

__all__ = [
    "HARDWARE_PROFILES",
    "ArborKernelSearchOptimizer",
    "ArborSearchResult",
    "EquivalenceCaseResult",
    "EquivalenceReport",
    "EquivalenceTolerances",
    "FusedAttentionSchedule",
    "FusedDecodeTelemetry",
    "HardwarePresetName",
    "HardwareProfile",
    "KernelBackendRegistry",
    "KernelEquivalenceVerifier",
    "RooflineEstimate",
    "SearchNodeRecord",
    "SynthesizedKernel",
    "TritonLintReport",
    "build_default_kernel_registry",
    "compare_tensor_equivalence",
    "estimate_fused_attention_roofline",
    "fused_online_sdpa",
    "fused_sink_kivi_decode_attention",
    "get_hardware_profile",
    "is_triton_cuda_available",
    "lint_triton_kernel_source",
    "synthesize_triton_sink_kivi_kernel",
]
