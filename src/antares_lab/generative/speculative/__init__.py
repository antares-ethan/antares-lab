"""Layer-Skip Self-Speculative Decoding package (zero auxiliary draft model)."""

from antares_lab.generative.speculative.config import (
    DraftMode,
    LayerSkipSpecConfig,
    SpeculativeDecodeConfig,
    SpeculativeGenerationResult,
    SpeculativeStats,
    VerificationStepResult,
)
from antares_lab.generative.speculative.decoder import SelfSpeculativeDecoder
from antares_lab.generative.speculative.loop_transformer import (
    LoopDraftMode,
    LoopGQABlock,
    LoopKVCache,
    LoopKVCacheMode,
    LoopSelfSpeculativeDecoder,
    LoopTransformerCausalLM,
    LoopTransformerConfig,
    ProgressiveLoopGate,
    analyze_glm54_scale_profile,
)
from antares_lab.generative.speculative.model import (
    CausalGQABlock,
    LayerSkipCausalLM,
    RMSNorm,
    SpeculativeKVCache,
)
from antares_lab.generative.speculative.sampling import (
    exact_speculative_marginal_distribution,
    expected_acceptance_rate,
    logits_to_probs,
    residual_distribution,
    sample_from_probs,
    verify_draft_tokens,
)

__all__ = [
    "CausalGQABlock",
    "DraftMode",
    "LayerSkipCausalLM",
    "LayerSkipSpecConfig",
    "LoopDraftMode",
    "LoopGQABlock",
    "LoopKVCache",
    "LoopKVCacheMode",
    "LoopSelfSpeculativeDecoder",
    "LoopTransformerCausalLM",
    "LoopTransformerConfig",
    "ProgressiveLoopGate",
    "RMSNorm",
    "SelfSpeculativeDecoder",
    "SpeculativeDecodeConfig",
    "SpeculativeGenerationResult",
    "SpeculativeKVCache",
    "SpeculativeStats",
    "VerificationStepResult",
    "analyze_glm54_scale_profile",
    "exact_speculative_marginal_distribution",
    "expected_acceptance_rate",
    "logits_to_probs",
    "residual_distribution",
    "sample_from_probs",
    "verify_draft_tokens",
]
