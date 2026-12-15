"""Training-free multimodal vision token pruning & residual token merging."""

from antares_lab.generative.vision_token_pruning.base import (
    BaseVisionTokenPruner,
    PruningOutput,
    TokenBudget,
)
from antares_lab.generative.vision_token_pruning.hf_hook import HuggingFaceVisionPrunerHook
from antares_lab.generative.vision_token_pruning.strategies import (
    STRATEGY_REGISTRY,
    AttentionSaliencyPruner,
    DivMergePruner,
    NormSaliencyPruner,
    UniformStridePruner,
    build_pruner,
)
from antares_lab.generative.vision_token_pruning.workload import (
    FidelityMetrics,
    PrefillTransformerBlock,
    StructuredVisualScene,
    VLMPrefillStack,
    estimate_kv_cache_mb,
    evaluate_representation_fidelity,
    generate_structured_visual_scene,
)

__all__ = [
    "STRATEGY_REGISTRY",
    "AttentionSaliencyPruner",
    "BaseVisionTokenPruner",
    "DivMergePruner",
    "FidelityMetrics",
    "HuggingFaceVisionPrunerHook",
    "NormSaliencyPruner",
    "PrefillTransformerBlock",
    "PruningOutput",
    "StructuredVisualScene",
    "TokenBudget",
    "UniformStridePruner",
    "VLMPrefillStack",
    "build_pruner",
    "estimate_kv_cache_mb",
    "evaluate_representation_fidelity",
    "generate_structured_visual_scene",
]
