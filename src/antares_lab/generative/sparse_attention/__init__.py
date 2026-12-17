"""Native Sparse Attention (NSA) three-branch dynamic sparse attention package."""

from antares_lab.generative.sparse_attention.benchmark import (
    NIAHDepthRecord,
    NIAHWorkload,
    NSAKVCoDesignRecord,
    SparseAttnBenchmarkReport,
    SparseAttnScalingRecord,
    generate_niah_workload,
    load_sparse_attn_config,
    render_sparse_attention_frontier_chart,
    run_sparse_attention_benchmark,
)
from antares_lab.generative.sparse_attention.config import (
    CompressMode,
    NSAConfig,
    NSAOutput,
    NSASparsityStats,
)
from antares_lab.generative.sparse_attention.module import (
    NSA_PRESETS,
    BranchGateMLP,
    NativeSparseAttention,
    NSACoreAttention,
    TokenCompressor,
    build_sparse_attention,
)
from antares_lab.generative.sparse_attention.ops import (
    block_topk_attention,
    build_compression_to_selection_matrix,
    compute_nsa_sparsity_stats,
    compute_selection_block_indices,
    dense_causal_sdpa,
    selected_block_attention,
    sliding_window_attention,
)

__all__ = [
    "NSA_PRESETS",
    "BranchGateMLP",
    "CompressMode",
    "NIAHDepthRecord",
    "NIAHWorkload",
    "NSAConfig",
    "NSACoreAttention",
    "NSAKVCoDesignRecord",
    "NSAOutput",
    "NSASparsityStats",
    "NativeSparseAttention",
    "SparseAttnBenchmarkReport",
    "SparseAttnScalingRecord",
    "TokenCompressor",
    "block_topk_attention",
    "build_compression_to_selection_matrix",
    "build_sparse_attention",
    "compute_nsa_sparsity_stats",
    "compute_selection_block_indices",
    "dense_causal_sdpa",
    "generate_niah_workload",
    "load_sparse_attn_config",
    "render_sparse_attention_frontier_chart",
    "run_sparse_attention_benchmark",
    "selected_block_attention",
    "sliding_window_attention",
]
