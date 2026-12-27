#!/usr/bin/env bash
# Plug-and-play single-GPU CUDA (H100 / A100 / B200) reproduction script for
# Antares Lab v0.6 Dynamic Multi-Slice Budgeting & Cross-Layer Progressive VLM Pruning:
#   - 7B-class VLM decoder (28L, D=3584, H=28, FP16) with 3,648 high-res multi-image tokens
#   - Entropy-Aware Water-Filling vs. Uniform Budget Allocation across 4 heterogeneous slices
#   - Cross-Layer Progressive Prefill TTFT / KV / Foreground Recall Frontier
#   - Multiplicative Progressive Pruning x Sink-KIVI 4-bit/2-bit KV Co-Design
#
# Estimated single-run cost on 1x H100 80GB SXM (~$3.00-$4.00/hr on-demand):
#   - Dynamic Progressive CUDA Suite (28L 7B-class FP16, S=3,744): ~6-10 min (~$0.40-$0.80)
#   - Hard cost ceiling target: <= $15/run (never provisions cloud resources automatically).
#
# Usage (on a user-provisioned CUDA host):
#   bash benchmarks/cloud_gpu/run_dynamic_progressive_h100.sh

set -euo pipefail

for arg in "$@"; do
  case "$arg" in
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown flag: $arg" >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [[ -x ".venv/bin/python" ]]; then
  PYTHON_BIN=".venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

echo "==> Checking CUDA accelerator availability"
"$PYTHON_BIN" -c "
import sys, torch
if not torch.cuda.is_available():
    print('ERROR: CUDA GPU is required for cloud_gpu benchmarks.', file=sys.stderr)
    sys.exit(1)
name = torch.cuda.get_device_name(0)
mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f'CUDA Ready: {name} ({mem_gb:.1f} GiB) | PyTorch {torch.__version__}')
if mem_gb < 24.0:
    print('WARNING: 28L D=3584 FP16 sweep recommends >= 24 GiB VRAM.', file=sys.stderr)
"

echo "==> Running Antares Lab v0.6 Dynamic Multi-Slice & Progressive VLM Pruning CUDA Suite"
"$PYTHON_BIN" benchmarks/bench_dynamic_progressive_pruning.py \
  --config configs/dynamic_progressive_cuda.yaml \
  --device cuda

echo "==> Done. Artifacts saved to benchmarks/results/dynamic_progressive_cuda.json and docs/dynamic_progressive_vlm_frontier_cuda.png."
