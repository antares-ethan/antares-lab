#!/usr/bin/env bash
# Plug-and-play single-GPU CUDA + Triton (H100 / B200 / A100) reproduction script for
# Antares Lab v0.7 AI-Driven HW/SW Co-Design (Fused Sink-KIVI Kernels & Arbor Search):
#   - 7B/70B-class GQA decode (H_q=32, H_kv=4, D=128, FP16) up to S=16,384 context
#   - Zero-materialization 8/4/2-bit Sink-KIVI decode + DivMerge token-weight fusion
#   - Differential equivalence + 4/4 adversarial reward-hacking fault rejection audit
#   - Verifier-gated Arbor UCB1 schedule search (24 steps) on H100/B200 + live Triton probe
#
# Estimated single-run cost on 1x H100 80GB SXM (~$3.00-$4.00/hr on-demand):
#   - Kernel Co-Design CUDA + Triton Suite: ~5-10 min (~$0.35-$0.75)
#   - On 1x B200 SXM (~$6.00-$8.00/hr on-demand): ~4-8 min (~$0.50-$1.10)
#   - Hard cost ceiling target: <= $15/run (never provisions cloud resources automatically).
#
# Usage (on a user-provisioned CUDA host):
#   bash benchmarks/cloud_gpu/run_kernel_codesign_h100.sh

set -euo pipefail

for arg in "$@"; do
  case "$arg" in
    -h|--help)
      sed -n '2,16p' "$0"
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

echo "==> Checking CUDA + Triton accelerator availability"
"$PYTHON_BIN" -c "
import importlib.util, sys, torch
if not torch.cuda.is_available():
    print('ERROR: CUDA GPU is required for cloud_gpu benchmarks.', file=sys.stderr)
    sys.exit(1)
name = torch.cuda.get_device_name(0)
mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
has_triton = importlib.util.find_spec('triton') is not None
print(f'CUDA Ready: {name} ({mem_gb:.1f} GiB) | PyTorch {torch.__version__} | Triton={has_triton}')
if not has_triton:
    print('WARNING: triton package not found; Suite D live Triton probe will be skipped.', file=sys.stderr)
if mem_gb < 24.0:
    print('WARNING: 16K context D=128 FP16 sweep recommends >= 24 GiB VRAM.', file=sys.stderr)
"

echo "==> Running Antares Lab v0.7 HW/SW Co-Design CUDA + Triton Suite"
"$PYTHON_BIN" benchmarks/bench_kernel_codesign.py \
  --config configs/kernel_codesign_cuda.yaml \
  --device cuda

echo "==> Done. Artifacts saved to benchmarks/results/kernel_codesign_cuda.json and docs/kernel_codesign_frontier_cuda.png."
