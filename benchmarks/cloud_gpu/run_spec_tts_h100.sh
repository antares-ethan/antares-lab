#!/usr/bin/env bash
# Plug-and-play single-GPU CUDA (H100 / A100 / B200) reproduction script for
# Antares Lab v0.5 SpecTTS Co-Design:
#   - 7B-class (32L, D=4096, GQA 32:8, FP16) Layer-Skip Self-Speculative Throughput Sweep
#   - 240-problem x 64-rollout Neural PRM Test-Time Compute Scaling & Compute-Optimal Frontier
#
# Estimated single-run cost on 1x H100 80GB SXM (~$3.00-$4.00/hr on-demand):
#   - SpecTTS CUDA Suite (32L 7B-class FP16 + 15,360 PRM rollouts): ~8-14 min (~$0.60-$1.20)
#   - Hard cost ceiling target: <= $15/run (never provisions cloud resources automatically).
#
# Usage (on a user-provisioned CUDA host):
#   bash benchmarks/cloud_gpu/run_spec_tts_h100.sh

set -euo pipefail

for arg in "$@"; do
  case "$arg" in
    -h|--help)
      sed -n '2,13p' "$0"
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
    print('WARNING: 32L D=4096 FP16 sweep recommends >= 24 GiB VRAM.', file=sys.stderr)
"

echo "==> Running Antares Lab v0.5 SpecTTS Co-Design CUDA Suite (32L 7B-class FP16 + PRM TTS)"
"$PYTHON_BIN" benchmarks/bench_spec_tts.py --config configs/spec_tts_cuda.yaml --device cuda

echo "==> Done. Artifacts saved to benchmarks/results/spec_tts_cuda.json and docs/spec_tts_frontier_cuda.png."
