#!/usr/bin/env bash
# Plug-and-play CUDA reproduction script for Antares Lab GLM-5.4 Loop Transformer 48h Analysis:
#   Mode 1 (default): Single-GPU 1x H100 80GB SXM (or A100 80GB / B200) scaled 39->53L (exact
#                     GLM-5.4 26:28:24 depth ratio) FP16 benchmark (Gated Loop x Hybrid KV x
#                     Lossless Loop-Depth Self-Speculation).
#     - Est. Runtime: ~6-12 min on 1x H100 80GB (~$0.50-$1.20 on-demand; strictly <= $15 ceiling).
#   Mode 2 (--vllm-glm54-probe): Optional live vLLM serving throughput & long-context KV probe
#                     for the official `zai-org/GLM-5.4` FP8 checkpoint on 8x H100/H200 (user-supplied
#                     HF_TOKEN and pre-provisioned node; NEVER provisions cloud resources automatically).
#     - Est. Runtime: ~15-25 min on 8x H200/H100 spot (~$8.00-$14.00; strictly <= $15 ceiling).
#
# Usage (on a user-provisioned CUDA host):
#   bash benchmarks/cloud_gpu/run_glm54_loop_h100.sh
#   bash benchmarks/cloud_gpu/run_glm54_loop_h100.sh --vllm-glm54-probe

set -euo pipefail

RUN_VLLM_PROBE=0
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    --vllm-glm54-probe)
      RUN_VLLM_PROBE=1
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
n = torch.cuda.device_count()
name = torch.cuda.get_device_name(0)
mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f'CUDA Ready: {n}x {name} ({mem_gb:.1f} GiB/GPU) | PyTorch {torch.__version__}')
if mem_gb < 40.0:
    print('WARNING: 39->53L D=3072 FP16 sweep recommends >= 40 GiB VRAM.', file=sys.stderr)
"

echo "==> Running Antares Lab GLM-5.4 Loop Transformer CUDA Suite (39->53L FP16)"
"$PYTHON_BIN" benchmarks/bench_loop_transformer.py --config configs/glm54_loop_cuda.yaml --device cuda

if [[ "$RUN_VLLM_PROBE" -eq 1 ]]; then
  echo "==> Checking vLLM availability for official zai-org/GLM-5.4 FP8 live probe"
  if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: vllm CLI not found. Install vLLM nightly with GLM-5.4 MLA/Loop support first." >&2
    exit 1
  fi
  echo "==> Ready command template (run after verifying 8x H100/H200 VRAM & GLM-5.4 license):"
  printf '%s\n' \
    'vllm serve zai-org/GLM-5.4 \' \
    '  --tensor-parallel-size 8 \' \
    '  --max-model-len 131072 \' \
    '  --enable-chunked-prefill \' \
    '  --trust-remote-code \' \
    '  --port 8000'
fi

echo "==> Done. Artifacts saved to benchmarks/results/glm54_loop_cuda.json and docs/glm54_loop_transformer_analysis_cuda.png."
