#!/usr/bin/env bash
# Plug-and-play single-GPU CUDA (H100 / A100 / B200) reproduction script for
# Antares Lab v0.4 Rec-Agent Scale Co-Design (and optional v0.3 NSA 16K suite).
#
# Estimated single-run cost on 1x H100 80GB SXM (~$3.00-$4.00/hr on-demand):
#   - Rec-Agent Scale CUDA (5M CSR Trie + S=4096 Sink-KIVI + ETEGRec): ~6-10 min (~$0.50-$0.80)
#   - Plus optional NSA 16K CUDA suite (--with-nsa):                   ~12-18 min (~$1.00-$1.50)
#   - Hard cost ceiling target: <= $15/run (never provisions cloud resources automatically).
#
# Usage (on a user-provisioned CUDA host):
#   bash benchmarks/cloud_gpu/run_rec_agent_scale_h100.sh
#   bash benchmarks/cloud_gpu/run_rec_agent_scale_h100.sh --with-nsa

set -euo pipefail

WITH_NSA=0
for arg in "$@"; do
  case "$arg" in
    --with-nsa) WITH_NSA=1 ;;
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
  CLI_BIN=".venv/bin/antares-lab"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  CLI_BIN="${CLI_BIN:-antares-lab}"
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
"

echo "==> Running Antares Lab v0.4 Rec-Agent Scale Co-Design CUDA Suite (5M Trie / S=4096 / ETEGRec)"
"$CLI_BIN" bench-rec-scale --config configs/rec_agent_scale_cuda.yaml --device cuda

if [[ "$WITH_NSA" -eq 1 ]]; then
  echo "==> Running Antares Lab v0.3 Native Sparse Attention 16K CUDA Suite"
  "$CLI_BIN" bench-sparse --config configs/sparse_attn_cuda.yaml --device cuda
fi

echo "==> Done. Artifacts saved under benchmarks/results/ and docs/."
