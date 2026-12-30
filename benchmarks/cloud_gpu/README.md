# On-Demand Cloud GPU Reproduction Recipes (`benchmarks/cloud_gpu/`)

All Antares Lab core algorithms and unit tests run out-of-the-box on local PyTorch backends (`CUDA / MPS / CPU`). This directory provides **plug-and-play single-GPU CUDA reproduction scripts** for large-scale workloads (7B-class SpecTTS Layer-Skip × PRM scaling, 5M-item CSR Trie, 16K-context 32-layer NSA, multi-round ETEGRec) intended to run on a user-provisioned `A100` / `H100` / `B200` host.

> **Cost & Authorization Guardrail**: Scripts here never call cloud provisioning APIs or incur spend automatically. Run them manually only after provisioning a GPU instance under your own budget.

## Ready-to-Run Recipes

| Script | Config(s) | Target Hardware | Est. Runtime | Est. Cost / Run | Output Artifacts |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `run_rec_agent_scale_h100.sh` | `configs/rec_agent_scale_cuda.yaml` | 1× H100 80GB SXM (or A100 80GB) | ~6–10 min | **$0.50–$0.80** | `benchmarks/results/rec_agent_scale_cuda.json`, `docs/rec_agent_scale_codesign_cuda.png` |
| `run_rec_agent_scale_h100.sh --with-nsa` | `configs/rec_agent_scale_cuda.yaml` + `configs/sparse_attn_cuda.yaml` | 1× H100 80GB SXM (or B200) | ~12–18 min | **$1.00–$1.50** | Above + `benchmarks/results/sparse_attn_cuda.json`, `docs/sparse_attention_frontier_cuda.png` |
| `run_spec_tts_h100.sh` | `configs/spec_tts_cuda.yaml` | 1× H100 80GB SXM (or A100/B200) | ~8–14 min | **$0.60–$1.20** | `benchmarks/results/spec_tts_cuda.json`, `docs/spec_tts_frontier_cuda.png` |
| `run_glm54_loop_h100.sh` | `configs/glm54_loop_cuda.yaml` | 1× H100 80GB SXM (or A100/B200) | ~6–12 min | **$0.50–$1.20** | `benchmarks/results/glm54_loop_cuda.json`, `docs/glm54_loop_transformer_analysis_cuda.png` |
| `run_glm54_loop_h100.sh --vllm-glm54-probe` | Live `zai-org/GLM-5.4` FP8 vLLM template | 8× H100/H200 (spot, user-provisioned) | ~15–25 min | **$8.00–$14.00** | Serving throughput & long-context KV telemetry |
| `run_dynamic_progressive_h100.sh` | `configs/dynamic_progressive_cuda.yaml` | 1× H100 80GB SXM (or A100/B200) | ~6–10 min | **$0.40–$0.80** | `benchmarks/results/dynamic_progressive_cuda.json`, `docs/dynamic_progressive_vlm_frontier_cuda.png` |
| `run_kernel_codesign_h100.sh` | `configs/kernel_codesign_cuda.yaml` | 1× H100 80GB SXM (or B200/A100) | ~5–10 min | **$0.35–$0.75** | `benchmarks/results/kernel_codesign_cuda.json`, `docs/kernel_codesign_frontier_cuda.png` |

## Quick Usage on a CUDA Host

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

bash benchmarks/cloud_gpu/run_kernel_codesign_h100.sh
bash benchmarks/cloud_gpu/run_dynamic_progressive_h100.sh
bash benchmarks/cloud_gpu/run_glm54_loop_h100.sh
bash benchmarks/cloud_gpu/run_spec_tts_h100.sh
bash benchmarks/cloud_gpu/run_rec_agent_scale_h100.sh --with-nsa
```
