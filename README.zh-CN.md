<div align="center">

# Antares Lab

**面向大语言模型、多模态模型（VLM）与强化学习后训练的开源模型优化研究实验室**

*双轨算法研究与可复现 PyTorch 工程实现 · 作者：[Ethan Pu (`antares-ethan`)](https://github.com/antares-ethan)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B%20%7C%20CUDA%20%7C%20MPS%20%7C%20CPU-EE4C2C.svg)](pyproject.toml)
[![CI](https://img.shields.io/badge/CI-ruff%20%2B%20pytest-22C55E.svg)](.github/workflows/ci.yml)

[English](README.md) | **简体中文**

</div>

---

## 项目定位

**Antares Lab** 是一个结构清晰、跨硬件可复现的模型优化研究代码库，围绕**生成效率（Generative）**与**决策/强化学习后训练（Decision）**双轨展开：

| 研究轨道 | 核心模块 | 当前状态 | 研究内容 |
| :--- | :--- | :---: | :--- |
| **Core 基础设施** | `antares_lab.core` | 已验证 | `CUDA → MPS → CPU` 自动设备调度、确定性随机种子、严格同步的端到端延迟与显存 Profiler、JSON/Markdown 基准报告器 |
| **轨道 1 · 生成优化** | `antares_lab.generative.vision_token_pruning` | **旗舰模块 v0.1** | 免训练多模态视觉 Token 剪枝与旗舰 **DivMerge**（显著性 × 余弦多样性锚点选择 + 加权余弦残差合并）+ 零侵入 HuggingFace VLM Hook |
| **轨道 2 · 决策与 RL** | `antares_lab.decision` | **基础核心 v0.1** | 强类型 `TrajectoryBatch` / `PolicyOptimizer` 协议，以及经过严格单测验证的 **GRPO** 组内相对优势与 Schulman-$k_3$ KL 正则裁剪策略损失核心 |

全套代码在 **Apple Silicon（MPS / 16 GB 统一内存）** 上开箱即用，同时内置 **NVIDIA A100/H100 7B+ VLM** 声明式 YAML 实验配置，无缝迁移至 GPU 集群。

---

## 旗舰模块 1：免训练多模态视觉 Token 剪枝与 `DivMerge`

开源多模态大模型（Qwen2.5-VL、SmolVLM、SigLIP/CLIP 系列）单图往往产生 **576 到 2,304+ 个视觉 Token**，成为 Prefill 首字延迟（TTFT）与 KV-Cache 显存占用的主要瓶颈；而在文档、UI 界面与自然场景中，60%–75% 的视觉 Patch 属于低频冗余背景。

在 **50%–75% 压缩率**下，传统纯剪枝方法存在明显短板：
- **`UniformStridePruner`（均匀步长采样）**：保留粗粒度全局分布，但直接切碎前景文字、图标与图表细节（75% 剪枝时**前景召回率骤降至 24.0%**）。
- **`NormSaliencyPruner`（L2 范数显著性）**：易受 ViT 背景高范数 Register 异常点干扰，且丢失全局视觉能量。
- **`AttentionSaliencyPruner`（FastV 风格注意力剪枝）**：过度聚集在主热点区域，丢弃背景语义质量与次要目标，导致全局表征严重漂移（75% 剪枝时**全局池化余弦仅 0.339，查询注意力余弦仅 0.749**）。

### `DivMergePruner` 两阶段算法设计

`DivMergePruner` 对任意视觉 Token 序列 $X \in \mathbb{R}^{B \times N \times D}$ 执行完全向量化、免训练的两阶段压缩：

1. **分批显著性 × 余弦多样性（MMR）锚点选择**  
   在加速器上以原生半精度（`fp16`/`bf16`）单次 GEMM 计算两两余弦相似度矩阵 $S = \hat{X}\hat{X}^\top$，通过固定轮次向量化 MMR 迭代筛选 $K$ 个锚点，同时权衡归一化显著性 $s_i$（支持 VLM 外部查询注意力或内在范数+区分度）、与已选锚点的余弦新颖度以及全局簇冗余密度。
2. **加权余弦残差 Token 合并（Weighted Cosine Residual Merging）**  
   为每个被剪枝 Token $p$ 找到最相似保留锚点 $a^*(p) = \arg\max_{a \in \mathcal{A}} \cos(x_p, x_a)$；当相似度超过门控阈值 $\tau$ 时，以归一化加权平均将其折叠进锚点，并累计锚点有效权重 $m_a$（支持下游 `log(m_a)` 比例注意力），既防止无关噪声污染特征，又保持冻结下游层所需的特征尺度与全局能量守恒：
   $$\tilde{x}_a = \frac{x_a + \sum_{p: a^*(p)=a} w_p x_p}{1 + \sum_{p: a^*(p)=a} w_p}, \qquad m_a = 1 + \sum_{p: a^*(p)=a} w_p$$

---

## 可视化验证与真实实测数据

### 1. 加速比–表征保真度 Pareto 前沿（`N = 1024`）

<p align="center">
  <img src="docs/pareto_frontier.png" alt="Apple Silicon MPS 实测加速比与表征保真度 Pareto 前沿图" width="100%" />
</p>

### 2. 2D 空间 Patch 保留与残差合并热力图（`24×24 = 576 → 288 Tokens，50% 预算`）

<p align="center">
  <img src="docs/token_retention_map.png" alt="24x24 空间 Patch 保留与残差合并对比热力图" width="100%" />
</p>

### 3. Apple Silicon 真实同步实测结果

以下表格数值与 [`benchmarks/results/vision_pruning_apple_silicon.json`](benchmarks/results/vision_pruning_apple_silicon.json) **100% 逐项一致**，可通过以下命令一键复现：

```bash
antares-lab bench --config configs/apple_silicon_mps.yaml
```

- **实测硬件**：Apple M5（16.0 GB 统一内存），PyTorch `mps` 后端，macOS 26.4 (`arm64`)
- **软件环境**：Python `3.12.16`，PyTorch `2.15.0`，`float16`
- **工作负载**：16 层 Transformer Prefill 栈（`D = 1024`，`H = 16`，GQA `H_kv = 4`，SwiGLU `mlp_ratio = 4.0`，`B = 1`），`warmup = 6`，`timed = 20`，`seed = 42`

#### 高分辨率序列：`N = 1024`（`32×32` Patch，基线 Prefill = `53.25 ms`，KV Cache = `16.00 MiB`）

| 策略 | 保留率 | 保留 Token | KV Cache (MiB) | 剪枝耗时 (ms) | Prefill (ms) | E2E 中位 / P95 (ms) | Prefill 加速 | E2E 加速 | 全局池化余弦 ↑ | 查询注意力余弦 ↑ | 查询相对 L2 ↓ | 前景召回率 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *基线（未压缩）* | 100% | 1024 | 16.00 (-0%) | 0.00 | 53.25 | 53.25 / 53.45 | 1.00× | 1.00× | 1.0000 | 1.0000 | 0.0000 | 100.0% |
| `uniform_stride` | 75% | 768 | 12.00 (-25%) | 0.78 | 39.06 | 40.08 / 40.94 | 1.36× | 1.33× | 0.9993 | 0.9942 | 0.0733 | 69.8% |
| `norm_saliency` | 75% | 768 | 12.00 (-25%) | 0.77 | 39.25 | 39.73 / 39.92 | 1.36× | 1.34× | 0.9879 | 0.9997 | 0.0410 | 100.0% |
| `attention_saliency` | 75% | 768 | 12.00 (-25%) | 0.75 | 39.16 | 39.66 / 40.05 | 1.36× | 1.34× | 0.9863 | 0.9997 | 0.0281 | 100.0% |
| **`div_merge`** | **75%** | **768** | **12.00 (-25%)** | **3.47** | **40.55** | **44.13 / 45.74** | **1.31×** | **1.21×** | **1.0000** | **1.0000** | **0.0384** | **100.0%** |
| `uniform_stride` | 50% | 512 | 8.00 (-50%) | 0.61 | 26.04 | 26.57 / 26.91 | 2.05× | 2.00× | 0.9992 | 0.9863 | 0.1218 | 49.7% |
| `norm_saliency` | 50% | 512 | 8.00 (-50%) | 0.66 | 26.07 | 26.55 / 26.60 | 2.04× | 2.01× | 0.8768 | 0.9988 | 0.0979 | 100.0% |
| `attention_saliency` | 50% | 512 | 8.00 (-50%) | 0.53 | 26.05 | 26.41 / 26.57 | 2.04× | 2.02× | 0.8262 | 0.9975 | 0.0759 | 100.0% |
| **`div_merge`** | **50%** | **512** | **8.00 (-50%)** | **3.62** | **26.41** | **29.95 / 30.29** | **2.02×** | **1.78×** | **1.0000** | **0.9998** | **0.0743** | **100.0%** |
| `uniform_stride` | 25% | 256 | 4.00 (-75%) | 0.40 | 13.62 | 13.87 / 13.91 | 3.91× | 3.84× | 0.9978 | 0.9707 | 0.2080 | 24.0% |
| `norm_saliency` | 25% | 256 | 4.00 (-75%) | 0.43 | 13.62 | 13.90 / 13.99 | 3.91× | 3.83× | 0.6654 | 0.8970 | 0.3417 | 63.8% |
| `attention_saliency` | 25% | 256 | 4.00 (-75%) | 0.37 | 13.64 | 14.06 / 16.13 | 3.90× | 3.79× | 0.3386 | 0.7495 | 0.3806 | 76.6% |
| **`div_merge`** | **25%** | **256** | **4.00 (-75%)** | **3.70** | **13.97** | **17.72 / 17.85** | **3.81×** | **3.01×** | **0.9998** | **0.9972** | **0.1239** | **67.4%** |

#### 标准 ViT-L/14 序列：`N = 576`（`24×24` Patch，基线 Prefill = `34.36 ms`，KV Cache = `9.00 MiB`）

| 策略 | 保留率 | 保留 Token | KV Cache (MiB) | 剪枝耗时 (ms) | Prefill (ms) | E2E 中位 / P95 (ms) | Prefill 加速 | E2E 加速 | 全局池化余弦 ↑ | 查询注意力余弦 ↑ | 查询相对 L2 ↓ | 前景召回率 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *基线（未压缩）* | 100% | 576 | 9.00 (-0%) | 0.00 | 34.36 | 34.36 / 34.56 | 1.00× | 1.00× | 1.0000 | 1.0000 | 0.0000 | 100.0% |
| `uniform_stride` | 50% | 288 | 4.50 (-50%) | 0.42 | 21.82 | 22.04 / 22.16 | 1.57× | 1.56× | 0.9972 | 0.9780 | 0.1630 | 47.5% |
| `norm_saliency` | 50% | 288 | 4.50 (-50%) | 0.42 | 21.85 | 22.11 / 22.28 | 1.57× | 1.55× | 0.8435 | 0.9991 | 0.0958 | 100.0% |
| `attention_saliency` | 50% | 288 | 4.50 (-50%) | 0.40 | 21.81 | 22.10 / 22.23 | 1.58× | 1.55× | 0.7692 | 0.9932 | 0.1262 | 100.0% |
| **`div_merge`** | **50%** | **288** | **4.50 (-50%)** | **2.11** | **22.41** | **24.33 / 24.61** | **1.53×** | **1.41×** | **1.0000** | **0.9997** | **0.0862** | **100.0%** |
| `uniform_stride` | 25% | 144 | 2.25 (-75%) | 0.32 | 12.60 | 12.78 / 12.80 | 2.73× | 2.69× | 0.9984 | 0.9564 | 0.2658 | 24.0% |
| `norm_saliency` | 25% | 144 | 2.25 (-75%) | 0.33 | 12.62 | 12.80 / 12.84 | 2.72× | 2.68× | 0.6508 | 0.8131 | 0.4762 | 59.3% |
| `attention_saliency` | 25% | 144 | 2.25 (-75%) | 0.30 | 12.61 | 12.75 / 12.79 | 2.72× | 2.69× | 0.3651 | 0.7194 | 0.4418 | 70.6% |
| **`div_merge`** | **25%** | **144** | **2.25 (-75%)** | **2.21** | **12.83** | **15.12 / 15.53** | **2.68×** | **2.27×** | **0.9990** | **0.9922** | **0.1562** | **64.2%** |

> **工程权衡说明**：在 16 层 `D=1024` 轻量栈上，`DivMerge` 的 8 轮向量化 MMR + 残差合并开销为 `2.1–3.7 ms`（对比简单 Top-k / 步长基线的 `0.3–0.8 ms`），但依然实现了 **3.01× 端到端加速**（纯 Prefill **3.81×**，KV Cache **-75%**），同时将查询重建误差相比 `AttentionSaliency` 降低 **3.1×**（`0.124` vs `0.381`），前景细节召回相比 `UniformStride` 提升 **2.8×**（`67.4%` vs `24.0%`）。在 28–36 层的 7B+ 生产级 VLM（见 `configs/cuda_a100_7b.yaml`）中，该固定剪枝开销占比将进一步摊薄至 2% 以下。

---

## 快速开始

### 安装环境（推荐使用 `uv`）

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

查看当前计算设备并复现基准实验：

```bash
# 查看自动识别的加速设备与 PyTorch 信息
antares-lab info

# 在 Apple Silicon MPS 上运行完整基准并重新生成 JSON 与高清图表
antares-lab bench --config configs/apple_silicon_mps.yaml

# 在 NVIDIA A100/H100 节点上运行 7B 规模消融配置
antares-lab bench --config configs/cuda_a100_7b.yaml
```

### PyTorch 与 HuggingFace VLM 零侵入接入

```python
import torch
from antares_lab import DivMergePruner, HuggingFaceVisionPrunerHook, TokenBudget

# 1. 直接张量调用（兼容 CUDA / MPS / CPU）
vision_tokens = torch.randn(1, 576, 1024)
pruner = DivMergePruner(saliency_weight=0.55, merge_threshold=0.35)
out = pruner.prune(vision_tokens, TokenBudget(keep_ratio=0.50))

# 2. 零魔改挂载至 HuggingFace SigLIP / CLIP / Qwen2.5-VL / SmolVLM 视觉塔或投影层
hook = HuggingFaceVisionPrunerHook(
    pruner=pruner,
    budget=TokenBudget(keep_ratio=0.50),
    preserve_prefix_tokens=1,  # 若存在前置 [CLS] Token，自动保留不被剪枝
)
with hook.attach(model.vision_tower):
    outputs = model.vision_tower(pixel_values)
```

### 轨道 2 基础核心：GRPO 策略优化（`antares_lab.decision`）

```python
import torch
from antares_lab.decision import GRPOConfig, GRPOOptimizer, TrajectoryBatch

grpo = GRPOOptimizer(
    GRPOConfig(clip_eps_low=0.2, clip_eps_high=0.28, kl_coef=0.04, normalize_std=True)
)
batch = TrajectoryBatch(
    rewards=torch.tensor([[0.0, 0.25, 0.75, 1.0]]),
    old_log_probs=old_lp,
    new_log_probs=new_lp,
    ref_log_probs=ref_lp,
    response_mask=response_mask,
)
loss, metrics = grpo.compute_loss(batch)
```

---

## 双轨演进路线图

- **轨道 1 — 生成模型优化（`antares_lab.generative`）**
  - [x] **v0.1**：统一 `BaseVisionTokenPruner` 接口、4 种向量化策略（`UniformStride`、`NormSaliency`、`AttentionSaliency`、旗舰 `DivMerge`）、`HuggingFaceVisionPrunerHook`、Apple Silicon MPS 与 CUDA 配置。
  - [ ] **v0.2**：面向 Qwen2.5-VL / InternVL 动态多图切片的自适应预算分配，以及 TextVQA / DocVQA / ChartQA 端到端精度–TTFT 评测。
  - [ ] **v0.3**：分层渐进式 Prefill 剪枝调度与 KV-Cache 混合精度量化联合优化。
- **轨道 2 — 决策与 RL 后训练（`antares_lab.decision`）**
  - [x] **v0.1**：`TrajectoryBatch`、`PolicyOptimizer` 协议、无 Critic 组内相对优势（含零方差退化保护与 Dr. GRPO 去标准差开关）、Schulman-$k_3$ KL 估计器与 DAPO 非对称裁剪目标。
  - [ ] **v0.2**：可验证奖励（RLVR）数学/代码/视觉推理训练闭环与动态组大小策略。
  - [ ] **v0.3**：打通轨道 1 与轨道 2，利用压缩视觉上下文大幅降低多模态 GRPO Rollout 显存与吞吐成本。

---

## 代码质量与测试

```bash
ruff check .
ruff format --check .
pytest -v
```

本项目基于 [MIT License](LICENSE) 开源。
