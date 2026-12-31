<div align="center">

# Antares Lab

**面向多模态大模型、强化学习后训练与端到端生成式推荐智能体的开源模型优化研究实验室**

*三大统一研究轨道与可复现 PyTorch 工程实现 · 作者：[Ethan Pu (`antares-ethan`)](https://github.com/antares-ethan)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B%20%7C%20CUDA%20%7C%20MPS%20%7C%20CPU-EE4C2C.svg)](pyproject.toml)
[![CI](https://img.shields.io/badge/CI-ruff%20%2B%20pytest-22C55E.svg)](.github/workflows/ci.yml)

[English](README.md) | **简体中文**

</div>

---

## 项目全景（`v0.7`）

**Antares Lab** 是一个结构清晰、跨硬件可复现的模型优化研究代码库，将**AI 驱动软硬件协同与融合算子合成**、**多模态推理效率优化**、**自投机解码与测试时算力缩放**以及**百万级端到端生成式推荐智能体**统一在互相关联的研究轨道之下：

| 研究轨道 | 核心模块 | 版本 | 核心算法与实测亮点 |
| :--- | :--- | :---: | :--- |
| **Core 基础设施** | `antares_lab.core` | 已验证 | `CUDA → MPS → CPU` 自动设备调度、确定性随机种子、严格同步的端到端延迟与显存 Profiler、JSON/Markdown 报告器 |
| **轨道 4 · HW/SW 算子协同** | `antares_lab.kernels` | **v0.7 新增** | **融合在线 Softmax 与零物化 `Sink-KIVI` 解码核 × Triton 合成器 × 差分双门禁 × Arbor UCB1 搜索**：峰值暂存区压降 **`128.0×`**（`16,384 → 128 KB`，叠加 `DivMerge` 降 `85.3×`）、最差误差 **`1.49e-07`**、**`29/29`** 差分等价全绿 + **`4/4`（100%）** 奖励作弊拦截、16K Arbor Roofline 达 **`28.45×`（H100 4-bit）** / **`30.76×`（H100 2-bit）** / **`15.20×`（B200 2-bit）**（`6.99×–10.63×` HBM 省流、`11/11` 全 masked `tl.load`）+ [架构蓝图 RFC](docs/architecture/hw-sw-kernel-codesign.zh-CN.md) |
| **轨道 1 · 多图动态渐进剪枝** | `antares_lab.generative.vision_token_pruning` | **v0.6** | **多图动态切片预算 × 跨层渐进式 VLM 剪枝（`Hybrid Dynamic + Pyramid`）**：Qwen2.5-VL 原生切片 + 4 维熵感知注水分配（**前景召回 `+35.9 pp`**、50% 达 **`100%` 召回**、L2 较 Attn 低 **`9.4×`**）、**`1.48×–1.83×`** 实测墙钟 TTFT 加速（省 **`53%–74%`** KV、**`90.3%`** 前景召回对比 `FastV` 坍塌至 `1.7%`）、叠加 `Sink-KIVI` 实现 **`6.16×–7.54×`（4-bit）** / **`11.18×`（2-bit）** 总 KV 压缩（余弦 `0.9987`）+ [架构蓝图 RFC](docs/architecture/dynamic-progressive-vlm-pruning.zh-CN.md) |
| **轨道 1 × 2 · SpecTTS & Loop** | `antares_lab.generative.speculative` + `antares_lab.decision.test_time_scaling` | **v0.5** | **免辅助模型 Layer-Skip 自投机解码 × 神经 PRM 测试时算力缩放**（**`1.93×`** 墙钟加速、**100% 贪心一致**、解析 L1 `1.14e-07`、**PRM `45.3% → 85.8%`**、等耗时 **`+12.6 pp`**）+ **GLM-5.4 Loop Transformer 48h 实证**（**`1.48×`** Post-Loop-1 早退提速、`-26.3%` 1M MLA KV）+ [SpecTTS RFC](docs/architecture/self-speculative-tts.zh-CN.md) · [GLM-5.4 复盘](docs/architecture/glm54-loop-transformer-48h-report.zh-CN.md) |
| **轨道 3 · 生成式推荐 Agent** | `antares_lab.rec_agent` | **v0.4** | **百万级端到端生成式推荐智能体**：**100 万 SID 压缩 CSR/Bitset 前缀树**（`25.69 MiB`、`26.94 B/item`、较指针树省 **49.6×**、5 万缺货切换 `5.61 ms`）+ **超长历史 `rec_agent × Sink-KIVI`**（**5.90× 解码加速、3.08×–4.95× KV 压缩、2-bit 误差降 6.7×**）+ **ETEGRec 交替联合对齐** + **RQ-VAE + GRPO**（**NDCG@10 +75%、100% 合规、81% 冷启动召回**）+ [架构蓝图 RFC](docs/architecture/generative-rec-agent.zh-CN.md) |
| **轨道 1 · 稀疏注意力** | `antares_lab.generative.sparse_attention` | **v0.3** | **三分支原生稀疏注意力（`NSA`）**（重叠压缩粗粒度 + GQA 共享细粒度块选择 + 分块局部滑窗 + 可学习 Sigmoid 门控）与 **`NSA × Sink-KIVI`** 协同设计（**`S=4096` 解码加速 3.92×、NIAH 召回 94.4%、有效解码 KV 带宽压降 18.21×**）+ [架构蓝图 RFC](docs/architecture/native-sparse-attention.zh-CN.md) |
| **轨道 1 · KV 量化** | `antares_lab.generative.kv_quant` | **v0.2** | **`Sink-KIVI`** 真实 `uint8` 位打包 2/4/8-bit 非对称 KV-Cache 量化（逐通道 Key + 逐 Token Value + FP16 Sink/近窗保护）与 **`DivMerge × Sink-KIVI`** 联合压缩（**12.56× 压缩保持 0.9991 余弦**，极限 **20.21×**） |
| **轨道 2 · 决策与 RL** | `antares_lab.decision` | **v0.1–v0.6** | 强类型 `TrajectoryBatch` / `PolicyOptimizer` 契约、无 Critic **`GRPOOptimizer`**（组内相对优势、Dr. GRPO、Schulman-$k_3$ KL、DAPO Clip-Higher）与 **`ProcessRewardScorer`** 测试时验证器 |

全套代码在**本地 PyTorch 后端（`MPS` / `CPU`）**开箱即用，并内置 **NVIDIA CUDA（`A100` / `H100` / `B200`）** 声明式 YAML 与 `benchmarks/cloud_gpu/` 单卡复现脚本。

---

## 1. AI 驱动软硬件协同与融合算子自动合成（`antares_lab.kernels`）— v0.7

> 完整闭环调度 IR、FlashAttention-2 重算反向、逐通道 Key 代数 Dot-FMA 融合、Triton AST/SRAM 检查器、防奖励作弊双门禁、Arbor UCB1 树搜索与 H100/B200 脚本：**[架构蓝图 RFC（简体中文）](docs/architecture/hw-sw-kernel-codesign.zh-CN.md)** | **[Architecture Blueprint RFC (English)](docs/architecture/hw-sw-kernel-codesign.md)**

非融合 `cache.materialize() + SDPA` 解码会浪费 `6.99×–10.63×` HBM 流量并导致每层瞬态暂存区暴涨至 `16,384 KB`（`S = 4096`），而无约束的自动 Kernel 生成则容易引入无 mask 越界访存、核内宿主同步、SRAM 越界或静默丢弃 `DivMerge` 权重等奖励作弊。`antares_lab.kernels`（`v0.7`）构建了跨硬件闭环算子协同引擎：

1. **零物化分块 `Sink-KIVI` 与在线 Softmax 核（`fused_sink_kivi.py`）**：直接流式直读 FP16 Sink、2/4/8-bit 位打包中段与 FP16 近窗，**0 次调用 `materialize()`**（`S=4096, BN=32` 峰值暂存区压降 **`128.0×`**），支持逐通道 Key 代数 Dot-FMA 融合、`DivMerge` `log(token_weights)`、Split-KV 精确 LSE 归约与重算反向（`dQ/dK/dV`）。
2. **调度特化 Triton 合成器与双门禁防作弊体系（`triton_codegen.py` + `verifier.py`）**：生成 ~236 行可编译双 `@triton.jit` 核源码（**`11/11` 全 masked `tl.load`，0 unmasked**），串联确定性 AST/SRAM 检查器与 29 用例多工况差分等价验真器（非 2 次幂、`±12` 尖峰、`scale == 0`、反向梯度与 Top-1 一致性）。
3. **验真门控 Arbor UCB1 树搜索（`specs.py` + `verifier.py`）**：在 `A100` / `H100` / `B200` 架构画像上探索 `FusedAttentionSchedule`，任何未过双门禁的候选强制 **Reward = `0.0`**。

<p align="center">
  <img src="docs/kernel_codesign_frontier.png" alt="Antares Lab v0.7 AI 驱动软硬件协同四联图：零物化暂存区压降、H100/B200 Roofline 缩放、Arbor UCB1 树搜索与差分等价双门禁" width="100%" />
</p>

### v0.7 软硬件协同基准实测（`benchmarks/results/kernel_codesign_local.json`）

可通过 `antares-lab bench-kernels --config configs/kernel_codesign_local.yaml` 在约 4 秒内完整复现（PyTorch `2.15.0`，`MPS Backend`，`float32`，`seed=42`；实时 CUDA + Triton 压测脚本见 `benchmarks/cloud_gpu/run_kernel_codesign_h100.sh`，1× H100 预估 `$0.35–$0.75/次`）：

| 协同维度 | `v0.7.0` 实测指标 | 基线对比 |
| :--- | :--- | :--- |
| **零物化解码暂存区**（`Suite A`, `S=4096`） | **`128.0×`** 压降（`16,384 → 128 KB`, `BN=32`）；叠加 `DivMerge` + `SKV=4` 压降 **`85.3×`**（`192 KB`） | 最差绝对误差 **`1.49e-07`**、余弦 **`1.000000`**、Top-1 **`100.0%`**、`0` 次 `materialize()` |
| **差分等价与对抗故障门禁**（`Suite B`） | **`29/29 PASS`**（前向 `<=9.36e-06`、反向 `<=2.67e-05`、Top-1 **`100%`**） | **`4/4（100%）`** 注入故障全拦（无 mask `tl.load`、`torch.item()`、A100 SRAM 越界、丢弃 `DivMerge` 权重） |
| **Arbor UCB1 · `H100 SXM`**（`Suite C`, `S=16384`） | 4-bit **`28.45×`**（`6.99×` HBM / `97.0%` SM）· 2-bit **`30.76×`**（**击败 Random `29.54×`**，`10.63×` HBM） | 全部优胜调度产出 **`11/11` masked `tl.load`**（0 unmasked） |
| **Arbor UCB1 · `B200 SXM`**（`Suite C`, `S=16384`） | 4-bit **`14.89×`**（`6.99×` HBM / `86.5%` SM）· 2-bit **`15.20×`**（**击败 Random `13.63×`**，`10.63×` HBM） | 揭示 Blackwell 固定双核发射底噪（`7.0 μs` vs `~1.0 μs` 访存），指明持久化单核方向 |

---

## 2. 多图动态切片预算与跨层渐进式 VLM 剪枝 — v0.6

> 完整 4 维复杂度推导、有效集注水与 Hamilton 整数守恒、$O(T_{\text{suffix}} \cdot S)$ 活体交叉注意力提取、`DivMerge` 跨阶段累积质量守恒与 7B 级 H100 复现脚本：**[架构蓝图 RFC（简体中文）](docs/architecture/dynamic-progressive-vlm-pruning.zh-CN.md)** | **[Architecture Blueprint RFC (English)](docs/architecture/dynamic-progressive-vlm-pruning.md)**

异构多图与高分切片请求同时包含高密 OCR/代码截图、稀疏幻灯片与近似重复帧。均匀剪枝会严重饿死高密切片，而浅层单点剪枝（`FastV`）在多图场景下会出现跨模态坍塌（前景召回跌至 **`1.6%–1.9%`**）。`antares_lab.generative.vision_token_pruning`（`v0.6`）统一交付三层免训练机制：

1. **原生分辨率切片与 4 维熵感知注水分配（`EntropyDynamicBudgetAllocator`）**：融合有界秩 von Neumann 频谱熵（$M_{\text{cap}}=128$，`<1 ms`）、2D 局部空间差异、因果阈值化跨切片新颖度（$\tau=0.65$）与查询相关性，由 `waterfill_integer_allocation` 严格守恒分配整数配额。35% 全局预算下自动保住 `Dense Code` **`100%`**、`Dense Doc` **`57%`**，同时将 `Sparse Slide` 压至 **`14%`**、`Dup Frame` 压至 **`5%`**。
2. **跨层渐进式预填（`ProgressiveVLMPrefillStack` + `Hybrid Dynamic + Pyramid`）**：Layer-0 前置裁剪冗余切片，随后在信息视界护栏（$\eta=0.75$）内按 $O(T_{\text{suffix}}\cdot S)$ 零 $S^2$ 显存实时交叉注意力多阶段渐进压缩，并通过 **`DivMergePruner` 累积质量守恒**保持 $+\log(m_j)$ 比例注意力校准。
3. **`Progressive × Sink-KIVI` 乘法 KV 协同**：将层均序列压降与真实 `uint8` 位打包 `Sink-KIVI` 4-bit/2-bit 量化直接叠加。

<p align="center">
  <img src="docs/dynamic_progressive_vlm_frontier.png" alt="Antares Lab v0.6 多图动态切片预算与跨层渐进式 VLM 剪枝四联图" width="100%" />
</p>

### v0.6 多图动态与跨层渐进协同实测（`benchmarks/results/dynamic_progressive_local.json`）

可通过 `antares-lab bench-vlm-dynamic --config configs/dynamic_progressive_local.yaml` 在约 18.5 秒内完整复现（PyTorch `2.15.0`，`MPS Backend`，`float16`，`seed=42`；7B 级 H100 脚本见 `benchmarks/cloud_gpu/run_dynamic_progressive_h100.sh`）：

| 协同维度 | `v0.6.0` 实测指标 | 基线对比 |
| :--- | :--- | :--- |
| **异构多图动态分配**（`Suite A`, `1,984` Token） | **`Dynamic + DivMerge`**：`25%/35%/50%` 前景召回 **`64.3% / 82.1% / 100.0%`**（较均匀 **`+31.2 / +35.9 / +34.5 pp`**） | `35%` L2 `0.0241`（较 `Dynamic + Attn` 压降 **`9.4×`**）；`50%` L2 `0.0003`（较均匀压降 **`110×`**） |
| **35% 逐切片精确注水** | `Dense Code` **`100%`** · `Dense Doc` **`57%`** · `Sparse Slide` **`14%`** · `Dup Frame` **`5%`** | 均匀方案各留 `35%`，重复帧浪费 201 Token |
| **跨层渐进预填**（`Suite B`, `16L D=1024`, `268.5M`） | **`Hybrid Dynamic + Pyramid`**：墙钟 TTFT 加速 **`1.26× / 1.48× / 1.52× / 1.83×`**（`151.5 → 82.9 ms`）、KV 省 **`39.8%–73.7%`**、`35%/25%` 召回 **`90.3% / 65.4%`**、后缀余弦 **`1.00000 / 0.99998`** | `FastV` 召回坍塌至 `1.6%–1.9%`；平面 `PyramidDrop` 仅 `39.0% / 16.5%` |
| **乘法 `Progressive × Sink-KIVI`**（`Suite C`） | **`Hybrid 35% + 4-bit`**：**`6.16×`** KV（`127.0 → 20.6 MiB`，余弦 **`0.99872`**，`90.3%` 召回）· **`Hybrid 25% + 4-bit`**：**`7.54×`**（`16.8 MiB`，余弦 **`0.99867`**） | **`Hybrid 25% + 2-bit`** 极限达 **`11.18×`**（`11.4 MiB`，余弦 `0.96857`） |

---

## 3. Layer-Skip 自投机解码 × PRM 测试时算力缩放（`SpecTTS`）— v0.5

> 完整无损拒绝采样证明、早层 KV 复用回滚不变量、倒 U 墙钟曲面规律、算力最优拐点分析与 Loop Transformer 架构延展：**[架构蓝图 RFC（简体中文）](docs/architecture/self-speculative-tts.zh-CN.md)** | **[Architecture Blueprint RFC (English)](docs/architecture/self-speculative-tts.md)**

测试时算力缩放（Test-Time Compute Scaling）通过并行生成 $N$ 条思维链并用过程奖励模型（PRM）验分大幅提升推理准确率，但会让自回归解码耗时成倍膨胀。`SpecTTS` 在单一权重模型内协同打通两条正交加速路径：

1. **免辅助模型 Layer-Skip 自投机引擎（`antares_lab.generative.speculative`）**：直接用目标模型自身前 `0 .. E-1` 层起草 $K$ 个 Token，通过支持每层独立长度与 $O(1)$ 回滚的 `SpeculativeKVCache` 缓存早层 KV 与隐藏态，并行验证阶段**仅执行剩余层 `E .. N-1`**。向量化无损拒绝采样与残差分布 $\text{norm}(\max(0, p-q))$ 保证**解析 L1 误差 `1.14e-07`**、**MC TV `0.0086`**（较 `0.4500` 压降 `52.3×`）及 **100% 贪心逐 Token 一致**。
2. **多退出点 KL 自蒸馏（`compute_early_exit_loss`）**：将早退层向截断梯度的最终层自蒸馏，把 `E=2/12`（跳 83.3%）未见序列接受率从 **`19.0% → 71.8%`**（`4.36 tok/round`，顺序层步省 **`2.45×`**，领先选择性跳层 `34.6% / 1.47×`）。
3. **神经 PRM 测试时缩放引擎（`antares_lab.decision.test_time_scaling`）**：内置可训练 `ProcessRewardScorer`（均摊耗时仅 **`0.3 μs/traj`**，`<0.01%` 占比）、5 种步级聚合（`min`/`prod`/`mean`/`last`/`log_mean_exp`）、`weighted_majority_vote`、多样性束选 `prm_beam_select` 与注水法 `allocate_compute_optimal_budget`。

<p align="center">
  <img src="docs/spec_tts_frontier.png" alt="Antares Lab v0.5 SpecTTS 联合前沿四联图：多退出点自蒸馏、真实墙钟加速曲面、神经 PRM 测试时缩放与端到端延迟-准确率前沿" width="100%" />
</p>

### v0.5 SpecTTS 联合协同基准实测（`benchmarks/results/spec_tts_local.json`）

可通过 `antares-lab bench-spec-tts --config configs/spec_tts_local.yaml` 完整复现（PyTorch `2.15.0`，`MPS Backend`，`float32`，`seed=42`；7B 级 CUDA 复现脚本见 `benchmarks/cloud_gpu/run_spec_tts_h100.sh`）：

| 协同维度 | `v0.5.0` 实测指标 | 基线对比 |
| :--- | :--- | :--- |
| **无损拒绝采样验真** | 解析 L1 **`1.14e-07`**，MC TV **`0.0086`**（压降 **`52.3×`**），**100.0% 贪心一致** | 原始草稿偏差 `0.4500`；理论接受率 `0.5500` vs 实测 `0.5485` |
| **多退出点自蒸馏**（`Suite A1`, `E=2/12`） | 接受率 **`71.8%`**，**`4.36 tok/round`**，顺序层步节省 **`2.45×`** | 标准 CE `19.0%`（`1.06×`）；选择性跳层 `34.6%`（`1.47×`） |
| **真实墙钟吞吐峰值**（`Suite A2`, `529.84M`） | **`1.93×`** 墙钟加速（`105.98 vs 54.90 tok/s`，`452.9 vs 874.3 ms`），`E=3/12 K=8`，**0 辅助权重** | `E=2/12` 呈经典倒 U 曲线（`K=6` 见顶 `1.59×`，`K=8` 回落 `1.37×`） |
| **神经 PRM 测试时缩放**（`Suite B`, `3,840` 轨迹） | **`PRM 加权多数 (min)`**：**`45.3% → 85.8%`**（`+40.5 pp`），验分仅 **`0.3 μs/traj`** | 多数投票停滞 `45.0%`；ORM `last` 停滞 `50.0%`；算力最优均 `N=12` 再增 **`+1.0 pp`**（`83.1%`） |
| **联合 `SpecTTS` 延迟前沿**（`Suite C`） | `N=32` 端到端提速 **`1.93×`**（`27.98 s → 14.49 s`），等耗时 `~1.8 s` 提分 **`+12.6 pp`**（`71.4%` vs `58.8%`） | 与原生解码 + PRM 精度完全无损一致（`N=32` 同为 `85.8%`） |

---

## 4. 原生稀疏注意力（`NSA`）与 `Sink-KIVI` 协同设计（`antares_lab.generative.sparse_attention`）— v0.3

> 完整数学因果不变量、GQA 硬件分块、`G = l'` 分页 KV 对齐与诚实实验边界：**[架构蓝图 RFC（简体中文）](docs/architecture/native-sparse-attention.zh-CN.md)** | **[Architecture Blueprint RFC (English)](docs/architecture/native-sparse-attention.md)**

遵循硬件对齐的三分支原生稀疏注意力范式（Yuan et al., 2025），`antares_lab.generative.sparse_attention` 通过逐头可学习 Sigmoid 门控（`BranchGateMLP`）融合三条严格因果注意力分支：

1. **重叠压缩粗粒度全局分支（`TokenCompressor`）**：带块内位置编码与块均值残差的可学习 MLP（`l = 32, d = 16`）压缩全局上下文，并零额外开销提供粗粒度路由概率 $p_t^{\text{cmp}}$，以重叠步长弥合细粒度选择块边界。
2. **GQA 共享细粒度块选择分支（`selected_block_attention`）**：经精确分数重合矩阵 $M \in \mathbb{R}^{N_{\text{cmp}} \times N_{\text{slc}}}$ 将 $p_t^{\text{cmp}}$ 质量守恒地映射至选择块，按 KV 组聚合全部 $G = H_q / H_{kv}$ 个头的重要性分数，锁定起始锚点与局部块，每组仅 Gather 一次细粒度块（`l' = 64`）并施加精确 Token 级因果掩码。
3. **分块局部滑窗分支（`sliding_window_attention`）**：以 $O(S_q \cdot w)$ 显存保留高频局部语义，彻底避免实例化 $O(S^2)$ 稠密掩码。
4. **正交 `NSA × Sink-KIVI` 协同设计（`G = l' = 64`）**：将解码活跃 Token 稀疏度（`5.34×`）与真实 `uint8` 位打包 `Sink-KIVI` 量化存储压缩（4-bit `3.41×` / 2-bit `5.87×`）相乘，实现 **`18.21×`–`31.36×` 有效解码 KV 带宽压降**。

<p align="center">
  <img src="docs/sparse_attention_frontier.png" alt="原生稀疏注意力解码缩放、NIAH 跨块边界召回与 NSA x Sink-KIVI 协同压缩前沿图" width="100%" />
</p>

### 套件 A · 批量缓存解码缩放与 NIAH 召回（`B = 16`，8:1 GQA `32:4`，`D_head = 64`，`benchmarks/results/sparse_attn_local.json`）

可通过 `antares-lab bench-sparse --config configs/sparse_attn_local.yaml` 一键复现（PyTorch `2.15.0`，`MPS Backend`，`float16`，`seed=42`，NSA `l=32, d=16, l'=64, n=6, w=128`）：

| 上下文 `S` | 方法 | 解码中位 / P95 (ms) | 加速比 | 活跃解码 KV | 解码 KV 压降 | 注意力余弦 ↑ | 相对 L2 ↓ | NIAH 召回 ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1024 | `dense_sdpa` | 2.431 / 2.885 | 1.00× | 1024 | 1.00× | 1.0000 | 0.0000 | 100.0% |
| 1024 | `block_topk` | 1.466 / 1.746 | 1.66× | 400 | 2.56× | 0.9324 | 0.1626 | 69.4% |
| 1024 | **`nsa_3branch`** | **1.840 / 2.095** | **1.32×** | **575** | **1.78×** | **0.9743** | **0.0955** | **90.3%** |
| 2048 | `dense_sdpa` | 4.613 / 4.713 | 1.00× | 2048 | 1.00× | 1.0000 | 0.0000 | 100.0% |
| 2048 | `block_topk` | 1.662 / 1.843 | 2.78× | 416 | 4.92× | 0.9228 | 0.1696 | 73.6% |
| 2048 | **`nsa_3branch`** | **1.995 / 2.247** | **2.31×** | **639** | **3.21×** | **0.9650** | **0.1124** | **91.7%** |
| 4096 | `dense_sdpa` | 9.106 / 9.499 | 1.00× | 4096 | 1.00× | 1.0000 | 0.0000 | 100.0% |
| 4096 | `sliding_window` | 0.443 / 0.460 | 20.57× | 128 | 32.00× | 0.0854 | 1.2841 | 0.0% |
| 4096 | `block_topk` | 2.013 / 2.241 | 4.53× | 448 | 9.14× | 0.9012 | 0.1904 | 75.0% |
| 4096 | **`nsa_3branch`** | **2.323 / 2.558** | **3.92×** | **767** | **5.34×** | **0.9668** | **0.1757** | **94.4%** |

### 套件 C · `NSA 三分支 × Sink-KIVI` 联合协同前沿（`S = 4096`，16 层 GQA，`G = 64 = l'`）

| 协同压缩配置 | 有效比特 | 16 层 KV (MiB) | 存储压缩比 | 活跃稀疏度 | 有效解码带宽压降 | 注意力余弦 ↑ | 相对 L2 ↓ | NIAH 召回 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense SDPA · FP16 | 16.00 | 64.00 (-0.0%) | 1.00× | 1.00× | 1.00× | 1.0000 | 0.0000 | 100.0% |
| NSA 3-Branch · FP16 | 16.00 | 64.00 (-0.0%) | 1.00× | 5.34× | 5.34× | 0.9668 | 0.1757 | 94.4% |
| NSA × Naive Per-Token 4-bit | 4.50 | 18.00 (-71.9%) | 3.56× | 5.34× | 18.99× | 0.9407 | 0.3336 | 91.7% |
| **NSA × Sink-KIVI 4-bit（协同甜点）** | **4.69** | **18.76 (-70.7%)** | **3.41×** | **5.34×** | **18.21×** | **0.9631** | **0.2283** | **94.4%** |
| NSA × Naive Per-Token 2-bit | 2.50 | 10.00 (-84.4%) | 6.40× | 5.34× | 34.18× | 0.1717 | 1.2923 | 80.6% |
| **NSA × Sink-KIVI 2-bit（极限压缩）** | **2.72** | **10.90 (-83.0%)** | **5.87×** | **5.34×** | **31.36×** | **0.8845** | **0.6187** | **94.4%** |

> **核心结论**：① `S = 4096` 下 **NSA** 将批量解码加速 **3.92×**（`9.11 ms → 2.32 ms`，活跃解码 KV 减少 `5.34×`），同时保持 **94.4% NIAH 召回 / 0.9668 余弦**；在跨 64-Token 块边界深度（`25%* / 55%* / 85%*`），重叠压缩步长相对非重叠 `Block Top-K` 拉升 **`+38.9 pp`** 召回（`91.7%` vs `52.8%`），而滑窗基线直接归零（`0.0%`）。② 1:1 对齐 **`Sink-KIVI` `G = 64 = l'`** 实现 **`18.21×` 有效解码 KV 带宽压降**（`64.0 → 18.8 MiB`）且召回零损保持 **`94.4%`**；在 2-bit 下，朴素量化因持久通道异常值崩溃至 `Cos = 0.1717`，而 `Sink-KIVI 2-bit` 将余弦拉回 **`0.8845`**、召回保持 **`94.4%`** 并达到 **`31.36×`** 有效解码带宽压降。

---

## 5. 百万级端到端生成式推荐智能体（`antares_lab.rec_agent`）— v0.2 → v0.4

> 完整工业级系统设计、100 万 CSR/Bitset Trie 与 ETEGRec 实测章节、P99 ≤ 80 ms 在线服务延迟预算与 GRPO 防奖励黑客指南：**[架构蓝图 RFC（简体中文）](docs/architecture/generative-rec-agent.zh-CN.md)** | **[Architecture Blueprint RFC (English)](docs/architecture/generative-rec-agent.md)**

对标 2025–2026 前沿端到端生成式推荐范式（OneRec-V2 / OneRec-Think / ETEGRec / KDD-2026 STATIC），`antares_lab.rec_agent` 用单一可验证、带工具与反思的生成式智能体替代割裂的多阶段召回-粗排-精排漏斗，并在 **`v0.4`** 全面扩展至百万级目录与超长历史量化服务：

1. **多层 RQ-VAE 与 ETEGRec 联合对齐（`rq_vae.py` + `etegrec.py`）**：将高维多模态商品表征离散化为层次化 Semantic ID `(c0, c1, c2, d)`，内置 K-Means++ 暖启、EMA 更新与**死码复活（100% 码本利用率）**；**`v0.4`** 新增 **ETEGRec 交替联合对齐**（$\mathcal{L}_{\text{SIA}}$ 序列-语义对称 KL + $\mathcal{L}_{\text{PSA}}$ InfoNCE）。
2. **百万级压缩 CSR/Bitset 前缀树约束解码（`trie.py` + `compressed_trie.py`）**：保证 **100% 合法库内物品生成（零幻觉）**；**`v0.4`** 以向量化 `np.lexsort` CSR + 顶层稠密表 + 3 级分层 `uint64` `CatalogBitset` 实现 **100 万 SID 仅占 `25.69 MiB`（`26.94 B/item`）**、较指针树省 **49.6×**、5 万商品实时缺货切换仅 **`5.61 ms`**（免重建）。
3. **超长用户历史 `rec_agent × Sink-KIVI` 服务（`kv_serving.py`）**：**`v0.4`** 正式打通轨道 1 与轨道 3，`<BOS>` 锚点与近期活跃会话/`<THINK>` 保持 FP16，长期历史位打包压缩至 4-bit/2-bit（`S=2048` 实测 **5.90× 解码提速**与 **3.08×–4.95× KV 压缩**）。
4. **直连 `GRPOOptimizer` 后训练与多轮自反思（`trainer.py` + `rewards.py` + `agent.py`）**：直连仓库内 **`antares_lab.decision.GRPOOptimizer`**，串联 `UserPreferenceMemory`、`<THINK>` `IntentPlanner`、目录工具与有界单步自反思（`max_reflections=1`）。

<p align="center">
  <img src="docs/rec_agent_scale_codesign.png" alt="Antares Lab v0.4 百万级 CSR/Bitset Trie、超长历史 Sink-KIVI 与 ETEGRec 协同基准四联图" width="100%" />
</p>

### v0.4 百万级规模协同基准实测（`benchmarks/results/rec_agent_scale_local.json`）

可通过 `antares-lab bench-rec-scale --config configs/rec_agent_scale_local.yaml` 在约 21 秒内完整复现（PyTorch `2.15.0`，`MPS Backend`，`float16`，`seed=42`）：

| 协同维度 | `v0.4.0` 实测指标 | 基线对比 |
| :--- | :--- | :--- |
| **100 万 SID CSR/Bitset Trie**（`Suite A`） | **`25.69 MiB`**（`26.94 B/item`），构建 **`43.5 ms`**，5 万缺货切换 **`5.61 ms`**，查询 **`22.2 μs`** | 10K 规模较完整指针树省 **49.6×**（`22.55 MiB`），构建提速 **43.8×** |
| **超长历史 `Sink-KIVI 4-bit + CSR`**（`Suite B`, `S=2048`） | **`21.18 ms`**（**5.90×** 提速），**`166.2 MiB`**（**3.08×** KV 压缩），Cos **`1.0000`**，Rel L2 **`0.00097`**，Top-10 **`98.3%`** | 无缓存重算 `125.0 ms` / `511.8 MiB`；误差较朴素 4-bit（`0.00282`）降 **2.9×** |
| **超长历史 `Sink-KIVI 2-bit + CSR`**（`Suite B`, `S=2048`） | **`21.67 ms`**（**5.77×** 提速），**`103.3 MiB`**（**4.95×** KV 压缩），Cos **`0.99996`**，Rel L2 **`0.00839`**，Top-10 **`95.8%`** | 较朴素 2-bit（`0.05607`, `92.5%`）误差降 **6.7×**、Top-10 重合提升 **`+3.3 pp`** |
| **ETEGRec 交替对齐 + `Sink-KIVI 4-bit`**（`Suite C`, 120 步） | **NDCG@10 `0.3497`**，**Recall@10 `0.2875`**，**100% 合法 SID 与合规** | 优于冻结解耦基线（`0.3451` / `0.2792`）与同步直连联合（`0.3173`，SID 漂移 `92.6%`） |

<p align="center">
  <img src="docs/rec_agent_ablation.png" alt="GRPO 强化学习后训练曲线与五系统端到端生成式推荐消融对比图" width="100%" />
</p>

### 五系统端到端消融实测结果（`benchmarks/results/rec_agent_local.json`）

可通过 `antares-lab bench-rec --config configs/rec_agent_local.yaml` 在约 30 秒内完整复现（PyTorch `2.15.0`，`MPS Backend`，512 商品含 96 冷启动留出，1,800 训练 / 160 验证 / 220 测试会话，`seed=42`）：

| 推荐系统 | NDCG@10 ↑ | Recall@10 ↑ | 合法 SID 率 ↑ | 硬约束合规 ↑ | 冷启动 R@10 ↑ | 类目多样性 ↑ | 平均耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Popularity + Co-Vis` | 0.3502 | 0.2500 | 1.0000 | 0.5968 | 0.0000 | 0.4969 | 0.15 |
| `SFT (Unconstrained)` | 0.2721 | 0.2117 | 0.9259 | 0.4909 | 0.0023 | 0.1901 | 7.78 |
| `SFT + Prefix-Trie` | 0.2835 | 0.2212 | 1.0000 | 0.5155 | 0.0064 | 0.2004 | 12.14 |
| `SFT + Trie + GRPO` | 0.3704 | 0.2674 | 1.0000 | 0.7027 | 0.0962 | 0.2148 | 8.32 |
| **`Rec-Agent (Full)`** | **0.4963** | **0.3068** | **1.0000** | **1.0000** | **0.8095** | **0.4736** | **22.46** |

> **核心结论**：① 无约束 SID SFT 会产生 `7.4%` 库外幻觉 ID，Prefix-Trie 直接归零；② 纯策略权重优化的 **GRPO**（`SFT + Trie + GRPO`）在测试集将 `NDCG@10` 提升 **+30.7%**（`0.2835 → 0.3704`）反超热度共现基线，并将冷启动召回拉升 **15 倍**；③ 完整 **Rec-Agent** 取得 **0.4963 NDCG@10**、**100.0% 硬约束合规（2,200 个推荐槽位零违规）** 与 **81.0% 冷启动召回**，端到端中位耗时仅 **20.24 ms（P95 31.12 ms）**。同时内置 `MovieLensAdapter`、`AmazonReviewsAdapter` 与 `configs/rec_agent_cuda.yaml`。

---

## 6. Sink-Aware 非对称 KV-Cache 量化与 `DivMerge` 联合压缩（`antares_lab.generative.kv_quant`）— v0.2

大模型 Key 缓存存在显著**持久通道异常值**，Value 缓存存在**Token 级异常值**，且序列起始 Attention-Sink Token 往往吸收 40%+ 的注意力质量。`AsymmetricKVQuantizer` 实现**真实 `uint8` 位打包 2/4/8-bit 非对称量化**（逐通道分组 Key + 逐 Token 分组 Value + 起始 Sink 与局部近窗 FP16 精确保留），并直接兼容 `DivMerge` 的 `log(token_weights)` 比例注意力。

<p align="center">
  <img src="docs/kv_quant_codesign.png" alt="长序列 KV-Cache 量化消融与 DivMerge x Sink-KIVI 联合显存压缩前沿图" width="100%" />
</p>

### 套件 A · 长序列 KV 量化消融（`S = 2048`，16 层 GQA，`G = 32`，`benchmarks/results/kv_quant_local.json`）

| 方法 | 有效比特 | KV 显存 (MiB) | 压缩比 | 注意力余弦 ↑ | 相对 L2 误差 ↓ | 注意力 KL ↓ | 反量化+注意力 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fp16_baseline` | 16.00 | 32.00 | 1.00× | 1.00000 | 0.00000 | 0.00000 | 1.196 |
| `naive_token_int4` | 5.00 | 10.00 | 3.20× | 0.76735 | 0.87386 | 0.74069 | 1.021 |
| `naive_token_int2` | 3.00 | 6.00 | 5.33× | 0.50634 | 2.03426 | 7.12453 | 0.946 |
| `kivi_int4` | 5.00 | 10.00 | 3.20× | 0.99749 | 0.06789 | 0.00145 | 0.966 |
| `kivi_int2` | 3.00 | 6.00 | 5.33× | 0.93617 | 0.38650 | 0.04834 | 0.961 |
| **`sink_kivi_int4`** | **5.19** | **10.39** | **3.08×** | **0.99970** | **0.01863** | **0.00031** | **0.970** |
| **`sink_kivi_int2`** | **3.23** | **6.46** | **4.95×** | **0.99177** | **0.10081** | **0.00797** | **0.991** |

### 套件 B · `DivMerge × Sink-KIVI` 联合协同压缩前沿（`N = 1024 + 4 Sink`，16 层 GQA，`G = 64`）

| 协同压缩配置 | KV Token | 有效比特 | KV 显存 (MiB) | 总 KV 压缩 | 查询注意力余弦 ↑ | 相对 L2 误差 ↓ | Prefill 加速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (100% Tokens · FP16) | 1028 | 16.00 | 16.06 (-0.0%) | 1.00× | 1.00000 | 0.00000 | 1.00× |
| DivMerge 50% · FP16 | 516 | 16.00 | 8.06 (-49.8%) | 1.99× | 0.99981 | 0.03952 | 1.79× |
| Sink-KIVI 4-bit (100% Tokens) | 1028 | 4.64 | 4.65 (-71.0%) | 3.45× | 0.99995 | 0.00816 | 1.00× |
| DivMerge 50% × Sink-KIVI 4-bit | 516 | 4.77 | 2.40 (-85.0%) | 6.68× | 0.99965 | 0.04468 | 1.79× |
| **DivMerge 25% × Sink-KIVI 4-bit（帕累托甜点）** | **260** | **5.04** | **1.28 (-92.0%)** | **12.56×** | **0.99906** | **0.06466** | **3.04×** |
| DivMerge 50% × Sink-KIVI 2-bit | 516 | 2.82 | 1.42 (-91.2%) | 11.31× | 0.97951 | 0.15375 | 1.79× |
| **DivMerge 25% × Sink-KIVI 2-bit（极限压缩）** | **260** | **3.13** | **0.79 (-95.1%)** | **20.21×** | **0.98036** | **0.15645** | **3.04×** |

> **系统协同发现**：**`DivMerge 25% × Sink-KIVI 4-bit`**（`12.56×` KV 压缩、`3.04×` Prefill 加速、`0.9991` 注意力余弦）在显存、延迟、保真度**三个维度全面 Pareto 占优于** `DivMerge 50% × Sink-KIVI 2-bit`（`11.31×`、`1.79×`、`0.9795`）——激进语义 Token 合并搭配 4-bit 量化显著优于温和剪枝搭配 2-bit 量化。

---

## 7. 免训练多模态视觉 Token 剪枝与 `DivMerge`（`antares_lab.generative.vision_token_pruning`）— v0.1

<p align="center">
  <img src="docs/pareto_frontier.png" alt="PyTorch MPS 实测加速比与表征保真度 Pareto 前沿图" width="100%" />
</p>

<p align="center">
  <img src="docs/token_retention_map.png" alt="24x24 空间 Patch 保留与残差合并对比热力图" width="100%" />
</p>

`N = 1024`（`benchmarks/results/vision_pruning_local.json`）核心对比：在 75% 剪枝（`-75% KV`）下，`DivMerge` 实现 **3.01× 端到端加速（3.81× 纯 Prefill）**、**0.9998 池化余弦**、**0.9972 查询注意力余弦**，查询重建误差相比 `AttentionSaliency` 降低 **3.1×**，前景召回相比 `UniformStride` 提升 **2.8×**。

---

## 快速开始

### 作为 Agent Skill 安装

```sh
npx skills add antares-ethan/antares-lab --skill antares-lab
```

### 本地安装与 CLI 复现

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# 查看自动解析的 PyTorch 后端 (CUDA -> MPS -> CPU)
antares-lab info

# 1. AI 驱动软硬件协同与融合算子自动合成实测 (v0.7)
antares-lab bench-kernels --config configs/kernel_codesign_local.yaml

# 2. 多图动态切片预算与跨层渐进式 VLM 剪枝 x Sink-KIVI 协同实测 (v0.6)
antares-lab bench-vlm-dynamic --config configs/dynamic_progressive_local.yaml

# 3. GLM-5.4 Loop Transformer 48h 实证（渐进门控 x 混合跨循环 KV x 循环自投机）
antares-lab bench-loop --config configs/glm54_loop_local.yaml

# 4. SpecTTS 协同实测：Layer-Skip 自投机解码 x 神经 PRM 测试时算力缩放 (v0.5)
antares-lab bench-spec-tts --config configs/spec_tts_local.yaml

# 5. 百万级生成式推荐协同实测：1M CSR Trie x Sink-KIVI x ETEGRec (v0.4)
antares-lab bench-rec-scale --config configs/rec_agent_scale_local.yaml

# 6. 原生稀疏注意力 (NSA) 缩放、NIAH 与 Sink-KIVI 协同实测 (v0.3)
antares-lab bench-sparse --config configs/sparse_attn_local.yaml

# 7. 多模态视觉 Token 剪枝与 DivMerge 实测
antares-lab bench --config configs/local_mps.yaml

# 8. Sink-Aware KV 量化与 DivMerge 联合压缩前沿实测
antares-lab bench-kv --config configs/kv_quant_local.yaml

# 9. 端到端生成式推荐 Agent（RQ-VAE -> SFT -> GRPO -> Agent）实测
antares-lab bench-rec --config configs/rec_agent_local.yaml

# 扩展至 CUDA A100/H100/B200 节点（详见 benchmarks/cloud_gpu/ 单次成本 <= $15 复现脚本）
antares-lab bench-kernels --config configs/kernel_codesign_cuda.yaml
antares-lab bench-vlm-dynamic --config configs/dynamic_progressive_cuda.yaml
antares-lab bench-loop --config configs/glm54_loop_cuda.yaml
antares-lab bench-spec-tts --config configs/spec_tts_cuda.yaml
antares-lab bench-rec-scale --config configs/rec_agent_scale_cuda.yaml
antares-lab bench-sparse --config configs/sparse_attn_cuda.yaml
antares-lab bench --config configs/cuda_a100_7b.yaml
antares-lab bench-rec --config configs/rec_agent_cuda.yaml
```

---

## 代码质量与测试

```bash
ruff check .
ruff format --check .
pytest -v -W error
```

本项目基于 [MIT License](LICENSE) 开源。
