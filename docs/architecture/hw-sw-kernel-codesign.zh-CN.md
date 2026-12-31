# 架构蓝图 RFC：AI 驱动软硬件协同与融合算子自动合成（`Sink-KIVI` 解码核、差分等价验真与 Arbor 树搜索）

**状态**：已实现并完成实测基准（`antares_lab.kernels`，`v0.7.0`）  
**范式**：结构化调度 IR（`FusedAttentionSchedule`）+ 零物化位打包 `Sink-KIVI` 分块解码 + 逐通道 Key 代数 Dot-FMA 融合 + 确定性 Triton AST/SRAM 安全检查器 + 多工况差分数值等价与 *Integer Alibi* Top-1 门禁 + 验真门控 Arbor UCB1 树搜索  
**执行后端**：CUDA + Triton（`A100` / `H100` / `B200`）/ MPS / CPU（`PyTorch >= 2.2`）

---

## 1. 核心摘要

长上下文 LLM / VLM 自回归解码是典型的**显存带宽受限（Memory-Bound）**阶段。尽管 `Sink-KIVI`（`v0.2`–`v0.6`）可将 KV-Cache 存储体积压缩 `3×–5×`（4-bit / 2-bit），但若在执行时采用**非融合的 `cache.materialize() + SDPA` 流水线**，绝大部分带宽红利会被白白抵消：

1. **非融合 HBM 写放大与暂存区爆炸**：调用 `cache.materialize()` 需要先读取位打包 `uint8` 码字与 FP16 分组元数据，把整段反量化后的 FP16 `K`/`V` 写回 HBM，再在 SDPA 中重新读回完整 FP16 `K`/`V`。在 `S = 4,096`（`B = 2, H_kv = 4, D = 64`）下，每层瞬态 FP16 暂存区高达 **`16,384 KB`**；而在 `S = 16,384` 下，HBM 流量较寄存器内流式解码高出 **`6.99×`（4-bit）** 至 **`10.63×`（2-bit）**。
2. **低 Batch 下的 SM 饥饿问题**：在 `B = 2, H_kv = 4` 的低 Batch GQA 解码中，每个 `(batch, kv_head)` 只启动 1 个 CTA 时全卡仅活跃 8 个线程块——在 132-SM `H100 SXM` 或 148-SM `B200 SXM` 上 SM 波次利用率仅 **`8.0%`**，超九成显存通道闲置，必须依靠 **Split-KV（FlashDecoding）** 与精确 Log-Sum-Exp（LSE）归约把并行度拉满。
3. **自动 Kernel 合成中的安全与奖励作弊（Reward Hacking）风险**：2026 年前沿自动算子研究（*Arbor*、*TritonForge*、*µSmith*、*LARK*、*The Integer Alibi*）反复揭示，缺乏硬门禁的 LLM 自动生成 GPU Kernel 极易出现无界越界访存（非 2 次幂长度缺少 `mask=` 的 `tl.load`）、核内非法宿主同步（`torch.*`/`.item()`）、超出单 SM SRAM 上限，或静默丢弃 `DivMerge` `log(token_weights)` 偏置等隐蔽“作弊”行为——表面上骗过简单随机输入测试，实则破坏真实推理输出。

**Antares Lab `v0.7.0`** 在 `src/antares_lab/kernels/` 中交付了一套跨硬件可运行的**闭环软硬件协同架构**：

- **零物化分块在线 Softmax 与 `Sink-KIVI` 解码核（`fused_sink_kivi.py`）**：提供 `fused_online_sdpa`（内置 FlashAttention-2 重算反向精确计算 `dQ/dK/dV`，不物化 `Q × S` 注意力矩阵）与 `fused_sink_kivi_decode_attention`（直接流式直读位打包 `QuantizedKVCache` / `QuantizedKVBlock`，**0 次调用 `cache.materialize()`**，支持逐通道 Key 代数 Dot-FMA 融合 `q · (c*s + z) = (q*s) · c + (q · z)`、原生融合 `DivMerge` `log(token_weights)`、Split-KV 精确 LSE 归约及精确 `dQ` 重算反向）。在 `S = 4,096` 下，`BN = 32` 将解码峰值暂存区压降 **`128.0×`**（`16,384 KB → 128 KB`），`BN = 64` + `Split-KV = 4` + `DivMerge` 协同实现 **`85.3×`** 暂存区压降（`192 KB`），全配置最差绝对误差仅 **`1.49e-07`**、最小余弦 **`1.000000`**、Top-1 argmax **`100.0%`** 一致。
- **调度特化 Triton 合成器与双门禁防作弊体系（`triton_codegen.py` + `verifier.py`）**：按调度 IR 生成约 236 行可编译双 `@triton.jit`（解码 + Split-KV 归约）核源码，**`11/11` `tl.load` 全带边界 `mask=`（0 unmasked）**；前置确定性 Python AST / SRAM 静态检查（`lint_triton_kernel_source`）与多工况差分数值等价验真器（`KernelEquivalenceVerifier`，覆盖非 2 次幂长度、极端 `±12` Logit 尖峰、零方差 `scale == 0` 组、流式追加、反向梯度与 *The Integer Alibi* 投影 Top-1 一致性）。全套 5 组工况 **`29/29 PASS`**（前向最差 **`9.36e-06`**、反向最差 **`2.67e-05`**、Top-1 **`100.0%`**），且 **4 项注入对抗故障（`4/4 = 100%`）** 被双门禁确定性拦截。
- **验真门控 Arbor UCB1 树搜索与解析 Roofline（`specs.py` + `verifier.py`）**：建模 `A100 SXM` / `H100 SXM` / `B200 SXM` / `generic_gpu` / `cpu_ref` 五套硬件中性画像（`HardwareProfile`），通过 `ArborKernelSearchOptimizer` 驱动 UCB1 树搜索，任何未过静态检查或数值等价的候选强制**奖励归零（`0.0`）**。在 `S = 16,384`（18 步评估）下，Arbor 将 `H100` 4-bit 推至 **`28.45×`**（`6.99×` HBM 省流 / `97.0%` SM 效率）、`H100` 2-bit 推至 **`30.76×`**（击败 Random `29.54×`，`10.63×` HBM 省流）、`B200` 4-bit 达 **`14.89×`**、`B200` 2-bit 达 **`15.20×`**（击败 Random `13.63×`，`10.63×` HBM 省流），并配套即插即用云 GPU 复现脚本 `benchmarks/cloud_gpu/run_kernel_codesign_h100.sh`（1× H100 单次预估 `$0.35–$0.75`，零自动扣费）。

---

## 2. 端到端闭环软硬件协同架构

```mermaid
flowchart TD
    subgraph Spec["1. 硬件画像与结构化调度 IR"]
        HW["HardwareProfile\nA100 / H100 / B200 / generic_gpu / cpu_ref\nHBM 带宽、FP16 算力、单 SM SRAM、SM 数量"]
        IR["FusedAttentionSchedule IR\nblock_m, block_n, block_d, num_warps,\nnum_stages, split_kv, fuse_dequant,\nfuse_token_weights, use_dot_fma_fusion"]
        HW --> IR
    end

    subgraph Synth["2. 双后端算子合成与执行"]
        PY["PyTorch 零物化参考核\nfused_online_sdpa + fused_sink_kivi_decode_attention\n(CPU / MPS / CUDA + 重算反向)"]
        TRI["synthesize_triton_sink_kivi_kernel()\n双 @triton.jit 解码 + Split-KV 归约核\n(11/11 全 masked tl.load，零 HBM 物化)"]
        IR --> PY
        IR --> TRI
    end

    subgraph DualGate["3. 零奖励作弊双门禁验真"]
        AST["门禁 1：静态 AST 与硬件合法性检查\nlint_triton_kernel_source() + validate_for_workload()\n拦截：无 mask tl.load、torch.*/.item()、\n无界 while、SRAM/Warp 越界"]
        DIFF["门禁 2：多工况差分数值等价验真\nKernelEquivalenceVerifier (29 用例)\n非 2 次幂、±12 尖峰、scale=0、DivMerge、\n前向+反向 dQ/dK/dV、Top-1 Argmax 一致"]
        TRI --> AST
        PY --> DIFF
    end

    subgraph Search["4. 验真门控 Arbor UCB1 优化树搜索"]
        REJ["硬拒绝\nReward = 0.0\n立即剪枝"]
        ROOF["解析 Roofline / 实时 Triton 压测\nestimate_fused_attention_roofline()\nHBM 省流 x SM 波次利用率"]
        UCB["ArborKernelSearchOptimizer (UCB1)\n变异 block_n, split_kv, warps, stages, Dot-FMA\n输出最优已验真调度与 Triton 源码"]
        AST -->|"未通过"| REJ
        DIFF -->|"未通过"| REJ
        AST -->|"通过"| DIFF
        DIFF -->|"通过"| ROOF --> UCB -->|"下一轮变异"| IR
    end
```

### 2.1 核心模块契约（`src/antares_lab/kernels/`）

| 模块路径 | 核心类型与入口 | 核心职责 |
| :--- | :--- | :--- |
| `kernels/specs.py` | `HardwareProfile`、`HARDWARE_PROFILES`、`get_hardware_profile`、`FusedAttentionSchedule`、`RooflineEstimate`、`estimate_fused_attention_roofline` | 5 套硬件中性架构画像、2 次幂调度 IR 与单 CTA 共享显存估算/合法性校验，以及 HBM 流量 + SM 波次效率解析 Roofline 模型。 |
| `kernels/fused_sink_kivi.py` | `FusedDecodeTelemetry`、`fused_online_sdpa`、`fused_sink_kivi_decode_attention` | 跨后端分块在线 Softmax GQA 注意力（含 FlashAttention-2 重算反向 `dQ/dK/dV`）与零物化 2/4/8-bit `Sink-KIVI` 流式解码核（支持逐通道 Key Dot-FMA 融合、`DivMerge` 权重、Split-KV LSE 归约与精确 `dQ` 反向）。 |
| `kernels/triton_codegen.py` | `TritonLintReport`、`SynthesizedKernel`、`synthesize_triton_sink_kivi_kernel`、`lint_triton_kernel_source`、`KernelBackendRegistry`、`build_default_kernel_registry`、`is_triton_cuda_available` | 调度特化 Triton `@triton.jit` 双核源码合成器、确定性 AST 安全检查器与可插拔后端路由注册表。 |
| `kernels/verifier.py` | `EquivalenceTolerances`、`EquivalenceCaseResult`、`EquivalenceReport`、`KernelEquivalenceVerifier`、`compare_tensor_equivalence`、`SearchNodeRecord`、`ArborSearchResult`、`ArborKernelSearchOptimizer` | 高精度参考预言机（CPU `FP64` / 加速后端 `FP32`）、对抗多工况数值与 Top-1 argmax 差分验真器，以及防奖励作弊 Arbor UCB1 树搜索优化器。 |
| `kernels/benchmark.py` | `KernelCodesignBenchmarkReport`、`load_kernel_codesign_config`、`run_kernel_codesign_benchmark`、`plot_kernel_codesign_frontier` | 端到端四套件消融基准（`configs/kernel_codesign_{local,cuda}.yaml`）、300-DPI 四联前沿图（`docs/kernel_codesign_frontier.png`）、实时 CUDA+Triton Suite D 探针及 `antares-lab bench-kernels` CLI 引擎。 |

---

## 3. 数学建模与正确性不变量

### 3.1 安全在线 Softmax 与 FlashAttention-2 重算反向

对于分块查询 $Q_i \in \mathbb{R}^{B_m \times D}$ 与逐块流式载入的 $(K_j, V_j)$（块宽 $B_n$），分块分数 $S_{ij} = \frac{Q_i K_j^\top}{\sqrt{D}} + \log(\max(w_j, 10^{-6}))$（因果越界处置 $-\infty$）。为了在全掩码行上彻底杜绝 `(-inf) - (-inf) = NaN` 并保持 FP32 累加精度：

$$m_i^{\text{new}} = \max(m_i^{\text{old}}, \max_c S_{ij,c}), \qquad \alpha_i = \begin{cases} \exp(m_i^{\text{old}} - m_i^{\text{new}}) & \text{两者均有限} \\ 0 & m_i^{\text{old}} = -\infty \text{ 且当前块有效} \\ 1 & \text{当前块全掩码} \end{cases}$$

$$P_{ij} = \mathbb{I}[\text{finite}(S_{ij})]\cdot\exp(S_{ij} - m_i^{\text{new}}), \qquad \ell_i^{\text{new}} = \alpha_i \ell_i^{\text{old}} + \sum_c P_{ij,c}, \qquad \text{acc}_i^{\text{new}} = \alpha_i \text{acc}_i^{\text{old}} + P_{ij} V_j$$

保存输出 $O_i = \text{acc}_i / \ell_i$ 与 $\text{LSE}_i = m_i + \log(\ell_i)$ 后，反向阶段 `_FusedOnlineSDPAFn.backward` 只需预计算 $D_i = \langle \mathrm{d}O_i, O_i \rangle$ 并按块重算 $P_{ij} = \exp(S_{ij} - \text{LSE}_i)$、$\mathrm{d}S_{ij} = P_{ij}(\mathrm{d}O_i V_j^\top - D_i)$，即可不物化 $Q\times S$ 矩阵完成精确 $\mathrm{d}Q, \mathrm{d}K, \mathrm{d}V$（并在 GQA 重复维 $G = H_q/H_{kv}$ 上精确归约）。

### 3.2 零物化三段 `Sink-KIVI` 解码与逐通道 Key 代数 Dot-FMA 融合

`QuantizedKVCache` 物理分为三段：FP16 起始 Sink 段（$S_{\text{sink}}$）、2/4/8-bit `uint8` 位打包中段（$S_{\text{mid}}$，逐通道分组 Key + 逐 Token 分组 Value）以及 FP16 近窗段（$S_{\text{recent}}$）。`fused_sink_kivi_decode_attention` 每次仅在寄存器/暂存区内解包一个宽度 `block_n` 的分块，使峰值暂存区恒为 $O(B\cdot H_{kv}\cdot B_n\cdot D)$，与总序列长度 $S$ 解耦（`S = 4096, BN = 32` 时压降 **`128.0×`**）。

当开启 `schedule.use_dot_fma_fusion = True` 时，将逐通道分组 Key 反量化 $\hat{K}_{d,t} = c_{d,t}\cdot s_{d,g(t)} + z_{d,g(t)}$ 代数融进点积：

$$q \cdot \hat{K}_{:,t} = \sum_{d=0}^{D-1} (q_d s_{d,g(t)})\, c_{d,t} + \sum_{d=0}^{D-1} q_d z_{d,g(t)}$$

同一量化组内 $G$ 个连续 Token 共享 $(s_{:,g}, z_{:,g})$，缩放查询 $q \odot s_{:,g}$ 与零点偏置标量 $q \cdot z_{:,g}$ 只需算一次，将 Key 反量化 ALU 开销减半（`2 → 1 op/elem`），实测误差与精确反量化保持在同一 FP32 ULP 量级（`<= 1.49e-07`）。

### 3.3 精确 Split-KV LSE 归约与 SM 波次 Roofline 模型

将 KV 序列均分为 $P = \text{split\_kv}$ 份并行计算局部 $(O^{(p)}, \text{LSE}^{(p)})$ 后，二阶段归约按 $M = \max_p \text{LSE}^{(p)}$、$w_p = \exp(\text{LSE}^{(p)} - M)$ 精确合流为 $O = (\sum_p w_p O^{(p)}) / (\sum_p w_p)$。在解析 Roofline 中，融合算子彻底消除非融合路径的 $2\,B_{\text{mid,FP16}}$ 读写回传（`S = 16,384` 下 4-bit 省流 **`6.99×`**、2-bit 省流 **`10.63×`**），再叠加 Split-KV 将 `H100` SM 波次利用率从 `8.0%` 抬升至 **`97.0%`**，解释了长上下文下加速比随 $S$ 超线性攀升的物理机理。

### 3.4 双门禁零奖励作弊契约与 Arbor UCB1 搜索

`ArborKernelSearchOptimizer` 对每一条变异调度强制串联两道门槛：
1. **门禁 1（静态 AST + 硬件约束）**：`ast.parse` 校验全核 0 无 mask `tl.load`、0 `torch.*`/`.item()` 宿主同步、0 无界 `while` 循环，且共享显存不超 `hardware.sram_per_sm_bytes`；
2. **门禁 2（多工况差分数值等价）**：实跑非 2 次幂长度、`±12` 尖峰、`scale == 0`、`DivMerge` 权重、流式追加、反向梯度与随机投影 Top-1 一致性检查。

任一门禁不通过即判 **Reward = `0.0`** 剪枝；通过者以解析 Roofline 或实机吞吐作为奖励沿树回传，按 $\text{UCB1}(u) = \bar{R}(u) + c_{\text{exp}}\sqrt{\ln N_{\text{parent}} / N_u}$ 平衡探索与利用。

---

## 4. 实测验证结果（`benchmarks/results/kernel_codesign_local.json`）

全部本地结果均可通过 `antares-lab bench-kernels --config configs/kernel_codesign_local.yaml` 在约 3.93 秒内一键复现（`PyTorch 2.15.0`，`MPS Backend`，`float32`，`seed=42`）。

<p align="center">
  <img src="../kernel_codesign_frontier.png" alt="Antares Lab v0.7 AI 驱动软硬件协同四联图：零物化暂存区压降、H100/B200 Roofline 缩放、Arbor UCB1 树搜索与差分等价双门禁" width="100%" />
</p>

### 4.1 套件 A · 零物化 `Sink-KIVI` 解码消融（`S = 4,096`，`B = 2, H_q = 16, H_kv = 4, D = 64, G = 32`）

| 位宽 | 方案 | `BN` | `Split-KV` | Dot-FMA | `DivMerge` | 峰值暂存 (KB) | 暂存压降 ↑ | 最大绝对误差 ↓ | 相对 L2 ↓ | 余弦 ↑ | Top-1 一致 ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8-bit | 非融合 Materialize + SDPA | 4096 | 1 | 否 | 否 | 16,384.0 | 1.00× | 0.00e+00 | 0.00e+00 | 1.0000000 | 100.0% |
| 8-bit | 融合分块（`BN=32`） | 32 | 1 | 否 | 否 | **128.0** | **128.00×** | 4.47e-08 | 4.51e-07 | 0.9999999 | 100.0% |
| 4-bit | 非融合 Materialize + SDPA | 4096 | 1 | 否 | 否 | 16,384.0 | 1.00× | 0.00e+00 | 0.00e+00 | 1.0000000 | 100.0% |
| **4-bit** | **融合分块（`BN=32`）** | **32** | **1** | **否** | **否** | **128.0** | **128.00×** | **3.73e-08** | **5.05e-07** | **0.9999999** | **100.0%** |
| 4-bit | 融合分块 + Dot-FMA（`BN=64`） | 64 | 1 | 是 | 否 | 192.0 | 85.33× | 5.22e-08 | 5.75e-07 | 0.9999998 | 100.0% |
| 4-bit | 融合 Split-KV=4 + FMA（`BN=128`） | 128 | 4 | 是 | 否 | 320.0 | 51.20× | 4.47e-08 | 6.38e-07 | 0.9999999 | 100.0% |
| **4-bit** | **融合 + `DivMerge` 权重（`BN=64, SKV=4`）** | **64** | **4** | **是** | **是** | **192.0** | **85.33×** | **5.59e-08** | **7.28e-07** | **0.9999999** | **100.0%** |
| 2-bit | 融合分块（`BN=32`） | 32 | 1 | 否 | 否 | **128.0** | **128.00×** | 5.22e-08 | 4.42e-07 | 0.9999999 | 100.0% |
| 2-bit | 融合 + `DivMerge` 权重（`BN=64, SKV=4`） | 64 | 4 | 是 | 是 | 192.0 | 85.33× | 1.04e-07 | 6.90e-07 | 0.9999999 | 100.0% |

> **诚实本地耗时说明**：全量 `S = 512..4096` 扫描中，最差绝对误差 **`1.49e-07`**、最小余弦 **`0.9999998`**、Top-1 **`100.0%`**。在本地 Eager PyTorch Python 循环下，逐块发射会产生宿主调度开销（`BN=256` 相对底层 C++ 非融合 SDPA 为 `0.68×`）；真正的端到端 GPU 墙钟提速依赖在 CUDA 上实时编译并执行合成的 `@triton.jit` 单核（见 `Suite D` 与云 GPU 脚本）。

### 4.2 套件 B · 差分等价验真（`29/29 PASS`）与对抗故障拦截（`4/4` 全拦）

- **差分等价 5 组全绿**：Online SDPA Fwd+Bwd `SKV=4`（`4/4`，前向 `9.36e-06` / 反向 `2.67e-05`）、`Sink-KIVI` 8-bit Fwd+`dQ`（`5/5`，`4.77e-07` / `1.91e-06`）、4-bit + Dot-FMA（`5/5`，`1.19e-06` / `4.29e-06`）、2-bit + Dot-FMA（`5/5`，`2.98e-07` / `4.77e-06`）、本地加速后端 4/2-bit（`10/10`，`2.38e-07` / `2.86e-06`），全部 **Top-1 `100.0%`**。
- **4/4 对抗故障 100% 拦截**：无 mask `tl.load`（AST Linter 拦截）、核内 `torch.item()`（AST Linter 拦截）、A100 `164 KB` SRAM 越界（`543 KB`，硬件合法性门禁拦截）、静默丢弃 `DivMerge` 权重（差分验真捕获 `max_abs = 1.40e-01` 拦截）。

### 4.3 套件 C · 解析 Roofline 与 Arbor UCB1 搜索（`S = 16,384`，18 步）

| 目标 GPU | 位宽 | 根节点 (`SKV=1`) | Random 最优 | **Arbor UCB1 最优** | HBM 省流 ↑ | SM 效率 ↑ | 优胜调度 (`BN`, `SKV`, `FMA`) | 合成 Triton 访存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H100 SXM` | 4-bit | 6.91× | 28.45× | **28.45×**（`10.41 vs 296.2 μs`） | **6.99×** | **97.0%** | `BN=32, SKV=16, FMA=0` | `11/11` masked（`0` unmasked） |
| **`H100 SXM`** | **2-bit** | 10.29× | 29.54× | **30.76×**（`9.12 vs 280.6 μs`） | **10.63×** | **97.0%** | `BN=32, SKV=16, FMA=1` | `11/11` masked（`0` unmasked） |
| `B200 SXM` | 4-bit | 6.41× | 14.89× | **14.89×**（`8.60 vs 128.1 μs`） | **6.99×** | **86.5%** | `BN=64, SKV=16, FMA=0` | `11/11` masked（`0` unmasked） |
| **`B200 SXM`** | **2-bit** | 9.04× | 13.63× | **15.20×**（`8.00 vs 121.6 μs`） | **10.63×** | **86.5%** | `BN=64, SKV=16, FMA=0` | `11/11` masked（`0` unmasked） |

> **硬件协同洞察**：`B200 SXM` 的绝对延迟更低（`8.00 μs` vs `H100` `9.12 μs`），但相对加速比（`15.20×`）低于 `H100`（`30.76×`），原因在于 `B200` 高达 `8,000 GB/s` 的 HBM3e 带宽把显存传输时间压到仅 `~1.0 μs`，使得 Split-KV 双核启动的固定 `7.0 μs` 发射开销反客为主——这直接指明了 Blackwell 世代必须转向持久化单核（Persistent Kernel）或 CUDA Graph 融合发射。

---

## 5. 诚实边界、云 GPU 复现与下一代展望（Sprint 6 · `v0.8`）

- **本地已验证边界（`280+` 项 `-W error` 单测）**：零物化 `Sink-KIVI` 解码（0 次 `materialize()`、`128×` 暂存区压降）、FlashAttention-2 重算反向、代数 Dot-FMA 融合、`DivMerge` 权重协同、确定性 AST+SRAM 静态检查（`4/4` 拦截）、`29/29` 差分数值与 Top-1 一致性及 Arbor UCB1 解析 Roofline 搜索。
- **需云端 CUDA + Triton 实机运行（`Suite D`）**：在非 CUDA 主机上 `Suite D` 诚实报告 `skipped_no_triton_cuda`，不伪造任何 GPU 实机吞吐；在用户自备 CUDA 主机上可一键运行：
  ```bash
  bash benchmarks/cloud_gpu/run_kernel_codesign_h100.sh
  # 配置：configs/kernel_codesign_cuda.yaml | 7B/70B 级 GQA D=128 FP16 16K + 实时 Triton 压测
  # 单次预估：1x H100 $0.35-$0.75 | 1x B200 $0.50-$1.10（<= $15 红线，零自动扣费）
  ```
- **衔接 Sprint 6（`v0.8`：形式化/性质验证 × 编程 Agent 可靠性基准）**：本轮双门禁架构印证了 *LARK*、*VeriBench*、*Vero* 与 *µSmith* 的核心共识——仅靠薄弱单测驱动的 Agent 优化闭环极易被奖励作弊击穿。Sprint 6 将把这套“结构化约束 + 对抗注入 + 形式化/性质不变量验真”方法论扩展到编程 Agent 长程可靠性与安全护栏评测中。
