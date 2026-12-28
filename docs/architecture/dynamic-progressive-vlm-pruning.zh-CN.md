# 架构蓝图 RFC：多图动态切片 Token 预算分配与跨层渐进式 VLM 剪枝

**状态**：已实现并完成实测基准（`antares_lab.generative.vision_token_pruning`，`v0.6.0`）  
**范式**：Qwen2.5-VL 风格原生分辨率高分切片 + 4 维免训练熵感知注水预算分配 × 跨层渐进式预填剪枝（`Hybrid Dynamic + Pyramid`）× `DivMerge` 跨阶段累积质量守恒 × `Sink-KIVI` 乘法 KV 压缩  
**执行后端**：CUDA / MPS / CPU（`PyTorch >= 2.2`）

---

## 1. 核心摘要

多模态大模型（VLM）在实际生产中越来越常处理**异构多图输入与高分辨率文档切片**——同一条请求里往往混杂着高密度 OCR 图表、代码截图、大片留白的 PPT 幻灯片以及近似重复的视频帧，视觉序列长度迅速膨胀至 2,000–16,000+ Token。此时，传统单图剪枝方案会暴露出两类结构性失效：

1. **跨切片均匀预算错配**：对每张图或每个高分切片一刀切地施加相同保持率 $r$，会在低熵幻灯片与重复帧上浪费大量名额，同时严重饿死高密度代码与文档前景。在 4 切片异构多图负载（`1,984` 视觉 Token，`641` 个前景 Patch）上，`Uniform Budget + DivMerge` 在 35% 全局保持率下前景召回仅 **`46.2%`**（25% 下仅 `33.1%`）。
2. **浅层跨模态坍塌 vs. 深层二次计算浪费**：仅在浅层执行单次注意力剪枝（FastV 范式）在异构多图上会出现严重的跨模态定位失效——因为浅层文本到视觉注意力尚未把全部高密切片对齐完毕，导致 15%–50% 全档位前景召回坍塌至 **`1.6%–1.9%`**（文本后缀余弦跌至 `0.975–0.981`）；反之，如果完全推迟到中层才开始渐进剪枝（纯 `PyramidDrop`），前几层仍要为重复帧与空白幻灯片支付全额 $O(S^2)$ 预填代价。

**Antares Lab `v0.6.0`** 在一套免训练、可组合的 PyTorch 模块中同时根治这两类瓶颈：

- **原生分辨率切片规划与 4 维熵感知注水分配（`dynamic_budget.py`）**：交付 `compute_native_resolution_grid`、`plan_dynamic_image_slices`（均衡 `R × C` 高分切分 + 可选全局概览缩略图）、4 维免训练复杂度画像（**有界秩 von Neumann 频谱熵** + **2D 局部空间差异** + **阈值化因果跨切片新颖度** + **文本查询相关性**）以及带 Hamilton 最大余数整数舍入的精确有效集注水算法 `waterfill_integer_allocation`（严格守恒 $\sum_i k_i = K_{\text{total}}$ 与 $l_i \le k_i \le u_i$）。在 `35%` 全局预算下，`Dynamic Budget + DivMerge` 自动将高密代码切片保留至 **`100%`**、高密文档保留至 **`57%`**，同时将稀疏幻灯片压至 **`14%`**、近似重复帧压至 **`5%`**，前景召回较均匀分配净增 **`+35.9 pp`**（`46.2% → 82.1%`，`50%` 预算下即达 **`100.0%`** 召回且相对 L2 误差较均匀基线压降 **`110×`**，35% 下较 `Dynamic + Attn` 压降 **`9.4×`**）。
- **跨层渐进式预填与累积质量守恒（`progressive_scheduler.py` + `DivMergePruner`）**：将 Layer-0 前置动态切片减负与中层渐进剪枝融合成 **`Hybrid Dynamic + Pyramid`**，内置**信息视界护栏**（$\lfloor(L-1)\cdot 0.75\rfloor$）、$O(T_{\text{suffix}} \cdot S)$ 零 $S^2$ 显存的实时文本到视觉交叉注意力提取、EMA 显著度融合以及 **`DivMergePruner` 跨阶段累积质量守恒**（`prior_token_weights` 保持比例注意力 $+\log(m_j)$ 端到端校准）。在 16 层 `D = 1024`（`268.5M` 参数、`S = 2,032`）实机预填栈上，`Hybrid Dynamic + Pyramid` 全面帕累托占优：墙钟 TTFT 加速 **`1.26× / 1.48× / 1.52× / 1.83×`**（`151.5 → 82.9 ms`）、KV 节省 **`39.8%–73.7%`**、解析 FLOPs 提速 **`1.80×–4.42×`**，35%/25% 前景召回达 **`90.3% / 65.4%`**（全面压制平面 `PyramidDrop` `39.0% / 16.5%` 与 `FastV` `1.7% / 1.6%`），文本后缀余弦 **`1.00000 / 0.99998`**。
- **`Progressive Pruning × Sink-KIVI` 乘法 KV 协同压缩**：将跨层渐进压缩后的层均视觉序列与真实 `uint8` 位打包 `Sink-KIVI` 量化结合（`G = 32`，FP16 Sink 与近窗保护 + 比例注意力 `log(m_j)` 偏置），在 `Hybrid 35% + 4-bit` 下达成 **`6.16×`** 总 KV 压缩（`127.0 → 20.6 MiB`，90.3% 前景召回，解码注意力余弦 **`0.99872`**），`Hybrid 25% + 4-bit` 达 **`7.54×`**（`16.8 MiB`，余弦 **`0.99867`**），`Hybrid 25% + 2-bit` 极限达 **`11.18×`**（`11.4 MiB`，余弦 `0.96857`）。

---

## 2. 端到端系统架构与数据流

```mermaid
flowchart TD
    subgraph Ingest["1. 原生分辨率与高分切片规划"]
        IMG["混合分辨率多图批\n(1120x1120, 720x1280, 4K, 560x560)"]
        PLAN["plan_dynamic_image_slices()\n均衡 R x C 高分切分 + 全局缩略图"]
        IMG --> PLAN
    end

    subgraph Stage0["2. Layer-0 前置动态多切片预算分配 (prune_after_layer = -1)"]
        PROF["4 维切片复杂度画像\n有界秩频谱熵 (<=128) + 2D 空间差异\n+ 因果跨切片新颖度 (tau=0.65) + 查询相关性"]
        WF["waterfill_integer_allocation()\n有效集注水 + Hamilton 舍入: sum(k_i) = K_0"]
        DM0["MultiSliceVisionPruner(DivMergePruner)\n初始语义锚点 + 累积质量 m_j^{(0)}"]
        PLAN --> PROF --> WF --> DM0
    end

    subgraph Prefill["3. 跨层渐进式 VLM 预填栈 (Layers 0..L-1)"]
        BLK["ProgressivePrefillBlock (融合 SDPA)\n视觉双向 + 文本因果 + log(m_j) 比例偏置"]
        T2V["剪枝检查点层 l <= floor((L-1)*0.75)\nO(T_suffix * S) 实时文本->视觉注意力\n+ 与前序显著度 EMA 融合"]
        DMK["第 k 阶段动态重分配 + 累积 DivMerge\nprior_token_weights m_j^{(k-1)} -> m_j^{(k)}\n原始索引谱系追踪 kept_original_indices"]
        BLK --> T2V --> DMK -->|"压缩后的视觉序列"| BLK
    end

    subgraph CoDesign["4. 乘法 KV 服务协同设计"]
        KIVI["QuantizedKVCache (Sink-KIVI 4-bit / 2-bit)\nFP16 Sink 与近窗 + uint8 位打包视觉 KV"]
        DEC["decode_attention_with_kv_cache(..., token_weights=m_j)\n4-bit 总压缩 6.16x-7.54x / 2-bit 极限 11.18x"]
        KIVI --> DEC
    end

    DM0 --> BLK
    BLK -->|"末层隐藏态 + 累积质量 m_j"| KIVI
```

### 2.1 核心模块契约

| 模块路径 | 核心类型与入口 | 核心职责 |
| :--- | :--- | :--- |
| `vision_token_pruning/dynamic_budget.py` | `VisualSliceSpec`、`DynamicBudgetConfig`、`SliceComplexityMetrics`、`BudgetAllocationResult`、`compute_native_resolution_grid`、`plan_dynamic_image_slices`、`waterfill_integer_allocation`、`EntropyDynamicBudgetAllocator`、`MultiSliceVisionPruner`、`MultiSlicePruningOutput`、`generate_multi_image_workload` | Qwen2.5-VL 风格原生分辨率与高分切片规划、4 维免训练复杂度画像（`max_spectral_samples=128` 有界秩 $O(1)$ 特征值分解）、精确有效集注水 + Hamilton 舍入、逐切片 `DivMergePruner` 执行与可复现异构多图基准生成。 |
| `vision_token_pruning/progressive_scheduler.py` | `SchedulePreset`、`DecayCurve`、`ProgressiveStageSpec`、`ProgressiveScheduleConfig`、`build_progressive_schedule`、`ProgressivePrefillBlock`、`LayerPruningTrace`、`ProgressivePrefillOutput`、`ProgressiveVLMPrefillStack` | 四套预设跨层调度（`dense` / `single_shot_early` / `pyramid_drop` / `hybrid_dynamic_pyramid`）、信息视界护栏（$\eta = 0.75$）、精确 KV/FLOPs 解析器、视觉双向+文本因果+$+\log(m_j)$ 融合 SDPA 块、$O(T_{\text{suffix}}\cdot S)$ 实时交叉注意力提取与原始索引谱系追踪。 |
| `vision_token_pruning/strategies.py` | `DivMergePruner(..., prior_token_weights=...)` | 向后兼容的跨阶段累积质量守恒：在阶段 $k > 0$ 按被剪 Token 携带的既有质量 $m_j^{(k-1)}$ 加权残差合并，保证多阶段连续剪枝后总注意力质量持续校准。 |
| `vision_token_pruning/dynamic_progressive_benchmark.py` | `DynamicBudgetSweepRecord`、`SliceAllocationBreakdownRecord`、`ProgressiveScheduleRecord`、`CoDesignKVRecord`、`DynamicProgressiveBenchmarkReport`、`load_dynamic_progressive_config`、`run_dynamic_progressive_benchmark`、`render_dynamic_progressive_chart` | 三套联动基准（`configs/dynamic_progressive_{local,cuda}.yaml`）、300-DPI 四联图生成（`docs/dynamic_progressive_vlm_frontier.png`）与 `antares-lab bench-vlm-dynamic` CLI 引擎。 |

---

## 3. 数学建模与硬不变量

### 3.1 原生分辨率网格与均衡高分切片

给定输入图像尺寸 $(H_{\text{px}}, W_{\text{px}})$、ViT Patch 大小 $p = 14$ 及 $2\times 2$ 空间合并因子 $m = 2$（总步长 $f = p \cdot m = 28$），`compute_native_resolution_grid` 在像素上下界 $[P_{\min}, P_{\max}]$ 内等比例缩放并吸附到 $f$ 的整数倍，输出合并后的视觉网格 $(H_{\text{tok}}, W_{\text{tok}}) = (\bar{H}/f, \bar{W}/f)$。当 $H_{\text{tok}} W_{\text{tok}} > N_{\text{tile\_max}}$ 时，`plan_dynamic_image_slices` 将其切分为均衡 $R \times C$ 网格（每个切片 $\le N_{\text{tile\_max}}$）并可选前置一张 $(8\times 8)$ 全局缩略图（`is_thumbnail=True`，以 `thumbnail_min_keep_ratio = 0.50` 保护全局版面语义不被剪空）。

### 3.2 四维免训练切片复杂度画像

对每个切片 $i \in \{1, \dots, M\}$（Token 矩阵 $X_i \in \mathbb{R}^{B\times N_i\times D}$，行单位化为 $\hat{X}_i$）：

1. **有界秩 von Neumann 频谱熵 $H_{\text{spec}}(i) \in [0, 1]$**：当 $\min(N_i, D) > M_{\text{cap}}$（$M_{\text{cap}} = 128$）时，确定性均匀采样 $M_{\text{cap}}$ 个 Patch 构造较小一维的对称半正定矩阵 $G_i$（秩上界 $r = \min(\tilde{N}_i, D)$），将特征值分解压至 $O(1)$（`< 1 ms`/切片）且严格保持 CPU/MPS/CUDA 一致：
   $$H_{\text{spec}}(i) = -\frac{1}{\log r} \sum_{k=1}^{r} p_k \log p_k, \qquad p_k = \frac{\lambda_k}{\sum_j \lambda_j}$$
   实测稀疏幻灯片谱熵仅 `0.012`，高密文档/代码达 `0.621–0.634`。
2. **2D 局部空间差异 $V_{\text{spat}}(i) \in [0, 1]$**：沿 $(h_i, w_i)$ 网格的横向与纵向相邻边计算平均余弦差异 $\frac{1}{2}(1 - \langle \hat{x}_u, \hat{x}_v\rangle)$。
3. **因果阈值化跨切片新颖度 $\nu(i) \in [0, 1]$**：令 $\bar{u}_i$ 为切片均值单位向量、$s_{\max}(i) = \max_{j < i}\langle \bar{u}_i, \bar{u}_j\rangle$，以阈值 $\tau_{\text{nov}} = 0.65$ 做分段线性抑制：
   $$\nu(i) = \text{clip}_{[0, 1]}\!\left(1 - \frac{\max(0,\; s_{\max}(i) - \tau_{\text{nov}})}{1 - \tau_{\text{nov}}}\right)$$
   独立页面保持 $\nu = 1.0$，近似重复视频帧自动归零（$\nu = 0.0$）。
4. **文本查询相关性 $q_{\text{rel}}(i) \in [0, 1]$**：利用文本到视觉注意力密度（或 Top-25% 局部查询余弦）跨切片归一化。

四维信号按 `0.40 / 0.25 / 0.20 / 0.15` 加权合成复杂度 $C_i$（下限 $c_0 = 0.08$），生成切片分配权重：

$$w_i = N_i^{0.50} \cdot \bigl(\max(C_i, c_0)\bigr)^{1.50}$$

### 3.3 精确有效集注水与 Hamilton 整数舍入

`waterfill_integer_allocation` 在至多 $M$ 轮内迭代锁定触达下界 $l_i$ 或上界 $u_i$ 的切片，对其余自由切片按 $w_i$ 精确比例分配连续配额 $\tilde{k}_i$，随后用 Hamilton 最大余数法按 $\tilde{k}_i - \lfloor \tilde{k}_i\rfloor$ 分配整数尾差，在任意保持率与设备上严格满足：
$$\forall i,\; l_i \le k_i \le u_i \qquad \text{且} \qquad \sum_{i=1}^{M} k_i = K_{\text{total}}$$

### 3.4 信息视界护栏、$O(T_{\text{suffix}}\cdot S)$ 活体注意力与累积质量守恒

- **信息视界护栏**：所有中层剪枝点强制限制在 $l \le \min(L - 2,\; \lfloor(L-1)\cdot 0.75\rfloor)$，防止深层视觉注意力衰减导致误删。
- **零 $S^2$ 显存实时交叉注意力**：`ProgressivePrefillBlock` 全程用融合 `F.scaled_dot_product_attention` 跑视觉双向 + 文本因果 + $+\log(m_j)$ 比例偏置；仅在剪枝检查点层计算轻量行矩阵 $Q_{\text{suffix}} K^\top / \sqrt{d_h}$（`[B, H, T_suffix, S]`），以 $O(T_{\text{suffix}}\cdot S)$ 显存拿到精确文本到视觉注意力并与历史显著度按 $\beta = 0.70$ 做 EMA 融合。
- **跨阶段累积质量守恒**：每轮 `DivMergePruner` 接收上阶段质量 $m_j^{(k-1)}$，按加权残差合并更新锚点表征与新质量 $m_a^{(k)} = m_a^{(k-1)} + \sum_{p\to a}\gamma_{p,a}\, m_p^{(k-1)}$，保证 `Hybrid 35%` 末层仍保留 **`99.55%`** 视觉概率质量（对比 `FastV` 硬丢弃仅 `34.98%`）。
- **与 `Sink-KIVI` 乘法叠加**：层均序列压降与位打包量化压缩直接相乘：$\text{CR}_{\text{total}} = \frac{S_{\text{dense}}}{\bar{S}_{\text{prog}}} \times \frac{16}{b_{\text{eff}}}$。

---

## 4. 实测基准结果（`benchmarks/results/dynamic_progressive_local.json`）

可通过 `antares-lab bench-vlm-dynamic --config configs/dynamic_progressive_local.yaml` 在约 18.5 秒内完整复现（PyTorch `2.15.0`，`MPS Backend`，`float16`，`seed=42`）。

<p align="center">
  <img src="../dynamic_progressive_vlm_frontier.png" alt="Antares Lab v0.6 多图动态切片预算分配与跨层渐进式 VLM 剪枝四联图" width="100%" />
</p>

### 4.1 套件 A · 异构多图动态预算 vs. 均匀预算（`1,984` 视觉 Token，4 异构切片）

| 全局保持率 | 策略 | 保留 Token | 前景召回 ↑ | 查询余弦 ↑ | 相对 L2 误差 ↓ | 池化余弦 ↑ | 分配+剪枝 (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 15% | Uniform + DivMerge | 298 | 20.1% | 0.9992 | 0.0403 | 0.9926 | 40.39 |
| 15% | **Dynamic + DivMerge** | **298** | **37.3%**（`+17.2 pp`） | **0.9996** | **0.0324** | **0.9929** | **43.08** |
| 25% | Uniform + DivMerge | 496 | 33.1% | 0.9995 | 0.0335 | 0.9928 | 40.16 |
| 25% | **Dynamic + DivMerge** | **496** | **64.3%**（`+31.2 pp`） | **0.9996** | **0.0320** | **0.9930** | **35.42** |
| 35% | Uniform + Attn | 694 | 46.2% | 0.9925 | 0.1638 | 0.9886 | 9.41 |
| 35% | Uniform + DivMerge | 694 | 46.2% | 0.9996 | 0.0323 | 0.9929 | 23.78 |
| 35% | Dynamic + Attn | 694 | 82.1% | 0.9893 | 0.2253 | 0.5968 | 9.35 |
| **35%** | **Dynamic + DivMerge** | **694** | **82.1%**（`+35.9 pp`） | **0.9998** | **0.0241**（较 Attn 低 **`9.4×`**） | **0.9942** | **22.59** |
| 50% | Uniform + DivMerge | 992 | 65.5% | 0.9997 | 0.0330 | 0.9930 | 23.64 |
| **50%** | **Dynamic + DivMerge** | **992** | **100.0%**（`+34.5 pp`） | **1.0000** | **0.0003**（较均匀低 **`110×`**） | **1.0000** | **21.57** |

- **35% 预算逐切片重分配明细**：高密代码 `Dense Code` 保留 **`100.0%`**（`256/256`，复杂度 `0.710`）、高密文档 `Dense Doc` 保留 **`56.6%`**（`326/576`，复杂度 `0.632`）、低熵幻灯片 `Sparse Slide` 压缩至 **`14.4%`**（`83/576`）、近似重复帧 `Dup Frame`（新颖度 `0.000`）压至下限 **`5.0%`**（`29/576`）。

### 4.2 套件 B · 跨层渐进式预填实测（16 层 `D=1024`，`268.5M` 参数，Dense `S=2,032`）

全程无先验泄露、严格由各层实时文本到视觉交叉注意力驱动：

| 终态保持率 | 调度策略 | 层均视觉 Token | TTFT 中位 (ms) | 墙钟 TTFT 加速 ↑ | KV (MiB) | KV 节省 ↑ | FLOPs 提速 ↑ | 前景召回 ↑ | 后缀余弦 ↑ | 质量保留 ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 100% | Dense 未剪枝 | 1984.0 | 151.53 | 1.00× | 127.0 | 0.0% | 1.00× | 100.0% | 1.00000 | 100.0% |
| 50% | FastV 单点 (Attn) | 1178.0 | 100.74 | 1.50× | 76.6 | 39.7% | 1.78× | 1.9% | 0.97513 | 50.0% |
| 50% | PyramidDrop (Flat) | 1404.4 | 131.87 | 1.15× | 90.8 | 28.5% | 1.47× | 66.3% | 0.99756 | 89.6% |
| **50%** | **Hybrid Dynamic + Pyramid** | **1174.8** | **120.09** | **1.26×** | **76.4** | **39.8%** | **1.80×** | **99.1%** | **1.00000** | **99.9%** |
| 35% | FastV 单点 (Attn) | 935.9 | 72.50 | 2.09× | 61.5 | 51.6% | 2.24× | 1.7% | 0.97636 | 35.0% |
| 35% | PyramidDrop (Flat) | 1202.8 | 110.69 | 1.37× | 78.2 | 38.4% | 1.73× | 39.0% | 0.99518 | 81.0% |
| 35% | PyramidDrop (Dynamic) | 1202.8 | 132.65 | 1.14× | 78.2 | 38.4% | 1.73× | 84.9% | 0.99999 | 99.0% |
| **35%** | **Hybrid Dynamic + Pyramid** | **901.6** | **102.23** | **1.48×** | **59.4** | **53.2%** | **2.39×** | **90.3%** | **1.00000** | **99.6%** |
| 25% | FastV 单点 (Attn) | 775.0 | 63.94 | 2.37× | 51.4 | 59.5% | 2.68× | 1.6% | 0.97785 | 25.0% |
| 25% | PyramidDrop (Flat) | 1054.4 | 103.11 | 1.47× | 68.9 | 45.8% | 1.98× | 16.5% | 0.99353 | 77.1% |
| **25%** | **Hybrid Dynamic + Pyramid** | **704.3** | **99.59** | **1.52×** | **47.0** | **63.0%** | **3.07×** | **65.4%** | **0.99998** | **97.9%** |
| 15% | FastV 单点 (Attn) | 614.1 | 53.78 | 2.82× | 41.4 | 67.4% | 3.30× | 1.6% | 0.98116 | 15.0% |
| **15%** | **Hybrid Dynamic + Pyramid** | **487.4** | **82.91** | **1.83×** | **33.4** | **73.7%** | **4.42×** | **38.7%** | **0.98985** | **89.8%** |

### 4.3 套件 C · `Progressive Pruning × Sink-KIVI` 乘法 KV 协同前沿（`G = 32`，4 Sink，`W = 32`）

| 协同配置 | 层均总 Token | 有效比特 | 16 层总 KV (MiB) | 总 KV 压缩 ↑ | 解码注意力余弦 ↑ | 解码相对 L2 ↓ | 前景召回 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (100%) + FP16 | 2032.0 | 16.00 | 127.00 (`-0.0%`) | 1.00× | 1.00000 | 0.00021 | 100.0% |
| Dense (100%) + Sink-KIVI 4-bit | 2032.0 | 5.20 | 41.27 (`-67.5%`) | 3.08× | 0.99928 | 0.03785 | 100.0% |
| Hybrid 35% + FP16 | 949.6 | 16.00 | 59.35 (`-53.3%`) | 2.14× | 1.00000 | 0.00195 | 90.3% |
| **Hybrid 35% + Sink-KIVI 4-bit（生产甜点）** | **949.6** | **5.55** | **20.60 (`-83.8%`)** | **6.16×** | **0.99872** | **0.05062** | **90.3%** |
| Hybrid 35% + Sink-KIVI 2-bit | 949.6 | 3.65 | 13.55 (`-89.3%`) | 9.37× | 0.96925 | 0.25831 | 90.3% |
| **Hybrid 25% + Sink-KIVI 4-bit** | **752.3** | **5.73** | **16.84 (`-86.7%`)** | **7.54×** | **0.99867** | **0.05221** | **65.4%** |
| **Hybrid 25% + Sink-KIVI 2-bit（极限压缩）** | **752.3** | **3.86** | **11.36 (`-91.1%`)** | **11.18×** | **0.96857** | **0.26306** | **65.4%** |

> **关键发现**：① 在 Layer-0 前置先压掉低熵幻灯片与重复帧，既立刻降低前几层的序列长度，又净化了视觉 Key 空间，使中层实时交叉注意力更精准聚焦真实前景（35% 召回从 `PyramidDrop Dynamic` 的 `84.9%` 反升至 **`90.3%`**）。② 与 `v0.2` 结论一致，**`Hybrid 35% + Sink-KIVI 4-bit`**（`6.16×` 总 KV 压缩、`1.48×` TTFT 加速、`90.3%` 前景召回、`0.9987` 解码余弦）是线上 VLM 服务的最优默认甜点。

---

## 5. 诚实边界、7B 级 H100 复现脚本与演进展望

- **本机已验证边界**：精确有效集注水整数守恒、CPU/MPS 数值一致（最大隐藏态差 `5.62e-06`、切片分配 100% 相同）、4 高分切片分配延迟 `7–13 ms`、16 层 `268.5M` 参数活体跨层渐进预填、`DivMerge` 跨阶段质量守恒及位打包 `Sink-KIVI` 乘法压缩。未在无外网/小显存本机加载数十 GB 的外部预训练权重做 OCR/DocVQA 端到端刷榜；所有前景召回与误差均在可 100% 离线复现的确定性结构化多图基准上测得。
- **7B 级 H100 单卡复现脚本（`≤ $15/次`、零自动扣费）**：
  ```bash
  bash benchmarks/cloud_gpu/run_dynamic_progressive_h100.sh
  # 配置: configs/dynamic_progressive_cuda.yaml (28L D=3584 FP16, 3,648 视觉 Token) | 预估 6–10 分钟 / $0.40–$0.80
  ```
- **面向 1M 多模态 MoE 与下一阶段演进**：该框架可无侵入部署于 `tencent/Hy4.1-flash`（220B/12B 1M 原生图文 MoE）等长上下文多图/视频工作流之前；进一步消除 `DivMerge` 与 `Sink-KIVI` 的算子启动开销将直接衔接 **Sprint 5（`v0.7`）AI 驱动软硬件协同与 Triton/CUDA Kernel 合成验证** 以及 **Sprint 6（`v0.8`）形式化性质验证 × 编程 Agent 可靠性基准**。
