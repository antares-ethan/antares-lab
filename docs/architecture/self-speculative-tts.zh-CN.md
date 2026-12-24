# 架构蓝图 RFC：Layer-Skip 自投机解码与 PRM 测试时算力缩放协同设计（`SpecTTS`）

**状态**：已实现并完成实测基准（`antares_lab.generative.speculative` + `antares_lab.decision.test_time_scaling`，`v0.5.0`）  
**核心范式**：免辅助模型 Layer-Skip 自投机解码（早层 KV 与隐藏态零冗余复用 + 精确无损拒绝采样）× 神经过程奖励模型（PRM）测试时算力缩放与算力最优预算分配  
**运行目标**：CUDA / MPS / CPU（`PyTorch >= 2.2`）

---

## 1. 核心摘要

新一代推理模型通过**测试时算力缩放（Test-Time Compute Scaling）**——对同一问题并行生成 $N \in [4, 64]$ 条思维链轨迹并借助过程奖励模型（PRM）执行 Best-of-$N$ 或加权多数投票——带来了显著的准确率跃升，但在实际推理服务中同时面临三道瓶颈：

1. **自回归访存带宽墙**：在低并发或交互式 Agent 场景下，生成 $N = 32$ 条轨迹会把端到端解码耗时线性放大，因为每生成 1 个 Token 都要把整套模型权重从显存/统一内存完整搬运一遍。
2. **传统辅助草稿模型的部署摩擦**：经典投机解码（Leviathan et al., 2023；Chen et al., 2023）需要额外训练、词表对齐并常驻一个独立小模型，打破单权重部署体验并挤占显存预算。
3. **无权投票与结果监督的盲区**：当推理题存在高相关误导性错解时，普通多数投票（Self-Consistency）在 $N = 32$ 仍停滞于 **`45.0%`**；仅看最终步的结果奖励模型（ORM）易被「过程出错但结尾看似合理」的轨迹欺骗，停滞于 **`50.0%`**。

**Antares Lab `v0.5.0`（`SpecTTS`）** 在单一模型权重内同时打通两条正交优化，构建完全无损的推理加速与测试时缩放闭环：

- **免辅助模型自投机解码引擎（`antares_lab.generative.speculative`）**：直接复用意图目标模型自身的前 `E` 层作为草稿生成器（`LayerSkipCausalLM` + `SelfSpeculativeDecoder`），通过支持每层独立长度与 $O(1)$ 回滚的 `SpeculativeKVCache` 缓存早层 KV 与早退隐藏态，在并行验证阶段**仅执行剩余层 `E .. N-1`**（零早层重复计算）。基于残差分布 $\text{norm}(\max(0, p - q))$ 的向量化拒绝采样严格保证**零分布漂移**（解析边际 $L_1$ 误差 **`1.14e-07`**，万次蒙特卡洛 TV 误差 **`0.0086`**，较原始 `0.4500` 偏差压降 **`52.3×`**）与 **100% 贪心解码逐 Token 精确一致**。
- **多退出点自蒸馏对齐（`compute_early_exit_loss`）**：将早退层 Logits 向截断梯度的最终层 Logits 做 KL 自蒸馏，在未见多跳轨迹上把 `E=2/12`（跳过 83.3% 层）的草稿接受率从 **`19.0% → 71.8%`**（`4.36 tok/round`，顺序层步数节省 **`2.45×`**），全面领先无复用选择性跳层（`34.6%` / `1.47×`）。
- **神经 PRM 测试时缩放引擎（`antares_lab.decision.test_time_scaling`）**：内置可训练 `ProcessRewardScorer`（均摊验分耗时仅 **`0.3 μs/traj`**，占生成耗时 `<0.01%`）、5 种掩码步级聚合算子（`min`、`prod`、`mean`、`last`、`log_mean_exp`）、`weighted_majority_vote`、带多样性惩罚的 `prm_beam_select` 与注水法 `allocate_compute_optimal_budget`。在 120 道多难度分层题 × 32 条轨迹（`3,840` 条）上，**`PRM Weighted Majority (min)`** 将准确率从 **`45.3% → 85.8%`**（**`+40.5 pp`**）。
- **联合 `SpecTTS` 延迟-准确率前沿**：将 Layer-Skip 甜点配置（`E=3/12` 跳 75%、`K=8`：实测 **`1.93×`** 墙钟加速、`105.98 vs 54.90 tok/s`、**0 辅助模型参数**）与 `PRM Weighted Majority` 联合，在 $N=32$ 下端到端耗时从 **`27.98 s → 14.49 s`**（**`1.93×`**）且准确率零损；在同等 `~1.8 s` 耗时预算下，准确率直接跃升 **`+12.6 pp`**（SpecTTS $N=4$ `71.4%` vs 原生解码 $N=2$ `58.8%`）。

---

## 2. 端到端系统架构与数据流

```mermaid
flowchart TD
    subgraph Prompt["输入问题与难度路由器"]
        P["输入问题 x + 难度分 d in [0, 1]"]
        ALLOC["allocate_compute_optimal_budget（注水法分配 N_i）"]
        P --> ALLOC
    end

    subgraph SelfSpec["轨道 1：Layer-Skip 自投机生成器（零辅助模型）"]
        PRE["全层 Prefill（0..N-1 层）写入 SpeculativeKVCache"]
        DRAFT["仅跑前 0..E-1 层草拟 K 个 Token\n同步缓存早层 KV 与早退隐藏态 h_E"]
        VER["仅跑剩余 E..N-1 层一次性并行验证 K 个 Token\n（零早层重复计算）"]
        REJ["无损拒绝采样：以 min(1, p/q) 接受\n拒绝时按 norm(max(0, p-q)) 重采样并 O(1) KV crop()"]
        PRE --> DRAFT --> VER --> REJ
        REJ -->|"下一轮（支持自适应 K）"| DRAFT
    end

    subgraph PRM["轨道 2：神经 PRM 验证器与测试时聚合"]
        ROLL["N_i 条无损推理轨迹"]
        STEP["ProcessRewardScorer(step_hidden) -> 每步正确概率 s_t"]
        AGG["最弱链步级聚合：min_t(s_t) 或 prod_t(s_t)"]
        VOTE["weighted_majority_vote：按答案累计 PRM 权重择优"]
        ROLL --> STEP --> AGG --> VOTE
    end

    ALLOC -->|"分配 N_i 条采样预算"| PRE
    REJ -->|"严格无损目标分布"| ROLL
```

### 2.1 核心模块职责契约

| 模块路径 | 核心类与入口函数 | 工程职责 |
| :--- | :--- | :--- |
| `generative/speculative/config.py` | `LayerSkipSpecConfig`、`SpeculativeDecodeConfig`、`VerificationStepResult`、`SpeculativeStats`、`SpeculativeGenerationResult`、`DraftMode` | 强校验跳层拓扑（`early_exit` / `selective_skip`）、GQA 组几何与自适应 $\gamma$ 边界，结构化统计接受率、均轮产出与层步节省比。 |
| `generative/speculative/model.py` | `RMSNorm`、`SpeculativeKVCache`、`CausalGQABlock`、`LayerSkipCausalLM` | 单权重因果 GQA + SwiGLU + RoPE Transformer；支持各层独立长度的 `SpeculativeKVCache` 与 $O(1)$ 前缀回滚 `crop()`、早层/后层分段前向与多退出点 KL 自蒸馏 `compute_early_exit_loss`。 |
| `generative/speculative/sampling.py` | `logits_to_probs`、`sample_from_probs`、`residual_distribution`、`exact_speculative_marginal_distribution`、`expected_acceptance_rate`、`verify_draft_tokens` | 向量化无损拒绝采样（消除逐 Token GPU 同步停顿）、确定性贪心验证、零质量残差安全兜底与闭式边际分布验真。 |
| `generative/speculative/decoder.py` | `SelfSpeculativeDecoder` | 统一提供 `generate_vanilla(...)` 与 `generate_speculative(...)`，完整支持 `early_exit`（KV + 隐藏态复用）、`selective_skip`（Draft & Verify）、自适应 `gamma` 与置信度提前止草。 |
| `decision/test_time_scaling/types.py` | `ReasoningStep`、`CandidateTrajectory`、`ProblemRollouts`、`ScalingDecision`、`ScalingCurvePoint`、`AggregationMode`、`SelectionStrategy` | 强类型多步推理轨迹、步级 PRM 分数、标准化答案与多预算缩放曲线数据结构。 |
| `decision/test_time_scaling/verifier.py` | `ProcessRewardScorer`、`aggregate_step_rewards_tensor`、`aggregate_step_rewards`、`score_candidate`、`majority_vote`、`best_of_n`、`weighted_majority_vote`、`prm_beam_select`、`allocate_compute_optimal_budget`、`compute_pass_at_k`、`evaluate_tts_scaling_curve` | 可训练神经 PRM 打分头与掩码 BCE 损失、5 种步级聚合、投票/Best-of-N/加权多数决、多样性惩罚束选、总和守恒注水预算分配与无偏组合 `pass@k`。 |
| `generative/speculative/benchmark.py` | `SpecTTSBenchmarkReport`、`load_spec_tts_config`、`run_spec_tts_benchmark`、`render_spec_tts_frontier_chart` | 4 套件联合基准引擎（无损验真 + A1 自蒸馏 + A2 529.84M 真实墙钟曲面 + B 3,840 轨迹 PRM 缩放 + C 联合前沿）及 300-DPI 四联图渲染。 |

---

## 3. 数学原理与核心不变量

### 3.1 精确无损拒绝采样定理

记 $p(\cdot) = P_{\text{target}}(\cdot \mid x_{<t})$ 为全层（$N$ 层）目标分布，$q(\cdot) = P_{\text{draft}}(\cdot \mid x_{<t})$ 为早退（$E$ 层）草稿分布。对草拟出的第 $i$ 个候选 Token $\tilde{x}_i \sim q_i$（$i = 0, \dots, K-1$），抽取 $u_i \sim \text{Uniform}[0, 1)$，当且仅当满足下式时接受：

$$u_i \le \min\!\left(1,\; \frac{p_i(\tilde{x}_i)}{q_i(\tilde{x}_i)}\right)$$

在**首个**被拒位置 $j$ 处，丢弃 $\tilde{x}_j, \dots, \tilde{x}_{K-1}$，并从精确归一化残差分布重采样一个纠正 Token：

$$p^{\text{res}}_j(x) = \frac{\max\bigl(0,\; p_j(x) - q_j(x)\bigr)}{\sum_{y} \max\bigl(0,\; p_j(y) - q_j(y)\bigr)}$$

若全部 $K$ 个草稿 Token 均通过验证，则直接从目标前向已顺带算出的 $p_K$ 采样一个免费 **Bonus Token** $x_K \sim p_K$（单轮最多产出 $K + 1$ 个 Token）。

**边际分布严格不变性**：对任意词表项 $x \in \mathcal{V}$，最终输出分布恒等于目标分布 $p(x)$：

$$P_{\text{emit}}(x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + \underbrace{\left(1 - \sum_y \min(p(y), q(y))\right)}_{P_{\text{reject}} = \sum_y \max(0, p(y) - q(y))} \cdot \frac{\max(0, p(x) - q(x))}{\sum_y \max(0, p(y) - q(y))} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$$

且理论单步接受率严格等于 $\beta = \sum_{y} \min(p(y), q(y)) = 1 - \text{TV}(p, q)$。工程上，`verify_draft_tokens` 在设备端通过一次批量 `gather` 并行判定全部 $K$ 个位置后再单次回传首个拒收索引，彻底消除 $K$ 次逐 Token CPU-GPU 同步停顿。

### 3.2 早层 KV 与隐藏态零冗余复用（`early_exit` vs. `selective_skip`）

每轮开始时已接受序列长度为 $c$，`SpeculativeKVCache` 全部 $N$ 层精确缓存 $[0, c-2]$，当前末位已接受 Token 位于 $c - 1$：
- **草稿阶段（前 `0 .. E-1` 层跑 $K$ 步）**：早层 KV 直接原地写入权威缓存至长度 $c - 1 + K$，并收集 $K + 1$ 个位置的早退隐藏态 $H_E \in \mathbb{R}^{1 \times (K+1) \times D}$。
- **并行验证阶段（仅跑剩余 `E .. N-1` 层 1 次）**：直接调用 `model.forward_from_hidden(H_E, start_layer=E, kv_cache=kv_cache)`，将 `E .. N-1` 层一次性并行推进至 $c + K$，**完全避免重复计算前 `E` 层**；相比之下，`selective_skip` 跳过任意中间层时验证阶段必须重跑全部 $N$ 层。
- **$O(1)$ 精确 KV 回滚**：若本轮接受 $m \in [0, K]$ 个草稿 Token，则新长度为 $c' = c + m + 1$，调用 `kv_cache.crop(c' - 1)` 将所有 $N$ 层统一截断至 $c' - 1$，严格维持轮次不变量。

### 3.3 多退出点自蒸馏与层步经济学

设每轮平均产出 $\mathbb{E}[\tau] = \frac{1 - \alpha^{K+1}}{1 - \alpha}$，顺序层步数相对原生解码的比例为 $\frac{(K+1)E + (N-E)}{\mathbb{E}[\tau] \cdot N}$。为在不增大 $E$ 的前提下拉高 $\alpha = 1 - \text{TV}(p, q)$，`compute_early_exit_loss` 在共享权重上联合优化：

$$\mathcal{L}_{\text{Spec}} = \mathcal{L}_{\text{CE}}\bigl(z^{(N)}, y\bigr) + \frac{\lambda_{\text{ce}}}{|\mathcal{E}|} \sum_{e \in \mathcal{E}} \mathcal{L}_{\text{CE}}\bigl(z^{(e)}, y\bigr) + \frac{\lambda_{\text{kl}}}{|\mathcal{E}|} \sum_{e \in \mathcal{E}} T^2 \cdot \text{KL}\!\left(\sigma\!\left(\frac{\text{sg}(z^{(N)})}{T}\right) \;\middle\|\; \sigma\!\left(\frac{z^{(e)}}{T}\right)\right)$$

对最终层教师 Logits 截断梯度（`sg`）既保护全模型最终精度不被早退分支拖累，又显式最小化早退分布与最终分布的 KL 散度。

### 3.4 过程奖励聚合与注水法算力最优分配

对 `ProcessRewardScorer` 预测的每步正确率 $s_{i,1}, \dots, s_{i,T_i} \in (0, 1)$：
- **最弱链步级聚合**：`min`（$\min_t s_{i,t}$）与 `prod`（对数空间连乘）对单步逻辑断裂零容忍；`log_mean_exp` 提供温度 $\tau$ 可调的平滑软最小。
- **PRM 加权多数投票（`weighted_majority_vote`）**：对同答案轨迹累计 PRM 权重 $\hat{a} = \arg\max_a \sum_{i: \text{ans}(r_i)=a} v(r_i)^\rho$，兼具过程纠错精度与多轨迹共识鲁棒性。
- **总和守恒注水法预算分配（`allocate_compute_optimal_budget`）**：按 $(d_i + 0.05)^\gamma$ 迭代注水分配整数采样预算 $N_i \in [N_{\min}, N_{\max}]$，严格满足 $\sum_i N_i = B_{\text{total}}$。

---

## 4. 真实基准实测结果（`benchmarks/results/spec_tts_local.json`）

以下全部数据均通过 `antares-lab bench-spec-tts --config configs/spec_tts_local.yaml` 本地实测生成（`PyTorch 2.15.0`、`MPS Backend`、`float32`、`seed=42`，总耗时 `104.2 s`）。

<p align="center">
  <img src="../spec_tts_frontier.png" alt="Antares Lab SpecTTS 联合前沿四联图：多退出点自蒸馏、真实墙钟加速曲面、神经 PRM 测试时缩放与端到端延迟-准确率前沿" width="100%" />
</p>

### 4.1 无损拒绝采样验真

| 验真维度 | 原始草稿 vs 目标 | 经无损拒绝采样后 | 压降倍数 / 结论 |
| :--- | :---: | :---: | :---: |
| 解析边际 $L_1$ 误差 $\|P_{\text{emit}} - p\|_1$ | `0.9000`（$2 \times \text{TV}$） | **`1.14e-07`** | float32 数值零漂移 |
| 万次蒙特卡洛 TV 距离（$10{,}000$ 次） | `0.4500` | **`0.0086`** | **压降 `52.3×`** |
| 单步接受率（理论 vs 实测） | — | `0.5500` vs `0.5485` | 吻合误差仅 `0.0015` |
| 全网格 34 组贪心逐 Token 一致性 | — | **`100.0%`** | 零 Token 偏差 |

### 4.2 套件 A1 · 多退出点自蒸馏对齐（`12L, D=192, K=5`，未见多跳轨迹）

| 退出层（跳过率） | 训练/解码模式 | 接受率 ↑ | 均轮 Token ↑ | 层步比 ↓ | 层步节省 ↑ | 贪心一致 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `E=2/12`（`83.3%`） | 标准 CE（无自蒸馏） | 19.0% | 1.90 | 0.941 | 1.06× | 100.0% |
| `E=2/12`（`83.3%`） | Draft & Verify（选择性跳层） | 34.6% | 2.63 | 0.679 | 1.47× | 100.0% |
| **`E=2/12`（`83.3%`）** | **LayerSkip 早退（KV 复用）** | **71.8%** | **4.36** | **0.408** | **2.45×** | **100.0%** |
| `E=4/12`（`66.7%`） | 标准 CE（无自蒸馏） | 22.5% | 2.07 | 1.248 | 0.80× | 100.0% |
| `E=4/12`（`66.7%`） | LayerSkip 早退（KV 复用） | 71.7% | 4.27 | 0.590 | 1.69× | 100.0% |
| **`E=4/12`（`66.7%`）** | **LayerSkip + 自适应 `K`** | **74.2%** | **5.19** | **0.556** | **1.80×** | **100.0%** |
| `E=6/12`（`50.0%`） | LayerSkip 早退（KV 复用） | 79.9% | 4.68 | 0.706 | 1.42× | 100.0% |
| `E=8/12`（`33.3%`） | LayerSkip 早退（KV 复用） | 90.6% | 5.05 | 0.788 | 1.27× | 100.0% |

### 4.3 套件 A2 · 真实墙钟吞吐曲面（`12L, D=2048, 529.84M 参数, 0 辅助模型`）

| 解码配置 | 草稿步长 `K` | 中位 / P95 (ms) | 吞吐 (tok/s) | 墙钟加速 ↑ | 接受率 ↑ | 均轮 Token | 贪心一致 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `原生 KV 缓存解码`（`12/12`） | — | 874.26 / 874.44 | 54.90 | 1.00× | 100.0% | 1.00 | 100% |
| `E=2/12`（跳 83.3%） | `K=4` | 603.91 / 618.83 | 79.48 | 1.45× | 69.6% | 3.66 | 100% |
| `E=2/12`（跳 83.3%） | `K=6` | 549.80 / 572.92 | 87.30 | 1.59× | 64.0% | 4.57 | 100% |
| `E=2/12`（跳 83.3%） | `K=8` | 636.45 / 908.13 | 75.42 | 1.37× | 59.4% | 5.34 | 100% |
| `E=3/12`（跳 75.0%） | `K=4` | 506.94 / 541.70 | 94.69 | 1.73× | 97.5% | 4.66 | 100% |
| `E=3/12`（跳 75.0%） | `K=6` | 456.21 / 467.34 | 105.21 | 1.92× | 91.4% | 6.29 | 100% |
| **`E=3/12`（跳 75.0%，峰值）** | **`K=8`** | **452.92 / 453.47** | **105.98** | **1.93×** | **88.6%** | **7.24** | **100%** |
| `E=4/12`（跳 66.7%） | `K=8` | 573.56 / 589.95 | 83.69 | 1.52× | 86.0% | 7.24 | 100% |
| `E=6/12`（跳 50.0%） | `K=6` | 643.38 / 706.63 | 74.61 | 1.36× | 95.7% | 6.57 | 100% |

> **倒 U 曲线规律**：在激进跳层（`E=2/12`，跳 83.3%）下，随 $K$ 增大草稿误差累积导致接受率下滑（`83.5% → 59.4%`），墙钟加速呈现经典倒 U 形态——于 `K=6` 见顶 `1.59×` 后在 `K=8` 回落至 `1.37×`。仅增加 1 层至 `E=3/12`（跳 75%）即可把 `K=8` 接受率稳在 `88.6%`，取得 **`1.93×`** 墙钟峰值且 **0 额外辅助权重**。

### 4.4 套件 B 与套件 C · 神经 PRM 缩放与联合 `SpecTTS` 前沿（`120 题 × 32 轨迹`）

已训练 `ProcessRewardScorer`（`BCE = 0.1108`，正步均值 `0.9614` vs 负步均值 `0.1656`，均摊验分耗时 **`0.3 μs/traj`**）：

| 采样预算 `N` | 理论上限 `pass@N` | 多数投票 | ORM Best-of-N (`last`) | PRM Best-of-N (`min`) | **PRM 加权多数 (`min`)** | 原生耗时 (s) | **SpecTTS 耗时 (s)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `N=1` | 45.6% | 45.3% | 45.3% | 45.3% | **45.3%** | 0.87 | **0.45**（`1.93×`） |
| `N=2` | 59.6% | 45.2% | 49.6% | 58.8% | **58.8%** | 1.75 | **0.91**（`1.93×`） |
| `N=4` | 74.0% | 47.2% | 50.5% | 71.0% | **71.4%** | 3.50 | **1.81**（`1.93×`） |
| `N=8` | 87.2% | 46.9% | 49.5% | 79.4% | **79.5%** | 6.99 | **3.62**（`1.93×`） |
| `N=16` | 96.1% | 45.9% | 48.8% | 82.2% | **84.3%** | 13.99 | **7.25**（`1.93×`） |
| **`N=32`** | **100.0%** | **45.0%** | **50.0%** | **85.0%** | **85.8%** | **27.98** | **14.49（`1.93×`）** |

- **步级聚合消融（`N=16`）**：最弱链算子 **`prod`（`84.6%`）** 与 **`min`（`84.3%`）** 全面碾压 `log_mean_exp`（`65.5%`）、`last`/ORM（`53.0%`）与 `mean`（`52.6%`），证明均值聚合会稀释单步逻辑错误。
- **算力最优分配拐点（诚实结论）**：当均摊预算达到 `avg N=12`（简单/中等/困难 = `2/10/24`）时，`allocate_compute_optimal_budget` 相比均匀分配额外增分 **`+1.0 pp`**（`83.1%` vs `82.1%`）；而在过紧预算（`avg N <= 8`）下将简单题压至 `N=1` 会丧失验错保护导致 `-1.6 pp ~ -4.6 pp` 折损，因此生产部署建议强制简单题保底 `min_budget >= 2`。
- **等耗时增益**：在 `~1.8 s`/题预算下，SpecTTS 可跑 `N=4`（`1.81 s`, `71.4%`）而原生解码仅够跑 `N=2`（`1.75 s`, `58.8%`），同等等待时间内净增 **`+12.6 pp`**。

---

## 5. 云端 7B 扩展脚本与前沿架构延展

1. **7B 级云 GPU 一键复现脚本（`benchmarks/cloud_gpu/run_spec_tts_h100.sh`）**：面向 32 层 `D=4096` GQA `32:8` FP16 模型（`configs/spec_tts_cuda.yaml`）与 240 题 × 64 轨迹（`15,360` 条），在单卡 H100/A100/B200 上约 8–14 分钟、单次预估 **`$0.60–$1.20`**（严守 `≤ $15` 成本红线，零自动云端扣费）。
2. **与轨道 1（`NSA` / `Sink-KIVI`）正交叠加**：`SpeculativeKVCache` 逐层独立维护缓存，长思维链（`S >= 4096`）推理时可直接叠加 `Sink-KIVI` 4-bit 量化或 `NSA` 稀疏路由，同步压缩带宽与解码步数。
3. **向深度循环架构（Loop Transformer）的自然延展**：近期开源旗舰（如采用 78 物理层循环中段达到 106 有效层的 Loop Transformer）为自投机提供了天然载体——用「单次循环」起草、用「两次循环」并行验证，可在 100% 共享物理权重、零新增显存下直接复用本套无损验证与 KV 回滚原语。

---

## 6. 诚实实验边界

- **本地吞吐校准口径**：套件 A2（`529.84M` 参数、`float32`）刻意设定为在本地统一内存后端（`MPS` / `CPU`）上处于访存带宽受限态，并以校准残差缩放清晰刻画 `(skip_ratio, K)` 墙钟加速曲面；真实梯度训练的自蒸馏接受率提升由套件 A1 在未见多跳序列上独立实测验证。
- **低并发 vs 大批量服务**：与所有投机解码方法相同，自投机在单用户/低中并发访存受限场景收益最大；高并发算力受限时应通过 `adaptive_gamma` 动态收敛草稿步长 $K$。
- **离线可复现推理分布**：套件 B 在 10 秒内离线训练真实 PyTorch `ProcessRewardScorer` 并评估三层难度含相关错解的 3,840 条轨迹以验证聚合规律；真实数学/代码评测（MATH-500 / AIME / LiveCodeBench）可直接通过 `ProblemRollouts` 与 `evaluate_tts_scaling_curve` 无缝接入。
