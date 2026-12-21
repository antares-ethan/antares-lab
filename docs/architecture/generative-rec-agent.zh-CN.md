# 架构蓝图 RFC：端到端生成式推荐智能体（`rec_agent`）

**状态**：已完成实现与百万级实测基准验证（`v0.4.0` · `antares_lab.rec_agent`）  
**技术范式**：OneRec-V2 / OneRec-Think / ETEGRec / KDD-2026 STATIC 风格统一生成式推荐 + 百万级压缩 CSR/Bitset 前缀树 + 超长历史 `Sink-KIVI` 服务 + GRPO 后训练 + 智能体工具与自反思  
**运行后端**：CUDA / MPS / CPU（`PyTorch >= 2.2`）

---

## 1. 概述与设计动机

传统工业级多阶段推荐漏斗（召回 → 粗排 → 精排 → 重排）存在三大结构性瓶颈：
1. **目标割裂（Objective Fragmentation）**：各阶段优化互不对齐的代理损失函数，导致严重的曝光偏差以及排序目标与业务硬约束脱节。
2. **冷启动饥饿（Cold-Start Starvation）**：纯 ID Embedding 与协同过滤/共现（Co-Visitation）召回对零历史点击的新上架商品无法打分或严重欠曝光。
3. **硬约束穿透（Hard Constraint Leakage）**：精排模型中的软惩罚项无法在服务阶段保证 100% 过滤缺货、超预算、已交互或用户显式不喜欢的商品。

`antares_lab.rec_agent` 将语义检索、显式意图规划、硬约束执行、冷启动发现与多目标 RL 对齐统一于单一端到端**生成式推荐智能体（Generative Recommendation Agent）**：
- **离线多模态语义离散化（`rq_vae.py`）**：通过多层残差量化变分自编码器（`RQVAE`）将商品内容向量编码为层次化 **Semantic ID（SID）**，内置 K-Means++ 残差冷启动初始化、EMA 码本更新、死码复活（Dead-Code Revival）以及确定性冲突消歧注册表（`SemanticIDIndex`）。
- **双阶段 SFT + GRPO 后训练（`model.py` + `trainer.py` + `rewards.py`）**：先以监督学习（SFT）在统一的历史 SID + `<THINK>` 规划词表上训练轻量因果 Transformer（`GenerativeRecTransformer`），再直接集成 **`antares_lab.decision.GRPOOptimizer`**，以可验证多目标复合奖励（精准相关 + 语义子簇部分奖励 + 硬约束合规 + 冷启动发现 + 组内多样性防坍塌）和无偏 Schulman-$k_3$ KL 约束优化策略网络。
- **在线低延迟智能体推理闭环（`agent.py` + `trie.py`）**：完整串联 `UserPreferenceMemory` → `IntentPlanner (<THINK>)` → `CatalogToolRegistry`（动态库存/预算过滤 + RQ-VAE 冷启动语义桥接）→ **动态前缀树约束解码（`SemanticIDTrie`，$O(1)$ 子树位掩码剪枝）** → `audit_recommendations` 与有界单步自反思（`max_reflections=1`）。

---

## 2. 端到端系统架构

```mermaid
flowchart TD
    subgraph Offline["离线多模态语义编码与索引构建"]
        EMB["商品多模态内容向量 (N x D)"]
        RQVAE["多层 RQ-VAE (K-Means++ + EMA + 死码复活)"]
        SIDX["SemanticIDIndex (唯一双射 SID + 前缀倒排表)"]
        TRIE["SemanticIDTrie (分层偏置前缀树 + 子树位掩码)"]
        EMB --> RQVAE --> SIDX --> TRIE
    end

    subgraph Training["双阶段训练流水线 (SFT -> GRPO)"]
        LOGS["历史用户交互日志 (仅包含暖启动商品)"]
        SFT["阶段 2: 监督式 Next-SID 预训练 (GenerativeRecTransformer)"]
        REF["冻结 SFT 参考策略 (pi_ref)"]
        ROLL["前缀树约束组采样 (每 Prompt 采样 G 条有效 SID 轨迹)"]
        VER["可验证多目标奖励 (相关性 + 硬约束 + 冷启动 + 组内多样性)"]
        GRPO["阶段 3: antares_lab.decision.GRPOOptimizer (Clip-Higher + Schulman-k3 KL)"]
        LOGS --> SFT
        SIDX --> SFT
        SFT --> REF
        SFT --> ROLL
        TRIE --> ROLL
        ROLL --> VER --> GRPO
        REF --> GRPO
        GRPO -->|"策略梯度更新 (pi_theta)"| ROLL
    end

    subgraph Online["在线低延迟智能体推理引擎 (生产目标 P99 <= 80 ms)"]
        REQ["实时用户请求与上下文"]
        MEM["1. UserPreferenceMemory (时间衰减偏好与负反馈记忆)"]
        PLAN["2. IntentPlanner (生成 <THINK> 规划 Token 与多样性目标)"]
        T1["3a. 工具: filter_eligible_catalog (库存/预算/负反馈/去重 -> 动态位掩码)"]
        T2["3b. 工具: cold_start_semantic_bridge (RQ-VAE 语义前缀冷启动桥接)"]
        DEC["4. 动态前缀树约束束搜索解码 (GRPO 策略 + 实时允许掩码)"]
        AUD["5. 工具: audit_recommendations (硬约束违规/类目坍塌/冷启动覆盖审计)"]
        REFL["有界自反思重解码 (max_reflections=1, 多样化前缀树补齐)"]
        RESP["结构化 RecommendationTrace + Top-K 推荐列表"]

        REQ --> MEM --> PLAN
        PLAN --> T1
        PLAN --> T2
        T1 -->|"动态允许位掩码"| DEC
        T2 -->|"语义前缀增益与冷启动候选"| DEC
        GRPO -.->|"上线推理权重"| DEC
        TRIE -.-> DEC
        DEC --> AUD
        AUD -->|"审计通过"| RESP
        AUD -->|"检出异常 (至多 1 次反思)"| REFL --> RESP
    end
```

### 2.1 核心模块与契约职责

| 模块路径 | 核心类与接口 | 职责边界 |
| :--- | :--- | :--- |
| `rec_agent/rq_vae.py` | `RQVAE`, `ResidualQuantizerLayer`, `SemanticIDIndex`, `SemanticIDDiagnostics` | 多层残差向量量化、K-Means++ 初始化、EMA 与死码复活、唯一双射 SID `(c0, c1, c2, d)` 分配、前缀倒排查询与增量新商品注册（`register_new_item`）。 |
| `rec_agent/trie.py` | `RecVocab`, `SemanticIDTrie`, `SemanticTrieProtocol`, `TrieConstrainedLogitsProcessor`, `constrained_beam_search`, `sample_constrained_group` | 分层互不重叠 SID 词表、支持 $O(1)$ 子树位掩码动态剪枝的参考前缀树、与压缩 CSR Trie 共享协议、向量化 `-inf` logits 掩码、约束/无约束束搜索以及 GRPO 批量组采样。 |
| `rec_agent/compressed_trie.py` | `CompressedSemanticIDTrie`, `CatalogBitset`, `CompressedTrieStats`, `estimate_pointer_trie_bytes` | **v0.4**：向量化 `np.lexsort` CSR + 顶层稠密查表 + 3 级分层 `uint64` `CatalogBitset`，支撑百万级 SID（100 万商品仅 `25.69 MiB`）与 $O(1)$ 免重建实时缺货/预算剪枝。 |
| `rec_agent/etegrec.py` | `ETEGRecJointTrainer`, `JointAlignmentLoss`, `ETEGRecConfig`, `ETEGRecTrainConfig`, `ETEGRecRoundLog`, `build_capacity_bounded_sid_index` | **v0.4**：端到端 Tokenizer–Policy 联合对齐目标（$\mathcal{L}_{\text{SIA}}$ 序列-语义对称 KL + $\mathcal{L}_{\text{PSA}}$ 偏好-语义 InfoNCE + 码本均衡与死码复活），支持交替/联合双调度。 |
| `rec_agent/kv_serving.py` | `RecTransformerKVCache`, `prefill_rec_kv_cache`, `kv_cached_decode_step`, `kv_cached_constrained_beam_search`, `resolve_rec_quantizer` | **v0.4**：`rec_agent × Sink-KIVI` 超长历史服务引擎，精准对齐 `<BOS>` 锚点 + 量化长期行为历史 + FP16 近期会话与 `<THINK>` 计划，并接通前缀共享约束束搜索。 |
| `rec_agent/scale_benchmark.py` | `run_rec_agent_scale_benchmark`, `RecAgentScaleReport`, `render_rec_agent_scale_chart` | **v0.4**：三套件规模协同基准（Suite A 1K→1M CSR Trie、Suite B 超长历史 `Sink-KIVI` 延迟与保真、Suite C ETEGRec 交替/解耦/联合同算力消融）。 |
| `rec_agent/model.py` | `GenerativeRecTransformer`, `RecModelConfig`, `build_session_prompt` | 基于 RMSNorm + 因果自注意力 + SwiGLU 的轻量 Decoder-only Transformer，提供 `compute_sft_loss` 与 GRPO 所需的 `evaluate_sequence_log_probs`。 |
| `rec_agent/datasets.py` | `StructuredRecBenchmark`, `MovieLensAdapter`, `AmazonReviewsAdapter`, `RecDatasetSplit` | 零联网确定性多意图基准（512 商品、20% 冷启动留出、16% 缺货、时序兴趣迁移、预算与负反馈约束），以及 MovieLens / Amazon Reviews 本地文件适配器。 |
| `rec_agent/rewards.py` | `RecRewardConfig`, `compute_rec_trajectory_rewards`, `ndcg_at_k`, `constraint_compliance_rate`, `cold_start_recall_at_k` | 可验证多目标 GRPO 轨迹奖励计算与六维离线评测指标体系。 |
| `rec_agent/trainer.py` | `train_rq_vae`, `train_sft`, `train_grpo`, `GRPOStepLog` | 串联三阶段训练：RQ-VAE → SFT（自动保存最佳验证集权重）→ 直接调用 `antares_lab.decision.GRPOOptimizer` 与 `TrajectoryBatch` 执行 RL 后训练。 |
| `rec_agent/agent.py` | `GenerativeRecAgent`, `UserPreferenceMemory`, `IntentPlanner`, `CatalogToolRegistry`, `RecommendationTrace` | 多轮偏好记忆、显式 `<THINK>` 规划、3 个可观测目录工具、动态约束解码及带分阶段耗时统计的有界自反思闭环。 |

---

## 3. 实测五系统端到端消融基准

以下所有指标均来自本地实跑结果（`benchmarks/results/rec_agent_local.json`、`docs/rec_agent_ablation.png`），执行命令 `python benchmarks/bench_rec_agent.py --config configs/rec_agent_local.yaml`（PyTorch MPS Backend，`seed=42`，512 商品 / 96 冷启动新品，1,800 训练 / 160 验证 / 220 测试会话，端到端全流程总耗时 `29.03s`）：

- **阶段 1 RQ-VAE 诊断**：`512/512` 唯一双射 SID，三层码本利用率全部达到 **100.0%**（`[1.0, 1.0, 1.0]`），训练期间触发 **27** 次死码复活，原始前缀冲突率 `12.3%`（由确定性消歧位完全化解），最终重构 MSE 为 `0.00498`。
- **阶段 3 GRPO 训练曲线（`GRPOOptimizer`）**：经过 48 步优化（`G=8`、`B=32`、DAPO 非对称 Clip-Higher `0.20/0.28`、Schulman-$k_3$ KL $\beta=0.035$），批均轨迹奖励从 `0.9262` 稳步提升至 `1.5846`（EMA：`0.93 → 1.46`，`+0.54`），验证集 `NDCG@10` 从 `0.3128` 提升至 `0.3967`（`+0.0839` / 相对增益 `+26.8%`），采样硬约束合规率从 `52.3%` 提升至 `84.0%`。

| 评测系统 | NDCG@10 | Recall@10 | 合法 SID 率 | 约束合规率 | 冷启动 R@10 | 类目多样性 | 均值延迟 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Popularity + Co-Vis（流行度+共现基线） | 0.3502 | 0.2500 | 1.0000 | 0.5968 | 0.0000 | 0.4969 | 0.15 |
| SFT (Unconstrained)（无约束生成） | 0.2721 | 0.2117 | 0.9259 | 0.4909 | 0.0023 | 0.1901 | 7.78 |
| SFT + Prefix-Trie（静态前缀树约束） | 0.2835 | 0.2212 | 1.0000 | 0.5155 | 0.0064 | 0.2004 | 12.14 |
| SFT + Trie + GRPO（RL 后训练对齐） | 0.3704 | 0.2674 | 1.0000 | 0.7027 | 0.0962 | 0.2148 | 8.32 |
| **Rec-Agent (Full)（完整智能体）** | **0.4963** | **0.3068** | **1.0000** | **1.0000** | **0.8095** | **0.4736** | **22.46** |

![Antares Lab Rec-Agent 消融实验图](../rec_agent_ablation.png)

**核心结论**：
1. **前缀树彻底根除 SID 幻觉**：无约束 SFT 在 Top-10 中产生 `7.4%` 的非法/虚构 SID（合法率 `0.9259`）；接入 `SemanticIDTrie` 后合法率达到 `1.0000`，同时将 `NDCG@10`（`0.2721 → 0.2835`）、`Recall@10`（`0.2117 → 0.2212`）与约束合规率（`0.4909 → 0.5155`）全面抬升。
2. **GRPO 仅靠权重优化即反超经典共现召回**：使用 `GRPOOptimizer` 后训练后，`NDCG@10` 相对 SFT+Trie 大幅跃升 **`+30.7%`**（`0.2835 → 0.3704`），超越 `Popularity + Co-Vis`（`0.3502`）；合规率提升 `+18.7 pp`（`0.5155 → 0.7027`），冷启动召回提升 `15.0×`（`0.0064 → 0.0962`），且无需改变推理架构。
3. **完整 Rec-Agent 打通生产级最后十公里**：叠加多轮用户记忆、动态位掩码前缀树、RQ-VAE 冷启动语义桥接与有界自反思后，`NDCG@10` 跃升至 **`0.4963`**（较共现基线 `+41.7%`，较纯 GRPO `+34.0%`），硬约束合规率达 **`1.0000`**（2,200 个推荐槽位零违规），冷启动召回率飙升至 **`0.8095`**，类目多样性由坍塌态 `0.2148` 恢复至 **`0.4736`**。

---

## 4. 百万级规模协同基准（`v0.4.0`）：CSR/Bitset Trie × 超长历史 `Sink-KIVI` × ETEGRec

为突破小目录指针前缀树与短会话的瓶颈，`v0.4.0` 新增三大生产导向子系统（`compressed_trie.py`、`kv_serving.py`、`etegrec.py`）并交付一键可复现三套件规模协同基准（`antares-lab bench-rec-scale --config configs/rec_agent_scale_local.yaml`，实测结果归档于 `benchmarks/results/rec_agent_scale_local.json` 与 `docs/rec_agent_scale_codesign.png`，PyTorch `2.15.0`，`MPS Backend`，`float16`，`seed=42`，总耗时 `20.81s`）。

![Antares Lab Rec-Agent 百万级规模协同基准四联图](../rec_agent_scale_codesign.png)

### 4.1 套件 A · 百万级压缩 CSR/Bitset 前缀树缩放（`L = 4`，`K = 64`）

借鉴 KDD 2026 STATIC（`arXiv:2602.22647`）思路，`CompressedSemanticIDTrie` 以向量化 `np.lexsort` 连续 CSR 数组、顶层稠密查表和按 DFS 先序排列的 3 级分层 `uint64` `CatalogBitset` 替代 Python 指针树，使任意子树天然映射至连续叶子区间 `[lo_u, hi_u)`：

| 目录规模（唯一 SID） | CSR + Bitset (MiB) | 单商品字节 (B/item) | CSR 构建 (ms) | 5% 实时缺货切换 (ms) | 平均查询 (μs) | 完整/纯结构指针树 (MiB) | 显存压降（相对完整/纯结构） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | 0.072 | 75.95 | 0.41 | 0.07 | 9.44 | 1.106 / 0.832 | 15.3× / 11.5× |
| 5,000 | 0.255 | 53.46 | 0.58 | 0.07 | 12.61 | 8.116 / 3.360 | 31.8× / 13.2× |
| 10,000 | 0.455 | 47.70 | 0.79 | 0.09 | 13.59 | 22.545 / 6.066 | **49.6× / 13.3×**（构建快 43.8×） |
| 50,000 | 2.001 | 41.96 | 2.89 | 0.30 | 16.24 | — | — |
| 200,000 | 7.741 | 40.59 | 9.88 | 1.09 | 19.96 | — | — |
| **1,000,000** | **25.689** | **26.94** | **43.50** | **5.61**（5 万商品） | **22.20** | — | 线性扩展至 10M+（约 260 MiB） |

### 4.2 套件 B · 超长用户历史 `rec_agent × Sink-KIVI` 服务（`S = 256 → 2048`，`Beam = 12`，`16L × B = 32`）

`RecTransformerKVCache` 将 `Sink-KIVI` 三段式结构精准映射到推荐 Prompt：序列头部 `<BOS>`/用户画像锚点（`num_sink_tokens=4`）与当前活跃会话及 `<THINK>...</THINK><REC>` 计划（`recent_window=32`）保持 FP16，中段超长历史采用真实 `uint8` 位打包（`G = 32`，Key 逐通道 + Value 逐 Token），配合单次 Prefill 前缀共享约束束搜索：

| `S = 2048`（约 408 历史商品）服务方案 | 解码中位 / P95 (ms) | 相对无缓存加速 | 16L×B=32 KV (MiB) | KV 压缩（有效比特） | Logit 余弦 ↑ | 相对 L2 ↓ | Top-10 重合 ↑ | 合法 / 合规 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Uncached Recompute (FP16)` | 125.00 / 190.84 | 1.00× | 511.75 | 1.00× (16.00) | — | — | — | 100% / 100% |
| `FP16 Prefix KV + CSR Trie` | 18.33 / 25.44 | 6.82× | 511.75 | 1.00× (16.00) | 1.00000 | 0.00000 | 100.0% | 100% / 100% |
| `Naive Per-Token 4-bit + CSR` | — | — | 159.92 | 3.20× (5.00) | 0.99999 | 0.00282 | 98.33% | 100% / 100% |
| **`Sink-KIVI 4-bit + CSR (Ours)`** | **21.18 / 26.83** | **5.90×** | **166.18** | **3.08× (5.20)** | **1.00000** | **0.00097** | **98.33%** | **100% / 100%** |
| `Naive Per-Token 2-bit + CSR` | — | — | 95.95 | 5.33× (3.00) | 0.99719 | 0.05607 | 92.50% | 100% / 100% |
| **`Sink-KIVI 2-bit + CSR (Ours)`** | **21.67 / 27.37** | **5.77×** | **103.32** | **4.95× (3.23)** | **0.99996** | **0.00839** | **95.83%** | **100% / 100%** |

> **保真度发现**：4-bit 下 `Sink-KIVI` 相对朴素逐 Token 量化将 Logit 相对 L2 误差压降 **2.9×**（`0.00097` vs. `0.00282`）；2-bit 下误差更是压降 **6.7×**（`0.00839` vs. `0.05607`），Top-10 束搜索重合度拉升 **`+3.3 pp`**（`95.83%` vs. `92.50%`），同时将并发服务 KV 显存压缩 **4.95×**（`511.8 → 103.3 MiB`）。

### 4.3 套件 C · ETEGRec 端到端联合对齐 vs. 解耦 SFT（同算力 120 推荐步消融）

借鉴 SIGIR 2025 ETEGRec（`arXiv:2409.05546`），`JointAlignmentLoss` 通过序列-语义对称 KL（$\mathcal{L}_{\text{SIA}}$）与偏好-语义 InfoNCE（$\mathcal{L}_{\text{PSA}}$）以及码本均衡/死码复活协同优化 `RQVAE` 与 `GenerativeRecTransformer`。在严格同算力 120 推荐更新步下（`512` 商品、`1,200` 训练 / `180` 测试会话、`5` 轮交替）：

| 训练与服务配置 | NDCG@10 ↑ | Recall@10 ↑ | 冷启动 R@10 ↑ | 合法 SID / 合规 | 码本利用率 | SID 漂移率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Decoupled (Frozen RQ-VAE)` | 0.3451 | 0.2792 | 0.1829 | 1.0000 / 1.0000 | 87.5% | 0.0% |
| `ETEGRec Alternating`（交替更新） | 0.3489 | 0.2870 | 0.1463 | 1.0000 / 1.0000 | 77.1% | 61.1% |
| `ETEGRec Joint`（同步直连） | 0.3173 | 0.2532 | 0.1162 | 1.0000 / 1.0000 | 81.3% | 92.6% |
| **`ETEGRec Alternating + Sink-KIVI 4-bit`** | **0.3497** | **0.2875** | **0.1481** | **1.0000 / 1.0000** | **77.1%** | **61.1%** |

> **诚实工程洞察**：① **交替优化显著优于同步直连联合训练**（NDCG@10 `0.3489` vs. `0.3173`）：同步更新导致 SID 漂移率高达 `92.6%`（交替为 `61.1%`），迫使策略模型追逐剧烈漂移的词表目标；② **暖/冷启动权衡**：交替对齐提升整体 NDCG@10（`+0.38 pts`）与 Recall@10（`+0.78 pts`），但码本向暖启动行为簇倾斜使冷启动 R@10 略降（`0.1829 → 0.1463`），印证在线链路仍需保留 `cold_start_semantic_bridge` 与内容锚定正则；③ **量化服务零损落地**：将 ETEGRec 权重接入 `Sink-KIVI 4-bit` + `CompressedSemanticIDTrie` 实测 NDCG@10 达 **`0.3497`**，合法率与合规率保持 **100%**。

---

## 5. 生产级延迟预算表（P99 ≤ 80 ms SLA）

下表将面向千万级 SKU 与 1B–3B 参数量生成式策略模型的**生产级 P99 ≤ 80 ms 延迟预算**与本地 `benchmarks/results/rec_agent_local.json` 实测分阶段延迟对照列出：

| 在线服务阶段 | 生产目标预算（P50 / P99） | 本地实测参考（Median / P95） | 生产环境核心优化手段 |
| :--- | :---: | :---: | :--- |
| **1. 会话记忆读取**（`UserPreferenceMemory`） | 2 ms / 4 ms | 0.059 ms / 0.069 ms | Redis/Dragonfly 热内存用户状态环 + 增量衰减偏好向量缓存。 |
| **2. 意图规划 `<THINK>`**（`IntentPlanner`） | 4 ms / 8 ms | 0.014 ms / 0.017 ms | 轻量蒸馏规划器或将 4–8 个控制 Token 融合进单次 Prefill。 |
| **3. 实时工具过滤与冷启动桥接**（`CatalogToolRegistry`） | 3 ms / 6 ms | 4.621 ms / 6.237 ms | 并行 Roaring Bitmap 位图交集（库存 $\cap$ 预算 $\cap$ 地域）+ 预构建 RQ-VAE 前缀表。 |
| **4. KV 缓存前缀树约束束解码**（`SemanticIDTrie` + 策略） | 18 ms / 35 ms | 7.932 ms / 11.401 ms | 单次 Prefill + 仅 4 步 KV-Cache 增量解码（$L=4$）+ GPU 常驻 CSR Trie 掩码算子。 |
| **5. 审计与条件自反思**（`max_reflections=1`） | 2 ms（通过）/ 25 ms（触发反思） | 6.559 ms / 15.026 ms | 零拷贝审计（通过时 <1 ms）；仅在检出类目坍塌/冷启动不足时触发至多 1 次补解码。 |
| **端到端总延迟** | **~29 ms P50 / ≤ 78 ms P99** | **20.24 ms Median / 31.12 ms P95** | 硬超时熔断（55 ms 超时自动跳过反思，严格守护 P99 SLA）。 |

---

## 6. 深度工业落地工程手册

### 6.1 解决 RQ-VAE 码本坍塌与实时冷启动新商品入库

**典型故障模式**：朴素 VQ-VAE/RQ-VAE 在深层残差层级（$l \ge 1$）极易发生码本坍塌，超过 70% 的码字长期零命中，导致单桶冲突激增（`max_bucket_size > 100`）、粗到细语义层次失效。

**工业级治理方案**：
1. **逐层残差 K-Means++ 热启动**：训练前在编码器隐空间 $z_e$ 上对第 0 层运行 K-Means++ 与 Lloyd 精炼，再扣除量化分量 $r^{(1)} = z_e - \hat{z}_q^{(0)}$ 后顺序初始化第 $1 \dots L-1$ 层，从第 0 步即保证高覆盖率。
2. **EMA 平滑更新 + 高误差死码复活**：滑动统计每个码字的命中频次 `usage_count`，每隔 $E_{\text{rev}}$ 个 epoch 将低于阈值 $\tau$ 的休眠码字重设为当前重构残差误差最大的样本向量（叠加微幅各向同性扰动 `1e-2 * std`），并重置其 EMA 计数。本仓库实测通过 27 次死码复活实现三层 100.0% 码本利用率。
3. **零重训冷启动实时入库链路**：
   - 新商品上架时提取多模态内容向量 $e_{\text{new}}$（标题、主图与结构化属性），经冻结的 `RQVAE.encode_codes` 投影得到 `(c0, c1, c2)`，通过 `SemanticIDIndex.register_new_item` 分配首个空闲消歧后缀 `d`。
   - 原子写入在线 `SemanticIDTrie`（`trie.insert_item`）并更新冷启动前缀索引 `prefix_to_items[(c0, c1)]`。
   - `cold_start_semantic_bridge` 通过 RQ-VAE 连续隐空间相似度与共享 `(c0, c1)` 前缀进行检索，使新商品在**上架 100 ms 内**即可参与推荐，无需等待模型重训。
4. **码本版本化与双影平滑切换**：在模型权重与在线前缀树服务中强制绑定 `codebook_version`；每周/双周执行离线重编码时采用双影索引（`v_curr` + `v_next`）灰度切换，杜绝词表偏移。

---

### 6.2 将前缀树约束解码扩展至千万级（10M+）SKU

`v0.4.0` 已在 `rec_agent/compressed_trie.py` 中将该蓝图落地为可验证代码（`CompressedSemanticIDTrie` + `CatalogBitset`）：

1. **压缩 CSR + 顶层稠密查表（已实测 100 万 SID）**：
   - 将第 0/1 层转移存入紧凑稠密表，深层以向量化 `np.lexsort` 构建连续 CSR 数组（`row_ptr`、`edge_token`、`child_node`）。
   - **100 万唯一 4 层 SID 实测仅占 `25.69 MiB`（`26.94 B/item`）**，构建耗时 `43.5 ms`；线性外推 1,000 万 SKU 仅约 **`250–270 MiB`**，可全量常驻单卡推理显存/内存。
2. **DFS 先序区间索引 + 3 级分层 `uint64` 位图（无缝衔接 Roaring Bitmap）**：
   - 按 DFS 先序重编叶子 ID，使任意子树 $u$ 映射为连续区间 `[lo_u, hi_u)`。
   - `CatalogBitset` 维护 3 级 `uint64` 摘要（叶子 → 64 叶子摘要 → 4,096 叶子超级摘要），$O(1)$ 位运算完成 `any_in_range(lo_u, hi_u)` 且零位图拷贝；**5 万商品实时缺货切换仅耗时 `5.61 ms`**（免重建 Trie）。超千万级规模可直接将同一区间接口替换至 Roaring Bitmap。
3. **粗前缀分片路由**：仅当单业务目录突破 1 亿 SKU 时，再按顶层粗码 `c0` 横向分片；5,000 万以内 SKU 采用全量副本 + DFS 区间位图即可实现零网络跳数的单卡解码。

---

### 6.3 防范 GRPO 奖励作弊（Reward Hacking）与强化学习稳定性治理

将 RL 引入生成式推荐若缺乏护栏，极易出现策略坍塌或指标刷分：

1. **流行度坍塌与重复刷分治理**：
   - *症状*：策略把 95% 概率集中在 1–2 个高合规低价热品上，虽然单条轨迹奖励很高，但 Recall@10 与多样性崩盘。
   - *方案*：在 `compute_rec_trajectory_rewards` 中显式引入**组内重复惩罚**（`duplicate_in_group_penalty = -0.25`）与首次唯一覆盖奖励（`diversity_unique_bonus = +0.15`），并将 `policy_entropy` 设为训练早停底线监控项。
2. **无偏非负 Schulman-$k_3$ KL 锚定**：
   - 直接复用 `antares_lab.decision.GRPOOptimizer` 内置的 $k_3$ 无偏非负 KL 估计量：
     $$\hat{D}_{\text{KL}}^{(k_3)}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1 \ge 0$$
   - 结合余弦学习率衰减与自适应 KL 退火（当批 KL 超过目标上限如 `2.0–2.5` 时自动上调 $\beta$），确保策略在不遗忘预训练语义结构的前提下向高合规、冷启动友好的分布迁移。
3. **DAPO 非对称 Clip-Higher（`clip_eps_low=0.20, clip_eps_high=0.28`）**：
   - 传统对称裁剪（`0.20/0.20`）会抑制低概率探索 Token（尤其是 SFT 初始概率低至 $10^{-4}$ 的冷启动新品 SID）的概率增长。放宽上界 `clip_eps_high` 可加速正优势探索项抬升，同时保持紧缩下界防止策略雪崩。
4. **可验证奖励优先（Verifier-First）**：
   - 所有奖励项严格来源于确定性程序验证器（真实交互标签、实时库存/预算/负反馈规则、目录合法性与语义层级结构），而非易被钻空子的神经网络奖励模型，从根源阻断 Goodhart 过拟合。

---

### 6.4 与 Track 1（`Sink-KIVI` KV 量化）联动：超长用户行为序列服务

在真实内容/电商平台上，活跃用户往往积累了 **$10^4$ 至 $10^5$ 条终身历史行为**（按每商品 4 个 SID Token 计，上下文高达 $40\text{K}$–$400\text{K}$ Tokens）。`v0.4.0` 已在 `rec_agent/kv_serving.py` 中端到端打通该协同链路（`RecTransformerKVCache` + `kv_cached_constrained_beam_search`）：

- **Attention Sink + 近期活跃窗口高精度保留**：序列头部 `<BOS>`/用户静态锚点（`num_sink_tokens=4`）与当前活跃会话及 `<THINK>...</THINK><REC>` 规划（`recent_window=32..128`）严格保留在 FP16/BF16。
- **中段历史行为非对称低比特量化（`Sink-KIVI`）**：中段长期历史采用 Key 逐通道 + Value 逐 Token 的真实 `uint8` 位打包 INT4/INT2 量化：
  - **本地实测收益（`S = 2048`，16L×B=32 口径）**：`Sink-KIVI 4-bit + CSR` 实现 **`5.90×` 解码加速**（`125.0 → 21.2 ms`）与 **`3.08×` KV 显存压缩**（`511.8 → 166.2 MiB`），Logit 余弦 `1.0000` / Rel L2 `0.00097` / Top-10 重合 `98.3%`；`Sink-KIVI 2-bit + CSR` 实现 **`4.95×` KV 压缩**（`103.3 MiB`）且误差较朴素 2-bit 降 **6.7×**。
  - **分级前缀 KV 缓存与 GPU 扩展**：按 `user_id` 持久化量化历史 KV 页，单次请求仅增量 Prefill 最新点击 + `<THINK>` 规划 + 4 步约束解码。500 万商品 CSR Trie 与 `S = 4096` 24 层 GPU 压测配置见 `configs/rec_agent_scale_cuda.yaml` 与 `benchmarks/cloud_gpu/run_rec_agent_scale_h100.sh`。

---

### 6.5 在线 A/B 评测与生产安全护栏

任何 `rec_agent` 新模型从离线回放推向全量线上流量前，必须通过以下实验与熔断护栏：

1. **分流实验设计**：
   - 严格采用**用户级随机分桶（User-Level A/B）**而非请求级分流（请求级分流会污染 `UserPreferenceMemory` 状态并破坏多轮反思归因）；全量放量前执行 1% 流量影子验证（Shadow Mode），核验延迟与约束零违规。
2. **北极星指标与不可妥协硬护栏**：
   - *北极星业务指标*：次日/7 日留存率、转化加权 GMV / 有效消费时长、冷启动新品 7 日成长期毕业率（获得健康曝光的新品占比）。
   - *自动灰度回滚硬护栏*：
     - **硬约束违规率（缺货 / 超预算 / 已点踩 / 屏蔽类目）**：必须严格保持 **`0.00%`**；一旦监测到非零违规立即切回静态过滤前缀树降级链路。
     - **合法 SID 率**：必须保持 **`100.0%`**。
     - **P99 延迟 SLA**：端到端 P99 必须 $\le 80\text{ ms}$；若连续 3 分钟超过 70 ms，自动触发负载降级开关关闭条件自反思（`max_reflections=0`）。
     - **类目集中度护栏**：若推荐列表归一化类目熵较对照组下降超过 `10%` 或单类目占比超过 `60%`，自动暂停放量并复核 `IntentPlanner` 类目上限配置。
     - **冷启动曝光配额护栏**：将冷启动槽位占比锁定在业务容忍区间（如 10%–25%），在保障短期点击率的同时持续输送目录新鲜度。
