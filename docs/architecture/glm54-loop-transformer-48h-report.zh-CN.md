# GLM-5.4 Loop Transformer 48 小时深度实证复盘（门控循环深度 × 跨循环混合 KV × 循环自投机）

> **Antares Lab · 48h 重磅开源权重快速实证包** · 日期：`2026-12-25` · 评测对象：[`zai-org/GLM-5.4`](https://huggingface.co/zai-org/GLM-5.4)（`2026-12-23` 正式开源）
>
> **可复现代码与脚本**：[`loop_transformer.py`](../../src/antares_lab/generative/speculative/loop_transformer.py) · [`loop_benchmark.py`](../../src/antares_lab/generative/speculative/loop_benchmark.py) · [`glm54_loop_local.json`](../../benchmarks/results/glm54_loop_local.json) · [`run_glm54_loop_h100.sh`](../../benchmarks/cloud_gpu/run_glm54_loop_h100.sh) · [English Full Packet](./glm54-loop-transformer-48h-report.md)

![GLM-5.4 Loop Transformer 48h Empirical Analysis](../glm54_loop_transformer_analysis.png)

---

## 核心结论速览

在 Z.ai 于 `2026-12-23` 开源 **`zai-org/GLM-5.4`**（~754B 总参 / ~40–42B 激活 MoE，1M 上下文 / 128K 输出，首创 **Loop Transformer**：`26 开篇层 + 28×2 中段循环核 + 24 收尾层 = 78 物理层 → 106 有效层`）后 48 小时内，我们在 Antares Lab 中完成了净室 PyTorch 实现与四维实证对比，得出 4 条可直接落地的工程结论：

1. **渐进式逐 Token 门控有效抑制多轮循环激活范数膨胀**：跨 $R=1\dots 4$ 轮循环，朴素无门控循环导致隐藏态范数膨胀 **`3.03×–3.20×`**（压力态达 `271.4`）；引入 GLM-5.4 式逐 Token 渐进门控后，增长被压制至 **`1.69×–2.31×`**（绝对范数降至 `74.9`，压降 **`3.62×`**）。
2. **跨循环混合滑窗 KV 几乎彻底消除 1M 上下文的循环显存税**：若为第 2 轮循环独立存储完整 KV，GLM-5.4 的 1M 上下文 MLA 潜空间 KV 将额外膨胀 **`+35.9%`**（`87.8 → 119.2 GiB`）；采用「远距复用第 1 轮全局 KV + 局部保留定长滑窗 $W$ 鲜活第 2 轮 KV」后，1M 上下文额外 KV 税骤降至 **`+0.14%`**（较独立 106L 省 **`-26.3%`** 总 KV），且实测 KL 散度随 $W$ 单调收敛（`W=0` `8.87×10⁻⁴` → `W=128` `1.36×10⁻⁴`，Top-1 匹配 **`100.0%`**）。
3. **揭露「直接用 1-Loop 78L 给 2-Loop 106L 打草稿」的结构性陷阱**：虽然不做任何蒸馏时，完整 1-Loop（`78/106` 比例）就具备 **`80.6%`** 零样本接受率，但因为 24 个收尾层既要在串行草稿阶段跑、又要在并行校验阶段重跑，323M 级真实墙钟实测峰值仅 **`0.97×`**（`52.8 vs 54.6 tok/s`，几乎零收益）。
4. **破局方案 —— 第 1 轮循环后直接早退打草稿（Post-Loop-1 Exit）**：同时跳过第 2 轮循环与收尾层（`54/106 = 50.9%` 草稿开销），校验阶段复用开篇层与第 1 轮循环的完整 KV 及隐藏态、一次性并行跑完「第 2 轮 + 收尾层」；经轻量自蒸馏对齐后，接受率由 `25.0% → 100.0%`，实测端到端墙钟提速 **`1.48×`**（`80.5 vs 54.6 tok/s`，顺序层步省 **`1.60×`**），**0 额外草稿权重**且通过无损拒绝采样保证 **100% 贪心位级一致**。

---

## 关键实测汇总

| 实验维度 | 基线 / 对照 | 核心方案 | 关键实测指标 |
| :--- | :--- | :--- | :--- |
| **Suite A · 多轮循环稳定性** | 朴素无门控循环（$R=4$ 压力态） | 逐 Token 渐进门控循环 | 范数增长 `3.20× → 2.31×`，绝对范数 `271.4 → 74.9`（**-3.62×**） |
| **Suite B · 跨循环混合 KV** | 独立双份 KV（`+38.5%` / GLM-5.4 1M `+35.9%`） | Hybrid Window（实测 `W=8..128` / 1M `W=4096`） | 实测省 KV `13.9%–26.9%`、KL 降 `6.5×`（`100%` Top-1）；1M 额外 KV 压至 **`+0.14%`**（省 **`-26.3%`**） |
| **Suite C1 · 自蒸馏对齐** | 零样本 Post-Loop-1 Exit（`25.0%` 接受率） | 轻量联合自蒸馏 Post-Loop-1 Exit | 接受率 `25.0% → 100.0%`，顺序层步提速 **`1.60×`**（对比 1-Loop Full 上限 `1.23×`） |
| **Suite C2 · 323M 真实墙钟** | Vanilla 2-Loop（`54.6 tok/s`） | Post-Loop-1 Exit（$K=8$，无损校验） | **`80.5 tok/s`（`1.48×` 墙钟提速）**，1-Loop Full 峰值仅 `0.97×`，全网格 **100% 贪心一致** |

---

## 云端 GPU 复现与合规提示（零自动扣费）

- **1× H100 80GB 缩放深层复现（预估 `$0.50–$1.20/次`）**：运行 `bash benchmarks/cloud_gpu/run_glm54_loop_h100.sh`（严格 `39 → 53L` 等比例 `D=3072` FP16 压测）。
- **8× H100/H200 官方权重实测模板（预估 `$8–$14/次`，可选开启）**：`bash benchmarks/cloud_gpu/run_glm54_loop_h100.sh --vllm-glm54-probe` 输出并校验 `vllm serve zai-org/GLM-5.4` FP8 探测命令。
- **协议边界提醒**：`zai-org/GLM-5.4` 采用自定义商业协议（含面向超大规模 MaaS 的 `>$1B` 营收条款），不同于 MIT（DeepSeek-V4 Flash）或 Apache 2.0（Qwen4-35B-A3B），商业托管前须核对条款。
