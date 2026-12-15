"""End-to-end 5-system ablation benchmark and 300-DPI chart renderer for ``rec_agent``."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from antares_lab.core.device import (
    collect_device_info,
    resolve_device,
    synchronize_device,
)
from antares_lab.core.seed import seed_everything
from antares_lab.rec_agent.agent import GenerativeRecAgent
from antares_lab.rec_agent.datasets import (
    RecDatasetSplit,
    StructuredBenchmarkConfig,
    StructuredRecBenchmark,
    UserSession,
)
from antares_lab.rec_agent.model import (
    RecModelConfig,
    build_default_think_tokens,
    build_session_prompt,
)
from antares_lab.rec_agent.rewards import (
    RecRewardConfig,
    SystemEvalMetrics,
    evaluate_predictions,
)
from antares_lab.rec_agent.rq_vae import RQVAEConfig, SemanticIDIndex
from antares_lab.rec_agent.trainer import (
    GRPOTrainConfig,
    RQVAETrainConfig,
    SFTTrainConfig,
    train_grpo,
    train_rq_vae,
    train_sft,
)
from antares_lab.rec_agent.trie import (
    DecodedCandidate,
    SemanticIDTrie,
    constrained_beam_search,
    unconstrained_beam_search,
)

SYSTEM_ORDER: tuple[str, ...] = (
    "popularity_covis",
    "sft_unconstrained",
    "sft_trie",
    "sft_trie_grpo",
    "rec_agent_full",
)

SYSTEM_DISPLAY: dict[str, str] = {
    "popularity_covis": "Popularity + Co-Vis",
    "sft_unconstrained": "SFT (Unconstrained)",
    "sft_trie": "SFT + Prefix-Trie",
    "sft_trie_grpo": "SFT + Trie + GRPO",
    "rec_agent_full": "Rec-Agent (Full)",
}

SYSTEM_COLORS: dict[str, str] = {
    "popularity_covis": "#64748B",
    "sft_unconstrained": "#EA580C",
    "sft_trie": "#7C3AED",
    "sft_trie_grpo": "#0D9488",
    "rec_agent_full": "#2563EB",
}


class PopularityCoVisBaseline:
    """Classical non-generative popularity + item-to-item co-visitation recommender."""

    def __init__(self, num_items: int) -> None:
        self.num_items = num_items
        self.item_pop = np.zeros(num_items, dtype=np.float32)
        self.covis: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        self.warm_ranked: list[int] = []

    def fit(self, train_sessions: Sequence[UserSession]) -> None:
        """Fit global popularity and symmetric bag-of-history co-visitation on train sessions."""
        for session in train_sessions:
            seq = [*session.history_item_ids, session.sft_target_item_id]
            for iid in seq:
                self.item_pop[iid] += 1.0
            for i_pos, item_a in enumerate(seq):
                for j_pos, item_b in enumerate(seq):
                    if i_pos != j_pos and item_a != item_b:
                        self.covis[item_a][item_b] += 1.0

        max_pop = float(self.item_pop.max()) if self.num_items > 0 else 1.0
        if max_pop > 0:
            self.item_pop /= max_pop
        self.warm_ranked = [
            int(i) for i in np.argsort(-self.item_pop).tolist() if self.item_pop[i] > 0.0
        ]

    def recommend(
        self,
        session: UserSession,
        sid_index: SemanticIDIndex,
        trie: SemanticIDTrie,
        *,
        top_k: int = 10,
    ) -> list[DecodedCandidate]:
        """Rank warm items by symmetric co-visitation with history + global popularity prior."""
        scores: dict[int, float] = defaultdict(float)
        seen = set(session.history_item_ids)
        for hist_id in session.history_item_ids:
            for cand_id, w in self.covis.get(hist_id, {}).items():
                if cand_id not in seen:
                    scores[cand_id] += w

        max_covis = max(scores.values(), default=1.0)
        if max_covis > 0:
            for cand_id in list(scores.keys()):
                scores[cand_id] = (scores[cand_id] / max_covis) + 0.45 * float(
                    self.item_pop[cand_id]
                )

        ranked = [iid for iid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        if len(ranked) < top_k:
            ranked_set = set(ranked)
            for iid in self.warm_ranked:
                if iid not in seen and iid not in ranked_set:
                    ranked.append(iid)
                    ranked_set.add(iid)
                    if len(ranked) >= top_k:
                        break

        out: list[DecodedCandidate] = []
        for iid in ranked[:top_k]:
            toks = trie.tokens_for_item(iid)
            raw_sid = sid_index.item_to_sid[iid]
            out.append(
                DecodedCandidate(
                    item_id=iid,
                    sid_tokens=toks,
                    raw_sid=raw_sid,
                    score=float(scores.get(iid, float(self.item_pop[iid]))),
                    token_log_probs=(),
                    is_valid=True,
                )
            )
        return out


@dataclass(frozen=True)
class RecAgentBenchmarkReport:
    """Complete serializable report returned by ``run_rec_agent_benchmark``."""

    suite_name: str
    hardware: dict[str, Any]
    config: dict[str, Any]
    timings_sec: dict[str, float]
    rq_vae_diagnostics: dict[str, Any]
    sft_summary: dict[str, Any]
    grpo_history: list[dict[str, Any]]
    ablation_results: list[dict[str, Any]]
    agent_latency_breakdown: dict[str, dict[str, float]]
    agent_diagnostics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "hardware": self.hardware,
            "config": self.config,
            "timings_sec": self.timings_sec,
            "rq_vae_diagnostics": self.rq_vae_diagnostics,
            "sft_summary": self.sft_summary,
            "grpo_history": self.grpo_history,
            "ablation_results": self.ablation_results,
            "agent_latency_breakdown": self.agent_latency_breakdown,
            "agent_diagnostics": self.agent_diagnostics,
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    def to_markdown_table(self) -> str:
        header = (
            "| System | NDCG@10 | Recall@10 | Valid-SID | Compliance | "
            "Cold-Start R@10 | Diversity | Latency (ms) |\n"
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        rows = [header]
        for rec in self.ablation_results:
            name = SYSTEM_DISPLAY.get(rec["system_name"], rec["system_name"])
            if rec["system_name"] == "rec_agent_full":
                name = f"**{name}**"
            rows.append(
                f"| {name} | {rec['ndcg_at_k']:.4f} | {rec['recall_at_k']:.4f} | "
                f"{rec['valid_sid_rate']:.4f} | {rec['constraint_compliance']:.4f} | "
                f"{rec['cold_start_recall_at_k']:.4f} | {rec['category_diversity']:.4f} | "
                f"{rec['mean_latency_ms']:.2f} |"
            )
        return "\n".join(rows)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML benchmark configuration dictionary."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {path}, got {type(data).__name__}.")
    return data


def _setup_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def render_rec_agent_ablation_chart(
    report: RecAgentBenchmarkReport,
    output_path: str | Path,
) -> Path:
    """Render publication-grade 300-DPI 2-panel GRPO learning curve + 5-system ablation chart."""
    _setup_matplotlib_style()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_grpo, ax_bars) = plt.subplots(
        1,
        2,
        figsize=(16.2, 6.1),
        dpi=300,
        gridspec_kw={"width_ratios": [1.02, 1.38], "wspace": 0.23},
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ── Panel A: GRPO RL Post-Training Curve ────────────────────────────────────
    ax_grpo.set_facecolor("#F8FAFC")
    hist = report.grpo_history
    steps = [int(h["step"]) for h in hist]
    rewards = np.array([float(h["mean_reward"]) for h in hist], dtype=np.float64)

    # Smooth EMA reward curve for readability alongside transparent raw trajectory markers
    ema_rewards = np.zeros_like(rewards)
    alpha = 0.28
    for i, r_val in enumerate(rewards):
        ema_rewards[i] = r_val if i == 0 else alpha * r_val + (1.0 - alpha) * ema_rewards[i - 1]

    val_steps = [int(h["step"]) for h in hist if h.get("val_ndcg_at_10") is not None]
    val_ndcgs = [float(h["val_ndcg_at_10"]) for h in hist if h.get("val_ndcg_at_10") is not None]
    kls = [float(h["kl_divergence"]) for h in hist]

    l_raw = ax_grpo.plot(
        steps,
        rewards,
        color="#93C5FD",
        linewidth=1.1,
        alpha=0.55,
        marker="o",
        markersize=2.8,
        label="Batch Reward (raw)",
        zorder=2,
    )
    l_ema = ax_grpo.plot(
        steps,
        ema_rewards,
        color="#2563EB",
        linewidth=2.5,
        label="Mean Reward (EMA)",
        zorder=4,
    )
    ax_grpo.fill_between(
        steps, ema_rewards, float(rewards.min()) - 0.12, color="#DBEAFE", alpha=0.25
    )

    r_min = float(min(rewards.min(), ema_rewards.min()))
    r_max = float(max(rewards.max(), ema_rewards.max()))
    r_span = max(0.35, r_max - r_min)
    ax_grpo.set_ylim(r_min - 0.18 * r_span, r_max + 0.36 * r_span)
    ax_grpo.set_xlim(-0.8, max(steps) + 0.8 if steps else 1.0)
    ax_grpo.set_xlabel("GRPO Optimization Step")
    ax_grpo.set_ylabel("Mean Verifiable Trajectory Reward ↑", color="#1E40AF")
    ax_grpo.tick_params(axis="y", labelcolor="#1E40AF")
    ax_grpo.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_grpo.spines["top"].set_visible(False)

    ax_ndcg = ax_grpo.twinx()
    l_ndcg = ax_ndcg.plot(
        val_steps,
        val_ndcgs,
        color="#0D9488",
        linewidth=2.3,
        linestyle="--",
        marker="D",
        markersize=5.2,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.7,
        label="Val NDCG@10 ↑",
        zorder=5,
    )
    if val_ndcgs:
        n_min, n_max = min(val_ndcgs), max(val_ndcgs)
        n_span = max(0.08, n_max - n_min)
        ax_ndcg.set_ylim(max(0.0, n_min - 0.30 * n_span), min(1.0, n_max + 0.42 * n_span))
    ax_ndcg.set_ylabel("Validation NDCG@10 (Trie Beam) ↑", color="#0F766E")
    ax_ndcg.tick_params(axis="y", labelcolor="#0F766E")
    ax_ndcg.spines["top"].set_visible(False)
    ax_ndcg.spines["right"].set_color("#99F6E4")

    # Summary badge anchored cleanly at lower-right where rising curves leave open room
    r0, r_end = float(ema_rewards[0]), float(ema_rewards[-1])
    n0 = val_ndcgs[0] if val_ndcgs else 0.0
    n_end = val_ndcgs[-1] if val_ndcgs else 0.0
    final_kl = kls[-1] if kls else 0.0
    badge_text = (
        f"Reward (EMA): {r0:.2f} → {r_end:.2f} ({r_end - r0:+.2f})\n"
        f"Val NDCG@10: {n0:.3f} → {n_end:.3f} ({n_end - n0:+.3f})\n"
        f"Schulman-k3 KL: {final_kl:.4f}"
    )
    ax_grpo.text(
        0.97,
        0.04,
        badge_text,
        transform=ax_grpo.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.1,
        color="#0F172A",
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "#FFFFFF",
            "edgecolor": "#94A3B8",
            "alpha": 0.95,
            "lw": 0.9,
        },
        zorder=8,
    )

    lines = l_ema + l_raw + l_ndcg
    labels = [ln.get_label() for ln in lines]
    ax_grpo.legend(
        lines,
        labels,
        loc="upper left",
        fontsize=8.1,
        framealpha=0.96,
        ncol=1,
    )
    ax_grpo.set_title("A. GRPO RL Post-Training Curve (Verifiable Multi-Objective Rewards)", pad=10)

    # ── Panel B: 5-System End-to-End Ablation Comparison ────────────────────────
    ax_bars.set_facecolor("#F8FAFC")
    by_name = {rec["system_name"]: rec for rec in report.ablation_results}
    present_systems = [s for s in SYSTEM_ORDER if s in by_name]

    metric_specs = [
        ("ndcg_at_k", "NDCG@10"),
        ("valid_sid_rate", "Valid-SID\nRate"),
        ("constraint_compliance", "Constraint\nCompliance"),
        ("cold_start_recall_at_k", "Cold-Start\nRecall@10"),
        ("category_diversity", "Category\nDiversity"),
    ]
    x_pos = np.arange(len(metric_specs), dtype=np.float64) * 1.08
    n_sys = max(1, len(present_systems))
    bar_w = 0.145
    bar_stride = 0.170
    offsets = np.linspace(-0.5 * (n_sys - 1) * bar_stride, 0.5 * (n_sys - 1) * bar_stride, n_sys)

    for idx, sys_key in enumerate(present_systems):
        rec = by_name[sys_key]
        vals = [float(rec[m_key]) for m_key, _ in metric_specs]
        is_flagship = sys_key == "rec_agent_full"
        bars = ax_bars.bar(
            x_pos + offsets[idx],
            vals,
            width=bar_w,
            label=SYSTEM_DISPLAY[sys_key],
            color=SYSTEM_COLORS[sys_key],
            edgecolor="#FFFFFF",
            linewidth=0.75,
            alpha=0.96 if is_flagship else 0.84,
            zorder=3,
        )
        for bar, val in zip(bars, vals, strict=True):
            txt = f"{val:.2f}"
            ax_bars.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.016,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold" if is_flagship else "normal",
                color="#1E3A8A" if is_flagship else "#334155",
            )

    ax_bars.set_xticks(x_pos)
    ax_bars.set_xticklabels([lbl for _, lbl in metric_specs], fontsize=9.0)
    ax_bars.set_ylim(0.0, 1.24)
    ax_bars.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_bars.set_ylabel("Score (Higher is Better ↑)")
    ax_bars.set_title("B. 5-System End-to-End Generative Recommendation Ablation", pad=10)
    ax_bars.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_bars.spines["top"].set_visible(False)
    ax_bars.spines["right"].set_visible(False)
    ax_bars.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        fontsize=8.0,
        ncol=3,
        framealpha=0.96,
        columnspacing=1.0,
    )

    hw = report.hardware
    cfg = report.config
    rq = report.rq_vae_diagnostics
    fig.suptitle(
        "Antares Lab · End-to-End Generative Recommendation Agent (RQ-VAE + Prefix-Trie + GRPO)",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=0.978,
    )
    footer = (
        f"Real Measured Benchmark · {hw.get('device_name')} · PyTorch {hw.get('torch_version')} · "
        f"RQ-VAE ({rq.get('num_levels')}×{rq.get('codebook_size')}, Util={rq.get('mean_codebook_utilization', 0.0) * 100:.1f}%) · "
        f"GRPO (G={cfg.get('grpo_group_size')}, Steps={cfg.get('grpo_steps')}) · "
        f"{cfg.get('num_test_sessions')} Test Sessions · Seed={cfg.get('seed')}"
    )
    fig.text(0.5, 0.015, footer, ha="center", va="bottom", fontsize=8.4, color="#475569")

    fig.subplots_adjust(left=0.055, right=0.98, top=0.835, bottom=0.145)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def run_rec_agent_benchmark(
    config: dict[str, Any],
    *,
    device_override: str | None = None,
    generate_plots: bool = True,
) -> RecAgentBenchmarkReport:
    """Execute the full 3-stage training + 5-system evaluation benchmark from a config dict."""
    t_total_start = time.perf_counter()
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    hw_cfg = config.get("hardware", {})
    pref = device_override if device_override is not None else str(hw_cfg.get("device", "auto"))
    device = resolve_device(pref)
    device_info = collect_device_info(device)

    # ── Dataset Generation ──────────────────────────────────────────────────────
    ds_cfg_raw = config.get("dataset", {})
    ds_cfg = StructuredBenchmarkConfig(
        num_items=int(ds_cfg_raw.get("num_items", 384)),
        num_categories=int(ds_cfg_raw.get("num_categories", 8)),
        subclusters_per_category=int(ds_cfg_raw.get("subclusters_per_category", 4)),
        embed_dim=int(ds_cfg_raw.get("embed_dim", 64)),
        cold_start_ratio=float(ds_cfg_raw.get("cold_start_ratio", 0.20)),
        out_of_stock_ratio=float(ds_cfg_raw.get("out_of_stock_ratio", 0.16)),
        num_train_sessions=int(ds_cfg_raw.get("num_train_sessions", 1200)),
        num_val_sessions=int(ds_cfg_raw.get("num_val_sessions", 160)),
        num_test_sessions=int(ds_cfg_raw.get("num_test_sessions", 220)),
        history_len=int(ds_cfg_raw.get("history_len", 6)),
        max_relevant_items=int(ds_cfg_raw.get("max_relevant_items", 12)),
        seed=seed,
    )
    dataset: RecDatasetSplit = StructuredRecBenchmark(ds_cfg).build()

    # ── Stage 1: RQ-VAE Semantic ID Tokenizer ───────────────────────────────────
    rq_raw = config.get("rq_vae", {})
    rq_cfg = RQVAEConfig(
        input_dim=dataset.embed_dim,
        hidden_dim=int(rq_raw.get("hidden_dim", 96)),
        embed_dim=int(rq_raw.get("embed_dim", 32)),
        num_levels=int(rq_raw.get("num_levels", 3)),
        codebook_size=int(rq_raw.get("codebook_size", 16)),
        commitment_weight=float(rq_raw.get("commitment_weight", 0.25)),
        ema_decay=float(rq_raw.get("ema_decay", 0.92)),
        use_ema=bool(rq_raw.get("use_ema", True)),
        dead_code_threshold=float(rq_raw.get("dead_code_threshold", 1.0)),
        kmeans_init=bool(rq_raw.get("kmeans_init", True)),
    )
    rq_train_cfg = RQVAETrainConfig(
        epochs=int(rq_raw.get("epochs", 120)),
        batch_size=int(rq_raw.get("batch_size", 128)),
        lr=float(rq_raw.get("lr", 3e-3)),
        revive_every=int(rq_raw.get("revive_every", 15)),
    )
    t0 = time.perf_counter()
    stage1 = train_rq_vae(
        dataset,
        rq_config=rq_cfg,
        train_config=rq_train_cfg,
        device=device,
        seed=seed,
    )
    synchronize_device(device)
    t_stage1 = time.perf_counter() - t0

    # ── Stage 2: Supervised Generative SFT ──────────────────────────────────────
    model_raw = config.get("model", {})
    sft_raw = config.get("sft", {})
    model_cfg = RecModelConfig(
        vocab_size=stage1.vocab.vocab_size,
        d_model=int(model_raw.get("d_model", 96)),
        n_heads=int(model_raw.get("n_heads", 4)),
        n_layers=int(model_raw.get("n_layers", 3)),
        ffn_mult=float(model_raw.get("ffn_mult", 2.5)),
        max_seq_len=int(model_raw.get("max_seq_len", 96)),
        dropout=float(model_raw.get("dropout", 0.05)),
    )
    sft_cfg = SFTTrainConfig(
        epochs=int(sft_raw.get("epochs", 14)),
        batch_size=int(sft_raw.get("batch_size", 64)),
        lr=float(sft_raw.get("lr", 2e-3)),
        weight_decay=float(sft_raw.get("weight_decay", 1e-2)),
        label_smoothing=float(sft_raw.get("label_smoothing", 0.05)),
    )
    t0 = time.perf_counter()
    sft_model, sft_history = train_sft(
        dataset,
        stage1.sid_index,
        stage1.vocab,
        model_config=model_cfg,
        train_config=sft_cfg,
        device=device,
        seed=seed,
    )
    synchronize_device(device)
    t_stage2 = time.perf_counter() - t0

    # ── Stage 3: GRPO RL Post-Training via antares_lab.decision.GRPOOptimizer ──
    grpo_raw = config.get("grpo", {})
    grpo_cfg = GRPOTrainConfig(
        num_steps=int(grpo_raw.get("num_steps", 40)),
        batch_size=int(grpo_raw.get("batch_size", 24)),
        group_size=int(grpo_raw.get("group_size", 8)),
        ppo_epochs=int(grpo_raw.get("ppo_epochs", 2)),
        lr=float(grpo_raw.get("lr", 6e-4)),
        rollout_temperature=float(grpo_raw.get("rollout_temperature", 1.15)),
        clip_eps_low=float(grpo_raw.get("clip_eps_low", 0.2)),
        clip_eps_high=float(grpo_raw.get("clip_eps_high", 0.28)),
        kl_coef=float(grpo_raw.get("kl_coef", 0.03)),
        eval_every=int(grpo_raw.get("eval_every", 4)),
        val_eval_sessions=int(grpo_raw.get("val_eval_sessions", 64)),
        val_beam_size=int(grpo_raw.get("val_beam_size", 10)),
    )
    reward_raw = config.get("rewards", {})
    reward_cfg = RecRewardConfig(
        exact_hit_reward=float(reward_raw.get("exact_hit_reward", 1.65)),
        same_subcluster_reward=float(reward_raw.get("same_subcluster_reward", 0.55)),
        same_category_reward=float(reward_raw.get("same_category_reward", 0.20)),
        valid_sid_bonus=float(reward_raw.get("valid_sid_bonus", 0.20)),
        invalid_sid_penalty=float(reward_raw.get("invalid_sid_penalty", -1.00)),
        constraint_pass_bonus=float(reward_raw.get("constraint_pass_bonus", 0.55)),
        constraint_violation_penalty=float(reward_raw.get("constraint_violation_penalty", -0.80)),
        cold_start_hit_bonus=float(reward_raw.get("cold_start_hit_bonus", 0.60)),
        diversity_unique_bonus=float(reward_raw.get("diversity_unique_bonus", 0.15)),
        duplicate_in_group_penalty=float(reward_raw.get("duplicate_in_group_penalty", -0.25)),
    )
    t0 = time.perf_counter()
    grpo_model, grpo_logs = train_grpo(
        sft_model,
        dataset,
        stage1.sid_index,
        stage1.trie,
        stage1.vocab,
        train_config=grpo_cfg,
        reward_config=reward_cfg,
        device=device,
        seed=seed,
    )
    synchronize_device(device)
    t_stage3 = time.perf_counter() - t0

    # ── Evaluate All 5 Ablation Systems on Identical Test Sessions ──────────────
    eval_raw = config.get("evaluation", {})
    top_k = int(eval_raw.get("top_k", 10))
    beam_size = int(eval_raw.get("beam_size", 14))
    test_sessions = dataset.test_sessions

    t_eval_start = time.perf_counter()

    # 1. Popularity + Co-Visitation baseline
    pop_baseline = PopularityCoVisBaseline(dataset.num_items)
    pop_baseline.fit(dataset.train_sessions)
    pop_cands: list[list[DecodedCandidate]] = []
    pop_lats: list[float] = []
    for session in test_sessions:
        ts0 = time.perf_counter()
        pop_cands.append(
            pop_baseline.recommend(session, stage1.sid_index, stage1.trie, top_k=top_k)
        )
        pop_lats.append((time.perf_counter() - ts0) * 1000.0)

    # Pre-build baseline prompts for Systems 2, 3, 4
    base_prompts = [
        build_session_prompt(
            s.history_item_ids,
            stage1.sid_index,
            stage1.vocab,
            think_tokens=build_default_think_tokens(
                s, stage1.vocab, include_secondary=False, strict_constraints=False
            ),
        )
        for s in test_sessions
    ]

    # 2. SFT Unconstrained (NO Prefix-Trie)
    sft_unc_cands: list[list[DecodedCandidate]] = []
    sft_unc_lats: list[float] = []
    for prompt in base_prompts:
        synchronize_device(device)
        ts0 = time.perf_counter()
        cands = unconstrained_beam_search(
            sft_model, prompt, stage1.trie, stage1.vocab, beam_size=beam_size, top_k=top_k
        )
        synchronize_device(device)
        sft_unc_lats.append((time.perf_counter() - ts0) * 1000.0)
        sft_unc_cands.append(cands)

    # 3. SFT + Static Prefix-Trie
    sft_trie_cands: list[list[DecodedCandidate]] = []
    sft_trie_lats: list[float] = []
    for prompt in base_prompts:
        synchronize_device(device)
        ts0 = time.perf_counter()
        cands = constrained_beam_search(
            sft_model, prompt, stage1.trie, stage1.vocab, beam_size=beam_size, top_k=top_k
        )
        synchronize_device(device)
        sft_trie_lats.append((time.perf_counter() - ts0) * 1000.0)
        sft_trie_cands.append(cands)

    # 4. SFT + Prefix-Trie + GRPO
    grpo_cands: list[list[DecodedCandidate]] = []
    grpo_lats: list[float] = []
    for prompt in base_prompts:
        synchronize_device(device)
        ts0 = time.perf_counter()
        cands = constrained_beam_search(
            grpo_model, prompt, stage1.trie, stage1.vocab, beam_size=beam_size, top_k=top_k
        )
        synchronize_device(device)
        grpo_lats.append((time.perf_counter() - ts0) * 1000.0)
        grpo_cands.append(cands)

    # 5. Full End-to-End GenerativeRecAgent
    agent = GenerativeRecAgent(
        model=grpo_model,
        rq_vae=stage1.rq_vae,
        sid_index=stage1.sid_index,
        trie=stage1.trie,
        vocab=stage1.vocab,
        catalog=dataset.catalog,
        num_categories=dataset.num_categories,
    )
    agent_cands: list[Sequence[DecodedCandidate]] = []
    agent_lats: list[float] = []
    stage_samples: dict[str, list[float]] = defaultdict(list)
    reflected_count = 0
    eligible_sizes: list[int] = []
    cold_injected_counts: list[int] = []

    for session in test_sessions:
        synchronize_device(device)
        ts0 = time.perf_counter()
        trace = agent.recommend(
            session,
            top_k=top_k,
            beam_size=beam_size,
            max_reflections=1,
            persist_session=False,
        )
        synchronize_device(device)
        agent_lats.append((time.perf_counter() - ts0) * 1000.0)
        agent_cands.append(trace.recommendations)
        for st_key, st_val in trace.stage_latencies_ms.items():
            stage_samples[st_key].append(st_val)
        if trace.reflected:
            reflected_count += 1
        eligible_sizes.append(trace.eligible_catalog_size)
        cold_injected_counts.append(trace.cold_start_injected)

    t_eval = time.perf_counter() - t_eval_start

    eval_pairs: list[tuple[str, Sequence[Sequence[DecodedCandidate]], Sequence[float]]] = [
        ("popularity_covis", pop_cands, pop_lats),
        ("sft_unconstrained", sft_unc_cands, sft_unc_lats),
        ("sft_trie", sft_trie_cands, sft_trie_lats),
        ("sft_trie_grpo", grpo_cands, grpo_lats),
        ("rec_agent_full", agent_cands, agent_lats),
    ]
    ablation_metrics: list[SystemEvalMetrics] = [
        evaluate_predictions(
            system_name=name,
            sessions=test_sessions,
            candidate_lists=cands,
            catalog_by_id=dataset.catalog_by_id,
            num_categories=dataset.num_categories,
            latencies_ms=lats,
            top_k=top_k,
        )
        for name, cands, lats in eval_pairs
    ]

    latency_breakdown: dict[str, dict[str, float]] = {}
    for st_key, vals in stage_samples.items():
        arr = np.asarray(vals, dtype=np.float64)
        latency_breakdown[st_key] = {
            "mean_ms": round(float(np.mean(arr)), 4),
            "median_ms": round(float(np.median(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
        }

    t_total = time.perf_counter() - t_total_start

    sft_best_val = min((h["val_loss"] for h in sft_history), default=0.0)
    report = RecAgentBenchmarkReport(
        suite_name=str(config.get("suite_name", "rec_agent_local")),
        hardware=device_info.to_dict(),
        config={
            "seed": seed,
            "num_items": dataset.num_items,
            "num_categories": dataset.num_categories,
            "cold_start_items": len(dataset.cold_start_item_ids),
            "num_train_sessions": len(dataset.train_sessions),
            "num_val_sessions": len(dataset.val_sessions),
            "num_test_sessions": len(dataset.test_sessions),
            "model_params": sft_model.num_parameters,
            "d_model": model_cfg.d_model,
            "n_layers": model_cfg.n_layers,
            "n_heads": model_cfg.n_heads,
            "vocab_size": stage1.vocab.vocab_size,
            "sft_epochs": sft_cfg.epochs,
            "grpo_steps": grpo_cfg.num_steps,
            "grpo_group_size": grpo_cfg.group_size,
            "grpo_kl_coef": grpo_cfg.kl_coef,
            "top_k": top_k,
            "beam_size": beam_size,
        },
        timings_sec={
            "stage1_rq_vae_sec": round(t_stage1, 3),
            "stage2_sft_sec": round(t_stage2, 3),
            "stage3_grpo_sec": round(t_stage3, 3),
            "evaluation_sec": round(t_eval, 3),
            "total_sec": round(t_total, 3),
        },
        rq_vae_diagnostics=stage1.diagnostics.to_dict(),
        sft_summary={
            "initial_train_loss": sft_history[0]["train_loss"] if sft_history else 0.0,
            "final_train_loss": sft_history[-1]["train_loss"] if sft_history else 0.0,
            "best_val_loss": round(sft_best_val, 5),
            "final_val_loss": sft_history[-1]["val_loss"] if sft_history else 0.0,
            "epochs": len(sft_history),
        },
        grpo_history=[log.to_dict() for log in grpo_logs],
        ablation_results=[m.to_dict() for m in ablation_metrics],
        agent_latency_breakdown=latency_breakdown,
        agent_diagnostics={
            "reflection_trigger_rate": round(
                reflected_count / float(max(1, len(test_sessions))), 4
            ),
            "mean_eligible_catalog_size": round(float(np.mean(eligible_sizes)), 2),
            "mean_cold_start_injected": round(float(np.mean(cold_injected_counts)), 2),
        },
    )

    outputs_cfg = config.get("outputs", {})
    json_path = outputs_cfg.get("json_path")
    if json_path:
        report.save_json(json_path)

    chart_path = outputs_cfg.get("chart_path")
    if generate_plots and chart_path:
        render_rec_agent_ablation_chart(report, chart_path)

    return report
