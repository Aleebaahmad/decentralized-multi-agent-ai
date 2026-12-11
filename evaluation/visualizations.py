"""Publication-quality comparison charts for multi-agent communication strategies."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STRATEGY_ORDER = ["no_comm", "periodic", "selective", "continuous"]
STRATEGY_LABELS = {
    "no_comm": "No Comm",
    "periodic": "Periodic (k=5)",
    "selective": "Selective (Ours)",
    "continuous": "Continuous",
}
STRATEGY_COLORS = {
    "no_comm": "#7f8c8d",
    "periodic": "#2980b9",
    "selective": "#27ae60",
    "continuous": "#c0392b",
}


def generate_comparison_charts(
    summary_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Generate comparative figures across observation regimes and strategies."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[Path] = []

    obs_modes = sorted(summary_df["observation_mode"].unique().tolist())

    # 1. Multi-metric grouped bar chart with 95% CI error bars
    metrics_to_plot = [
        ("task_success", "Task Success Rate"),
        ("total_episode_reward", "Total Episode Reward"),
        ("collision_frequency", "Collisions per Step"),
        ("total_communication_cost", "Communication Cost per Episode"),
        ("completion_time", "Completion Time (Cycles)"),
        ("coordination_efficiency", "Coordination Efficiency"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()
    x = np.arange(len(obs_modes))
    width = 0.2

    for ax, (metric, title) in zip(axes_flat, metrics_to_plot):
        for i, strat in enumerate(STRATEGY_ORDER):
            sub = summary_df[summary_df["communication_strategy"] == strat].set_index("observation_mode")
            means = [float(sub.loc[m, f"{metric}_mean"]) if m in sub.index else 0.0 for m in obs_modes]
            ci_errs = [
                max(
                    0.0,
                    float(sub.loc[m, f"{metric}_ci95_high"] - sub.loc[m, f"{metric}_mean"]),
                )
                if m in sub.index
                else 0.0
                for m in obs_modes
            ]
            offset = (i - 1.5) * width
            ax.bar(
                x + offset,
                means,
                width,
                yerr=ci_errs,
                capsize=3,
                label=STRATEGY_LABELS[strat],
                color=STRATEGY_COLORS[strat],
                alpha=0.9,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(obs_modes, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, fontsize=10)
    fig.suptitle(
        "Communication Strategy Comparison Across Observability & Uncertainty Regimes (95% CI)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    bar_path = out_dir / "strategy_comparison_metrics.png"
    fig.savefig(bar_path, dpi=200)
    plt.close(fig)
    generated_files.append(bar_path)

    # 2. Cost vs. Performance Pareto Trade-off Plot (Messages vs. Reward & Success)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    markers = {"full_clean": "o", "partial_radius": "s", "noisy_obs": "^", "partial_and_noisy": "D"}

    for obs_mode in obs_modes:
        for strat in STRATEGY_ORDER:
            row = summary_df[
                (summary_df["observation_mode"] == obs_mode)
                & (summary_df["communication_strategy"] == strat)
            ]
            if row.empty:
                continue
            r = row.iloc[0]
            ax1.scatter(
                r["total_messages_attempted_mean"],
                r["total_episode_reward_mean"],
                color=STRATEGY_COLORS[strat],
                marker=markers.get(obs_mode, "o"),
                s=95,
                alpha=0.9,
                label=f"{STRATEGY_LABELS[strat]} ({obs_mode})",
            )
            ax2.scatter(
                r["total_communication_cost_mean"],
                r["coordination_efficiency_mean"],
                color=STRATEGY_COLORS[strat],
                marker=markers.get(obs_mode, "o"),
                s=95,
                alpha=0.9,
            )

    ax1.set_title("Cumulative Reward vs. Message Count", fontweight="bold")
    ax1.set_xlabel("Mean Messages per Episode")
    ax1.set_ylabel("Mean Cumulative Episode Reward")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.set_title("Coordination Efficiency vs. Communication Cost", fontweight="bold")
    ax2.set_xlabel("Mean Communication Cost per Episode")
    ax2.set_ylabel("Mean Coordination Efficiency")
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax1.legend(fontsize=7, loc="lower right", ncol=2)
    plt.tight_layout()
    tradeoff_path = out_dir / "cost_vs_coordination_tradeoff.png"
    fig.savefig(tradeoff_path, dpi=200)
    plt.close(fig)
    generated_files.append(tradeoff_path)

    # 3. Message Type Breakdown for Selective Strategy across Observation Modes
    if {"messages_share", "messages_request", "messages_alert"}.issubset(outcomes_df.columns):
        sel = outcomes_df[outcomes_df["communication_strategy"] == "selective"]
        if not sel.empty:
            grouped = sel.groupby("observation_mode")[
                ["messages_share", "messages_request", "messages_alert"]
            ].mean()
            fig, ax = plt.subplots(figsize=(8, 5))
            grouped.plot(
                kind="bar",
                stacked=True,
                ax=ax,
                color=["#3498db", "#f39c12", "#e74c3c"],
            )
            ax.set_title("Selective Communication Message-Type Breakdown by Regime", fontweight="bold")
            ax.set_ylabel("Mean Messages per Episode")
            ax.set_xlabel("Observation Mode")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            plt.tight_layout()
            msg_path = out_dir / "selective_message_types.png"
            fig.savefig(msg_path, dpi=200)
            plt.close(fig)
            generated_files.append(msg_path)

    return generated_files
