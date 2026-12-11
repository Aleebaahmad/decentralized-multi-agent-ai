"""Statistical comparisons, confidence intervals, and paired tests across communication strategies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


PRIMARY_METRICS = (
    "task_success",
    "total_episode_reward",
    "average_agent_reward",
    "collision_frequency",
    "completion_time",
    "total_messages_attempted",
    "total_communication_cost",
    "message_influence_rate",
    "coordination_efficiency",
)


def summarize_with_ci(
    outcomes_df: pd.DataFrame,
    group_cols: list[str] | None = None,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Compute mean, standard deviation, and t-interval CI for each metric per strategy/group."""
    if group_cols is None:
        group_cols = ["observation_mode", "communication_strategy"]

    rows: list[dict[str, Any]] = []
    for keys, grp in outcomes_df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = {col: val for col, val in zip(group_cols, keys)}
        base["n_episodes"] = int(len(grp))

        for metric in PRIMARY_METRICS:
            vals = grp[metric].astype(float).to_numpy()
            n = len(vals)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            se = std / float(np.sqrt(n)) if n > 0 else 0.0
            if n > 1 and se > 0.0:
                t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
                ci_half = t_crit * se
            else:
                ci_half = 0.0

            base[f"{metric}_mean"] = round(mean, 6)
            base[f"{metric}_std"] = round(std, 6)
            base[f"{metric}_ci95_low"] = round(mean - ci_half, 6)
            base[f"{metric}_ci95_high"] = round(mean + ci_half, 6)

        rows.append(base)
    return pd.DataFrame(rows)


def paired_strategy_comparisons(
    outcomes_df: pd.DataFrame,
    reference_strategy: str = "selective",
    baselines: tuple[str, ...] = ("no_comm", "continuous", "periodic"),
) -> pd.DataFrame:
    """Run paired Wilcoxon/t-tests across matched seeds comparing reference_strategy against baselines."""
    rows: list[dict[str, Any]] = []
    obs_modes = sorted(outcomes_df["observation_mode"].unique().tolist())

    for obs_mode in obs_modes:
        sub = outcomes_df[outcomes_df["observation_mode"] == obs_mode]
        ref_df = sub[sub["communication_strategy"] == reference_strategy].set_index("random_seed")
        if ref_df.empty:
            continue

        for base_strat in baselines:
            base_df = sub[sub["communication_strategy"] == base_strat].set_index("random_seed")
            common_seeds = ref_df.index.intersection(base_df.index)
            if len(common_seeds) < 2:
                continue

            for metric in PRIMARY_METRICS:
                a = ref_df.loc[common_seeds, metric].astype(float).to_numpy()
                b = base_df.loc[common_seeds, metric].astype(float).to_numpy()
                diff = a - b
                mean_diff = float(np.mean(diff))
                std_diff = float(np.std(diff, ddof=1))

                if np.allclose(diff, 0.0):
                    t_pval = 1.0
                    w_pval = 1.0
                else:
                    _, t_pval = stats.ttest_rel(a, b)
                    try:
                        _, w_pval = stats.wilcoxon(diff)
                    except ValueError:
                        w_pval = 1.0

                rows.append(
                    {
                        "observation_mode": obs_mode,
                        "reference_strategy": reference_strategy,
                        "baseline_strategy": base_strat,
                        "metric": metric,
                        "matched_pairs": int(len(common_seeds)),
                        "ref_mean": round(float(np.mean(a)), 6),
                        "baseline_mean": round(float(np.mean(b)), 6),
                        "mean_diff_ref_minus_base": round(mean_diff, 6),
                        "std_diff": round(std_diff, 6),
                        "paired_t_pvalue": round(float(t_pval), 6),
                        "wilcoxon_pvalue": round(float(w_pval), 6),
                        "significant_at_0_05": bool(float(w_pval) < 0.05),
                    }
                )
    return pd.DataFrame(rows)
