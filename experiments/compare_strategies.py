"""CLI utility to compare communication strategies on any generated dataset or experiment output."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from evaluation.visualizations import generate_comparison_charts
from experiments.statistical_analysis import paired_strategy_comparisons, summarize_with_ci


def compare_from_outcomes(
    outcomes_path: str | Path,
    output_dir: str | Path,
    split_filter: str | None = "test",
) -> None:
    """Analyze an episode_outcomes table and save summary stats, paired tests, and charts."""
    src = Path(outcomes_path)
    df = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src)
    if split_filter and "split" in df.columns and (df["split"] == split_filter).any():
        df = df[df["split"] == split_filter].copy()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = summarize_with_ci(df)
    paired_df = paired_strategy_comparisons(df, reference_strategy="selective")

    summary_df.to_csv(out_dir / "dataset_strategy_summary_ci95.csv", index=False)
    paired_df.to_csv(out_dir / "dataset_statistical_comparisons.csv", index=False)
    generate_comparison_charts(summary_df, df, out_dir / "figures")

    cols = [
        "observation_mode",
        "communication_strategy",
        "n_episodes",
        "task_success_mean",
        "total_episode_reward_mean",
        "completion_time_mean",
        "collision_frequency_mean",
        "total_messages_attempted_mean",
        "total_communication_cost_mean",
        "coordination_efficiency_mean",
    ]
    print(summary_df[cols].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare strategies from an outcomes Parquet/CSV file.")
    parser.add_argument(
        "--outcomes",
        type=str,
        default="data/processed/full_dataset/episode_outcomes.parquet",
    )
    parser.add_argument("--output-dir", type=str, default="results/dataset_test_split")
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()
    compare_from_outcomes(args.outcomes, args.output_dir, split_filter=args.split)


if __name__ == "__main__":
    main()
