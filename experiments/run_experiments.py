"""Matched-seed comparative experiments evaluating all four communication strategies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from communication.communication_policies import CommunicationConfig
from environment.environment_wrapper import EnvironmentWrapper
from environment.mpe_environment import MPEEnvironmentConfig
from evaluation.metrics import run_simulation_episode
from evaluation.visualizations import generate_comparison_charts
from experiments.statistical_analysis import paired_strategy_comparisons, summarize_with_ci


def run_comparative_experiments(
    exp_yaml: str | Path = "config/experiment.yaml",
    env_yaml: str | Path = "config/environment.yaml",
    comm_yaml: str | Path = "config/communication.yaml",
    output_dir: str | Path = "results",
    seeds_per_mode: int | None = None,
) -> dict[str, Any]:
    """Run matched-seed experiments on independent test seeds across all 4 strategies."""
    with Path(exp_yaml).open("r", encoding="utf-8") as handle:
        exp_cfg = yaml.safe_load(handle).get("experiment", {})
    comp_cfg = exp_cfg.get("comparison", {})

    comm_config = CommunicationConfig.from_yaml(comm_yaml)
    strategies = ["no_comm", "continuous", "periodic", "selective"]
    obs_modes = list(comp_cfg.get("observation_modes", ["full_clean", "partial_radius", "noisy_obs"]))
    scenario_type = str(comp_cfg.get("scenario_type", "standard_uniform"))
    seed_start = int(comp_cfg.get("seed_start", 3000))
    n_seeds = int(seeds_per_mode or comp_cfg.get("seeds_per_observation_mode", 50))
    confidence = float(comp_cfg.get("confidence_level", 0.95))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_configs = {om: MPEEnvironmentConfig.from_yaml(env_yaml, observation_mode=om) for om in obs_modes}
    wrappers = {om: EnvironmentWrapper(cfg) for om, cfg in env_configs.items()}

    outcomes_rows: list[dict[str, Any]] = []
    ep_counter = 0
    try:
        for om in obs_modes:
            for offset in range(n_seeds):
                seed = seed_start + offset
                for strategy in strategies:
                    ep_counter += 1
                    res = run_simulation_episode(
                        episode_id=f"exp_{ep_counter:04d}",
                        seed=seed,
                        strategy_name=strategy,
                        env_config=env_configs[om],
                        comm_config=comm_config,
                        scenario_type=scenario_type,
                        split="test",
                        wrapper=wrappers[om],
                    )
                    outcomes_rows.append(res.outcome_record)
    finally:
        for w in wrappers.values():
            w.close()

    outcomes_df = pd.DataFrame(outcomes_rows)
    summary_df = summarize_with_ci(outcomes_df, confidence=confidence)
    paired_df = paired_strategy_comparisons(outcomes_df, reference_strategy="selective")

    outcomes_df.to_csv(out_dir / "matched_experiment_outcomes.csv", index=False)
    outcomes_df.to_parquet(out_dir / "matched_experiment_outcomes.parquet", index=False)
    summary_df.to_csv(out_dir / "strategy_summary_ci95.csv", index=False)
    paired_df.to_csv(out_dir / "statistical_comparisons.csv", index=False)

    charts = generate_comparison_charts(summary_df, outcomes_df, out_dir / "figures")

    manifest = {
        "total_episodes": len(outcomes_rows),
        "seeds_per_observation_mode": n_seeds,
        "seed_range": [seed_start, seed_start + n_seeds - 1],
        "strategies": strategies,
        "observation_modes": obs_modes,
        "scenario_type": scenario_type,
        "output_files": [
            str(out_dir / "matched_experiment_outcomes.csv"),
            str(out_dir / "strategy_summary_ci95.csv"),
            str(out_dir / "statistical_comparisons.csv"),
        ]
        + [str(p) for p in charts],
    }
    with (out_dir / "experiment_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run matched comparative multi-agent experiments.")
    parser.add_argument("--seeds-per-mode", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()
    manifest = run_comparative_experiments(
        output_dir=args.output_dir,
        seeds_per_mode=args.seeds_per_mode,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
