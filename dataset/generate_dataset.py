"""Configurable simulation-based dataset generation pipeline for MPE2 Simple Spread."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from communication.communication_policies import CommunicationConfig
from environment.environment_wrapper import EnvironmentWrapper
from environment.mpe_environment import MPEEnvironmentConfig
from evaluation.metrics import run_simulation_episode


def _build_episode_plan(
    target_episodes: int,
    strategies: list[str],
    observation_modes: list[str],
    scenario_types: list[str],
    seed_splits: list[tuple[str, int, int]],
) -> list[dict[str, Any]]:
    """Construct a deterministic, balanced episode schedule across splits, seeds, modes, and strategies."""
    plan: list[dict[str, Any]] = []
    scenario_idx = 0

    # Generate matched seed blocks across all strategies & observation modes
    seed_entries: list[tuple[str, int]] = []
    for split_name, seed_start, count in seed_splits:
        for offset in range(count):
            seed_entries.append((split_name, seed_start + offset))

    ep_counter = 0
    for split_name, seed in seed_entries:
        for obs_mode in observation_modes:
            scenario_type = scenario_types[scenario_idx % len(scenario_types)]
            scenario_idx += 1
            for strategy in strategies:
                if ep_counter >= target_episodes:
                    return plan
                ep_counter += 1
                plan.append(
                    {
                        "episode_id": f"ep_{ep_counter:05d}",
                        "seed": seed,
                        "split": split_name,
                        "observation_mode": obs_mode,
                        "scenario_type": scenario_type,
                        "strategy": strategy,
                    }
                )
    return plan


def _run_worker_chunk(
    task: tuple[
        list[dict[str, Any]],
        dict[str, dict[str, Any]],
        dict[str, Any],
    ]
) -> list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]]:
    """Worker process helper that reuses EnvironmentWrappers across an episode chunk."""
    chunk_items, env_cfg_dicts, comm_cfg_dict = task
    env_configs = {om: MPEEnvironmentConfig(**cfg) for om, cfg in env_cfg_dicts.items()}
    comm_config = CommunicationConfig(**comm_cfg_dict)
    wrappers = {om: EnvironmentWrapper(cfg) for om, cfg in env_configs.items()}
    results = []
    try:
        for item in chunk_items:
            om = item["observation_mode"]
            out = run_simulation_episode(
                episode_id=item["episode_id"],
                seed=item["seed"],
                strategy_name=item["strategy"],
                env_config=env_configs[om],
                comm_config=comm_config,
                scenario_type=item["scenario_type"],
                split=item["split"],
                wrapper=wrappers[om],
            )
            results.append(
                (
                    out.episode_record,
                    out.outcome_record,
                    out.observation_records,
                    out.decision_records,
                    out.communication_records,
                )
            )
    finally:
        for w in wrappers.values():
            w.close()
    return results


def generate_dataset(
    mode: str = "pilot",
    output_dir: str | Path | None = None,
    num_episodes: int | None = None,
    seed_start: int | None = None,
    env_yaml: str | Path = "config/environment.yaml",
    comm_yaml: str | Path = "config/communication.yaml",
    exp_yaml: str | Path = "config/experiment.yaml",
    write_csv: bool = True,
    workers: int | None = None,
) -> dict[str, Any]:
    """Run controlled MPE2 simulations and persist separate Parquet, CSV, and JSONL dataset tables."""
    with Path(exp_yaml).open("r", encoding="utf-8") as handle:
        exp_cfg = yaml.safe_load(handle).get("experiment", {})

    comm_config = CommunicationConfig.from_yaml(comm_yaml)

    if mode == "pilot":
        pilot_cfg = exp_cfg.get("pilot", {})
        target_episodes = int(num_episodes or pilot_cfg.get("num_episodes", 48))
        strategies = list(pilot_cfg.get("strategies", ["no_comm", "continuous", "periodic", "selective"]))
        obs_modes = list(pilot_cfg.get("observation_modes", ["full_clean", "partial_radius", "noisy_obs"]))
        scenarios = list(pilot_cfg.get("scenario_types", ["standard_uniform", "clustered_agents"]))
        base_seed = int(seed_start if seed_start is not None else pilot_cfg.get("seed_start", 100))
        seeds_needed = max(1, (target_episodes + len(strategies) * len(obs_modes) - 1) // (len(strategies) * len(obs_modes)))
        seed_splits = [("pilot", base_seed, seeds_needed)]
        dest = Path(output_dir or "data/raw/pilot")
    elif mode == "full":
        full_cfg = exp_cfg.get("dataset_full", {})
        target_episodes = int(num_episodes or full_cfg.get("target_episodes", 5200))
        strategies = list(full_cfg.get("strategies", ["no_comm", "continuous", "periodic", "selective"]))
        obs_modes = list(
            full_cfg.get(
                "observation_modes",
                ["full_clean", "partial_radius", "noisy_obs", "partial_and_noisy"],
            )
        )
        scenarios = list(
            full_cfg.get(
                "scenario_types",
                ["standard_uniform", "clustered_agents", "clustered_landmarks", "symmetric_conflict"],
            )
        )
        splits_cfg = full_cfg.get("splits", {})
        seed_splits = [
            (
                split_name,
                int(spec["seed_start"]),
                int(spec["count"]),
            )
            for split_name, spec in splits_cfg.items()
        ]
        # Expand test split count automatically if user overrides num_episodes > configured total
        total_configured = sum(c for _, _, c in seed_splits) * len(strategies) * len(obs_modes)
        if target_episodes > total_configured and seed_splits:
            extra_seeds = (
                (target_episodes - total_configured)
                + len(strategies) * len(obs_modes)
                - 1
            ) // (len(strategies) * len(obs_modes))
            last_name, last_start, last_count = seed_splits[-1]
            seed_splits[-1] = (last_name, last_start, last_count + extra_seeds)
        dest = Path(output_dir or "data/processed/full_dataset")
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Use 'pilot' or 'full'.")

    dest.mkdir(parents=True, exist_ok=True)
    env_configs = {
        om: MPEEnvironmentConfig.from_yaml(env_yaml, observation_mode=om)
        for om in obs_modes
    }

    plan = _build_episode_plan(
        target_episodes=target_episodes,
        strategies=strategies,
        observation_modes=obs_modes,
        scenario_types=scenarios,
        seed_splits=seed_splits,
    )

    episodes_rows: list[dict[str, Any]] = []
    outcomes_rows: list[dict[str, Any]] = []
    obs_rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []
    comm_rows: list[dict[str, Any]] = []

    num_workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    if len(plan) < 32:
        num_workers = 1

    t_start = time.perf_counter()
    if num_workers <= 1:
        wrappers = {om: EnvironmentWrapper(cfg) for om, cfg in env_configs.items()}
        try:
            for idx, item in enumerate(plan, start=1):
                om = item["observation_mode"]
                out = run_simulation_episode(
                    episode_id=item["episode_id"],
                    seed=item["seed"],
                    strategy_name=item["strategy"],
                    env_config=env_configs[om],
                    comm_config=comm_config,
                    scenario_type=item["scenario_type"],
                    split=item["split"],
                    wrapper=wrappers[om],
                )
                episodes_rows.append(out.episode_record)
                outcomes_rows.append(out.outcome_record)
                obs_rows.extend(out.observation_records)
                dec_rows.extend(out.decision_records)
                comm_rows.extend(out.communication_records)

                if idx % 500 == 0 or idx == len(plan):
                    elapsed = time.perf_counter() - t_start
                    print(f"Generated {idx}/{len(plan)} episodes ({elapsed:.1f}s)")
        finally:
            for w in wrappers.values():
                w.close()
    else:
        from dataclasses import asdict

        env_cfg_dicts = {om: cfg.to_dict() for om, cfg in env_configs.items()}
        comm_cfg_dict = asdict(comm_config)
        chunk_size = max(1, (len(plan) + num_workers * 4 - 1) // (num_workers * 4))
        chunks = [plan[i : i + chunk_size] for i in range(0, len(plan), chunk_size)]
        tasks = [(chunk, env_cfg_dicts, comm_cfg_dict) for chunk in chunks]

        completed = 0
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            for chunk_results in executor.map(_run_worker_chunk, tasks):
                for ep_rec, out_rec, obs_recs, dec_recs, comm_recs in chunk_results:
                    episodes_rows.append(ep_rec)
                    outcomes_rows.append(out_rec)
                    obs_rows.extend(obs_recs)
                    dec_rows.extend(dec_recs)
                    comm_rows.extend(comm_recs)
                    completed += 1
                if completed % 500 < chunk_size or completed == len(plan):
                    elapsed = time.perf_counter() - t_start
                    print(f"Generated {completed}/{len(plan)} episodes ({elapsed:.1f}s)")

    # Write separate normalized files
    tables = {
        "episodes": pd.DataFrame(episodes_rows),
        "episode_outcomes": pd.DataFrame(outcomes_rows),
        "agent_observations": pd.DataFrame(obs_rows),
        "agent_decisions": pd.DataFrame(dec_rows),
    }

    for name, df in tables.items():
        df.to_parquet(dest / f"{name}.parquet", index=False)
        if write_csv:
            df.to_csv(dest / f"{name}.csv", index=False)

    # Communication events saved as JSONL (required) + Parquet for fast analytics
    comm_jsonl_path = dest / "communication_events.jsonl"
    with comm_jsonl_path.open("w", encoding="utf-8") as handle:
        for rec in comm_rows:
            handle.write(json.dumps(rec) + "\n")

    if comm_rows:
        comm_df = pd.DataFrame(
            [
                {
                    **{k: v for k, v in r.items() if k != "message_content"},
                    "message_content": json.dumps(r["message_content"]),
                }
                for r in comm_rows
            ]
        )
    else:
        comm_df = pd.DataFrame(
            columns=[
                "message_id",
                "episode_id",
                "timestep",
                "sender_agent",
                "receiver_agent",
                "message_type",
                "message_content",
                "communication_trigger",
                "uncertainty_at_transmission",
                "payload_bytes",
                "message_cost",
                "delivered",
                "influenced_decision",
            ]
        )
    comm_df.to_parquet(dest / "communication_events.parquet", index=False)
    if write_csv:
        comm_df.to_csv(dest / "communication_events.csv", index=False)

    elapsed_total = round(time.perf_counter() - t_start, 2)
    manifest = {
        "mode": mode,
        "output_dir": str(dest),
        "num_episodes": len(episodes_rows),
        "num_observation_rows": len(obs_rows),
        "num_decision_rows": len(dec_rows),
        "num_communication_events": len(comm_rows),
        "strategies": strategies,
        "observation_modes": obs_modes,
        "scenario_types": scenarios,
        "generation_seconds": elapsed_total,
    }
    metadata_dir = Path("data/metadata")
    metadata_dir.mkdir(parents=True, exist_ok=True)
    with (metadata_dir / f"{mode}_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    with (dest / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MPE2 multi-agent simulation dataset.")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--episodes", type=int, default=None, help="Override target episode count.")
    parser.add_argument("--seed-start", type=int, default=None, help="Override pilot starting seed.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory path.")
    parser.add_argument("--no-csv", action="store_true", help="Skip CSV export (Parquet + JSONL only).")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes.")
    args = parser.parse_args()

    manifest = generate_dataset(
        mode=args.mode,
        output_dir=args.output_dir,
        num_episodes=args.episodes,
        seed_start=args.seed_start,
        write_csv=not args.no_csv,
        workers=args.workers,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
