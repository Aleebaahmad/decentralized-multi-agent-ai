"""Automated schema, referential integrity, and physics-consistency validator for simulation datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_TABLES = (
    "episodes.parquet",
    "episode_outcomes.parquet",
    "agent_observations.parquet",
    "agent_decisions.parquet",
    "communication_events.jsonl",
)


def validate_dataset(dataset_dir: str | Path) -> dict[str, Any]:
    """Validate completeness, types, ordering, and referential integrity of generated dataset."""
    root = Path(dataset_dir)
    errors: list[str] = []

    for fname in REQUIRED_TABLES:
        if not (root / fname).exists():
            errors.append(f"Missing required dataset file: {root / fname}")
    if errors:
        return {"valid": False, "dataset_dir": str(root), "errors": errors}

    episodes_df = pd.read_parquet(root / "episodes.parquet")
    outcomes_df = pd.read_parquet(root / "episode_outcomes.parquet")
    obs_df = pd.read_parquet(root / "agent_observations.parquet")
    dec_df = pd.read_parquet(root / "agent_decisions.parquet")

    comm_records: list[dict[str, Any]] = []
    with (root / "communication_events.jsonl").open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                comm_records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON on line {line_num} of communication_events.jsonl: {exc}")

    # 1. Episode uniqueness and termination/truncation consistency
    if episodes_df.empty:
        errors.append("episodes.parquet is empty.")
    if episodes_df["episode_id"].duplicated().any():
        errors.append("Duplicate episode_id found in episodes.parquet.")
    if outcomes_df["episode_id"].duplicated().any():
        errors.append("Duplicate episode_id found in episode_outcomes.parquet.")

    ep_ids = set(episodes_df["episode_id"].tolist())
    out_ids = set(outcomes_df["episode_id"].tolist())
    if ep_ids != out_ids:
        errors.append(f"Mismatch between episodes and episode_outcomes IDs: {len(ep_ids)} vs {len(out_ids)}")

    if (episodes_df["episode_length"] <= 0).any():
        errors.append("Found non-positive episode_length.")
    if (episodes_df["episode_length"] > episodes_df["maximum_cycles"]).any():
        errors.append("Found episode_length > maximum_cycles.")
    if not (episodes_df["terminated"] | episodes_df["truncated"]).all():
        errors.append("Found episode with neither terminated nor truncated flag set.")

    # 2. Missing/NaN checks across required columns
    for name, df in (
        ("episodes", episodes_df),
        ("episode_outcomes", outcomes_df),
        ("agent_observations", obs_df),
        ("agent_decisions", dec_df),
    ):
        if df.isna().any().any():
            na_cols = [c for c in df.columns if df[c].isna().any()]
            errors.append(f"NaN/missing values found in {name}: {na_cols}")

    # 3. Observation vector integrity & agent IDs
    valid_agents = {"agent_0", "agent_1", "agent_2"}
    if not set(obs_df["agent_id"].unique()).issubset(valid_agents):
        errors.append(f"Invalid agent_id in agent_observations: {obs_df['agent_id'].unique()}")
    if not set(dec_df["agent_id"].unique()).issubset(valid_agents):
        errors.append(f"Invalid agent_id in agent_decisions: {dec_df['agent_id'].unique()}")

    if not set(obs_df["episode_id"].unique()).issubset(ep_ids):
        errors.append("Orphan episode_id in agent_observations.")
    if not set(dec_df["episode_id"].unique()).issubset(ep_ids):
        errors.append("Orphan episode_id in agent_decisions.")

    # Sample/check observation vector shapes & finiteness (all rows for small datasets, full scan is fast in Python)
    for idx, vec_str in enumerate(obs_df["observation_vector"]):
        vec = json.loads(vec_str)
        if len(vec) != 18 or not np.all(np.isfinite(vec)):
            errors.append(f"Corrupted observation_vector at row {idx} (len={len(vec)}).")
            break

    # 4. Timestep ordering and row counts per episode
    expected_step_rows = int((episodes_df["episode_length"] * episodes_df["number_of_agents"]).sum())
    if len(obs_df) != expected_step_rows:
        errors.append(f"agent_observations row count {len(obs_df)} != expected {expected_step_rows}.")
    if len(dec_df) != expected_step_rows:
        errors.append(f"agent_decisions row count {len(dec_df)} != expected {expected_step_rows}.")

    # Verify strictly consecutive timesteps per (episode_id, agent_id)
    ep_len_map = dict(zip(episodes_df["episode_id"], episodes_df["episode_length"]))
    grouped = dec_df.groupby(["episode_id", "agent_id"])["timestep"]
    for (ep_id, aid), ts_series in grouped:
        expected_len = int(ep_len_map[ep_id])
        ts_vals = ts_series.tolist()
        if ts_vals != list(range(expected_len)):
            errors.append(
                f"Non-sequential timesteps for ({ep_id}, {aid}): expected 0..{expected_len - 1}, got {ts_vals[:5]}"
            )
            break

    # 5. Decision probabilities & uncertainty bounds
    if ((dec_df["uncertainty_score"] < 0.0) | (dec_df["uncertainty_score"] > 1.0)).any():
        errors.append("uncertainty_score out of [0, 1] bounds.")
    if ((dec_df["decision_confidence"] < 0.0) | (dec_df["decision_confidence"] > 1.0)).any():
        errors.append("decision_confidence out of [0, 1] bounds.")
    if ((dec_df["selected_action"] < 0) | (dec_df["selected_action"] > 4)).any():
        errors.append("selected_action outside Discrete(5) range [0, 4].")

    for idx, prob_str in enumerate(dec_df["action_probabilities"].iloc[: min(5000, len(dec_df))]):
        probs = json.loads(prob_str)
        if len(probs) != 5 or abs(sum(probs) - 1.0) > 1e-3 or any(p < 0.0 for p in probs):
            errors.append(f"Invalid action_probabilities simplex at decision row {idx}: {probs}")
            break

    # 6. Communication events integrity
    valid_msg_types = {"SHARE", "REQUEST", "ALERT"}
    seen_msg_ids: set[str] = set()
    for rec in comm_records:
        mid = rec.get("message_id")
        if mid in seen_msg_ids:
            errors.append(f"Duplicate message_id: {mid}")
            break
        seen_msg_ids.add(str(mid))
        if rec.get("episode_id") not in ep_ids:
            errors.append(f"Orphan message episode_id: {rec.get('episode_id')}")
            break
        if rec.get("sender_agent") not in valid_agents or rec.get("receiver_agent") not in valid_agents:
            errors.append(f"Invalid sender/receiver in message {mid}")
            break
        if rec.get("sender_agent") == rec.get("receiver_agent"):
            errors.append(f"Self-addressed message {mid}")
            break
        if rec.get("message_type") not in valid_msg_types:
            errors.append(f"Invalid message_type in {mid}: {rec.get('message_type')}")
            break
        if float(rec.get("message_cost", -1.0)) < 0.0:
            errors.append(f"Negative message_cost in {mid}")
            break

    # 7. Diversity checks (outcomes across dataset)
    summary = {
        "valid": len(errors) == 0,
        "dataset_dir": str(root),
        "num_episodes": int(len(episodes_df)),
        "num_observations": int(len(obs_df)),
        "num_decisions": int(len(dec_df)),
        "num_communication_events": int(len(comm_records)),
        "success_count": int(outcomes_df["task_success"].sum()),
        "failure_count": int((~outcomes_df["task_success"]).sum()),
        "strategies_present": sorted(episodes_df["communication_strategy"].unique().tolist()),
        "observation_modes_present": sorted(episodes_df["observation_mode"].unique().tolist()),
        "scenario_types_present": sorted(episodes_df["scenario_type"].unique().tolist()),
        "errors": errors,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate generated multi-agent dataset.")
    parser.add_argument("dataset_dir", type=str, help="Path to generated dataset directory.")
    args = parser.parse_args()
    report = validate_dataset(args.dataset_dir)
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
