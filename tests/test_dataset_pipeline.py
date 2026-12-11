"""Tests for dataset generation, schema validation, and reproducibility."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dataset.generate_dataset import generate_dataset
from dataset.validate_dataset import validate_dataset


def test_pilot_dataset_generation_and_validation(tmp_path: Path) -> None:
    out_dir = tmp_path / "pilot_test"
    manifest = generate_dataset(
        mode="pilot",
        output_dir=out_dir,
        num_episodes=12,
        seed_start=500,
    )
    assert manifest["num_episodes"] == 12
    assert (out_dir / "episodes.parquet").exists()
    assert (out_dir / "episodes.csv").exists()
    assert (out_dir / "agent_observations.parquet").exists()
    assert (out_dir / "agent_decisions.parquet").exists()
    assert (out_dir / "communication_events.jsonl").exists()
    assert (out_dir / "episode_outcomes.parquet").exists()

    report = validate_dataset(out_dir)
    assert report["valid"] is True, f"Validation errors: {report['errors']}"
    assert report["num_episodes"] == 12
    assert set(report["strategies_present"]) == {"continuous", "no_comm", "periodic", "selective"}


def test_dataset_reproducibility_across_runs(tmp_path: Path) -> None:
    dir1 = tmp_path / "run1"
    dir2 = tmp_path / "run2"
    generate_dataset(mode="pilot", output_dir=dir1, num_episodes=8, seed_start=777, write_csv=False)
    generate_dataset(mode="pilot", output_dir=dir2, num_episodes=8, seed_start=777, write_csv=False)

    out1 = pd.read_parquet(dir1 / "episode_outcomes.parquet")
    out2 = pd.read_parquet(dir2 / "episode_outcomes.parquet")
    pd.testing.assert_frame_equal(out1, out2)
