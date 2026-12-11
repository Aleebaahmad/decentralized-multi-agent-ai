"""Tests for statistical comparisons, visualizations, and main CLI compatibility."""

from __future__ import annotations

from pathlib import Path

from experiments.run_experiments import run_comparative_experiments
from main import run_legacy_random_simulation


def test_legacy_random_simulation_headless() -> None:
    run_legacy_random_simulation(seed=42, render_mode=None)


def test_matched_experiments_and_charts(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp_out"
    manifest = run_comparative_experiments(
        output_dir=out_dir,
        seeds_per_mode=4,
    )
    assert manifest["total_episodes"] == 4 * 3 * 4
    assert (out_dir / "matched_experiment_outcomes.csv").exists()
    assert (out_dir / "strategy_summary_ci95.csv").exists()
    assert (out_dir / "statistical_comparisons.csv").exists()
    assert (out_dir / "figures" / "strategy_comparison_metrics.png").exists()
    assert (out_dir / "figures" / "cost_vs_coordination_tradeoff.png").exists()
