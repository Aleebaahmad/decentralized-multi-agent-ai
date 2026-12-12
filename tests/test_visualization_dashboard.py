"""Tests for dashboard metrics and optional live simulation frames."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from communication.communication_policies import CommunicationConfig
from environment.mpe_environment import MPEEnvironmentConfig
from evaluation.metrics import run_simulation_episode
from visualization import dashboard
from visualization.dashboard import DashboardService


def test_simulation_frames_are_optional_and_match_episode_records() -> None:
    env_config = MPEEnvironmentConfig(max_cycles=3, terminate_on_success=False)
    comm_config = CommunicationConfig()
    common_args: dict[str, Any] = {
        "episode_id": "dashboard_frame_test",
        "seed": 914,
        "strategy_name": "continuous",
        "env_config": env_config,
        "comm_config": comm_config,
    }

    standard = run_simulation_episode(**common_args)
    replayable = run_simulation_episode(
        **common_args,
        include_simulation_frames=True,
    )

    assert standard.simulation_frames == []
    assert replayable.outcome_record == standard.outcome_record
    assert replayable.decision_records == standard.decision_records
    assert len(replayable.simulation_frames) == replayable.episode_record["episode_length"]
    assert set(replayable.simulation_frames[0]["agents"]) == {
        "agent_0",
        "agent_1",
        "agent_2",
    }
    assert replayable.simulation_frames[0]["landmarks"]
    assert sum(
        len(frame["communication_events"])
        for frame in replayable.simulation_frames
    ) == len(replayable.communication_records)
    final_messages = {
        message["message_id"]: message
        for message in replayable.communication_records
    }
    for frame in replayable.simulation_frames:
        for event in frame["communication_events"]:
            assert event["delivered"] == final_messages[event["message_id"]]["delivered"]
            assert event["influenced_decision"] == final_messages[event["message_id"]]["influenced_decision"]
    first_agent = replayable.simulation_frames[0]["agents"]["agent_0"]
    assert first_agent["belief"]["known_landmarks"]
    assert first_agent["decision"]["uncertainty_details"]["action_entropy"] >= 0.0


def test_strategy_aggregation_uses_outcome_records() -> None:
    service = DashboardService(Path(__file__).resolve().parents[1])
    rows = [
        {
            "communication_strategy": "no_comm",
            "task_success": True,
            "total_episode_reward": -6.0,
            "collision_frequency": 0.1,
            "total_messages_attempted": 0,
            "total_communication_cost": 0.0,
            "coordination_efficiency": 0.7,
        },
        {
            "communication_strategy": "selective",
            "task_success": False,
            "total_episode_reward": -4.0,
            "collision_frequency": 0.3,
            "total_messages_attempted": 4,
            "total_communication_cost": 1.0,
            "coordination_efficiency": 0.5,
        },
    ]

    summaries = service._aggregate(rows, "communication_strategy")

    assert [row["group"] for row in summaries] == ["no_comm", "selective"]
    selective = summaries[1]
    assert selective["episode_count"] == 1
    assert selective["success_rate"] == 0.0
    assert selective["mean_reward"] == -4.0
    assert selective["messages_per_episode"] == 4.0
    assert selective["communication_cost"] == 1.0


def test_dataset_record_browser_filters_and_pages_actual_rows() -> None:
    service = DashboardService(Path(__file__).resolve().parents[1])

    first_page = service.dataset_records(
        "episodes",
        limit=2,
        offset=0,
        strategy="no_comm",
        observation_mode="full_clean",
    )
    second_page = service.dataset_records(
        "episodes",
        limit=2,
        offset=2,
        strategy="no_comm",
        observation_mode="full_clean",
    )

    assert first_page["total_rows"] > 2
    assert len(first_page["rows"]) == len(second_page["rows"]) == 2
    assert all(row["communication_strategy"] == "no_comm" for row in first_page["rows"])
    assert all(row["observation_mode"] == "full_clean" for row in first_page["rows"])
    assert first_page["rows"][0]["episode_id"] != second_page["rows"][0]["episode_id"]
    assert {column["name"] for column in first_page["columns"]} >= {
        "episode_id",
        "communication_strategy",
        "scenario_type",
    }
    assert service.dataset_records("episodes", limit=1)["rows"][0]["episode_id"]
    linked_table = service.dataset_records(
        "communications",
        limit=3,
        strategy="continuous",
        observation_mode="full_clean",
    )
    assert linked_table["total_rows"] > 0
    assert all(
        row["episode_id"].startswith("ep_")
        for row in linked_table["rows"]
    )
    assert service.dataset_records(
        "communications",
        limit=3,
        observation_mode="full_clean",
        scenario_type="clustered_agents",
    )["total_rows"] == 0


def test_matched_comparison_runs_each_strategy_with_same_conditions(
    monkeypatch: Any,
) -> None:
    service = DashboardService(Path(__file__).resolve().parents[1])
    calls: list[dict[str, Any]] = []

    def fake_run_simulation_episode(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        strategy = kwargs["strategy_name"]
        return SimpleNamespace(
            episode_record={"episode_length": 2},
            outcome_record={
                "communication_strategy": strategy,
                "task_success": True,
            },
            communication_records=[
                {"timestep": 1, "message_id": f"{strategy}_msg"}
            ],
            comm_decision_logs=[
                {
                    "timestep": 0,
                    "agent_id": "agent_0",
                    "should_communicate": True,
                    "reason": "test_trigger",
                }
            ],
        )

    monkeypatch.setattr(dashboard, "run_simulation_episode", fake_run_simulation_episode)
    result = service.run_matched_comparison(
        {
            "observation_mode": "full_clean",
            "scenario_type": "standard_uniform",
            "seed": 42,
        }
    )

    assert [row["strategy"] for row in result["strategies"]] == service.strategies
    assert [call["seed"] for call in calls] == [42] * len(service.strategies)
    assert {call["scenario_type"] for call in calls} == {"standard_uniform"}
    assert {call["env_config"].observation_mode for call in calls} == {"full_clean"}
    assert all(row["messages_by_timestep"] == [0, 1] for row in result["strategies"])
