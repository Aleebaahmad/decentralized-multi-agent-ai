"""Local research dashboard backed by the existing simulator and experiment datasets."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import mean
from typing import Any
from urllib.parse import parse_qs, urlparse

import pyarrow.dataset as arrow_dataset
import pyarrow.parquet as parquet
import yaml

from communication.communication_policies import CommunicationConfig
from environment.mpe_environment import MPEEnvironmentConfig
from evaluation.metrics import run_simulation_episode


LOGGER = logging.getLogger("visualization.dashboard")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = Path(__file__).with_name("dashboard.html")
TABLE_FILES = {
    "episodes": "episodes",
    "observations": "agent_observations",
    "decisions": "agent_decisions",
    "communications": "communication_events",
    "outcomes": "episode_outcomes",
}
COLUMN_DESCRIPTIONS = {
    "episode_id": "Episode key shared by all episode-level and per-step records.",
    "random_seed": "Deterministic seed used to initialize the episode.",
    "environment_name": "Environment identifier used by the runner.",
    "number_of_agents": "Configured number of autonomous agents.",
    "number_of_landmarks": "Configured number of landmarks to cover.",
    "maximum_cycles": "Environment episode cycle cap.",
    "terminated": "Whether the environment terminated the episode.",
    "truncated": "Whether the episode ended by the environment time limit.",
    "agent_policy": "Name of the configured agent policy.",
    "experimental_configuration": "JSON-encoded environment, agent, and communication configuration.",
    "timestep": "Zero-based simulation step; messages are sent after the agent acts.",
    "agent_id": "Agent whose observation or decision this row records.",
    "observation_vector": "JSON-encoded raw 18-element MPE2 local observation.",
    "obs_vel_x": "Locally observed self velocity, x component.",
    "obs_vel_y": "Locally observed self velocity, y component.",
    "obs_pos_x": "Locally observed self position, x component.",
    "obs_pos_y": "Locally observed self position, y component.",
    "visible_landmarks_count": "Number of locally visible landmark slots.",
    "visible_agents_count": "Number of locally visible peer slots.",
    "nearest_landmark_dist_obs": "Distance to the nearest locally visible landmark, or -1 if none.",
    "nearest_agent_dist_obs": "Distance to the nearest locally visible peer, or -1 if none.",
    "observation_noise_std": "Configured standard deviation of this agent's observation noise.",
    "known_landmarks_belief_count": "Number of landmarks in the local belief after sensing/message fusion.",
    "local_env_summary": "JSON visibility indices and observation-change magnitude.",
    "previous_action": "Previous selected Discrete(5) action; -1 when not available.",
    "decision_features": "JSON-encoded interpretable decision features and target selection details.",
    "agent_pos_x_true": "Evaluator-only post-action ground-truth agent position, x component.",
    "agent_pos_y_true": "Evaluator-only post-action ground-truth agent position, y component.",
    "nearest_landmark_dist_true": "Evaluator-only distance to nearest landmark after the environment step.",
    "assigned_landmark_dist_true": "Evaluator-only distance to the agent's assigned landmark after the step.",
    "step_collisions_agent": "Evaluator-only pairwise collisions attributed to this agent for the step.",
    "step_conflicts_team": "Evaluator-only team target-conflict count for the step.",
    "landmark_coverage_ratio": "Fraction of landmarks covered after the environment step.",
    "task_completed_step": "Whether all landmarks were covered after this environment step.",
    "env_reward": "Reward returned for this agent by the environment on this step.",
    "sender_agent": "Agent that transmitted the message.",
    "receiver_agent": "Intended receiving agent.",
    "communication_strategy": "Configured message policy: no_comm, continuous, periodic, or selective.",
    "observation_mode": "Configured sensing/noise regime.",
    "scenario_type": "Initial spatial arrangement used by the environment wrapper.",
    "split": "Seed-level dataset partition: calibration, validation, or test.",
    "task_success": "Whether all landmarks were covered at episode end.",
    "episode_length": "Number of executed simulation steps.",
    "selected_action": "Chosen Discrete(5) action: 0 no-op, 1 left, 2 right, 3 down, 4 up.",
    "action_probabilities": "JSON-encoded softmax probabilities in action-index order.",
    "action_entropy": "Normalized Shannon entropy of the action probability vector.",
    "decision_confidence": "Top action probability adjusted by epistemic and coordination uncertainty.",
    "uncertainty_score": "Weighted aggregate of entropy, margin uncertainty, epistemic, and coordination uncertainty.",
    "epistemic_uncertainty": "Weighted missing-landmark, sensor-noise, and stale-belief estimate.",
    "coordination_uncertainty": "Risk estimate from target contention and nearby peers.",
    "decision_reason": "Rule emitted by the rule-based decision module for its chosen action.",
    "comm_decision_sent": "Whether the strategy requested one or more transmissions on this step.",
    "comm_decision_reason": "Recorded trigger or silence explanation from the policy.",
    "influenced_by_messages": "Whether any messages received on this step changed the action or target counterfactually.",
    "message_id": "Unique transmission identifier within the generated dataset.",
    "message_type": "Protocol type: SHARE, REQUEST, or ALERT.",
    "message_content": "JSON payload actually serialized for this transmission.",
    "payload_bytes": "Serialized payload size used by the communication cost model.",
    "communication_trigger": "Policy trigger that generated the transmission.",
    "uncertainty_at_transmission": "Sender uncertainty score when the message was emitted.",
    "delivered": "Whether the channel delivered the attempted message.",
    "influenced_decision": "Counterfactual influence flag assigned to this delivered message.",
    "message_cost": "Configured base cost plus payload byte cost.",
    "total_episode_reward": "Sum of environment rewards over all agents and steps.",
    "average_agent_reward": "Mean episode reward over agents.",
    "completion_time": "Episode length when success occurred, otherwise the configured maximum cycle count.",
    "final_landmark_coverage": "Fraction of landmarks covered at the end of the episode.",
    "total_collisions": "Total pairwise collisions summed over episode steps.",
    "collision_frequency": "Pairwise collision count summed over steps, divided by episode length.",
    "total_conflicts": "Total target contention events summed over episode steps.",
    "conflict_frequency": "Target contention count summed over steps, divided by episode length.",
    "total_messages_attempted": "Count of message transmissions (one sender-to-receiver transmission each).",
    "total_messages_delivered": "Count of transmissions delivered by the channel.",
    "messages_share": "Number of SHARE transmissions.",
    "messages_request": "Number of REQUEST transmissions.",
    "messages_alert": "Number of ALERT transmissions.",
    "total_communication_cost": "Sum of attempted message costs.",
    "message_influence_rate": "Influenced delivered-message count divided by delivered messages.",
    "coordination_efficiency": "Configured weighted score combining coverage, speed, safety, and communication parsimony.",
}


class DashboardService:
    """Loads real project records and invokes the existing episode runner for live runs."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()
        self.dataset_dir = self.project_root / "data" / "processed" / "full_dataset"
        self.results_dir = self.project_root / "results"
        with (self.project_root / "config" / "environment.yaml").open(
            "r", encoding="utf-8"
        ) as handle:
            self.environment_yaml = yaml.safe_load(handle)
        with (self.project_root / "config" / "communication.yaml").open(
            "r", encoding="utf-8"
        ) as handle:
            self.communication_yaml = yaml.safe_load(handle)

        self.strategies = list(
            self.communication_yaml["communication"]["strategies"]
        )
        self.observation_modes = list(
            self.environment_yaml["observation_modes"].keys()
        )
        self.scenarios = list(
            self.environment_yaml["scenario_types"]
        )
        self.communication_config = CommunicationConfig.from_yaml(
            self.project_root / "config" / "communication.yaml"
        )
        episode_table = arrow_dataset.dataset(
            self._parquet_path(self.dataset_dir, "episodes"), format="parquet"
        )
        scenario_counts = episode_table.to_table(
            columns=["observation_mode", "scenario_type"]
        ).to_pandas()
        self.scenario_observation_cells = (
            scenario_counts.groupby(["observation_mode", "scenario_type"])
            .size()
            .to_dict()
        )

    @staticmethod
    def _parquet_path(directory: Path, table_name: str) -> Path:
        path = directory / f"{table_name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Required project data file is missing: {path}")
        return path

    @staticmethod
    def _read_table(
        path: Path,
        columns: list[str] | None = None,
        episode_id: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = [("episode_id", "=", episode_id)] if episode_id is not None else None
        return parquet.read_table(path, columns=columns, filters=filters).to_pylist()

    @staticmethod
    def _json_value(value: Any) -> Any:
        if isinstance(value, str):
            return json.loads(value)
        return value

    @staticmethod
    def _number(value: Any) -> float:
        return float(value)

    @staticmethod
    def _is_success(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() == "true"
        return bool(value)

    def _aggregate(
        self,
        rows: list[dict[str, Any]],
        group_field: str | None = None,
    ) -> list[dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if group_field is None:
            groups["all"] = rows
        else:
            for row in rows:
                groups[str(row[group_field])].append(row)

        result: list[dict[str, Any]] = []
        for key, group in sorted(groups.items()):
            if not group:
                continue
            result.append(
                {
                    "group": key,
                    "episode_count": len(group),
                    "success_rate": mean(
                        1.0 if self._is_success(row["task_success"]) else 0.0
                        for row in group
                    ),
                    "mean_reward": mean(
                        self._number(row["total_episode_reward"]) for row in group
                    ),
                    "collision_rate": mean(
                        self._number(row["collision_frequency"]) for row in group
                    ),
                    "messages_per_episode": mean(
                        self._number(row["total_messages_attempted"]) for row in group
                    ),
                    "communication_cost": mean(
                        self._number(row["total_communication_cost"]) for row in group
                    ),
                    "coordination_efficiency": mean(
                        self._number(row["coordination_efficiency"]) for row in group
                    ),
                }
            )
        return result

    def analytics(
        self,
        observation_mode: str = "all",
        scenario_type: str = "all",
        split: str = "all",
        source: str = "full_dataset",
    ) -> dict[str, Any]:
        if observation_mode != "all" and observation_mode not in self.observation_modes:
            raise ValueError(f"Unknown observation mode: {observation_mode}")
        if scenario_type != "all" and scenario_type not in self.scenarios:
            raise ValueError(f"Unknown scenario: {scenario_type}")
        if split not in {"all", "calibration", "validation", "test"}:
            raise ValueError(f"Unknown dataset split: {split}")
        if source not in {"full_dataset", "matched_test"}:
            raise ValueError(f"Unknown comparison data source: {source}")

        table_names = {
            "episodes": "episodes",
            "observations": "agent_observations",
            "decisions": "agent_decisions",
            "communications": "communication_events",
            "outcomes": "episode_outcomes",
        }
        counts = {
            label: int(
                parquet.ParquetFile(
                    self._parquet_path(self.dataset_dir, table_name)
                ).metadata.num_rows
            )
            for label, table_name in table_names.items()
        }
        matched_path = self._parquet_path(
            self.results_dir, "matched_experiment_outcomes"
        )
        counts["matched_test_episodes"] = int(
            parquet.ParquetFile(matched_path).metadata.num_rows
        )
        outcomes = self._read_table(
            self._parquet_path(self.dataset_dir, "episode_outcomes")
        )
        successful = sum(self._is_success(row["task_success"]) for row in outcomes)
        counts["successful_episodes"] = int(successful)
        counts["failed_episodes"] = len(outcomes) - int(successful)

        if source == "matched_test":
            comparison_path = self._parquet_path(
                self.results_dir, "matched_experiment_outcomes"
            )
            comparison_rows = self._read_table(comparison_path)
            source_description = (
                "Matched-seed test experiments in results/matched_experiment_outcomes.parquet"
            )
        else:
            comparison_rows = outcomes
            source_description = (
                "All generated episodes in data/processed/full_dataset/episode_outcomes.parquet"
            )

        filtered_rows = [
            row
            for row in comparison_rows
            if (observation_mode == "all" or row["observation_mode"] == observation_mode)
            and (scenario_type == "all" or row["scenario_type"] == scenario_type)
            and (split == "all" or row["split"] == split)
        ]
        mode_rows = [
            row
            for row in comparison_rows
            if (scenario_type == "all" or row["scenario_type"] == scenario_type)
            and (split == "all" or row["split"] == split)
        ]
        scenario_rows = [
            row
            for row in comparison_rows
            if (observation_mode == "all" or row["observation_mode"] == observation_mode)
            and (split == "all" or row["split"] == split)
        ]

        episodes = self._read_table(
            self._parquet_path(self.dataset_dir, "episodes"),
            columns=[
                "episode_id",
                "communication_strategy",
                "observation_mode",
                "scenario_type",
                "split",
            ],
        )
        episode_examples = [
            {
                "episode_id": row["episode_id"],
                "strategy": row["communication_strategy"],
                "observation_mode": row["observation_mode"],
                "scenario": row["scenario_type"],
                "split": row["split"],
            }
            for row in episodes[:40]
        ]

        return {
            "dataset": {
                **counts,
                "successful_episodes": int(successful),
                "failed_episodes": len(outcomes) - int(successful),
                "source": str(self.dataset_dir.relative_to(self.project_root)),
            },
            "comparison": {
                "source": source,
                "source_description": source_description,
                "filtered_episode_count": len(filtered_rows),
                "strategy_summary": self._aggregate(
                    filtered_rows, "communication_strategy"
                ),
                "observation_summary": self._aggregate(
                    mode_rows, "observation_mode"
                ),
                "scenario_summary": self._aggregate(
                    scenario_rows, "scenario_type"
                ),
                "scenario_observation_cells": [
                    {
                        "observation_mode": mode,
                        "scenario_type": scenario,
                        "episode_count": int(count),
                    }
                    for (mode, scenario), count in sorted(
                        self.scenario_observation_cells.items()
                    )
                ],
                "scenario_mode_crossed": (
                    len(self.scenario_observation_cells)
                    == len(self.observation_modes) * len(self.scenarios)
                ),
            },
            "selection": {
                "observation_mode": observation_mode,
                "scenario_type": scenario_type,
                "split": split,
            },
            "options": {
                "strategies": self.strategies,
                "observation_modes": self.observation_modes,
                "scenarios": self.scenarios,
            },
            "communication_config": {
                "periodic_interval": self.communication_config.periodic_interval,
                "uncertainty_threshold": self.communication_config.uncertainty_threshold,
                "confidence_threshold": self.communication_config.confidence_threshold,
                "collision_risk_distance": self.communication_config.collision_risk_distance,
                "conflict_distance_margin": self.communication_config.conflict_distance_margin,
                "observation_change_threshold": (
                    self.communication_config.observation_change_threshold
                ),
                "min_known_landmarks": self.communication_config.min_known_landmarks,
                "cooldown_steps": self.communication_config.cooldown_steps,
                "target_change_triggers_share": (
                    self.communication_config.target_change_triggers_share
                ),
            },
            "episode_examples": episode_examples,
        }

    def dataset_records(
        self,
        table_name: str,
        limit: int = 25,
        offset: int = 0,
        strategy: str = "all",
        observation_mode: str = "all",
        scenario_type: str = "all",
        episode_id: str = "",
    ) -> dict[str, Any]:
        if table_name not in TABLE_FILES:
            raise ValueError(f"Unknown dataset table: {table_name}")
        if not 1 <= limit <= 100:
            raise ValueError("Page size must be between 1 and 100.")
        if not 0 <= offset <= 1_000_000:
            raise ValueError("Page offset must be between 0 and 1000000.")
        if strategy != "all" and strategy not in self.strategies:
            raise ValueError(f"Unknown communication strategy: {strategy}")
        if observation_mode != "all" and observation_mode not in self.observation_modes:
            raise ValueError(f"Unknown observation mode: {observation_mode}")
        if scenario_type != "all" and scenario_type not in self.scenarios:
            raise ValueError(f"Unknown scenario: {scenario_type}")
        episode_id = episode_id.strip()
        if len(episode_id) > 128:
            raise ValueError("Episode ID must be 128 characters or fewer.")

        path = self._parquet_path(
            self.dataset_dir, TABLE_FILES[table_name]
        )
        schema = parquet.read_schema(path)
        dataset = arrow_dataset.dataset(path, format="parquet")
        requested_filters = {
            "communication_strategy": strategy,
            "observation_mode": observation_mode,
            "scenario_type": scenario_type,
            "episode_id": episode_id or "all",
        }
        episode_filter = None
        for field_name, value in (
            ("communication_strategy", strategy),
            ("observation_mode", observation_mode),
            ("scenario_type", scenario_type),
        ):
            if value == "all":
                continue
            clause = arrow_dataset.field(field_name) == value
            episode_filter = (
                clause
                if episode_filter is None
                else episode_filter & clause
            )
        filter_expression = None
        no_matching_episodes = False
        if episode_filter is not None:
            episode_dataset = arrow_dataset.dataset(
                self._parquet_path(self.dataset_dir, "episodes"),
                format="parquet",
            )
            matching_ids = (
                episode_dataset.to_table(
                    columns=["episode_id"],
                    filter=episode_filter,
                )
                .column("episode_id")
                .to_pylist()
            )
            if matching_ids:
                filter_expression = arrow_dataset.field("episode_id").isin(
                    matching_ids
                )
            else:
                no_matching_episodes = True
        if episode_id:
            exact_episode_filter = arrow_dataset.field("episode_id") == episode_id
            filter_expression = (
                exact_episode_filter
                if filter_expression is None
                else filter_expression & exact_episode_filter
            )

        total_rows = (
            0
            if no_matching_episodes
            else int(dataset.count_rows(filter=filter_expression))
        )
        rows: list[dict[str, Any]] = []
        remaining_offset = offset
        if remaining_offset < total_rows:
            scanner = dataset.scanner(
                columns=schema.names,
                filter=filter_expression,
                batch_size=1024,
                use_threads=True,
            )
            for batch in scanner.to_batches():
                if remaining_offset >= batch.num_rows:
                    remaining_offset -= batch.num_rows
                    continue
                start = remaining_offset
                remaining_offset = 0
                take = min(limit - len(rows), batch.num_rows - start)
                rows.extend(batch.slice(start, take).to_pylist())
                if len(rows) >= limit:
                    break

        json_columns = {
            "action_probabilities",
            "decision_features",
            "experimental_configuration",
            "local_env_summary",
            "message_content",
            "observation_vector",
        }
        for row in rows:
            for column in json_columns:
                if column in row and isinstance(row[column], str):
                    try:
                        row[column] = json.loads(row[column])
                    except json.JSONDecodeError:
                        LOGGER.warning(
                            "Could not decode JSON in %s.%s for episode %s",
                            table_name,
                            column,
                            row.get("episode_id"),
                        )

        return {
            "table": table_name,
            "total_rows": total_rows,
            "limit": limit,
            "offset": offset,
            "filters": requested_filters,
            "columns": [
                {
                    "name": field.name,
                    "type": str(field.type),
                    "description": COLUMN_DESCRIPTIONS.get(
                        field.name, "Recorded project field; see dataset/feature_definitions.md."
                    ),
                }
                for field in schema
            ],
            "rows": rows,
        }

    def historical_episode(self, episode_id: str) -> dict[str, Any]:
        episode_rows = self._read_table(
            self._parquet_path(self.dataset_dir, "episodes"),
            episode_id=episode_id,
        )
        if not episode_rows:
            raise LookupError(f"Episode not found in the full dataset: {episode_id}")

        episode = episode_rows[0]
        outcome_rows = self._read_table(
            self._parquet_path(self.dataset_dir, "episode_outcomes"),
            episode_id=episode_id,
        )
        if not outcome_rows:
            raise LookupError(f"Episode outcome is missing: {episode_id}")
        decisions = self._read_table(
            self._parquet_path(self.dataset_dir, "agent_decisions"),
            episode_id=episode_id,
        )
        observations = self._read_table(
            self._parquet_path(self.dataset_dir, "agent_observations"),
            episode_id=episode_id,
        )
        communications = self._read_table(
            self._parquet_path(self.dataset_dir, "communication_events"),
            episode_id=episode_id,
        )

        observations_by_step: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
        for observation in observations:
            observations_by_step[int(observation["timestep"])][
                observation["agent_id"]
            ] = observation
        decisions_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for decision in decisions:
            decisions_by_step[int(decision["timestep"])].append(decision)
        communications_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for message in communications:
            timestep = int(message["timestep"])
            message["message_content"] = self._json_value(
                message["message_content"]
            )
            communications_by_step[timestep].append(message)

        known_landmarks: dict[str, list[float]] = {}
        frames: list[dict[str, Any]] = []
        for timestep in sorted(decisions_by_step):
            observations_at_step = observations_by_step.get(timestep, {})
            for observation in observations_at_step.values():
                summary = self._json_value(observation["local_env_summary"])
                vector = self._json_value(observation["observation_vector"])
                for landmark_idx in summary.get("visible_lm_indices", []):
                    start = 4 + 2 * int(landmark_idx)
                    known_landmarks[str(landmark_idx)] = [
                        float(observation["obs_pos_x"]) + float(vector[start]),
                        float(observation["obs_pos_y"]) + float(vector[start + 1]),
                    ]

            agents_at_step: dict[str, dict[str, Any]] = {}
            for decision in decisions_by_step[timestep]:
                agent_id = decision["agent_id"]
                observation = observations_at_step.get(agent_id)
                local_summary = (
                    self._json_value(observation["local_env_summary"])
                    if observation is not None
                    else {}
                )
                probabilities = self._json_value(
                    decision["action_probabilities"]
                )
                sorted_probabilities = sorted(
                    (float(value) for value in probabilities), reverse=True
                )
                margin = (
                    sorted_probabilities[0] - sorted_probabilities[1]
                    if len(sorted_probabilities) >= 2
                    else 0.0
                )
                features = self._json_value(decision["decision_features"])
                position = [
                    float(decision["agent_pos_x_true"]),
                    float(decision["agent_pos_y_true"]),
                ]
                agents_at_step[agent_id] = {
                    "position": position,
                    "observation": {
                        "position": (
                            [float(observation["obs_pos_x"]), float(observation["obs_pos_y"])]
                            if observation is not None
                            else None
                        ),
                        "velocity": (
                            [float(observation["obs_vel_x"]), float(observation["obs_vel_y"])]
                            if observation is not None
                            else None
                        ),
                        "visible_landmark_indices": local_summary.get(
                            "visible_lm_indices", []
                        ),
                        "visible_agent_ids": local_summary.get(
                            "visible_peer_ids", []
                        ),
                        "visible_landmarks_count": (
                            int(observation["visible_landmarks_count"])
                            if observation is not None
                            else 0
                        ),
                        "visible_agents_count": (
                            int(observation["visible_agents_count"])
                            if observation is not None
                            else 0
                        ),
                        "noise_std": (
                            float(observation["observation_noise_std"])
                            if observation is not None
                            else 0.0
                        ),
                    },
                    "belief": {
                        "known_landmarks_count": int(
                            observation["known_landmarks_belief_count"]
                        )
                        if observation is not None
                        else None,
                        "details_available": False,
                    },
                    "decision": {
                        "selected_action": int(decision["selected_action"]),
                        "action_probabilities": [
                            float(value) for value in probabilities
                        ],
                        "decision_margin": margin,
                        "decision_confidence": float(
                            decision["decision_confidence"]
                        ),
                        "uncertainty_score": float(decision["uncertainty_score"]),
                        "uncertainty_details": {
                            "action_entropy": float(decision["action_entropy"]),
                            "epistemic_uncertainty": float(
                                decision["epistemic_uncertainty"]
                            ),
                            "coordination_uncertainty": float(
                                decision["coordination_uncertainty"]
                            ),
                        },
                        "decision_reason": decision["decision_reason"],
                        "intended_landmark_idx": features.get(
                            "intended_landmark_idx"
                        ),
                        "intended_target_pos": None,
                        "intended_target_dist": features.get(
                            "intended_target_dist"
                        ),
                        "known_landmarks_count": int(
                            observation["known_landmarks_belief_count"]
                        )
                        if observation is not None
                        else None,
                        "action_without_messages": None,
                        "influenced_by_messages": self._is_success(
                            decision["influenced_by_messages"]
                        ),
                    },
                    "communication_decision": {
                        "should_communicate": self._is_success(
                            decision["comm_decision_sent"]
                        ),
                        "reason": decision["comm_decision_reason"],
                    },
                }

            for agent in agents_at_step.values():
                target_idx = agent["decision"]["intended_landmark_idx"]
                if target_idx is not None:
                    agent["decision"]["intended_target_pos"] = known_landmarks.get(
                        str(target_idx)
                    )

            step_decisions = decisions_by_step[timestep]
            frames.append(
                {
                    "timestep": timestep,
                    "positions": {
                        agent_id: record["position"]
                        for agent_id, record in agents_at_step.items()
                    },
                    "landmarks": dict(known_landmarks),
                    "coverage_ratio": float(
                        step_decisions[0]["landmark_coverage_ratio"]
                    ),
                    "collisions": sum(
                        int(record["step_collisions_agent"])
                        for record in step_decisions
                    )
                    // 2,
                    "agents": agents_at_step,
                    "communication_events": sorted(
                        communications_by_step.get(timestep, []),
                        key=lambda message: (
                            message["sender_agent"],
                            message["receiver_agent"],
                            message["message_type"],
                        ),
                    ),
                }
            )

        return {
            "source": "historical_dataset",
            "episode": episode,
            "outcome": outcome_rows[0],
            "frames": frames,
            "communication_event_count": len(communications),
            "belief_details_available": False,
        }

    def _validated_live_options(
        self, payload: dict[str, Any]
    ) -> tuple[str, str, str, int, MPEEnvironmentConfig]:
        strategy = payload.get("strategy")
        observation_mode = payload.get("observation_mode")
        scenario_type = payload.get("scenario_type")
        seed = payload.get("seed", 42)
        if strategy not in self.strategies:
            raise ValueError(f"Unknown communication strategy: {strategy}")
        if observation_mode not in self.observation_modes:
            raise ValueError(f"Unknown observation mode: {observation_mode}")
        if scenario_type not in self.scenarios:
            raise ValueError(f"Unknown scenario: {scenario_type}")
        if type(seed) is not int:
            raise ValueError("Simulation seed must be an integer.")

        env_config = MPEEnvironmentConfig.from_yaml(
            self.project_root / "config" / "environment.yaml",
            observation_mode=observation_mode,
        )
        return strategy, observation_mode, scenario_type, seed, env_config

    def run_live_episode(self, payload: dict[str, Any]) -> dict[str, Any]:
        strategy, _, scenario_type, seed, env_config = (
            self._validated_live_options(payload)
        )
        result = run_simulation_episode(
            episode_id=f"dashboard_{strategy}_{seed}",
            seed=seed,
            strategy_name=strategy,
            env_config=env_config,
            comm_config=self.communication_config,
            scenario_type=scenario_type,
            split="visualization",
            include_simulation_frames=True,
        )
        return {
            "source": "live_simulation",
            "episode": result.episode_record,
            "outcome": result.outcome_record,
            "frames": result.simulation_frames,
            "communication_event_count": len(result.communication_records),
            "belief_details_available": True,
        }

    def run_matched_comparison(self, payload: dict[str, Any]) -> dict[str, Any]:
        strategy, observation_mode, scenario_type, seed, env_config = (
            self._validated_live_options(
                {
                    **payload,
                    "strategy": self.strategies[0],
                }
            )
        )
        del strategy
        summaries = []
        for comparison_strategy in self.strategies:
            result = run_simulation_episode(
                episode_id=f"dashboard_matched_{comparison_strategy}_{seed}",
                seed=seed,
                strategy_name=comparison_strategy,
                env_config=env_config,
                comm_config=self.communication_config,
                scenario_type=scenario_type,
                split="visualization_matched",
            )
            messages_by_step: dict[int, int] = defaultdict(int)
            for message in result.communication_records:
                messages_by_step[int(message["timestep"])] += 1
            summaries.append(
                {
                    "strategy": comparison_strategy,
                    "outcome": result.outcome_record,
                    "messages_by_timestep": [
                        messages_by_step.get(timestep, 0)
                        for timestep in range(result.episode_record["episode_length"])
                    ],
                    "communication_decisions_by_timestep": [
                        {
                            "timestep": int(decision["timestep"]),
                            "agent_id": decision["agent_id"],
                            "should_communicate": bool(
                                decision["should_communicate"]
                            ),
                            "reason": decision["reason"],
                        }
                        for decision in result.comm_decision_logs
                    ],
                }
            )
        return {
            "source": "live_matched_simulations",
            "seed": seed,
            "observation_mode": observation_mode,
            "scenario_type": scenario_type,
            "strategies": summaries,
        }


def _handler_for(service: DashboardService) -> type[BaseHTTPRequestHandler]:
    class DashboardRequestHandler(BaseHTTPRequestHandler):
        server_version = "ResearchDashboard/1.0"

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            request = urlparse(self.path)
            parameters = parse_qs(request.query)
            try:
                if request.path == "/":
                    html = HTML_PATH.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(html)
                    return

                if request.path == "/api/analytics":
                    response = service.analytics(
                        observation_mode=parameters.get(
                            "observation_mode", ["all"]
                        )[0],
                        scenario_type=parameters.get("scenario_type", ["all"])[0],
                        split=parameters.get("split", ["all"])[0],
                        source=parameters.get("source", ["full_dataset"])[0],
                    )
                    self._send_json(200, response)
                    return

                if request.path == "/api/episode":
                    episode_id = parameters.get("episode_id", [""])[0].strip()
                    if not episode_id:
                        self._send_json(
                            400, {"error": "episode_id is required."}
                        )
                        return
                    self._send_json(
                        200, service.historical_episode(episode_id)
                    )
                    return

                if request.path == "/api/records":
                    response = service.dataset_records(
                        table_name=parameters.get("table", ["episodes"])[0],
                        limit=int(parameters.get("limit", ["25"])[0]),
                        offset=int(parameters.get("offset", ["0"])[0]),
                        strategy=parameters.get("strategy", ["all"])[0],
                        observation_mode=parameters.get(
                            "observation_mode", ["all"]
                        )[0],
                        scenario_type=parameters.get(
                            "scenario_type", ["all"]
                        )[0],
                        episode_id=parameters.get("episode_id", [""])[0],
                    )
                    self._send_json(200, response)
                    return

                self._send_json(404, {"error": "Route not found."})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except LookupError as exc:
                self._send_json(404, {"error": str(exc)})
            except FileNotFoundError as exc:
                self._send_json(503, {"error": str(exc)})
            except Exception:
                LOGGER.exception("Dashboard GET request failed for %s", self.path)
                self._send_json(
                    500,
                    {"error": "Request failed. Check the dashboard server log."},
                )

        def do_POST(self) -> None:
            request_path = urlparse(self.path).path
            if request_path not in {"/api/simulate", "/api/compare"}:
                self._send_json(404, {"error": "Route not found."})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0 or content_length > 32_768:
                    raise ValueError("Request body must be between 1 and 32768 bytes.")
                payload = json.loads(self.rfile.read(content_length))
                if not isinstance(payload, dict):
                    raise ValueError("Simulation request must be a JSON object.")
                if request_path == "/api/compare":
                    result = service.run_matched_comparison(payload)
                else:
                    result = service.run_live_episode(payload)
                self._send_json(200, result)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                self._send_json(400, {"error": f"Invalid JSON request: {exc}"})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except FileNotFoundError as exc:
                self._send_json(503, {"error": str(exc)})
            except Exception:
                LOGGER.exception("Dashboard simulation request failed")
                self._send_json(
                    500,
                    {"error": "Simulation failed. Check the dashboard server log."},
                )

        def log_message(self, format_string: str, *args: Any) -> None:
            LOGGER.info("%s - %s", self.address_string(), format_string % args)

    return DashboardRequestHandler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch the local decentralized multi-agent research dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    server = ThreadingHTTPServer(
        (args.host, args.port), _handler_for(DashboardService())
    )
    print(f"Research dashboard running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop the local server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nResearch dashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
