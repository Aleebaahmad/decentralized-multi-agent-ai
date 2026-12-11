"""Decentralized environment wrapper with external ground-truth evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from environment.mpe_environment import MPEEnvironmentConfig, create_simple_spread_env


CAPTURE_RADIUS: float = 0.1


@dataclass
class GroundTruthStepMetrics:
    """Ground-truth state captured strictly for logging and evaluation, never given to agents."""

    agent_positions: dict[str, list[float]]
    landmark_positions: dict[str, list[float]]
    nearest_landmark_dists: dict[str, float]
    assigned_landmark_dists: dict[str, float]
    landmark_min_dists: list[float]
    covered_landmarks_count: int
    landmark_coverage_ratio: float
    pairwise_collisions: int
    agent_collision_counts: dict[str, int]
    coordination_conflicts: int
    all_landmarks_covered: bool


class EnvironmentWrapper:
    """Wraps MPE2 simple_spread_v4 and isolates agent observations from global state."""

    VALID_SCENARIOS = (
        "standard_uniform",
        "clustered_agents",
        "clustered_landmarks",
        "symmetric_conflict",
    )

    def __init__(self, config: MPEEnvironmentConfig) -> None:
        self.config = config
        self.env = create_simple_spread_env(config)
        self.current_step: int = 0
        self.current_seed: int | None = None
        self.scenario_type: str = "standard_uniform"
        self.agent_ids: list[str] = []

    def reset(
        self,
        seed: int,
        scenario_type: str = "standard_uniform",
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset environment deterministically and optionally apply initial spatial layout."""
        if scenario_type not in self.VALID_SCENARIOS:
            raise ValueError(
                f"Invalid scenario_type '{scenario_type}'. "
                f"Valid options: {self.VALID_SCENARIOS}"
            )

        self.current_seed = int(seed)
        self.scenario_type = scenario_type
        self.current_step = 0

        observations, infos = self.env.reset(seed=self.current_seed)
        self.agent_ids = list(self.env.agents)

        if scenario_type != "standard_uniform":
            self._apply_initial_scenario(scenario_type, seed=self.current_seed)
            observations = self._recompute_observations()

        return observations, infos

    def _apply_initial_scenario(self, scenario_type: str, seed: int) -> None:
        """Adjust initial positions at t=0 without altering physics or rewards."""
        rng = np.random.default_rng(seed + 10_000)
        world = self.env.unwrapped.world

        if scenario_type == "clustered_agents":
            center = rng.uniform(-0.35, 0.35, size=2)
            for idx, agent in enumerate(world.agents):
                angle = (2.0 * np.pi * idx) / max(1, len(world.agents))
                offset = np.array([np.cos(angle), np.sin(angle)]) * 0.22
                jitter = rng.uniform(-0.05, 0.05, size=2)
                agent.state.p_pos = np.clip(center + offset + jitter, -0.95, 0.95)
                agent.state.p_vel = np.zeros(world.dim_p, dtype=np.float64)

        elif scenario_type == "clustered_landmarks":
            center = rng.uniform(-0.4, 0.4, size=2)
            for idx, landmark in enumerate(world.landmarks):
                angle = (2.0 * np.pi * idx) / max(1, len(world.landmarks))
                offset = np.array([np.cos(angle), np.sin(angle)]) * 0.35
                jitter = rng.uniform(-0.06, 0.06, size=2)
                landmark.state.p_pos = np.clip(center + offset + jitter, -0.95, 0.95)

        elif scenario_type == "symmetric_conflict":
            # Two agents positioned equidistantly from a shared central landmark,
            # while a third landmark sits further away on the opposite side.
            center = rng.uniform(-0.15, 0.15, size=2)
            if len(world.landmarks) >= 3 and len(world.agents) >= 3:
                world.landmarks[0].state.p_pos = center + np.array([0.0, 0.35])
                world.landmarks[1].state.p_pos = center + np.array([0.75, 0.35])
                world.landmarks[2].state.p_pos = center + np.array([-0.75, -0.55])

                world.agents[0].state.p_pos = center + np.array([-0.32, -0.25])
                world.agents[1].state.p_pos = center + np.array([0.32, -0.25])
                world.agents[2].state.p_pos = center + np.array([0.0, -0.80])
                for agent in world.agents:
                    agent.state.p_vel = np.zeros(world.dim_p, dtype=np.float64)

    def _recompute_observations(self) -> dict[str, np.ndarray]:
        """Recompute float32 MPE2 observations after initial scenario placement."""
        raw_env = self.env.unwrapped
        return {
            agent_id: raw_env.scenario.observation(
                raw_env.world.agents[raw_env._index_map[agent_id]],
                raw_env.world,
            ).astype(np.float32)
            for agent_id in self.agent_ids
        }

    def step(
        self,
        actions: dict[str, int],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, Any],
    ]:
        """Advance the parallel MPE2 environment by one timestep."""
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        self.current_step += 1
        return observations, rewards, terminations, truncations, infos

    @property
    def active_agents(self) -> list[str]:
        """Return currently active agent identifiers."""
        return list(self.env.agents)

    def get_ground_truth_metrics(
        self,
        intended_targets: dict[str, np.ndarray | None] | None = None,
    ) -> GroundTruthStepMetrics:
        """Compute ground-truth coordination metrics strictly for external evaluation."""
        world = self.env.unwrapped.world
        agents = world.agents
        landmarks = world.landmarks

        agent_positions = {
            agent.name: [float(agent.state.p_pos[0]), float(agent.state.p_pos[1])]
            for agent in agents
        }
        landmark_positions = {
            lm.name: [float(lm.state.p_pos[0]), float(lm.state.p_pos[1])]
            for lm in landmarks
        }

        lm_pos_array = np.array([lm.state.p_pos for lm in landmarks], dtype=np.float64)
        agent_pos_array = np.array([ag.state.p_pos for ag in agents], dtype=np.float64)

        # Pairwise agent-landmark distance matrix: shape (num_agents, num_landmarks)
        diff_al = agent_pos_array[:, None, :] - lm_pos_array[None, :, :]
        dist_al = np.linalg.norm(diff_al, axis=-1)

        landmark_min_dists = [float(d) for d in np.min(dist_al, axis=0)]
        covered_landmarks_count = sum(1 for d in landmark_min_dists if d < CAPTURE_RADIUS)
        num_landmarks = len(landmarks)
        landmark_coverage_ratio = (
            float(covered_landmarks_count) / float(num_landmarks)
            if num_landmarks > 0
            else 0.0
        )

        nearest_landmark_dists: dict[str, float] = {}
        assigned_landmark_dists: dict[str, float] = {}
        target_claims: list[int] = []

        for idx, agent in enumerate(agents):
            nearest_idx = int(np.argmin(dist_al[idx]))
            nearest_dist = float(dist_al[idx, nearest_idx])
            nearest_landmark_dists[agent.name] = nearest_dist

            target_pos = None
            if intended_targets is not None:
                target_pos = intended_targets.get(agent.name)

            if target_pos is not None:
                assigned_dist = float(np.linalg.norm(agent.state.p_pos - target_pos))
                assigned_landmark_dists[agent.name] = assigned_dist
                # Match intended target to nearest true landmark for conflict counting
                claim_idx = int(
                    np.argmin(np.linalg.norm(lm_pos_array - target_pos[None, :], axis=-1))
                )
                target_claims.append(claim_idx)
            else:
                assigned_landmark_dists[agent.name] = nearest_dist
                target_claims.append(nearest_idx)

        # Count landmarks targeted by >= 2 agents simultaneously
        coordination_conflicts = 0
        for lm_idx in range(num_landmarks):
            claimants = sum(1 for claim in target_claims if claim == lm_idx)
            if claimants > 1:
                coordination_conflicts += claimants - 1

        # Pairwise collisions matching MPE2 Scenario.is_collision
        pairwise_collisions = 0
        agent_collision_counts = {agent.name: 0 for agent in agents}
        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                dist_aa = float(np.linalg.norm(agents[i].state.p_pos - agents[j].state.p_pos))
                min_sep = float(agents[i].size + agents[j].size)
                if dist_aa < min_sep:
                    pairwise_collisions += 1
                    agent_collision_counts[agents[i].name] += 1
                    agent_collision_counts[agents[j].name] += 1

        return GroundTruthStepMetrics(
            agent_positions=agent_positions,
            landmark_positions=landmark_positions,
            nearest_landmark_dists=nearest_landmark_dists,
            assigned_landmark_dists=assigned_landmark_dists,
            landmark_min_dists=landmark_min_dists,
            covered_landmarks_count=covered_landmarks_count,
            landmark_coverage_ratio=landmark_coverage_ratio,
            pairwise_collisions=pairwise_collisions,
            agent_collision_counts=agent_collision_counts,
            coordination_conflicts=coordination_conflicts,
            all_landmarks_covered=(covered_landmarks_count == num_landmarks),
        )

    def close(self) -> None:
        """Close the underlying PettingZoo environment."""
        self.env.close()
