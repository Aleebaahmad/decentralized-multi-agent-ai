"""Base classes and observation/belief structures for decentralized autonomous agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ProcessedObservation:
    """Structured representation of a single agent's local observation."""

    raw_observation: np.ndarray
    perceived_observation: np.ndarray
    self_vel: np.ndarray
    self_pos: np.ndarray
    visible_landmarks: list[dict[str, Any]]
    visible_agents: list[dict[str, Any]]
    obs_noise_std: float
    observation_change_magnitude: float


@dataclass
class WorldBelief:
    """Agent-local decentralized belief state updated from local sensing and delivered messages."""

    known_landmarks: dict[int, dict[str, Any]] = field(default_factory=dict)
    peer_beliefs: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_requests: list[dict[str, Any]] = field(default_factory=list)
    received_alerts: list[dict[str, Any]] = field(default_factory=list)

    def prune_stale(self, current_step: int, ttl_steps: int) -> None:
        """Expire stale peer claims and old alerts beyond TTL."""
        stale_peers = [
            peer_id
            for peer_id, info in self.peer_beliefs.items()
            if current_step - int(info.get("last_updated_step", -1)) > ttl_steps
        ]
        for peer_id in stale_peers:
            del self.peer_beliefs[peer_id]

        self.received_alerts = [
            alert
            for alert in self.received_alerts
            if current_step - int(alert.get("timestep", -1)) <= 2
        ]
        self.pending_requests = [
            req
            for req in self.pending_requests
            if current_step - int(req.get("timestep", -1)) <= 1
        ]


@dataclass
class AgentStepResult:
    """Complete record of one agent's perception, uncertainty, and decision at timestep t."""

    agent_id: str
    timestep: int
    processed_obs: ProcessedObservation
    selected_action: int
    previous_action: int | None
    action_probabilities: list[float]
    decision_confidence: float
    uncertainty_score: float
    uncertainty_details: dict[str, Any]
    decision_reason: str
    decision_features: dict[str, Any]
    intended_target_pos: np.ndarray | None
    intended_landmark_idx: int | None
    intended_target_dist: float | None
    known_landmarks_count: int
    action_without_messages: int
    influenced_by_messages: bool
    influencing_message_ids: list[str] = field(default_factory=list)


class ObservationProcessor:
    """Parses raw MPE2 Simple Spread observations into local features without leaking global state."""

    def __init__(
        self,
        agent_id: str,
        all_agent_ids: list[str],
        num_landmarks: int = 3,
        sensing_radius: float | None = None,
        obs_noise_std: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.agent_id = agent_id
        self.other_agent_ids = [aid for aid in all_agent_ids if aid != agent_id]
        self.num_landmarks = num_landmarks
        self.sensing_radius = sensing_radius
        self.obs_noise_std = float(obs_noise_std)
        self._rng = np.random.default_rng(seed)
        self._prev_perceived_obs: np.ndarray | None = None

    def reset(self, seed: int) -> None:
        """Reset per-episode RNG and history."""
        self._rng = np.random.default_rng(seed)
        self._prev_perceived_obs = None

    def process(
        self,
        raw_obs: np.ndarray,
        belief: WorldBelief,
        timestep: int,
    ) -> ProcessedObservation:
        """Parse raw 18-D MPE2 vector, apply local sensor noise, and update local landmark memory."""
        raw_arr = np.asarray(raw_obs, dtype=np.float32).copy()
        perceived = raw_arr.copy()

        lm_start = 4
        lm_end = lm_start + 2 * self.num_landmarks
        ag_start = lm_end
        ag_end = ag_start + 2 * len(self.other_agent_ids)

        # Apply Gaussian sensor noise strictly to visible external entity slots
        if self.obs_noise_std > 0.0:
            for pair_start in range(lm_start, ag_end, 2):
                vec = perceived[pair_start : pair_start + 2]
                if self.sensing_radius is None or np.linalg.norm(vec) > 1e-6:
                    noise = self._rng.normal(0.0, self.obs_noise_std, size=2).astype(
                        np.float32
                    )
                    perceived[pair_start : pair_start + 2] = vec + noise

        self_vel = perceived[0:2].astype(np.float64)
        self_pos = perceived[2:4].astype(np.float64)

        visible_landmarks: list[dict[str, Any]] = []
        for lm_idx in range(self.num_landmarks):
            s = lm_start + 2 * lm_idx
            rel = perceived[s : s + 2].astype(np.float64)
            is_masked_zero = (
                self.sensing_radius is not None and float(np.linalg.norm(raw_arr[s : s + 2])) < 1e-7
            )
            # Handle edge case where agent is literally standing at [0,0] relative to a known landmark
            if is_masked_zero and lm_idx in belief.known_landmarks:
                prev_abs = np.asarray(belief.known_landmarks[lm_idx]["abs_pos"], dtype=np.float64)
                if float(np.linalg.norm(prev_abs - self_pos)) < 0.15:
                    is_masked_zero = False

            if not is_masked_zero:
                abs_pos = self_pos + rel
                dist = float(np.linalg.norm(rel))
                visible_landmarks.append(
                    {
                        "landmark_idx": lm_idx,
                        "rel_pos": rel,
                        "abs_pos": abs_pos,
                        "distance": dist,
                    }
                )
                belief.known_landmarks[lm_idx] = {
                    "landmark_idx": lm_idx,
                    "abs_pos": abs_pos.copy(),
                    "last_updated_step": timestep,
                    "source": "local_sensor",
                    "confidence": max(0.2, 1.0 - self.obs_noise_std * 2.0),
                }

        visible_agents: list[dict[str, Any]] = []
        for offset, other_id in enumerate(self.other_agent_ids):
            s = ag_start + 2 * offset
            rel = perceived[s : s + 2].astype(np.float64)
            is_masked_zero = (
                self.sensing_radius is not None and float(np.linalg.norm(raw_arr[s : s + 2])) < 1e-7
            )
            if not is_masked_zero:
                abs_pos = self_pos + rel
                dist = float(np.linalg.norm(rel))
                visible_agents.append(
                    {
                        "agent_id": other_id,
                        "rel_pos": rel,
                        "abs_pos": abs_pos,
                        "distance": dist,
                    }
                )
                # Update peer position in belief while preserving communicated target/vel fields
                existing = belief.peer_beliefs.get(other_id, {})
                existing.update(
                    {
                        "agent_id": other_id,
                        "abs_pos": abs_pos.copy(),
                        "last_updated_step": timestep,
                        "source": existing.get("source", "local_sensor"),
                    }
                )
                belief.peer_beliefs[other_id] = existing

        if self._prev_perceived_obs is None:
            obs_change = 0.0
        else:
            obs_change = float(np.linalg.norm(perceived[:ag_end] - self._prev_perceived_obs[:ag_end]))
        self._prev_perceived_obs = perceived.copy()

        return ProcessedObservation(
            raw_observation=raw_arr,
            perceived_observation=perceived,
            self_vel=self_vel,
            self_pos=self_pos,
            visible_landmarks=visible_landmarks,
            visible_agents=visible_agents,
            obs_noise_std=self.obs_noise_std,
            observation_change_magnitude=obs_change,
        )


class BaseAgent(ABC):
    """Abstract decentralized agent supporting rule-based and future RL policies."""

    def __init__(self, agent_id: str, all_agent_ids: list[str], num_landmarks: int = 3) -> None:
        self.agent_id = agent_id
        self.all_agent_ids = list(all_agent_ids)
        self.other_agent_ids = [aid for aid in all_agent_ids if aid != agent_id]
        self.num_landmarks = num_landmarks
        self.belief = WorldBelief()
        self.previous_action: int | None = None
        self.last_step_result: AgentStepResult | None = None

    @abstractmethod
    def reset(self, seed: int) -> None:
        """Reset internal agent state for a new episode."""

    @abstractmethod
    def step(self, raw_obs: np.ndarray, timestep: int) -> AgentStepResult:
        """Process observation, estimate uncertainty, and select an action."""

    @abstractmethod
    def receive_messages(self, messages: list[Any], timestep: int) -> None:
        """Integrate delivered messages from other agents into local belief."""
