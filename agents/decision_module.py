"""Independent rule-based cooperative decision module for MPE2 Simple Spread."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from agents.base_agent import ProcessedObservation, WorldBelief


ACTION_DIRECTIONS: dict[int, np.ndarray] = {
    0: np.array([0.0, 0.0], dtype=np.float64),
    1: np.array([-1.0, 0.0], dtype=np.float64),
    2: np.array([1.0, 0.0], dtype=np.float64),
    3: np.array([0.0, -1.0], dtype=np.float64),
    4: np.array([0.0, 1.0], dtype=np.float64),
}


@dataclass
class DecisionOutput:
    """Action selection result and interpretable decision metadata."""

    selected_action: int
    action_probabilities: np.ndarray
    intended_landmark_idx: int | None
    intended_target_pos: np.ndarray | None
    intended_target_dist: float | None
    decision_reason: str
    decision_features: dict[str, Any]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class RuleBasedDecisionModule:
    """Computes cooperative target assignments and discrete motion actions from local beliefs."""

    def __init__(
        self,
        agent_id: str,
        kp: float = 2.8,
        kd: float = 0.85,
        avoid_radius: float = 0.45,
        repulsion_gain: float = 0.45,
        logit_temperature: float = 4.0,
    ) -> None:
        self.agent_id = agent_id
        self.kp = float(kp)
        self.kd = float(kd)
        self.avoid_radius = float(avoid_radius)
        self.repulsion_gain = float(repulsion_gain)
        self.logit_temperature = float(logit_temperature)

    def decide(
        self,
        processed_obs: ProcessedObservation,
        belief: WorldBelief,
        use_communicated_beliefs: bool = True,
    ) -> DecisionOutput:
        """Select a Discrete(5) action and target landmark using local sensing and optionally peer beliefs."""
        self_pos = processed_obs.self_pos
        self_vel = processed_obs.self_vel

        # Gather candidate landmarks from local sensing (plus communicated discoveries if enabled)
        candidate_landmarks: dict[int, np.ndarray] = {}
        if use_communicated_beliefs:
            for lm_idx, lm_info in belief.known_landmarks.items():
                candidate_landmarks[int(lm_idx)] = np.asarray(lm_info["abs_pos"], dtype=np.float64)
        else:
            for lm in processed_obs.visible_landmarks:
                candidate_landmarks[int(lm["landmark_idx"])] = np.asarray(
                    lm["abs_pos"], dtype=np.float64
                )

        # Determine which landmarks are claimed by closer/higher-priority peers via communication
        claimed_by_others: set[int] = set()
        yielded_conflict = False
        if use_communicated_beliefs and candidate_landmarks:
            for peer_id, peer_info in belief.peer_beliefs.items():
                peer_lm_idx = peer_info.get("intended_landmark_idx")
                if peer_lm_idx is None or int(peer_lm_idx) not in candidate_landmarks:
                    continue
                peer_lm_idx = int(peer_lm_idx)
                own_dist = float(np.linalg.norm(candidate_landmarks[peer_lm_idx] - self_pos))
                peer_dist = peer_info.get("intended_target_dist")
                if peer_dist is None and "abs_pos" in peer_info:
                    peer_dist = float(
                        np.linalg.norm(
                            candidate_landmarks[peer_lm_idx]
                            - np.asarray(peer_info["abs_pos"], dtype=np.float64)
                        )
                    )
                if peer_dist is not None:
                    # Closer agent wins; exact ties broken deterministically by agent_id
                    if float(peer_dist) < own_dist - 0.03 or (
                        abs(float(peer_dist) - own_dist) <= 0.03 and str(peer_id) < self.agent_id
                    ):
                        claimed_by_others.add(peer_lm_idx)

        # Pick nearest unclaimed landmark; fall back to nearest known landmark if all claimed
        intended_idx: int | None = None
        intended_pos: np.ndarray | None = None
        intended_dist: float | None = None

        if candidate_landmarks:
            ranked = sorted(
                (
                    (float(np.linalg.norm(pos - self_pos)), lm_idx, pos)
                    for lm_idx, pos in candidate_landmarks.items()
                ),
                key=lambda item: item[0],
            )
            unclaimed = [item for item in ranked if item[1] not in claimed_by_others]
            if unclaimed:
                if unclaimed[0][1] != ranked[0][1]:
                    yielded_conflict = True
                intended_dist, intended_idx, intended_pos = unclaimed[0]
            else:
                intended_dist, intended_idx, intended_pos = ranked[0]

        # Compute desired force vector
        if intended_pos is not None and intended_dist is not None:
            to_target = intended_pos - self_pos
            if intended_dist < 0.06 and float(np.linalg.norm(self_vel)) < 0.12:
                attract = -self_vel * 0.5
                reason = "hold_at_landmark"
            else:
                # Cap proportional term so far distances don't saturate logits asymmetrically
                norm_dir = to_target / max(intended_dist, 1e-6)
                scale = min(1.0, intended_dist * self.kp)
                attract = norm_dir * scale - self.kd * self_vel
                reason = "yield_conflict_after_comm" if yielded_conflict else "move_to_target_landmark"
        else:
            # No visible or communicated landmarks: explore toward workspace center / away from peers
            to_center = -self_pos
            center_dist = float(np.linalg.norm(to_center))
            if center_dist > 0.25:
                attract = (to_center / center_dist) * 0.6 - self.kd * self_vel
            else:
                # Deterministic patrol direction per agent index so agents fan out while searching
                idx_num = sum(ord(c) for c in self.agent_id) % 4
                patrol_angles = [0.4, 2.0, 3.8, 5.2]
                angle = patrol_angles[idx_num]
                attract = np.array([np.cos(angle), np.sin(angle)]) * 0.65 - self.kd * self_vel
            reason = "explore_missing_landmarks"

        # Collision avoidance repulsion against visible peers (and alerted peers if comm enabled)
        peer_positions: dict[str, np.ndarray] = {
            va["agent_id"]: np.asarray(va["abs_pos"], dtype=np.float64)
            for va in processed_obs.visible_agents
        }
        if use_communicated_beliefs:
            for alert in belief.received_alerts:
                sender = alert.get("sender_id")
                if sender and "pos" in alert and sender not in peer_positions:
                    peer_positions[sender] = np.asarray(alert["pos"], dtype=np.float64)

        repel = np.zeros(2, dtype=np.float64)
        min_peer_dist = float("inf")
        for peer_pos in peer_positions.values():
            diff = self_pos - peer_pos
            d = float(np.linalg.norm(diff))
            min_peer_dist = min(min_peer_dist, d)
            if d < self.avoid_radius:
                strength = self.repulsion_gain * (1.0 / max(d, 0.09) - 1.0 / self.avoid_radius)
                direction = diff / max(d, 1e-6)
                repel += strength * direction

        if float(np.linalg.norm(repel)) > 0.35 and reason != "hold_at_landmark":
            reason = "collision_avoidance"

        desired_force = attract + repel

        # Convert desired force into utilities over Discrete(5)
        utilities = np.zeros(5, dtype=np.float64)
        force_mag = float(np.linalg.norm(desired_force))
        if intended_dist is not None and intended_dist < 0.06 and float(np.linalg.norm(self_vel)) < 0.12 and force_mag < 0.2:
            utilities[0] = 0.65
        else:
            utilities[0] = max(0.0, 0.18 - force_mag)

        for action_idx in (1, 2, 3, 4):
            utilities[action_idx] = float(np.dot(desired_force, ACTION_DIRECTIONS[action_idx]))

        action_probabilities = _softmax(utilities * self.logit_temperature)
        selected_action = int(np.argmax(utilities))

        decision_features = {
            "desired_force_x": round(float(desired_force[0]), 4),
            "desired_force_y": round(float(desired_force[1]), 4),
            "intended_landmark_idx": intended_idx,
            "intended_target_dist": round(intended_dist, 4) if intended_dist is not None else None,
            "claimed_by_others_count": len(claimed_by_others),
            "min_visible_peer_dist": round(min_peer_dist, 4) if np.isfinite(min_peer_dist) else None,
            "known_landmarks_count": len(candidate_landmarks),
        }

        return DecisionOutput(
            selected_action=selected_action,
            action_probabilities=action_probabilities,
            intended_landmark_idx=intended_idx,
            intended_target_pos=intended_pos,
            intended_target_dist=intended_dist,
            decision_reason=reason,
            decision_features=decision_features,
        )
