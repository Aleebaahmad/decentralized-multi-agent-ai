"""Principled uncertainty and confidence estimation for decentralized agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from agents.base_agent import ProcessedObservation, WorldBelief


@dataclass
class UncertaintyAssessment:
    """Structured uncertainty metrics derived from action distribution, sensing, and coordination."""

    uncertainty_score: float
    decision_confidence: float
    action_entropy: float
    margin_uncertainty: float
    epistemic_uncertainty: float
    coordination_uncertainty: float
    conflict_detected: bool
    conflicting_peers: list[str]
    collision_risk: bool
    collision_risk_peers: list[str]
    missing_landmark_info: bool
    observation_change_magnitude: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize assessment metrics for logging."""
        return {
            "uncertainty_score": round(self.uncertainty_score, 6),
            "decision_confidence": round(self.decision_confidence, 6),
            "action_entropy": round(self.action_entropy, 6),
            "margin_uncertainty": round(self.margin_uncertainty, 6),
            "epistemic_uncertainty": round(self.epistemic_uncertainty, 6),
            "coordination_uncertainty": round(self.coordination_uncertainty, 6),
            "conflict_detected": self.conflict_detected,
            "conflicting_peers": list(self.conflicting_peers),
            "collision_risk": self.collision_risk,
            "collision_risk_peers": list(self.collision_risk_peers),
            "missing_landmark_info": self.missing_landmark_info,
            "observation_change_magnitude": round(self.observation_change_magnitude, 6),
        }


class UncertaintyEstimator:
    """Computes aleatoric/decision, epistemic, and coordination uncertainty without fabricated heuristics."""

    def __init__(
        self,
        num_landmarks: int = 3,
        collision_risk_distance: float = 0.45,
        conflict_distance_margin: float = 0.25,
        belief_ttl_steps: int = 8,
    ) -> None:
        self.num_landmarks = num_landmarks
        self.collision_risk_distance = float(collision_risk_distance)
        self.conflict_distance_margin = float(conflict_distance_margin)
        self.belief_ttl_steps = int(belief_ttl_steps)

    def estimate(
        self,
        processed_obs: ProcessedObservation,
        belief: WorldBelief,
        action_probabilities: np.ndarray,
        intended_landmark_idx: int | None,
        intended_target_pos: np.ndarray | None,
        intended_target_dist: float | None,
        timestep: int,
    ) -> UncertaintyAssessment:
        """Estimate total uncertainty from action probabilities, local sensing, and peer interactions."""
        probs = np.asarray(action_probabilities, dtype=np.float64)
        probs = np.clip(probs, 1e-12, 1.0)
        probs = probs / np.sum(probs)

        # 1. Decision (aleatoric/policy) uncertainty via normalized Shannon entropy
        num_actions = len(probs)
        entropy = float(-np.sum(probs * np.log(probs)))
        max_entropy = float(np.log(num_actions)) if num_actions > 1 else 1.0
        norm_entropy = float(np.clip(entropy / max_entropy, 0.0, 1.0))

        # Margin uncertainty between top-1 and top-2 action probabilities
        sorted_probs = np.sort(probs)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else 1.0
        margin_uncertainty = float(np.clip(1.0 - margin, 0.0, 1.0))

        # 2. Epistemic uncertainty from missing landmarks, sensor noise, and belief staleness
        known_count = len(belief.known_landmarks)
        missing_fraction = max(0.0, float(self.num_landmarks - known_count) / float(max(1, self.num_landmarks)))
        missing_landmark_info = known_count < self.num_landmarks

        noise_component = float(np.clip(processed_obs.obs_noise_std / 0.25, 0.0, 1.0))

        staleness_scores: list[float] = []
        for lm_info in belief.known_landmarks.values():
            age = max(0, timestep - int(lm_info.get("last_updated_step", timestep)))
            if lm_info.get("source") != "local_sensor":
                staleness_scores.append(min(1.0, float(age) / float(max(1, self.belief_ttl_steps))))
        avg_staleness = float(np.mean(staleness_scores)) if staleness_scores else 0.0

        epistemic_uncertainty = float(
            np.clip(
                0.55 * missing_fraction + 0.30 * noise_component + 0.15 * avg_staleness,
                0.0,
                1.0,
            )
        )

        # 3. Coordination uncertainty: target contention & collision proximity
        conflicting_peers: list[str] = []
        collision_risk_peers: list[str] = []

        # Check peer beliefs (communicated or observed) for collision proximity
        known_peer_positions: dict[str, np.ndarray] = {}
        for va in processed_obs.visible_agents:
            known_peer_positions[va["agent_id"]] = np.asarray(va["abs_pos"], dtype=np.float64)
        for peer_id, p_info in belief.peer_beliefs.items():
            if peer_id not in known_peer_positions and "abs_pos" in p_info:
                known_peer_positions[peer_id] = np.asarray(p_info["abs_pos"], dtype=np.float64)

        for peer_id, peer_pos in known_peer_positions.items():
            dist_to_peer = float(np.linalg.norm(peer_pos - processed_obs.self_pos))
            if dist_to_peer < self.collision_risk_distance:
                collision_risk_peers.append(peer_id)

            # Target contention check
            if intended_target_pos is not None:
                peer_info = belief.peer_beliefs.get(peer_id, {})
                peer_target_idx = peer_info.get("intended_landmark_idx")
                peer_target_pos = peer_info.get("intended_target_pos")
                if peer_target_idx is not None and intended_landmark_idx is not None:
                    if peer_target_idx == intended_landmark_idx:
                        conflicting_peers.append(peer_id)
                elif peer_target_pos is not None:
                    if float(np.linalg.norm(np.asarray(peer_target_pos) - intended_target_pos)) < 0.25:
                        conflicting_peers.append(peer_id)
                elif intended_target_dist is not None:
                    # Without explicit peer claim, infer potential contention if peer is similarly close
                    peer_dist_to_target = float(np.linalg.norm(peer_pos - intended_target_pos))
                    if abs(peer_dist_to_target - intended_target_dist) < self.conflict_distance_margin and peer_dist_to_target < 0.9:
                        conflicting_peers.append(peer_id)

        conflict_detected = len(conflicting_peers) > 0
        collision_risk = len(collision_risk_peers) > 0

        coord_components = []
        if conflict_detected:
            coord_components.append(0.65)
        if collision_risk:
            min_peer_dist = min(
                float(np.linalg.norm(known_peer_positions[p] - processed_obs.self_pos))
                for p in collision_risk_peers
            )
            proximity_severity = float(
                np.clip(1.0 - (min_peer_dist / max(1e-6, self.collision_risk_distance)), 0.2, 1.0)
            )
            coord_components.append(0.75 * proximity_severity)
        coordination_uncertainty = float(np.clip(max(coord_components) if coord_components else 0.0, 0.0, 1.0))

        # 4. Aggregate uncertainty & calibrated decision confidence
        uncertainty_score = float(
            np.clip(
                0.30 * norm_entropy
                + 0.15 * margin_uncertainty
                + 0.30 * epistemic_uncertainty
                + 0.25 * coordination_uncertainty,
                0.0,
                1.0,
            )
        )
        decision_confidence = float(
            np.clip(
                float(sorted_probs[0]) * (1.0 - 0.55 * epistemic_uncertainty - 0.35 * coordination_uncertainty),
                0.0,
                1.0,
            )
        )

        return UncertaintyAssessment(
            uncertainty_score=uncertainty_score,
            decision_confidence=decision_confidence,
            action_entropy=norm_entropy,
            margin_uncertainty=margin_uncertainty,
            epistemic_uncertainty=epistemic_uncertainty,
            coordination_uncertainty=coordination_uncertainty,
            conflict_detected=conflict_detected,
            conflicting_peers=sorted(set(conflicting_peers)),
            collision_risk=collision_risk,
            collision_risk_peers=sorted(set(collision_risk_peers)),
            missing_landmark_info=missing_landmark_info,
            observation_change_magnitude=processed_obs.observation_change_magnitude,
        )
