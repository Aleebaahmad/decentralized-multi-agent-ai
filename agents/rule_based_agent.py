"""Rule-based decentralized autonomous agent combining perception, uncertainty, decision, and messaging."""

from __future__ import annotations

from typing import Any

import numpy as np

from agents.base_agent import (
    AgentStepResult,
    BaseAgent,
    ObservationProcessor,
    ProcessedObservation,
    WorldBelief,
)
from agents.decision_module import DecisionOutput, RuleBasedDecisionModule
from agents.uncertainty_estimator import UncertaintyAssessment, UncertaintyEstimator


class RuleBasedAgent(BaseAgent):
    """Transparent cooperative rule-based agent with modular perception, uncertainty, and messaging."""

    def __init__(
        self,
        agent_id: str,
        all_agent_ids: list[str],
        num_landmarks: int = 3,
        sensing_radius: float | None = None,
        obs_noise_std: float = 0.0,
        belief_ttl_steps: int = 8,
        collision_risk_distance: float = 0.45,
        conflict_distance_margin: float = 0.25,
        seed: int = 0,
    ) -> None:
        super().__init__(agent_id=agent_id, all_agent_ids=all_agent_ids, num_landmarks=num_landmarks)
        self.belief_ttl_steps = int(belief_ttl_steps)
        self.obs_processor = ObservationProcessor(
            agent_id=agent_id,
            all_agent_ids=all_agent_ids,
            num_landmarks=num_landmarks,
            sensing_radius=sensing_radius,
            obs_noise_std=obs_noise_std,
            seed=seed,
        )
        self.decision_module = RuleBasedDecisionModule(
            agent_id=agent_id,
            avoid_radius=collision_risk_distance,
        )
        self.uncertainty_estimator = UncertaintyEstimator(
            num_landmarks=num_landmarks,
            collision_risk_distance=collision_risk_distance,
            conflict_distance_margin=conflict_distance_margin,
            belief_ttl_steps=belief_ttl_steps,
        )
        self._recent_delivered_messages: list[Any] = []
        self._last_processed_obs: ProcessedObservation | None = None
        self._last_uncertainty: UncertaintyAssessment | None = None

    def reset(self, seed: int) -> None:
        """Reset agent local belief, RNG, and history for a fresh episode."""
        self.belief = WorldBelief()
        self.previous_action = None
        self.last_step_result = None
        self._recent_delivered_messages = []
        self._last_processed_obs = None
        self._last_uncertainty = None
        self.obs_processor.reset(seed=seed)

    def receive_messages(self, messages: list[Any], timestep: int) -> None:
        """Integrate delivered messages into local belief without central coordination."""
        self._recent_delivered_messages = list(messages)
        for msg in messages:
            if not getattr(msg, "delivered", True):
                continue
            sender = msg.sender_id
            msg_type_str = (
                msg.message_type.value
                if hasattr(msg.message_type, "value")
                else str(msg.message_type)
            )
            payload = msg.payload or {}

            peer_entry = self.belief.peer_beliefs.get(sender, {"agent_id": sender})
            if "sender_pos" in payload:
                peer_entry["abs_pos"] = np.asarray(payload["sender_pos"], dtype=np.float64)
            if "sender_vel" in payload:
                peer_entry["vel"] = np.asarray(payload["sender_vel"], dtype=np.float64)
            if "intended_landmark_idx" in payload and payload["intended_landmark_idx"] is not None:
                peer_entry["intended_landmark_idx"] = int(payload["intended_landmark_idx"])
            if "intended_target_pos" in payload and payload["intended_target_pos"] is not None:
                peer_entry["intended_target_pos"] = np.asarray(
                    payload["intended_target_pos"], dtype=np.float64
                )
            if "intended_target_dist" in payload and payload["intended_target_dist"] is not None:
                peer_entry["intended_target_dist"] = float(payload["intended_target_dist"])
            peer_entry["last_updated_step"] = timestep
            peer_entry["source"] = f"message_{msg_type_str}"
            self.belief.peer_beliefs[sender] = peer_entry

            # Fuse shared landmark coordinates into local belief
            for lm_item in payload.get("known_landmarks", []):
                lm_idx = int(lm_item["landmark_idx"])
                existing_lm = self.belief.known_landmarks.get(lm_idx)
                # Prefer fresher local sensor observations over communicated estimates
                if existing_lm is None or (
                    existing_lm.get("source") != "local_sensor"
                    or timestep - int(existing_lm.get("last_updated_step", -1)) > 2
                ):
                    self.belief.known_landmarks[lm_idx] = {
                        "landmark_idx": lm_idx,
                        "abs_pos": np.asarray(lm_item["abs_pos"], dtype=np.float64),
                        "last_updated_step": timestep,
                        "source": f"message_from_{sender}",
                        "confidence": float(lm_item.get("confidence", 0.75)),
                    }

            if msg_type_str == "REQUEST":
                self.belief.pending_requests.append(
                    {
                        "sender_id": sender,
                        "timestep": timestep,
                        "topic": payload.get("topic", "landmarks_and_targets"),
                    }
                )
            elif msg_type_str == "ALERT":
                self.belief.received_alerts.append(
                    {
                        "sender_id": sender,
                        "timestep": timestep,
                        "alert_kind": payload.get("alert_kind", "collision_or_conflict"),
                        "pos": payload.get("sender_pos"),
                        "intended_landmark_idx": payload.get("intended_landmark_idx"),
                    }
                )

    def step(self, raw_obs: np.ndarray, timestep: int) -> AgentStepResult:
        """Process local observation, estimate uncertainty, and decide discrete action."""
        self.belief.prune_stale(current_step=timestep, ttl_steps=self.belief_ttl_steps)
        processed_obs = self.obs_processor.process(
            raw_obs=raw_obs,
            belief=self.belief,
            timestep=timestep,
        )
        self._last_processed_obs = processed_obs

        # Primary decision using local sensing + communicated beliefs
        decision_with_comm: DecisionOutput = self.decision_module.decide(
            processed_obs=processed_obs,
            belief=self.belief,
            use_communicated_beliefs=True,
        )

        # Counterfactual decision using ONLY local sensing (no communicated beliefs)
        # Empirically measures whether delivered messages actually changed the agent's action/target
        decision_no_comm: DecisionOutput = self.decision_module.decide(
            processed_obs=processed_obs,
            belief=self.belief,
            use_communicated_beliefs=False,
        )

        uncertainty = self.uncertainty_estimator.estimate(
            processed_obs=processed_obs,
            belief=self.belief,
            action_probabilities=decision_with_comm.action_probabilities,
            intended_landmark_idx=decision_with_comm.intended_landmark_idx,
            intended_target_pos=decision_with_comm.intended_target_pos,
            intended_target_dist=decision_with_comm.intended_target_dist,
            timestep=timestep,
        )
        self._last_uncertainty = uncertainty

        influenced = bool(
            self._recent_delivered_messages
            and (
                decision_with_comm.selected_action != decision_no_comm.selected_action
                or decision_with_comm.intended_landmark_idx != decision_no_comm.intended_landmark_idx
            )
        )
        influencing_ids = (
            [getattr(m, "message_id", "") for m in self._recent_delivered_messages if getattr(m, "delivered", True)]
            if influenced
            else []
        )

        result = AgentStepResult(
            agent_id=self.agent_id,
            timestep=timestep,
            processed_obs=processed_obs,
            selected_action=decision_with_comm.selected_action,
            previous_action=self.previous_action,
            action_probabilities=[round(float(p), 6) for p in decision_with_comm.action_probabilities],
            decision_confidence=uncertainty.decision_confidence,
            uncertainty_score=uncertainty.uncertainty_score,
            uncertainty_details=uncertainty.to_dict(),
            decision_reason=decision_with_comm.decision_reason,
            decision_features=decision_with_comm.decision_features,
            intended_target_pos=decision_with_comm.intended_target_pos,
            intended_landmark_idx=decision_with_comm.intended_landmark_idx,
            intended_target_dist=decision_with_comm.intended_target_dist,
            known_landmarks_count=len(self.belief.known_landmarks),
            action_without_messages=decision_no_comm.selected_action,
            influenced_by_messages=influenced,
            influencing_message_ids=influencing_ids,
        )

        self.previous_action = decision_with_comm.selected_action
        self.last_step_result = result
        return result

    @property
    def last_processed_obs(self) -> ProcessedObservation | None:
        return self._last_processed_obs

    @property
    def last_uncertainty(self) -> UncertaintyAssessment | None:
        return self._last_uncertainty
