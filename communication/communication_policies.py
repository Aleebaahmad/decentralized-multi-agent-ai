"""Communication strategies answering WHEN, WHAT, and WITH WHOM to communicate."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from agents.base_agent import AgentStepResult, WorldBelief
from communication.message import MessageType


@dataclass(frozen=True)
class CommunicationConfig:
    """Configuration for communication channel costs and strategy triggers."""

    periodic_interval: int = 5
    max_messages_per_agent_per_step: int = 2
    delivery_probability: float = 1.0
    base_message_cost: float = 0.05
    per_byte_cost: float = 0.0005
    belief_ttl_steps: int = 8
    uncertainty_threshold: float = 0.52
    confidence_threshold: float = 0.42
    collision_risk_distance: float = 0.45
    conflict_distance_margin: float = 0.25
    observation_change_threshold: float = 0.35
    min_known_landmarks: int = 3
    cooldown_steps: int = 4
    target_change_triggers_share: bool = True

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "CommunicationConfig":
        """Load communication parameters from YAML configuration file."""
        with Path(config_path).open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        cfg = raw.get("communication", {})
        sel = cfg.get("selective", {})
        return cls(
            periodic_interval=int(cfg.get("periodic_interval", 5)),
            max_messages_per_agent_per_step=int(cfg.get("max_messages_per_agent_per_step", 2)),
            delivery_probability=float(cfg.get("delivery_probability", 1.0)),
            base_message_cost=float(cfg.get("base_message_cost", 0.05)),
            per_byte_cost=float(cfg.get("per_byte_cost", 0.0005)),
            belief_ttl_steps=int(cfg.get("belief_ttl_steps", 8)),
            uncertainty_threshold=float(sel.get("uncertainty_threshold", 0.42)),
            confidence_threshold=float(sel.get("confidence_threshold", 0.58)),
            collision_risk_distance=float(sel.get("collision_risk_distance", 0.45)),
            conflict_distance_margin=float(sel.get("conflict_distance_margin", 0.25)),
            observation_change_threshold=float(sel.get("observation_change_threshold", 0.25)),
            min_known_landmarks=int(sel.get("min_known_landmarks", 3)),
            cooldown_steps=int(sel.get("cooldown_steps", 2)),
            target_change_triggers_share=bool(sel.get("target_change_triggers_share", True)),
        )


@dataclass
class OutgoingMessageSpec:
    """Specification for a single outgoing message."""

    receiver_id: str
    message_type: MessageType
    payload: dict[str, Any]
    trigger: str


@dataclass
class CommunicationDecision:
    """Result of an agent's decision to transmit or remain silent."""

    should_communicate: bool
    reason: str
    outgoing_specs: list[OutgoingMessageSpec] = field(default_factory=list)


@dataclass
class AgentCommHistory:
    """Tracks per-agent sent messages for cooldown and anti-redundancy filtering."""

    last_sent_step: dict[tuple[str, str], int] = field(default_factory=dict)
    last_shared_target: dict[str, int | None] = field(default_factory=dict)
    last_shared_landmark_count: dict[str, int] = field(default_factory=dict)


def _build_share_payload(step_result: AgentStepResult, belief: WorldBelief) -> dict[str, Any]:
    """Construct compact JSON-serializable SHARE payload from agent local state."""
    obs = step_result.processed_obs
    known_lms = [
        {
            "landmark_idx": int(lm_idx),
            "abs_pos": [round(float(v), 4) for v in info["abs_pos"]],
            "confidence": round(float(info.get("confidence", 1.0)), 3),
        }
        for lm_idx, info in sorted(belief.known_landmarks.items())
    ]
    return {
        "sender_pos": [round(float(obs.self_pos[0]), 4), round(float(obs.self_pos[1]), 4)],
        "sender_vel": [round(float(obs.self_vel[0]), 4), round(float(obs.self_vel[1]), 4)],
        "intended_landmark_idx": step_result.intended_landmark_idx,
        "intended_target_pos": (
            [round(float(v), 4) for v in step_result.intended_target_pos]
            if step_result.intended_target_pos is not None
            else None
        ),
        "intended_target_dist": (
            round(float(step_result.intended_target_dist), 4)
            if step_result.intended_target_dist is not None
            else None
        ),
        "known_landmarks": known_lms,
    }


def _build_request_payload(step_result: AgentStepResult, belief: WorldBelief) -> dict[str, Any]:
    """Construct compact JSON-serializable REQUEST payload."""
    obs = step_result.processed_obs
    return {
        "sender_pos": [round(float(obs.self_pos[0]), 4), round(float(obs.self_pos[1]), 4)],
        "topic": "missing_landmarks_and_targets",
        "known_landmark_indices": sorted(int(k) for k in belief.known_landmarks.keys()),
    }


def _build_alert_payload(
    step_result: AgentStepResult,
    alert_kind: str,
) -> dict[str, Any]:
    """Construct compact JSON-serializable ALERT payload."""
    obs = step_result.processed_obs
    return {
        "alert_kind": alert_kind,
        "sender_pos": [round(float(obs.self_pos[0]), 4), round(float(obs.self_pos[1]), 4)],
        "sender_vel": [round(float(obs.self_vel[0]), 4), round(float(obs.self_vel[1]), 4)],
        "intended_landmark_idx": step_result.intended_landmark_idx,
        "intended_target_dist": (
            round(float(step_result.intended_target_dist), 4)
            if step_result.intended_target_dist is not None
            else None
        ),
    }


class CommunicationPolicy(ABC):
    """Abstract communication strategy interface."""

    strategy_name: str

    def __init__(self, config: CommunicationConfig) -> None:
        self.config = config

    @abstractmethod
    def decide(
        self,
        agent_id: str,
        other_agent_ids: list[str],
        timestep: int,
        step_result: AgentStepResult,
        belief: WorldBelief,
        history: AgentCommHistory,
    ) -> CommunicationDecision:
        """Decide WHEN, WHAT, and WITH WHOM an agent should communicate."""


class NoCommunicationPolicy(CommunicationPolicy):
    """Strategy 1: Agents never exchange messages."""

    strategy_name = "no_comm"

    def decide(
        self,
        agent_id: str,
        other_agent_ids: list[str],
        timestep: int,
        step_result: AgentStepResult,
        belief: WorldBelief,
        history: AgentCommHistory,
    ) -> CommunicationDecision:
        return CommunicationDecision(should_communicate=False, reason="strategy_no_comm")


class ContinuousCommunicationPolicy(CommunicationPolicy):
    """Strategy 2: Agents broadcast state and intentions at every timestep."""

    strategy_name = "continuous"

    def decide(
        self,
        agent_id: str,
        other_agent_ids: list[str],
        timestep: int,
        step_result: AgentStepResult,
        belief: WorldBelief,
        history: AgentCommHistory,
    ) -> CommunicationDecision:
        payload = _build_share_payload(step_result, belief)
        specs = [
            OutgoingMessageSpec(
                receiver_id=peer_id,
                message_type=MessageType.SHARE,
                payload=payload,
                trigger="continuous_broadcast",
            )
            for peer_id in other_agent_ids
        ]
        return CommunicationDecision(
            should_communicate=len(specs) > 0,
            reason="continuous_broadcast",
            outgoing_specs=specs,
        )


class PeriodicCommunicationPolicy(CommunicationPolicy):
    """Strategy 3: Agents communicate at fixed periodic intervals."""

    strategy_name = "periodic"

    def decide(
        self,
        agent_id: str,
        other_agent_ids: list[str],
        timestep: int,
        step_result: AgentStepResult,
        belief: WorldBelief,
        history: AgentCommHistory,
    ) -> CommunicationDecision:
        interval = max(1, self.config.periodic_interval)
        if timestep % interval != 0:
            return CommunicationDecision(
                should_communicate=False,
                reason="periodic_off_interval",
            )
        payload = _build_share_payload(step_result, belief)
        specs = [
            OutgoingMessageSpec(
                receiver_id=peer_id,
                message_type=MessageType.SHARE,
                payload=payload,
                trigger="periodic_interval",
            )
            for peer_id in other_agent_ids
        ]
        return CommunicationDecision(
            should_communicate=len(specs) > 0,
            reason="periodic_interval",
            outgoing_specs=specs,
        )


class SelectiveCommunicationPolicy(CommunicationPolicy):
    """Strategy 4: Uncertainty-aware selective communication answering WHEN, WHAT, and WITH WHOM."""

    strategy_name = "selective"

    def _cooldown_ready(
        self,
        history: AgentCommHistory,
        receiver_id: str,
        msg_type: MessageType,
        timestep: int,
        cooldown: int | None = None,
    ) -> bool:
        limit = self.config.cooldown_steps if cooldown is None else cooldown
        last = history.last_sent_step.get((receiver_id, msg_type.value))
        return last is None or (timestep - last) >= limit

    def _select_request_targets(
        self,
        other_agent_ids: list[str],
        step_result: AgentStepResult,
    ) -> list[str]:
        """Choose nearest visible peer for REQUEST, or all peers if none visible."""
        visible = step_result.processed_obs.visible_agents
        if visible:
            nearest = min(visible, key=lambda item: float(item["distance"]))
            return [str(nearest["agent_id"])]
        return list(other_agent_ids)

    def decide(
        self,
        agent_id: str,
        other_agent_ids: list[str],
        timestep: int,
        step_result: AgentStepResult,
        belief: WorldBelief,
        history: AgentCommHistory,
    ) -> CommunicationDecision:
        details = step_result.uncertainty_details
        specs: list[OutgoingMessageSpec] = []
        chosen_receivers: set[str] = set()
        reasons: list[str] = []

        # 1. Reply directly to pending REQUESTs from teammates
        for req in belief.pending_requests:
            req_sender = str(req["sender_id"])
            if req_sender in other_agent_ids and req_sender not in chosen_receivers:
                if self._cooldown_ready(history, req_sender, MessageType.SHARE, timestep, cooldown=1):
                    specs.append(
                        OutgoingMessageSpec(
                            receiver_id=req_sender,
                            message_type=MessageType.SHARE,
                            payload=_build_share_payload(step_result, belief),
                            trigger="reply_to_request",
                        )
                    )
                    chosen_receivers.add(req_sender)
                    reasons.append("reply_to_request")

        # 2. Targeted ALERT for impending collision risk
        if details.get("collision_risk", False):
            for peer_id in details.get("collision_risk_peers", []):
                if peer_id in other_agent_ids and peer_id not in chosen_receivers:
                    if self._cooldown_ready(history, peer_id, MessageType.ALERT, timestep, cooldown=3):
                        specs.append(
                            OutgoingMessageSpec(
                                receiver_id=peer_id,
                                message_type=MessageType.ALERT,
                                payload=_build_alert_payload(step_result, "collision_risk"),
                                trigger="collision_risk_alert",
                            )
                        )
                        chosen_receivers.add(peer_id)
                        reasons.append("collision_risk_alert")

        # 3. Targeted ALERT for target landmark contention / conflict
        if details.get("conflict_detected", False):
            for peer_id in details.get("conflicting_peers", []):
                if peer_id in other_agent_ids and peer_id not in chosen_receivers:
                    prev_target = history.last_shared_target.get(peer_id)
                    target_changed = step_result.intended_landmark_idx != prev_target
                    if target_changed or self._cooldown_ready(history, peer_id, MessageType.ALERT, timestep):
                        specs.append(
                            OutgoingMessageSpec(
                                receiver_id=peer_id,
                                message_type=MessageType.ALERT,
                                payload=_build_alert_payload(step_result, "target_conflict"),
                                trigger="target_conflict_alert",
                            )
                        )
                        chosen_receivers.add(peer_id)
                        reasons.append("target_conflict_alert")

        # 4. REQUEST when landmarks are missing under partial observability
        known_count = len(belief.known_landmarks)
        if known_count < self.config.min_known_landmarks:
            for peer_id in self._select_request_targets(other_agent_ids, step_result):
                if peer_id not in chosen_receivers and self._cooldown_ready(
                    history, peer_id, MessageType.REQUEST, timestep, cooldown=max(3, self.config.cooldown_steps)
                ):
                    specs.append(
                        OutgoingMessageSpec(
                            receiver_id=peer_id,
                            message_type=MessageType.REQUEST,
                            payload=_build_request_payload(step_result, belief),
                            trigger="missing_landmark_request",
                        )
                    )
                    chosen_receivers.add(peer_id)
                    reasons.append("missing_landmark_request")

        # 5. SHARE when uncertainty is high (while actively navigating), or target/observations changed meaningfully
        is_settled_on_target = (
            step_result.intended_target_dist is not None and step_result.intended_target_dist < 0.14
        )
        high_uncertainty = (
            not is_settled_on_target
            and step_result.uncertainty_score >= self.config.uncertainty_threshold
        )
        low_confidence = (
            not is_settled_on_target
            and step_result.decision_confidence <= self.config.confidence_threshold
        )
        large_obs_change = (
            float(details.get("observation_change_magnitude", 0.0))
            >= self.config.observation_change_threshold
        )

        if high_uncertainty or low_confidence or large_obs_change or self.config.target_change_triggers_share:
            for peer_id in other_agent_ids:
                if peer_id in chosen_receivers:
                    continue
                target_changed = (
                    self.config.target_change_triggers_share
                    and step_result.intended_landmark_idx != history.last_shared_target.get(peer_id)
                )
                discovered_new_lm = known_count > history.last_shared_landmark_count.get(peer_id, 0)
                peer_has_our_target = (
                    peer_id in history.last_shared_target
                    and history.last_shared_target[peer_id] == step_result.intended_landmark_idx
                )
                peer_stale = (
                    peer_id not in belief.peer_beliefs
                    or timestep - int(belief.peer_beliefs[peer_id].get("last_updated_step", -99))
                    >= self.config.belief_ttl_steps
                )

                trigger: str | None = None
                if target_changed and (
                    self._cooldown_ready(history, peer_id, MessageType.SHARE, timestep, cooldown=2)
                ):
                    trigger = "target_assignment_share"
                elif discovered_new_lm:
                    trigger = "new_landmark_discovered"
                elif (high_uncertainty or low_confidence) and (
                    not peer_has_our_target or peer_stale
                ) and self._cooldown_ready(history, peer_id, MessageType.SHARE, timestep):
                    trigger = "high_uncertainty_share"
                elif large_obs_change and peer_stale and self._cooldown_ready(
                    history, peer_id, MessageType.SHARE, timestep
                ):
                    trigger = "observation_change_share"

                if trigger is not None:
                    specs.append(
                        OutgoingMessageSpec(
                            receiver_id=peer_id,
                            message_type=MessageType.SHARE,
                            payload=_build_share_payload(step_result, belief),
                            trigger=trigger,
                        )
                    )
                    chosen_receivers.add(peer_id)
                    reasons.append(trigger)

        if specs:
            unique_reasons = ",".join(dict.fromkeys(reasons))
            return CommunicationDecision(
                should_communicate=True,
                reason=unique_reasons,
                outgoing_specs=specs,
            )

        # Silence reason logging
        if high_uncertainty or low_confidence:
            silence_reason = "suppressed_by_cooldown_or_dedup"
        else:
            silence_reason = "low_uncertainty_no_conflict"
        return CommunicationDecision(should_communicate=False, reason=silence_reason)


def create_communication_policy(
    strategy_name: str,
    config: CommunicationConfig,
) -> CommunicationPolicy:
    """Factory returning the requested communication strategy policy."""
    registry: dict[str, type[CommunicationPolicy]] = {
        "no_comm": NoCommunicationPolicy,
        "continuous": ContinuousCommunicationPolicy,
        "periodic": PeriodicCommunicationPolicy,
        "selective": SelectiveCommunicationPolicy,
    }
    if strategy_name not in registry:
        raise ValueError(
            f"Unknown communication strategy '{strategy_name}'. "
            f"Valid strategies: {sorted(registry.keys())}"
        )
    return registry[strategy_name](config=config)
