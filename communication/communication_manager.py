"""Decentralized communication transport layer and message delivery manager."""

from __future__ import annotations

from typing import Any

import numpy as np

from agents.base_agent import AgentStepResult, BaseAgent
from communication.communication_policies import (
    AgentCommHistory,
    CommunicationConfig,
    CommunicationDecision,
    CommunicationPolicy,
    create_communication_policy,
)
from communication.message import Message, MessageType, compute_payload_bytes
from communication.message_logger import MessageLogger


class CommunicationManager:
    """Transports messages between autonomous agents without centrally dictating actions."""

    def __init__(
        self,
        strategy_name: str,
        config: CommunicationConfig,
        seed: int = 0,
        logger: MessageLogger | None = None,
    ) -> None:
        self.strategy_name = strategy_name
        self.config = config
        self.policy: CommunicationPolicy = create_communication_policy(strategy_name, config)
        self.logger = logger if logger is not None else MessageLogger()
        self._rng = np.random.default_rng(seed)
        self._histories: dict[str, AgentCommHistory] = {}
        self._msg_counter: int = 0

    def reset(self, agent_ids: list[str], seed: int) -> None:
        """Reset per-agent communication histories and channel RNG for a new episode."""
        self._rng = np.random.default_rng(seed)
        self._histories = {aid: AgentCommHistory() for aid in agent_ids}
        self._msg_counter = 0

    def process_step(
        self,
        episode_id: str,
        timestep: int,
        agents: dict[str, BaseAgent],
        step_results: dict[str, AgentStepResult],
    ) -> tuple[dict[str, list[Message]], dict[str, CommunicationDecision]]:
        """Evaluate communication decisions for each agent and route delivered messages to inboxes."""
        inboxes: dict[str, list[Message]] = {aid: [] for aid in agents.keys()}
        decisions: dict[str, CommunicationDecision] = {}

        for agent_id, agent in agents.items():
            step_result = step_results[agent_id]
            history = self._histories.setdefault(agent_id, AgentCommHistory())
            decision = self.policy.decide(
                agent_id=agent_id,
                other_agent_ids=agent.other_agent_ids,
                timestep=timestep,
                step_result=step_result,
                belief=agent.belief,
                history=history,
            )
            decisions[agent_id] = decision

            sent_count = 0
            for spec in decision.outgoing_specs[: self.config.max_messages_per_agent_per_step]:
                self._msg_counter += 1
                msg_id = f"{episode_id}_t{timestep}_m{self._msg_counter}"
                payload_bytes = compute_payload_bytes(spec.payload)
                msg_cost = self.config.base_message_cost + self.config.per_byte_cost * payload_bytes
                delivered = bool(self._rng.random() <= self.config.delivery_probability)

                msg = Message(
                    message_id=msg_id,
                    episode_id=episode_id,
                    timestep=timestep,
                    sender_id=agent_id,
                    receiver_id=spec.receiver_id,
                    message_type=spec.message_type,
                    payload=spec.payload,
                    communication_trigger=spec.trigger,
                    uncertainty_at_transmission=step_result.uncertainty_score,
                    payload_bytes=payload_bytes,
                    message_cost=msg_cost,
                    delivered=delivered,
                    influenced_decision=False,
                )
                self.logger.log_message(msg)
                sent_count += 1

                # Update sender anti-redundancy history
                history.last_sent_step[(spec.receiver_id, spec.message_type.value)] = timestep
                if spec.message_type in (MessageType.SHARE, MessageType.ALERT):
                    history.last_shared_target[spec.receiver_id] = step_result.intended_landmark_idx
                    history.last_shared_landmark_count[spec.receiver_id] = step_result.known_landmarks_count

                if delivered and spec.receiver_id in inboxes:
                    inboxes[spec.receiver_id].append(msg)

            self.logger.log_decision(
                episode_id=episode_id,
                timestep=timestep,
                agent_id=agent_id,
                strategy=self.strategy_name,
                should_communicate=decision.should_communicate,
                reason=decision.reason,
                num_messages_sent=sent_count,
                uncertainty_score=step_result.uncertainty_score,
            )

        return inboxes, decisions
