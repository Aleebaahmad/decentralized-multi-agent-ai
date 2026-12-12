"""Episode simulation runner and standardized multi-agent evaluation metrics."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agents.base_agent import AgentStepResult
from agents.rule_based_agent import RuleBasedAgent
from communication.communication_manager import CommunicationManager
from communication.communication_policies import (
    CommunicationConfig,
    CommunicationDecision,
)
from communication.message import Message, MessageType
from communication.message_logger import MessageLogger
from environment.environment_wrapper import EnvironmentWrapper, GroundTruthStepMetrics
from environment.mpe_environment import MPEEnvironmentConfig


@dataclass
class EpisodeRunOutput:
    """Structured records produced by running one complete MPE2 simulation episode."""

    episode_record: dict[str, Any]
    outcome_record: dict[str, Any]
    observation_records: list[dict[str, Any]]
    decision_records: list[dict[str, Any]]
    communication_records: list[dict[str, Any]]
    comm_decision_logs: list[dict[str, Any]]
    simulation_frames: list[dict[str, Any]] = field(default_factory=list)


def compute_coordination_efficiency(
    final_landmark_coverage: float,
    task_success: bool,
    completion_time: int,
    maximum_cycles: int,
    collision_frequency: float,
    total_communication_cost: float,
    episode_length: int,
) -> float:
    """Compute bounded [0, 1] coordination efficiency combining coverage, speed, safety, and parsimony."""
    coverage_score = float(final_landmark_coverage)
    if task_success and maximum_cycles > 0:
        speed_score = max(0.0, float(maximum_cycles - completion_time + 1) / float(maximum_cycles))
    else:
        speed_score = 0.0
    safety_score = 1.0 / (1.0 + max(0.0, float(collision_frequency)))
    cost_per_step = float(total_communication_cost) / float(max(1, episode_length))
    comm_parsimony = 1.0 / (1.0 + max(0.0, cost_per_step))

    efficiency = (
        0.40 * coverage_score
        + 0.25 * speed_score
        + 0.20 * safety_score
        + 0.15 * comm_parsimony
    )
    return round(float(efficiency), 6)


def _capture_simulation_frame(
    timestep: int,
    ground_truth: GroundTruthStepMetrics,
    agents: dict[str, RuleBasedAgent],
    step_results: dict[str, AgentStepResult],
    communication_decisions: dict[str, CommunicationDecision],
    messages: list[Message],
) -> dict[str, Any]:
    """Serialize one actual simulator step for optional interactive replay."""
    return {
        "timestep": timestep,
        "positions": ground_truth.agent_positions,
        "landmarks": ground_truth.landmark_positions,
        "coverage_ratio": float(ground_truth.landmark_coverage_ratio),
        "collisions": int(ground_truth.pairwise_collisions),
        "agents": {
            aid: {
                "position": ground_truth.agent_positions[aid],
                "observation": {
                    "position": res.processed_obs.self_pos.astype(float).tolist(),
                    "velocity": res.processed_obs.self_vel.astype(float).tolist(),
                    "visible_landmarks": [
                        {
                            "landmark_idx": int(lm["landmark_idx"]),
                            "position": np.asarray(lm["abs_pos"], dtype=float).tolist(),
                            "distance": float(lm["distance"]),
                        }
                        for lm in res.processed_obs.visible_landmarks
                    ],
                    "visible_agents": [
                        {
                            "agent_id": str(peer["agent_id"]),
                            "position": np.asarray(peer["abs_pos"], dtype=float).tolist(),
                            "distance": float(peer["distance"]),
                        }
                        for peer in res.processed_obs.visible_agents
                    ],
                    "noise_std": float(res.processed_obs.obs_noise_std),
                },
                "belief": {
                    "known_landmarks": [
                        {
                            "landmark_idx": int(lm_idx),
                            "position": np.asarray(info["abs_pos"], dtype=float).tolist(),
                            "source": str(info.get("source", "unknown")),
                            "confidence": float(info.get("confidence", 1.0)),
                            "last_updated_step": int(
                                info.get("last_updated_step", timestep)
                            ),
                        }
                        for lm_idx, info in sorted(
                            agents[aid].belief.known_landmarks.items()
                        )
                    ],
                    "peer_beliefs": [
                        {
                            "agent_id": str(peer_id),
                            "position": (
                                np.asarray(info["abs_pos"], dtype=float).tolist()
                                if "abs_pos" in info
                                else None
                            ),
                            "intended_landmark_idx": info.get(
                                "intended_landmark_idx"
                            ),
                            "source": str(info.get("source", "unknown")),
                            "last_updated_step": int(
                                info.get("last_updated_step", timestep)
                            ),
                        }
                        for peer_id, info in sorted(
                            agents[aid].belief.peer_beliefs.items()
                        )
                    ],
                    "pending_requests": list(agents[aid].belief.pending_requests),
                    "received_alerts": list(agents[aid].belief.received_alerts),
                },
                "decision": {
                    "selected_action": int(res.selected_action),
                    "action_probabilities": list(res.action_probabilities),
                    "decision_confidence": float(res.decision_confidence),
                    "uncertainty_score": float(res.uncertainty_score),
                    "uncertainty_details": dict(res.uncertainty_details),
                    "decision_reason": res.decision_reason,
                    "intended_landmark_idx": res.intended_landmark_idx,
                    "intended_target_pos": (
                        np.asarray(res.intended_target_pos, dtype=float).tolist()
                        if res.intended_target_pos is not None
                        else None
                    ),
                    "intended_target_dist": res.intended_target_dist,
                    "known_landmarks_count": res.known_landmarks_count,
                    "action_without_messages": int(res.action_without_messages),
                    "influenced_by_messages": bool(res.influenced_by_messages),
                },
                "communication_decision": {
                    "should_communicate": bool(
                        communication_decisions[aid].should_communicate
                    ),
                    "reason": communication_decisions[aid].reason,
                },
            }
            for aid, res in step_results.items()
        },
        "communication_events": [message.to_record() for message in messages],
    }


def run_simulation_episode(
    episode_id: str,
    seed: int,
    strategy_name: str,
    env_config: MPEEnvironmentConfig,
    comm_config: CommunicationConfig,
    scenario_type: str = "standard_uniform",
    split: str = "unspecified",
    agent_policy_name: str = "rule_based_cooperative",
    wrapper: EnvironmentWrapper | None = None,
    include_simulation_frames: bool = False,
) -> EpisodeRunOutput:
    """Execute one MPE2 episode, optionally retaining per-step frames for replay."""
    owns_wrapper = wrapper is None
    if wrapper is None:
        wrapper = EnvironmentWrapper(env_config)
    observations, _ = wrapper.reset(seed=seed, scenario_type=scenario_type)
    agent_ids = list(wrapper.active_agents)

    agents: dict[str, RuleBasedAgent] = {
        aid: RuleBasedAgent(
            agent_id=aid,
            all_agent_ids=agent_ids,
            num_landmarks=env_config.num_landmarks,
            sensing_radius=env_config.radius,
            obs_noise_std=env_config.obs_noise_std,
            belief_ttl_steps=comm_config.belief_ttl_steps,
            collision_risk_distance=comm_config.collision_risk_distance,
            conflict_distance_margin=comm_config.conflict_distance_margin,
            seed=seed * 31 + idx,
        )
        for idx, aid in enumerate(agent_ids)
    }

    msg_logger = MessageLogger()
    comm_manager = CommunicationManager(
        strategy_name=strategy_name,
        config=comm_config,
        seed=seed * 17 + 3,
        logger=msg_logger,
    )
    comm_manager.reset(agent_ids, seed=seed * 17 + 3)

    observation_records: list[dict[str, Any]] = []
    decision_records: list[dict[str, Any]] = []
    simulation_frames: list[dict[str, Any]] = []

    inboxes: dict[str, list[Message]] = {aid: [] for aid in agent_ids}
    timestep = 0
    total_episode_reward = 0.0
    agent_reward_sums = {aid: 0.0 for aid in agent_ids}
    total_collisions = 0
    total_conflicts = 0
    episode_terminated = False
    episode_truncated = False
    last_gt: GroundTruthStepMetrics | None = None

    while wrapper.active_agents:
        active_ids = list(wrapper.active_agents)
        first_message_index = len(msg_logger.messages)
        step_results = {}
        actions: dict[str, int] = {}
        intended_targets: dict[str, Any] = {}

        for aid in active_ids:
            agents[aid].receive_messages(inboxes.get(aid, []), timestep=timestep)
            res = agents[aid].step(observations[aid], timestep=timestep)
            step_results[aid] = res
            actions[aid] = res.selected_action
            intended_targets[aid] = res.intended_target_pos
            if res.influenced_by_messages and res.influencing_message_ids:
                msg_logger.mark_messages_influenced(res.influencing_message_ids)

        # Evaluate communication decisions (transmit or remain silent)
        next_inboxes, comm_decisions = comm_manager.process_step(
            episode_id=episode_id,
            timestep=timestep,
            agents=agents,
            step_results=step_results,
        )

        # Ground truth pre-step positions & target conflicts for evaluation only
        gt_pre: GroundTruthStepMetrics = wrapper.get_ground_truth_metrics(
            intended_targets=intended_targets
        )

        # Step the MPE2 environment
        next_obs, rewards, terminations, truncations, _ = wrapper.step(actions)

        # Ground truth post-step collisions and coverage after physics update
        gt_post: GroundTruthStepMetrics = wrapper.get_ground_truth_metrics(
            intended_targets=intended_targets
        )
        last_gt = gt_post

        step_reward_total = sum(float(rewards.get(aid, 0.0)) for aid in active_ids)
        total_episode_reward += step_reward_total
        total_collisions += gt_post.pairwise_collisions
        total_conflicts += gt_pre.coordination_conflicts

        episode_terminated = any(bool(terminations.get(aid, False)) for aid in active_ids)
        episode_truncated = any(bool(truncations.get(aid, False)) for aid in active_ids)

        for aid in active_ids:
            res = step_results[aid]
            p_obs = res.processed_obs
            agent_reward = float(rewards.get(aid, 0.0))
            agent_reward_sums[aid] += agent_reward

            nearest_lm_obs = (
                min(float(lm["distance"]) for lm in p_obs.visible_landmarks)
                if p_obs.visible_landmarks
                else -1.0
            )
            nearest_ag_obs = (
                min(float(ag["distance"]) for ag in p_obs.visible_agents)
                if p_obs.visible_agents
                else -1.0
            )

            observation_records.append(
                {
                    "episode_id": episode_id,
                    "timestep": timestep,
                    "agent_id": aid,
                    "observation_vector": json.dumps(
                        [round(float(x), 6) for x in p_obs.raw_observation.tolist()]
                    ),
                    "obs_vel_x": round(float(p_obs.self_vel[0]), 6),
                    "obs_vel_y": round(float(p_obs.self_vel[1]), 6),
                    "obs_pos_x": round(float(p_obs.self_pos[0]), 6),
                    "obs_pos_y": round(float(p_obs.self_pos[1]), 6),
                    "visible_landmarks_count": len(p_obs.visible_landmarks),
                    "visible_agents_count": len(p_obs.visible_agents),
                    "nearest_landmark_dist_obs": round(nearest_lm_obs, 6),
                    "nearest_agent_dist_obs": round(nearest_ag_obs, 6),
                    "observation_noise_std": round(float(p_obs.obs_noise_std), 6),
                    "known_landmarks_belief_count": res.known_landmarks_count,
                    "local_env_summary": json.dumps(
                        {
                            "obs_change_mag": round(p_obs.observation_change_magnitude, 5),
                            "visible_lm_indices": [lm["landmark_idx"] for lm in p_obs.visible_landmarks],
                            "visible_peer_ids": [ag["agent_id"] for ag in p_obs.visible_agents],
                        }
                    ),
                }
            )

            comm_dec = comm_decisions[aid]
            true_pos = gt_post.agent_positions[aid]
            decision_records.append(
                {
                    "episode_id": episode_id,
                    "timestep": timestep,
                    "agent_id": aid,
                    "selected_action": int(res.selected_action),
                    "previous_action": int(res.previous_action) if res.previous_action is not None else -1,
                    "action_probabilities": json.dumps(res.action_probabilities),
                    "decision_confidence": round(float(res.decision_confidence), 6),
                    "uncertainty_score": round(float(res.uncertainty_score), 6),
                    "action_entropy": float(res.uncertainty_details["action_entropy"]),
                    "epistemic_uncertainty": float(res.uncertainty_details["epistemic_uncertainty"]),
                    "coordination_uncertainty": float(res.uncertainty_details["coordination_uncertainty"]),
                    "decision_reason": res.decision_reason,
                    "decision_features": json.dumps(res.decision_features),
                    "comm_decision_sent": bool(comm_dec.should_communicate),
                    "comm_decision_reason": comm_dec.reason,
                    "influenced_by_messages": bool(res.influenced_by_messages),
                    "agent_pos_x_true": round(float(true_pos[0]), 6),
                    "agent_pos_y_true": round(float(true_pos[1]), 6),
                    "nearest_landmark_dist_true": round(
                        float(gt_post.nearest_landmark_dists[aid]), 6
                    ),
                    "assigned_landmark_dist_true": round(
                        float(gt_post.assigned_landmark_dists[aid]), 6
                    ),
                    "step_collisions_agent": int(gt_post.agent_collision_counts[aid]),
                    "step_conflicts_team": int(gt_pre.coordination_conflicts),
                    "landmark_coverage_ratio": round(float(gt_post.landmark_coverage_ratio), 6),
                    "task_completed_step": bool(gt_post.all_landmarks_covered),
                    "env_reward": round(agent_reward, 6),
                }
            )

        if include_simulation_frames:
            simulation_frames.append(
                _capture_simulation_frame(
                    timestep=timestep,
                    ground_truth=gt_post,
                    agents=agents,
                    step_results=step_results,
                    communication_decisions=comm_decisions,
                    messages=msg_logger.messages[first_message_index:],
                )
            )

        observations = next_obs
        inboxes = next_inboxes
        timestep += 1

    if owns_wrapper:
        wrapper.close()

    episode_length = timestep
    final_coverage = last_gt.landmark_coverage_ratio if last_gt is not None else 0.0
    task_success = bool(last_gt.all_landmarks_covered) if last_gt is not None else False
    completion_time = episode_length if task_success else env_config.max_cycles

    collision_frequency = float(total_collisions) / float(max(1, episode_length))
    conflict_frequency = float(total_conflicts) / float(max(1, episode_length))

    messages = msg_logger.messages
    if include_simulation_frames:
        message_status = {
            message.message_id: {
                "delivered": bool(message.delivered),
                "influenced_decision": bool(message.influenced_decision),
            }
            for message in messages
        }
        for frame in simulation_frames:
            for event in frame["communication_events"]:
                status = message_status.get(event["message_id"])
                if status is not None:
                    event.update(status)
    total_messages_attempted = len(messages)
    delivered_msgs = [m for m in messages if m.delivered]
    total_messages_delivered = len(delivered_msgs)
    messages_share = sum(1 for m in messages if m.message_type == MessageType.SHARE)
    messages_request = sum(1 for m in messages if m.message_type == MessageType.REQUEST)
    messages_alert = sum(1 for m in messages if m.message_type == MessageType.ALERT)
    total_comm_cost = sum(float(m.message_cost) for m in messages)
    influenced_count = sum(1 for m in delivered_msgs if m.influenced_decision)
    message_influence_rate = (
        float(influenced_count) / float(total_messages_delivered)
        if total_messages_delivered > 0
        else 0.0
    )

    avg_agent_reward = (
        sum(agent_reward_sums.values()) / float(max(1, len(agent_ids)))
    )

    coordination_efficiency = compute_coordination_efficiency(
        final_landmark_coverage=final_coverage,
        task_success=task_success,
        completion_time=completion_time,
        maximum_cycles=env_config.max_cycles,
        collision_frequency=collision_frequency,
        total_communication_cost=total_comm_cost,
        episode_length=episode_length,
    )

    exp_config_summary = {
        "environment": env_config.to_dict(),
        "scenario_type": scenario_type,
        "communication_strategy": strategy_name,
        "periodic_interval": comm_config.periodic_interval,
        "uncertainty_threshold": comm_config.uncertainty_threshold,
        "confidence_threshold": comm_config.confidence_threshold,
        "base_message_cost": comm_config.base_message_cost,
        "per_byte_cost": comm_config.per_byte_cost,
        "delivery_probability": comm_config.delivery_probability,
    }

    episode_record = {
        "episode_id": episode_id,
        "random_seed": int(seed),
        "environment_name": env_config.env_name,
        "number_of_agents": int(env_config.num_agents),
        "number_of_landmarks": int(env_config.num_landmarks),
        "maximum_cycles": int(env_config.max_cycles),
        "episode_length": int(episode_length),
        "terminated": bool(episode_terminated),
        "truncated": bool(episode_truncated),
        "observation_mode": env_config.observation_mode,
        "scenario_type": scenario_type,
        "communication_strategy": strategy_name,
        "agent_policy": agent_policy_name,
        "split": split,
        "experimental_configuration": json.dumps(exp_config_summary, sort_keys=True),
    }

    outcome_record = {
        "episode_id": episode_id,
        "random_seed": int(seed),
        "communication_strategy": strategy_name,
        "observation_mode": env_config.observation_mode,
        "scenario_type": scenario_type,
        "split": split,
        "total_episode_reward": round(float(total_episode_reward), 6),
        "average_agent_reward": round(float(avg_agent_reward), 6),
        "task_success": bool(task_success),
        "completion_time": int(completion_time),
        "final_landmark_coverage": round(float(final_coverage), 6),
        "total_collisions": int(total_collisions),
        "collision_frequency": round(float(collision_frequency), 6),
        "total_conflicts": int(total_conflicts),
        "conflict_frequency": round(float(conflict_frequency), 6),
        "total_messages_attempted": int(total_messages_attempted),
        "total_messages_delivered": int(total_messages_delivered),
        "messages_share": int(messages_share),
        "messages_request": int(messages_request),
        "messages_alert": int(messages_alert),
        "total_communication_cost": round(float(total_comm_cost), 6),
        "message_influence_rate": round(float(message_influence_rate), 6),
        "coordination_efficiency": float(coordination_efficiency),
    }

    return EpisodeRunOutput(
        episode_record=episode_record,
        outcome_record=outcome_record,
        observation_records=observation_records,
        decision_records=decision_records,
        communication_records=msg_logger.to_event_records(),
        comm_decision_logs=msg_logger.decision_logs,
        simulation_frames=simulation_frames,
    )
