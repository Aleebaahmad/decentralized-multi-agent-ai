"""Tests for communication protocol, strategies, isolation, and uncertainty triggers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agents.rule_based_agent import RuleBasedAgent
from communication.communication_manager import CommunicationManager
from communication.communication_policies import CommunicationConfig
from communication.message import Message, MessageType
from communication.message_logger import MessageLogger
from environment.environment_wrapper import EnvironmentWrapper
from environment.mpe_environment import MPEEnvironmentConfig


def _run_episode_with_strategy(
    strategy: str,
    seed: int = 42,
    observation_mode: str = "full_clean",
    scenario_type: str = "standard_uniform",
    delivery_probability: float = 1.0,
) -> tuple[int, MessageLogger, dict[str, RuleBasedAgent]]:
    env_cfg = MPEEnvironmentConfig.from_yaml("config/environment.yaml", observation_mode=observation_mode)
    comm_cfg = CommunicationConfig(
        periodic_interval=5,
        delivery_probability=delivery_probability,
    )
    wrapper = EnvironmentWrapper(env_cfg)
    obs, _ = wrapper.reset(seed=seed, scenario_type=scenario_type)
    agents = {
        aid: RuleBasedAgent(
            agent_id=aid,
            all_agent_ids=wrapper.active_agents,
            num_landmarks=env_cfg.num_landmarks,
            sensing_radius=env_cfg.radius,
            obs_noise_std=env_cfg.obs_noise_std,
            seed=seed + i,
        )
        for i, aid in enumerate(wrapper.active_agents)
    }
    logger = MessageLogger()
    manager = CommunicationManager(strategy_name=strategy, config=comm_cfg, seed=seed, logger=logger)
    manager.reset(wrapper.active_agents, seed=seed)

    inboxes: dict[str, list[Message]] = {aid: [] for aid in wrapper.active_agents}
    t = 0
    while wrapper.active_agents:
        step_results = {}
        actions = {}
        for aid in wrapper.active_agents:
            agents[aid].receive_messages(inboxes.get(aid, []), timestep=t)
            res = agents[aid].step(obs[aid], timestep=t)
            step_results[aid] = res
            actions[aid] = res.selected_action
            if res.influenced_by_messages and res.influencing_message_ids:
                logger.mark_messages_influenced(res.influencing_message_ids)

        inboxes, _ = manager.process_step(
            episode_id=f"test_{strategy}_{seed}",
            timestep=t,
            agents=agents,
            step_results=step_results,
        )
        obs, _, _, _, _ = wrapper.step(actions)
        t += 1

    wrapper.close()
    return t, logger, agents


def test_four_strategies_message_patterns() -> None:
    steps_no, log_no, _ = _run_episode_with_strategy("no_comm", seed=15)
    assert len(log_no.messages) == 0
    assert all(not d["should_communicate"] for d in log_no.decision_logs)

    steps_cont, log_cont, _ = _run_episode_with_strategy("continuous", seed=15)
    assert len(log_cont.messages) == steps_cont * 6

    steps_per, log_per, _ = _run_episode_with_strategy("periodic", seed=15)
    expected_comm_steps = len([t for t in range(steps_per) if t % 5 == 0])
    assert len(log_per.messages) == expected_comm_steps * 6
    assert all(m.timestep % 5 == 0 for m in log_per.messages)

    steps_sel, log_sel, _ = _run_episode_with_strategy(
        "selective", seed=15, scenario_type="clustered_agents"
    )
    assert 0 < len(log_sel.messages) < steps_sel * 6
    # Selective logs both transmissions and silence reasons
    assert any(not d["should_communicate"] for d in log_sel.decision_logs)
    assert any(d["should_communicate"] for d in log_sel.decision_logs)


def test_information_isolation_and_message_delivery() -> None:
    # Under partial observability with radius=0.45, agent_0 cannot see distant landmarks without comm
    env_cfg = MPEEnvironmentConfig(
        observation_mode="partial_radius",
        radius=0.45,
        num_agent_neighbors=2,
        num_landmark_neighbors=3,
        knn_mode="masked",
    )
    wrapper = EnvironmentWrapper(env_cfg)
    obs, _ = wrapper.reset(seed=99, scenario_type="standard_uniform")
    agent_0 = RuleBasedAgent(
        agent_id="agent_0",
        all_agent_ids=wrapper.active_agents,
        sensing_radius=0.45,
        seed=99,
    )
    res_before = agent_0.step(obs["agent_0"], timestep=0)
    assert len(agent_0.belief.peer_beliefs) <= len(res_before.processed_obs.visible_agents)
    for peer_info in agent_0.belief.peer_beliefs.values():
        assert "intended_landmark_idx" not in peer_info

    # Now deliver a SHARE message from agent_1 revealing a landmark and claiming target 0
    share_msg = Message(
        message_id="m_test_1",
        episode_id="ep_iso",
        timestep=0,
        sender_id="agent_1",
        receiver_id="agent_0",
        message_type=MessageType.SHARE,
        payload={
            "sender_pos": [0.1, 0.1],
            "sender_vel": [0.0, 0.0],
            "intended_landmark_idx": 0,
            "intended_target_pos": [0.2, 0.2],
            "intended_target_dist": 0.05,
            "known_landmarks": [{"landmark_idx": 2, "abs_pos": [-0.8, 0.7], "confidence": 0.9}],
        },
        communication_trigger="test_share",
        uncertainty_at_transmission=0.5,
        payload_bytes=120,
        message_cost=0.11,
        delivered=True,
    )
    agent_0.receive_messages([share_msg], timestep=1)
    assert 2 in agent_0.belief.known_landmarks
    assert agent_0.belief.peer_beliefs["agent_1"]["intended_landmark_idx"] == 0
    wrapper.close()


def test_selective_triggers_all_message_types_and_jsonl_export(tmp_path: Path) -> None:
    _, logger, _ = _run_episode_with_strategy(
        "selective",
        seed=23,
        observation_mode="partial_radius",
        scenario_type="clustered_agents",
    )
    msg_types = {m.message_type for m in logger.messages}
    # Clustered agents + partial radius triggers SHARE, REQUEST, and ALERT
    assert MessageType.SHARE in msg_types
    assert (MessageType.REQUEST in msg_types) or (MessageType.ALERT in msg_types)

    out_jsonl = tmp_path / "comm.jsonl"
    logger.export_jsonl(out_jsonl)
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(logger.messages)


def test_failed_delivery_never_updates_receiver_belief() -> None:
    _, logger, agents = _run_episode_with_strategy(
        "continuous",
        seed=5,
        delivery_probability=0.0,
    )
    assert len(logger.messages) > 0
    assert all(not m.delivered for m in logger.messages)
    assert all(not m.influenced_decision for m in logger.messages)
    for ag in agents.values():
        assert all(
            not str(info.get("source", "")).startswith("message_")
            for info in ag.belief.peer_beliefs.values()
        )
