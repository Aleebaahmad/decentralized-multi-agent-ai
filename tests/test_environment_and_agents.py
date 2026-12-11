"""Tests for MPE2 environment wrapper, agent foundation, and no-communication baseline."""

from __future__ import annotations

import numpy as np

from agents.rule_based_agent import RuleBasedAgent
from environment.environment_wrapper import EnvironmentWrapper
from environment.mpe_environment import MPEEnvironmentConfig


def test_environment_initialization_and_reset() -> None:
    config = MPEEnvironmentConfig(max_cycles=100, terminate_on_success=True, benchmark_data=True)
    wrapper = EnvironmentWrapper(config)
    obs, infos = wrapper.reset(seed=42, scenario_type="standard_uniform")
    assert set(wrapper.active_agents) == {"agent_0", "agent_1", "agent_2"}
    for agent_id in wrapper.active_agents:
        assert obs[agent_id].shape == (18,)
        assert np.all(np.isfinite(obs[agent_id]))
    wrapper.close()


def test_observation_processing_and_action_selection() -> None:
    config = MPEEnvironmentConfig(max_cycles=100, terminate_on_success=True)
    wrapper = EnvironmentWrapper(config)
    obs, _ = wrapper.reset(seed=7)
    agents = {
        aid: RuleBasedAgent(agent_id=aid, all_agent_ids=wrapper.active_agents, seed=7 + idx)
        for idx, aid in enumerate(wrapper.active_agents)
    }

    for aid, agent in agents.items():
        result = agent.step(obs[aid], timestep=0)
        assert 0 <= result.selected_action <= 4
        assert len(result.action_probabilities) == 5
        assert np.isclose(sum(result.action_probabilities), 1.0, atol=1e-4)
        assert 0.0 <= result.uncertainty_score <= 1.0
        assert 0.0 <= result.decision_confidence <= 1.0
        assert result.previous_action is None
        assert result.influenced_by_messages is False

    wrapper.close()


def test_no_communication_baseline_episode_completion_and_reproducibility() -> None:
    def run_once(seed: int) -> tuple[int, float, list[int]]:
        config = MPEEnvironmentConfig(max_cycles=100, terminate_on_success=True)
        wrapper = EnvironmentWrapper(config)
        obs, _ = wrapper.reset(seed=seed)
        agents = {
            aid: RuleBasedAgent(agent_id=aid, all_agent_ids=wrapper.active_agents, seed=seed + i)
            for i, aid in enumerate(wrapper.active_agents)
        }
        total_reward = 0.0
        actions_trace: list[int] = []
        t = 0
        while wrapper.active_agents:
            step_actions = {}
            for aid in wrapper.active_agents:
                res = agents[aid].step(obs[aid], timestep=t)
                step_actions[aid] = res.selected_action
                actions_trace.append(res.selected_action)
            obs, rewards, _, _, _ = wrapper.step(step_actions)
            total_reward += sum(rewards.values())
            t += 1
        wrapper.close()
        return t, total_reward, actions_trace

    len1, rew1, trace1 = run_once(seed=42)
    len2, rew2, trace2 = run_once(seed=42)
    assert len1 == len2
    assert np.isclose(rew1, rew2)
    assert trace1 == trace2
    assert 1 <= len1 <= 100


def test_partial_observability_masks_distant_entities() -> None:
    config = MPEEnvironmentConfig(
        observation_mode="partial_radius",
        radius=0.35,
        num_agent_neighbors=2,
        num_landmark_neighbors=3,
        knn_mode="masked",
    )
    wrapper = EnvironmentWrapper(config)
    obs, _ = wrapper.reset(seed=12)
    agent = RuleBasedAgent(
        agent_id="agent_0",
        all_agent_ids=wrapper.active_agents,
        sensing_radius=0.35,
        seed=12,
    )
    res = agent.step(obs["agent_0"], timestep=0)
    # With radius=0.35 in [-1, 1]^2, typically fewer than 3 landmarks are visible at t=0
    assert res.known_landmarks_count <= 3
    if res.known_landmarks_count < 3:
        assert res.uncertainty_details["missing_landmark_info"] is True
        assert res.uncertainty_details["epistemic_uncertainty"] > 0.0
    wrapper.close()
