"""Entrypoint for Decentralized Multi-Agent AI simulation (preserves legacy MPE2 random loop)."""

from __future__ import annotations

import argparse
import json

from mpe2 import simple_spread_v4

from communication.communication_policies import CommunicationConfig
from environment.mpe_environment import MPEEnvironmentConfig
from evaluation.metrics import run_simulation_episode


def run_legacy_random_simulation(seed: int = 42, render_mode: str | None = "human") -> None:
    """Original random-action MPE2 Simple Spread simulation preserved for baseline reference."""
    env = simple_spread_v4.parallel_env(
        N=3,
        max_cycles=100,
        render_mode=render_mode,
    )
    observations, _ = env.reset(seed=seed)
    print("Observation of agent_0:")
    print(observations["agent_0"])
    print("Action space of agent_0:")
    print(env.action_space("agent_0"))
    print("Agents:", env.agents)

    while env.agents:
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        _, rewards, _, _, _ = env.step(actions)
        print("Rewards:", rewards)

    env.close()
    print("Simulation completed!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Decentralized Multi-Agent AI with Intelligent Selective Communication"
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Run the original MPE2 random-action simulation.",
    )
    parser.add_argument(
        "--strategy",
        choices=["no_comm", "continuous", "periodic", "selective"],
        default="selective",
        help="Communication strategy for decentralized cooperative agents.",
    )
    parser.add_argument(
        "--observation-mode",
        choices=["full_clean", "partial_radius", "noisy_obs", "partial_and_noisy"],
        default="partial_radius",
        help="Observability and sensor-uncertainty regime.",
    )
    parser.add_argument(
        "--scenario",
        choices=[
            "standard_uniform",
            "clustered_agents",
            "clustered_landmarks",
            "symmetric_conflict",
        ],
        default="standard_uniform",
        help="Initial spatial scenario configuration.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic simulation seed.")
    parser.add_argument("--render", action="store_true", help="Enable human pygame rendering.")
    args = parser.parse_args()

    if args.legacy:
        run_legacy_random_simulation(
            seed=args.seed,
            render_mode="human" if args.render else None,
        )
        return

    env_cfg = MPEEnvironmentConfig.from_yaml(
        "config/environment.yaml",
        observation_mode=args.observation_mode,
    )
    if args.render:
        env_cfg = MPEEnvironmentConfig(**{**env_cfg.to_dict(), "render_mode": "human"})
    comm_cfg = CommunicationConfig.from_yaml("config/communication.yaml")

    result = run_simulation_episode(
        episode_id=f"cli_{args.strategy}_{args.seed}",
        seed=args.seed,
        strategy_name=args.strategy,
        env_config=env_cfg,
        comm_config=comm_cfg,
        scenario_type=args.scenario,
        split="cli",
    )
    print(json.dumps(result.outcome_record, indent=2))


if __name__ == "__main__":
    main()
