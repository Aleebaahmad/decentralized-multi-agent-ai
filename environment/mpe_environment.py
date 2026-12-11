"""MPE2 Simple Spread environment configuration and factory."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml
from mpe2 import simple_spread_v4


@dataclass(frozen=True)
class MPEEnvironmentConfig:
    """Configuration for MPE2 Simple Spread simulation."""

    env_name: str = "simple_spread_v4"
    num_agents: int = 3
    num_landmarks: int = 3
    max_cycles: int = 100
    local_ratio: float = 0.5
    continuous_actions: bool = False
    dynamic_rescaling: bool = True
    benchmark_data: bool = True
    terminate_on_success: bool = True
    render_mode: str | None = None
    observation_mode: str = "full_clean"
    radius: float | None = None
    num_agent_neighbors: int | None = None
    num_landmark_neighbors: int | None = None
    knn_mode: str = "compact"
    obs_noise_std: float = 0.0

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        observation_mode: str = "full_clean",
    ) -> "MPEEnvironmentConfig":
        """Load environment config and apply the requested observation mode."""
        with Path(config_path).open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)

        env_cfg = raw.get("environment", {})
        modes = raw.get("observation_modes", {})
        if observation_mode not in modes:
            raise ValueError(
                f"Unknown observation_mode '{observation_mode}'. "
                f"Available: {sorted(modes.keys())}"
            )
        mode_cfg = modes[observation_mode]
        return cls(
            env_name=env_cfg.get("env_name", "simple_spread_v4"),
            num_agents=int(env_cfg.get("num_agents", 3)),
            num_landmarks=int(env_cfg.get("num_landmarks", 3)),
            max_cycles=int(env_cfg.get("max_cycles", 100)),
            local_ratio=float(env_cfg.get("local_ratio", 0.5)),
            continuous_actions=bool(env_cfg.get("continuous_actions", False)),
            dynamic_rescaling=bool(env_cfg.get("dynamic_rescaling", True)),
            benchmark_data=bool(env_cfg.get("benchmark_data", True)),
            terminate_on_success=bool(env_cfg.get("terminate_on_success", True)),
            render_mode=env_cfg.get("render_mode", None),
            observation_mode=observation_mode,
            radius=mode_cfg.get("radius", None),
            num_agent_neighbors=mode_cfg.get("num_agent_neighbors", None),
            num_landmark_neighbors=mode_cfg.get("num_landmark_neighbors", None),
            knn_mode=str(mode_cfg.get("knn_mode", "compact")),
            obs_noise_std=float(mode_cfg.get("obs_noise_std", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a JSON-serializable dictionary."""
        return asdict(self)


def create_simple_spread_env(config: MPEEnvironmentConfig) -> Any:
    """Create a PettingZoo parallel MPE2 simple_spread_v4 environment."""
    if config.env_name != "simple_spread_v4":
        raise ValueError(f"Unsupported environment: {config.env_name}")
    if config.num_landmarks != config.num_agents:
        raise ValueError(
            "simple_spread_v4 enforces num_landmarks == num_agents "
            f"(got {config.num_landmarks} vs {config.num_agents})."
        )

    return simple_spread_v4.parallel_env(
        N=config.num_agents,
        local_ratio=config.local_ratio,
        max_cycles=config.max_cycles,
        continuous_actions=config.continuous_actions,
        render_mode=config.render_mode,
        dynamic_rescaling=config.dynamic_rescaling,
        benchmark_data=config.benchmark_data,
        terminate_on_success=config.terminate_on_success,
        num_agent_neighbors=config.num_agent_neighbors,
        num_landmark_neighbors=config.num_landmark_neighbors,
        radius=config.radius,
        knn_mode=config.knn_mode,
    )
