"""Reusable locomotion helpers for Gobot RL examples and tasks."""

from __future__ import annotations

from gobot.rl.runtime import (
    LocomotionBatchSpec,
    NativeLocomotionBatchBackend,
)

from .base import LocomotionBatchEnv, LocomotionControlCfg, LocomotionNoiseCfg
from .command import (
    UniformVelocityCommandCfg,
    UniformVelocityCommandRanges,
    VelocityCommandStage,
)
from .observation import (
    VELOCITY_DEPLOYABLE_OBS_SCHEMA_VERSION,
    VELOCITY_GAIT_CLOCK_OBS_SCHEMA_VERSION,
    VELOCITY_OBS_SCHEMA_VERSION,
    VelocityActorObservationAssembler,
    build_velocity_actor_observation,
    observation_field_slices,
    proprioception_dim,
    velocity_actor_observation_schema,
    velocity_critic_observation_schema,
)

__all__ = [
    "LocomotionBatchEnv",
    "LocomotionBatchSpec",
    "LocomotionControlCfg",
    "LocomotionNoiseCfg",
    "NativeLocomotionBatchBackend",
    "UniformVelocityCommandCfg",
    "UniformVelocityCommandRanges",
    "VELOCITY_DEPLOYABLE_OBS_SCHEMA_VERSION",
    "VELOCITY_GAIT_CLOCK_OBS_SCHEMA_VERSION",
    "VELOCITY_OBS_SCHEMA_VERSION",
    "VelocityActorObservationAssembler",
    "VelocityCommandStage",
    "build_velocity_actor_observation",
    "observation_field_slices",
    "proprioception_dim",
    "velocity_actor_observation_schema",
    "velocity_critic_observation_schema",
]

from .config import FootCfg, LocomotionRobotCfg, VelocityTaskCfg
from .heading_hold import (
    HeadingHoldCfg,
    HeadingHoldController,
    HeadingHoldStepInfo,
    HeadingPerturbationCfg,
    HeadingSensorPerturber,
)

def make_velocity_env(cfg, *, backend="mujoco-cpu", num_envs=64, device=None, seed=42, **kwargs):
    """Create a typed velocity environment from an authored scene and robot profile."""
    if backend == "mujoco-cpu":
        from .cpu_env import CpuVelocityEnv
        env = CpuVelocityEnv(cfg, num_envs=num_envs, device=device or "cpu", seed=seed, **kwargs)
    elif backend == "mujoco-warp":
        from .warp_env import WarpVelocityEnv
        env = WarpVelocityEnv(cfg, num_envs=num_envs, device=device or "cuda:0", seed=seed, **kwargs)
    else:
        raise ValueError(f"unsupported velocity backend {backend!r}")
    if cfg.observations.history_length > 1:
        from .history import HistoryVelocityEnv
        env = HistoryVelocityEnv(env, cfg.observations.history_length)
    if cfg.gait.enabled:
        from .natural_gait import NaturalGaitEnv
        env = NaturalGaitEnv(env)
    return env

__all__ += [
    "FootCfg",
    "HeadingHoldCfg",
    "HeadingHoldController",
    "HeadingHoldStepInfo",
    "HeadingPerturbationCfg",
    "HeadingSensorPerturber",
    "LocomotionRobotCfg",
    "VelocityTaskCfg",
    "make_velocity_env",
]
