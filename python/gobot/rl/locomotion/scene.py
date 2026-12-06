"""Shared locomotion scene-to-runtime compilation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gobot
from gobot.rl.common.scene_utils import (
    apply_mujoco_solver_settings,
    configure_position_drives,
    find_robot_node as _find_robot_node_by_name,
    joint_gain_array,
    terrain_generator_config,
    terrain_spawn_origins,
)

from .config import VelocityTaskCfg


def find_robot_node(context: gobot.AppContext, cfg: VelocityTaskCfg):
    return _find_robot_node_by_name(context.root, cfg.robot_name)


def configure_robot_drives(robot, cfg: VelocityTaskCfg) -> None:
    if cfg.robot is None:
        raise ValueError("velocity task requires a robot profile")
    configure_position_drives(
        robot,
        joint_names=cfg.joint_names,
        kp=cfg.kp,
        kd=cfg.kd,
        effort_limit=cfg.robot.effort_limit,
        armature=cfg.robot.armature,
        velocity_limit=cfg.robot.velocity_limit,
    )


def prepare_velocity_scene(
    cfg: VelocityTaskCfg,
    *,
    context: gobot.AppContext | None = None,
    load_scene: bool = True,
) -> tuple[gobot.AppContext, Any, Any]:
    runtime_context = context if context is not None else gobot.app.context()
    runtime_context.set_project_path(str(Path(cfg.project_path).resolve()))
    if load_scene:
        runtime_context.load_scene(cfg.scene_path)
    robot = find_robot_node(runtime_context, cfg)
    terrain = runtime_context.root.find(cfg.terrain_node_path)
    if terrain is None or terrain.generation_error:
        raise RuntimeError(f"missing or invalid terrain at {cfg.terrain_node_path!r}")

    runtime_context.fixed_time_step = float(cfg.physics_dt)
    kp = joint_gain_array(cfg.kp, len(cfg.joint_names))
    kd = joint_gain_array(cfg.kd, len(cfg.joint_names))
    runtime_context.set_default_joint_gains(
        {
            "position_stiffness": float(kp[0]),
            "velocity_damping": float(kd[0]),
            "integral_gain": 0.0,
            "integral_limit": 0.0,
        }
    )
    apply_mujoco_solver_settings(runtime_context, cfg.mujoco_solver_settings)
    configure_robot_drives(robot, cfg)
    return runtime_context, robot, terrain


__all__ = [
    "configure_robot_drives",
    "find_robot_node",
    "joint_gain_array",
    "prepare_velocity_scene",
    "terrain_generator_config",
    "terrain_spawn_origins",
]
