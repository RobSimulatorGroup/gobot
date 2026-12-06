"""Shared locomotion scene-to-runtime compilation helpers."""

from __future__ import annotations

from typing import Any

import gobot
from gobot.rl.common.scene_utils import (
    configure_position_drives,
    find_robot_node as _find_robot_node_by_name,
    joint_gain_array,
    prepare_robot_scene,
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
    if cfg.robot is None:
        raise ValueError("velocity task requires a robot profile")
    return prepare_robot_scene(
        project_path=cfg.project_path,
        scene_path=cfg.scene_path,
        robot_name=cfg.robot_name,
        physics_dt=cfg.physics_dt,
        joint_names=cfg.joint_names,
        kp=cfg.kp,
        kd=cfg.kd,
        effort_limit=cfg.robot.effort_limit,
        armature=cfg.robot.armature,
        velocity_limit=cfg.robot.velocity_limit,
        solver_settings=cfg.mujoco_solver_settings,
        terrain_node_path=cfg.terrain_node_path,
        context=context,
        load_scene=load_scene,
    )


__all__ = [
    "configure_robot_drives",
    "find_robot_node",
    "joint_gain_array",
    "prepare_velocity_scene",
    "terrain_generator_config",
    "terrain_spawn_origins",
]
