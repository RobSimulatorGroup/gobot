"""Generic scene-tree, terrain-metadata, and joint-drive helpers for RL workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np


def iter_nodes(node: Any) -> Iterator[Any]:
    """Depth-first pre-order traversal of a Gobot scene subtree."""
    if node is None:
        return
    yield node
    for child in getattr(node, "children", ()):
        yield from iter_nodes(child)


def node_names_by_type(root: Any, type_name: str) -> list[str]:
    """Return names of all nodes in ``root`` whose ``type`` equals ``type_name``."""
    if root is None:
        return []
    find_by_type = getattr(root, "find_nodes_by_type", None)
    if callable(find_by_type):
        return [node.name for node in find_by_type(type_name, include_derived=False)]
    return [
        node.name
        for node in iter_nodes(root)
        if getattr(node, "type", "") == type_name
    ]


def find_node_by_name(node: Any, name: str) -> Any | None:
    """Depth-first lookup of the first node matching ``name``."""
    if node is None:
        return None
    if getattr(node, "name", None) == name:
        return node
    for child in getattr(node, "children", ()):
        found = find_node_by_name(child, name)
        if found is not None:
            return found
    return None


def find_robot_node(root: Any, robot_name: str) -> Any:
    """Find a robot node under ``root`` by path or depth-first name lookup."""
    robot = root.find(robot_name) if root is not None else None
    if robot is None:
        robot = find_node_by_name(root, robot_name)
    if robot is None:
        raise RuntimeError(f"Gobot scene has no robot named {robot_name!r}")
    return robot


def terrain_generator_config(terrain: Any) -> dict[str, Any]:
    """Extract the normalized terrain generator properties dictionary."""
    config = terrain.generator_config
    properties = config.get("properties", config)
    if not isinstance(properties, Mapping):
        raise RuntimeError("Gobot scene terrain generator metadata is invalid")
    return dict(properties)


def terrain_spawn_origins(terrain: Any) -> np.ndarray:
    """Return ``(N, 3)`` float64 spawn origins for ``terrain`` (fallback single origin)."""
    origins = np.asarray(getattr(terrain, "spawn_origins", []), dtype=np.float64)
    if origins.ndim != 2 or origins.shape[1] != 3 or origins.shape[0] == 0:
        return np.zeros((1, 3), dtype=np.float64)
    return origins


def joint_gain_array(
    value: float | Sequence[float], joint_count: int
) -> np.ndarray:
    """Broadcast a scalar or validate a per-joint float32 gain array."""
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        return np.full((joint_count,), float(array), dtype=np.float32)
    array = array.reshape(-1)
    if array.shape != (joint_count,):
        raise ValueError(
            f"joint gain array must have shape ({joint_count},), got {array.shape}"
        )
    return array.astype(np.float32, copy=True)


def apply_mujoco_solver_settings(
    context: Any, solver_settings: Mapping[str, Any] | None
) -> None:
    """Merge non-empty MuJoCo solver settings onto an ``AppContext``."""
    if not solver_settings:
        return
    current = context.get_mujoco_solver_settings()
    current.update(dict(solver_settings))
    context.set_mujoco_solver_settings(current)


def configure_position_drives(
    robot: Any,
    *,
    joint_names: Sequence[str],
    kp: float | Sequence[float],
    kd: float | Sequence[float],
    effort_limit: Sequence[float],
    armature: Sequence[float],
    velocity_limit: Sequence[float],
) -> None:
    """Apply explicit PD position-drive parameters to named joints on ``robot``."""
    import gobot

    count = len(joint_names)
    joint_kp = joint_gain_array(kp, count)
    joint_kd = joint_gain_array(kd, count)
    for joint_index, joint_name in enumerate(joint_names):
        joint = robot.find(joint_name) or find_node_by_name(robot, joint_name)
        if joint is None:
            raise RuntimeError(
                f"Gobot locomotion scene has no configured joint {joint_name!r}"
            )
        joint.drive_mode = gobot.JointDriveMode.Position
        joint.drive_stiffness = float(joint_kp[joint_index])
        joint.drive_damping = float(joint_kd[joint_index])
        limit = float(effort_limit[joint_index])
        joint.armature = float(armature[joint_index])
        joint.effort_limit = limit
        joint.velocity_limit = float(velocity_limit[joint_index])
        joint.force_lower_limit = -limit
        joint.force_upper_limit = limit
        joint.control_lower_limit = 0.0
        joint.control_upper_limit = 0.0
        joint.damping = 0.0
        joint.friction_loss = 0.0


def prepare_robot_scene(
    *,
    project_path: str | Path,
    scene_path: str,
    robot_name: str,
    physics_dt: float,
    joint_names: Sequence[str],
    kp: float | Sequence[float],
    kd: float | Sequence[float],
    effort_limit: Sequence[float],
    armature: Sequence[float],
    velocity_limit: Sequence[float],
    solver_settings: Mapping[str, Any] | None = None,
    terrain_node_path: str | None = None,
    context: Any | None = None,
    load_scene: bool = True,
) -> tuple[Any, Any, Any]:
    """Load and configure a robot scene with explicit physics, solver, and PD drive settings."""
    import gobot

    runtime_context = context if context is not None else gobot.app.context()
    if load_scene:
        runtime_context.set_project_path(str(Path(project_path).resolve()))
        runtime_context.load_scene(scene_path)
    robot = find_robot_node(runtime_context.root, robot_name)
    terrain = None
    if terrain_node_path is not None:
        terrain = runtime_context.root.find(terrain_node_path)
        if terrain is None or terrain.generation_error:
            raise RuntimeError(f"missing or invalid terrain at {terrain_node_path!r}")

    runtime_context.fixed_time_step = float(physics_dt)
    kp_array = joint_gain_array(kp, len(joint_names))
    kd_array = joint_gain_array(kd, len(joint_names))
    if len(kp_array) > 0:
        runtime_context.set_default_joint_gains(
            {
                "position_stiffness": float(kp_array[0]),
                "velocity_damping": float(kd_array[0]),
                "integral_gain": 0.0,
                "integral_limit": 0.0,
            }
        )
    apply_mujoco_solver_settings(runtime_context, solver_settings)
    configure_position_drives(
        robot,
        joint_names=joint_names,
        kp=kp_array,
        kd=kd_array,
        effort_limit=effort_limit,
        armature=armature,
        velocity_limit=velocity_limit,
    )
    return runtime_context, robot, terrain


__all__ = [
    "apply_mujoco_solver_settings",
    "configure_position_drives",
    "find_node_by_name",
    "find_robot_node",
    "iter_nodes",
    "joint_gain_array",
    "node_names_by_type",
    "prepare_robot_scene",
    "terrain_generator_config",
    "terrain_spawn_origins",
]
