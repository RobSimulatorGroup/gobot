"""Python facade over Gobot's existing batch simulation APIs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

LOCOMOTION_STEP_PROFILE_NAMES: tuple[str, ...] = (
    "total_ms",
    "prepare_action_ms",
    "apply_ctrl_ms",
    "mj_step_ms",
    "extract_state_ms",
    "command_ms",
    "reward_ms",
    "obs_ms",
)


class BatchSimulationRuntime:
    """Small facade used by CPU batch envs.

    This keeps task code from depending directly on the lower-level AppContext
    batch method names while the C++ backend contract continues to settle.
    """

    def __init__(
        self,
        context: Any,
        *,
        robot: str,
        base_link: str,
        joint_names: Sequence[str],
        link_names: Sequence[str] = (),
        sensor_names: Sequence[str] = (),
    ) -> None:
        self.context = context
        self.robot = str(robot)
        self.base_link = str(base_link)
        self.joint_names = tuple(str(name) for name in joint_names)
        self.link_names = tuple(str(name) for name in link_names)
        self.sensor_names = tuple(str(name) for name in sensor_names)

    @property
    def env_count(self) -> int:
        return int(getattr(self.context, "batch_env_count", 0))

    def configure(self, num_envs: int) -> None:
        self.context.configure_batch_world(int(num_envs))

    def resolved_workers(self, workers: int = 0) -> int:
        return int(self.context.resolved_batch_workers(int(workers)))

    def step(self, ticks: int, *, workers: int = 0) -> None:
        self.context.step_batch(int(ticks), workers=int(workers))

    def reset_env(self, env_id: int) -> None:
        self.context.reset_batch_env(int(env_id))

    def set_joint_position_target(self, env_id: int, joint: str, target_position: float) -> None:
        self.context.set_batch_joint_position_target(
            int(env_id),
            self.robot,
            str(joint),
            float(target_position),
        )

    def set_joint_position_targets(self, target_positions: Any) -> None:
        targets = np.asarray(target_positions, dtype=np.float64)
        self.context.set_batch_joint_position_targets(
            self.robot,
            list(self.joint_names),
            targets,
        )

    def reset_joint_state(self, env_id: int, joint: str, position: float, velocity: float = 0.0) -> None:
        self.context.reset_batch_joint_state(
            int(env_id),
            self.robot,
            str(joint),
            float(position),
            float(velocity),
        )

    def set_joint_effort_targets(self, target_efforts: Any) -> None:
        self.context.set_batch_joint_effort_targets(
            self.robot, list(self.joint_names), np.asarray(target_efforts, dtype=np.float64)
        )

    def reset_link_state(
        self,
        env_id: int,
        link: str,
        position: Sequence[float],
        orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        linear_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.context.reset_batch_link_state(
            int(env_id),
            self.robot,
            str(link),
            list(position),
            list(orientation),
            list(linear_velocity),
            list(angular_velocity),
        )

    def env_state(self, env_id: int) -> Any:
        return self.context.get_batch_runtime_state(int(env_id))

    def robot_state(self) -> Any:
        return self.context.get_batch_robot_state(
            self.robot,
            self.base_link,
            list(self.joint_names),
            list(self.link_names),
            list(self.sensor_names),
        )

    def step_and_robot_state(self, target_positions: Any, ticks: int, *, workers: int = 0,
                             override_link_names: Sequence[str] = (), link_center_of_mass_offset: Any = None,
                             override_shape_names: Sequence[str] = (), shape_friction: Any = None,
                             kinematic_readback: bool = False) -> Any:
        targets = np.asarray(target_positions, dtype=np.float64)
        return self.context._step_batch_and_get_robot_state(
            self.robot,
            self.base_link,
            list(self.joint_names),
            list(self.link_names),
            list(self.sensor_names),
            targets,
            int(ticks),
            int(workers),
            list(override_link_names),
            None if link_center_of_mass_offset is None else np.asarray(link_center_of_mass_offset, dtype=np.float64),
            list(override_shape_names),
            None if shape_friction is None else np.asarray(shape_friction, dtype=np.float64),
            bool(kinematic_readback),
        )

    def set_base_velocities(self, env_ids: Sequence[int], velocities: Any) -> None:
        """Write world linear/angular velocities without resetting the episode."""
        self.context.set_batch_link_velocities(
            list(env_ids), self.robot, self.base_link,
            np.asarray(velocities, dtype=np.float64),
        )

    def reset_robot_states(
        self,
        env_ids: Sequence[int],
        *,
        base_positions: Any,
        base_orientations: Any,
        base_linear_velocities: Any,
        base_angular_velocities: Any,
        joint_positions: Any,
        joint_velocities: Any,
        joint_position_targets: Any,
    ) -> None:
        self.context._reset_batch_robot_states(
            [int(env_id) for env_id in env_ids],
            self.robot,
            self.base_link,
            np.asarray(base_positions, dtype=np.float64),
            np.asarray(base_orientations, dtype=np.float64),
            np.asarray(base_linear_velocities, dtype=np.float64),
            np.asarray(base_angular_velocities, dtype=np.float64),
            list(self.joint_names),
            np.asarray(joint_positions, dtype=np.float64),
            np.asarray(joint_velocities, dtype=np.float64),
            np.asarray(joint_position_targets, dtype=np.float64),
        )


@dataclass
class GobotSceneBatchState:
    """Cached batch state arrays returned by ``GobotSceneBatchBackend``."""

    raw: dict[str, Any]
    base_position: np.ndarray
    base_quaternion: np.ndarray
    base_linear_velocity: np.ndarray
    base_angular_velocity: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    joint_lower_limit: np.ndarray
    joint_upper_limit: np.ndarray
    link_names: tuple[str, ...]
    link_position: np.ndarray
    sensor_names: tuple[str, ...]
    sensor_position: np.ndarray
    sensor_values: np.ndarray
    sensor_value_count: np.ndarray
    sensor_hit: np.ndarray
    sensor_hit_point: np.ndarray
    sensor_hit_normal: np.ndarray
    sensor_hit_distance: np.ndarray
    contact_count: np.ndarray
    contact_link_index: np.ndarray
    contact_position: np.ndarray
    contact_force: np.ndarray
    contact_normal_force: np.ndarray


@dataclass
class LocomotionBatchSpec:
    """Names and thresholds used to build a native locomotion batch view."""

    foot_link_names: Sequence[str] = ()
    foot_height_sensor_names: Sequence[str] = ()
    foot_contact_sensor_names: Sequence[str] = ()
    height_scan_sensor: str | None = None
    thigh_shape_patterns: Sequence[str] = ()
    shank_shape_patterns: Sequence[str] = ()
    trunk_head_shape_patterns: Sequence[str] = ()
    terminate_on_thigh_contact: bool = True
    ground_force_threshold: float = 50.0
    self_collision_force_threshold: float = 20.0
    reward_term_count: int = 0
    task_param_count: int = 0
    task_flag_count: int = 0
    actor_obs_dim: int = 0
    critic_obs_dim: int = 0
    foot_shape_groups: Sequence[Sequence[str]] = ()
    imu_sensor: str = ""
    angular_momentum_sensor: str = ""
    randomization_link: str = ""


class _NativeLocomotionBatchArrays:
    """Internal attribute view over persistent native NumPy arrays."""

    __slots__ = ("_arrays",)

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self._arrays = arrays

    def array(self, name: str) -> np.ndarray:
        try:
            return self._arrays[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __getattr__(self, name: str) -> np.ndarray:
        return self.array(name)

    def __getitem__(self, name: str) -> np.ndarray:
        return self._arrays[name]

    def step_profile(self) -> dict[str, float]:
        values = np.asarray(self._arrays.get("step_profile_ms", ()), dtype=np.float64).reshape(-1)
        return {
            name: float(values[index])
            for index, name in enumerate(LOCOMOTION_STEP_PROFILE_NAMES)
            if index < values.size
        }


class GobotSceneBatchBackend:
    """Python facade over Gobot's scene-authored batch runtime.

    The source of truth stays the loaded Gobot scene. This class only narrows
    the hot training path to batched control arrays, a single physics step call,
    and cached numpy state arrays.
    """

    def __init__(self, runtime: BatchSimulationRuntime) -> None:
        self.runtime = runtime
        self._state: GobotSceneBatchState | None = None

    @property
    def env_count(self) -> int:
        return self.runtime.env_count

    @property
    def state(self) -> GobotSceneBatchState:
        if self._state is None:
            return self.refresh()
        return self._state

    def configure(self, num_envs: int) -> None:
        self.runtime.configure(int(num_envs))
        self._state = None

    def resolved_workers(self, workers: int = 0) -> int:
        return self.runtime.resolved_workers(workers)

    def step(self, ctrl: Any, nsteps: int, *, workers: int = 0) -> dict[str, Any]:
        if hasattr(self.runtime.context, "_step_batch_and_get_robot_state"):
            raw = dict(self.runtime.step_and_robot_state(ctrl, int(nsteps), workers=int(workers)))
            self._state = self._state_from_raw(raw)
        else:
            self.set_position_targets(ctrl)
            self.runtime.step(int(nsteps), workers=int(workers))
            self._state = None
        return {}

    def set_position_targets(self, ctrl: Any) -> None:
        targets = np.asarray(ctrl, dtype=np.float64)
        self.runtime.set_joint_position_targets(targets)

    def set_joint_position_target(self, env_id: int, joint: str, target_position: float) -> None:
        self.runtime.set_joint_position_target(env_id, joint, target_position)
        self._state = None

    def reset_env(self, env_id: int) -> None:
        self.runtime.reset_env(int(env_id))
        self._state = None

    def reset_joint_state(self, env_id: int, joint: str, position: float, velocity: float = 0.0) -> None:
        self.runtime.reset_joint_state(env_id, joint, position, velocity)
        self._state = None

    def reset_link_state(
        self,
        env_id: int,
        link: str,
        position: Sequence[float],
        orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        linear_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.runtime.reset_link_state(env_id, link, position, orientation, linear_velocity, angular_velocity)
        self._state = None

    def reset_robot_states(
        self,
        env_ids: Sequence[int],
        *,
        base_positions: Any,
        base_orientations: Any,
        base_linear_velocities: Any,
        base_angular_velocities: Any,
        joint_positions: Any,
        joint_velocities: Any,
        joint_position_targets: Any,
    ) -> None:
        if not hasattr(self.runtime.context, "_reset_batch_robot_states"):
            for row, env_id in enumerate(env_ids):
                self.reset_env(int(env_id))
                self.reset_link_state(
                    int(env_id),
                    self.runtime.base_link,
                    np.asarray(base_positions, dtype=np.float64)[row].tolist(),
                    np.asarray(base_orientations, dtype=np.float64)[row].tolist(),
                    np.asarray(base_linear_velocities, dtype=np.float64)[row].tolist(),
                    np.asarray(base_angular_velocities, dtype=np.float64)[row].tolist(),
                )
                for joint, position, velocity, target in zip(
                    self.runtime.joint_names,
                    np.asarray(joint_positions, dtype=np.float64)[row],
                    np.asarray(joint_velocities, dtype=np.float64)[row],
                    np.asarray(joint_position_targets, dtype=np.float64)[row],
                    strict=True,
                ):
                    self.reset_joint_state(int(env_id), joint, float(position), float(velocity))
                    self.set_joint_position_target(int(env_id), joint, float(target))
            return
        self.runtime.reset_robot_states(
            env_ids,
            base_positions=base_positions,
            base_orientations=base_orientations,
            base_linear_velocities=base_linear_velocities,
            base_angular_velocities=base_angular_velocities,
            joint_positions=joint_positions,
            joint_velocities=joint_velocities,
            joint_position_targets=joint_position_targets,
        )
        self._state = None

    def env_state(self, env_id: int) -> Any:
        return self.runtime.env_state(env_id)

    def refresh(self) -> GobotSceneBatchState:
        raw = dict(self.runtime.robot_state())
        self._state = self._state_from_raw(raw)
        return self._state

    def _state_from_raw(self, raw: dict[str, Any]) -> GobotSceneBatchState:
        self._state = GobotSceneBatchState(
            raw=raw,
            base_position=np.asarray(raw["base_position"], dtype=np.float32),
            base_quaternion=np.asarray(raw["base_quaternion"], dtype=np.float32),
            base_linear_velocity=np.asarray(raw["base_linear_velocity"], dtype=np.float32),
            base_angular_velocity=np.asarray(raw["base_angular_velocity"], dtype=np.float32),
            joint_position=np.asarray(raw["joint_position"], dtype=np.float32),
            joint_velocity=np.asarray(raw["joint_velocity"], dtype=np.float32),
            joint_lower_limit=np.asarray(raw["joint_lower_limit"], dtype=np.float32),
            joint_upper_limit=np.asarray(raw["joint_upper_limit"], dtype=np.float32),
            link_names=tuple(str(name) for name in raw.get("link_names", self.runtime.link_names)),
            link_position=np.asarray(raw["link_position"], dtype=np.float32),
            sensor_names=tuple(str(name) for name in raw.get("sensor_names", self.runtime.sensor_names)),
            sensor_position=np.asarray(raw["sensor_position"], dtype=np.float32),
            sensor_values=np.asarray(raw["sensor_values"], dtype=np.float32),
            sensor_value_count=np.asarray(raw["sensor_value_count"], dtype=np.int64),
            sensor_hit=np.asarray(raw["sensor_hit"], dtype=bool),
            sensor_hit_point=np.asarray(raw["sensor_hit_point"], dtype=np.float32),
            sensor_hit_normal=np.asarray(raw["sensor_hit_normal"], dtype=np.float32),
            sensor_hit_distance=np.asarray(raw["sensor_hit_distance"], dtype=np.float32),
            contact_count=np.asarray(raw["contact_count"], dtype=np.int64),
            contact_link_index=np.asarray(raw["contact_link_index"], dtype=np.int64),
            contact_position=np.asarray(raw["contact_position"], dtype=np.float32),
            contact_force=np.asarray(raw["contact_force"], dtype=np.float32),
            contact_normal_force=np.asarray(raw["contact_normal_force"], dtype=np.float32),
        )
        return self._state

    def get_base_pos(self) -> np.ndarray:
        return self.state.base_position

    def get_base_quat(self) -> np.ndarray:
        return self.state.base_quaternion

    def get_base_lin_vel(self) -> np.ndarray:
        return self.state.base_linear_velocity

    def get_base_ang_vel(self) -> np.ndarray:
        return self.state.base_angular_velocity

    def get_dof_pos(self) -> np.ndarray:
        return self.state.joint_position

    def get_dof_vel(self) -> np.ndarray:
        return self.state.joint_velocity

    def get_link_pos(self) -> np.ndarray:
        return self.state.link_position

    def get_sensor_data(self, name: str) -> np.ndarray:
        sensor_names = self.state.sensor_names
        try:
            index = sensor_names.index(str(name))
        except ValueError as error:
            raise KeyError(f"Gobot batch state has no sensor {name!r}") from error
        return self.state.sensor_values[:, index, :]


class NativeLocomotionBatchBackend:
    """MuJoCo locomotion batch backend with persistent C++-owned buffers."""

    is_fast = True

    def __init__(
        self,
        runtime: BatchSimulationRuntime,
        *,
        spec: LocomotionBatchSpec | None = None,
        foot_link_names: Sequence[str] = (),
        foot_height_sensor_names: Sequence[str] = (),
        foot_contact_sensor_names: Sequence[str] = (),
        height_scan_sensor: str | None = None,
        thigh_shape_patterns: Sequence[str] = (),
        shank_shape_patterns: Sequence[str] = (),
        trunk_head_shape_patterns: Sequence[str] = (),
        terminate_on_thigh_contact: bool = True,
        ground_force_threshold: float = 50.0,
        self_collision_force_threshold: float = 20.0,
        reward_term_count: int = 0,
        task_param_count: int = 0,
        task_flag_count: int = 0,
        actor_obs_dim: int = 0,
        critic_obs_dim: int = 0,
    ) -> None:
        self.runtime = runtime
        if spec is None:
            spec = LocomotionBatchSpec(
                foot_link_names=foot_link_names,
                foot_height_sensor_names=foot_height_sensor_names,
                foot_contact_sensor_names=foot_contact_sensor_names,
                height_scan_sensor=height_scan_sensor,
                thigh_shape_patterns=thigh_shape_patterns,
                shank_shape_patterns=shank_shape_patterns,
                trunk_head_shape_patterns=trunk_head_shape_patterns,
                terminate_on_thigh_contact=terminate_on_thigh_contact,
                ground_force_threshold=ground_force_threshold,
                self_collision_force_threshold=self_collision_force_threshold,
                reward_term_count=reward_term_count,
                task_param_count=task_param_count,
                task_flag_count=task_flag_count,
                actor_obs_dim=actor_obs_dim,
                critic_obs_dim=critic_obs_dim,
            )
        self.spec = spec
        self.foot_link_names = tuple(str(name) for name in spec.foot_link_names)
        self.foot_height_sensor_names = tuple(str(name) for name in spec.foot_height_sensor_names)
        self.foot_contact_sensor_names = tuple(str(name) for name in spec.foot_contact_sensor_names)
        self.height_scan_sensor = "" if spec.height_scan_sensor is None else str(spec.height_scan_sensor)
        self.thigh_shape_patterns = tuple(str(pattern) for pattern in spec.thigh_shape_patterns)
        self.shank_shape_patterns = tuple(str(pattern) for pattern in spec.shank_shape_patterns)
        self.trunk_head_shape_patterns = tuple(str(pattern) for pattern in spec.trunk_head_shape_patterns)
        self.terminate_on_thigh_contact = bool(spec.terminate_on_thigh_contact)
        self.ground_force_threshold = float(spec.ground_force_threshold)
        self.self_collision_force_threshold = float(spec.self_collision_force_threshold)
        self.reward_term_count = int(spec.reward_term_count)
        self.task_param_count = int(spec.task_param_count)
        self.task_flag_count = int(spec.task_flag_count)
        self.actor_obs_dim = int(spec.actor_obs_dim)
        self.critic_obs_dim = int(spec.critic_obs_dim)
        self._view: Any | None = None
        self._arrays: dict[str, np.ndarray] = {}
        self._state: _NativeLocomotionBatchArrays | None = None

    @property
    def env_count(self) -> int:
        return self.runtime.env_count

    @property
    def state(self) -> _NativeLocomotionBatchArrays:
        if self._state is None:
            return self.refresh()
        return self._state

    def configure(self, num_envs: int) -> None:
        self.close()
        create_view = getattr(self.runtime.context, "create_locomotion_batch_view", None)
        if create_view is None:
            raise RuntimeError("Gobot Python binding has no native locomotion batch view")
        self.runtime.configure(int(num_envs))
        self._view = create_view(
            self.runtime.robot,
            self.runtime.base_link,
            list(self.runtime.joint_names),
            list(self.foot_link_names),
            list(self.foot_height_sensor_names),
            list(self.foot_contact_sensor_names),
            self.height_scan_sensor,
            list(self.thigh_shape_patterns),
            list(self.shank_shape_patterns),
            list(self.trunk_head_shape_patterns),
            self.terminate_on_thigh_contact,
            self.ground_force_threshold,
            self.self_collision_force_threshold,
            link_names=list(self.runtime.link_names),
            foot_shape_groups=[list(group) for group in self.spec.foot_shape_groups],
            imu_sensor=self.spec.imu_sensor,
            angular_momentum_sensor=self.spec.angular_momentum_sensor,
            randomization_link=self.spec.randomization_link,
        )
        self._arrays = {str(name): np.asarray(value) for name, value in dict(self._view.arrays()).items()}
        self._arrays.update(self._allocate_task_arrays())
        self._state = self._state_from_arrays()

    def _allocate_task_arrays(self) -> dict[str, np.ndarray]:
        env_count = self.runtime.env_count
        joint_count = len(self.runtime.joint_names)
        return {
            "pose_std_standing": np.zeros((joint_count,), dtype=np.float32),
            "pose_std_walking": np.zeros((joint_count,), dtype=np.float32),
            "pose_std_running": np.zeros((joint_count,), dtype=np.float32),
            "reward_weights": np.zeros((self.reward_term_count,), dtype=np.float32),
            "task_params": np.zeros((self.task_param_count,), dtype=np.float32),
            "task_flags": np.zeros((self.task_flag_count,), dtype=np.float32),
            "reward": np.zeros((env_count,), dtype=np.float32),
            "terminated": np.zeros((env_count,), dtype=np.uint8),
            "base_clearance": np.zeros((env_count,), dtype=np.float32),
            "velocity_error": np.zeros((env_count,), dtype=np.float32),
            "foot_slip": np.zeros((env_count,), dtype=np.float32),
            "terrain_normal_error": np.zeros((env_count,), dtype=np.float32),
            "reward_terms": np.zeros((env_count, self.reward_term_count), dtype=np.float32),
            "actor_obs": np.zeros((env_count, self.actor_obs_dim), dtype=np.float32),
            "critic_obs": np.zeros((env_count, self.critic_obs_dim), dtype=np.float32),
        }

    def close(self) -> None:
        view = self._view
        self._state = None
        self._arrays = {}
        self._view = None
        if view is not None:
            close = getattr(view, "close", None)
            if close is not None:
                close()

    def resolved_workers(self, workers: int = 0) -> int:
        return self.runtime.resolved_workers(workers)

    def step(self, ctrl: Any, nsteps: int, *, workers: int = 0) -> dict[str, Any]:
        self._require_view()
        np.copyto(self._arrays["target_position"], np.asarray(ctrl, dtype=np.float32))
        self._view.step(int(nsteps), int(workers))
        return {}

    def step_actions(self, actions: Any, nsteps: int, *, workers: int = 0, simulate_action_latency: bool = False) -> dict[str, Any]:
        self._require_view()
        np.copyto(self._arrays["action"], np.asarray(actions, dtype=np.float32))
        self._view.step_actions(int(nsteps), int(workers), bool(simulate_action_latency))
        return {}

    def configure_command(
        self,
        *,
        step_dt: float,
        resampling_time_range: Sequence[float],
        lin_vel_x: Sequence[float],
        lin_vel_y: Sequence[float],
        ang_vel_z: Sequence[float],
        heading: Sequence[float] | None,
        rel_standing_envs: float,
        rel_heading_envs: float,
        rel_world_envs: float,
        rel_forward_envs: float,
        rel_run_envs: float,
        run_velocity_x_min: float,
        run_velocity_x_max: float,
        heading_command: bool,
        heading_control_stiffness: float,
        zero_small_xy_threshold: float,
        seed: int,
        mode_probabilities: Sequence[float] | None = None,
        external_commands: bool = False,
        minimum_forward_velocity: float = .3,
        minimum_moving_velocity: float = .1,
        rel_turn_in_place_envs: float = 0.0,
        stand_exit_turn_in_place_prob: float = 0.0,
        turn_in_place_deadband: float = 0.2,
        rel_low_speed_straight_envs: float = 0.0,
        low_speed_straight_speed_min: float = 0.08,
        low_speed_straight_speed_max: float = 0.25,
    ) -> None:
        self._require_view()
        if not hasattr(self._view, "configure_command"):
            raise RuntimeError("Gobot native locomotion batch view has no native command runtime")
        resampling = tuple(float(value) for value in resampling_time_range)
        if len(resampling) != 2:
            raise ValueError("resampling_time_range must have two values")
        heading_range = (-math.pi, math.pi) if heading is None else tuple(float(value) for value in heading)
        if len(heading_range) != 2:
            raise ValueError("heading range must have two values")
        self._view.configure_command(
            float(step_dt),
            float(resampling[0]),
            float(resampling[1]),
            float(lin_vel_x[0]),
            float(lin_vel_x[1]),
            float(lin_vel_y[0]),
            float(lin_vel_y[1]),
            float(ang_vel_z[0]),
            float(ang_vel_z[1]),
            float(heading_range[0]),
            float(heading_range[1]),
            float(rel_standing_envs),
            float(rel_heading_envs),
            float(rel_world_envs),
            float(rel_forward_envs),
            float(rel_run_envs),
            float(run_velocity_x_min),
            float(run_velocity_x_max),
            bool(heading_command),
            float(heading_control_stiffness),
            float(zero_small_xy_threshold),
            int(seed),
            tuple(mode_probabilities) if mode_probabilities is not None else (0.,)*6,
            bool(external_commands), float(minimum_forward_velocity), float(minimum_moving_velocity),
            float(rel_turn_in_place_envs), float(stand_exit_turn_in_place_prob), float(turn_in_place_deadband),
            float(rel_low_speed_straight_envs), float(low_speed_straight_speed_min), float(low_speed_straight_speed_max),
        )

    def command_random_state(self) -> list[str]:
        self._require_view()
        return list(self._view.command_random_state())

    def restore_command_random_state(self, states: Sequence[str]) -> None:
        self._require_view()
        self._view.restore_command_random_state(list(states))

    def set_command_ranges(
        self,
        *,
        lin_vel_x: Sequence[float],
        lin_vel_y: Sequence[float],
        ang_vel_z: Sequence[float],
    ) -> None:
        self._require_view()
        if not hasattr(self._view, "set_command_ranges"):
            raise RuntimeError("Gobot native locomotion batch view has no native command range update")
        self._view.set_command_ranges(
            float(lin_vel_x[0]),
            float(lin_vel_x[1]),
            float(lin_vel_y[0]),
            float(lin_vel_y[1]),
            float(ang_vel_z[0]),
            float(ang_vel_z[1]),
        )

    def set_command_run_sampling(
        self,
        *,
        rel_run_envs: float,
        run_velocity_x_min: float,
        run_velocity_x_max: float,
    ) -> None:
        self._require_view()
        setter = getattr(self._view, "set_command_run_sampling", None)
        if setter is None:
            raise RuntimeError("Gobot native locomotion batch view has no run command sampler")
        setter(
            float(rel_run_envs),
            float(run_velocity_x_min),
            float(run_velocity_x_max),
        )

    def set_command_low_speed_straight_sampling(
        self,
        *,
        rel_low_speed_straight_envs: float,
        low_speed_straight_speed_min: float,
        low_speed_straight_speed_max: float,
    ) -> None:
        self._require_view()
        setter = getattr(self._view, "set_command_low_speed_straight_sampling", None)
        if setter is None:
            raise RuntimeError("Gobot native locomotion batch view has no low-speed straight command sampler")
        setter(
            float(rel_low_speed_straight_envs),
            float(low_speed_straight_speed_min),
            float(low_speed_straight_speed_max),
        )

    def set_command_low_speed_sampling(
        self,
        *,
        rel_low_speed_envs: float,
        mode_probabilities: Sequence[float],
        straight_range: Sequence[float],
        straight_backward_prob: float,
        turn_range: Sequence[float],
        lateral_range: Sequence[float],
        mixed_lin_vel_x: Sequence[float],
        mixed_lin_vel_y: Sequence[float],
        mixed_ang_vel_z: Sequence[float],
        min_magnitude: float,
    ) -> None:
        self._require_view()
        setter = getattr(self._view, "set_command_low_speed_sampling", None)
        if setter is None:
            raise RuntimeError("Gobot native locomotion batch view has no low-speed mode-split command sampler")
        setter(
            float(rel_low_speed_envs),
            tuple(float(v) for v in mode_probabilities),
            (float(straight_range[0]), float(straight_range[1])),
            float(straight_backward_prob),
            (float(turn_range[0]), float(turn_range[1])),
            (float(lateral_range[0]), float(lateral_range[1])),
            (float(mixed_lin_vel_x[0]), float(mixed_lin_vel_x[1])),
            (float(mixed_lin_vel_y[0]), float(mixed_lin_vel_y[1])),
            (float(mixed_ang_vel_z[0]), float(mixed_ang_vel_z[1])),
            float(min_magnitude),
        )

    def set_command_stand_exit_run_sampling(
        self,
        *,
        stand_exit_run_prob: float,
        velocity_x_range: Sequence[float],
    ) -> None:
        self._require_view()
        setter = getattr(self._view, "set_command_stand_exit_run_sampling", None)
        if setter is None:
            raise RuntimeError("Gobot native locomotion batch view has no stand-exit run command sampler")
        setter(
            float(stand_exit_run_prob),
            (float(velocity_x_range[0]), float(velocity_x_range[1])),
        )

    def set_stepping_gate_debounce(self, debounce_s: float) -> None:
        self._require_view()
        setter = getattr(self._view, "set_stepping_gate_debounce", None)
        if setter is None:
            raise RuntimeError("Gobot native locomotion batch view has no stepping gate debounce setter")
        setter(float(debounce_s))

    def reset_commands(self, env_ids: Sequence[int]) -> None:
        self._require_view()
        if not hasattr(self._view, "reset_commands"):
            raise RuntimeError("Gobot native locomotion batch view has no native command reset")
        self._view.reset_commands([int(env_id) for env_id in env_ids])

    def set_commands(
        self,
        env_ids: Sequence[int],
        *,
        commands: Any,
        heading_targets: Any,
        time_left: Any,
    ) -> None:
        self._require_view()
        set_commands = getattr(self._view, "set_commands", None)
        if set_commands is None:
            raise RuntimeError("Gobot native locomotion batch view has no native command setter")
        set_commands(
            [int(env_id) for env_id in env_ids],
            np.asarray(commands, dtype=np.float32),
            np.asarray(heading_targets, dtype=np.float32),
            np.asarray(time_left, dtype=np.float32),
        )

    def set_command_steps(self, env_ids: Sequence[int], steps: Any) -> None:
        self._require_view()
        set_steps = getattr(self._view, "set_command_steps", None)
        if set_steps is None:
            raise RuntimeError("Gobot native locomotion batch view has no command-step setter")
        set_steps([int(env_id) for env_id in env_ids], np.asarray(steps, dtype=np.uint32))

    def set_command_step_resampling(self, enabled: bool) -> None:
        self._require_view()
        set_enabled = getattr(self._view, "set_command_step_resampling", None)
        if set_enabled is None:
            raise RuntimeError("Gobot native locomotion batch view has no command-step resampling toggle")
        set_enabled(bool(enabled))

    def advance_commands(self, reset_mask=None) -> None:
        self._require_view()
        advance = getattr(self._view, "advance_commands", None)
        if advance is None:
            raise RuntimeError("Gobot native locomotion batch view has no explicit command advance API")
        advance(reset_mask)

    def update_command_frames(self) -> None:
        self._require_view()
        update = getattr(self._view, "update_command_frames", None)
        if update is None:
            raise RuntimeError("Gobot native locomotion batch view has no command frame update API")
        update()

    def step_task_inputs(self, actions: Any, nsteps: int, *, workers: int = 0, simulate_action_latency: bool = False, post_step_sensing: bool = False) -> dict[str, Any]:
        self._require_view()
        step_task_inputs = getattr(self._view, "step_task_inputs", None)
        if step_task_inputs is None:
            raise RuntimeError("Gobot native locomotion batch view has no task-input step")
        np.copyto(self._arrays["action"], np.asarray(actions, dtype=np.float32))
        step_task_inputs(int(nsteps), int(workers), bool(simulate_action_latency), bool(post_step_sensing))
        return {}

    def step_profile(self) -> dict[str, float]:
        return self.state.step_profile()

    def terrain_heights(self, points: Any, env_id: int = 0) -> np.ndarray:
        self._require_view()
        terrain_heights = getattr(self._view, "terrain_heights", None)
        if terrain_heights is None:
            raise RuntimeError("Gobot native locomotion batch view has no terrain height debug API")
        return np.asarray(terrain_heights(np.asarray(points, dtype=np.float32), int(env_id)), dtype=np.float32)

    def set_position_targets(self, ctrl: Any) -> None:
        self._require_view()
        np.copyto(self._arrays["target_position"], np.asarray(ctrl, dtype=np.float32))

    def set_joint_position_target(self, env_id: int, joint: str, target_position: float) -> None:
        self._require_view()
        try:
            joint_index = self.runtime.joint_names.index(str(joint))
        except ValueError as error:
            raise KeyError(f"Gobot native locomotion backend has no joint {joint!r}") from error
        self._arrays["target_position"][int(env_id), joint_index] = float(target_position)

    def reset_env(self, env_id: int) -> None:
        self.runtime.reset_env(int(env_id))
        if self._view is not None:
            self._view.refresh()

    def reset_joint_state(self, env_id: int, joint: str, position: float, velocity: float = 0.0) -> None:
        self.runtime.reset_joint_state(env_id, joint, position, velocity)
        if self._view is not None:
            self._view.refresh()

    def reset_link_state(
        self,
        env_id: int,
        link: str,
        position: Sequence[float],
        orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        linear_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.runtime.reset_link_state(env_id, link, position, orientation, linear_velocity, angular_velocity)
        if self._view is not None:
            self._view.refresh()

    def reset_robot_states(
        self,
        env_ids: Sequence[int],
        *,
        base_positions: Any,
        base_orientations: Any,
        base_linear_velocities: Any,
        base_angular_velocities: Any,
        joint_positions: Any,
        joint_velocities: Any,
        joint_position_targets: Any,
    ) -> None:
        self._require_view()
        env_id_array = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if env_id_array.size == 0:
            return
        rows = env_id_array.astype(np.int64, copy=False)
        self._arrays["reset_base_position"][rows] = np.asarray(base_positions, dtype=np.float32)
        self._arrays["reset_base_quaternion"][rows] = np.asarray(base_orientations, dtype=np.float32)
        self._arrays["reset_base_linear_velocity"][rows] = np.asarray(base_linear_velocities, dtype=np.float32)
        self._arrays["reset_base_angular_velocity"][rows] = np.asarray(base_angular_velocities, dtype=np.float32)
        self._arrays["reset_joint_position"][rows] = np.asarray(joint_positions, dtype=np.float32)
        self._arrays["reset_joint_velocity"][rows] = np.asarray(joint_velocities, dtype=np.float32)
        self._arrays["target_position"][rows] = np.asarray(joint_position_targets, dtype=np.float32)
        self._view.reset([int(env_id) for env_id in env_id_array])

    def clear_reset_contacts(self, env_ids: Sequence[int]) -> None:
        self._require_view()
        env_id_array = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if env_id_array.size == 0:
            return
        self._view.clear_reset_contacts([int(env_id) for env_id in env_id_array])

    def set_base_velocity(self, env_id: int, linear_velocity: Any, angular_velocity: Any) -> None:
        self._require_view()
        self._view.set_base_velocity(
            int(env_id),
            np.asarray(linear_velocity, dtype=np.float32),
            np.asarray(angular_velocity, dtype=np.float32),
        )

    def set_base_velocities(
        self,
        env_ids: Sequence[int],
        linear_velocities: Any,
        angular_velocities: Any,
        *,
        refresh: bool = True,
    ) -> None:
        self._require_view()
        env_id_array = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        linear = np.asarray(linear_velocities, dtype=np.float32)
        angular = np.asarray(angular_velocities, dtype=np.float32)
        expected_shape = (int(env_id_array.size), 3)
        if linear.shape != expected_shape or angular.shape != expected_shape:
            raise ValueError("linear_velocities and angular_velocities must have shape [len(env_ids), 3]")
        set_many = getattr(self._view, "set_base_velocities", None)
        if set_many is not None:
            set_many([int(env_id) for env_id in env_id_array], linear, angular, bool(refresh))
            return
        if not refresh:
            raise RuntimeError("deferred base-velocity writes require the native batch setter")
        for row, env_id in enumerate(env_id_array):
            self.set_base_velocity(int(env_id), linear[row], angular[row])

    def set_push_forces(self, env_ids: Sequence[int], forces: Any, torques: Any | None = None) -> None:
        self._require_view()
        env_id_array = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        force = np.asarray(forces, dtype=np.float32)
        expected_shape = (int(env_id_array.size), 3)
        if force.shape != expected_shape:
            raise ValueError("forces must have shape [len(env_ids), 3]")
        if torques is None:
            torque = np.zeros(expected_shape, dtype=np.float32)
        else:
            torque = np.asarray(torques, dtype=np.float32)
            if torque.shape != expected_shape:
                raise ValueError("torques must have shape [len(env_ids), 3]")
        self._arrays["push_force"][env_id_array] = force
        self._arrays["push_torque"][env_id_array] = torque

    def reset_domain_randomization(
        self,
        env_ids: Sequence[int],
        *,
        base_mass_delta: Any | None = None,
        base_com_offset: Any | None = None,
        joint_kp: Any | None = None,
        joint_kd: Any | None = None,
        foot_friction: Any | None = None,
    ) -> None:
        self._require_view()
        env_id_array = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if env_id_array.size == 0:
            return
        if base_mass_delta is not None:
            self._arrays["base_mass_delta"][env_id_array] = np.asarray(base_mass_delta, dtype=np.float32).reshape(-1)
        if base_com_offset is not None:
            self._arrays["base_com_offset"][env_id_array] = np.asarray(base_com_offset, dtype=np.float32).reshape(-1, 3)
        if joint_kp is not None:
            self._arrays["joint_kp"][env_id_array] = np.asarray(joint_kp, dtype=np.float32).reshape(-1, len(self.runtime.joint_names))
        if joint_kd is not None:
            self._arrays["joint_kd"][env_id_array] = np.asarray(joint_kd, dtype=np.float32).reshape(-1, len(self.runtime.joint_names))
        if foot_friction is not None:
            if "foot_friction" not in self._arrays:
                raise RuntimeError("Gobot native locomotion batch view has no foot_friction array")
            self._arrays["foot_friction"][env_id_array] = np.asarray(foot_friction, dtype=np.float32).reshape(-1, 3)
            if "foot_friction_enabled" in self._arrays:
                self._arrays["foot_friction_enabled"][env_id_array] = 1.0
        elif "foot_friction_enabled" in self._arrays:
            self._arrays["foot_friction_enabled"][env_id_array] = 0.0

    def env_state(self, env_id: int) -> Any:
        self._require_view()
        env_id = int(env_id)
        if env_id < 0 or env_id >= self.env_count:
            raise IndexError("environment id is out of range")
        state = self.state
        base = {
            "name": self.runtime.base_link,
            "global_transform": self._transform(
                state.base_position[env_id],
                state.base_quaternion[env_id],
            ),
            "linear_velocity": np.asarray(state.base_linear_velocity[env_id], dtype=np.float32).tolist(),
            "angular_velocity": np.asarray(state.base_angular_velocity[env_id], dtype=np.float32).tolist(),
        }
        links = self._runtime_links(env_id, state, base)
        joints = [
            {
                "name": name,
                "position": float(state.joint_position[env_id, index]),
                "velocity": float(state.joint_velocity[env_id, index]),
            }
            for index, name in enumerate(self.runtime.joint_names)
        ]
        sensors = self._runtime_sensors(env_id, state)
        return {
            "robots": [
                {
                    "name": self.runtime.robot,
                    "links": links,
                    "joints": joints,
                    "sensors": sensors,
                }
            ],
            "contacts": [],
        }

    def refresh(self) -> _NativeLocomotionBatchArrays:
        self._require_view()
        self._view.refresh()
        if self._state is None:
            self._state = self._state_from_arrays()
        return self._state

    @staticmethod
    def _transform(position: Any, quaternion: Any) -> dict[str, list[float]]:
        return {
            "position": np.asarray(position, dtype=np.float32).reshape(3).tolist(),
            "quaternion": np.asarray(quaternion, dtype=np.float32).reshape(4).tolist(),
        }

    def _runtime_links(
        self,
        env_id: int,
        state: _NativeLocomotionBatchArrays,
        base: dict[str, Any],
    ) -> list[dict[str, Any]]:
        links: list[dict[str, Any]] = []
        link_names = tuple(self.runtime.link_names)
        try:
            link_position = state.link_position
            link_quaternion = state.link_quaternion
            link_linear_velocity = state.link_linear_velocity
            link_angular_velocity = state.link_angular_velocity
        except AttributeError:
            link_position = link_quaternion = link_linear_velocity = link_angular_velocity = None
        if link_position is not None and len(link_names) == int(link_position.shape[1]):
            for index, name in enumerate(link_names):
                links.append(
                    {
                        "name": name,
                        "global_transform": self._transform(
                            link_position[env_id, index],
                            link_quaternion[env_id, index],
                        ),
                        "linear_velocity": np.asarray(link_linear_velocity[env_id, index], dtype=np.float32).tolist(),
                        "angular_velocity": np.asarray(link_angular_velocity[env_id, index], dtype=np.float32).tolist(),
                    }
                )
            if self.runtime.base_link not in {str(link.get("name")) for link in links}:
                links.insert(0, base)
            return links

        links.append(base)
        for index, name in enumerate(self.foot_link_names):
            links.append(
                {
                    "name": name,
                    "global_transform": self._transform(
                        state.foot_position[env_id, index],
                        state.feet_quat[env_id, index],
                    ),
                    "linear_velocity": np.asarray(state.foot_velocity[env_id, index], dtype=np.float32).tolist(),
                    "angular_velocity": [0.0, 0.0, 0.0],
                }
            )
        return links

    def _runtime_sensors(
        self,
        env_id: int,
        state: _NativeLocomotionBatchArrays,
    ) -> list[dict[str, Any]]:
        sensors: list[dict[str, Any]] = []
        for index, name in enumerate(self.foot_height_sensor_names):
            sensors.append(
                {
                    "name": name,
                    "values": [float(state.foot_height[env_id, index])],
                }
            )
        for index, name in enumerate(self.foot_contact_sensor_names):
            sensors.append(
                {
                    "name": name,
                    "values": [float(state.foot_contact[env_id, index])],
                }
            )
        if self.height_scan_sensor:
            sensors.append(
                {
                    "name": self.height_scan_sensor,
                    "values": np.asarray(state.height_scan[env_id], dtype=np.float32).tolist(),
                    "hit": np.asarray(state.height_scan_hit[env_id], dtype=bool).tolist(),
                    "hit_point": np.asarray(state.height_scan_point[env_id], dtype=np.float32).tolist(),
                    "hit_normal": np.asarray(state.height_scan_normal[env_id], dtype=np.float32).tolist(),
                }
            )
        return sensors

    def _require_view(self) -> None:
        if self._view is None:
            raise RuntimeError("Gobot native locomotion batch backend has not been configured")

    def _state_from_arrays(self) -> _NativeLocomotionBatchArrays:
        self._state = _NativeLocomotionBatchArrays(self._arrays)
        return self._state

    def get_base_pos(self) -> np.ndarray:
        return self.state.base_position

    def get_base_quat(self) -> np.ndarray:
        return self.state.base_quaternion

    def get_base_lin_vel(self) -> np.ndarray:
        return self.state.base_linear_velocity

    def get_base_ang_vel(self) -> np.ndarray:
        return self.state.base_angular_velocity

    def get_dof_pos(self) -> np.ndarray:
        return self.state.joint_position

    def get_dof_vel(self) -> np.ndarray:
        return self.state.joint_velocity

    def get_link_pos(self) -> np.ndarray:
        return self.state.foot_position

    def get_sensor_data(self, name: str) -> np.ndarray:
        if name == self.height_scan_sensor:
            return self.state.height_scan
        if name in self.foot_height_sensor_names:
            index = self.foot_height_sensor_names.index(name)
            return self.state.foot_height[:, index : index + 1]
        if name in self.foot_contact_sensor_names:
            index = self.foot_contact_sensor_names.index(name)
            return self.state.foot_contact[:, index : index + 1]
        raise KeyError(f"Gobot native locomotion backend has no sensor {name!r}")


__all__ = [
    "BatchSimulationRuntime",
    "GobotSceneBatchBackend",
    "GobotSceneBatchState",
    "LocomotionBatchSpec",
    "LOCOMOTION_STEP_PROFILE_NAMES",
    "NativeLocomotionBatchBackend",
]
