"""locomotion NumPy batch environment for velocity locomotion training."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import gobot

from gobot.rl import (
    ActionSpec,
    BatchEnvState,
    BatchSimulationRuntime,
    ObservationSpec,
    SpecField,
    TaskRuntimeMetadata,
)
from gobot.rl.locomotion import (
    LocomotionBatchEnv,
    LocomotionBatchSpec,
    LocomotionControlCfg,
    LocomotionNoiseCfg,
    NativeLocomotionBatchBackend,
    observation_field_slices,
    velocity_actor_observation_schema,
    velocity_critic_observation_schema,
)
from gobot.rl.common.rotations import quaternion_from_yaw
from gobot.rl.common.scene_utils import find_node_by_name

from .config import VELOCITY_REWARD_TERM_NAMES, VelocityTaskCfg
from .gait import bound_gait_score_numpy
from .gait_clock import NumpyBipedalGaitClock
from .terms import (
    CausalCycleVelocityTracker,
    StraightHeadingAnchorTracker,
    TurnInPlaceAnchorTracker,
    gait_contact_match_reward,
    heading_from_quat_numpy,
    locomotion_failure_mask,
    low_speed_velocity_tracking_kernel,
    posture_std,
    stepping_gate_factor,
    turn_in_place_velocity_tracking_kernel,
)
from .curriculum import (
    apply_command_curriculum,
    command_displacement_step,
    displacement_masks,
    next_terrain_level_scalar,
    running_terrain_allowed_mask,
)
from .scene import (
    prepare_velocity_scene,
    terrain_generator_config,
    terrain_spawn_origins,
)
from .terrain_grid import (
    TerrainGridSpec,
    validate_terrain_assignments,
)
from .training_state import (
    build_env_training_state,
    env_training_restore_summary,
    restore_env_training_state,
)

_TASK_PARAM = {
    "step_dt": 0,
    "lin_vel_std2": 1,
    "ang_vel_std2": 2,
    "upright_std2": 3,
    "command_threshold": 4,
    "height_scan_max_distance": 5,
}

_TASK_FLAG = {"rough_terrain": 0}


def _quat_rotate_inv_batch(vectors: np.ndarray, quaternions: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    quaternions = np.asarray(quaternions, dtype=np.float32)
    q_xyz = -quaternions[..., 1:4]
    q_w = quaternions[..., 0:1]
    t = 2.0 * np.cross(q_xyz, vectors)
    return (vectors + q_w * t + np.cross(q_xyz, t)).astype(np.float32, copy=False)


from gobot.rl.common.scene_utils import (
    iter_nodes as _iter_nodes,
    node_names_by_type as _node_names_by_type,
)


class CpuVelocityEnv(LocomotionBatchEnv):
    """NumPy batch env for the locomotion velocity example."""

    is_vector_env = True

    def __init__(
        self,
        cfg: VelocityTaskCfg,
        *,
        num_envs: int = 64,
        device: str = "cpu",
        seed: int = 42,
        max_episode_length: int | None = None,
        sim_workers: int = 0,
        profile_step: bool = False,
        collect_step_extras: bool = True,
        collect_training_stats: bool = False,
        task_runtime: str | None = None,
        context: gobot.AppContext | None = None,
    ) -> None:
        self._fixed_terrain_assignments = False
        self.cfg_obj = cfg
        joint_names = tuple(self.cfg_obj.joint_names)
        default_joint_pos = np.asarray(self.cfg_obj.default_joint_pos, dtype=np.float32)
        if len(joint_names) == 0 or default_joint_pos.shape != (len(joint_names),):
            raise ValueError("velocity task joint_names and default_joint_pos must be non-empty and have the same length")
        super().__init__(
            num_envs=int(num_envs),
            seed=int(seed),
            control_cfg=LocomotionControlCfg(
                action_scale=self.cfg_obj.action_scale,
                simulate_action_latency=bool(self.cfg_obj.simulate_action_latency),
            ),
            noise_cfg=LocomotionNoiseCfg(
                level=1.0 if self.cfg_obj.observations.actor_noise else 0.0,
                ranges=self.cfg_obj.observations.actor_noise_ranges,
            ),
            joint_names=joint_names,
            default_joint_pos=default_joint_pos,
            profile_step=profile_step,
        )
        self.device = device
        self.sim_workers = max(0, int(sim_workers))
        self.collect_step_extras = bool(collect_step_extras)
        self.collect_training_stats = bool(collect_training_stats)
        self.task_runtime_mode = self._resolve_task_runtime(task_runtime)
        self.physics_dt = float(self.cfg_obj.physics_dt)
        self.decimation = int(self.cfg_obj.decimation)
        self.step_dt = self.physics_dt * self.decimation
        self.max_episode_length = int(max_episode_length or math.ceil(float(self.cfg_obj.episode_length_s) / self.step_dt))
        self._episode_length_np = np.zeros(self.num_envs, dtype=np.int64)
        self.episode_length_buf = self._episode_length_np
        self._episode_start_xy = np.zeros((self.num_envs, 2), dtype=np.float32)
        self._commanded_displacement = np.zeros((self.num_envs, 2), dtype=np.float32)
        self._episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self.common_step_counter = 0
        self.profile_step_counter = 0
        extra_reward_terms: list[str] = []
        if self.cfg_obj.training_profile == "run":
            extra_reward_terms.extend(("run_progress", "bound_gait"))
        if float(self.cfg_obj.rewards.track_velocity_low_speed) != 0.0:
            extra_reward_terms.append("track_velocity_low_speed")
        if float(self.cfg_obj.rewards.gait_contact_match) != 0.0:
            extra_reward_terms.append("gait_contact_match")
        if float(self.cfg_obj.rewards.turn_in_place_anchor) != 0.0:
            extra_reward_terms.append("turn_in_place_anchor")
        if float(self.cfg_obj.rewards.straight_heading_anchor) != 0.0:
            extra_reward_terms.append("straight_heading_anchor")
        if float(self.cfg_obj.rewards.track_turn_in_place) != 0.0:
            extra_reward_terms.append("track_turn_in_place")
        if float(self.cfg_obj.rewards.track_velocity_cycle_mean) != 0.0:
            extra_reward_terms.append("track_velocity_cycle_mean")
        self._reward_term_names = VELOCITY_REWARD_TERM_NAMES + tuple(extra_reward_terms)
        self._last_low_speed_kernel: np.ndarray | None = None
        self._last_stepping_gate_sums: np.ndarray | None = None
        self._last_low_speed_straight: np.ndarray | None = None
        self._last_low_speed_straight_signed: np.ndarray | None = None
        self._applied_low_speed_straight_prob: float | None = None
        self._last_pure_turn_tracking: np.ndarray | None = None
        self._last_turn_anchor_sums: np.ndarray | None = None
        self._last_heading_anchor_sums: np.ndarray | None = None
        self._last_turn_in_place_sums: np.ndarray | None = None
        self._last_cycle_mean_sums: np.ndarray | None = None
        self._last_run_launch_clock_sums: np.ndarray | None = None
        self._turn_in_place_anchor: TurnInPlaceAnchorTracker | None = (
            TurnInPlaceAnchorTracker(self.num_envs, backend="numpy")
            if float(self.cfg_obj.rewards.turn_in_place_anchor) != 0.0
            else None
        )
        self._straight_heading_anchor: StraightHeadingAnchorTracker | None = (
            StraightHeadingAnchorTracker(self.num_envs, backend="numpy")
            if float(self.cfg_obj.rewards.straight_heading_anchor) != 0.0
            else None
        )
        self._cycle_velocity_tracker: CausalCycleVelocityTracker | None = (
            CausalCycleVelocityTracker(
                self.num_envs,
                capacity=self.cfg_obj.rewards.cycle_mean_max_steps,
                backend="numpy",
            )
            if float(self.cfg_obj.rewards.track_velocity_cycle_mean) != 0.0
            else None
        )
        self._advance_task_time = False
        self._gait_clock: NumpyBipedalGaitClock | None = (
            NumpyBipedalGaitClock(
                self.cfg_obj.gait_clock,
                num_envs=self.num_envs,
                step_dt=self.step_dt,
                seed=self.seed,
            )
            if self.cfg_obj.gait_clock.enabled
            else None
        )
        self._gait_clock_pre_step_snapshot: dict[str, Any] | None = None
        self._gait_clock_saved_dt = np.zeros(self.num_envs, dtype=np.float32)
        self._gait_clock_saved_feet_down = np.ones(self.num_envs, dtype=bool)

        self._foot_count = len(self.cfg_obj.foot_names)
        self._gait_foot_indices = self.cfg_obj.gait_foot_indices
        self._gait_joint_indices = self.cfg_obj.gait_joint_indices
        self._encoder_bias = np.zeros((self.num_envs, self.num_actions), dtype=np.float32)
        self._push_time_left = np.zeros(self.num_envs, dtype=np.float32)
        self._push_step_left = np.zeros(self.num_envs, dtype=np.int64)
        self._push_count = np.zeros(self.num_envs, dtype=np.int64)
        self._spawn_indices = np.zeros(self.num_envs, dtype=np.int64)
        self._spawn_type_cols = np.zeros(self.num_envs, dtype=np.int64)
        self._spawn_env_levels = np.zeros(self.num_envs, dtype=np.int64)
        self._terrain_levels = np.zeros(self.num_envs, dtype=np.float32)
        self._terrain_curriculum_limits = np.zeros(self.num_envs, dtype=np.float32)
        self._reset_reasons = np.zeros(self.num_envs, dtype=np.int64)
        self._current_command_stage = 0
        self.project_path = Path(self.cfg_obj.project_path).resolve()
        self.context, self.robot, self._runtime_terrain_node = prepare_velocity_scene(
            self.cfg_obj,
            context=context,
        )
        self._terrain_config = terrain_generator_config(self._runtime_terrain_node)
        self._spawn_origins = terrain_spawn_origins(self._runtime_terrain_node)
        self._terrain_grid = TerrainGridSpec.from_terrain_data(
            self._terrain_config,
            self._spawn_origins,
        )
        self._spawn_grid_shape = (self._terrain_grid.rows, self._terrain_grid.cols)
        self._initialize_spawn_assignments()
        self._spawn_difficulties = self._terrain_grid.difficulty_scores()
        max_difficulty = max(float(np.max(self._spawn_difficulties)), 1.0e-6)
        self._spawn_levels = np.clip(self._spawn_difficulties / max_difficulty, 0.0, 1.0).astype(np.float32)

        if cfg.capture_transitions or cfg.robot_resource_path:
            from gobot.sim.providers import CompiledSceneArtifact
            self.compiled_artifact = CompiledSceneArtifact.from_mapping(self.context.compile_scene_artifact(gobot.PhysicsBackendType.MuJoCoCpu))
        self.context.build_world(gobot.PhysicsBackendType.MuJoCoCpu)

        self._scene_link_names = tuple(_node_names_by_type(self.robot, "Link3D"))
        self._height_scan_dim = self._sensor_dim(self.cfg_obj.observations.height_scan_sensor)
        if self.cfg_obj.observations.height_scan_sensor is not None and self._height_scan_dim == 0:
            raise RuntimeError(
                f"Gobot scene robot {self.cfg_obj.robot_name!r} has no usable height scan sensor "
                f"{self.cfg_obj.observations.height_scan_sensor!r}"
            )
        self._batch_link_names = tuple(
            dict.fromkeys(
                [str(name) for name in self._scene_link_names]
                or [self.cfg_obj.base_link, *self.cfg_obj.foot_link_names]
            )
        )
        self._torso_link = self.cfg_obj.robot.torso_link
        self._batch_link_index = {name: index for index, name in enumerate(self._batch_link_names)}
        self._foot_link_indices = np.asarray(
            [self._batch_link_index[name] for name in self.cfg_obj.foot_link_names],
            dtype=np.int64,
        )
        if self.cfg_obj.capture_transitions and self.cfg_obj.state_link_names:
            from .motion import MotionFeatureSpec
            self._motion_spec = MotionFeatureSpec(self.cfg_obj.joint_names, self.cfg_obj.state_link_names)
        else:
            self._motion_spec = None
        sensor_names = [foot.height_sensor for foot in self.cfg_obj.robot.feet]
        sensor_names.extend(foot.contact_sensor for foot in self.cfg_obj.robot.feet)
        if self.cfg_obj.observations.height_scan_sensor is not None:
            sensor_names.append(self.cfg_obj.observations.height_scan_sensor)
        self._batch_sensor_names = tuple(dict.fromkeys(sensor_names))
        self._batch_sensor_index = {name: index for index, name in enumerate(self._batch_sensor_names)}
        self._foot_height_sensor_indices = np.asarray(
            [self._batch_sensor_index.get(foot.height_sensor, -1) for foot in self.cfg_obj.robot.feet],
            dtype=np.int64,
        )
        self._foot_contact_sensor_indices = np.asarray(
            [self._batch_sensor_index.get(foot.contact_sensor, -1) for foot in self.cfg_obj.robot.feet],
            dtype=np.int64,
        )
        self._height_scan_sensor_index = (
            self._batch_sensor_index.get(self.cfg_obj.observations.height_scan_sensor, -1)
            if self.cfg_obj.observations.height_scan_sensor is not None
            else -1
        )
        self.runtime = BatchSimulationRuntime(
            self.context,
            robot=self.cfg_obj.robot_name,
            base_link=self.cfg_obj.base_link,
            joint_names=self.joint_names,
            link_names=self._batch_link_names,
            sensor_names=self._batch_sensor_names,
        )
        self.actor_obs_schema, self.critic_obs_schema = self._make_observation_schemas()
        self._actor_obs_slices = observation_field_slices(self.actor_obs_schema)
        self._critic_obs_slices = observation_field_slices(self.critic_obs_schema)
        self.action_spec = self._make_action_spec()
        self.observation_spec = self.actor_obs_schema
        self.frame_observation_spec = self.actor_obs_schema
        self.critic_observation_spec = self.critic_obs_schema
        self.num_obs = self.actor_obs_schema.dim
        self.num_privileged_obs = self.critic_obs_schema.dim
        self.backend = self._make_batch_backend()
        self.backend.configure(self.num_envs)
        self.resolved_sim_workers = self.backend.resolved_workers(self.sim_workers)
        self._configure_native_task_buffers()
        self._configure_native_command()
        self._apply_startup_domain_randomization()
        self.task_runtime_metadata = self._make_task_runtime_metadata()
        self.task_runtime_info = self._configure_task_runtime()

        self.cfg = {
            "name": self.cfg_obj.name,
            "source": "gobot.rl.locomotion.cpu_env",
            "task": self.cfg_obj.name,
            "obs_schema_version": self.actor_obs_schema.version,
            "obs_names": self.actor_obs_schema.names,
            "critic_obs_names": self.critic_obs_schema.names,
            "obs_spec": self.actor_obs_schema.metadata(),
            "critic_obs_spec": self.critic_obs_schema.metadata(),
            "action_spec": self.action_spec.metadata(),
            "task_runtime_metadata": self.task_runtime_metadata.metadata(),
            "task_runtime": dict(self.task_runtime_info),
            "robot": self.cfg_obj.robot_name,
            "scene_path": self.cfg_obj.scene_path,
            "project_path": str(self.project_path),
            "num_envs": self.num_envs,
            "num_obs": self.num_obs,
            "num_privileged_obs": self.num_privileged_obs,
            "num_actions": self.num_actions,
            "joint_names": self.joint_names,
            "height_scan_dim": self._height_scan_dim,
            "decimation": self.decimation,
            "physics_dt": self.physics_dt,
            "mujoco_solver_settings": dict(self.cfg_obj.mujoco_solver_settings),
            "step_dt": self.step_dt,
            "action_clip": self.cfg_obj.action_clip,
            "illegal_contact": self.cfg_obj.illegal_contact.enabled,
            "domain_randomization": self.cfg_obj.domain_randomization.enabled,
            "push_enabled": self.cfg_obj.push_enabled,
            "push_interval_steps": self.cfg_obj.push_interval_steps,
            "push_interval_range_s": self.cfg_obj.push_interval_range_s,
            "terrain_out_of_bounds": self.cfg_obj.terrain_out_of_bounds,
            "terrain_distance_buffer": self.cfg_obj.terrain_distance_buffer,
            "training_profile": self.cfg_obj.training_profile,
            "run_environment_ratio": self.cfg_obj.command.rel_run_envs,
            "run_velocity_x": tuple(self.cfg_obj.command.run_velocity_x),
            "run_velocity_curriculum": tuple(
                (int(stage.step), stage.run_velocity_x)
                for stage in self.cfg_obj.run_command_curriculum
            ),
            "bound_gait_reward": self.cfg_obj.rewards.bound_gait,
            "run_progress_reward": self.cfg_obj.rewards.run_progress,
            "fast_batch_view": bool(getattr(self.backend, "is_fast", False)),
        }
        self.extras: dict[str, Any] = {}
        self._obs, self._critic_obs = self._reset_all()
        self._state_obs_actor = self._obs.copy()
        self._state_obs_critic = self._critic_obs.copy()
        self._state_reward = np.zeros((self.num_envs,), dtype=np.float32)
        self._state_terminated = np.zeros((self.num_envs,), dtype=bool)
        self._state_truncated = np.zeros((self.num_envs,), dtype=bool)
        self._state_steps = self._episode_length_np
        self._state = BatchEnvState(
            obs={
                "actor": self._state_obs_actor,
                "critic": self._state_obs_critic,
            },
            reward=self._state_reward,
            terminated=self._state_terminated,
            truncated=self._state_truncated,
            info={"steps": self._state_steps},
        )

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        return {"actor": self.num_obs, "critic": self.num_privileged_obs}

    @staticmethod
    def _resolve_task_runtime(task_runtime: str | None) -> str:
        if task_runtime is None:
            task_runtime = "numpy"
        mode = str(task_runtime).lower()
        aliases = {
            "np": "numpy",
            "python": "numpy",
            "cpu": "numpy",
            "native": "numpy",
        }
        mode = aliases.get(mode, mode)
        if mode != "numpy":
            raise ValueError("task_runtime must be 'numpy'")
        return mode

    def _configure_task_runtime(self) -> dict[str, Any]:
        return self._task_runtime_info(
            mode="numpy",
            backend="gobot_native_cpu_batch_numpy",
        )

    def _task_runtime_info(
        self,
        *,
        mode: str,
        backend: str,
    ) -> dict[str, Any]:
        metadata = self.task_runtime_metadata
        arrays = getattr(self.backend, "_arrays", {})
        return {
            "mode": mode,
            "compiled": False,
            "installed": True,
            "backend": backend,
            "array_count": len(arrays),
            "array_names": tuple(sorted(str(name) for name in arrays)),
            "metadata": metadata.metadata(),
            "name": metadata.name,
            "version": metadata.version,
            "obs_groups_spec": dict(metadata.obs_groups_spec),
            "reward_names": tuple(metadata.reward_names),
        }

    @property
    def command_b(self) -> np.ndarray:
        backend = getattr(self, "backend", None)
        if backend is not None:
            return backend.state.command
        command_manager = getattr(self, "command_manager", None)
        if command_manager is not None and hasattr(command_manager, "command_b"):
            return command_manager.command_b
        return np.zeros((self.num_envs, 3), dtype=np.float32)

    def reset_seed(self, seed: int | None) -> None:
        super().reset_seed(seed)
        if seed is not None and getattr(self, "_gait_clock", None) is not None:
            self._gait_clock.reset_seed(int(seed))
        if seed is not None and getattr(self, "backend", None) is not None:
            self._configure_native_command()

    def _prepare_actions(self, actions: Any) -> np.ndarray:
        action_np = actions.detach().cpu().numpy() if hasattr(actions, "detach") else np.asarray(actions)
        action_np = np.asarray(action_np, dtype=np.float32).reshape(self.num_envs, self.num_actions)
        clip = getattr(self.cfg_obj, "action_clip", 1.0)
        self._submitted_actions = action_np.copy() if clip is None else np.clip(action_np, -float(clip), float(clip))
        return self._submitted_actions

    def get_observations(self) -> dict[str, np.ndarray]:
        return {key: value.copy() for key, value in self._state.obs.items()} if self._state is not None else {
            "actor": self._obs.copy(),
            "critic": self._critic_obs.copy(),
        }

    def init_state(self) -> BatchEnvState:
        return self._state

    def reset(
        self,
        env_ids: np.ndarray | None = None,
        *,
        seed: int | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if env_ids is None:
            self.reset_seed(seed)
            env_ids = np.arange(self.num_envs, dtype=np.int64)
        else:
            env_ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
            if seed is not None:
                self.reset_seed(seed)
        if env_ids.size == 0:
            return {
                "actor": np.zeros((0, self.num_obs), dtype=np.float32),
                "critic": np.zeros((0, self.num_privileged_obs), dtype=np.float32),
            }, {}
        if np.any(env_ids < 0) or np.any(env_ids >= self.num_envs):
            raise IndexError("reset env_ids contain an out-of-range environment id")
        full_reset = env_ids.size == self.num_envs and np.array_equal(env_ids, np.arange(self.num_envs, dtype=np.int64))
        if full_reset:
            self._episode_length_np[:] = 0
            self._episode_returns[:] = 0.0
            self._terrain_curriculum_limits[:] = 0.0
            self._push_count[:] = 0
        self._reset_envs(env_ids, np.zeros(env_ids.size, dtype=np.int64))
        self.backend.update_command_frames()
        batch_state = self.backend.state
        if self._gait_clock is not None:
            feet_down = np.all(np.asarray(batch_state.foot_contact) > 0.0, axis=1)
            dt_zero = np.zeros(self.num_envs, dtype=np.float32)
            if self.cfg_obj.command.source == "external":
                self._update_gait_clock_external_snapshot(
                    dt_vec=dt_zero,
                    feet_down=feet_down,
                    env_ids=None if full_reset else env_ids,
                )
            self._gait_clock.advance(
                self.command_b,
                dt_zero,
                intent=np.asarray(batch_state.target_command, dtype=np.float32),
                feet_down=feet_down,
                env_ids=None if full_reset else env_ids,
            )
        actor, critic = self._build_generic_velocity_observations(batch_state)
        self._copy_obs(batch_state, actor, critic)
        obs = actor.copy()
        if self.noise_cfg.level > 0.0 and self.cfg_obj.observations.actor_noise:
            obs[env_ids] = self._apply_actor_obs_noise(obs[env_ids])
        if not full_reset:
            retained = np.ones(self.num_envs, dtype=bool)
            retained[env_ids] = False
            obs[retained] = self._obs[retained]
            critic[retained] = self._critic_obs[retained]
        self._obs = obs
        self._critic_obs = critic
        if self._state is not None:
            self._sync_batch_env_state(
                reward=self._state.reward,
                terminated=self._state.terminated,
                truncated=self._state.truncated,
                obs_actor=obs,
                obs_critic=critic,
            )
            self._state.terminated[env_ids] = False
            self._state.truncated[env_ids] = False
            self._state.info["steps"][env_ids] = 0
        reset_info = {
            "reset_env_ids": env_ids.copy(),
            "reset_reason": self._reset_reasons[env_ids].copy(),
            "terrain_level": self._terrain_levels[env_ids].copy(),
        }
        return {"actor": obs[env_ids].copy(), "critic": critic[env_ids].copy()}, reset_info

    def reset_all(self, seed: int | None = None) -> dict[str, np.ndarray]:
        obs, _ = self.reset(seed=seed)
        return obs

    def step(self, actions):
        step_t0 = self.perf_counter()
        self.clear_step_final_observation()
        profile_marks = self._new_profile_marks()
        self.common_step_counter += 1
        self.profile_step_counter += 1
        self._sync_low_speed_straight_sampling()
        self._sync_low_speed_sampling()
        self._sync_stand_exit_run_sampling()
        motion_before = None
        if self._motion_spec is not None:
            from .motion import motion_features
            motion_before = motion_features(self.locomotion_state(), spec=self._motion_spec, device="cpu")

        t0 = self.perf_counter()
        action_np = self._prepare_actions(actions)
        apply_action_ms = (self.perf_counter() - t0) * 1000.0
        self._mark_profile(profile_marks, "action_prepare")

        t0 = self.perf_counter()
        self._mark_profile(profile_marks, "action_apply")
        backend_action_ms = (self.perf_counter() - t0) * 1000.0
        t0 = self.perf_counter()
        backend_step_actions_ms = 0.0
        task_runtime_ms = 0.0
        numpy_task_ms = 0.0
        action_step_t0 = self.perf_counter()
        self.backend.step_task_inputs(
            action_np,
            self.decimation,
            workers=self.sim_workers,
            simulate_action_latency=self.control_cfg.simulate_action_latency,
            post_step_sensing=False,
        )
        backend_step_actions_ms = (self.perf_counter() - action_step_t0) * 1000.0
        native_step_total_ms = (self.perf_counter() - t0) * 1000.0
        self._mark_profile(profile_marks, "physics")
        t0 = self.perf_counter()
        batch_state = self.backend.state
        backend_refresh_cache_ms = (self.perf_counter() - t0) * 1000.0
        task_t0 = self.perf_counter()
        self._run_task_runtime(advance_time=True)
        task_runtime_ms = (self.perf_counter() - task_t0) * 1000.0
        numpy_task_ms = task_runtime_ms
        self._mark_profile(profile_marks, "state")
        step_core_ms = backend_action_ms + native_step_total_ms + backend_refresh_cache_ms + task_runtime_ms
        native_profile = self.backend.step_profile()
        t0 = self.perf_counter()
        self._mark_profile(profile_marks, "command")

        foot_heights = batch_state.foot_height
        foot_contacts = batch_state.foot_contact
        self._mark_profile(profile_marks, "contact")
        rewards = np.asarray(batch_state.reward, dtype=np.float32).copy()
        reward_terms = {}
        if self.collect_step_extras:
            reward_terms = {
                name: np.asarray(batch_state.reward_terms[:, index], dtype=np.float32)
                for index, name in enumerate(self._reward_term_names)
            }
        training_stats = None
        if self.collect_training_stats:
            from .ops.training_log import (
                command_band_statistics,
                command_step_statistics,
                exact_low_speed_mode_statistics,
                low_speed_kernel_statistics,
                step_statistics,
            )
            training_stats = {
                "reward_terms": np.asarray(batch_state.reward_terms).copy(),
                "metrics": step_statistics(
                    np, momentum=np.asarray(batch_state.angular_momentum),
                    foot_velocity=np.asarray(batch_state.foot_velocity), contact=np.asarray(batch_state.foot_contact),
                    first_contact=np.asarray(batch_state.first_contact), peak_height=np.asarray(batch_state.foot_peak_height),
                    foot_force=np.asarray(batch_state.foot_contact_force),
                    linear_velocity=_quat_rotate_inv_batch(np.asarray(batch_state.base_linear_velocity), np.asarray(batch_state.base_quaternion)),
                    angular_velocity=_quat_rotate_inv_batch(np.asarray(batch_state.base_angular_velocity), np.asarray(batch_state.base_quaternion)), command=self.command_b),
                "command_metrics": command_step_statistics(np, command=self.command_b),
                "command_band_sums": command_band_statistics(np, command=self.command_b),
                "exact_low_speed_frames": exact_low_speed_mode_statistics(np, command=self.command_b),
            }
            if self._last_low_speed_kernel is not None:
                reward_cfg = self.cfg_obj.rewards
                ls_sums, ls_max = low_speed_kernel_statistics(
                    np,
                    command=self.command_b,
                    kernel=self._last_low_speed_kernel,
                    min_command=reward_cfg.low_speed_min_command,
                    max_command=reward_cfg.low_speed_max_command,
                )
                training_stats["low_speed_kernel_sums"] = ls_sums
                training_stats["low_speed_kernel_max"] = ls_max
            if self._last_stepping_gate_sums is not None:
                training_stats["stepping_gate_sums"] = self._last_stepping_gate_sums
            if self._last_low_speed_straight is not None:
                training_stats["command_low_speed_straight"] = self._last_low_speed_straight
            if self._last_low_speed_straight_signed is not None:
                training_stats["command_low_speed_straight_signed"] = self._last_low_speed_straight_signed
            if self._last_pure_turn_tracking is not None:
                training_stats["pure_turn_tracking_sums"] = self._last_pure_turn_tracking
            if self._last_turn_anchor_sums is not None:
                training_stats["turn_anchor_sums"] = self._last_turn_anchor_sums
            if self._last_heading_anchor_sums is not None:
                training_stats["heading_anchor_sums"] = self._last_heading_anchor_sums
            if self._last_turn_in_place_sums is not None:
                training_stats["turn_in_place_kernel_sums"] = self._last_turn_in_place_sums
            if self._last_cycle_mean_sums is not None:
                training_stats["cycle_mean_kernel_sums"] = self._last_cycle_mean_sums
            if self._last_run_launch_clock_sums is not None:
                training_stats["run_launch_clock_sums"] = self._last_run_launch_clock_sums
        self._mark_profile(profile_marks, "reward")
        log_values: dict[str, float] = {}
        if self.collect_step_extras:
            log_values = {
                "velocity_error": float(np.mean(batch_state.velocity_error)),
                "foot_clearance": float(np.mean(foot_heights)) if foot_heights.size else 0.0,
                "foot_contact_ratio": float(np.mean(foot_contacts)) if foot_contacts.size else 0.0,
                "foot_slip": float(np.mean(batch_state.foot_slip)),
                "terrain_normal_error": float(np.mean(batch_state.terrain_normal_error)),
                "illegal_contact_count": float(np.mean(batch_state.illegal_contact_count)),
                "self_collision_count": float(np.mean(batch_state.self_collision_count)),
                "shank_collision_count": float(np.mean(batch_state.shank_collision_count)),
                "trunk_head_collision_count": float(np.mean(batch_state.trunk_head_collision_count)),
                "landing_force": float(np.mean(np.sum(batch_state.landing_force, axis=1))),
                "encoder_bias_abs": float(np.mean(np.abs(batch_state.encoder_bias))),
                "push_count": float(np.mean(self._push_count)),
            }
        update_state_ms = (self.perf_counter() - t0) * 1000.0

        t0 = self.perf_counter()
        terminated = np.asarray(batch_state.terminated, dtype=bool).copy()
        self._episode_length_np += 1
        terrain_out = self._terrain_out_of_bounds(batch_state)
        time_outs = (self._episode_length_np >= self.max_episode_length) | terrain_out
        done_envs = terminated | time_outs
        reset_reason = np.where(terminated, 1, np.where(terrain_out, 3, np.where(time_outs, 2, 0))).astype(np.int64)
        self._episode_returns += rewards
        transition_state = transition_obs = None
        if self.cfg_obj.capture_transitions:
            transition_state = {key: value.copy() for key, value in self.locomotion_state().items()}
            a, c = self._build_generic_velocity_observations(batch_state)
            transition_obs = {"actor": a.copy(), "critic": c.copy()}
        self._apply_pushes()
        reset_env_ids = np.flatnonzero(done_envs).astype(np.int64)
        if reset_env_ids.size:
            for env_id in reset_env_ids:
                self._update_terrain_curriculum_limit_from_position(
                    int(env_id),
                    batch_state.base_position[int(env_id)],
                )
            self._reset_envs(reset_env_ids, reset_reason[reset_env_ids])
        if self.collect_step_extras:
            log_values["terrain_curriculum_limit"] = float(np.mean(self._terrain_curriculum_limits))

        active_envs = ~done_envs
        self._previous_actions[active_envs] = batch_state.previous_action[active_envs]
        self._last_actions[active_envs] = batch_state.last_action[active_envs]
        cached_contacts = None if reset_env_ids.size else (
            batch_state.foot_contact.copy(), batch_state.foot_contact_force.copy())

        # Refresh after events and resets, before command-frame updates and observations.
        batch_state = self.backend.refresh()
        self._commanded_displacement += command_displacement_step(
            np.asarray(batch_state.command), np.asarray(batch_state.base_quaternion),
            (~done_envs).astype(np.float32) * self.step_dt, np)
        time_left_before = (
            np.asarray(batch_state.command_time_left, dtype=np.float32).copy()
            if (
                self._cycle_velocity_tracker is not None
                or self._straight_heading_anchor is not None
            )
            and self.cfg_obj.command.source != "external"
            else None
        )
        self.backend.advance_commands(done_envs)
        if time_left_before is not None:
            time_left_after = np.asarray(batch_state.command_time_left, dtype=np.float32)
            resampled = (~done_envs) & (
                ((time_left_before - np.float32(self.step_dt)) <= np.float32(0.0))
                | (time_left_after > time_left_before + np.float32(1.0e-6))
            )
            resampled_ids = np.flatnonzero(resampled).astype(np.int64)
            if resampled_ids.size > 0:
                if self._cycle_velocity_tracker is not None:
                    self._cycle_velocity_tracker.reset(resampled_ids)
                if self._straight_heading_anchor is not None:
                    heading_now = heading_from_quat_numpy(batch_state.base_quaternion)
                    self._straight_heading_anchor.on_command_change(
                        resampled_ids,
                        heading_now[resampled_ids],
                    )
        self._limit_running_commands()
        if self._gait_clock is not None:
            dt_vec = (~done_envs).astype(np.float32) * np.float32(self.step_dt)
            contact_now = np.asarray(batch_state.foot_contact if cached_contacts is None else cached_contacts[0])
            feet_down = np.all(contact_now > 0.0, axis=1)
            if self.cfg_obj.command.source == "external":
                self._update_gait_clock_external_snapshot(
                    dt_vec=dt_vec,
                    feet_down=feet_down,
                    env_ids=None,
                )
            self._gait_clock.advance(
                self.command_b,
                dt_vec,
                intent=np.asarray(batch_state.target_command, dtype=np.float32),
                feet_down=feet_down,
            )
        self._mark_profile(profile_marks, "termination_reset")
        reset_done_ms = (self.perf_counter() - t0) * 1000.0

        t0 = self.perf_counter()
        actor_obs, critic_obs = self._build_generic_velocity_observations(batch_state, contacts=cached_contacts)
        self._copy_obs(batch_state, actor_obs, critic_obs)
        obs_np = np.asarray(batch_state.actor_obs, dtype=np.float32).copy()
        critic_np = np.asarray(batch_state.critic_obs, dtype=np.float32).copy()
        if self.noise_cfg.level > 0.0 and self.cfg_obj.observations.actor_noise:
            obs_np = self._apply_actor_obs_noise(obs_np)
        self._mark_profile(profile_marks, "obs_build")
        self._obs = obs_np
        self._critic_obs = critic_np
        self._mark_profile(profile_marks, "tensor_convert")
        observation_ms = (self.perf_counter() - t0) * 1000.0

        log_info = self._step_log_info(batch_state, reset_reason, log_values) if self.collect_step_extras else {}
        if reward_terms:
            for name, value in reward_terms.items():
                log_info[f"reward/{name}"] = np.asarray(float(np.mean(value)), dtype=np.float32)
        extras = {
            "time_outs": time_outs.copy(),
            "log": log_info,
        }
        if reward_terms:
            extras["reward_terms"] = {name: value.copy() for name, value in reward_terms.items()}
        self._mark_profile(profile_marks, "extras")
        if profile_marks is not None:
            for name, value in self._consume_profile_marks(profile_marks).items():
                extras["log"][f"/profile/{name}_ms"] = np.asarray(value, dtype=np.float32)
        self.extras = extras
        self._sync_batch_env_state(
            reward=rewards,
            terminated=terminated,
            truncated=time_outs,
            obs_actor=obs_np,
            obs_critic=critic_np,
            info_extra={
                "reset_reason": reset_reason,
                "time_outs": time_outs,
                "log": extras["log"],
            },
        )
        if training_stats is not None:
            training_stats["reset_reason"] = reset_reason
            self._state.info["training_stats"] = training_stats
        if reward_terms:
            self._state.info["reward_terms"] = reward_terms
        if transition_obs is not None:
            self._state.final_observation = transition_obs
            self._state.info.update(transition_observation=transition_obs, transition_state=transition_state,
                                    final_observation=transition_obs, _final_observation=done_envs)
            if motion_before is not None and transition_state is not None:
                import torch
                from .motion import motion_features
                # For surviving envs, read the post-refresh state so joints, links, and
                # root twist share the exact same physical timestamp (t + dt).
                motion_after = motion_features(self.locomotion_state(), spec=self._motion_spec, device="cpu")
                if bool(done_envs.any()):
                    done_after = motion_features(transition_state, spec=self._motion_spec, device="cpu")
                    done_mask = torch.as_tensor(done_envs, dtype=torch.bool).unsqueeze(-1)
                    motion_after = torch.where(done_mask, done_after, motion_after)
                self._state.info["motion_pair"] = torch.cat((motion_before, motion_after), dim=1)
        self.step_counter += 1
        timing = self._state.info.setdefault("timing", {})
        timing["env_step_total_ms"] = (self.perf_counter() - step_t0) * 1000.0
        timing["apply_action_ms"] = apply_action_ms
        timing["step_core_ms"] = step_core_ms
        timing["backend_apply_action_ms"] = backend_action_ms
        timing["backend_physics_ms"] = native_step_total_ms
        timing["native_step_total_ms"] = native_step_total_ms
        timing["backend_step_actions_ms"] = backend_step_actions_ms
        timing["task_runtime_ms"] = task_runtime_ms
        timing["numpy_task_ms"] = numpy_task_ms
        timing["backend_refresh_cache_ms"] = backend_refresh_cache_ms
        timing["update_state_ms"] = update_state_ms + observation_ms
        timing["reset_done_ms"] = reset_done_ms
        for key, value in native_profile.items():
            timing[f"native_{key}"] = float(value)
        return self._state

    @property
    def terrain_origins(self):
        return self._spawn_origins.copy()

    @property
    def terrain_grid_shape(self):
        return self._spawn_grid_shape

    @property
    def terrain_type_names(self):
        return tuple(entry["name"] for entry in self._terrain_config["sub_terrains"])

    def _limit_running_commands(self):
        if not self.cfg_obj.running_terrain_types:
            self._running_allowed_mask = None
            return
        allowed = running_terrain_allowed_mask(
            self._spawn_type_cols,
            self._spawn_env_levels,
            allowed_types=self.cfg_obj.running_terrain_types,
            max_running_level=self.cfg_obj.max_running_terrain_level,
        )
        self._running_allowed_mask = np.asarray(allowed, dtype=bool)
        self.backend.state.command[~allowed, 0] = np.minimum(self.backend.state.command[~allowed, 0], 1.2)
        run_flags = self.backend.state.command_is_run_env
        if getattr(run_flags, "flags", None) is not None and run_flags.flags.writeable:
            run_flags[~allowed] = False

    def _effective_run_env_mask(self, state=None) -> np.ndarray:
        source = self.backend.state if state is None else state
        mask = np.asarray(
            getattr(source, "command_is_run_env", np.zeros(self.num_envs, dtype=bool)),
            dtype=bool,
        )
        allowed = getattr(self, "_running_allowed_mask", None)
        if allowed is not None:
            return mask & allowed
        return mask

    def _update_gait_clock_external_snapshot(
        self,
        *,
        dt_vec: np.ndarray,
        feet_down: np.ndarray,
        env_ids: np.ndarray | None = None,
    ) -> None:
        if self._gait_clock is None:
            return
        if env_ids is None or self._gait_clock_pre_step_snapshot is None:
            self._gait_clock_pre_step_snapshot = self._gait_clock.snapshot()
            self._gait_clock_saved_dt[...] = dt_vec
            self._gait_clock_saved_feet_down[...] = feet_down
            return
        ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            return
        current = self._gait_clock.snapshot()
        for key, value in current.items():
            if key == "rng_state":
                self._gait_clock_pre_step_snapshot[key] = value
            else:
                self._gait_clock_pre_step_snapshot[key][ids] = value[ids]
        self._gait_clock_saved_dt[ids] = dt_vec[ids]
        self._gait_clock_saved_feet_down[ids] = feet_down[ids]

    def set_command(self, command):
        value = np.asarray(command, dtype=np.float32)
        if value.shape not in ((3,), (self.num_envs, 3)) or not np.isfinite(value).all():
            raise ValueError("command must be finite with shape (3,) or (num_envs, 3)")
        prev_command = np.asarray(self.command_b, dtype=np.float32).copy()
        broadcast = np.broadcast_to(value, (self.num_envs, 3)).copy()
        if self.cfg_obj.command.source == "external":
            heading_targets = np.zeros(self.num_envs, dtype=np.float32)
            time_left = np.zeros(self.num_envs, dtype=np.float32)
        else:
            heading_targets = np.asarray(self.backend.state.command_heading_target, dtype=np.float32).copy()
            time_left = np.asarray(self.backend.state.command_time_left, dtype=np.float32).copy()
        self.backend.set_commands(
            range(self.num_envs),
            commands=broadcast,
            heading_targets=heading_targets,
            time_left=time_left,
        )
        new_command = np.asarray(self.command_b, dtype=np.float32)
        if self._cycle_velocity_tracker is not None or self._straight_heading_anchor is not None:
            changed_ids = np.flatnonzero(
                np.linalg.norm(new_command - prev_command, axis=1) > np.float32(1.0e-4)
            ).astype(np.int64)
            if changed_ids.size > 0:
                if self._cycle_velocity_tracker is not None:
                    self._cycle_velocity_tracker.reset(changed_ids)
                if self._straight_heading_anchor is not None:
                    heading_now = heading_from_quat_numpy(self.backend.state.base_quaternion)
                    self._straight_heading_anchor.on_command_change(
                        changed_ids,
                        heading_now[changed_ids],
                    )
        if self._gait_clock is not None and not np.array_equal(prev_command, new_command):
            if self._gait_clock_pre_step_snapshot is not None:
                self._gait_clock.restore(self._gait_clock_pre_step_snapshot)
                self._gait_clock.advance(
                    new_command,
                    self._gait_clock_saved_dt,
                    intent=new_command,
                    feet_down=self._gait_clock_saved_feet_down,
                )
            else:
                feet_down = np.all(np.asarray(self.backend.state.foot_contact) > 0.0, axis=1)
                self._gait_clock.advance(
                    new_command,
                    0.0,
                    intent=new_command,
                    feet_down=feet_down,
                )
        actor, critic = self._build_generic_velocity_observations(self.backend.state)
        self._obs, self._critic_obs = actor.copy(), critic.copy()
        np.copyto(self._state_obs_actor, self._obs)
        np.copyto(self._state_obs_critic, self._critic_obs)

    def locomotion_state(self):
        state = self.backend.state
        result = {name: getattr(state, name) for name in ("base_position", "base_quaternion", "base_linear_velocity_body",
                "base_angular_velocity_body", "joint_position", "joint_velocity", "foot_contact", "foot_velocity", "angular_momentum", "foot_position")}
        for key in ("linear", "angular"):
            result[f"base_{key}_velocity_body"] = _quat_rotate_inv_batch(
                np.asarray(getattr(state, f"base_{key}_velocity")), np.asarray(state.base_quaternion))
        result["base_clearance"] = state.height_scan[:, self._height_scan_dim // 2]
        result.update(
            command_mode=np.asarray(state.command_mode),
            joint_effort=np.asarray(state.torques),
            foot_height=np.asarray(state.foot_height),
            foot_force=np.asarray(state.foot_contact_force),
            command=self.command_b,
            target_command=np.asarray(state.target_command),
            stop_time=np.asarray(state.command_stop_time),
            pre_stop_command=np.asarray(state.command_pre_stop),
            pre_stop_mode=np.asarray(state.command_pre_stop_mode),
            terrain_level=self._spawn_env_levels,
            terrain_type=self._spawn_type_cols,
        )
        if self.cfg_obj.state_link_names:
            result["link_position"] = state.link_position[:, [self._batch_link_index[name] for name in self.cfg_obj.state_link_names]]
        if self._gait_clock is not None:
            result["gait_clock"] = self._gait_clock.observation()
            result["gait_phase"] = self._gait_clock.phase.copy()
            result["gait_weight"] = self._gait_clock.weight.copy()
            result["gait_active"] = self._gait_clock.active.copy()
            result["gait_from_run"] = self._gait_clock.from_run.copy()
            result["gait_run_launch_remaining"] = self._gait_clock.run_launch_remaining.copy()
        return result

    @property
    def terrain_assignments(self):
        return self._spawn_env_levels.copy(), self._spawn_type_cols.copy()

    def set_terrain_assignments(self, levels, types, *, fixed=False):
        rows, cols = self._spawn_grid_shape
        levels_np, types_np = validate_terrain_assignments(
            levels,
            types,
            num_envs=self.num_envs,
            rows=rows,
            cols=cols,
        )
        self._fixed_terrain_assignments = bool(fixed)
        self._spawn_env_levels[:] = levels_np
        self._spawn_type_cols[:] = types_np

    def close(self) -> None:
        backend = getattr(self, "backend", None)
        if backend is not None and hasattr(backend, "close"):
            backend.close()
        self.context.clear_world()
        self.context.clear_scene()

    def set_training_progress(self, common_steps: int) -> None:
        self.common_step_counter = max(0, int(common_steps))
        self._apply_command_curriculum()

    def training_state_dict(self) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "rng_state": self._rng.bit_generator.state,
            "command_rng_state": self.backend.command_random_state(),
        }
        if self._gait_clock is not None:
            extra["gait_clock_state"] = self._gait_clock.state_dict()
        return build_env_training_state(
            backend="mujoco-cpu",
            num_envs=self.num_envs,
            common_step_counter=self.common_step_counter,
            training_profile=self.cfg_obj.training_profile,
            profile_step_counter=self.profile_step_counter,
            levels=self._spawn_env_levels,
            terrain_types=self._spawn_type_cols,
            rows=self._spawn_grid_shape[0],
            cols=self._spawn_grid_shape[1],
            extra=extra,
        )

    def load_training_state_dict(self, state: Mapping[str, Any]) -> dict[str, Any]:
        rows, cols = self._spawn_grid_shape
        restored = restore_env_training_state(
            state,
            backend="mujoco-cpu",
            num_envs=self.num_envs,
            training_profile=self.cfg_obj.training_profile,
            current_levels=self._spawn_env_levels,
            current_types=self._spawn_type_cols,
            rows=rows,
            cols=cols,
        )
        self.profile_step_counter = restored.profile_step_counter
        self.set_training_progress(restored.common_step_counter)
        np.copyto(self._spawn_env_levels, restored.levels)
        np.copyto(self._spawn_type_cols, restored.terrain_types)
        self._rng.bit_generator.state = dict(state["rng_state"])
        self.backend.restore_command_random_state(state["command_rng_state"])
        if self._gait_clock is not None and "gait_clock_state" in state:
            self._gait_clock.load_state_dict(state["gait_clock_state"])
        self.reset()
        return env_training_restore_summary(
            restored,
            mean_terrain_level=float(np.mean(self._spawn_env_levels)),
        )

    def _step_log_info(self, batch_state: Any, reset_reason: np.ndarray, log_values: Mapping[str, float]) -> dict[str, np.ndarray]:
        command = np.asarray(batch_state.command, dtype=np.float32)
        gravity_down = np.asarray(batch_state.projected_gravity, dtype=np.float32)
        return {
            "/velocity/terrain_level": np.asarray(float(np.mean(self._terrain_levels)), dtype=np.float32),
            "/velocity/velocity_error": np.asarray(log_values["velocity_error"], dtype=np.float32),
            "/velocity/foot_clearance": np.asarray(log_values["foot_clearance"], dtype=np.float32),
            "/velocity/foot_contact_ratio": np.asarray(log_values["foot_contact_ratio"], dtype=np.float32),
            "/velocity/foot_slip": np.asarray(log_values["foot_slip"], dtype=np.float32),
            "/velocity/terrain_normal_error": np.asarray(log_values["terrain_normal_error"], dtype=np.float32),
            "/velocity/illegal_contact_count": np.asarray(log_values["illegal_contact_count"], dtype=np.float32),
            "/velocity/self_collision_count": np.asarray(log_values["self_collision_count"], dtype=np.float32),
            "/velocity/shank_collision_count": np.asarray(log_values["shank_collision_count"], dtype=np.float32),
            "/velocity/trunk_head_collision_count": np.asarray(log_values["trunk_head_collision_count"], dtype=np.float32),
            "/velocity/landing_force": np.asarray(log_values["landing_force"], dtype=np.float32),
            "/velocity/terrain_curriculum_limit": np.asarray(log_values["terrain_curriculum_limit"], dtype=np.float32),
            "/velocity/encoder_bias_abs": np.asarray(log_values["encoder_bias_abs"], dtype=np.float32),
            "/velocity/push_count": np.asarray(log_values["push_count"], dtype=np.float32),
            "/velocity/command_stage": np.asarray(float(self._current_command_stage), dtype=np.float32),
            "/velocity/run_command_stage": np.asarray(float(self._current_run_command_stage), dtype=np.float32),
            "/velocity/reset_reason": np.asarray(float(np.mean(reset_reason)), dtype=np.float32),
            "/velocity/command_speed": np.asarray(float(np.mean(np.linalg.norm(command[:, :2], axis=1))), dtype=np.float32),
            "/velocity/command_yaw_abs": np.asarray(float(np.mean(np.abs(command[:, 2]))), dtype=np.float32),
            "/velocity/base_clearance": np.asarray(float(np.mean(batch_state.base_clearance)), dtype=np.float32),
            "/velocity/upright": np.asarray(float(np.mean(-gravity_down[:, 2])), dtype=np.float32),
            "/velocity/command_vx": np.asarray(float(np.mean(command[:, 0])), dtype=np.float32),
            "/velocity/command_vy": np.asarray(float(np.mean(command[:, 1])), dtype=np.float32),
            "/velocity/command_yaw": np.asarray(float(np.mean(command[:, 2])), dtype=np.float32),
            "/velocity/run_env_ratio": np.asarray(
                float(np.mean(self._effective_run_env_mask())), dtype=np.float32
            ),
        }

    def _make_observation_schemas(self) -> tuple[ObservationSpec, ObservationSpec]:
        obs_cfg = self.cfg_obj.observations
        actor_height_dim = self._height_scan_dim if obs_cfg.include_height_scan else 0
        critic_height_dim = (
            self._height_scan_dim if obs_cfg.resolved_critic_include_height_scan else 0
        )
        include_gait_clock = bool(self.cfg_obj.gait_clock.enabled)
        return (
            velocity_actor_observation_schema(
                self.num_actions,
                actor_height_dim,
                include_base_lin_vel=obs_cfg.include_base_lin_vel,
                include_gait_clock=include_gait_clock,
            ),
            velocity_critic_observation_schema(
                self.num_actions,
                critic_height_dim,
                self._foot_count,
                include_gait_clock=include_gait_clock,
            ),
        )

    def _apply_actor_obs_noise(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).copy()
        for field_name, noise_key in (
            ("base_lin_vel_b", "base_lin_vel"),
            ("base_ang_vel_b", "base_ang_vel"),
            ("projected_gravity", "projected_gravity"),
            ("joint_pos_rel", "joint_pos"),
            ("joint_vel", "joint_vel"),
        ):
            section = self._actor_obs_slices.get(field_name)
            if section is not None:
                obs[:, section] = self._obs_noise(obs[:, section], noise_key, corrupt=True)
        height_section = self._actor_obs_slices.get("height_scan")
        if height_section is not None:
            scale = max(self.cfg_obj.observations.terrain_scan_max_distance, 1.0e-6)
            height = obs[:, height_section] * scale
            obs[:, height_section] = self._obs_noise(
                height,
                "height_scan",
                corrupt=True,
            ) / scale
        return obs

    def _make_action_spec(self) -> ActionSpec:
        clip = getattr(self.cfg_obj, "action_clip", None)
        lower = -math.inf if clip is None else -float(clip)
        upper = math.inf if clip is None else float(clip)
        return ActionSpec(
            version=f"{self.actor_obs_schema.version}_action_v1",
            fields=tuple(SpecField(str(name), 1) for name in self.joint_names),
            lower=lower,
            upper=upper,
        )

    def _make_task_runtime_metadata(self) -> TaskRuntimeMetadata:
        return TaskRuntimeMetadata(
            name=self.cfg_obj.name,
            version=self.cfg_obj.name,
            obs_groups_spec={"actor": self.actor_obs_schema.dim, "critic": self.critic_obs_schema.dim},
            reward_names=self._reward_term_names,
            backend="gobot_native_cpu_batch_numpy",
            cache_info={
                "scene_source": "jscn",
                "scene_path": self.cfg_obj.scene_path,
                "native_contact_detail": "substep_contact_history",
                "domain_randomization_backend": "per_env_mjmodel_pool",
            },
        )

    def _apply_actions(self, actions: np.ndarray) -> None:
        targets = self.target_positions_from_actions(actions)
        backend = getattr(self, "backend", None)
        if backend is not None and hasattr(backend, "set_position_targets"):
            backend.set_position_targets(targets)
            return
        runtime = getattr(self, "runtime", None)
        if runtime is not None and hasattr(runtime, "set_joint_position_targets"):
            runtime.set_joint_position_targets(targets)
            return
        raise RuntimeError("CpuVelocityEnv has no backend/runtime action target sink")

    def _sync_batch_env_state(
        self,
        *,
        reward: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        obs_actor: np.ndarray | None = None,
        obs_critic: np.ndarray | None = None,
        info_extra: Mapping[str, Any] | None = None,
    ) -> None:
        info: dict[str, Any] = {
            "steps": self._state_steps,
        }
        if self._state is not None and self._state.final_observation is not None:
            terminal_mask = self._state.info.get("_final_observation")
            if isinstance(terminal_mask, np.ndarray) and bool(np.any(terminal_mask)):
                info["final_observation"] = self._state.final_observation
                info["_final_observation"] = terminal_mask
        if info_extra:
            info.update(info_extra)
        if obs_actor is None:
            obs_actor = self._obs
        if obs_critic is None:
            obs_critic = self._critic_obs
        np.copyto(self._state_obs_actor, obs_actor)
        np.copyto(self._state_obs_critic, obs_critic)
        np.copyto(self._state_reward, np.asarray(reward, dtype=np.float32).reshape(self.num_envs))
        np.copyto(self._state_terminated, np.asarray(terminated, dtype=bool).reshape(self.num_envs))
        np.copyto(self._state_truncated, np.asarray(truncated, dtype=bool).reshape(self.num_envs))
        np.copyto(self._state_steps, self._episode_length_np)
        if self._state is None:
            self._state = BatchEnvState(
                obs={
                    "actor": self._state_obs_actor,
                    "critic": self._state_obs_critic,
                },
                reward=self._state_reward,
                terminated=self._state_terminated,
                truncated=self._state_truncated,
                info=info,
            )
        else:
            self._state.info = info

    def _sensor_dim(self, sensor_name: str | None) -> int:
        if sensor_name is None:
            return 0
        sensor = self.robot.find(sensor_name) or find_node_by_name(self.robot, sensor_name)
        if sensor is None:
            return 0
        if getattr(sensor, "pattern_mode", None) == gobot.RayPatternMode.Grid:
            grid_size = np.asarray(getattr(sensor, "grid_size"), dtype=np.float64)
            resolution = float(getattr(sensor, "grid_resolution"))
            if grid_size.shape == (2,) and resolution > 0.0:
                return (int(round(float(grid_size[0]) / resolution)) + 1) * (
                    int(round(float(grid_size[1]) / resolution)) + 1
                )
        if hasattr(sensor, "sample_offsets"):
            return len(getattr(sensor, "sample_offsets", []))
        if hasattr(sensor, "grid_size") and hasattr(sensor, "grid_resolution"):
            grid_size = np.asarray(getattr(sensor, "grid_size"), dtype=np.float64)
            resolution = float(getattr(sensor, "grid_resolution"))
            if grid_size.shape == (2,) and resolution > 0.0:
                return (int(round(float(grid_size[0]) / resolution)) + 1) * (
                    int(round(float(grid_size[1]) / resolution)) + 1
                )
        return 0

    def _joint_gain_array(self, value: float | Sequence[float]) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32)
        if array.ndim == 0:
            return np.full((self.num_actions,), float(array), dtype=np.float32)
        array = array.reshape(-1)
        if array.shape != (self.num_actions,):
            raise ValueError(f"joint gain array must have shape ({self.num_actions},), got {array.shape}")
        return array.astype(np.float32, copy=True)

    def _make_batch_backend(self):
        illegal_cfg = self.cfg_obj.illegal_contact
        if hasattr(self.context, "create_locomotion_batch_view"):
            spec = LocomotionBatchSpec(
                foot_shape_groups=[foot.collision_shapes for foot in self.cfg_obj.robot.feet],
                imu_sensor=self.cfg_obj.robot.imu_sensor,
                angular_momentum_sensor=self.cfg_obj.robot.angular_momentum_sensor,
                randomization_link=self.cfg_obj.robot.torso_link,
                foot_link_names=self.cfg_obj.foot_link_names,
                foot_height_sensor_names=[foot.height_sensor for foot in self.cfg_obj.robot.feet],
                foot_contact_sensor_names=[foot.contact_sensor for foot in self.cfg_obj.robot.feet],
                height_scan_sensor=self.cfg_obj.observations.height_scan_sensor,
                thigh_shape_patterns=illegal_cfg.thigh_shape_patterns,
                shank_shape_patterns=illegal_cfg.shank_shape_patterns,
                trunk_head_shape_patterns=illegal_cfg.trunk_head_shape_patterns,
                terminate_on_thigh_contact=illegal_cfg.terminate_on_thigh,
                ground_force_threshold=illegal_cfg.ground_force_threshold,
                self_collision_force_threshold=illegal_cfg.self_collision_force_threshold,
                reward_term_count=len(self._reward_term_names),
                task_param_count=len(_TASK_PARAM),
                task_flag_count=len(_TASK_FLAG),
                actor_obs_dim=self.num_obs,
                critic_obs_dim=self.num_privileged_obs,
            )
            return NativeLocomotionBatchBackend(
                self.runtime,
                spec=spec,
            )
        raise RuntimeError("Gobot locomotion velocity training requires create_locomotion_batch_view native binding")

    def _configure_native_task_buffers(self) -> None:
        state = self.backend.state
        np.copyto(state.default_joint_position, self.default_joint_pos.astype(np.float32))
        np.copyto(state.action_scale, self.action_scale.astype(np.float32))
        if "action_clip" in getattr(self.backend, "_arrays", {}):
            clip = getattr(self.cfg_obj, "action_clip", None)
            state.action_clip[:] = -1.0 if clip is None else float(clip)
        state.pose_std_standing[:] = 1.0
        state.pose_std_walking[:] = 1.0
        state.pose_std_running[:] = 1.0
        reward_cfg = self.cfg_obj.rewards
        self.backend.set_stepping_gate_debounce(reward_cfg.stepping_gate_debounce_s)
        standing = self._pose_std_array(reward_cfg.pose_std_standing)
        walking = self._pose_std_array(reward_cfg.pose_std_walking)
        running = self._pose_std_array(reward_cfg.pose_std_running)
        np.copyto(state.pose_std_standing, standing)
        np.copyto(state.pose_std_walking, walking)
        np.copyto(state.pose_std_running, running)

        reward_weights = np.zeros_like(state.reward_weights, dtype=np.float32)
        reward_weights[: len(self._reward_weights())] = np.asarray(self._reward_weights(), dtype=np.float32)
        np.copyto(state.reward_weights, reward_weights)

        params = np.zeros_like(state.task_params, dtype=np.float32)
        params[_TASK_PARAM["step_dt"]] = self.step_dt
        params[_TASK_PARAM["lin_vel_std2"]] = reward_cfg.lin_vel_std**2
        params[_TASK_PARAM["ang_vel_std2"]] = reward_cfg.ang_vel_std**2
        params[_TASK_PARAM["upright_std2"]] = reward_cfg.upright_std**2
        params[_TASK_PARAM["command_threshold"]] = reward_cfg.command_threshold
        params[_TASK_PARAM["height_scan_max_distance"]] = self.cfg_obj.observations.terrain_scan_max_distance
        np.copyto(state.task_params, params)

        flags = np.zeros_like(state.task_flags, dtype=np.float32)
        flags[_TASK_FLAG["rough_terrain"]] = 1.0
        np.copyto(state.task_flags, flags)

    def _reward_weights(self) -> tuple[float, ...]:
        reward_cfg = self.cfg_obj.rewards
        return tuple(float(getattr(reward_cfg, name)) for name in self._reward_term_names)

    def _pose_std_array(self, mapping: Mapping[str, float]) -> np.ndarray:
        return posture_std(self.joint_names, mapping)

    def _configure_native_command(self) -> None:
        command_cfg = self.cfg_obj.command
        ranges = command_cfg.ranges
        self.backend.configure_command(
            step_dt=self.step_dt,
            resampling_time_range=command_cfg.resampling_time_range,
            lin_vel_x=ranges.lin_vel_x,
            lin_vel_y=ranges.lin_vel_y,
            ang_vel_z=ranges.ang_vel_z,
            heading=ranges.heading,
            rel_standing_envs=command_cfg.rel_standing_envs,
            rel_heading_envs=command_cfg.rel_heading_envs,
            rel_world_envs=command_cfg.rel_world_envs,
            rel_forward_envs=command_cfg.rel_forward_envs,
            rel_run_envs=command_cfg.rel_run_envs,
            run_velocity_x_min=command_cfg.run_velocity_x[0],
            run_velocity_x_max=command_cfg.run_velocity_x[1],
            heading_command=command_cfg.heading_command,
            heading_control_stiffness=command_cfg.heading_control_stiffness,
            zero_small_xy_threshold=command_cfg.zero_small_xy_threshold,
            seed=self.seed + 17_171,
            mode_probabilities=command_cfg.mode_probabilities,
            external_commands=command_cfg.source == "external",
            minimum_forward_velocity=command_cfg.minimum_forward_velocity,
            minimum_moving_velocity=command_cfg.minimum_moving_velocity,
            rel_turn_in_place_envs=command_cfg.rel_turn_in_place_envs,
            stand_exit_turn_in_place_prob=command_cfg.stand_exit_turn_in_place_prob,
            turn_in_place_deadband=command_cfg.turn_in_place_deadband,
            rel_low_speed_straight_envs=self._effective_low_speed_straight_prob(),
            low_speed_straight_speed_min=command_cfg.low_speed_straight_speed_range[0],
            low_speed_straight_speed_max=command_cfg.low_speed_straight_speed_range[1],
        )
        self._applied_low_speed_straight_prob = self._effective_low_speed_straight_prob()
        self._applied_low_speed_prob = None
        self._sync_low_speed_sampling(force=True)
        self._applied_stand_exit_run_prob = None
        self._sync_stand_exit_run_sampling(force=True)
        self._apply_command_curriculum()

    def _effective_low_speed_straight_prob(self) -> float:
        command_cfg = self.cfg_obj.command
        prob = float(command_cfg.rel_low_speed_straight_envs)
        if prob <= 0.0:
            return 0.0
        if (
            command_cfg.low_speed_straight_start_step > 0
            and self.common_step_counter < command_cfg.low_speed_straight_start_step
        ):
            return 0.0
        return prob

    def _sync_low_speed_straight_sampling(self, *, force: bool = False) -> None:
        if not hasattr(self, "backend"):
            return
        prob = self._effective_low_speed_straight_prob()
        if not force and self._applied_low_speed_straight_prob == prob:
            return
        speed_lo, speed_hi = self.cfg_obj.command.low_speed_straight_speed_range
        self.backend.set_command_low_speed_straight_sampling(
            rel_low_speed_straight_envs=prob,
            low_speed_straight_speed_min=speed_lo,
            low_speed_straight_speed_max=speed_hi,
        )
        self._applied_low_speed_straight_prob = prob

    def _effective_low_speed_prob(self) -> float:
        command_cfg = self.cfg_obj.command
        prob = float(command_cfg.rel_low_speed_envs)
        if prob <= 0.0:
            return 0.0
        if (
            command_cfg.low_speed_start_step > 0
            and self.common_step_counter < command_cfg.low_speed_start_step
        ):
            return 0.0
        return prob

    def _sync_low_speed_sampling(self, *, force: bool = False) -> None:
        if not hasattr(self, "backend"):
            return
        prob = self._effective_low_speed_prob()
        if not force and getattr(self, "_applied_low_speed_prob", None) == prob:
            return
        command_cfg = self.cfg_obj.command
        if prob <= 0.0 and not hasattr(getattr(self.backend, "_view", None), "set_command_low_speed_sampling"):
            self._applied_low_speed_prob = 0.0
            return
        self.backend.set_command_low_speed_sampling(
            rel_low_speed_envs=prob,
            mode_probabilities=command_cfg.low_speed_mode_probabilities,
            straight_range=command_cfg.low_speed_straight_range,
            straight_backward_prob=command_cfg.low_speed_straight_backward_prob,
            turn_range=command_cfg.low_speed_turn_range,
            lateral_range=command_cfg.low_speed_lateral_range,
            mixed_lin_vel_x=command_cfg.low_speed_mixed_lin_vel_x,
            mixed_lin_vel_y=command_cfg.low_speed_mixed_lin_vel_y,
            mixed_ang_vel_z=command_cfg.low_speed_mixed_ang_vel_z,
            min_magnitude=command_cfg.low_speed_min_magnitude,
        )
        self._applied_low_speed_prob = prob

    def _effective_stand_exit_run_prob(self) -> float:
        command_cfg = self.cfg_obj.command
        prob = float(command_cfg.stand_exit_run_prob)
        if prob <= 0.0:
            return 0.0
        if (
            command_cfg.stand_exit_run_start_step > 0
            and self.common_step_counter < command_cfg.stand_exit_run_start_step
        ):
            return 0.0
        return prob

    def _sync_stand_exit_run_sampling(self, *, force: bool = False) -> None:
        if not hasattr(self, "backend"):
            return
        prob = self._effective_stand_exit_run_prob()
        if not force and getattr(self, "_applied_stand_exit_run_prob", None) == prob:
            return
        command_cfg = self.cfg_obj.command
        if prob <= 0.0 and not hasattr(getattr(self.backend, "_view", None), "set_command_stand_exit_run_sampling"):
            self._applied_stand_exit_run_prob = 0.0
            return
        self.backend.set_command_stand_exit_run_sampling(
            stand_exit_run_prob=prob,
            velocity_x_range=command_cfg.stand_exit_run_velocity_x,
        )
        self._applied_stand_exit_run_prob = prob

    def _initialize_spawn_assignments(self) -> None:
        rows, cols = self._spawn_grid_shape
        if rows <= 0 or cols <= 0:
            return
        rng = np.random.default_rng(self.seed)
        if not self.cfg_obj.terrain_curriculum:
            self._spawn_type_cols[:] = rng.integers(0, cols, size=self.num_envs).astype(np.int64)
            self._spawn_env_levels[:] = rng.integers(0, rows, size=self.num_envs).astype(np.int64)
            return
        self._spawn_type_cols[:] = self._terrain_grid.assign_curriculum_types(
            self.num_envs,
            fallback="proportional",
            proportions=self.cfg_obj.terrain_type_proportions,
        )
        max_init_level_cfg = self.cfg_obj.max_init_terrain_level
        max_init_level = rows - 1 if max_init_level_cfg is None else min(int(max_init_level_cfg), rows - 1)
        self._spawn_env_levels[:] = rng.integers(0, max_init_level + 1, size=self.num_envs).astype(np.int64)

    def _terrain_out_of_bounds(self, state: Any) -> np.ndarray:
        if not self.cfg_obj.terrain_out_of_bounds:
            return np.zeros((self.num_envs,), dtype=bool)
        base_pos = np.asarray(state.base_position, dtype=np.float32)
        if base_pos.shape[0] != self.num_envs or base_pos.shape[1] < 2:
            return np.zeros((self.num_envs,), dtype=bool)
        limit_x, limit_y = self._terrain_grid.bounds_limits(
            self.cfg_obj.terrain_distance_buffer,
            require_finite=True,
        )
        return (np.abs(base_pos[:, 0]) > limit_x) | (np.abs(base_pos[:, 1]) > limit_y)

    def _sample_spawn_index(self, env_id: int) -> int:
        rows, cols = self._spawn_grid_shape
        if rows * cols == self._spawn_origins.shape[0] and rows > 0 and cols > 0:
            row = int(np.clip(self._spawn_env_levels[env_id], 0, rows - 1))
            col = int(np.clip(self._spawn_type_cols[env_id], 0, cols - 1))
            return row * cols + col
        return int(env_id % self._spawn_origins.shape[0])

    def _apply_command_curriculum(self) -> None:
        self._current_command_stage, self._current_run_command_stage = apply_command_curriculum(
            self.cfg_obj.command,
            self.cfg_obj.command_curriculum,
            self.cfg_obj.run_command_curriculum,
            common_step_counter=self.common_step_counter,
            profile_step_counter=self.profile_step_counter,
        )
        if hasattr(self, "backend"):
            ranges = self.cfg_obj.command.ranges
            self.backend.set_command_ranges(
                lin_vel_x=ranges.lin_vel_x,
                lin_vel_y=ranges.lin_vel_y,
                ang_vel_z=ranges.ang_vel_z,
            )
            self.backend.set_command_run_sampling(
                rel_run_envs=self.cfg_obj.command.rel_run_envs,
                run_velocity_x_min=self.cfg_obj.command.run_velocity_x[0],
                run_velocity_x_max=self.cfg_obj.command.run_velocity_x[1],
            )
            self._sync_low_speed_straight_sampling()
            self._sync_low_speed_sampling()
            self._sync_stand_exit_run_sampling()

    def _reset_all(self):
        env_ids = np.arange(self.num_envs, dtype=np.int64)
        self._reset_envs(env_ids, np.zeros(self.num_envs, dtype=np.int64))
        self.backend.update_command_frames()
        batch_state = self.backend.state
        if self._gait_clock is not None:
            feet_down = np.all(np.asarray(batch_state.foot_contact) > 0.0, axis=1)
            dt_zero = np.zeros(self.num_envs, dtype=np.float32)
            if self.cfg_obj.command.source == "external":
                self._update_gait_clock_external_snapshot(
                    dt_vec=dt_zero,
                    feet_down=feet_down,
                    env_ids=None,
                )
            self._gait_clock.advance(
                self.command_b,
                dt_zero,
                intent=np.asarray(batch_state.target_command, dtype=np.float32),
                feet_down=feet_down,
            )
        self._run_task_runtime(advance_time=False)
        obs = np.asarray(batch_state.actor_obs, dtype=np.float32).copy()
        critic = np.asarray(batch_state.critic_obs, dtype=np.float32).copy()
        if self.noise_cfg.level > 0.0 and self.cfg_obj.observations.actor_noise:
            obs = self._apply_actor_obs_noise(obs)
        return obs, critic

    def _run_task_runtime(self, *, advance_time: bool = False) -> None:
        self._advance_task_time = bool(advance_time)
        try:
            self._run_batch_task_numpy()
        finally:
            self._advance_task_time = False

    def _run_batch_task_numpy(self) -> None:
        self._run_velocity_task_numpy()

    def _build_generic_velocity_observations(self, state: Any, *, contacts=None) -> tuple[np.ndarray, np.ndarray]:
        params = np.asarray(state.task_params, dtype=np.float32)
        height_scan_scale = 1.0 / max(float(params[_TASK_PARAM["height_scan_max_distance"]]), 1.0e-6)
        lin_vel = np.asarray(state.base_linear_velocity_body, dtype=np.float32)
        ang_vel = np.asarray(state.base_angular_velocity_body, dtype=np.float32)
        gravity = np.asarray(state.projected_gravity, dtype=np.float32)
        joint_pos = np.asarray(state.joint_position, dtype=np.float32)
        joint_vel = np.asarray(state.joint_velocity, dtype=np.float32)
        last_action = np.asarray(state.last_action, dtype=np.float32)
        command = np.asarray(state.command, dtype=np.float32)
        default_joint_position = np.asarray(state.default_joint_position, dtype=np.float32).reshape(1, -1)
        joint_pos_rel = joint_pos - default_joint_position
        height_scan = np.asarray(state.height_scan, dtype=np.float32)
        scaled_height = height_scan * height_scan_scale if height_scan.shape[1] > 0 else None

        gait_clock = getattr(self, "_gait_clock", None)
        actor_slices = getattr(self, "_actor_obs_slices", None)
        critic_slices = getattr(self, "_critic_obs_slices", None)
        if actor_slices is None or critic_slices is None:
            obs_cfg = self.cfg_obj.observations
            h_dim = int(height_scan.shape[1])
            foot_count = int(np.asarray(state.foot_height).shape[1])
            actor_schema = velocity_actor_observation_schema(
                self.num_actions,
                h_dim if obs_cfg.include_height_scan else 0,
                include_base_lin_vel=obs_cfg.include_base_lin_vel,
                include_gait_clock=gait_clock is not None,
            )
            critic_schema = velocity_critic_observation_schema(
                self.num_actions,
                h_dim if obs_cfg.resolved_critic_include_height_scan else 0,
                foot_count,
                include_gait_clock=gait_clock is not None,
            )
            actor_slices = observation_field_slices(actor_schema)
            critic_slices = observation_field_slices(critic_schema)
            actor_dim, critic_dim = actor_schema.dim, critic_schema.dim
        else:
            actor_dim, critic_dim = self.num_obs, self.num_privileged_obs

        actor_obs = np.empty((self.num_envs, actor_dim), dtype=np.float32)
        if "base_lin_vel_b" in actor_slices:
            actor_obs[:, actor_slices["base_lin_vel_b"]] = lin_vel
        actor_obs[:, actor_slices["base_ang_vel_b"]] = ang_vel
        actor_obs[:, actor_slices["projected_gravity"]] = gravity
        actor_obs[:, actor_slices["joint_pos_rel"]] = (
            joint_pos_rel + np.asarray(state.encoder_bias, dtype=np.float32)
        )
        actor_obs[:, actor_slices["joint_vel"]] = joint_vel
        actor_obs[:, actor_slices["last_action"]] = last_action
        actor_obs[:, actor_slices["command"]] = command
        gait_clock_obs = gait_clock.observation() if gait_clock is not None else None
        if "gait_clock" in actor_slices and gait_clock_obs is not None:
            actor_obs[:, actor_slices["gait_clock"]] = gait_clock_obs
        if "height_scan" in actor_slices and scaled_height is not None:
            actor_obs[:, actor_slices["height_scan"]] = scaled_height

        contact, force = (state.foot_contact, state.foot_contact_force) if contacts is None else contacts
        contact_force_log = np.sign(force) * np.log1p(np.abs(force))
        critic_obs = np.empty((self.num_envs, critic_dim), dtype=np.float32)
        critic_obs[:, critic_slices["base_lin_vel_b"]] = lin_vel
        critic_obs[:, critic_slices["base_ang_vel_b"]] = ang_vel
        critic_obs[:, critic_slices["projected_gravity"]] = gravity
        critic_obs[:, critic_slices["joint_pos_rel"]] = joint_pos_rel
        critic_obs[:, critic_slices["joint_vel"]] = joint_vel
        critic_obs[:, critic_slices["last_action"]] = last_action
        critic_obs[:, critic_slices["command"]] = command
        if "gait_clock" in critic_slices and gait_clock_obs is not None:
            critic_obs[:, critic_slices["gait_clock"]] = gait_clock_obs
        if "height_scan" in critic_slices and scaled_height is not None:
            critic_obs[:, critic_slices["height_scan"]] = scaled_height
        critic_obs[:, critic_slices["foot_height"]] = np.asarray(state.foot_height, dtype=np.float32)
        critic_obs[:, critic_slices["foot_air_time"]] = np.asarray(state.foot_air_time, dtype=np.float32)
        critic_obs[:, critic_slices["foot_contact"]] = np.asarray(contact, dtype=np.float32)
        critic_obs[:, critic_slices["foot_contact_forces_log"]] = (
            np.asarray(contact_force_log, dtype=np.float32).reshape(self.num_envs, -1)
        )
        return actor_obs, critic_obs

    def _run_velocity_task_numpy(self) -> None:
        state = self.backend.state
        params = np.asarray(state.task_params, dtype=np.float32)
        weights = np.asarray(state.reward_weights, dtype=np.float32)
        reward_cfg = self.cfg_obj.rewards

        step_dt = float(params[_TASK_PARAM["step_dt"]]) if params.size > _TASK_PARAM["step_dt"] else self.step_dt
        lin_vel_std2 = max(float(params[_TASK_PARAM["lin_vel_std2"]]), 1.0e-6)
        ang_vel_std2 = max(float(params[_TASK_PARAM["ang_vel_std2"]]), 1.0e-6)
        upright_std2 = max(float(params[_TASK_PARAM["upright_std2"]]), 1.0e-6)
        command_threshold = float(params[_TASK_PARAM["command_threshold"]])

        command = np.asarray(state.command, dtype=np.float32)
        base_quaternion = np.asarray(state.base_quaternion, dtype=np.float32)
        lin_vel = _quat_rotate_inv_batch(
            np.asarray(state.base_linear_velocity, dtype=np.float32),
            base_quaternion,
        )
        ang_vel = _quat_rotate_inv_batch(
            np.asarray(state.base_angular_velocity, dtype=np.float32),
            base_quaternion,
        )
        joint_pos = np.asarray(state.joint_position, dtype=np.float32)
        previous_action = np.asarray(state.previous_action, dtype=np.float32)
        submitted_action = np.asarray(state.submitted_action, dtype=np.float32)
        current_action = np.asarray(state.action, dtype=np.float32)
        default_joint_position = np.asarray(state.default_joint_position, dtype=np.float32).reshape(1, -1)
        diff = joint_pos - default_joint_position
        command_xy_norm = np.linalg.norm(command[:, :2], axis=1)
        command_speed = command_xy_norm + np.abs(command[:, 2])
        active = (command_speed > command_threshold).astype(np.float32)

        lin_error = np.sum(np.square(command[:, :2] - lin_vel[:, :2]), axis=1) + np.square(lin_vel[:, 2])
        ang_error = np.square(command[:, 2] - ang_vel[:, 2]) + np.sum(np.square(ang_vel[:, :2]), axis=1)
        terrain_up_b = self._terrain_up_body_from_scan(state) if reward_cfg.upright_reference == "terrain" else _quat_rotate_inv_batch(
            np.broadcast_to(np.array([0., 0., 1.], dtype=np.float32), (self.num_envs, 3)), base_quaternion)
        body_ang_vel = np.asarray(state.base_angular_velocity, dtype=np.float32)
        if self.cfg_obj.robot is not None and self.cfg_obj.robot.torso_link != self.cfg_obj.base_link:
            torso = self._batch_link_index[self.cfg_obj.robot.torso_link]
            torso_quat = np.asarray(state.link_quaternion)[:, torso]
            # Express the estimated terrain normal in the torso frame.
            terrain_up_w = _quat_rotate_inv_batch(terrain_up_b, base_quaternion * np.asarray([1, -1, -1, -1]))
            terrain_up_b = _quat_rotate_inv_batch(terrain_up_w, torso_quat)
            body_ang_vel = np.asarray(state.link_angular_velocity)[:, torso]
        upright_error = np.sum(np.square(terrain_up_b[:, :2]), axis=1)
        pose_std = self._posture_std(command_speed)
        pose_error = np.mean(np.square(diff / np.maximum(pose_std, 1.0e-6)), axis=1)
        dof_pos_limits = self._soft_joint_limit_penalty(state, float(reward_cfg.soft_joint_pos_limit_factor))
        action_rate_l2 = np.sum(np.square(current_action - previous_action), axis=1)

        foot_contact = np.asarray(state.foot_contact, dtype=np.float32)
        foot_contact_mask = foot_contact > 0.0
        foot_height = np.asarray(state.foot_height, dtype=np.float32)
        foot_vel = np.asarray(state.foot_velocity, dtype=np.float32)
        foot_vel_xy = np.linalg.norm(foot_vel[:, :, :2], axis=2) if foot_vel.size else np.zeros_like(foot_height)
        foot_clearance = (
            np.sum(np.abs(foot_height - float(reward_cfg.foot_clearance_target_height)) * foot_vel_xy, axis=1)
            if foot_height.size
            else np.zeros((self.num_envs,), dtype=np.float32)
        )
        foot_peak_height = np.asarray(state.foot_peak_height, dtype=np.float32)
        first_contact = np.asarray(state.first_contact, dtype=np.float32)
        foot_swing_height = (
            np.sum(np.square(foot_peak_height / max(float(reward_cfg.foot_clearance_target_height), 1.0e-6) - 1.0) * first_contact, axis=1)
            if foot_peak_height.size
            else np.zeros((self.num_envs,), dtype=np.float32)
        )
        foot_slip = np.sum(np.square(foot_vel_xy) * foot_contact_mask.astype(np.float32), axis=1)
        soft_landing = np.sum(np.asarray(state.landing_force, dtype=np.float32), axis=1)

        terms = self._zero_reward_terms(state)
        stepping_gate = None
        self._last_stepping_gate_sums = None
        if reward_cfg.stepping_gate_time is not None:
            debounce_active = (
                reward_cfg.stepping_gate_debounce_s > 0.0
                and (
                    reward_cfg.stepping_gate_debounce_start_step <= 0
                    or self.common_step_counter > reward_cfg.stepping_gate_debounce_start_step
                )
            )
            foot_contact_time = np.asarray(
                state.foot_stepping_gate_contact_time if debounce_active else state.foot_contact_time,
                dtype=np.float32,
            )
            stepping_gate = stepping_gate_factor(
                np,
                command=command,
                foot_contact_time=foot_contact_time,
                gate_time=reward_cfg.stepping_gate_time,
                min_command=reward_cfg.stepping_gate_min_command,
                max_command=reward_cfg.stepping_gate_max_command,
            )
            if getattr(self, "collect_training_stats", False):
                from .ops.training_log import stepping_gate_statistics
                self._last_stepping_gate_sums = stepping_gate_statistics(
                    np,
                    command=command,
                    foot_contact_time=foot_contact_time,
                    gate_time=reward_cfg.stepping_gate_time,
                    min_command=reward_cfg.stepping_gate_min_command,
                    max_command=reward_cfg.stepping_gate_max_command,
                    stepping_gate=stepping_gate,
                )
        linear_tracking = np.exp(-lin_error / lin_vel_std2)
        if reward_cfg.yaw_vel_std is None:
            yaw_tracking = np.exp(-ang_error / ang_vel_std2)
        else:
            yaw_vel_std2 = max(float(reward_cfg.yaw_vel_std) ** 2, 1.0e-6)
            roll_pitch_error = np.sum(np.square(ang_vel[:, :2]), axis=1)
            yaw_error = np.square(command[:, 2] - ang_vel[:, 2])
            yaw_tracking = np.exp(-(roll_pitch_error / ang_vel_std2 + yaw_error / yaw_vel_std2))
        if stepping_gate is not None:
            linear_tracking = linear_tracking * stepping_gate
            yaw_tracking = yaw_tracking * stepping_gate
        self._set_reward_term(terms, "track_linear_velocity", weights[0] * linear_tracking)
        track_ang_reward = weights[1] * yaw_tracking
        self._set_reward_term(terms, "track_angular_velocity", track_ang_reward)
        self._last_pure_turn_tracking = None
        if getattr(self, "collect_training_stats", False):
            from .ops.training_log import pure_turn_tracking_statistics
            self._last_pure_turn_tracking = pure_turn_tracking_statistics(
                np,
                command=command,
                angular_velocity_body=ang_vel,
                track_angular_reward=track_ang_reward,
            )
        self._set_reward_term(terms, "upright", weights[2] * np.exp(-upright_error / upright_std2))
        self._set_reward_term(terms, "pose", weights[3] * np.exp(-pose_error))
        self._set_reward_term(terms, "body_ang_vel", weights[4] * np.sum(np.square(body_ang_vel[:, :2]), axis=1))
        self._set_reward_term(terms, "angular_momentum", weights[5] * np.sum(np.square(getattr(state, "angular_momentum", np.zeros((self.num_envs, 3), dtype=np.float32))), axis=1))
        self._set_reward_term(terms, "dof_pos_limits", weights[6] * dof_pos_limits)
        self._set_reward_term(terms, "action_rate_l2", weights[7] * action_rate_l2)
        air_time = np.asarray(state.foot_air_time)
        air_time_reward = ((air_time > 0.05) & (air_time < 0.5)).sum(axis=1) * (command_speed > 0.5)
        self._set_reward_term(terms, "air_time", weights[8] * air_time_reward)
        self._set_reward_term(terms, "foot_clearance", weights[9] * foot_clearance * active)
        self._set_reward_term(terms, "foot_swing_height", weights[10] * foot_swing_height * active)
        self._set_reward_term(terms, "foot_slip", weights[11] * foot_slip * active)
        self._set_reward_term(terms, "soft_landing", weights[12] * soft_landing * active)
        self_collisions = np.asarray(state.self_collision_count, dtype=np.float32)
        self._set_reward_term(terms, "self_collisions", weights[13] * self_collisions)
        self._set_reward_term(terms, "shank_collision", weights[14] * np.asarray(state.shank_collision_count, dtype=np.float32))
        self._set_reward_term(
            terms,
            "trunk_head_collision",
            weights[15] * np.asarray(state.trunk_head_collision_count, dtype=np.float32),
        )
        run_mask = self._effective_run_env_mask(state)
        if "run_progress" in self._reward_term_names:
            progress_index = self._reward_term_names.index("run_progress")
            run_progress = np.clip(
                lin_vel[:, 0] / np.maximum(command[:, 0], 0.1),
                0.0,
                1.0,
            ) * run_mask
            self._set_reward_term(
                terms,
                "run_progress",
                weights[progress_index] * run_progress,
            )
        if "bound_gait" in self._reward_term_names:
            gait_index = self._reward_term_names.index("bound_gait")
            gait_score = bound_gait_score_numpy(
                foot_contact,
                foot_vel,
                foot_height,
                current_action,
                lin_vel[:, 0],
                command[:, 0],
                run_mask,
                foot_indices=self._gait_foot_indices,
                joint_indices=self._gait_joint_indices,
                motion_std=reward_cfg.bound_gait_motion_std,
                action_std=reward_cfg.bound_gait_action_std,
                height_sync_std=reward_cfg.bound_gait_height_sync_std,
                height_separation_std=reward_cfg.bound_gait_height_separation_std,
                trot_penalty=reward_cfg.bound_gait_trot_penalty,
            )
            self._set_reward_term(terms, "bound_gait", weights[gait_index] * gait_score)
        self._last_low_speed_kernel = None
        if "track_velocity_low_speed" in self._reward_term_names:
            low_speed_index = self._reward_term_names.index("track_velocity_low_speed")
            low_speed_kernel = low_speed_velocity_tracking_kernel(
                np,
                command=command,
                linear_velocity_body=lin_vel,
                angular_velocity_body=ang_vel,
                lin_std=reward_cfg.low_speed_lin_vel_std,
                yaw_std=reward_cfg.low_speed_ang_vel_std,
                min_command=reward_cfg.low_speed_min_command,
                max_command=reward_cfg.low_speed_max_command,
                combine=reward_cfg.low_speed_combine,
            )
            if stepping_gate is not None:
                low_speed_kernel = low_speed_kernel * stepping_gate
            self._set_reward_term(
                terms,
                "track_velocity_low_speed",
                weights[low_speed_index] * low_speed_kernel,
            )
            self._last_low_speed_kernel = low_speed_kernel
        self._last_run_launch_clock_sums = None
        gait_clock = getattr(self, "_gait_clock", None)
        if "gait_contact_match" in self._reward_term_names and gait_clock is not None:
            gait_match_index = self._reward_term_names.index("gait_contact_match")
            gait_weight, gait_swing, gait_progress = gait_clock.schedule()
            use_debounced = (
                bool(reward_cfg.gait_contact_use_debounced)
                and reward_cfg.stepping_gate_debounce_s > 0.0
                and (
                    reward_cfg.stepping_gate_debounce_start_step <= 0
                    or self.common_step_counter > reward_cfg.stepping_gate_debounce_start_step
                )
            )
            match_contact_time = np.asarray(
                state.foot_stepping_gate_contact_time if use_debounced else state.foot_contact_time,
                dtype=np.float32,
            )
            gait_match = gait_contact_match_reward(
                np,
                foot_contact_time=match_contact_time,
                weight=gait_weight,
                swing=gait_swing,
                progress=gait_progress,
                stance_lift_penalty=reward_cfg.gait_stance_lift_penalty,
                swing_contact_penalty=reward_cfg.gait_swing_contact_penalty,
                swing_contact_grace=reward_cfg.gait_swing_contact_grace,
            )
            weighted_gait_match = weights[gait_match_index] * gait_match
            self._set_reward_term(
                terms,
                "gait_contact_match",
                weighted_gait_match,
            )
            if getattr(self, "collect_training_stats", False):
                launch_f = (gait_clock.run_launch_remaining > np.float32(1.0e-6)).astype(np.float32)
                run_thr = self.cfg_obj.gait_clock.run_speed
                vx_gt_run = (
                    float((self.command_b[:, 0] > np.float32(run_thr)).sum())
                    if run_thr is not None
                    else 0.0
                )
                self._last_run_launch_clock_sums = np.asarray(
                    (
                        float(self.num_envs),
                        vx_gt_run,
                        float(launch_f.sum()),
                        float((weighted_gait_match * launch_f).sum()),
                        float(weighted_gait_match.sum()),
                        float((gait_match * launch_f).sum()),
                    ),
                    dtype=np.float32,
                )
        self._last_turn_anchor_sums = None
        turn_in_place_anchor = getattr(self, "_turn_in_place_anchor", None)
        if (
            "turn_in_place_anchor" in self._reward_term_names
            and turn_in_place_anchor is not None
        ):
            anchor_index = self._reward_term_names.index("turn_in_place_anchor")
            anchor_active = (
                reward_cfg.turn_in_place_anchor_start_step <= 0
                or self.common_step_counter > reward_cfg.turn_in_place_anchor_start_step
            )
            if self._advance_task_time:
                anchor_excess, anchor_stats = turn_in_place_anchor.step(
                    command,
                    np.asarray(state.base_position, dtype=np.float32)[:, :2],
                    step_dt=step_dt,
                    deadband=reward_cfg.turn_in_place_anchor_deadband,
                    saturation=reward_cfg.turn_in_place_anchor_saturation,
                    braking_time=reward_cfg.turn_in_place_anchor_braking_time,
                    min_command=reward_cfg.turn_in_place_anchor_min_command,
                    collect_stats=bool(getattr(self, "collect_training_stats", False)) and anchor_active,
                )
            else:
                anchor_excess = np.zeros((self.num_envs,), dtype=np.float32)
                anchor_stats = None
            if anchor_active:
                self._set_reward_term(
                    terms,
                    "turn_in_place_anchor",
                    weights[anchor_index] * anchor_excess,
                )
                self._last_turn_anchor_sums = anchor_stats
            else:
                self._set_reward_term(
                    terms,
                    "turn_in_place_anchor",
                    np.zeros((self.num_envs,), dtype=np.float32),
                )
                self._last_turn_anchor_sums = None
        self._last_heading_anchor_sums = None
        straight_heading_anchor = getattr(self, "_straight_heading_anchor", None)
        if (
            "straight_heading_anchor" in self._reward_term_names
            and straight_heading_anchor is not None
        ):
            h_anchor_index = self._reward_term_names.index("straight_heading_anchor")
            h_anchor_active = (
                reward_cfg.straight_heading_anchor_start_step <= 0
                or self.common_step_counter > reward_cfg.straight_heading_anchor_start_step
            )
            if self._advance_task_time:
                is_heading_env = (
                    np.zeros(self.num_envs, dtype=bool)
                    if self.cfg_obj.command.source == "external"
                    else np.asarray(
                        getattr(state, "command_is_heading_env", np.zeros(self.num_envs, dtype=bool)),
                        dtype=bool,
                    )
                )
                h_anchor_excess, h_anchor_stats = straight_heading_anchor.step(
                    command,
                    heading_from_quat_numpy(base_quaternion),
                    is_heading_env=is_heading_env,
                    step_dt=step_dt,
                    deadband=reward_cfg.straight_heading_anchor_deadband,
                    saturation=reward_cfg.straight_heading_anchor_saturation,
                    settling_time=reward_cfg.straight_heading_anchor_settling_time,
                    min_command=reward_cfg.straight_heading_anchor_min_command,
                    collect_stats=bool(getattr(self, "collect_training_stats", False)) and h_anchor_active,
                )
            else:
                h_anchor_excess = np.zeros((self.num_envs,), dtype=np.float32)
                h_anchor_stats = None
            if h_anchor_active:
                self._set_reward_term(
                    terms,
                    "straight_heading_anchor",
                    weights[h_anchor_index] * h_anchor_excess,
                )
                self._last_heading_anchor_sums = h_anchor_stats
            else:
                self._set_reward_term(
                    terms,
                    "straight_heading_anchor",
                    np.zeros((self.num_envs,), dtype=np.float32),
                )
                self._last_heading_anchor_sums = None
        self._last_turn_in_place_sums = None
        if "track_turn_in_place" in self._reward_term_names:
            turn_index = self._reward_term_names.index("track_turn_in_place")
            turn_kernel = turn_in_place_velocity_tracking_kernel(
                np,
                command=command,
                linear_velocity_body=lin_vel,
                angular_velocity_body=ang_vel,
                lin_std=reward_cfg.turn_in_place_lin_vel_std,
                yaw_std=reward_cfg.turn_in_place_ang_vel_std,
                min_command=reward_cfg.turn_in_place_min_command,
                max_command=reward_cfg.turn_in_place_max_command,
                combine=reward_cfg.turn_in_place_combine,
            )
            if stepping_gate is not None:
                turn_kernel = turn_kernel * stepping_gate
            self._set_reward_term(
                terms,
                "track_turn_in_place",
                weights[turn_index] * turn_kernel,
            )
            if getattr(self, "collect_training_stats", False):
                from .ops.training_log import turn_in_place_kernel_statistics
                self._last_turn_in_place_sums = turn_in_place_kernel_statistics(
                    np,
                    command=command,
                    linear_velocity_body=lin_vel,
                    kernel=turn_kernel,
                    min_command=reward_cfg.turn_in_place_min_command,
                    max_command=reward_cfg.turn_in_place_max_command,
                )
        self._last_cycle_mean_sums = None
        cycle_velocity_tracker = getattr(self, "_cycle_velocity_tracker", None)
        if (
            "track_velocity_cycle_mean" in self._reward_term_names
            and cycle_velocity_tracker is not None
        ):
            cyc_index = self._reward_term_names.index("track_velocity_cycle_mean")
            if self._advance_task_time:
                is_heading_env = np.asarray(
                    getattr(state, "command_is_heading_env", np.zeros(self.num_envs, dtype=bool)),
                    dtype=bool,
                )
                cyc_kernel, cyc_stats = cycle_velocity_tracker.step(
                    command,
                    lin_vel,
                    ang_vel,
                    step_dt=step_dt,
                    clock_frequency=gait_clock.frequency if gait_clock is not None else None,
                    default_period_s=reward_cfg.cycle_mean_default_period_s,
                    min_steps=reward_cfg.cycle_mean_min_steps,
                    max_steps=reward_cfg.cycle_mean_max_steps,
                    lin_std=reward_cfg.cycle_mean_lin_vel_std,
                    yaw_std=reward_cfg.cycle_mean_ang_vel_std,
                    min_command=reward_cfg.cycle_mean_min_command,
                    max_command=reward_cfg.cycle_mean_max_command,
                    max_vx=reward_cfg.cycle_mean_max_vx,
                    combine=reward_cfg.cycle_mean_combine,
                    stepping_gate=stepping_gate,
                    reset_on_command_change=(self.cfg_obj.command.source == "external"),
                    is_heading_env=is_heading_env,
                    collect_stats=bool(getattr(self, "collect_training_stats", False)),
                )
            else:
                cyc_kernel = np.zeros((self.num_envs,), dtype=np.float32)
                cyc_stats = None
            self._set_reward_term(
                terms,
                "track_velocity_cycle_mean",
                weights[cyc_index] * cyc_kernel,
            )
            self._last_cycle_mean_sums = cyc_stats
        self._last_low_speed_straight = None
        self._last_low_speed_straight_signed = None
        if getattr(self, "collect_training_stats", False):
            from .ops.training_log import (
                low_speed_straight_signed_statistics,
                low_speed_straight_statistics,
            )
            self._last_low_speed_straight = low_speed_straight_statistics(np, command=command)
            self._last_low_speed_straight_signed = low_speed_straight_signed_statistics(np, command=command)
        # Match mjlab's reward manager: sanitize each weighted, dt-scaled term
        # before summation, while keeping the exposed term buffer as a rate.
        terms *= step_dt
        np.nan_to_num(terms, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.copyto(state.reward, np.sum(terms, axis=1))
        terms /= step_dt

        terminated = locomotion_failure_mask(np.asarray(state.projected_gravity)[:, 2],
            np.asarray(state.height_scan)[:, self._height_scan_dim // 2],
            np.asarray(state.illegal_contact_count), np.asarray(state.trunk_head_collision_count),
            fall_angle=self.cfg_obj.fall_angle, min_clearance=self.cfg_obj.min_base_clearance,
            terminate_on_trunk=self.cfg_obj.illegal_contact.terminate_on_trunk_contact)
        np.copyto(state.terminated, terminated.astype(np.uint8))
        np.copyto(state.velocity_error, np.linalg.norm(command[:, :2] - lin_vel[:, :2], axis=1).astype(np.float32))
        np.copyto(state.foot_slip, (foot_slip * active).astype(np.float32))
        np.copyto(state.base_clearance, np.asarray(state.base_height, dtype=np.float32))
        np.copyto(state.terrain_normal_error, upright_error.astype(np.float32))

        actor_obs, critic_obs = self._build_generic_velocity_observations(state)
        self._copy_obs(state, actor_obs, critic_obs)

    def _terrain_up_body_from_scan(self, state: Any) -> np.ndarray:
        points = np.asarray(getattr(state, "height_scan_point", np.empty((self.num_envs, 0, 3))), dtype=np.float32)
        hits = np.asarray(getattr(state, "height_scan_hit", np.empty((self.num_envs, 0))), dtype=bool)
        terrain_up_w = np.broadcast_to(
            np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
            (self.num_envs, 3),
        ).copy()
        if points.ndim == 3 and points.shape[0] == self.num_envs and points.shape[2] == 3 and points.shape[1] > 0:
            if points.shape[1] > 32:
                sample_ids = np.linspace(0, points.shape[1] - 1, 32).astype(np.int64)
                points = points[:, sample_ids]
                hits = hits[:, sample_ids] if hits.shape[0:2] == (self.num_envs, self._height_scan_dim) else hits
            valid = hits if hits.shape == points.shape[:2] else np.ones(points.shape[:2], dtype=bool)
            valid &= np.all(np.isfinite(points), axis=2)
            counts = np.sum(valid, axis=1)
            weights = valid.astype(np.float64)[:, :, None]
            points64 = points.astype(np.float64, copy=False)
            centroids = np.sum(points64 * weights, axis=1) / np.maximum(counts[:, None], 1)
            centered = (points64 - centroids[:, None, :]) * weights
            covariance = np.einsum("bni,bnj->bij", centered, centered)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            normals = eigenvectors[:, :, 0]
            lengths = np.linalg.norm(normals, axis=1, keepdims=True)
            normals /= np.maximum(lengths, 1.0e-8)
            normals = np.where(normals[:, 2:3] < 0.0, -normals, normals)
            eps = np.finfo(eigenvalues.dtype).eps
            plane_like = eigenvalues[:, 0] / np.maximum(eigenvalues[:, 1], eps) < 0.1
            has_spread = eigenvalues[:, 1] > np.maximum(eigenvalues[:, 2], eps) * 1.0e-6
            reliable = (counts >= 3) & plane_like & has_spread & np.all(np.isfinite(normals), axis=1)
            terrain_up_w[reliable] = normals[reliable].astype(np.float32)
        return _quat_rotate_inv_batch(terrain_up_w.astype(np.float32, copy=False), np.asarray(state.base_quaternion, dtype=np.float32))

    def _posture_std(self, command_speed: np.ndarray) -> np.ndarray:
        state = self.backend.state
        standing = np.asarray(state.pose_std_standing, dtype=np.float32).reshape(1, -1)
        walking = np.asarray(state.pose_std_walking, dtype=np.float32).reshape(1, -1)
        running = np.asarray(state.pose_std_running, dtype=np.float32).reshape(1, -1)
        reward_cfg = self.cfg_obj.rewards
        walk = float(reward_cfg.pose_walking_threshold)
        run = float(reward_cfg.pose_running_threshold)
        speed = np.asarray(command_speed, dtype=np.float32).reshape(-1, 1)
        return np.where(speed < walk, standing, np.where(speed < run, walking, running)).astype(np.float32, copy=False)

    def _soft_joint_limit_penalty(self, state: Any, factor: float) -> np.ndarray:
        joint_pos = np.asarray(state.joint_position, dtype=np.float32)
        lower = np.asarray(state.joint_lower_limit, dtype=np.float32).reshape(1, -1)
        upper = np.asarray(state.joint_upper_limit, dtype=np.float32).reshape(1, -1)
        finite = np.isfinite(lower) & np.isfinite(upper) & (upper > lower)
        mid = 0.5 * (lower + upper)
        half = 0.5 * (upper - lower) * float(np.clip(factor, 0.0, 1.0))
        soft_lower = mid - half
        soft_upper = mid + half
        below = np.clip(soft_lower - joint_pos, 0.0, None)
        above = np.clip(joint_pos - soft_upper, 0.0, None)
        return np.sum(np.where(finite, below + above, 0.0), axis=1).astype(np.float32, copy=False)

    def _copy_obs(self, state: Any, actor_obs: np.ndarray, critic_obs: np.ndarray) -> None:
        if actor_obs.shape != state.actor_obs.shape:
            raise RuntimeError(f"locomotion numpy task built actor obs shape {actor_obs.shape}, expected {state.actor_obs.shape}")
        if critic_obs.shape != state.critic_obs.shape:
            raise RuntimeError(f"locomotion numpy task built critic obs shape {critic_obs.shape}, expected {state.critic_obs.shape}")
        np.copyto(state.actor_obs, actor_obs)
        np.copyto(state.critic_obs, critic_obs)

    def _zero_reward_terms(self, state: Any) -> np.ndarray:
        terms = np.asarray(state.reward_terms, dtype=np.float32)
        terms.fill(0.0)
        return terms

    def _set_reward_term(self, terms: np.ndarray, name: str, values: np.ndarray) -> None:
        try:
            index = self._reward_term_names.index(name)
        except ValueError:
            return
        terms[:, index] = np.asarray(values, dtype=np.float32).reshape(self.num_envs)

    def _apply_pushes(self) -> None:
        if not self.cfg_obj.push_enabled:
            return
        push_mode = str(getattr(self.cfg_obj, "push_mode", "force"))
        interval = max(1, int(self.cfg_obj.push_interval_steps))
        if getattr(self.cfg_obj, "push_interval_mode", "per_env_random") == "global":
            if self.step_counter % interval != 0:
                return
            env_ids = np.arange(self.num_envs, dtype=np.int64)
            if push_mode == "velocity":
                lin_vel, ang_vel = self._sample_pushed_base_velocities(env_ids)
                self.backend.set_base_velocities(env_ids.tolist(), lin_vel, ang_vel, refresh=False)
            else:
                push_force = self._sample_range_matrix(self.cfg_obj.push_force_ranges, ("x", "y", "z"), env_ids.size)
                self.backend.set_push_forces(env_ids.tolist(), push_force)
            self._push_count[env_ids] += 1
            return
        self._push_step_left -= 1
        env_ids = np.flatnonzero(self._push_step_left <= 0).astype(np.int64, copy=False)
        if env_ids.size == 0:
            return
        if push_mode == "velocity":
            lin_vel, ang_vel = self._sample_pushed_base_velocities(env_ids)
            self.backend.set_base_velocities(env_ids.tolist(), lin_vel, ang_vel, refresh=False)
        else:
            push_force = self._sample_range_matrix(self.cfg_obj.push_force_ranges, ("x", "y", "z"), env_ids.size)
            self.backend.set_push_forces(env_ids.tolist(), push_force)
        self._push_count[env_ids] += 1
        self._reset_push_timers(env_ids)

    def _sample_pushed_base_velocities(self, env_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        state = self.backend.state
        linear_velocity = np.asarray(state.base_linear_velocity[rows], dtype=np.float32).copy()
        angular_velocity = np.asarray(state.base_angular_velocity[rows], dtype=np.float32).copy()
        linear_velocity += self._sample_range_matrix(
            self.cfg_obj.push_velocity_ranges,
            ("x", "y", "z"),
            rows.size,
        )
        angular_velocity += self._sample_range_matrix(
            self.cfg_obj.push_velocity_ranges,
            ("roll", "pitch", "yaw"),
            rows.size,
        )
        return linear_velocity, angular_velocity

    def _reset_env(self, env_id: int, *, reason: int) -> None:
        self._reset_envs(np.asarray([env_id], dtype=np.int64), np.asarray([reason], dtype=np.int64))

    def _reset_envs(self, env_ids: np.ndarray, reasons: np.ndarray) -> None:
        env_ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        reasons = np.asarray(reasons, dtype=np.int64).reshape(-1)
        if env_ids.size == 0:
            return
        if reasons.size != env_ids.size:
            raise ValueError("reset reasons must have the same length as env_ids")

        self._apply_command_curriculum()

        if not self.cfg_obj.terrain_curriculum and not self._fixed_terrain_assignments:
            rows, cols = self._spawn_grid_shape
            if rows > 0 and cols > 0:
                self._spawn_env_levels[env_ids] = self._rng.integers(
                    0, rows, size=env_ids.size
                ).astype(np.int64)
                self._spawn_type_cols[env_ids] = self._rng.integers(
                    0, cols, size=env_ids.size
                ).astype(np.int64)

        reset_count = int(env_ids.size)
        base_positions = np.zeros((reset_count, 3), dtype=np.float32)
        base_orientations = np.zeros((reset_count, 4), dtype=np.float32)
        base_linear_velocities = np.zeros((reset_count, 3), dtype=np.float32)
        base_angular_velocities = np.zeros((reset_count, 3), dtype=np.float32)
        joint_positions = np.zeros((reset_count, self.num_actions), dtype=np.float32)
        joint_velocities = np.zeros((reset_count, self.num_actions), dtype=np.float32)
        joint_targets = np.zeros((reset_count, self.num_actions), dtype=np.float32)

        for row, env_id_value in enumerate(env_ids):
            env_id = int(env_id_value)
            spawn_index = self._sample_spawn_index(env_id)
            spawn = self._spawn_origins[spawn_index].copy()
            terrain_origin = spawn.copy()
            spawn[:2] += self._rng.uniform(-self.cfg_obj.spawn_jitter, self.cfg_obj.spawn_jitter, 2)
            spawn[:2] += np.asarray(self.cfg_obj.spawn_offset_xy)
            if any(self.cfg_obj.spawn_offset_xy):
                spawn[2] = self.backend.terrain_heights(spawn[None, :])[0]
                if not np.isfinite(spawn[2]):
                    raise RuntimeError("evaluation spawn is outside terrain collision geometry")
            z_lo, z_hi = self.cfg_obj.reset_z_range
            base_z = float(spawn[2]) + self.cfg_obj.base_clearance + float(self._rng.uniform(z_lo, z_hi))
            reset_lin_vel = np.zeros(3, dtype=np.float32)
            reset_ang_vel = np.zeros(3, dtype=np.float32)
            orientation = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            if self.cfg_obj.randomize_reset_yaw:
                yaw = float(self._rng.uniform(-3.14, 3.14))
                orientation = quaternion_from_yaw(yaw)
            base_positions[row] = np.asarray([float(spawn[0]), float(spawn[1]), float(base_z)], dtype=np.float32)
            base_orientations[row] = orientation
            base_linear_velocities[row] = reset_lin_vel
            base_angular_velocities[row] = reset_ang_vel
            joint_positions[row] = self.default_joint_pos
            joint_velocities[row] = 0.0

            self._spawn_indices[env_id] = spawn_index
            self._terrain_levels[env_id] = float(self._spawn_levels[spawn_index])
            self._episode_start_xy[env_id] = spawn[:2]
            self._commanded_displacement[env_id] = 0.
            self._episode_length_np[env_id] = 0
            self._episode_returns[env_id] = 0.0
            self._previous_actions[env_id] = 0.0
            self._last_actions[env_id] = 0.0
            self._reset_push_timer(env_id)
            self._reset_reasons[env_id] = int(reasons[row])

        if self._gait_clock is not None:
            self._gait_clock.reset(env_ids)
        if self._turn_in_place_anchor is not None:
            self._turn_in_place_anchor.reset(env_ids)
        if self._straight_heading_anchor is not None:
            self._straight_heading_anchor.reset(env_ids)
            self._straight_heading_anchor.seed_heading(
                heading_from_quat_numpy(base_orientations),
                env_ids,
            )
        if self._cycle_velocity_tracker is not None:
            self._cycle_velocity_tracker.reset(env_ids)
        if any(self.cfg_obj.spawn_offset_xy):
            if not hasattr(self, "_spawn_placement"):
                from gobot.sim.providers import CompiledSceneArtifact
                from gobot.sim.providers.mujoco_spawn import MuJoCoSpawnPlacement
                if not hasattr(self, "compiled_artifact"):
                    self.compiled_artifact = CompiledSceneArtifact.from_mapping(
                        self.context.compile_scene_artifact(gobot.PhysicsBackendType.MuJoCoCpu))
                self._spawn_placement = MuJoCoSpawnPlacement(self.compiled_artifact,
                    robot_name=self.cfg_obj.robot_name, base_link=self.cfg_obj.base_link,
                    joint_names=self.joint_names)
            base_positions = self._spawn_placement.positions(
                base_positions, base_orientations, joint_positions)

        self.backend.reset_robot_states(
            env_ids.tolist(),
            base_positions=base_positions,
            base_orientations=base_orientations,
            base_linear_velocities=base_linear_velocities,
            base_angular_velocities=base_angular_velocities,
            joint_positions=joint_positions,
            joint_velocities=joint_velocities,
            joint_position_targets=joint_targets,
        )
        state = self.backend.state
        rows = env_ids.astype(np.int64, copy=False)
        state.encoder_bias[rows] = self._encoder_bias[rows]
        state.previous_action[rows] = 0.0
        state.last_action[rows] = 0.0
        state.action[rows] = 0.0
        if hasattr(self.backend, "clear_reset_contacts"):
            self.backend.clear_reset_contacts(env_ids.tolist())
        self.backend.reset_commands(env_ids.tolist())

    def _apply_startup_domain_randomization(self) -> None:
        env_ids = np.arange(self.num_envs, dtype=np.int64)
        dr = self.cfg_obj.domain_randomization
        count = self.num_envs
        base_mass_delta = np.zeros((count,), dtype=np.float32)
        base_com_offset = np.zeros((count, 3), dtype=np.float32)
        base_joint_kp = self._joint_gain_array(self.cfg_obj.kp)
        base_joint_kd = self._joint_gain_array(self.cfg_obj.kd)
        joint_kp = np.broadcast_to(base_joint_kp.reshape(1, -1), (count, self.num_actions)).astype(np.float32, copy=True)
        joint_kd = np.broadcast_to(base_joint_kd.reshape(1, -1), (count, self.num_actions)).astype(np.float32, copy=True)
        foot_friction = None
        if dr.enabled:
            for event in dr.startup_order:
                if event == "foot_friction":
                    if dr.randomize_foot_friction:
                        foot_friction = np.zeros((count, 3), dtype=np.float32)
                        lo, hi = dr.foot_friction_slide_range
                        foot_friction[:, 0] = self._rng.uniform(lo, hi, count).astype(np.float32)
                        foot_friction[:, 1] = self._sample_log_uniform(dr.foot_friction_spin_range, count)
                        foot_friction[:, 2] = self._sample_log_uniform(dr.foot_friction_roll_range, count)
                elif event == "encoder_bias":
                    lo, hi = dr.encoder_bias_range
                    self._encoder_bias[:] = self._rng.uniform(lo, hi, (count, self.num_actions)).astype(np.float32)
                elif event == "body_com":
                    if dr.random_com:
                        lo, hi = dr.com_offset_x
                        base_com_offset[:, 0] = self._rng.uniform(lo, hi, count).astype(np.float32)
                        if dr.com_offset_y is not None:
                            lo, hi = dr.com_offset_y
                            base_com_offset[:, 1] = self._rng.uniform(lo, hi, count).astype(np.float32)
                        if dr.com_offset_z is not None:
                            lo, hi = dr.com_offset_z
                            base_com_offset[:, 2] = self._rng.uniform(lo, hi, count).astype(np.float32)
            if dr.randomize_base_mass:
                lo, hi = dr.added_mass_range
                base_mass_delta[:] = self._rng.uniform(lo, hi, count).astype(np.float32)
            if dr.randomize_kp:
                lo, hi = dr.kp_multiplier_range
                joint_kp[:] = base_joint_kp.reshape(1, -1) * self._rng.uniform(lo, hi, (count, 1)).astype(np.float32)
            if dr.randomize_kd:
                lo, hi = dr.kd_multiplier_range
                joint_kd[:] = base_joint_kd.reshape(1, -1) * self._rng.uniform(lo, hi, (count, 1)).astype(np.float32)
        else:
            self._encoder_bias.fill(0.0)
        if not hasattr(self.backend, "reset_domain_randomization"):
            return
        self.backend.reset_domain_randomization(
            env_ids.tolist(),
            base_mass_delta=base_mass_delta,
            base_com_offset=base_com_offset,
            joint_kp=joint_kp,
            joint_kd=joint_kd,
            foot_friction=foot_friction,
        )

    def _sample_log_uniform(self, value_range: tuple[float, float], count: int) -> np.ndarray:
        lo, hi = float(value_range[0]), float(value_range[1])
        if lo == hi:
            return np.full(int(count), lo, dtype=np.float32)
        if lo <= 0.0 or hi <= 0.0:
            return self._rng.uniform(lo, hi, int(count)).astype(np.float32)
        log_values = self._rng.uniform(math.log(lo), math.log(hi), int(count)).astype(np.float32)
        return np.exp(log_values).astype(np.float32)

    def _sample_range_vec(self, ranges: Mapping[str, tuple[float, float]], names: Sequence[str]) -> np.ndarray:
        values = []
        for name in names:
            lo, hi = ranges.get(name, (0.0, 0.0))
            values.append(float(self._rng.uniform(lo, hi)))
        return np.asarray(values, dtype=np.float32)

    def _sample_range_matrix(
        self,
        ranges: Mapping[str, tuple[float, float]],
        names: Sequence[str],
        count: int,
    ) -> np.ndarray:
        values = np.zeros((int(count), len(names)), dtype=np.float32)
        for column, name in enumerate(names):
            lo, hi = ranges.get(name, (0.0, 0.0))
            values[:, column] = self._rng.uniform(lo, hi, int(count)).astype(np.float32)
        return values

    def _reset_push_timer(self, env_id: int) -> None:
        if not self.cfg_obj.push_enabled:
            self._push_time_left[env_id] = math.inf
            self._push_step_left[env_id] = np.iinfo(np.int64).max
            return
        if getattr(self.cfg_obj, "push_interval_mode", "per_env_random") == "global":
            self._push_time_left[env_id] = math.inf
            self._push_step_left[env_id] = np.iinfo(np.int64).max
            return
        if str(getattr(self.cfg_obj, "push_mode", "force")) == "velocity":
            lo, hi = self.cfg_obj.push_interval_range_s
            interval_s = float(self._rng.uniform(float(lo), float(hi)))
            self._push_step_left[env_id] = max(1, int(math.ceil(interval_s / max(self.step_dt, 1.0e-9))))
            self._push_time_left[env_id] = float(self._push_step_left[env_id]) * self.step_dt
            return
        interval = max(1, int(self.cfg_obj.push_interval_steps))
        self._push_step_left[env_id] = int(self._rng.integers(1, interval + 1))
        self._push_time_left[env_id] = float(self._push_step_left[env_id]) * self.step_dt

    def _reset_push_timers(self, env_ids: np.ndarray) -> None:
        for env_id in np.asarray(env_ids, dtype=np.int64).reshape(-1):
            self._reset_push_timer(int(env_id))

    def _update_terrain_curriculum_limit_from_position(
        self,
        env_id: int,
        base_position: np.ndarray,
    ) -> None:
        if self._fixed_terrain_assignments:
            return
        if not self.cfg_obj.terrain_curriculum:
            self._terrain_curriculum_limits[env_id] = 1.0
            return
        base_pos = np.asarray(base_position, dtype=np.float32).reshape(3)
        distance = float(np.linalg.norm(base_pos[:2] - self._episode_start_xy[env_id]))
        rows, _ = self._spawn_grid_shape
        remaining = np.asarray(self.cfg_obj.episode_length_s - self._episode_length_np[env_id] * self.step_dt)
        move_up, move_down = displacement_masks(np.asarray(distance), self._commanded_displacement[env_id],
            self.command_b[env_id], remaining, self._terrain_grid.patch_size(require_finite=True)[0])
        self._spawn_env_levels[env_id] = next_terrain_level_scalar(
            int(self._spawn_env_levels[env_id]),
            bool(move_up),
            bool(move_down),
            rows=rows,
            max_terrain_level=self.cfg_obj.max_terrain_level,
            common_step_counter=self.common_step_counter,
            sample_random_level=lambda: int(self._rng.integers(0, rows)),
        )
        self._terrain_curriculum_limits[env_id] = float(self._spawn_env_levels[env_id]) / max(float(rows - 1), 1.0)

__all__ = ["CpuVelocityEnv"]
