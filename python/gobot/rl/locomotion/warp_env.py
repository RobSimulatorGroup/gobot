"""GPU-native locomotion rough-terrain velocity environment using MuJoCo Warp."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import gobot
from gobot.rl import (
    ActionSpec,
    BatchEnvState,
    SpecField,
    TaskRuntimeMetadata,
)
from gobot.sim.providers import (
    CompiledSceneArtifact,
    MuJoCoWarpContactSensorSpec,
    MuJoCoWarpProvider,
    MuJoCoWarpRaycastSensorSpec,
)
from gobot.rl.locomotion import (
    observation_field_slices,
    velocity_actor_observation_schema,
    velocity_critic_observation_schema,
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
from .config import VELOCITY_REWARD_TERM_NAMES, VelocityTaskCfg
from .domain_randomization import apply_warp_startup_domain_randomization
from .gait_clock import BipedalGaitClock
from .terms import (
    CausalCycleVelocityTracker,
    StraightHeadingAnchorTracker,
    TurnInPlaceAnchorTracker,
    gait_contact_match_reward,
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
    next_terrain_levels_batch,
    running_terrain_allowed_mask,
)
from gobot.rl.common.rotations import (
    quat_from_yaw as _quat_from_yaw,
    quat_rotate as _quat_apply,
    quat_rotate_inverse as _quat_apply_inverse,
    wrap_to_pi as _wrap_to_pi,
)
from gobot.rl.common.scene_utils import find_node_by_name


_CONTACT_HISTORY_LENGTH = 4


def _bound_gait_score_torch(
    foot_contact: torch.Tensor,
    foot_velocity: torch.Tensor,
    foot_height: torch.Tensor,
    action: torch.Tensor,
    base_velocity_x: torch.Tensor,
    command_x: torch.Tensor,
    run_mask: torch.Tensor,
    *,
    foot_indices: torch.Tensor,
    joint_indices: torch.Tensor,
    motion_std: float,
    action_std: float,
    height_sync_std: float,
    height_separation_std: float,
    trot_penalty: float,
) -> torch.Tensor:
    gait_contact = foot_contact.to(dtype=torch.bool).index_select(1, foot_indices)
    gait_velocity = foot_velocity.index_select(1, foot_indices)
    sagittal = gait_velocity[:, :, (0, 2)]
    front_delta = sagittal[:, 0] - sagittal[:, 1]
    rear_delta = sagittal[:, 2] - sagittal[:, 3]
    motion_error = 0.5 * (
        front_delta.square().sum(dim=1) + rear_delta.square().sum(dim=1)
    )
    motion_sync = torch.exp(
        -motion_error / max(float(motion_std) ** 2, 1.0e-6)
    )
    paired_action = action.index_select(1, joint_indices.flatten()).view(
        action.shape[0], 4, 3
    )
    front_action_delta = paired_action[:, 0, 1:] - paired_action[:, 1, 1:]
    rear_action_delta = paired_action[:, 2, 1:] - paired_action[:, 3, 1:]
    action_error = 0.5 * (
        front_action_delta.square().mean(dim=1)
        + rear_action_delta.square().mean(dim=1)
    )
    action_sync = torch.exp(
        -action_error / max(float(action_std) ** 2, 1.0e-6)
    )
    height = foot_height.index_select(1, foot_indices)
    height_pair_error = 0.5 * (
        (height[:, 0] - height[:, 1]).square()
        + (height[:, 2] - height[:, 3]).square()
    )
    height_sync = torch.exp(
        -height_pair_error / max(float(height_sync_std) ** 2, 1.0e-6)
    )
    front_height = 0.5 * (height[:, 0] + height[:, 1])
    rear_height = 0.5 * (height[:, 2] + height[:, 3])
    height_separation = 1.0 - torch.exp(
        -(front_height - rear_height).square()
        / max(float(height_separation_std) ** 2, 1.0e-6)
    )
    height_gait = height_sync * height_separation
    contact_sync = 1.0 - 0.5 * (
        torch.logical_xor(gait_contact[:, 0], gait_contact[:, 1]).float()
        + torch.logical_xor(gait_contact[:, 2], gait_contact[:, 3]).float()
    )
    gait_contact_float = gait_contact.float()
    front_contact = 0.5 * (
        gait_contact_float[:, 0] + gait_contact_float[:, 1]
    )
    rear_contact = 0.5 * (
        gait_contact_float[:, 2] + gait_contact_float[:, 3]
    )
    support_separation = (front_contact - rear_contact).abs() * contact_sync
    trot_support = (
        (
            gait_contact[:, 0]
            & ~gait_contact[:, 1]
            & ~gait_contact[:, 2]
            & gait_contact[:, 3]
        )
        | (
            ~gait_contact[:, 0]
            & gait_contact[:, 1]
            & gait_contact[:, 2]
            & ~gait_contact[:, 3]
        )
    ).float()
    speed_progress = (base_velocity_x / command_x.clamp(min=0.1)).clamp(
        min=0.0, max=1.0
    )
    return speed_progress * run_mask.float() * (
        0.25 * action_sync
        + 0.15 * motion_sync
        + 0.15 * contact_sync
        + 0.15 * support_separation
        + 0.30 * height_gait
        - float(trot_penalty) * trot_support
    )


def _grid_offsets(
    size: tuple[float, float] = (1.6, 1.0),
    resolution: float = 0.1,
) -> tuple[tuple[float, float, float], ...]:
    x = np.arange(-size[0] / 2.0, size[0] / 2.0 + resolution * 0.5, resolution)
    y = np.arange(-size[1] / 2.0, size[1] / 2.0 + resolution * 0.5, resolution)
    grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
    return tuple(
        (float(px), float(py), 0.0)
        for px, py in zip(grid_x.reshape(-1), grid_y.reshape(-1), strict=True)
    )


def _foot_ring_offsets() -> tuple[tuple[float, float, float], ...]:
    offsets = [(0.0, 0.0, 0.0)]
    for index in range(4):
        angle = 2.0 * math.pi * index / 4.0
        offsets.append((0.04 * math.cos(angle), 0.04 * math.sin(angle), 0.0))
    return tuple(offsets)


def _profile_contact_specs(prefix, profile, illegal, shape_names):
    terrain = {"secondary_type": "body", "secondary_name": "world"}
    specs = [MuJoCoWarpContactSensorSpec(
        name="feet_ground_contact", primary_type="geom",
        primary_names=tuple(prefix + shape for foot in profile.feet for shape in foot.collision_shapes),
        fields=("found", "force"), reduce="netforce", **terrain),
        MuJoCoWarpContactSensorSpec(
            name="self_collision", primary_type="subtree", primary_names=(prefix + profile.base_link,),
            secondary_type="subtree", secondary_name=prefix + profile.base_link,
            fields=("found", "force"), reduce="none")]
    for name, patterns in (("thigh_ground_touch", illegal.thigh_shape_patterns),
                           ("shank_ground_touch", illegal.shank_shape_patterns),
                           ("trunk_ground_touch", illegal.trunk_head_shape_patterns)):
        matches = tuple(prefix + shape for shape in shape_names if any(re.fullmatch(pattern, shape) for pattern in patterns))
        if patterns and not matches:
            raise ValueError(f"contact group {name!r} matched no collision shapes")
        if matches:
            specs.append(MuJoCoWarpContactSensorSpec(name=name, primary_type="geom", primary_names=matches,
                         fields=("found", "force"), reduce="none", **terrain))
    return tuple(specs)


def _authored_raycast_specs(prefix, profile, terrain_geom_groups, robot, scan_name):
    """Translate authored Gobot sensor frames once, below the task interface."""
    if not terrain_geom_groups:
        raise ValueError("compiled scene has no terrain geometry groups")

    def scanner(name):
        node = find_node_by_name(robot, name)
        if node is None:
            raise ValueError(f"authored sensor {name!r} is missing")
        if node.ray_alignment != gobot.RayAlignmentMode.Yaw or not np.allclose(node.ray_direction, (0., 0., -1.)):
            raise ValueError("velocity height observations require yaw-aligned downward scans")
        if node.pattern_mode == gobot.RayPatternMode.Grid:
            offsets = _grid_offsets(tuple(node.grid_size), float(node.grid_resolution))
        else:
            offsets = tuple(tuple(float(x) for x in value) for value in node.sample_offsets)
        if not offsets:
            raise ValueError(f"authored sensor {name!r} has no rays")
        return node, offsets

    scan, offsets = scanner(scan_name)
    if scan.parent.name != profile.base_link or not np.allclose(scan.position, 0.) or not np.allclose(scan.rotation_degrees, 0.):
        raise ValueError("velocity terrain scanner must use the unshifted base-link frame")
    feet = []
    for foot in profile.feet:
        height, samples = scanner(foot.height_sensor)
        contact = find_node_by_name(robot, foot.contact_sensor)
        if contact is None or height.parent.name != foot.link or contact.parent.name != foot.link:
            raise ValueError(f"foot {foot.name!r} sensors must belong to its configured link")
        if not np.allclose(height.position, contact.position) or not np.allclose(height.rotation_degrees, contact.rotation_degrees):
            raise ValueError(f"foot {foot.name!r} height and contact sensors must share a reference frame")
        feet.append((samples, float(height.max_distance)))
    if any(value != feet[0] for value in feet[1:]):
        raise ValueError("batched foot scanners must share their sampling pattern and range")
    return (
        MuJoCoWarpRaycastSensorSpec(name="terrain_scan", frame_type="body",
            frame_names=(prefix + profile.base_link,), local_offsets=offsets,
            alignment="yaw", max_distance=float(scan.max_distance), include_geom_groups=tuple(terrain_geom_groups)),
        MuJoCoWarpRaycastSensorSpec(name="foot_height_scan", frame_type="site",
            frame_names=tuple(prefix + f"{foot.link}_{foot.contact_sensor}_site" for foot in profile.feet), local_offsets=feet[0][0],
            alignment="yaw", max_distance=feet[0][1], include_geom_groups=tuple(terrain_geom_groups)),
    )


def _collision_names(root):
    result = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type_name == "CollisionShape3D":
            result.append(node.name)
        stack.extend(node.children)
    return result


class WarpVelocityEnv:
    """MJLab-aligned locomotion task with simulation and task tensors on CUDA."""

    is_vector_env = True
    accepts_device_actions = True

    def __init__(
        self,
        cfg: VelocityTaskCfg,
        *,
        num_envs: int = 256,
        device: str = "cuda:0",
        seed: int = 42,
        max_episode_length: int | None = None,
        profile_step: bool = False,
        collect_step_extras: bool = True,
        collect_training_stats: bool = False,
        context: gobot.AppContext | None = None,
        capture_graphs: bool = True,
        reuse_scene: bool = False,
        reset_on_create: bool = True,
    ) -> None:
        self._owns_scene = not reuse_scene
        self._reference_initializer = None
        self._fixed_terrain_assignments = False
        self.cfg_obj = cfg
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.device = str(device)
        self._torch_device = torch.device(self.device)
        if self._torch_device.type != "cuda":
            raise ValueError("WarpVelocityEnv requires a CUDA device; select mujoco-cpu for CPU training")
        if not torch.cuda.is_available():
            raise RuntimeError("MuJoCo Warp backend requested but Torch cannot access CUDA")

        self.seed = int(seed)
        # mjlab shares the device RNG between environment events and PPO.
        # Keep a reference to Torch's generator, rather than a second stream.
        torch.cuda.init()
        device_index = self._torch_device.index
        self._generator = torch.cuda.default_generators[
            torch.cuda.current_device() if device_index is None else device_index
        ]
        self.reset_seed(self.seed)
        self.profile_step = bool(profile_step)
        self.collect_step_extras = bool(collect_step_extras)
        self.collect_training_stats = bool(collect_training_stats)
        self.rsl_rl_include_reward_terms = self.collect_step_extras
        self.physics_dt = float(self.cfg_obj.physics_dt)
        self.decimation = int(self.cfg_obj.decimation)
        self.step_dt = self.physics_dt * self.decimation
        self.max_episode_length = int(
            max_episode_length
            or math.ceil(float(self.cfg_obj.episode_length_s) / self.step_dt)
        )
        self.joint_names = tuple(self.cfg_obj.joint_names)
        self.num_actions = len(self.joint_names)
        self.default_joint_pos = np.asarray(self.cfg_obj.default_joint_pos, dtype=np.float32)
        self.action_scale = self._resolve_action_scale(self.cfg_obj.action_scale)
        self._default_joint_pos = torch.as_tensor(
            self.default_joint_pos, dtype=torch.float32, device=self._torch_device
        )
        self._action_scale = torch.as_tensor(
            self.action_scale, dtype=torch.float32, device=self._torch_device
        )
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
        self._training_low_speed_sums: torch.Tensor | None = None
        self._training_low_speed_max: torch.Tensor | None = None
        self._training_stepping_gate_sums: torch.Tensor | None = None
        self._training_low_speed_straight: torch.Tensor | None = None
        self._training_low_speed_straight_signed: torch.Tensor | None = None
        self._training_pure_turn_tracking: torch.Tensor | None = None
        self._training_turn_anchor_sums: torch.Tensor | None = None
        self._training_heading_anchor_sums: torch.Tensor | None = None
        self._training_turn_in_place_sums: torch.Tensor | None = None
        self._training_cycle_mean_sums: torch.Tensor | None = None
        self._training_run_launch_clock_sums: torch.Tensor | None = None
        self._turn_in_place_anchor: TurnInPlaceAnchorTracker | None = (
            TurnInPlaceAnchorTracker(self.num_envs, backend="torch", device=self._torch_device)
            if float(self.cfg_obj.rewards.turn_in_place_anchor) != 0.0
            else None
        )
        self._straight_heading_anchor: StraightHeadingAnchorTracker | None = (
            StraightHeadingAnchorTracker(self.num_envs, backend="torch", device=self._torch_device)
            if float(self.cfg_obj.rewards.straight_heading_anchor) != 0.0
            else None
        )
        self._cycle_velocity_tracker: CausalCycleVelocityTracker | None = (
            CausalCycleVelocityTracker(
                self.num_envs,
                capacity=self.cfg_obj.rewards.cycle_mean_max_steps,
                backend="torch",
                device=self._torch_device,
            )
            if float(self.cfg_obj.rewards.track_velocity_cycle_mean) != 0.0
            else None
        )
        self._gait_clock: BipedalGaitClock | None = (
            BipedalGaitClock(
                self.cfg_obj.gait_clock,
                num_envs=self.num_envs,
                step_dt=self.step_dt,
                device=self._torch_device,
                seed=self.seed,
            )
            if self.cfg_obj.gait_clock.enabled
            else None
        )
        self._gait_clock_pre_step_snapshot: dict[str, Any] | None = None
        self._gait_clock_saved_dt = torch.zeros(self.num_envs, dtype=torch.float32, device=self._torch_device)
        self._gait_clock_saved_feet_down = torch.ones(self.num_envs, dtype=torch.bool, device=self._torch_device)
        self._foot_count = len(self.cfg_obj.foot_names)
        self._gait_foot_indices = torch.tensor(
            self.cfg_obj.gait_foot_indices,
            dtype=torch.long,
            device=self._torch_device,
        )
        self._gait_joint_indices = torch.tensor(
            self.cfg_obj.gait_joint_indices,
            dtype=torch.long,
            device=self._torch_device,
        )

        self.project_path = Path(self.cfg_obj.project_path).resolve()
        self.context, self.robot, terrain = prepare_velocity_scene(self.cfg_obj, context=context, load_scene=not reuse_scene)
        self._terrain_config = terrain_generator_config(terrain)
        self._spawn_origins_np = terrain_spawn_origins(terrain)
        self._terrain_grid = TerrainGridSpec.from_terrain_data(
            self._terrain_config,
            self._spawn_origins_np,
        )
        self._spawn_origins = torch.as_tensor(
            self._spawn_origins_np, dtype=torch.float32, device=self._torch_device
        )
        self._spawn_rows, self._spawn_cols = self._terrain_grid.rows, self._terrain_grid.cols
        artifact_mapping = self.context.compile_scene_artifact(gobot.PhysicsBackendType.MuJoCoCpu)
        artifact = CompiledSceneArtifact.from_mapping(artifact_mapping)
        prefix = artifact.robot_prefix(self.cfg_obj.robot_name)
        self.compiled_artifact = artifact

        raycast_specs = _authored_raycast_specs(prefix, self.cfg_obj.robot, artifact.terrain_geom_groups,
            self.robot, self.cfg_obj.observations.height_scan_sensor)
        self._height_scan_dim = len(raycast_specs[0].local_offsets)
        self._scan_max_distance = raycast_specs[0].max_distance
        self.provider = MuJoCoWarpProvider(
            artifact,
            num_envs=self.num_envs,
            device=self.device,
            nconmax=self.cfg_obj.nconmax,
            njmax=self.cfg_obj.njmax,
            contact_sensor_maxmatch=500,
            ls_parallel=True,
            capture_graphs=bool(capture_graphs),
            overflow_check_interval=0,  # Match mjlab: Warp reports capacity warnings.
            contact_sensors=_profile_contact_specs(prefix, self.cfg_obj.robot, self.cfg_obj.illegal_contact, _collision_names(self.robot)),
            raycast_sensors=raycast_specs,
        )
        self._arrays = self.provider.arrays
        self._state_link_ids = torch.tensor(self.provider.resolve_object_ids("body", tuple(prefix + name for name in cfg.state_link_names)), dtype=torch.long, device=self._torch_device) if cfg.state_link_names else None
        if self.cfg_obj.capture_transitions and self.cfg_obj.state_link_names:
            from .motion import MotionFeatureSpec
            self._motion_spec = MotionFeatureSpec(self.cfg_obj.joint_names, self.cfg_obj.state_link_names)
        else:
            self._motion_spec = None
        self._layout = self.provider.resolve_robot_layout(
            self.cfg_obj.robot_name,
            base_link=self.cfg_obj.base_link,
            joint_names=self.joint_names,
            sensor_names=(
                f"{self.cfg_obj.base_link}_{self.cfg_obj.robot.imu_sensor}_linear_velocity",
                f"{self.cfg_obj.base_link}_{self.cfg_obj.robot.imu_sensor}_angular_velocity",
                f"{self.cfg_obj.base_link}_{self.cfg_obj.robot.angular_momentum_sensor}_angular_momentum",
            ),
            site_names=tuple(
                f"{foot.link}_{foot.contact_sensor}_site" for foot in self.cfg_obj.robot.feet
            ),
            geom_names=tuple(shape for foot in self.cfg_obj.robot.feet for shape in foot.collision_shapes),
        )
        self._base_body_id = int(self._layout.base_body_id)
        self._torso_body_id = self.provider.resolve_object_ids("body", (prefix + self.cfg_obj.robot.torso_link,))[0]
        self._joint_qpos_ids = torch.tensor(
            self._layout.joint_qpos_addresses,
            dtype=torch.long,
            device=self._torch_device,
        )
        self._joint_dof_ids = torch.tensor(
            self._layout.joint_dof_addresses,
            dtype=torch.long,
            device=self._torch_device,
        )
        self._site_ids = torch.tensor(
            self._layout.site_ids, dtype=torch.long, device=self._torch_device
        )
        self._site_body_ids = torch.tensor(
            self._layout.site_body_ids, dtype=torch.long, device=self._torch_device
        )
        self._foot_geom_ids = torch.tensor(
            self._layout.geom_ids, dtype=torch.long, device=self._torch_device
        )
        self._sensor_slices = tuple(
            slice(address, address + dimension)
            for address, dimension in zip(
                self._layout.sensor_addresses,
                self._layout.sensor_dimensions,
                strict=True,
            )
        )

        obs_cfg = self.cfg_obj.observations
        actor_height_dim = self._height_scan_dim if obs_cfg.include_height_scan else 0
        critic_height_dim = (
            self._height_scan_dim if obs_cfg.resolved_critic_include_height_scan else 0
        )
        include_gait_clock = bool(self.cfg_obj.gait_clock.enabled)
        self.actor_obs_schema = velocity_actor_observation_schema(
            self.num_actions,
            actor_height_dim,
            include_base_lin_vel=obs_cfg.include_base_lin_vel,
            include_gait_clock=include_gait_clock,
        )
        self.critic_obs_schema = velocity_critic_observation_schema(
            self.num_actions,
            critic_height_dim,
            self._foot_count,
            include_gait_clock=include_gait_clock,
        )
        self._actor_obs_slices = observation_field_slices(self.actor_obs_schema)
        self._critic_obs_slices = observation_field_slices(self.critic_obs_schema)
        self.observation_spec = self.actor_obs_schema
        self.frame_observation_spec = self.actor_obs_schema
        self.critic_observation_spec = self.critic_obs_schema
        self.num_obs = self.actor_obs_schema.dim
        self.num_privileged_obs = self.critic_obs_schema.dim
        self.action_spec = self._make_action_spec()

        self._initialize_buffers()
        self._initialize_terrain_assignments()
        self._initialize_contacts()
        self._reset_push_timers(self._all_env_ids)
        self._apply_startup_domain_randomization()
        self.task_runtime_metadata = self._make_task_runtime_metadata()
        self.task_runtime_info = {
            "mode": "torch",
            "compiled": True,
            "installed": True,
            "backend": "mujoco_warp_cuda_graph",
            "array_count": len(self._arrays),
            "array_names": tuple(sorted(self._arrays)),
            "metadata": self.task_runtime_metadata.metadata(),
        }
        self.cfg = self._make_public_cfg()
        self.resolved_sim_workers = 0
        self.extras: dict[str, Any] = {}
        self._state = BatchEnvState(
            obs={"actor": self._actor_obs, "critic": self._critic_obs},
            reward=self._reward,
            terminated=self._terminated,
            truncated=self._truncated,
            info={"steps": self.episode_length_buf},
        )
        if reset_on_create:
            self.reset()

    @property
    def state(self) -> BatchEnvState:
        return self._state

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        return {"actor": self.num_obs, "critic": self.num_privileged_obs}

    @property
    def command_b(self) -> torch.Tensor:
        return self._command

    def _resolve_action_scale(self, value: float | Mapping[str, float]) -> np.ndarray:
        if isinstance(value, Mapping):
            result = np.zeros((self.num_actions,), dtype=np.float32)
            matched = np.zeros((self.num_actions,), dtype=bool)
            for pattern, scale in value.items():
                expression = re.compile(str(pattern))
                for index, name in enumerate(self.joint_names):
                    if expression.fullmatch(name):
                        result[index] = float(scale)
                        matched[index] = True
            if not bool(np.all(matched)):
                missing = [name for index, name in enumerate(self.joint_names) if not matched[index]]
                raise ValueError(f"locomotion action scale has no value for joints {missing}")
            return result
        return np.full((self.num_actions,), float(value), dtype=np.float32)

    def _make_action_spec(self) -> ActionSpec:
        clip = self.cfg_obj.action_clip
        lower = -math.inf if clip is None else -float(clip)
        upper = math.inf if clip is None else float(clip)
        return ActionSpec(
            version=f"{self.actor_obs_schema.version}_action_v1",
            fields=tuple(SpecField(name, 1) for name in self.joint_names),
            lower=lower,
            upper=upper,
        )

    def _make_task_runtime_metadata(self) -> TaskRuntimeMetadata:
        return TaskRuntimeMetadata(
            name=self.cfg_obj.name,
            version=self.cfg_obj.name,
            obs_groups_spec=self.obs_groups_spec,
            reward_names=self._reward_term_names,
            backend="mujoco_warp_cuda_graph",
            cache_info={
                "scene_source": "jscn",
                "scene_path": self.cfg_obj.scene_path,
                "native_contact_detail": "mujoco_contact_sensor_substep_history",
                "domain_randomization_backend": "per_world_warp_model_fields",
                "raycast_backend": "mujoco_warp_bvh",
            },
        )

    def _make_public_cfg(self) -> dict[str, Any]:
        return {
            "name": self.cfg_obj.name,
            "source": "gobot.rl.locomotion.warp_env",
            "task": self.cfg_obj.name,
            "backend": "mujoco-warp",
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
            "height_scan_dim": self._height_scan_dim,
            "decimation": self.decimation,
            "physics_dt": self.physics_dt,
            "step_dt": self.step_dt,
            "mujoco_solver_settings": dict(self.cfg_obj.mujoco_solver_settings),
            "action_clip": self.cfg_obj.action_clip,
            "domain_randomization": self.cfg_obj.domain_randomization.enabled,
            "push_enabled": self.cfg_obj.push_enabled,
            "terrain_curriculum": self.cfg_obj.terrain_curriculum,
            "training_profile": self.cfg_obj.training_profile,
            "run_environment_ratio": self.cfg_obj.command.rel_run_envs,
            "run_velocity_x": tuple(self.cfg_obj.command.run_velocity_x),
            "run_velocity_curriculum": tuple(
                (int(stage.step), stage.run_velocity_x)
                for stage in self.cfg_obj.run_command_curriculum
            ),
            "bound_gait_reward": self.cfg_obj.rewards.bound_gait,
            "run_progress_reward": self.cfg_obj.rewards.run_progress,
        }

    def _initialize_buffers(self) -> None:
        self._all_env_ids = torch.arange(
            self.num_envs, dtype=torch.long, device=self._torch_device
        )
        self._actuator_ids = torch.tensor(
            self._layout.actuator_ids, dtype=torch.long, device=self._torch_device
        )
        qpos0 = self.provider.model_constant("qpos0").to(dtype=torch.float32)
        self._reset_qpos = qpos0.view(1, -1).expand(self.num_envs, -1).clone()
        self._reset_qvel = torch.zeros_like(self._arrays["qvel"])
        self._reset_ctrl = torch.zeros_like(self._arrays["ctrl"])
        self._reset_mask = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self._torch_device
        )
        self._reset_qpos[:, self._joint_qpos_ids] = self._default_joint_pos
        self._reset_ctrl[:, self._actuator_ids] = self._default_joint_pos

        self._action = torch.zeros(
            (self.num_envs, self.num_actions), dtype=torch.float32, device=self._torch_device
        )
        self._previous_action = torch.zeros_like(self._action)
        self._previous_previous_action = torch.zeros_like(self._action)
        self._joint_targets = torch.zeros_like(self._action)
        self._encoder_bias = torch.zeros_like(self._action)

        self._command = torch.zeros(
            (self.num_envs, 3), dtype=torch.float32, device=self._torch_device
        )
        self._target_command = torch.zeros_like(self._command)
        self._command_world = torch.zeros_like(self._command)
        self._stop_time = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self._torch_device
        )
        self._pre_stop_command = torch.zeros_like(self._command)
        self._pre_stop_mode = torch.full(
            (self.num_envs,), 2, dtype=torch.long, device=self._torch_device
        )
        self._heading_target = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self._torch_device
        )
        self._command_time_left = torch.zeros_like(self._heading_target)
        self._is_heading_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self._torch_device
        )
        self._is_standing_env = torch.zeros_like(self._is_heading_env)
        self._is_world_env = torch.zeros_like(self._is_heading_env)
        self._is_forward_env = torch.zeros_like(self._is_heading_env)
        self._is_run_env = torch.zeros_like(self._is_heading_env)
        self._is_turn_in_place_env = torch.zeros_like(self._is_heading_env)
        self._command_mode = torch.full((self.num_envs,),6,dtype=torch.long,device=self._torch_device)
        self._command_counter = torch.zeros(
            self.num_envs, dtype=torch.long, device=self._torch_device
        )
        self._step_command_events = torch.zeros(
            3, dtype=torch.float32, device=self._torch_device
        )
        self._step_stand_exit_detail_events = torch.zeros(
            7, dtype=torch.float32, device=self._torch_device
        )
        self._training_command_metrics = None
        self._training_command_band_sums = None
        self._training_exact_low_speed = None
        self._current_command_stage = 0

        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self._torch_device
        )
        self._episode_returns = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self._torch_device
        )
        self._commanded_displacement = torch.zeros((self.num_envs, 2), device=self._torch_device)
        self._episode_start_xy = torch.zeros(
            (self.num_envs, 2), dtype=torch.float32, device=self._torch_device
        )
        self._reset_reasons = torch.zeros(
            self.num_envs, dtype=torch.long, device=self._torch_device
        )
        self.common_step_counter = 0
        self.profile_step_counter = 0
        self.step_counter = 0

        self._push_time_left = torch.zeros(self.num_envs, device=self._torch_device)
        self._push_count = torch.zeros(self.num_envs, dtype=torch.long, device=self._torch_device)

        self._terrain_scan_height = torch.zeros(
            (self.num_envs, self._height_scan_dim),
            dtype=torch.float32,
            device=self._torch_device,
        )
        self._foot_height = torch.zeros(
            (self.num_envs, self._foot_count),
            dtype=torch.float32,
            device=self._torch_device,
        )
        self._foot_peak_height = torch.zeros_like(self._foot_height)
        terrain_ray_count = self._height_scan_dim
        self._terrain_normal_indices = (
            torch.linspace(
                0,
                terrain_ray_count - 1,
                32,
                dtype=torch.float32,
                device=self._torch_device,
            ).long()
            if terrain_ray_count > 32
            else None
        )
        self._gravity_world = torch.zeros(
            (self.num_envs, 3), dtype=torch.float32, device=self._torch_device
        )
        self._gravity_world[:, 2] = -1.0
        self._forward_body = torch.zeros_like(self._gravity_world)
        self._forward_body[:, 0] = 1.0
        self._terrain_up_world = torch.zeros_like(self._gravity_world)
        self._terrain_up_world[:, 2] = 1.0

        self._actor_obs_buffers = tuple(
            torch.zeros(
                (self.num_envs, self.num_obs),
                dtype=torch.float32,
                device=self._torch_device,
            )
            for _ in range(3 if self.cfg_obj.capture_transitions else 2)
        )
        self._critic_obs_buffers = tuple(
            torch.zeros(
                (self.num_envs, self.num_privileged_obs),
                dtype=torch.float32,
                device=self._torch_device,
            )
            for _ in range(3 if self.cfg_obj.capture_transitions else 2)
        )
        self._observation_views = tuple(
            {"actor": actor, "critic": critic}
            for actor, critic in zip(
                self._actor_obs_buffers,
                self._critic_obs_buffers,
                strict=True,
            )
        )
        self._observation_buffer_index = 0
        self._actor_obs = self._actor_obs_buffers[self._observation_buffer_index]
        self._critic_obs = self._critic_obs_buffers[self._observation_buffer_index]
        self._reward_terms = torch.zeros(
            (self.num_envs, len(self._reward_term_names)),
            dtype=torch.float32,
            device=self._torch_device,
        )
        self._reward = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self._torch_device
        )
        self._terminated = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self._torch_device
        )
        self._truncated = torch.zeros_like(self._terminated)
        self._terrain_out = torch.zeros_like(self._terminated)
        self._last_step_profile_ms: dict[str, float] = {}

        reward_cfg = self.cfg_obj.rewards
        self._reward_weights = torch.tensor(
            [float(getattr(reward_cfg, name)) for name in self._reward_term_names],
            dtype=torch.float32,
            device=self._torch_device,
        )
        self._pose_std_standing = self._pose_std(reward_cfg.pose_std_standing)
        self._pose_std_walking = self._pose_std(reward_cfg.pose_std_walking)
        self._pose_std_running = self._pose_std(reward_cfg.pose_std_running)
        joint_range = self.provider.model_constant("jnt_range").to(dtype=torch.float32)
        joint_ids = torch.tensor(
            self._layout.joint_ids, dtype=torch.long, device=self._torch_device
        )
        self._joint_limits = joint_range.index_select(0, joint_ids)

    def _pose_std(self, mapping):
        return torch.as_tensor(posture_std(self.joint_names, mapping), device=self._torch_device)

    def _initialize_terrain_assignments(self) -> None:
        rows, cols = self._spawn_rows, self._spawn_cols
        if rows * cols != self._spawn_origins.shape[0]:
            rows, cols = int(self._spawn_origins.shape[0]), 1
            self._spawn_rows, self._spawn_cols = rows, cols
        if not self.cfg_obj.terrain_curriculum:
            self._terrain_levels = torch.randint(
                0,
                rows,
                (self.num_envs,),
                dtype=torch.long,
                device=self._torch_device,
                generator=self._generator,
            )
            self._terrain_types = torch.randint(
                0,
                cols,
                (self.num_envs,),
                dtype=torch.long,
                device=self._torch_device,
                generator=self._generator,
            )
            self._env_origins = self._terrain_origin_for(self._all_env_ids)
            return
        max_init = rows - 1
        if self.cfg_obj.max_init_terrain_level is not None:
            max_init = min(int(self.cfg_obj.max_init_terrain_level), max_init)
        self._terrain_levels = torch.randint(
            0,
            max_init + 1,
            (self.num_envs,),
            dtype=torch.long,
            device=self._torch_device,
            generator=self._generator,
        )
        types = self._terrain_grid.assign_curriculum_types(
            self.num_envs,
            fallback="floor",
            proportions=self.cfg_obj.terrain_type_proportions,
        )
        self._terrain_types = torch.as_tensor(
            types, dtype=torch.long, device=self._torch_device
        )
        self._env_origins = self._terrain_origin_for(self._all_env_ids)

    def _terrain_origin_for(self, env_ids: torch.Tensor) -> torch.Tensor:
        indices = self._terrain_levels[env_ids] * self._spawn_cols + self._terrain_types[env_ids]
        return self._spawn_origins.index_select(0, indices)

    def _initialize_contacts(self) -> None:
        self._raw_feet_contact = self.provider.contact_sensor("feet_ground_contact")
        self._foot_shape_index = torch.tensor([i for i, foot in enumerate(self.cfg_obj.robot.feet)
            for _ in foot.collision_shapes], dtype=torch.long, device=self._torch_device)
        self._feet_contact = {
            "found": torch.zeros((self.num_envs, self._foot_count), device=self._torch_device),
            "force": torch.zeros((self.num_envs, self._foot_count, 3), device=self._torch_device),
        }
        self._singleton_feet = all(len(foot.collision_shapes) == 1 for foot in self.cfg_obj.robot.feet)
        self._collision_contacts = {
            name: self.provider.contact_sensor(name)
            for name in (
                "self_collision",
                "thigh_ground_touch",
                "shank_ground_touch",
                "trunk_ground_touch",
            ) if name in self.provider.contact_sensors
        }
        self._current_air_time = torch.zeros(
            (self.num_envs, self._foot_count),
            dtype=torch.float32,
            device=self._torch_device,
        )
        self._last_air_time = torch.zeros_like(self._current_air_time)
        self._current_contact_time = torch.zeros_like(self._current_air_time)
        self._stepping_gate_contact_time = torch.zeros_like(self._current_air_time)
        self._last_contact_time = torch.zeros_like(self._current_air_time)
        self._contact_histories = {
            name: torch.zeros(
                (
                    self.num_envs,
                    int(values["force"].shape[1]),
                    _CONTACT_HISTORY_LENGTH,
                    3,
                ),
                dtype=torch.float32,
                device=self._torch_device,
            )
            for name, values in self._collision_contacts.items()
        }
        self._contact_history_cursor = 0

    def _apply_startup_domain_randomization(self) -> None:
        apply_warp_startup_domain_randomization(
            dr_cfg=self.cfg_obj.domain_randomization,
            provider=self.provider,
            num_envs=self.num_envs,
            device=self._torch_device,
            encoder_bias=self._encoder_bias,
            foot_geom_ids=self._foot_geom_ids,
            torso_body_id=self._torso_body_id,
            actuator_ids=self._actuator_ids,
            actuator_modes=self._layout.actuator_modes,
            sample_uniform=self._sample_uniform,
            sample_log_uniform=self._log_uniform,
        )

    def _sample_uniform(self, shape, low, high):
        """Affine sampling used by reset events, perturbations and noise."""
        low = torch.as_tensor(low, device=self._torch_device)
        high = torch.as_tensor(high, device=self._torch_device)
        return torch.rand(tuple(shape), device=self._torch_device, generator=self._generator) * (high - low) + low

    def _uniform(
        self,
        shape: Sequence[int] | torch.Size,
        low: float,
        high: float,
    ) -> torch.Tensor:
        result = torch.empty(tuple(int(value) for value in shape), device=self._torch_device)
        return result.uniform_(float(low), float(high), generator=self._generator)

    def _log_uniform(
        self,
        shape: Sequence[int] | torch.Size,
        low: float,
        high: float,
    ) -> torch.Tensor:
        if low == high:
            return torch.full(tuple(shape), float(low), device=self._torch_device)
        if low <= 0.0 or high <= 0.0:
            return self._uniform(shape, low, high)
        return self._uniform(shape, math.log(low), math.log(high)).exp_()

    def reset_seed(self, seed: int | None) -> None:
        if seed is None:
            return
        self.seed = int(seed)
        import random
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if getattr(self, "_gait_clock", None) is not None:
            self._gait_clock.reset_seed(self.seed)

    def init_state(self) -> BatchEnvState:
        return self._state

    def get_observations(self) -> dict[str, torch.Tensor]:
        return self._state.obs

    def reset(
        self,
        env_ids: torch.Tensor | Sequence[int] | None = None,
        *,
        seed: int | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        self.reset_seed(seed)
        if env_ids is None:
            ids = self._all_env_ids
            self._episode_returns.zero_()
            self._push_count.zero_()
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self._torch_device).reshape(-1)
        self._validate_env_ids(ids)
        if ids.numel() == 0:
            return {
                "actor": self._actor_obs[:0],
                "critic": self._critic_obs[:0],
            }, {}

        self._update_terrain_curriculum(ids)
        return self._reset_and_observe(ids)

    def _reset_and_observe(self, ids):
        previous = self._state.obs
        self._reset_idx(ids, torch.zeros_like(ids))
        self.provider.forward()
        if self._straight_heading_anchor is not None and ids.numel() > 0:
            self._straight_heading_anchor.seed_heading(
                self._heading().index_select(0, ids), ids
            )
        self._refresh_foot_contacts()
        self._compute_commands(dt=0.0, env_ids=ids)
        self.provider.sense()
        self._update_raycast_outputs()
        self._compute_observations(add_noise=False)
        if self.cfg_obj.observations.actor_noise:
            self._apply_actor_noise(ids)
        retained = torch.ones(self.num_envs, dtype=torch.bool, device=self._torch_device)
        retained[ids] = False
        for name, value in self._state.obs.items():
            value[retained] = previous[name][retained]
        self._terminated[ids] = False
        self._truncated[ids] = False
        self._state.info = {"steps": self.episode_length_buf}
        return {
            "actor": self._actor_obs.index_select(0, ids),
            "critic": self._critic_obs.index_select(0, ids),
        }, {
            "reset_env_ids": ids,
            "reset_reason": self._reset_reasons.index_select(0, ids),
            "terrain_level": self._terrain_levels.index_select(0, ids).float(),
        }

    def reset_all(self, seed: int | None = None) -> dict[str, torch.Tensor]:
        observations, _ = self.reset(seed=seed)
        return observations

    def step(self, actions: Any) -> BatchEnvState:
        profile_marks: list[tuple[str, torch.cuda.Event]] = []
        self._profile_mark(profile_marks, "start")
        motion_before = None
        if self._motion_spec is not None:
            from .motion import motion_features
            motion_before = motion_features(
                self.locomotion_state(), spec=self._motion_spec, device=self._torch_device
            )
        action = self._prepare_actions(actions)
        if self.collect_training_stats:
            self._step_command_events.zero_()
            self._step_stand_exit_detail_events.zero_()
        self.common_step_counter += 1
        self.profile_step_counter += 1
        self._previous_previous_action.copy_(self._previous_action)
        self._previous_action.copy_(self._action)
        self._action.copy_(action)
        self._joint_targets.copy_(
            self._default_joint_pos.unsqueeze(0)
            + self._action_scale.unsqueeze(0) * self._action
            - self._encoder_bias
        )
        self.provider.set_joint_position_targets(self._layout, self._joint_targets)
        self._profile_mark(profile_marks, "action")

        for _ in range(self.decimation):
            self.provider.step(nsteps=1)
            self._update_contact_state_substep()
        self._profile_mark(profile_marks, "physics")

        self.episode_length_buf.add_(1)
        self.step_counter += 1
        # Match mjlab: rewards, terminations and events observe the derived
        # state left by the last physics substep. Forward runs once, after reset.
        self._refresh_foot_contacts()
        self._compute_terminations()
        self._compute_rewards()
        self._profile_mark(profile_marks, "reward_termination")
        reward = self._reward.clone()
        terminated = self._terminated.clone()
        truncated = self._truncated.clone()
        reset_reason = torch.where(
            terminated,
            torch.ones_like(self._reset_reasons),
            torch.where(
                self._terrain_out,
                torch.full_like(self._reset_reasons, 3),
                torch.where(
                    truncated,
                    torch.full_like(self._reset_reasons, 2),
                    torch.zeros_like(self._reset_reasons),
                ),
            ),
        )
        done = terminated | truncated
        transition_state = transition_obs = None
        if self.cfg_obj.capture_transitions:
            transition_state = {key: value.clone() for key, value in self.locomotion_state().items()}
            # Snapshot the executed transition without consuming policy noise.
            # Diagnostics must not advance the RNG used by commands and resets.
            self._compute_observations(add_noise=False)
            transition_obs = {key: value.clone() for key, value in self._state.obs.items()}
        self._apply_pushes()
        reset_ids = torch.nonzero(done, as_tuple=False).flatten()
        if reset_ids.numel() > 0:
            self._update_terrain_curriculum(reset_ids)
            self._reset_idx(reset_ids, reset_reason.index_select(0, reset_ids))
        self._profile_mark(profile_marks, "reset")

        self.provider.forward()
        # mjlab caches contact data read by rewards until the next substep.
        # Any scene reset invalidates this cache for the whole batch.
        if reset_ids.numel() > 0:
            self._refresh_foot_contacts()
            if self._straight_heading_anchor is not None:
                self._straight_heading_anchor.seed_heading(
                    self._heading().index_select(0, reset_ids), reset_ids
                )
        command_dt = (~done).float() * self.step_dt
        self._commanded_displacement.add_(command_displacement_step(
            self._command, self._arrays["xquat"][:, self._base_body_id], command_dt, torch))
        self._compute_commands(dt=command_dt)
        self.provider.sense()
        self._update_raycast_outputs()
        self._profile_mark(profile_marks, "forward_sense")
        self._compute_observations()
        self._profile_mark(profile_marks, "observation")

        info = self._make_step_info(reset_reason, truncated)
        if self.collect_training_stats:
            training_stats = {"reward_terms": self._reward_terms,
                              "metrics": self._training_step_metrics,
                              "command_metrics": self._training_command_metrics,
                              "command_events": self._step_command_events.clone(),
                              "reset_reason": reset_reason}
            if self._training_command_band_sums is not None:
                training_stats["command_band_sums"] = self._training_command_band_sums
            if self._training_exact_low_speed is not None:
                training_stats["exact_low_speed_frames"] = self._training_exact_low_speed
            training_stats["stand_exit_detail_events"] = self._step_stand_exit_detail_events.clone()
            if self._training_low_speed_sums is not None:
                training_stats["low_speed_kernel_sums"] = self._training_low_speed_sums
                training_stats["low_speed_kernel_max"] = self._training_low_speed_max
            if self._training_stepping_gate_sums is not None:
                training_stats["stepping_gate_sums"] = self._training_stepping_gate_sums
            if self._training_low_speed_straight is not None:
                training_stats["command_low_speed_straight"] = self._training_low_speed_straight
            if self._training_low_speed_straight_signed is not None:
                training_stats["command_low_speed_straight_signed"] = self._training_low_speed_straight_signed
            if self._training_pure_turn_tracking is not None:
                training_stats["pure_turn_tracking_sums"] = self._training_pure_turn_tracking
            if self._training_turn_anchor_sums is not None:
                training_stats["turn_anchor_sums"] = self._training_turn_anchor_sums
            if self._training_heading_anchor_sums is not None:
                training_stats["heading_anchor_sums"] = self._training_heading_anchor_sums
            if self._training_turn_in_place_sums is not None:
                training_stats["turn_in_place_kernel_sums"] = self._training_turn_in_place_sums
            if self._training_cycle_mean_sums is not None:
                training_stats["cycle_mean_kernel_sums"] = self._training_cycle_mean_sums
            if self._training_run_launch_clock_sums is not None:
                training_stats["run_launch_clock_sums"] = self._training_run_launch_clock_sums
            info["training_stats"] = training_stats
        if transition_obs is not None:
            info["transition_observation"] = transition_obs
            info["transition_state"] = transition_state
            info["final_observation"] = transition_obs
            info["_final_observation"] = done
            if motion_before is not None and transition_state is not None:
                from .motion import motion_features
                # For surviving envs, read the post-forward/post-sense state so joints,
                # links, and root twist share the exact same physical timestamp (t + dt)
                # and align seamlessly with next step's motion_before and 50 Hz mocap.
                motion_after = motion_features(
                    self.locomotion_state(), spec=self._motion_spec, device=self._torch_device
                )
                if bool(done.any()):
                    done_after = motion_features(
                        transition_state, spec=self._motion_spec, device=self._torch_device
                    )
                    motion_after = torch.where(done.unsqueeze(-1), done_after, motion_after)
                info["motion_pair"] = torch.cat((motion_before, motion_after), dim=1)
        self._state.final_observation = transition_obs
        self._state.reward = reward
        self._state.terminated = terminated
        self._state.truncated = truncated
        self._state.info = info
        self.extras = info
        self._finish_step_profile(profile_marks)
        return self._state

    def _profile_mark(
        self,
        marks: list[tuple[str, torch.cuda.Event]],
        name: str,
    ) -> None:
        if not self.profile_step:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self._torch_device))
        marks.append((name, event))

    def _finish_step_profile(
        self,
        marks: list[tuple[str, torch.cuda.Event]],
    ) -> None:
        if not marks:
            self._last_step_profile_ms = {}
            return
        marks[-1][1].synchronize()
        profile: dict[str, float] = {}
        for (previous_name, previous), (name, current) in zip(
            marks, marks[1:], strict=True
        ):
            del previous_name
            profile[f"{name}_ms"] = float(previous.elapsed_time(current))
        profile["total_ms"] = float(marks[0][1].elapsed_time(marks[-1][1]))
        self._last_step_profile_ms = profile

    def _prepare_actions(self, actions: Any) -> torch.Tensor:
        if isinstance(actions, torch.Tensor):
            value = actions.detach().to(device=self._torch_device, dtype=torch.float32)
        else:
            value = torch.as_tensor(actions, dtype=torch.float32, device=self._torch_device)
        expected = (self.num_envs, self.num_actions)
        if tuple(value.shape) != expected:
            raise ValueError(f"actions must have shape {expected}, got {tuple(value.shape)}")
        clip = self.cfg_obj.action_clip
        return value if clip is None else value.clamp(-float(clip), float(clip))

    def _validate_env_ids(self, env_ids: torch.Tensor) -> None:
        if env_ids.dtype != torch.long:
            raise TypeError("env ids must use torch.long")
        if env_ids.numel() == 0:
            return
        if bool(((env_ids < 0) | (env_ids >= self.num_envs)).any()):
            raise IndexError("reset env_ids contain an out-of-range environment id")

    def set_training_progress(self, common_steps: int) -> None:
        self.common_step_counter = max(0, int(common_steps))
        self._apply_command_curriculum()

    def training_state_dict(self) -> dict[str, Any]:
        extra: dict[str, Any] = {"rng_state": self._generator.get_state().cpu()}
        if self._gait_clock is not None:
            extra["gait_clock_state"] = self._gait_clock.state_dict()
        return build_env_training_state(
            backend="mujoco-warp",
            num_envs=self.num_envs,
            common_step_counter=self.common_step_counter,
            training_profile=self.cfg_obj.training_profile,
            profile_step_counter=self.profile_step_counter,
            levels=self._terrain_levels.detach().cpu().numpy(),
            terrain_types=self._terrain_types.detach().cpu().numpy(),
            rows=self._spawn_rows,
            cols=self._spawn_cols,
            extra=extra,
        )

    def load_training_state_dict(self, state: Mapping[str, Any]) -> dict[str, Any]:
        restored = restore_env_training_state(
            state,
            backend="mujoco-warp",
            num_envs=self.num_envs,
            training_profile=self.cfg_obj.training_profile,
            current_levels=self._terrain_levels.detach().cpu().numpy(),
            current_types=self._terrain_types.detach().cpu().numpy(),
            rows=self._spawn_rows,
            cols=self._spawn_cols,
        )
        self.profile_step_counter = restored.profile_step_counter
        self.set_training_progress(restored.common_step_counter)
        self._terrain_levels.copy_(torch.as_tensor(restored.levels, device=self._torch_device))
        self._terrain_types.copy_(torch.as_tensor(restored.terrain_types, device=self._torch_device))
        self._generator.set_state(torch.as_tensor(state["rng_state"], dtype=torch.uint8, device="cpu"))
        if self._gait_clock is not None and "gait_clock_state" in state:
            self._gait_clock.load_state_dict(state["gait_clock_state"])
        self._env_origins.copy_(self._terrain_origin_for(self._all_env_ids))
        # Restoring saved assignments starts fresh episodes; it must not grade
        # whatever transient simulation state happened to precede the restore.
        self._reset_and_observe(self._all_env_ids)
        return env_training_restore_summary(
            restored,
            mean_terrain_level=float(self._terrain_levels.float().mean()),
        )

    @property
    def terrain_origins(self):
        return self._spawn_origins.clone()

    @property
    def terrain_grid_shape(self):
        return self._spawn_rows, self._spawn_cols

    @property
    def terrain_type_names(self):
        return tuple(entry["name"] for entry in self._terrain_config["sub_terrains"])

    def _update_gait_clock_external_snapshot(
        self,
        *,
        dt_selected: torch.Tensor,
        feet_down: torch.Tensor,
        env_ids=None,
    ) -> None:
        if self._gait_clock is None:
            return
        if env_ids is None or self._gait_clock_pre_step_snapshot is None:
            self._gait_clock_pre_step_snapshot = self._gait_clock.snapshot()
            self._gait_clock_saved_dt.copy_(dt_selected)
            self._gait_clock_saved_feet_down.copy_(feet_down)
            return
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self._torch_device).reshape(-1)
        if ids.numel() == 0:
            return
        current = self._gait_clock.snapshot()
        for key, value in current.items():
            if key == "rng_state":
                self._gait_clock_pre_step_snapshot[key] = value
            else:
                self._gait_clock_pre_step_snapshot[key][ids] = value[ids]
        self._gait_clock_saved_dt[ids] = dt_selected[ids]
        self._gait_clock_saved_feet_down[ids] = feet_down[ids]

    def set_command(self, command):
        value = torch.as_tensor(command, dtype=torch.float32, device=self._torch_device)
        if value.shape not in ((3,), (self.num_envs, 3)) or not bool(torch.isfinite(value).all()):
            raise ValueError("command must be finite with shape (3,) or (num_envs, 3)")
        prev_command = self._command.clone()
        prev_standing = self._is_standing_env.clone()
        prev_target = self._target_command.clone()
        prev_mode = self._command_mode.clone()
        self._command.copy_(value)
        self._target_command.copy_(self._command)
        self._command_world.copy_(self._command)
        zero_xy = (self._command[:, :2].abs() <= 1.e-6).all(dim=1)
        zero_yaw = self._command[:, 2].abs() <= 1.e-6
        new_standing = zero_xy & zero_yaw
        self._is_standing_env.copy_(new_standing)
        self._is_turn_in_place_env.copy_(zero_xy & (~zero_yaw))
        self._is_world_env.zero_()
        self._is_forward_env.zero_()
        self._is_run_env.zero_()
        self._is_heading_env.fill_(bool(self.cfg_obj.command.heading_command and self.cfg_obj.command.source != "external"))
        entering_stop = (~prev_standing) & new_standing
        if bool(entering_stop.any()):
            self._pre_stop_command[entering_stop] = prev_target[entering_stop]
            self._pre_stop_mode[entering_stop] = prev_mode[entering_stop]
            self._stop_time[entering_stop] = 0.0
        self._stop_time[~new_standing] = 0.0
        if self._cycle_velocity_tracker is not None or self._straight_heading_anchor is not None:
            changed_ids = torch.nonzero(
                torch.linalg.vector_norm(self._command - prev_command, dim=1) > 1.0e-4,
                as_tuple=False,
            ).flatten()
            if changed_ids.numel() > 0:
                if self._cycle_velocity_tracker is not None:
                    self._cycle_velocity_tracker.reset(changed_ids)
                if self._straight_heading_anchor is not None:
                    self._straight_heading_anchor.on_command_change(
                        changed_ids,
                        self._heading().index_select(0, changed_ids),
                    )
        if self._gait_clock is not None and not bool(torch.equal(prev_command, self._command)):
            if self._gait_clock_pre_step_snapshot is not None:
                self._gait_clock.restore(self._gait_clock_pre_step_snapshot)
                self._gait_clock.advance(
                    self._command,
                    self._gait_clock_saved_dt,
                    intent=self._target_command,
                    feet_down=self._gait_clock_saved_feet_down,
                )
            else:
                feet_down = (self._feet_contact["found"] > 0).all(dim=1)
                self._gait_clock.advance(
                    self._command,
                    0.0,
                    intent=self._target_command,
                    feet_down=feet_down,
                )
        self._compute_observations()

    def locomotion_state(self):
        linear, angular = self._root_velocity_body()
        result = {"base_position": self._arrays["xpos"][:, self._base_body_id],
                "base_quaternion": self._arrays["xquat"][:, self._base_body_id],
                "base_linear_velocity_body": linear, "base_angular_velocity_body": angular,
                "joint_position": self._arrays["qpos"].index_select(1, self._joint_qpos_ids),
                "joint_velocity": self._arrays["qvel"].index_select(1, self._joint_dof_ids),
                "foot_contact": self._feet_contact["found"] > 0,
                "foot_velocity": self._foot_velocity_world(),
                "angular_momentum": self._arrays["sensordata"][:, self._sensor_slices[2]],
                "foot_position": self._arrays["site_xpos"].index_select(1, self._site_ids),
                "foot_height": self._foot_height,
                "foot_force": self._feet_contact["force"],
                "command_mode": self._command_mode,
                "joint_effort": self._arrays["qfrc_actuator"].index_select(1, self._joint_dof_ids),
                "base_clearance": self._terrain_scan_height[:, self._height_scan_dim // 2],
                "command": self._command,
                "target_command": self._target_command,
                "stop_time": self._stop_time,
                "pre_stop_command": self._pre_stop_command,
                "pre_stop_mode": self._pre_stop_mode,
                "terrain_level": self._terrain_levels,
                "terrain_type": self._terrain_types}
        if self._state_link_ids is not None:
            result["link_position"] = self._arrays["xpos"].index_select(1, self._state_link_ids)
        if self._gait_clock is not None:
            result["gait_clock"] = self._gait_clock.observation()
            result["gait_phase"] = self._gait_clock.phase
            result["gait_weight"] = self._gait_clock.weight
            result["gait_active"] = self._gait_clock.active
            result["gait_from_run"] = self._gait_clock.from_run
            result["gait_run_launch_remaining"] = self._gait_clock.run_launch_remaining
        return result

    @property
    def terrain_assignments(self):
        return self._terrain_levels.clone(), self._terrain_types.clone()

    def set_terrain_assignments(self, levels, types, *, fixed=False):
        levels_np, types_np = validate_terrain_assignments(
            levels,
            types,
            num_envs=self.num_envs,
            rows=self._spawn_rows,
            cols=self._spawn_cols,
        )
        self._fixed_terrain_assignments = bool(fixed)
        self._terrain_levels.copy_(torch.as_tensor(levels_np, device=self._torch_device, dtype=torch.long))
        self._terrain_types.copy_(torch.as_tensor(types_np, device=self._torch_device, dtype=torch.long))
        self._env_origins.copy_(self._terrain_origin_for(self._all_env_ids))

    def close(self) -> None:
        provider = getattr(self, "provider", None)
        if provider is not None:
            provider.close()
        if self._owns_scene:
            self.context.clear_world()
            self.context.clear_scene()

    def set_reference_initializer(self, initializer):
        self._reference_initializer = initializer

    def _reset_idx(self, env_ids: torch.Tensor, reasons: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self._apply_command_curriculum()
        count = int(env_ids.numel())
        if not self.cfg_obj.terrain_curriculum and not self._fixed_terrain_assignments:
            self._terrain_levels[env_ids] = torch.randint(
                0,
                self._spawn_rows,
                (count,),
                dtype=torch.long,
                device=self._torch_device,
                generator=self._generator,
            )
            self._terrain_types[env_ids] = torch.randint(
                0,
                self._spawn_cols,
                (count,),
                dtype=torch.long,
                device=self._torch_device,
                generator=self._generator,
            )
        origins = self._terrain_origin_for(env_ids)
        self._env_origins[env_ids] = origins
        jitter = self.cfg_obj.spawn_jitter
        yaw_range = (-3.14, 3.14) if self.cfg_obj.randomize_reset_yaw else (0., 0.)
        ranges = torch.tensor([(-jitter, jitter), (-jitter, jitter), self.cfg_obj.reset_z_range,
                               (0., 0.), (0., 0.), yaw_range], device=self._torch_device)
        pose = self._sample_uniform((count, 6), ranges[:, 0], ranges[:, 1])
        z_offset = pose[:, 2]
        positions = pose[:, :3].clone()
        positions[:, 2] += float(self.cfg_obj.base_clearance)
        positions += origins
        positions[:, :2] += torch.tensor(self.cfg_obj.spawn_offset_xy, device=self._torch_device)
        orientation = _quat_from_yaw(pose[:, 5])
        # Zero-width reset distributions still consume samples in the reference.
        velocity = self._sample_uniform((count, 6), 0., 0.)
        joint_position = self._default_joint_pos + self._sample_uniform((count, self.num_actions), 0., 0.)
        midpoint = self._joint_limits.mean(dim=1)
        half_range = .5 * (self._joint_limits[:, 1] - self._joint_limits[:, 0]) * self.cfg_obj.rewards.soft_joint_pos_limit_factor
        joint_position = joint_position.clamp(midpoint - half_range, midpoint + half_range)
        joint_velocity = self._sample_uniform((count, self.num_actions), 0., 0.)

        align_surface = any(self.cfg_obj.spawn_offset_xy)
        if align_surface:
            positions[:, 2] += 1.5
        self._reset_qpos[env_ids, :3] = positions
        self._reset_qpos[env_ids, 3:7] = orientation
        self._reset_qpos[env_ids[:, None], self._joint_qpos_ids] = joint_position
        self._reset_qvel[env_ids] = 0.0
        self._reset_qvel[env_ids, :6] = velocity
        self._reset_qvel[env_ids[:, None], self._joint_dof_ids] = joint_velocity
        self._reset_ctrl[env_ids] = 0.0
        self._reset_commands(env_ids)
        reference_ids = None
        if self._reference_initializer is not None:
            mask, reference_root, reference_joints = self._reference_initializer.sample(count, self._generator, self._command[env_ids])
            reference_ids = env_ids[mask]
            q = reference_joints[mask, :self.num_actions]
            self._reset_qpos[reference_ids, 2] = origins[mask, 2] + reference_root[mask, 2]
            self._reset_qpos[reference_ids, 3:7] = reference_root[mask, 3:7]
            self._reset_qpos[reference_ids[:, None], self._joint_qpos_ids] = q
            self._reset_qvel[reference_ids, :3] = reference_root[mask, 7:10]
            self._reset_qvel[reference_ids, 3:6] = _quat_apply_inverse(reference_root[mask, 3:7], reference_root[mask, 10:13])
            self._reset_qvel[reference_ids[:, None], self._joint_dof_ids] = reference_joints[mask, self.num_actions:]
            self._reset_ctrl[reference_ids[:, None], self._actuator_ids] = q
        self._reset_mask.zero_()
        self._reset_mask[env_ids] = True
        self.provider.reset(
            self._reset_mask,
            qpos=self._reset_qpos,
            qvel=self._reset_qvel,
            ctrl=self._reset_ctrl,
            forward=False,
        )

        if align_surface:
            self.provider.forward()
            self.provider.sense()
            scan = self.provider.raycast_sensor("terrain_scan")
            center = self._height_scan_dim // 2
            if bool((scan["distances"][env_ids, center] < 0).any()):
                raise RuntimeError("evaluation spawn is outside terrain collision geometry")
            positions[:, 2] = scan["hit_pos_w"][env_ids, center, 2] + self.cfg_obj.base_clearance + z_offset
            # A center ray alone can bury toes in an uphill surface. Check the
            # full robot pose against scene geometry before starting evaluation.
            if not hasattr(self, "_spawn_placement"):
                from gobot.sim.providers.mujoco_spawn import MuJoCoSpawnPlacement
                self._spawn_placement = MuJoCoSpawnPlacement(self.compiled_artifact,
                    robot_name=self.cfg_obj.robot_name, base_link=self.cfg_obj.base_link,
                    joint_names=self.joint_names)
            corrected = self._spawn_placement.positions(positions.cpu().numpy(),
                self._reset_qpos[env_ids, 3:7].cpu().numpy(),
                self._reset_qpos[env_ids[:, None], self._joint_qpos_ids].cpu().numpy())
            positions.copy_(torch.as_tensor(corrected, device=self._torch_device))
            self._reset_qpos[env_ids, 2] = positions[:, 2]
            self.provider.reset(self._reset_mask, qpos=self._reset_qpos, qvel=self._reset_qvel,
                                ctrl=self._reset_ctrl, forward=False)

        self._episode_start_xy[env_ids] = positions[:, :2]
        self._commanded_displacement[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self._episode_returns[env_ids] = 0.0
        self._reset_reasons[env_ids] = reasons
        self._previous_previous_action[env_ids] = 0.0
        self._previous_action[env_ids] = 0.0
        self._action[env_ids] = 0.0
        self._joint_targets[env_ids] = 0.0
        if reference_ids is not None:
            target = self._reset_qpos[reference_ids[:, None], self._joint_qpos_ids]
            self._joint_targets[reference_ids] = target
            self._action[reference_ids] = (target - self._default_joint_pos) / self._action_scale
            self._previous_action[reference_ids] = self._action[reference_ids]
        self._foot_peak_height[env_ids] = 0.0
        self._reset_contact_state(env_ids)
        if self._gait_clock is not None:
            self._gait_clock.reset(env_ids)
        if self._turn_in_place_anchor is not None:
            self._turn_in_place_anchor.reset(env_ids)
        if self._straight_heading_anchor is not None:
            self._straight_heading_anchor.reset(env_ids)
        if self._cycle_velocity_tracker is not None:
            self._cycle_velocity_tracker.reset(env_ids)
        self._reset_push_timers(env_ids)

    def _reset_contact_state(self, env_ids: torch.Tensor) -> None:
        self._current_air_time[env_ids] = 0.0
        self._last_air_time[env_ids] = 0.0
        self._current_contact_time[env_ids] = 0.0
        self._stepping_gate_contact_time[env_ids] = 0.0
        self._last_contact_time[env_ids] = 0.0
        for history in self._contact_histories.values():
            history[env_ids] = 0.0

    def _update_terrain_curriculum(self, env_ids: torch.Tensor) -> None:
        if self._fixed_terrain_assignments or not self.cfg_obj.terrain_curriculum or env_ids.numel() == 0:
            return
        position = self._arrays["xpos"][env_ids, self._base_body_id, :2]
        patch_size = self._terrain_grid.patch_size(require_finite=False)
        distance = (position - self._episode_start_xy[env_ids]).square().sum(-1).sqrt()
        remaining = self.cfg_obj.episode_length_s - self.episode_length_buf[env_ids] * self.step_dt
        move_up, move_down = displacement_masks(distance, self._commanded_displacement[env_ids],
            self._command[env_ids], remaining, patch_size[0])
        random_levels = torch.randint(
            0,
            self._spawn_rows,
            (int(env_ids.numel()),),
            dtype=torch.long,
            device=self._torch_device,
            generator=self._generator,
        )
        levels = next_terrain_levels_batch(
            self._terrain_levels[env_ids],
            move_up,
            move_down,
            random_levels,
            rows=self._spawn_rows,
            max_terrain_level=self.cfg_obj.max_terrain_level,
            common_step_counter=self.common_step_counter,
        )
        self._terrain_levels[env_ids] = levels
        self._env_origins[env_ids] = self._terrain_origin_for(env_ids)

    def _apply_command_curriculum(self) -> None:
        self._current_command_stage, self._current_run_command_stage = apply_command_curriculum(
            self.cfg_obj.command,
            self.cfg_obj.command_curriculum,
            self.cfg_obj.run_command_curriculum,
            common_step_counter=self.common_step_counter,
            profile_step_counter=self.profile_step_counter,
        )

    def _reset_commands(self, env_ids: torch.Tensor) -> None:
        self._command_counter[env_ids] = 0
        self._resample_commands(env_ids, is_reset=True)

    def _sample_turn_in_place(self, turn_ids: torch.Tensor) -> None:
        if turn_ids.numel() == 0:
            return
        cfg = self.cfg_obj.command
        count = int(turn_ids.numel())
        w_min, w_max = sorted(float(v) for v in cfg.ranges.ang_vel_z)
        pos_max = max(0.0, w_max)
        neg_max = max(0.0, -w_min)
        self._command[turn_ids, :2] = 0.0
        if pos_max <= 0.0 and neg_max <= 0.0:
            self._command[turn_ids, 2] = 0.0
        else:
            deadband = max(0.0, float(cfg.turn_in_place_deadband))
            if pos_max > 0.0 and neg_max > 0.0:
                sign = torch.where(
                    self._uniform((count,), 0.0, 1.0) < 0.5,
                    torch.full((count,), -1.0, device=self._torch_device),
                    torch.full((count,), 1.0, device=self._torch_device),
                )
                max_mag = torch.where(
                    sign > 0.0,
                    torch.full((count,), pos_max, device=self._torch_device),
                    torch.full((count,), neg_max, device=self._torch_device),
                )
            elif pos_max > 0.0:
                sign = torch.ones((count,), device=self._torch_device)
                max_mag = torch.full((count,), pos_max, device=self._torch_device)
            else:
                sign = torch.full((count,), -1.0, device=self._torch_device)
                max_mag = torch.full((count,), neg_max, device=self._torch_device)
            min_mag = torch.clamp(max_mag, max=deadband)
            mag = min_mag + (max_mag - min_mag) * self._uniform((count,), 0.0, 1.0)
            self._command[turn_ids, 2] = sign * mag
        self._command_world[turn_ids] = self._command[turn_ids]
        self._is_heading_env[turn_ids] = False
        self._is_world_env[turn_ids] = False
        self._is_forward_env[turn_ids] = False
        self._is_run_env[turn_ids] = False
        self._is_turn_in_place_env[turn_ids] = True

    def _effective_stand_exit_run_prob(self) -> float:
        cfg = self.cfg_obj.command
        prob = float(cfg.stand_exit_run_prob)
        if prob <= 0.0:
            return 0.0
        if (
            cfg.stand_exit_run_start_step > 0
            and self.common_step_counter < cfg.stand_exit_run_start_step
        ):
            return 0.0
        return prob

    def _sample_stand_exit_run(self, run_ids: torch.Tensor) -> None:
        if run_ids.numel() == 0:
            return
        cfg = self.cfg_obj.command
        _, x_max = sorted(float(v) for v in cfg.ranges.lin_vel_x)
        lo, hi = sorted(float(v) for v in cfg.stand_exit_run_velocity_x)
        hi = min(hi, max(0.0, x_max))
        if hi < lo:
            return
        count = int(run_ids.numel())
        self._command[run_ids, 0] = self._uniform((count,), lo, hi)
        self._command[run_ids, 1:] = 0.0
        self._command_world[run_ids] = self._command[run_ids]
        self._is_heading_env[run_ids] = False
        self._is_world_env[run_ids] = False
        self._is_forward_env[run_ids] = False
        self._is_run_env[run_ids] = True
        self._is_turn_in_place_env[run_ids] = False

    def _effective_low_speed_straight_prob(self) -> float:
        cfg = self.cfg_obj.command
        prob = float(cfg.rel_low_speed_straight_envs)
        if prob <= 0.0:
            return 0.0
        if (
            cfg.low_speed_straight_start_step > 0
            and self.common_step_counter < cfg.low_speed_straight_start_step
        ):
            return 0.0
        return prob

    def _sample_low_speed_straight(self, slow_ids: torch.Tensor) -> None:
        if slow_ids.numel() == 0:
            return
        cfg = self.cfg_obj.command
        count = int(slow_ids.numel())
        x_min, x_max = sorted(float(v) for v in cfg.ranges.lin_vel_x)
        pos_max = max(0.0, x_max)
        neg_max = max(0.0, -x_min)
        speed_low, speed_high = sorted(float(v) for v in cfg.low_speed_straight_speed_range)
        speed_low = max(0.0, speed_low)
        speed_high = max(speed_low, speed_high)
        self._command[slow_ids, 1:] = 0.0
        if pos_max <= 0.0 and neg_max <= 0.0:
            self._command[slow_ids, 0] = 0.0
        else:
            if pos_max > 0.0 and neg_max > 0.0:
                sign = torch.where(
                    self._uniform((count,), 0.0, 1.0) < 0.5,
                    torch.full((count,), -1.0, device=self._torch_device),
                    torch.full((count,), 1.0, device=self._torch_device),
                )
                avail_max = torch.where(
                    sign > 0.0,
                    torch.full((count,), pos_max, device=self._torch_device),
                    torch.full((count,), neg_max, device=self._torch_device),
                )
            elif pos_max > 0.0:
                sign = torch.ones((count,), device=self._torch_device)
                avail_max = torch.full((count,), pos_max, device=self._torch_device)
            else:
                sign = torch.full((count,), -1.0, device=self._torch_device)
                avail_max = torch.full((count,), neg_max, device=self._torch_device)
            hi = torch.clamp(avail_max, max=speed_high)
            lo = torch.clamp(hi, max=speed_low)
            mag = lo + (hi - lo) * self._uniform((count,), 0.0, 1.0)
            self._command[slow_ids, 0] = sign * mag
        self._command_world[slow_ids] = self._command[slow_ids]
        self._is_heading_env[slow_ids] = False
        self._is_world_env[slow_ids] = False
        self._is_forward_env[slow_ids] = False
        self._is_run_env[slow_ids] = False
        self._is_turn_in_place_env[slow_ids] = False

    def _effective_low_speed_prob(self) -> float:
        cfg = self.cfg_obj.command
        prob = float(cfg.rel_low_speed_envs)
        if prob <= 0.0:
            return 0.0
        if (
            cfg.low_speed_start_step > 0
            and self.common_step_counter < cfg.low_speed_start_step
        ):
            return 0.0
        return prob

    def _sample_low_speed_modes(self, low_ids: torch.Tensor) -> None:
        if low_ids.numel() == 0:
            return
        cfg = self.cfg_obj.command
        count = int(low_ids.numel())
        probs = torch.tensor(
            cfg.low_speed_mode_probabilities,
            dtype=torch.float32,
            device=self._torch_device,
        )
        draws = self._uniform((count,), 0.0, 1.0)
        modes = torch.searchsorted(probs.cumsum(0), draws, right=True).clamp_max(3)

        cmd = torch.zeros((count, 3), dtype=torch.float32, device=self._torch_device)

        def sample_signed_axis(
            mask: torch.Tensor,
            axis: int,
            axis_bounds: tuple[float, float],
            mag_bounds: tuple[float, float],
            negative_prob: float,
        ) -> None:
            idx = torch.nonzero(mask, as_tuple=False).flatten()
            if idx.numel() == 0:
                return
            n = int(idx.numel())
            r_min, r_max = sorted(float(v) for v in axis_bounds)
            pos_max = max(0.0, r_max)
            neg_max = max(0.0, -r_min)
            if pos_max <= 0.0 and neg_max <= 0.0:
                return
            s_lo, s_hi = sorted(float(v) for v in mag_bounds)
            s_lo = max(0.0, s_lo)
            s_hi = max(s_lo, s_hi)
            if pos_max > 0.0 and neg_max > 0.0:
                sign = torch.where(
                    self._uniform((n,), 0.0, 1.0) < float(negative_prob),
                    torch.full((n,), -1.0, device=self._torch_device),
                    torch.full((n,), 1.0, device=self._torch_device),
                )
                avail_max = torch.where(
                    sign > 0.0,
                    torch.full((n,), pos_max, device=self._torch_device),
                    torch.full((n,), neg_max, device=self._torch_device),
                )
            elif pos_max > 0.0:
                sign = torch.ones((n,), device=self._torch_device)
                avail_max = torch.full((n,), pos_max, device=self._torch_device)
            else:
                sign = torch.full((n,), -1.0, device=self._torch_device)
                avail_max = torch.full((n,), neg_max, device=self._torch_device)
            hi = torch.clamp(avail_max, max=s_hi)
            lo = torch.clamp(hi, max=s_lo)
            mag = lo + (hi - lo) * self._uniform((n,), 0.0, 1.0)
            cmd[idx, axis] = sign * mag

        sample_signed_axis(
            modes == 0,
            0,
            cfg.ranges.lin_vel_x,
            cfg.low_speed_straight_range,
            float(cfg.low_speed_straight_backward_prob),
        )
        sample_signed_axis(
            modes == 1,
            2,
            cfg.ranges.ang_vel_z,
            cfg.low_speed_turn_range,
            0.5,
        )
        sample_signed_axis(
            modes == 2,
            1,
            cfg.ranges.lin_vel_y,
            cfg.low_speed_lateral_range,
            0.5,
        )

        mixed_idx = torch.nonzero(modes == 3, as_tuple=False).flatten()
        if mixed_idx.numel() > 0:
            n = int(mixed_idx.numel())
            def clamp_box(box: tuple[float, float], active: tuple[float, float]) -> tuple[float, float]:
                r_min, r_max = sorted(float(v) for v in active)
                b_min, b_max = sorted(float(v) for v in box)
                lo = max(r_min, b_min)
                hi = min(r_max, b_max)
                if lo > hi:
                    val = min(max(0.0, r_min), r_max)
                    return val, val
                return lo, hi

            x_lo, x_hi = clamp_box(cfg.low_speed_mixed_lin_vel_x, cfg.ranges.lin_vel_x)
            y_lo, y_hi = clamp_box(cfg.low_speed_mixed_lin_vel_y, cfg.ranges.lin_vel_y)
            w_lo, w_hi = clamp_box(cfg.low_speed_mixed_ang_vel_z, cfg.ranges.ang_vel_z)
            vx = self._uniform((n,), x_lo, x_hi)
            vy = self._uniform((n,), y_lo, y_hi)
            wz = self._uniform((n,), w_lo, w_hi)
            floor = float(cfg.low_speed_min_magnitude)
            if floor > 0.0:
                mag = torch.hypot(vx, vy) + wz.abs()
                tiny = mag < 1.0e-6
                if bool(tiny.any()):
                    if x_hi > 0.0:
                        fallback_x = min(floor, x_hi)
                    elif x_lo < 0.0:
                        fallback_x = -min(floor, -x_lo)
                    else:
                        fallback_x = 0.0
                    vx = torch.where(tiny, torch.full_like(vx, fallback_x), vx)
                    mag = torch.where(tiny, torch.full_like(mag, abs(fallback_x) if fallback_x != 0.0 else 1.0), mag)
                need_scale = (~tiny) & (mag < floor)
                if bool(need_scale.any()):
                    scale = torch.where(need_scale, floor / mag.clamp(min=1.0e-6), torch.ones_like(mag))
                    rx_min, rx_max = sorted(float(v) for v in cfg.ranges.lin_vel_x)
                    ry_min, ry_max = sorted(float(v) for v in cfg.ranges.lin_vel_y)
                    rw_min, rw_max = sorted(float(v) for v in cfg.ranges.ang_vel_z)
                    vx = (vx * scale).clamp(rx_min, rx_max)
                    vy = (vy * scale).clamp(ry_min, ry_max)
                    wz = (wz * scale).clamp(rw_min, rw_max)
            cmd[mixed_idx, 0] = vx
            cmd[mixed_idx, 1] = vy
            cmd[mixed_idx, 2] = wz

        self._command[low_ids] = cmd
        self._command_world[low_ids] = cmd
        self._is_heading_env[low_ids] = False
        self._is_world_env[low_ids] = False
        self._is_forward_env[low_ids] = False
        self._is_run_env[low_ids] = False
        self._is_turn_in_place_env[low_ids] = modes == 1

    def _update_command_transition_state(
        self,
        env_ids: torch.Tensor,
        *,
        is_reset: bool,
        prev_standing: torch.Tensor,
        prev_target: torch.Tensor,
        prev_mode: torch.Tensor,
    ) -> None:
        if is_reset:
            self._stop_time[env_ids] = 0.0
            self._pre_stop_command[env_ids] = 0.0
            self._pre_stop_mode[env_ids] = 2
            return
        now_standing = self._is_standing_env[env_ids]
        entering_stop = (~prev_standing) & now_standing
        if bool(entering_stop.any()):
            stop_ids = env_ids[entering_stop]
            self._pre_stop_command[stop_ids] = prev_target[entering_stop]
            self._pre_stop_mode[stop_ids] = prev_mode[entering_stop]
            self._stop_time[stop_ids] = 0.0
        moving = ~now_standing
        if bool(moving.any()):
            self._stop_time[env_ids[moving]] = 0.0

    def _resample_commands(self, env_ids: torch.Tensor, *, is_reset: bool = False) -> None:
        if env_ids.numel() == 0:
            return
        cfg = self.cfg_obj.command
        count = int(env_ids.numel())
        prev_standing = self._is_standing_env[env_ids].clone()
        prev_target = self._target_command[env_ids].clone()
        prev_mode = self._command_mode[env_ids].clone()
        if cfg.source == "external":
            self._command_mode[env_ids] = 7
            self._is_heading_env[env_ids] = False
            self._is_world_env[env_ids] = False
            self._is_forward_env[env_ids] = False
            self._is_run_env[env_ids] = False
            zero_xy = (self._command[env_ids, :2].abs() <= 1.e-6).all(dim=1)
            zero_yaw = self._command[env_ids, 2].abs() <= 1.e-6
            self._is_standing_env[env_ids] = zero_xy & zero_yaw
            self._is_turn_in_place_env[env_ids] = zero_xy & (~zero_yaw)
            self._target_command[env_ids] = self._command[env_ids]
            self._update_command_transition_state(
                env_ids,
                is_reset=is_reset,
                prev_standing=prev_standing,
                prev_target=prev_target,
                prev_mode=prev_mode,
            )
            return
        self._command_time_left[env_ids] = self._uniform(
            (count,), *cfg.resampling_time_range
        )
        if cfg.source == "external" or cfg.mode_probabilities is not None:
            from .command import sample_categorical_commands
            command,modes=sample_categorical_commands(cfg,count,self._uniform,self._torch_device)
            if self.cfg_obj.running_terrain_types:
                allowed = running_terrain_allowed_mask(
                    self._terrain_types[env_ids],
                    self._terrain_levels[env_ids],
                    allowed_types=self.cfg_obj.running_terrain_types,
                    max_running_level=self.cfg_obj.max_running_terrain_level,
                )
                command[:,0]=torch.where(allowed,command[:,0],command[:,0].clamp(max=1.2))
                modes=torch.where((modes==5)&~allowed,0,modes)
            self._command[env_ids]=command
            self._target_command[env_ids]=command
            self._command_world[env_ids]=command
            self._command_mode[env_ids]=modes
            self._is_heading_env[env_ids]=False
            self._is_world_env[env_ids]=False
            self._is_forward_env[env_ids]=modes==0
            self._is_standing_env[env_ids]=modes==2
            self._is_run_env[env_ids]=modes==5
            self._is_turn_in_place_env[env_ids]=modes==1
            self._command_counter[env_ids]+=1
            if self._cycle_velocity_tracker is not None:
                self._cycle_velocity_tracker.reset(env_ids)
            if (not is_reset) and self._straight_heading_anchor is not None:
                self._straight_heading_anchor.on_command_change(
                    env_ids,
                    self._heading().index_select(0, env_ids),
                )
            self._update_command_transition_state(
                env_ids,
                is_reset=is_reset,
                prev_standing=prev_standing,
                prev_target=prev_target,
                prev_mode=prev_mode,
            )
            return
        self._command_mode[env_ids]=6
        self._is_turn_in_place_env[env_ids] = False
        self._command[env_ids, 0] = self._uniform((count,), *cfg.ranges.lin_vel_x)
        self._command[env_ids, 1] = self._uniform((count,), *cfg.ranges.lin_vel_y)
        self._command[env_ids, 2] = self._uniform((count,), *cfg.ranges.ang_vel_z)
        if cfg.heading_command:
            if cfg.ranges.heading is None:
                raise ValueError("heading command requires a heading range")
            self._heading_target[env_ids] = self._uniform((count,), *cfg.ranges.heading)
            self._is_heading_env[env_ids] = (
                self._uniform((count,), 0.0, 1.0) <= float(cfg.rel_heading_envs)
            )
        self._is_standing_env[env_ids] = (
            self._uniform((count,), 0.0, 1.0) <= float(cfg.rel_standing_envs)
        )
        self._is_world_env[env_ids] = (
            self._uniform((count,), 0.0, 1.0) <= float(cfg.rel_world_envs)
        )
        self._command_world[env_ids] = self._command[env_ids]
        self._is_forward_env[env_ids] = (
            self._uniform((count,), 0.0, 1.0) <= float(cfg.rel_forward_envs)
        )
        forward_ids = env_ids[self._is_forward_env[env_ids]]
        if forward_ids.numel() > 0:
            self._command[forward_ids, 0] = self._command[forward_ids, 0].abs().clamp(min=0.3)
            self._command[forward_ids, 1:] = 0.0
            self._is_heading_env[forward_ids] = False
            self._is_world_env[forward_ids] = False
        self._is_run_env[env_ids] = False
        if cfg.rel_run_envs > 0:
            self._is_run_env[env_ids] = self._uniform((count,), 0.0, 1.0) <= float(cfg.rel_run_envs)
        run_ids = env_ids[self._is_run_env[env_ids]]
        if run_ids.numel() > 0:
            run_low, run_high = sorted(float(value) for value in cfg.run_velocity_x)
            self._command[run_ids, 0] = self._uniform(
                (int(run_ids.numel()),), max(0.0, run_low), max(0.0, run_high)
            )
            self._command[run_ids, 1:] = 0.0
            self._command_world[run_ids] = self._command[run_ids]
            self._is_heading_env[run_ids] = False
            self._is_world_env[run_ids] = False
        running_allowed = None
        if self.cfg_obj.running_terrain_types:
            running_allowed = running_terrain_allowed_mask(
                self._terrain_types[env_ids],
                self._terrain_levels[env_ids],
                allowed_types=self.cfg_obj.running_terrain_types,
                max_running_level=self.cfg_obj.max_running_terrain_level,
            )
            walking_ids = env_ids[~running_allowed]
            self._command[walking_ids, 0] = self._command[walking_ids, 0].clamp(max=1.2)
            self._is_run_env[walking_ids] = False
        if cfg.rel_turn_in_place_envs > 0.0:
            turn_draw = self._uniform((count,), 0.0, 1.0) <= float(cfg.rel_turn_in_place_envs)
            turn_ids = env_ids[turn_draw & (~self._is_standing_env[env_ids])]
            if turn_ids.numel() > 0:
                self._sample_turn_in_place(turn_ids)
        if not is_reset:
            eligible_mask = prev_standing & (~self._is_standing_env[env_ids])
            if self.collect_training_stats:
                self._step_command_events[0].add_(eligible_mask.sum().to(torch.float32))
            if cfg.stand_exit_turn_in_place_prob > 0.0:
                eligible_ids = env_ids[eligible_mask]
                if eligible_ids.numel() > 0:
                    draw = self._uniform((int(eligible_ids.numel()),), 0.0, 1.0) <= float(cfg.stand_exit_turn_in_place_prob)
                    stand_exit_ids = eligible_ids[draw]
                    if stand_exit_ids.numel() > 0:
                        self._sample_turn_in_place(stand_exit_ids)
                        if self.collect_training_stats:
                            wz = self._command[stand_exit_ids, 2]
                            self._step_command_events[1].add_((wz > 0.0).sum().to(torch.float32))
                            self._step_command_events[2].add_((wz < 0.0).sum().to(torch.float32))
            stand_exit_run_prob = self._effective_stand_exit_run_prob()
            if stand_exit_run_prob > 0.0:
                _, x_max = sorted(float(v) for v in cfg.ranges.lin_vel_x)
                run_lo, _ = sorted(float(v) for v in cfg.stand_exit_run_velocity_x)
                if max(0.0, x_max) >= run_lo:
                    run_eligible_mask = eligible_mask & (~self._is_turn_in_place_env[env_ids])
                    if running_allowed is not None:
                        run_eligible_mask = run_eligible_mask & running_allowed
                    run_eligible_ids = env_ids[run_eligible_mask]
                    if run_eligible_ids.numel() > 0:
                        draw = self._uniform((int(run_eligible_ids.numel()),), 0.0, 1.0) <= stand_exit_run_prob
                        stand_exit_run_ids = run_eligible_ids[draw]
                        if stand_exit_run_ids.numel() > 0:
                            self._sample_stand_exit_run(stand_exit_run_ids)
        low_speed_prob = self._effective_low_speed_straight_prob()
        if low_speed_prob > 0.0:
            eligible_mask = (
                (~self._is_standing_env[env_ids])
                & (~self._is_forward_env[env_ids])
                & (~self._is_run_env[env_ids])
                & (~self._is_turn_in_place_env[env_ids])
            )
            eligible_ids = env_ids[eligible_mask]
            if eligible_ids.numel() > 0:
                draw = self._uniform((int(eligible_ids.numel()),), 0.0, 1.0) <= low_speed_prob
                slow_ids = eligible_ids[draw]
                if slow_ids.numel() > 0:
                    self._sample_low_speed_straight(slow_ids)
        low_speed_mode_prob = self._effective_low_speed_prob()
        if low_speed_mode_prob > 0.0:
            eligible_mask = (
                (~self._is_standing_env[env_ids])
                & (~self._is_forward_env[env_ids])
                & (~self._is_run_env[env_ids])
                & (~self._is_turn_in_place_env[env_ids])
            )
            eligible_ids = env_ids[eligible_mask]
            if eligible_ids.numel() > 0:
                draw = self._uniform((int(eligible_ids.numel()),), 0.0, 1.0) <= low_speed_mode_prob
                low_ids = eligible_ids[draw]
                if low_ids.numel() > 0:
                    self._sample_low_speed_modes(low_ids)
        standing_ids = env_ids[self._is_standing_env[env_ids]]
        if standing_ids.numel() > 0:
            self._command[standing_ids] = 0.0
            self._command_world[standing_ids] = 0.0
            self._is_run_env[standing_ids] = False
            self._is_turn_in_place_env[standing_ids] = False
        if (not is_reset) and self.collect_training_stats:
            se_ids = env_ids[prev_standing & (~self._is_standing_env[env_ids])]
            if se_ids.numel() > 0:
                se_cmd = self._command[se_ids]
                vx_se = se_cmd[:, 0]
                vy_se = se_cmd[:, 1]
                wz_se = se_cmd[:, 2]
                vx0 = vx_se.abs() <= 1.0e-6
                vy0 = vy_se.abs() <= 1.0e-6
                wz0 = wz_se.abs() <= 1.0e-6
                pure_turn_se = vx0 & vy0 & (~wz0)
                self._step_stand_exit_detail_events[0].add_(
                    (pure_turn_se & (wz_se.abs() < 0.45)).sum().to(torch.float32)
                )
                self._step_stand_exit_detail_events[1].add_(
                    (pure_turn_se & (wz_se.abs() >= 0.45)).sum().to(torch.float32)
                )
                self._step_stand_exit_detail_events[2].add_(
                    ((vx_se >= 0.05) & (vx_se <= 0.30) & vy0 & wz0).sum().to(torch.float32)
                )
                self._step_stand_exit_detail_events[3].add_(
                    ((vx_se <= -0.05) & (vx_se >= -0.30) & vy0 & wz0).sum().to(torch.float32)
                )
                self._step_stand_exit_detail_events[4].add_(
                    (vx0 & (vy_se.abs() >= 0.05) & (vy_se.abs() <= 0.30) & wz0).sum().to(torch.float32)
                )
                self._step_stand_exit_detail_events[5].add_(
                    (vx_se > 1.2).sum().to(torch.float32)
                )
                self._step_stand_exit_detail_events[6].add_(
                    ((vx_se > 1.2) & vy0 & wz0).sum().to(torch.float32)
                )
        self._target_command[env_ids] = self._command[env_ids]
        self._command_counter[env_ids] += 1
        if self._cycle_velocity_tracker is not None:
            self._cycle_velocity_tracker.reset(env_ids)
        if (not is_reset) and self._straight_heading_anchor is not None:
            self._straight_heading_anchor.on_command_change(
                env_ids,
                self._heading().index_select(0, env_ids),
            )
        self._update_command_transition_state(
            env_ids,
            is_reset=is_reset,
            prev_standing=prev_standing,
            prev_target=prev_target,
            prev_mode=prev_mode,
        )

    def _compute_commands(self, *, dt: float, env_ids=None) -> None:
        selected = torch.ones_like(self._is_standing_env) if env_ids is None else torch.zeros_like(self._is_standing_env)
        if env_ids is not None:
            selected[env_ids] = True
        dt_selected = torch.as_tensor(dt, dtype=torch.float32, device=self._torch_device) * selected.float()
        standing_selected = selected & self._is_standing_env
        moving_selected = selected & (~self._is_standing_env)
        self._stop_time.add_(dt_selected * standing_selected.float())
        self._stop_time[moving_selected] = 0.0
        if self.cfg_obj.command.source == "external":
            if self._gait_clock is not None:
                feet_down = (self._feet_contact["found"] > 0).all(dim=1)
                self._update_gait_clock_external_snapshot(
                    dt_selected=dt_selected,
                    feet_down=feet_down,
                    env_ids=env_ids,
                )
                self._gait_clock.advance(
                    self._command,
                    dt_selected,
                    intent=self._target_command,
                    feet_down=feet_down,
                    env_ids=env_ids,
                )
            return
        self._command_time_left.sub_(dt_selected)
        resample_ids = torch.nonzero((self._command_time_left <= 0.0) & selected, as_tuple=False).flatten()
        self._resample_commands(resample_ids, is_reset=False)
        cfg = self.cfg_obj.command
        if cfg.heading_command:
            heading = self._heading()
            error = _wrap_to_pi(self._heading_target - heading)
            heading_ids = torch.nonzero(self._is_heading_env & selected, as_tuple=False).flatten()
            if heading_ids.numel() > 0:
                self._command[heading_ids, 2] = (
                    float(cfg.heading_control_stiffness) * error[heading_ids]
                ).clamp(*cfg.ranges.ang_vel_z)
        world_ids = torch.nonzero(self._is_world_env & selected, as_tuple=False).flatten()
        if world_ids.numel() > 0:
            heading = self._heading()[world_ids]
            cosine = torch.cos(heading)
            sine = torch.sin(heading)
            vx = self._command_world[world_ids, 0]
            vy = self._command_world[world_ids, 1]
            self._command[world_ids, 0] = cosine * vx + sine * vy
            self._command[world_ids, 1] = -sine * vx + cosine * vy
        standing_ids = torch.nonzero(self._is_standing_env & selected, as_tuple=False).flatten()
        if standing_ids.numel() > 0:
            self._command[standing_ids] = 0.0
            self._command_world[standing_ids] = 0.0
            self._is_run_env[standing_ids] = False
            self._is_turn_in_place_env[standing_ids] = False
        self._target_command[selected] = self._command[selected]
        if self._gait_clock is not None:
            feet_down = (self._feet_contact["found"] > 0).all(dim=1)
            self._gait_clock.advance(
                self._command,
                dt_selected,
                intent=self._target_command,
                feet_down=feet_down,
                env_ids=env_ids,
            )

    def _heading(self) -> torch.Tensor:
        quaternion = self._arrays["xquat"][:, self._base_body_id]
        forward_world = _quat_apply(quaternion, self._forward_body)
        return torch.atan2(forward_world[:, 1], forward_world[:, 0])

    def _reset_push_timers(self, env_ids: torch.Tensor) -> None:
        if not self.cfg_obj.push_enabled:
            self._push_time_left[env_ids] = float("inf")
            return
        self._push_time_left[env_ids] = self._sample_uniform(
            (int(env_ids.numel()),), *self.cfg_obj.push_interval_range_s)

    def _apply_pushes(self) -> None:
        if not self.cfg_obj.push_enabled:
            return
        self._push_time_left.sub_(self.step_dt)
        env_ids = torch.nonzero(self._push_time_left < 1.e-6, as_tuple=False).flatten()
        if env_ids.numel() == 0:
            return
        if self.cfg_obj.push_mode != "velocity":
            raise NotImplementedError("locomotion Warp pushes use velocity mode")
        # Interval events sample their next deadline before their velocity kick.
        self._reset_push_timers(env_ids)
        linear, angular = self._root_link_velocity_world()
        velocity = torch.cat((linear[env_ids], angular[env_ids]), dim=-1)
        ranges = torch.tensor([self.cfg_obj.push_velocity_ranges.get(name, (0., 0.))
            for name in ("x", "y", "z", "roll", "pitch", "yaw")], device=self._torch_device)
        velocity += self._sample_uniform(velocity.shape, ranges[:, 0], ranges[:, 1])
        quaternion = self._arrays["qpos"][env_ids, 3:7]
        self._arrays["qvel"][env_ids, :3] = velocity[:, :3]
        self._arrays["qvel"][env_ids, 3:6] = _quat_apply_inverse(quaternion, velocity[:, 3:])
        self._push_count[env_ids] += 1

    def _refresh_foot_contacts(self):
        if self._singleton_feet:
            for name in ("found", "force"):
                self._feet_contact[name].copy_(self._raw_feet_contact[name])
            return
        self._feet_contact["found"].zero_().scatter_add_(1, self._foot_shape_index.expand(self.num_envs, -1), self._raw_feet_contact["found"].float())
        self._feet_contact["force"].zero_().scatter_add_(1, self._foot_shape_index[None, :, None].expand(self.num_envs, -1, 3), self._raw_feet_contact["force"])

    def _update_contact_state_substep(self) -> None:
        # Called once per physics substep. Float32 clock subtraction loses
        # precision during long episodes and can miss the first-contact window.
        elapsed = self.physics_dt
        self._refresh_foot_contacts()
        in_contact = self._feet_contact["found"] > 0
        first_contact = (self._current_air_time > 0.0) & in_contact
        first_detached = (self._current_contact_time > 0.0) & ~in_contact
        self._last_air_time.copy_(
            torch.where(
                first_contact,
                self._current_air_time + elapsed,
                self._last_air_time,
            )
        )
        self._current_air_time.copy_(
            torch.where(
                ~in_contact,
                self._current_air_time + elapsed,
                torch.zeros_like(self._current_air_time),
            )
        )
        self._last_contact_time.copy_(
            torch.where(
                first_detached,
                self._current_contact_time + elapsed,
                self._last_contact_time,
            )
        )
        self._current_contact_time.copy_(
            torch.where(
                in_contact,
                self._current_contact_time + elapsed,
                torch.zeros_like(self._current_contact_time),
            )
        )
        debounce_s = float(self.cfg_obj.rewards.stepping_gate_debounce_s)
        if debounce_s > 0.0:
            keep_contact = in_contact | (
                (self._stepping_gate_contact_time > 0.0)
                & (self._current_air_time + 1.0e-6 < debounce_s)
            )
            self._stepping_gate_contact_time.copy_(
                torch.where(
                    keep_contact,
                    self._stepping_gate_contact_time + elapsed,
                    torch.zeros_like(self._stepping_gate_contact_time),
                )
            )
        cursor = self._contact_history_cursor
        for name, values in self._collision_contacts.items():
            self._contact_histories[name][:, :, cursor, :].copy_(values["force"])
        self._contact_history_cursor = (cursor + 1) % _CONTACT_HISTORY_LENGTH

    def _root_link_velocity_world(self) -> tuple[torch.Tensor, torch.Tensor]:
        position = self._arrays["xpos"][:, self._base_body_id]
        subtree_com = self._arrays["subtree_com"][:, self._base_body_id]
        cvel = self._arrays["cvel"][:, self._base_body_id]
        angular = cvel[:, :3]
        linear = cvel[:, 3:6] - torch.cross(
            angular, subtree_com - position, dim=-1
        )
        return linear, angular

    def _root_velocity_body(self) -> tuple[torch.Tensor, torch.Tensor]:
        linear_world, angular_world = self._root_link_velocity_world()
        quaternion = self._arrays["xquat"][:, self._base_body_id]
        return (
            _quat_apply_inverse(quaternion, linear_world),
            _quat_apply_inverse(quaternion, angular_world),
        )

    def _foot_velocity_world(self) -> torch.Tensor:
        position = self._arrays["site_xpos"].index_select(1, self._site_ids)
        cvel = self._arrays["cvel"].index_select(1, self._site_body_ids)
        subtree_com = self._arrays["subtree_com"][:, self._base_body_id].unsqueeze(1)
        angular = cvel[..., :3]
        return cvel[..., 3:6] - torch.cross(
            angular, subtree_com - position, dim=-1
        )

    def _update_raycast_outputs(self) -> None:
        terrain = self.provider.raycast_sensor("terrain_scan")
        frame_z = terrain["frame_pos_w"][:, 0, 2:3]
        hit_z = terrain["hit_pos_w"][..., 2]
        heights = frame_z - hit_z
        self._terrain_scan_height.copy_(
            torch.where(
                terrain["distances"] < 0.0,
                torch.full_like(heights, self._scan_max_distance),
                heights,
            )
        )

        feet = self.provider.raycast_sensor("foot_height_scan")
        frame_count = int(feet["num_frames"])
        rays_per_frame = int(feet["num_rays_per_frame"])
        frame_z = feet["frame_pos_w"][..., 2]
        hit_z = feet["hit_pos_w"][..., 2].view(
            self.num_envs, frame_count, rays_per_frame
        )
        heights = frame_z.unsqueeze(-1) - hit_z
        distances = feet["distances"].view(
            self.num_envs, frame_count, rays_per_frame
        )
        normal_z = feet["normals_w"][..., 2].view(
            self.num_envs, frame_count, rays_per_frame
        )
        backface = (distances >= 0.0) & (normal_z < 0.0)
        heights = torch.where(backface, torch.zeros_like(heights), heights)
        miss = distances < 0.0
        all_miss = miss.all(dim=-1, keepdim=True).expand_as(miss)
        fallback = frame_z.unsqueeze(-1).clamp(0.0, 1.0).expand_as(heights)
        miss_value = torch.where(all_miss, fallback, torch.ones_like(heights))
        heights = torch.where(miss, miss_value, heights)
        self._foot_height.copy_(heights.min(dim=-1).values)

    def _terrain_normal_world(self) -> torch.Tensor:
        sensor = self.provider.raycast_sensor("terrain_scan")
        points = sensor["hit_pos_w"]
        valid = sensor["distances"] >= 0.0
        if self._terrain_normal_indices is not None:
            points = points.index_select(1, self._terrain_normal_indices)
            valid = valid.index_select(1, self._terrain_normal_indices)
        count = valid.sum(dim=1)
        weights = valid.float().unsqueeze(-1)
        centroid = (points * weights).sum(dim=1) / count.clamp(min=1).float().unsqueeze(-1)
        centered = (points - centroid.unsqueeze(1)) * weights
        covariance = torch.einsum("bni,bnj->bij", centered, centered)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        normal = eigenvectors[:, :, 0]
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp(min=1.0e-8)
        normal = torch.where((normal[:, 2] < 0.0).unsqueeze(-1), -normal, normal)
        epsilon = torch.finfo(eigenvalues.dtype).eps
        plane_like = eigenvalues[:, 0] / eigenvalues[:, 1].clamp(min=epsilon) < 0.1
        has_spread = eigenvalues[:, 1] > eigenvalues[:, 2].clamp(min=epsilon) * 1.0e-6
        reliable = (count >= 3) & plane_like & has_spread
        return torch.where(reliable.unsqueeze(-1), normal, self._terrain_up_world)

    def _compute_terminations(self) -> None:
        illegal_cfg = self.cfg_obj.illegal_contact
        if illegal_cfg.enabled and illegal_cfg.terminate_on_thigh:
            force_history = self._contact_histories["thigh_ground_touch"]
            illegal = (
                torch.linalg.vector_norm(force_history, dim=-1)
                > float(illegal_cfg.ground_force_threshold)
            ).any(dim=-1).any(dim=-1)
        else:
            illegal = torch.zeros_like(self._terminated)
        quat = self._arrays["xquat"][:, self._base_body_id]
        gravity_z = -(1. - 2. * (quat[:, 1].square() + quat[:, 2].square()))
        trunk = torch.zeros_like(illegal)
        if "trunk_ground_touch" in self._contact_histories:
            force = self._contact_histories["trunk_ground_touch"]
            trunk = (torch.linalg.vector_norm(force, dim=-1) > illegal_cfg.ground_force_threshold).flatten(1).any(1)
        illegal = locomotion_failure_mask(gravity_z, self._terrain_scan_height[:, self._height_scan_dim // 2],
            illegal, trunk, fall_angle=self.cfg_obj.fall_angle, min_clearance=self.cfg_obj.min_base_clearance,
            terminate_on_trunk=illegal_cfg.terminate_on_trunk_contact)
        self._terminated.copy_(illegal)

        if self.cfg_obj.terrain_out_of_bounds:
            position = self._arrays["xpos"][:, self._base_body_id, :2]
            limit_x, limit_y = self._terrain_grid.bounds_limits(
                self.cfg_obj.terrain_distance_buffer,
                require_finite=False,
            )
            self._terrain_out.copy_(
                (position[:, 0].abs() > limit_x) | (position[:, 1].abs() > limit_y)
            )
        else:
            self._terrain_out.zero_()
        self._truncated.copy_(
            (self.episode_length_buf >= self.max_episode_length) | self._terrain_out
        )

    def _compute_rewards(self) -> None:
        reward_cfg = self.cfg_obj.rewards
        linear_body, angular_body = self._root_velocity_body()
        _, angular_world = self._root_link_velocity_world()
        quaternion = self._arrays["xquat"][:, self._base_body_id]
        joint_position = self._arrays["qpos"].index_select(1, self._joint_qpos_ids)
        difference = joint_position - self._default_joint_pos.unsqueeze(0)
        command_speed = torch.linalg.vector_norm(self._command[:, :2], dim=1) + self._command[:, 2].abs()
        active = (command_speed > float(reward_cfg.command_threshold)).float()

        linear_error = (
            (self._command[:, :2] - linear_body[:, :2]).square().sum(dim=1)
            + linear_body[:, 2].square()
        )
        angular_error = (
            (self._command[:, 2] - angular_body[:, 2]).square()
            + angular_body[:, :2].square().sum(dim=1)
        )
        terrain_normal = self._terrain_normal_world() if reward_cfg.upright_reference == "terrain" else self._terrain_up_world
        terrain_up_body = _quat_apply_inverse(self._arrays["xquat"][:, self._torso_body_id], terrain_normal)
        upright_error = terrain_up_body[:, :2].square().sum(dim=1)
        pose_std = torch.where(
            (command_speed < float(reward_cfg.pose_walking_threshold)).unsqueeze(-1),
            self._pose_std_standing,
            torch.where(
                (command_speed < float(reward_cfg.pose_running_threshold)).unsqueeze(-1),
                self._pose_std_walking,
                self._pose_std_running,
            ),
        )
        pose_error = (difference.square() / pose_std.square()).mean(dim=1)

        factor = float(reward_cfg.soft_joint_pos_limit_factor)
        midpoint = 0.5 * (self._joint_limits[:, 0] + self._joint_limits[:, 1])
        half_range = 0.5 * (self._joint_limits[:, 1] - self._joint_limits[:, 0]) * factor
        soft_lower = midpoint - half_range
        soft_upper = midpoint + half_range
        joint_limit_cost = (
            (soft_lower.unsqueeze(0) - joint_position).clamp(min=0.0)
            + (joint_position - soft_upper.unsqueeze(0)).clamp(min=0.0)
        ).sum(dim=1)
        action_rate = (self._action - self._previous_action).square().sum(dim=1)

        foot_found = self._feet_contact["found"] > 0
        foot_force = self._feet_contact["force"]
        foot_velocity = self._foot_velocity_world()
        foot_speed_xy = torch.linalg.vector_norm(foot_velocity[..., :2], dim=-1)
        foot_clearance = (
            (self._foot_height - float(reward_cfg.foot_clearance_target_height)).abs()
            * foot_speed_xy
        ).sum(dim=1) * active
        self._foot_peak_height.copy_(
            torch.where(
                ~foot_found,
                torch.maximum(self._foot_peak_height, self._foot_height),
                self._foot_peak_height,
            )
        )
        first_contact = (self._current_contact_time > 0.0) & (
            self._current_contact_time < self.step_dt + 1.0e-6
        )
        swing_error = self._foot_peak_height / max(
            float(reward_cfg.foot_clearance_target_height), 1.0e-6
        ) - 1.0
        swing_height = (swing_error.square() * first_contact.float()).sum(dim=1) * active
        if getattr(self, "collect_training_stats", False):
            from .ops.training_log import (
                command_band_statistics,
                command_step_statistics,
                exact_low_speed_mode_statistics,
                step_statistics,
            )
            self._training_step_metrics = step_statistics(
                torch, momentum=self._arrays["sensordata"][:, self._sensor_slices[2]],
                foot_velocity=foot_velocity, contact=foot_found, first_contact=first_contact,
                peak_height=self._foot_peak_height, foot_force=foot_force,
                linear_velocity=linear_body, angular_velocity=angular_body, command=self._command)
            self._training_command_metrics = command_step_statistics(torch, command=self._command)
            self._training_command_band_sums = command_band_statistics(torch, command=self._command)
            self._training_exact_low_speed = exact_low_speed_mode_statistics(torch, command=self._command)
        self._foot_peak_height.copy_(
            torch.where(first_contact, torch.zeros_like(self._foot_peak_height), self._foot_peak_height)
        )
        foot_slip = (
            foot_speed_xy.square() * foot_found.float()
        ).sum(dim=1) * active
        landing = (
            torch.linalg.vector_norm(foot_force, dim=-1) * first_contact.float()
        ).sum(dim=1) * active
        air_time = (
            (self._current_air_time > 0.05)
            & (self._current_air_time < 0.5)
        ).float().sum(dim=1)
        air_time *= (command_speed > 0.5).float()

        collision_costs = {
            name: (
                torch.linalg.vector_norm(history, dim=-1)
                > float(self.cfg_obj.illegal_contact.self_collision_force_threshold)
            ).any(dim=1).sum(dim=-1).float()
            for name, history in self._contact_histories.items()
        }

        terms = self._reward_terms
        terms.zero_()
        stepping_gate = None
        self._training_stepping_gate_sums = None
        if reward_cfg.stepping_gate_time is not None:
            debounce_active = (
                reward_cfg.stepping_gate_debounce_s > 0.0
                and (
                    reward_cfg.stepping_gate_debounce_start_step <= 0
                    or self.common_step_counter > reward_cfg.stepping_gate_debounce_start_step
                )
            )
            gate_contact_time = (
                self._stepping_gate_contact_time if debounce_active else self._current_contact_time
            )
            stepping_gate = stepping_gate_factor(
                torch,
                command=self._command,
                foot_contact_time=gate_contact_time,
                gate_time=reward_cfg.stepping_gate_time,
                min_command=reward_cfg.stepping_gate_min_command,
                max_command=reward_cfg.stepping_gate_max_command,
            )
            if getattr(self, "collect_training_stats", False):
                from .ops.training_log import stepping_gate_statistics
                self._training_stepping_gate_sums = stepping_gate_statistics(
                    torch,
                    command=self._command,
                    foot_contact_time=gate_contact_time,
                    gate_time=reward_cfg.stepping_gate_time,
                    min_command=reward_cfg.stepping_gate_min_command,
                    max_command=reward_cfg.stepping_gate_max_command,
                    stepping_gate=stepping_gate,
                )
        linear_tracking = torch.exp(-linear_error / max(float(reward_cfg.lin_vel_std)**2,1.e-6))
        ang_std2 = max(float(reward_cfg.ang_vel_std) ** 2, 1.0e-6)
        if reward_cfg.yaw_vel_std is None:
            yaw_tracking = torch.exp(-angular_error / ang_std2)
        else:
            yaw_std2 = max(float(reward_cfg.yaw_vel_std) ** 2, 1.0e-6)
            roll_pitch_error = angular_body[:, :2].square().sum(dim=1)
            yaw_error = (self._command[:, 2] - angular_body[:, 2]).square()
            yaw_tracking = torch.exp(-(roll_pitch_error / ang_std2 + yaw_error / yaw_std2))
        if stepping_gate is not None:
            linear_tracking = linear_tracking * stepping_gate
            yaw_tracking = yaw_tracking * stepping_gate
        terms[:,0] = self._reward_weights[0] * linear_tracking
        terms[:,1] = self._reward_weights[1] * yaw_tracking
        self._training_pure_turn_tracking = None
        if getattr(self, "collect_training_stats", False):
            from .ops.training_log import pure_turn_tracking_statistics
            self._training_pure_turn_tracking = pure_turn_tracking_statistics(
                torch,
                command=self._command,
                angular_velocity_body=angular_body,
                track_angular_reward=terms[:, 1],
            )
        terms[:, 2] = self._reward_weights[2] * torch.exp(
            -upright_error / max(float(reward_cfg.upright_std) ** 2, 1.0e-6)
        )
        terms[:, 3] = self._reward_weights[3] * torch.exp(-pose_error)
        torso_ang = self._arrays["cvel"][:, self._torso_body_id, :3]
        terms[:, 4] = self._reward_weights[4] * torso_ang[:, :2].square().sum(dim=1)
        terms[:, 5] = self._reward_weights[5] * self._arrays["sensordata"][:, self._sensor_slices[2]].square().sum(dim=1)
        terms[:, 6] = self._reward_weights[6] * joint_limit_cost
        terms[:, 7] = self._reward_weights[7] * action_rate
        terms[:, 8] = self._reward_weights[8] * air_time
        terms[:, 9] = self._reward_weights[9] * foot_clearance
        terms[:, 10] = self._reward_weights[10] * swing_height
        terms[:, 11] = self._reward_weights[11] * foot_slip
        terms[:, 12] = self._reward_weights[12] * landing
        terms[:, 13] = self._reward_weights[13] * collision_costs["self_collision"]
        terms[:, 14] = self._reward_weights[14] * collision_costs.get("shank_ground_touch", 0.)
        terms[:, 15] = self._reward_weights[15] * collision_costs.get("trunk_ground_touch", 0.)
        if "run_progress" in self._reward_term_names:
            progress_index = self._reward_term_names.index("run_progress")
            run_progress = (
                linear_body[:, 0] / self._command[:, 0].clamp(min=0.1)
            ).clamp(min=0.0, max=1.0) * self._is_run_env.float()
            terms[:, progress_index] = (
                self._reward_weights[progress_index] * run_progress
            )
        if "bound_gait" in self._reward_term_names:
            gait_index = self._reward_term_names.index("bound_gait")
            gait_score = _bound_gait_score_torch(
                foot_found,
                foot_velocity,
                self._foot_height,
                self._action,
                linear_body[:, 0],
                self._command[:, 0],
                self._is_run_env,
                foot_indices=self._gait_foot_indices,
                joint_indices=self._gait_joint_indices,
                motion_std=reward_cfg.bound_gait_motion_std,
                action_std=reward_cfg.bound_gait_action_std,
                height_sync_std=reward_cfg.bound_gait_height_sync_std,
                height_separation_std=reward_cfg.bound_gait_height_separation_std,
                trot_penalty=reward_cfg.bound_gait_trot_penalty,
            )
            terms[:, gait_index] = self._reward_weights[gait_index] * gait_score
        if "track_velocity_low_speed" in self._reward_term_names:
            low_speed_index = self._reward_term_names.index("track_velocity_low_speed")
            low_speed_kernel = low_speed_velocity_tracking_kernel(
                torch,
                command=self._command,
                linear_velocity_body=linear_body,
                angular_velocity_body=angular_body,
                lin_std=reward_cfg.low_speed_lin_vel_std,
                yaw_std=reward_cfg.low_speed_ang_vel_std,
                min_command=reward_cfg.low_speed_min_command,
                max_command=reward_cfg.low_speed_max_command,
                combine=reward_cfg.low_speed_combine,
            )
            if stepping_gate is not None:
                low_speed_kernel = low_speed_kernel * stepping_gate
            terms[:, low_speed_index] = (
                self._reward_weights[low_speed_index] * low_speed_kernel
            )
            if getattr(self, "collect_training_stats", False):
                from .ops.training_log import low_speed_kernel_statistics
                self._training_low_speed_sums, self._training_low_speed_max = (
                    low_speed_kernel_statistics(
                        torch,
                        command=self._command,
                        kernel=low_speed_kernel,
                        min_command=reward_cfg.low_speed_min_command,
                        max_command=reward_cfg.low_speed_max_command,
                    )
                )
        self._training_run_launch_clock_sums = None
        if "gait_contact_match" in self._reward_term_names and self._gait_clock is not None:
            gait_match_index = self._reward_term_names.index("gait_contact_match")
            gait_weight, gait_swing, gait_progress = self._gait_clock.schedule()
            use_debounced = (
                bool(reward_cfg.gait_contact_use_debounced)
                and reward_cfg.stepping_gate_debounce_s > 0.0
                and (
                    reward_cfg.stepping_gate_debounce_start_step <= 0
                    or self.common_step_counter > reward_cfg.stepping_gate_debounce_start_step
                )
            )
            match_contact_time = (
                self._stepping_gate_contact_time if use_debounced else self._current_contact_time
            )
            gait_match = gait_contact_match_reward(
                torch,
                foot_contact_time=match_contact_time,
                weight=gait_weight,
                swing=gait_swing,
                progress=gait_progress,
                stance_lift_penalty=reward_cfg.gait_stance_lift_penalty,
                swing_contact_penalty=reward_cfg.gait_swing_contact_penalty,
                swing_contact_grace=reward_cfg.gait_swing_contact_grace,
            )
            weighted_gait_match = self._reward_weights[gait_match_index] * gait_match
            terms[:, gait_match_index] = weighted_gait_match
            if getattr(self, "collect_training_stats", False):
                launch_f = (self._gait_clock.run_launch_remaining > 1.0e-6).to(torch.float32)
                total_f = torch.as_tensor(
                    float(self.num_envs), device=self._torch_device, dtype=torch.float32
                )
                run_thr = self.cfg_obj.gait_clock.run_speed
                vx_gt_run = (
                    (self._command[:, 0] > float(run_thr)).to(torch.float32).sum()
                    if run_thr is not None
                    else torch.zeros((), device=self._torch_device, dtype=torch.float32)
                )
                self._training_run_launch_clock_sums = torch.stack((
                    total_f,
                    vx_gt_run,
                    launch_f.sum(),
                    (weighted_gait_match * launch_f).sum(),
                    weighted_gait_match.sum(),
                    (gait_match * launch_f).sum(),
                ))
        self._training_turn_anchor_sums = None
        if (
            "turn_in_place_anchor" in self._reward_term_names
            and self._turn_in_place_anchor is not None
        ):
            anchor_index = self._reward_term_names.index("turn_in_place_anchor")
            anchor_active = (
                reward_cfg.turn_in_place_anchor_start_step <= 0
                or self.common_step_counter > reward_cfg.turn_in_place_anchor_start_step
            )
            anchor_excess, anchor_stats = self._turn_in_place_anchor.step(
                self._command,
                self._arrays["xpos"][:, self._base_body_id, :2],
                step_dt=self.step_dt,
                deadband=reward_cfg.turn_in_place_anchor_deadband,
                saturation=reward_cfg.turn_in_place_anchor_saturation,
                braking_time=reward_cfg.turn_in_place_anchor_braking_time,
                min_command=reward_cfg.turn_in_place_anchor_min_command,
                collect_stats=bool(getattr(self, "collect_training_stats", False)) and anchor_active,
            )
            if anchor_active:
                terms[:, anchor_index] = self._reward_weights[anchor_index] * anchor_excess
                self._training_turn_anchor_sums = anchor_stats
            else:
                terms[:, anchor_index] = 0.0
                self._training_turn_anchor_sums = None
        self._training_heading_anchor_sums = None
        if (
            "straight_heading_anchor" in self._reward_term_names
            and self._straight_heading_anchor is not None
        ):
            h_anchor_index = self._reward_term_names.index("straight_heading_anchor")
            h_anchor_active = (
                reward_cfg.straight_heading_anchor_start_step <= 0
                or self.common_step_counter > reward_cfg.straight_heading_anchor_start_step
            )
            h_anchor_excess, h_anchor_stats = self._straight_heading_anchor.step(
                self._command,
                self._heading(),
                is_heading_env=self._is_heading_env,
                step_dt=self.step_dt,
                deadband=reward_cfg.straight_heading_anchor_deadband,
                saturation=reward_cfg.straight_heading_anchor_saturation,
                settling_time=reward_cfg.straight_heading_anchor_settling_time,
                min_command=reward_cfg.straight_heading_anchor_min_command,
                collect_stats=bool(getattr(self, "collect_training_stats", False)) and h_anchor_active,
            )
            if h_anchor_active:
                terms[:, h_anchor_index] = self._reward_weights[h_anchor_index] * h_anchor_excess
                self._training_heading_anchor_sums = h_anchor_stats
            else:
                terms[:, h_anchor_index] = 0.0
                self._training_heading_anchor_sums = None
        self._training_turn_in_place_sums = None
        if "track_turn_in_place" in self._reward_term_names:
            turn_index = self._reward_term_names.index("track_turn_in_place")
            turn_kernel = turn_in_place_velocity_tracking_kernel(
                torch,
                command=self._command,
                linear_velocity_body=linear_body,
                angular_velocity_body=angular_body,
                lin_std=reward_cfg.turn_in_place_lin_vel_std,
                yaw_std=reward_cfg.turn_in_place_ang_vel_std,
                min_command=reward_cfg.turn_in_place_min_command,
                max_command=reward_cfg.turn_in_place_max_command,
                combine=reward_cfg.turn_in_place_combine,
            )
            if stepping_gate is not None:
                turn_kernel = turn_kernel * stepping_gate
            terms[:, turn_index] = self._reward_weights[turn_index] * turn_kernel
            if getattr(self, "collect_training_stats", False):
                from .ops.training_log import turn_in_place_kernel_statistics
                self._training_turn_in_place_sums = turn_in_place_kernel_statistics(
                    torch,
                    command=self._command,
                    linear_velocity_body=linear_body,
                    kernel=turn_kernel,
                    min_command=reward_cfg.turn_in_place_min_command,
                    max_command=reward_cfg.turn_in_place_max_command,
                )
        self._training_cycle_mean_sums = None
        if (
            "track_velocity_cycle_mean" in self._reward_term_names
            and self._cycle_velocity_tracker is not None
        ):
            cyc_index = self._reward_term_names.index("track_velocity_cycle_mean")
            cyc_kernel, cyc_stats = self._cycle_velocity_tracker.step(
                self._command,
                linear_body,
                angular_body,
                step_dt=self.step_dt,
                clock_frequency=self._gait_clock.frequency if self._gait_clock is not None else None,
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
                is_heading_env=self._is_heading_env,
                collect_stats=bool(getattr(self, "collect_training_stats", False)),
            )
            terms[:, cyc_index] = self._reward_weights[cyc_index] * cyc_kernel
            self._training_cycle_mean_sums = cyc_stats
        self._training_low_speed_straight = None
        self._training_low_speed_straight_signed = None
        if getattr(self, "collect_training_stats", False):
            from .ops.training_log import (
                low_speed_straight_signed_statistics,
                low_speed_straight_statistics,
            )
            self._training_low_speed_straight = low_speed_straight_statistics(
                torch, command=self._command
            )
            self._training_low_speed_straight_signed = low_speed_straight_signed_statistics(
                torch, command=self._command
            )
        # Match mjlab RewardManager: sanitize each weighted, dt-scaled term.
        terms.mul_(self.step_dt)
        torch.nan_to_num(terms, nan=0.0, posinf=0.0, neginf=0.0, out=terms)
        self._reward.copy_(terms.sum(dim=1))
        terms.div_(self.step_dt)
        self._episode_returns.add_(self._reward)

    def _compute_observations(self, *, add_noise: bool = True) -> None:
        self._observation_buffer_index = (self._observation_buffer_index + 1) % len(self._actor_obs_buffers)
        self._actor_obs = self._actor_obs_buffers[self._observation_buffer_index]
        self._critic_obs = self._critic_obs_buffers[self._observation_buffer_index]
        sensordata = self._arrays["sensordata"]
        base_linear_velocity = sensordata[:, self._sensor_slices[0]]
        base_angular_velocity = sensordata[:, self._sensor_slices[1]]
        quaternion = self._arrays["xquat"][:, self._base_body_id]
        projected_gravity = _quat_apply_inverse(quaternion, self._gravity_world)
        joint_position = self._arrays["qpos"].index_select(1, self._joint_qpos_ids)
        joint_velocity = self._arrays["qvel"].index_select(1, self._joint_dof_ids)
        joint_pos_rel = joint_position - self._default_joint_pos.unsqueeze(0)
        scaled_height = None
        if "height_scan" in self._actor_obs_slices or "height_scan" in self._critic_obs_slices:
            scaled_height = (
                self._terrain_scan_height
                / max(float(self.cfg_obj.observations.terrain_scan_max_distance), 1.0e-6)
            )

        actor = self._actor_obs
        if "base_lin_vel_b" in self._actor_obs_slices:
            actor[:, self._actor_obs_slices["base_lin_vel_b"]].copy_(base_linear_velocity)
        actor[:, self._actor_obs_slices["base_ang_vel_b"]].copy_(base_angular_velocity)
        actor[:, self._actor_obs_slices["projected_gravity"]].copy_(projected_gravity)
        actor[:, self._actor_obs_slices["joint_pos_rel"]].copy_(joint_pos_rel)
        actor[:, self._actor_obs_slices["joint_vel"]].copy_(joint_velocity)
        actor[:, self._actor_obs_slices["last_action"]].copy_(self._action)
        actor[:, self._actor_obs_slices["command"]].copy_(self._command)
        gait_clock_obs = self._gait_clock.observation() if self._gait_clock is not None else None
        if "gait_clock" in self._actor_obs_slices and gait_clock_obs is not None:
            actor[:, self._actor_obs_slices["gait_clock"]].copy_(gait_clock_obs)
        if "height_scan" in self._actor_obs_slices and scaled_height is not None:
            actor[:, self._actor_obs_slices["height_scan"]].copy_(scaled_height)

        critic = self._critic_obs
        critic[:, self._critic_obs_slices["base_lin_vel_b"]].copy_(base_linear_velocity)
        critic[:, self._critic_obs_slices["base_ang_vel_b"]].copy_(base_angular_velocity)
        critic[:, self._critic_obs_slices["projected_gravity"]].copy_(projected_gravity)
        critic[:, self._critic_obs_slices["joint_pos_rel"]].copy_(joint_pos_rel)
        critic[:, self._critic_obs_slices["joint_vel"]].copy_(joint_velocity)
        critic[:, self._critic_obs_slices["last_action"]].copy_(self._action)
        critic[:, self._critic_obs_slices["command"]].copy_(self._command)
        if "gait_clock" in self._critic_obs_slices and gait_clock_obs is not None:
            critic[:, self._critic_obs_slices["gait_clock"]].copy_(gait_clock_obs)
        if "height_scan" in self._critic_obs_slices and scaled_height is not None:
            critic[:, self._critic_obs_slices["height_scan"]].copy_(scaled_height)
        critic[:, self._critic_obs_slices["foot_height"]].copy_(self._foot_height)
        critic[:, self._critic_obs_slices["foot_air_time"]].copy_(self._current_air_time)
        critic[:, self._critic_obs_slices["foot_contact"]].copy_(
            (self._feet_contact["found"] > 0).float()
        )
        contact_force = self._feet_contact["force"].flatten(start_dim=1)
        critic[:, self._critic_obs_slices["foot_contact_forces_log"]].copy_(
            torch.sign(contact_force) * torch.log1p(contact_force.abs())
        )
        actor[:, self._actor_obs_slices["joint_pos_rel"]].add_(self._encoder_bias)
        if add_noise and self.cfg_obj.observations.actor_noise:
            self._apply_actor_noise()
        if hasattr(self, "_state"):
            self._state.obs = self._observation_views[self._observation_buffer_index]

    def _apply_actor_noise(self, env_ids=None) -> None:
        rows = slice(None) if env_ids is None else env_ids
        ranges = self.cfg_obj.observations.actor_noise_ranges
        for field_name, noise_key in (
            ("base_lin_vel_b", "base_lin_vel"),
            ("base_ang_vel_b", "base_ang_vel"),
            ("projected_gravity", "projected_gravity"),
            ("joint_pos_rel", "joint_pos"),
            ("joint_vel", "joint_vel"),
        ):
            section = self._actor_obs_slices.get(field_name)
            if section is None:
                continue
            low, high = ranges[noise_key]
            values = self._actor_obs[rows, section]
            self._actor_obs[rows, section] = values + self._sample_uniform(values.shape, low, high)
        height_section = self._actor_obs_slices.get("height_scan")
        if height_section is not None:
            low, high = ranges["height_scan"]
            scale = max(float(self.cfg_obj.observations.terrain_scan_max_distance), 1.0e-6)
            # Noise is applied in metres before scaling, as in the sensor term.
            noise = self._sample_uniform(self._actor_obs[rows, height_section].shape, low, high)
            self._actor_obs[rows, height_section] = (self._terrain_scan_height[rows] + noise) / scale

    def _make_step_info(
        self,
        reset_reason: torch.Tensor,
        time_outs: torch.Tensor,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "steps": self.episode_length_buf,
            "time_outs": time_outs,
            "reset_reason": reset_reason,
        }
        if not self.collect_step_extras:
            return info
        linear_body, _ = self._root_velocity_body()
        velocity_error = torch.linalg.vector_norm(
            self._command[:, :2] - linear_body[:, :2], dim=1
        )
        foot_found = self._feet_contact["found"] > 0
        foot_velocity = self._foot_velocity_world()
        foot_slip = (
            torch.linalg.vector_norm(foot_velocity[..., :2], dim=-1).square()
            * foot_found.float()
        ).sum(dim=1)
        terrain_normal = self._terrain_normal_world()
        terrain_up_body = _quat_apply_inverse(
            self._arrays["xquat"][:, self._base_body_id], terrain_normal
        )
        terrain_normal_error = terrain_up_body[:, :2].square().sum(dim=1)
        log = {
            "/velocity/terrain_level": self._terrain_levels.float().mean(),
            "/velocity/velocity_error": velocity_error.mean(),
            "/velocity/foot_clearance": self._foot_height.mean(),
            "/velocity/foot_contact_ratio": foot_found.float().mean(),
            "/velocity/foot_slip": foot_slip.mean(),
            "/velocity/terrain_normal_error": terrain_normal_error.mean(),
            "/velocity/encoder_bias_abs": self._encoder_bias.abs().mean(),
            "/velocity/push_count": self._push_count.float().mean(),
            "/velocity/command_stage": torch.tensor(
                float(self._current_command_stage), device=self._torch_device
            ),
            "/velocity/run_command_stage": torch.tensor(
                float(self._current_run_command_stage), device=self._torch_device
            ),
            "/velocity/reset_reason": reset_reason.float().mean(),
            "/velocity/command_speed": torch.linalg.vector_norm(
                self._command[:, :2], dim=1
            ).mean(),
            "/velocity/command_yaw_abs": self._command[:, 2].abs().mean(),
            "/velocity/base_clearance": self._arrays["xpos"][:, self._base_body_id, 2].mean(),
            "/velocity/command_vx": self._command[:, 0].mean(),
            "/velocity/command_vy": self._command[:, 1].mean(),
            "/velocity/command_yaw": self._command[:, 2].mean(),
            "/velocity/run_env_ratio": self._is_run_env.float().mean(),
        }
        terrain_level_sums = torch.zeros(
            self._spawn_cols, dtype=torch.float32, device=self._torch_device
        )
        terrain_level_sums.scatter_add_(
            0, self._terrain_types, self._terrain_levels.float()
        )
        terrain_type_counts = torch.bincount(
            self._terrain_types, minlength=self._spawn_cols
        ).clamp(min=1)
        terrain_level_means = terrain_level_sums / terrain_type_counts
        sub_terrains = self._terrain_config.get("sub_terrains", [])
        for index in range(self._spawn_cols):
            entry = sub_terrains[index] if index < len(sub_terrains) else None
            name = (
                str(entry.get("name", f"type_{index}"))
                if isinstance(entry, Mapping)
                else f"type_{index}"
            )
            log[f"/velocity/terrain_level/{name}"] = terrain_level_means[index]
        for index, name in enumerate(self._reward_term_names):
            log[f"reward/{name}"] = self._reward_terms[:, index].mean()
        info["log"] = log
        info["reward_terms"] = {
            name: self._reward_terms[:, index]
            for index, name in enumerate(self._reward_term_names)
        }
        return info

    def last_step_profile_ms(self) -> dict[str, float]:
        return dict(self._last_step_profile_ms)

    def memory_profile(self) -> dict[str, Any]:
        return {
            "backend": "mujoco-warp",
            "device": self.device,
            "graph_capture": self.provider.capabilities.graph_capture,
            "nconmax": self.provider.capacities["nconmax"],
            "njmax": self.provider.capacities["njmax"],
            "torch_allocated_bytes": int(torch.cuda.memory_allocated(self._torch_device)),
            "torch_reserved_bytes": int(torch.cuda.memory_reserved(self._torch_device)),
        }


__all__ = ["WarpVelocityEnv"]
