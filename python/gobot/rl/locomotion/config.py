"""Typed scene, robot and velocity-task configuration; no backend handles."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal, Mapping
from .command import UniformVelocityCommandCfg, UniformVelocityCommandRanges, VelocityCommandStage
from .gait_clock import BipedalGaitClockCfg

@dataclass(frozen=True)
class FootCfg:
    name: str
    link: str
    collision_shapes: tuple[str, ...]
    contact_sensor: str
    height_sensor: str
    sample_offsets: tuple[tuple[float, float, float], ...]

@dataclass(frozen=True)
class LocomotionRobotCfg:
    name: str
    base_link: str
    torso_link: str
    joint_names: tuple[str, ...]
    default_joint_pos: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    armature: tuple[float, ...]
    effort_limit: tuple[float, ...]
    velocity_limit: tuple[float, ...]
    feet: tuple[FootCfg, ...]
    imu_sensor: str = "imu"
    angular_momentum_sensor: str = "root_angmom"

    def __post_init__(self):
        n = len(self.joint_names)
        if not n or len(set(self.joint_names)) != n:
            raise ValueError("policy joint names must be nonempty and unique")
        for name in ("default_joint_pos", "kp", "kd", "armature", "effort_limit", "velocity_limit"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} must have one value per policy joint")
        shapes = [shape for foot in self.feet for shape in foot.collision_shapes]
        if not self.feet or any(not foot.collision_shapes for foot in self.feet) or len(shapes) != len(set(shapes)):
            raise ValueError("each foot requires a disjoint, nonempty collision group")

VELOCITY_REWARD_TERM_NAMES: tuple[str, ...] = (
    "track_linear_velocity",
    "track_angular_velocity",
    "upright",
    "pose",
    "body_ang_vel",
    "angular_momentum",
    "dof_pos_limits",
    "action_rate_l2",
    "air_time",
    "foot_clearance",
    "foot_swing_height",
    "foot_slip",
    "soft_landing",
    "self_collisions",
    "shank_collision",
    "trunk_head_collision",
)


@dataclass
class VelocityObservationCfg:
    include_height_scan: bool = True
    include_base_lin_vel: bool = True
    critic_include_height_scan: bool | None = None
    history_length: int = 1
    height_scan_sensor: str = "terrain_scan"
    terrain_scan_max_distance: float = 5.0
    actor_noise: bool = True
    actor_noise_ranges: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "base_lin_vel": (-0.5, 0.5),
            "base_ang_vel": (-0.2, 0.2),
            "projected_gravity": (-0.05, 0.05),
            "joint_pos": (-0.01, 0.01),
            "joint_vel": (-1.5, 1.5),
            "height_scan": (-0.1, 0.1),
        }
    )

    @property
    def resolved_critic_include_height_scan(self) -> bool:
        if self.critic_include_height_scan is None:
            return bool(self.include_height_scan)
        return bool(self.critic_include_height_scan)


@dataclass
class VelocityRewardCfg:
    upright_reference: Literal["world", "terrain"] = "terrain"
    track_linear_velocity: float = 2.0
    track_angular_velocity: float = 2.0
    track_velocity_low_speed: float = 0.0
    low_speed_lin_vel_std: float = 0.10
    low_speed_ang_vel_std: float = 0.15
    low_speed_min_command: float = 0.04
    low_speed_max_command: float = 0.8
    low_speed_combine: Literal["product", "mean"] = "product"
    stepping_gate_time: float | None = None
    stepping_gate_min_command: float = 0.05
    stepping_gate_max_command: float = 0.8
    stepping_gate_debounce_s: float = 0.0
    stepping_gate_debounce_start_step: int = 0
    gait_contact_match: float = 0.0
    gait_stance_lift_penalty: float = 1.0
    gait_swing_contact_penalty: float = 0.5
    gait_swing_contact_grace: float = 0.20
    gait_contact_use_debounced: bool = False
    turn_in_place_anchor: float = 0.0
    turn_in_place_anchor_deadband: float = 0.02
    turn_in_place_anchor_saturation: float = 0.3
    turn_in_place_anchor_braking_time: float = 0.8
    turn_in_place_anchor_min_command: float = 0.04
    turn_in_place_anchor_start_step: int = 0
    straight_heading_anchor: float = 0.0
    straight_heading_anchor_deadband: float = 0.05
    straight_heading_anchor_saturation: float = 0.80
    straight_heading_anchor_settling_time: float = 0.5
    straight_heading_anchor_min_command: float = 0.05
    straight_heading_anchor_start_step: int = 0
    track_turn_in_place: float = 0.0
    turn_in_place_lin_vel_std: float = 0.10
    turn_in_place_ang_vel_std: float = 0.25
    turn_in_place_min_command: float = 0.04
    turn_in_place_max_command: float | None = None
    turn_in_place_combine: Literal["product", "mean"] = "product"
    track_velocity_cycle_mean: float = 0.0
    cycle_mean_lin_vel_std: float = 0.10
    cycle_mean_ang_vel_std: float = 0.15
    cycle_mean_min_command: float = 0.04
    cycle_mean_max_command: float = 0.8
    cycle_mean_max_vx: float | None = None
    cycle_mean_combine: Literal["product", "mean"] = "product"
    cycle_mean_default_period_s: float = 0.65
    cycle_mean_min_steps: int = 20
    cycle_mean_max_steps: int = 60
    upright: float = 1.0
    pose: float = 1.0
    body_ang_vel: float = 0.0
    angular_momentum: float = 0.0
    dof_pos_limits: float = -1.0
    action_rate_l2: float = -0.1
    air_time: float = 0.0
    foot_clearance: float = -2.0
    foot_swing_height: float = -0.25
    foot_slip: float = -0.1
    soft_landing: float = -1.0e-5
    self_collisions: float = -0.1
    shank_collision: float = 0.0
    trunk_head_collision: float = 0.0
    run_progress: float = 0.0
    bound_gait: float = 0.0
    bound_gait_motion_std: float = 1.0
    bound_gait_action_std: float = 0.5
    bound_gait_height_sync_std: float = 0.04
    bound_gait_height_separation_std: float = 0.05
    bound_gait_trot_penalty: float = 0.5
    lin_vel_std: float = math.sqrt(0.25)
    ang_vel_std: float = math.sqrt(0.5)
    yaw_vel_std: float | None = None
    upright_std: float = math.sqrt(0.2)
    command_threshold: float = 0.05
    foot_clearance_target_height: float = 0.1
    soft_joint_pos_limit_factor: float = 0.9
    pose_walking_threshold: float = 0.05
    pose_running_threshold: float = 1.5
    pose_std_standing: Mapping[str, float] = field(default_factory=lambda: {".*": 0.05})
    pose_std_walking: Mapping[str, float] = field(default_factory=lambda: {".*": 0.3})
    pose_std_running: Mapping[str, float] = field(default_factory=lambda: {".*": 0.3})

    def __post_init__(self) -> None:
        if not math.isfinite(self.track_velocity_low_speed):
            raise ValueError("track_velocity_low_speed must be finite")
        if self.low_speed_combine not in ("product", "mean"):
            raise ValueError(
                f"low_speed_combine must be 'product' or 'mean', got {self.low_speed_combine!r}"
            )
        if not math.isfinite(self.low_speed_lin_vel_std) or self.low_speed_lin_vel_std <= 0.0:
            raise ValueError("low_speed_lin_vel_std must be finite and positive")
        if not math.isfinite(self.low_speed_ang_vel_std) or self.low_speed_ang_vel_std <= 0.0:
            raise ValueError("low_speed_ang_vel_std must be finite and positive")
        if not math.isfinite(self.low_speed_min_command) or self.low_speed_min_command < 0.0:
            raise ValueError("low_speed_min_command must be finite and non-negative")
        if (
            not math.isfinite(self.low_speed_max_command)
            or self.low_speed_max_command <= self.low_speed_min_command
        ):
            raise ValueError(
                "low_speed_max_command must be finite and greater than low_speed_min_command"
            )
        if self.stepping_gate_time is not None and (
            not math.isfinite(self.stepping_gate_time) or self.stepping_gate_time <= 0.0
        ):
            raise ValueError("stepping_gate_time must be None or a finite positive value")
        if (
            not math.isfinite(self.stepping_gate_min_command)
            or self.stepping_gate_min_command < 0.0
        ):
            raise ValueError("stepping_gate_min_command must be finite and non-negative")
        if (
            not math.isfinite(self.stepping_gate_max_command)
            or self.stepping_gate_max_command <= self.stepping_gate_min_command
        ):
            raise ValueError(
                "stepping_gate_max_command must be finite and greater than stepping_gate_min_command"
            )
        if (
            not math.isfinite(self.stepping_gate_debounce_s)
            or self.stepping_gate_debounce_s < 0.0
        ):
            raise ValueError("stepping_gate_debounce_s must be finite and non-negative")
        if (
            isinstance(self.stepping_gate_debounce_start_step, bool)
            or not isinstance(self.stepping_gate_debounce_start_step, int)
            or self.stepping_gate_debounce_start_step < 0
        ):
            raise ValueError("stepping_gate_debounce_start_step must be a non-negative integer")
        if not math.isfinite(self.gait_contact_match):
            raise ValueError("gait_contact_match must be finite")
        if not math.isfinite(self.gait_stance_lift_penalty) or self.gait_stance_lift_penalty < 0.0:
            raise ValueError("gait_stance_lift_penalty must be finite and non-negative")
        if not math.isfinite(self.gait_swing_contact_penalty) or self.gait_swing_contact_penalty < 0.0:
            raise ValueError("gait_swing_contact_penalty must be finite and non-negative")
        if not math.isfinite(self.gait_swing_contact_grace) or not (0.0 <= self.gait_swing_contact_grace <= 1.0):
            raise ValueError("gait_swing_contact_grace must be finite and in [0, 1]")
        if self.yaw_vel_std is not None and (
            not math.isfinite(self.yaw_vel_std) or self.yaw_vel_std <= 0.0
        ):
            raise ValueError("yaw_vel_std must be None or a finite positive value")
        if not math.isfinite(self.turn_in_place_anchor):
            raise ValueError("turn_in_place_anchor must be finite")
        if (
            not math.isfinite(self.turn_in_place_anchor_deadband)
            or self.turn_in_place_anchor_deadband < 0.0
        ):
            raise ValueError("turn_in_place_anchor_deadband must be finite and non-negative")
        if (
            not math.isfinite(self.turn_in_place_anchor_saturation)
            or self.turn_in_place_anchor_saturation <= 0.0
        ):
            raise ValueError("turn_in_place_anchor_saturation must be finite and positive")
        if (
            not math.isfinite(self.turn_in_place_anchor_braking_time)
            or self.turn_in_place_anchor_braking_time < 0.0
        ):
            raise ValueError("turn_in_place_anchor_braking_time must be finite and non-negative")
        if (
            not math.isfinite(self.turn_in_place_anchor_min_command)
            or self.turn_in_place_anchor_min_command < 0.0
        ):
            raise ValueError("turn_in_place_anchor_min_command must be finite and non-negative")
        if (
            isinstance(self.turn_in_place_anchor_start_step, bool)
            or not isinstance(self.turn_in_place_anchor_start_step, int)
            or self.turn_in_place_anchor_start_step < 0
        ):
            raise ValueError("turn_in_place_anchor_start_step must be a non-negative integer")
        if not math.isfinite(self.straight_heading_anchor):
            raise ValueError("straight_heading_anchor must be finite")
        if (
            not math.isfinite(self.straight_heading_anchor_deadband)
            or self.straight_heading_anchor_deadband < 0.0
        ):
            raise ValueError("straight_heading_anchor_deadband must be finite and non-negative")
        if (
            not math.isfinite(self.straight_heading_anchor_saturation)
            or self.straight_heading_anchor_saturation <= 0.0
        ):
            raise ValueError("straight_heading_anchor_saturation must be finite and positive")
        if (
            not math.isfinite(self.straight_heading_anchor_settling_time)
            or self.straight_heading_anchor_settling_time < 0.0
        ):
            raise ValueError("straight_heading_anchor_settling_time must be finite and non-negative")
        if (
            not math.isfinite(self.straight_heading_anchor_min_command)
            or self.straight_heading_anchor_min_command < 0.0
        ):
            raise ValueError("straight_heading_anchor_min_command must be finite and non-negative")
        if (
            isinstance(self.straight_heading_anchor_start_step, bool)
            or not isinstance(self.straight_heading_anchor_start_step, int)
            or self.straight_heading_anchor_start_step < 0
        ):
            raise ValueError("straight_heading_anchor_start_step must be a non-negative integer")
        if not math.isfinite(self.track_turn_in_place):
            raise ValueError("track_turn_in_place must be finite")
        if self.turn_in_place_combine not in ("product", "mean"):
            raise ValueError(
                f"turn_in_place_combine must be 'product' or 'mean', got {self.turn_in_place_combine!r}"
            )
        if not math.isfinite(self.turn_in_place_lin_vel_std) or self.turn_in_place_lin_vel_std <= 0.0:
            raise ValueError("turn_in_place_lin_vel_std must be finite and positive")
        if not math.isfinite(self.turn_in_place_ang_vel_std) or self.turn_in_place_ang_vel_std <= 0.0:
            raise ValueError("turn_in_place_ang_vel_std must be finite and positive")
        if not math.isfinite(self.turn_in_place_min_command) or self.turn_in_place_min_command < 0.0:
            raise ValueError("turn_in_place_min_command must be finite and non-negative")
        if self.turn_in_place_max_command is not None and (
            not math.isfinite(self.turn_in_place_max_command)
            or self.turn_in_place_max_command <= self.turn_in_place_min_command
        ):
            raise ValueError(
                "turn_in_place_max_command must be None or finite and greater than turn_in_place_min_command"
            )
        if not math.isfinite(self.track_velocity_cycle_mean):
            raise ValueError("track_velocity_cycle_mean must be finite")
        if self.cycle_mean_combine not in ("product", "mean"):
            raise ValueError(
                f"cycle_mean_combine must be 'product' or 'mean', got {self.cycle_mean_combine!r}"
            )
        if not math.isfinite(self.cycle_mean_lin_vel_std) or self.cycle_mean_lin_vel_std <= 0.0:
            raise ValueError("cycle_mean_lin_vel_std must be finite and positive")
        if not math.isfinite(self.cycle_mean_ang_vel_std) or self.cycle_mean_ang_vel_std <= 0.0:
            raise ValueError("cycle_mean_ang_vel_std must be finite and positive")
        if not math.isfinite(self.cycle_mean_min_command) or self.cycle_mean_min_command < 0.0:
            raise ValueError("cycle_mean_min_command must be finite and non-negative")
        if (
            not math.isfinite(self.cycle_mean_max_command)
            or self.cycle_mean_max_command <= self.cycle_mean_min_command
        ):
            raise ValueError(
                "cycle_mean_max_command must be finite and greater than cycle_mean_min_command"
            )
        if self.cycle_mean_max_vx is not None and (
            not math.isfinite(self.cycle_mean_max_vx) or self.cycle_mean_max_vx <= 0.0
        ):
            raise ValueError("cycle_mean_max_vx must be None or finite and positive")
        if (
            not math.isfinite(self.cycle_mean_default_period_s)
            or self.cycle_mean_default_period_s <= 0.0
        ):
            raise ValueError("cycle_mean_default_period_s must be finite and positive")
        if (
            isinstance(self.cycle_mean_min_steps, bool)
            or not isinstance(self.cycle_mean_min_steps, int)
            or self.cycle_mean_min_steps < 1
        ):
            raise ValueError("cycle_mean_min_steps must be a positive integer")
        if (
            isinstance(self.cycle_mean_max_steps, bool)
            or not isinstance(self.cycle_mean_max_steps, int)
            or self.cycle_mean_max_steps < self.cycle_mean_min_steps
        ):
            raise ValueError(
                "cycle_mean_max_steps must be an integer >= cycle_mean_min_steps"
            )


@dataclass
class VelocityIllegalContactCfg:
    enabled: bool = True
    terminate_on_thigh: bool = False
    terminate_on_trunk_contact: bool = False
    ground_force_threshold: float = 10.0
    self_collision_force_threshold: float = 10.0
    thigh_shape_patterns: tuple[str, ...] = ()
    shank_shape_patterns: tuple[str, ...] = ()
    trunk_head_shape_patterns: tuple[str, ...] = ()


@dataclass
class VelocityDomainRandomizationCfg:
    enabled: bool = True
    startup_order: tuple[str, ...] = ("foot_friction", "encoder_bias", "body_com")
    randomize_base_mass: bool = False
    added_mass_range: tuple[float, float] = (-1.5, 1.5)
    random_com: bool = True
    com_offset_x: tuple[float, float] = (-0.025, 0.025)
    com_offset_y: tuple[float, float] | None = (-0.025, 0.025)
    com_offset_z: tuple[float, float] | None = (-0.03, 0.03)
    randomize_kp: bool = False
    kp_multiplier_range: tuple[float, float] = (0.9, 1.1)
    randomize_kd: bool = False
    kd_multiplier_range: tuple[float, float] = (0.9, 1.1)
    encoder_bias_range: tuple[float, float] = (-0.015, 0.015)
    randomize_foot_friction: bool = True
    foot_friction_slide_range: tuple[float, float] = (0.3, 1.5)
    foot_friction_spin_range: tuple[float, float] = (1.0e-4, 2.0e-2)
    foot_friction_roll_range: tuple[float, float] = (1.0e-5, 5.0e-3)

    def __post_init__(self):
        if len(self.startup_order) != 3 or set(self.startup_order) != {"foot_friction", "encoder_bias", "body_com"}:
            raise ValueError("startup_order must contain foot_friction, encoder_bias and body_com exactly once")


def _default_push_velocity_ranges() -> Mapping[str, tuple[float, float]]:
    return {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (-0.4, 0.4),
        "roll": (-0.52, 0.52),
        "pitch": (-0.52, 0.52),
        "yaw": (-0.78, 0.78),
    }


def _default_push_force_ranges() -> Mapping[str, tuple[float, float]]:
    return {
        "x": (-1.0, 1.0),
        "y": (-1.0, 1.0),
        "z": (-0.5, 0.5),
    }


@dataclass
class NaturalGaitCfg:
    active_threshold: float = .05
    enabled: bool = False
    weight: float = 0.5
    walk_speed: float = 0.8
    run_speed: float = 2.0
    blend_width: float = 0.2
    frequencies: tuple[float, float, float] = (1.3, 2.2, 2.8)
    duty_factors: tuple[float, float, float] = (0.7, 0.5, 0.35)
    # Each row uses the foot ordering in LocomotionRobotCfg.feet.
    phase_offsets: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self):
        values = (self.active_threshold, self.weight, self.walk_speed, self.run_speed,
                  self.blend_width, *self.frequencies, *self.duty_factors)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("natural gait parameters must be finite")
        if (not 0 < self.walk_speed < self.run_speed or self.blend_width <= 0
                or self.weight < 0 or self.active_threshold < 0):
            raise ValueError("invalid natural gait speed intervals or weight")
        if len(self.frequencies) != 3 or min(self.frequencies) <= 0:
            raise ValueError("three positive gait frequencies are required")
        if len(self.duty_factors) != 3 or not all(0 < x < 1 for x in self.duty_factors):
            raise ValueError("three gait duty factors in (0, 1) are required")
        if self.enabled or self.phase_offsets:
            if (len(self.phase_offsets) != 3 or not self.phase_offsets[0]
                    or any(len(row) != len(self.phase_offsets[0]) for row in self.phase_offsets)
                    or any(not math.isfinite(value) or not 0 <= value < 1
                           for row in self.phase_offsets for value in row)):
                raise ValueError("gait phase_offsets requires three equal nonempty rows with phases in [0, 1)")


@dataclass
class VelocityTaskCfg:
    """Single source of truth for robot rough-terrain training and playback."""

    robot: LocomotionRobotCfg | None = None
    capture_transitions: bool = True
    gait: NaturalGaitCfg = field(default_factory=NaturalGaitCfg)
    gait_clock: BipedalGaitClockCfg = field(default_factory=BipedalGaitClockCfg)
    state_link_names: tuple[str, ...] = ()
    robot_resource_path: str | None = None
    max_terrain_level: int | None = None
    running_terrain_types: tuple[int, ...] = ()
    max_running_terrain_level: int = 2
    terrain_node_path: str = "terrain_world/terrain"
    fall_angle: float | None = None
    min_base_clearance: float | None = None
    nconmax: int = 35
    njmax: int = 1500
    gait_foot_indices: tuple[int, ...] = ()
    gait_joint_indices: tuple[tuple[int, ...], ...] = ()
    name: str = "velocity"
    training_profile: Literal["balanced", "run"] = "balanced"
    project_path: str | Path = "."
    scene_path: str = "res://world.jscn"
    robot_name: str = "robot"
    base_link: str = "base"
    joint_names: tuple[str, ...] = ()
    default_joint_pos: tuple[float, ...] = ()
    foot_names: tuple[str, ...] = ()
    foot_link_names: tuple[str, ...] = ()
    action_scale: float | Mapping[str, float] = field(default_factory=lambda: {})
    simulate_action_latency: bool = False
    action_clip: float | None = None
    kp: float | tuple[float, ...] = 0.0
    kd: float | tuple[float, ...] = 0.0
    physics_dt: float = 0.005
    decimation: int = 4
    mujoco_solver_settings: Mapping[str, Any] = field(default_factory=lambda: {})
    episode_length_s: float = 20.0
    base_clearance: float = 0.278
    spawn_jitter: float = 0.5
    spawn_offset_xy: tuple[float, float] = (0., 0.)
    reset_z_range: tuple[float, float] = (0.01, 0.05)
    randomize_reset_yaw: bool = True
    # Controls spawn-level progression over the authored terrain grid. Geometry
    # is owned by the TerrainGeneratorConfig referenced from the authored scene.
    terrain_curriculum: bool = True
    terrain_type_proportions: tuple[float, ...] | None = None
    max_init_terrain_level: int | None = 5
    terrain_out_of_bounds: bool = True
    terrain_distance_buffer: float = 0.3
    illegal_contact: VelocityIllegalContactCfg = field(default_factory=VelocityIllegalContactCfg)
    domain_randomization: VelocityDomainRandomizationCfg = field(default_factory=VelocityDomainRandomizationCfg)
    push_enabled: bool = True
    push_interval_steps: int = 750
    push_interval_mode: Literal["per_env_random", "global"] = "per_env_random"
    push_mode: Literal["force", "velocity"] = "velocity"
    push_force_ranges: Mapping[str, tuple[float, float]] = field(default_factory=_default_push_force_ranges)
    push_interval_range_s: tuple[float, float] = (1.0, 3.0)
    push_velocity_ranges: Mapping[str, tuple[float, float]] = field(default_factory=_default_push_velocity_ranges)
    observations: VelocityObservationCfg = field(default_factory=VelocityObservationCfg)
    command: UniformVelocityCommandCfg = field(
        default_factory=lambda: UniformVelocityCommandCfg(
            resampling_time_range=(3.0, 8.0),
            rel_standing_envs=0.1,
            rel_heading_envs=0.3,
            rel_world_envs=0.0,
            rel_forward_envs=0.2,
            rel_run_envs=0.0,
            run_velocity_x=(1.5, 2.5),
            heading_command=True,
            heading_control_stiffness=0.5,
            zero_small_xy_threshold=0.0,
            ranges=UniformVelocityCommandRanges(
                lin_vel_x=(-1.0, 1.0),
                lin_vel_y=(-1.0, 1.0),
                ang_vel_z=(-0.5, 0.5),
                heading=(-math.pi, math.pi),
            ),
        )
    )
    command_curriculum: tuple[VelocityCommandStage, ...] = (
        VelocityCommandStage(step=0),
        VelocityCommandStage(step=60_000, lin_vel_x=(-1.5, 2.0), ang_vel_z=(-0.7, 0.7)),
        VelocityCommandStage(step=120_000, lin_vel_x=(-2.0, 3.0)),
    )
    run_command_curriculum: tuple[VelocityCommandStage, ...] = (
        VelocityCommandStage(step=0, run_velocity_x=(1.5, 2.5)),
    )
    rewards: VelocityRewardCfg = field(default_factory=VelocityRewardCfg)


    def __post_init__(self):
        # Match the mjlab velocity integrator for arbitrary robot tasks.
        # Partial solver overrides must not fall back to the engine's Euler default.
        self.mujoco_solver_settings = {"integrator": "ImplicitFast", **self.mujoco_solver_settings}
        if self.robot is not None:
            profile = self.robot
            self.robot_name = profile.name
            self.base_link = profile.base_link
            self.joint_names = profile.joint_names
            self.default_joint_pos = profile.default_joint_pos
            self.kp, self.kd = profile.kp, profile.kd
            self.foot_names = tuple(foot.name for foot in profile.feet)
            self.foot_link_names = tuple(foot.link for foot in profile.feet)
        if self.rewards.upright_reference not in {"world", "terrain"}:
            raise ValueError("upright_reference must be world or terrain")
        if self.gait.enabled:
            self.gait.__post_init__()
            if (not self.capture_transitions or self.robot is None
                    or len(self.gait.phase_offsets[0]) != len(self.robot.feet)):
                raise ValueError("natural gait requires transition capture and one configured phase per foot")
        if self.gait_clock.enabled:
            self.gait_clock.__post_init__()
            if self.gait.enabled:
                raise ValueError("gait_clock cannot be combined with NaturalGaitCfg")
            if self.robot is not None and len(self.robot.feet) != 2:
                raise ValueError("bipedal gait_clock requires exactly 2 feet")
            if self.robot is None and self.foot_names and len(self.foot_names) != 2:
                raise ValueError("bipedal gait_clock requires exactly 2 feet")
        if float(self.rewards.gait_contact_match) != 0.0 and not self.gait_clock.enabled:
            raise ValueError("rewards.gait_contact_match requires gait_clock.enabled")
        if self.terrain_type_proportions is not None:
            raw = tuple(self.terrain_type_proportions)
            if not raw:
                raise ValueError("terrain_type_proportions must be non-empty when set")
            values: list[float] = []
            for item in raw:
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise ValueError("terrain_type_proportions entries must be finite non-negative numbers")
                value = float(item)
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError("terrain_type_proportions entries must be finite non-negative numbers")
                values.append(value)
            if sum(values) <= 0.0:
                raise ValueError("terrain_type_proportions must contain at least one positive weight")
            self.terrain_type_proportions = tuple(values)
