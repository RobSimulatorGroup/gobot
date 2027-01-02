from __future__ import annotations

from enum import Enum
from types import ModuleType
from typing import Any, Callable, ClassVar, Mapping, Sequence

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
VectorLike = Sequence[float] | FloatArray
Vector2 = FloatArray
Vector3 = FloatArray
Vector4 = FloatArray
Quaternion = FloatArray


class _IpcSolverSession:
    def __init__(
        self,
        artifact: Mapping[str, Any],
        config: Mapping[str, Any] = ...,
        module_path: str = "",
    ) -> None: ...
    @staticmethod
    def is_module_available(module_path: str = "") -> bool: ...
    def step(self, steps: int = 1) -> None: ...
    def reset(self) -> None: ...
    def set_affine_target(
        self, path: str, transform: npt.NDArray[np.float64]
    ) -> None: ...
    def set_joint_target(self, path: str, position: float) -> None: ...
    @property
    def deformable_bodies(self) -> list[dict[str, Any]]: ...
    @property
    def affine_bodies(self) -> list[dict[str, Any]]: ...
    @property
    def positions(self) -> npt.NDArray[np.float64]: ...
    @property
    def velocities(self) -> npt.NDArray[np.float64]: ...
    @property
    def deformable_contact_forces(self) -> npt.NDArray[np.float64]: ...
    @property
    def affine_transforms(self) -> npt.NDArray[np.float64]: ...
    @property
    def diagnostics(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


class _IpcBatchSolverSession:
    def __init__(
        self,
        artifact: Mapping[str, Any],
        config: Mapping[str, Any] = ...,
        module_path: str = "",
    ) -> None: ...
    @staticmethod
    def is_module_available(module_path: str = "") -> bool: ...
    def bind_device_buffers(self, buffers: Mapping[str, Any]) -> None: ...
    def set_cuda_stream(self, cuda_stream: int) -> None: ...
    def step(self, steps: int = 1) -> None: ...
    def reset(self) -> None: ...
    def reset_shards(self, shard_indices: Sequence[int]) -> None: ...
    def shard_diagnostics(self, shard_index: int) -> dict[str, Any]: ...
    def all_shard_diagnostics(self) -> tuple[dict[str, Any], ...]: ...
    def synchronize(self) -> None: ...
    def capture_checkpoint(self) -> None: ...
    def commit_checkpoint(self) -> None: ...
    def rewind_checkpoint(self) -> None: ...
    def refresh_outputs(self, output_flags: int) -> None: ...
    def set_output_flags(self, output_flags: int) -> None: ...
    def set_runtime_options(
        self,
        newton_max_iterations: int,
        line_search_max_iterations: int,
        linear_system_tolerance_rate: float,
        strict_convergence: bool,
    ) -> None: ...
    @property
    def deformable_bodies(self) -> list[dict[str, Any]]: ...
    @property
    def affine_bodies(self) -> list[dict[str, Any]]: ...
    @property
    def diagnostics(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


class PhysicsBackendType(Enum):
    Null: ClassVar[PhysicsBackendType]
    MuJoCoCpu: ClassVar[PhysicsBackendType]


class PhysicsSolverConvergenceStatus(Enum):
    Unknown: ClassVar[PhysicsSolverConvergenceStatus]
    Converged: ClassVar[PhysicsSolverConvergenceStatus]
    Stopped: ClassVar[PhysicsSolverConvergenceStatus]
    Diverged: ClassVar[PhysicsSolverConvergenceStatus]


class PhysicsSolverType(Enum):
    ProjectedGaussSeidel: ClassVar[PhysicsSolverType]
    ConjugateGradient: ClassVar[PhysicsSolverType]
    Newton: ClassVar[PhysicsSolverType]


class PhysicsIntegratorType(Enum):
    Euler: ClassVar[PhysicsIntegratorType]
    RungeKutta4: ClassVar[PhysicsIntegratorType]
    Implicit: ClassVar[PhysicsIntegratorType]
    ImplicitFast: ClassVar[PhysicsIntegratorType]


class PhysicsFrictionConeType(Enum):
    Pyramidal: ClassVar[PhysicsFrictionConeType]
    Elliptic: ClassVar[PhysicsFrictionConeType]


class PhysicsJacobianType(Enum):
    Dense: ClassVar[PhysicsJacobianType]
    Sparse: ClassVar[PhysicsJacobianType]
    Auto: ClassVar[PhysicsJacobianType]


class DynamicAttachmentPoolMode(Enum):
    Auto: ClassVar[DynamicAttachmentPoolMode]
    Disabled: ClassVar[DynamicAttachmentPoolMode]
    Explicit: ClassVar[DynamicAttachmentPoolMode]


class JointType(Enum):
    Fixed: ClassVar[JointType]
    Revolute: ClassVar[JointType]
    Continuous: ClassVar[JointType]
    Prismatic: ClassVar[JointType]
    Floating: ClassVar[JointType]
    Planar: ClassVar[JointType]
    Ball: ClassVar[JointType]


class JointDriveMode(Enum):
    Passive: ClassVar[JointDriveMode]
    Motor: ClassVar[JointDriveMode]
    Position: ClassVar[JointDriveMode]
    Velocity: ClassVar[JointDriveMode]


class RobotMode(Enum):
    Assembly: ClassVar[RobotMode]
    Motion: ClassVar[RobotMode]


class LinkRole(Enum):
    Physical: ClassVar[LinkRole]
    VirtualRoot: ClassVar[LinkRole]


class TerrainColorMode(Enum):
    SurfaceColor: ClassVar[TerrainColorMode]
    HeightRamp: ClassVar[TerrainColorMode]
    Palette: ClassVar[TerrainColorMode]


class TerrainSubTerrainType(Enum):
    Flat: ClassVar[TerrainSubTerrainType]
    PyramidStairs: ClassVar[TerrainSubTerrainType]
    PyramidSlope: ClassVar[TerrainSubTerrainType]
    RandomRough: ClassVar[TerrainSubTerrainType]
    Wave: ClassVar[TerrainSubTerrainType]


class PhysicsJointControlMode:
    Passive: ClassVar[PhysicsJointControlMode]
    Position: ClassVar[PhysicsJointControlMode]
    Velocity: ClassVar[PhysicsJointControlMode]
    Effort: ClassVar[PhysicsJointControlMode]


class JointControllerGains:
    position_stiffness: float
    velocity_damping: float
    integral_gain: float
    integral_limit: float

    def __init__(self) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @staticmethod
    def from_dict(value: dict[str, Any]) -> JointControllerGains: ...


class JointControllerCommand:
    mode: PhysicsJointControlMode
    target_position: float
    target_velocity: float
    target_effort: float
    compensate_bias: bool

    def __init__(self) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @staticmethod
    def from_dict(value: dict[str, Any]) -> JointControllerCommand: ...


class PhysicsBackendInfo:
    type: PhysicsBackendType
    name: str
    available: bool
    cpu: bool
    gpu: bool
    robotics_focused: bool
    status: str

    def __init__(self) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @staticmethod
    def from_dict(value: dict[str, Any]) -> PhysicsBackendInfo: ...


class Input:
    has_control_focus: bool

    def is_key_pressed(self, key_name: str) -> bool: ...
    def is_key_held(self, key_name: str) -> bool: ...


class AppContext:
    project_path: str
    scene_path: str
    scene_epoch: int
    scene_dirty: bool
    can_undo: bool
    can_redo: bool
    undo_name: str
    redo_name: str
    root: Node | None
    backend_type: PhysicsBackendType
    has_scene: bool
    has_world: bool
    simulation_time: float
    frame_count: int
    fixed_time_step: float
    max_sub_steps: int
    batch_env_count: int
    gravity: Vector3
    input: Input

    def register_runtime_pose_target(self, node: Node3D, lower: Sequence[float], upper: Sequence[float]) -> None: ...
    def get_runtime_pose_target(self, node: Node3D) -> FloatArray | None: ...
    def set_runtime_pose_target(self, node: Node3D, transform: Any) -> None: ...
    def clear_runtime_pose_target(self, node: Node3D) -> None: ...
    def set_project_path(self, project_path: str) -> None: ...
    def load_scene(self, scene_path: str) -> Node: ...
    def clear_scene(self) -> None: ...
    def groups(self) -> list[str]: ...
    def has_group(self, group: str) -> bool: ...
    def nodes_in_group(self, group: str) -> list[Node]: ...
    def nodes_by_type(self, type_name: str, include_derived: bool = True) -> list[Node]: ...
    def notify_scene_changed(self) -> None: ...
    def mark_scene_clean(self) -> None: ...
    def undo(self) -> bool: ...
    def redo(self) -> bool: ...
    def begin_transaction(self, name: str = "Scene Transaction") -> None: ...
    def commit_transaction(self) -> None: ...
    def cancel_transaction(self) -> None: ...
    def abort_transaction(self) -> None: ...
    def transaction(self, name: str = "Scene Transaction") -> SceneTransaction: ...
    def build_world(self, backend_type: PhysicsBackendType = PhysicsBackendType.Null) -> None: ...
    def compile_physics_scene_snapshot(self) -> dict[str, Any]: ...
    def compile_scene_artifact(self, backend_type: PhysicsBackendType = PhysicsBackendType.MuJoCoCpu) -> dict[str, Any]: ...
    def compile_scene_artifacts(self, backend_type: PhysicsBackendType = PhysicsBackendType.MuJoCoCpu, *, include_ipc: bool = False) -> dict[str, Any]: ...
    def compile_ipc_scene_artifact(self) -> dict[str, Any]: ...
    def _begin_external_simulation(
        self,
        step: Callable[[float], None],
        reset: Callable[[], None],
        sync_scene: Callable[[], None],
        close: Callable[[], None],
        fixed_time_step: float,
        max_sub_steps: int = 8,
        poll: Callable[[], Any] | None = None,
        ready: Callable[[], bool] | None = None,
        contact_roots: dict[int, Node3D] = {},
        contact_snapshot: Callable[[list[int]], Any] | None = None,
    ) -> int: ...
    def _end_external_simulation(self, token: int) -> bool: ...
    def _reset_external_simulation(self, token: int) -> bool: ...
    def _sync_external_simulation(self, token: int) -> bool: ...
    def _set_external_simulation_diagnostics(
        self, token: int, values: dict[str, Any]
    ) -> bool: ...
    def apply_link_poses(
        self, links: Sequence[Link3D], poses: npt.NDArray[np.float32]
    ) -> None: ...
    def apply_deformable_vertices(
        self,
        bodies: Sequence[DeformableBody3D],
        positions: npt.NDArray[np.floating[Any]],
        vertex_counts: Sequence[int],
        space: str = "world",
    ) -> None: ...
    def _apply_deformable_vertex_batch(
        self,
        bodies: Sequence[DeformableBody3D],
        positions: npt.NDArray[np.floating[Any]],
        vertex_counts: Sequence[int],
    ) -> None: ...
    def _apply_link_pose_batch(
        self, links: Sequence[Link3D], poses: npt.NDArray[np.float32]
    ) -> None: ...
    def compiled_scene_artifact(self) -> dict[str, Any]: ...
    def rebuild_world(self, preserve_state: bool = True) -> None: ...
    def clear_world(self) -> None: ...
    def reset_simulation(self) -> None: ...
    def step_once(self) -> None: ...
    def step(self, ticks: int = 1) -> None: ...
    def get_physics_state(self) -> dict[str, Any]: ...
    def get_physics_state_view(self) -> dict[str, Any]: ...
    def capture_observation_snapshot(self, environment_index: int = 0) -> ObservationSnapshot: ...
    def get_solver_diagnostics(self) -> dict[str, Any]: ...
    def set_link_external_force(
        self,
        robot: str,
        link: str,
        point: VectorLike,
        force: VectorLike,
    ) -> None: ...
    def set_deformable_external_forces(
        self, stable_id: int, forces: Sequence[VectorLike]
    ) -> None: ...
    def clear_external_forces(self) -> None: ...
    def configure_batch_world(self, num_envs: int) -> None: ...
    def create_locomotion_batch_view(
        self,
        robot: str,
        base_link: str,
        joint_names: Sequence[str],
        foot_link_names: Sequence[str],
        foot_height_sensor_names: Sequence[str],
        foot_contact_sensor_names: Sequence[str],
        height_scan_sensor: str = "",
        thigh_shape_patterns: Sequence[str] = (),
        shank_shape_patterns: Sequence[str] = (),
        trunk_head_shape_patterns: Sequence[str] = (),
        terminate_on_thigh_contact: bool = True,
        ground_force_threshold: float = 50.0,
        self_collision_force_threshold: float = 20.0,
        link_names: Sequence[str] = (),
        foot_shape_groups: Sequence[Sequence[str]] = (),
        imu_sensor: str = "",
        angular_momentum_sensor: str = "",
        randomization_link: str = "",
    ) -> Any: ...
    def reset_batch_env(self, env_id: int) -> None: ...
    def step_batch_env(self, env_id: int, ticks: int = 1) -> None: ...
    def step_batch(self, ticks: int = 1, workers: int = 0) -> None: ...
    def resolved_batch_workers(self, workers: int = 0) -> int: ...
    def set_batch_joint_position_target(
        self, env_id: int, robot: str, joint: str, target_position: float
    ) -> None: ...
    def set_batch_joint_position_targets(
        self, robot: str, joint_names: Sequence[str], target_positions: Any
    ) -> None: ...
    def set_batch_joint_effort_targets(
        self, robot: str, joint_names: Sequence[str], target_efforts: Any
    ) -> None: ...
    def reset_batch_joint_state(
        self, env_id: int, robot: str, joint: str, position: float, velocity: float = 0.0
    ) -> None: ...
    def set_batch_link_velocities(
        self, env_ids: Sequence[int], robot: str, link: str, velocities: Any
    ) -> None:
        """Write world linear/angular link-origin velocities without resetting state."""
        ...
    def reset_batch_link_state(
        self,
        env_id: int,
        robot: str,
        link: str,
        position: VectorLike,
        orientation: VectorLike = (1.0, 0.0, 0.0, 0.0),
        linear_velocity: VectorLike = (0.0, 0.0, 0.0),
        angular_velocity: VectorLike = (0.0, 0.0, 0.0),
    ) -> None: ...
    def set_batch_joint_command(
        self,
        env_id: int,
        robot: str,
        joint: str,
        command: JointControllerCommand | dict[str, Any],
    ) -> None: ...
    def set_batch_joint_gains(
        self,
        env_id: int,
        robot: str,
        joint: str,
        gains: JointControllerGains | dict[str, Any],
    ) -> None: ...
    def clear_batch_joint_gains(self, env_id: int, robot: str, joint: str) -> None: ...
    def set_default_joint_gains(self, gains: JointControllerGains | dict[str, Any]) -> None: ...
    def get_default_joint_gains(self) -> dict[str, Any]: ...
    def set_mujoco_solver_settings(self, settings: dict[str, Any]) -> None: ...
    def get_mujoco_solver_settings(self) -> dict[str, Any]: ...
    def get_effective_physics_settings(self) -> dict[str, Any]: ...
    def clear_physics_settings_overrides(self) -> None: ...
    def set_dynamic_attachment_pool(
        self,
        mode: str = "auto",
        weld_slot_capacity: int = 0,
        connect_slot_capacity: int = 0,
    ) -> None: ...
    def get_dynamic_attachment_pool(self) -> dict[str, Any]: ...
    def create_dynamic_attachment(
        self,
        spec: dict[str, Any],
        environment_index: int = 0,
    ) -> dict[str, int]: ...
    def rebind_dynamic_attachment(
        self,
        handle: dict[str, int],
        spec: dict[str, Any],
        environment_index: int = 0,
    ) -> dict[str, int]: ...
    def release_dynamic_attachment(
        self,
        handle: dict[str, int],
        environment_index: int = 0,
    ) -> None: ...
    def update_dynamic_attachment_compliance(
        self,
        handle: dict[str, int],
        compliance: dict[str, Any],
        environment_index: int = 0,
    ) -> None: ...
    def clear_dynamic_attachments(self, environment_index: int = 0) -> None: ...
    def get_dynamic_attachments(self, environment_index: int = 0) -> list[dict[str, Any]]: ...
    def query_attachment_pad_engagement(
        self,
        robot_name: str,
        pad_name: str,
        options: dict[str, Any] | None = None,
        environment_index: int = 0,
    ) -> dict[str, Any]: ...
    def attach_attachment_pad(
        self,
        robot_name: str,
        pad_name: str,
        options: dict[str, Any] | None = None,
        environment_index: int = 0,
    ) -> dict[str, Any]: ...
    def release_attachment_pad(
        self,
        robot_name: str,
        pad_name: str,
        environment_index: int = 0,
    ) -> None: ...
    def get_attachment_pads(self, environment_index: int = 0) -> list[dict[str, Any]]: ...
    def query_attachment_pad_wrench(
        self,
        robot_name: str,
        pad_name: str,
        reference_point_world: Sequence[float] | None = None,
        environment_index: int = 0,
    ) -> dict[str, Any]: ...
    def set_attachment_pad_observation_fault(
        self,
        robot_name: str,
        pad_name: str,
        faulted: bool,
        reason: str = "missing_equality_rows",
        environment_index: int = 0,
    ) -> None: ...
    def get_physics_debug_settings(self) -> dict[str, bool | float]: ...
    def get_batch_runtime_state(self, env_id: int) -> dict[str, Any]: ...
    def get_batch_robot_state(
        self,
        robot: str,
        base_link: str,
        joint_names: Sequence[str],
        link_names: Sequence[str] = (),
        sensor_names: Sequence[str] = (),
    ) -> dict[str, Any]: ...
    def get_last_error(self) -> str: ...


class Scene:
    root: Node
    scene_epoch: int


class SceneTransaction:
    def __enter__(self) -> SceneTransaction: ...
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool: ...


class NodeScript:
    play_backend: PhysicsBackendType | None
    node: Node | None
    root: Node | None
    context: AppContext | None

    def __init__(self) -> None: ...
    def _attach(self, node: Node, root: Node | None, context: AppContext) -> None: ...
    def get_node(self, path: str) -> Node | None: ...
    def get_root(self) -> Node | None: ...


class Node:
    id: int
    name: str
    semantic_label: str
    stable_id: str
    type: str
    type_name: str
    path: str
    valid: bool
    is_scene_instance: bool
    scene_instance_path: str
    is_inherited: bool
    is_local_child: bool
    unresolved_attachments: list[dict[str, Any]]
    child_count: int
    children: list[Node]
    parent: Node | None
    groups: list[str]
    persistent_groups: list[str]

    def add_to_group(self, group: str, persistent: bool = False) -> None: ...
    def remove_from_group(self, group: str) -> bool: ...
    def is_in_group(self, group: str) -> bool: ...
    def find_nodes_in_group(self, group: str) -> list[Node]: ...
    def find_nodes_by_type(self, type_name: str, include_derived: bool = True) -> list[Node]: ...
    def child(self, index: int) -> Node: ...
    def find(self, path: str) -> Node | None: ...
    def add_child(self, child: Node, force_readable_name: bool = False) -> Node: ...
    def add_scene_instance(
        self, scene_path: str, force_readable_name: bool = True
    ) -> Node: ...
    def delete_unresolved_attachment(self, attachment_id: int) -> None: ...
    def reattach_unresolved_attachment(
        self, attachment_id: int, parent_subpath: str, name: str = ""
    ) -> Node: ...
    def flatten_scene_instance(self) -> None: ...
    def inspect_override_repair(self) -> dict[str, Any]: ...
    def apply_safe_override_repairs(self) -> dict[str, Any]: ...
    def rebind_property_override(
        self,
        old_target: str,
        old_property: str,
        new_target: str,
        new_property: str = "",
    ) -> None: ...
    def delete_property_override(self, target: str, property: str) -> None: ...
    def remove_child(self, child: Node, delete: bool = False) -> Node | None: ...
    def remove(self, delete: bool = True) -> Node | None: ...
    def reparent(self, parent: Node) -> None: ...
    def get(self, property: str) -> Any: ...
    def get_property(self, property: str) -> Any: ...
    def set(self, property: str, value: Any) -> None:
        """Set an authored property; 'script' accepts a Python resource path or None."""
        ...
    def set_property(self, property: str, value: Any) -> None:
        """Alias for set(), including script resource paths and None."""
        ...
    def property_names(self) -> list[str]: ...
    def to_dict(self) -> dict[str, Any]: ...


class Node3D(Node):
    position: Vector3
    rotation_degrees: Vector3
    scale: Vector3
    visible: bool

    def set_global_transform(
        self,
        position: VectorLike,
        orientation: VectorLike = (1.0, 0.0, 0.0, 0.0),
    ) -> None: ...
    def set_transform(
        self,
        position: VectorLike,
        orientation: VectorLike = (1.0, 0.0, 0.0, 0.0),
    ) -> None: ...


class PhysicsCouplingMode(Enum):
    OneWay: ClassVar[PhysicsCouplingMode]
    TwoWay: ClassVar[PhysicsCouplingMode]


class PhysicsCoupling(Node):
    enabled: bool
    target_body_path: str
    rigid_link_path: str
    mode: PhysicsCouplingMode
    force_scale: float
    torque_scale: float


class PhysicsSettings(Node):
    enabled: bool
    gravity: Vector3
    fixed_time_step: float
    solver: PhysicsSolverType
    integrator: PhysicsIntegratorType
    cone: PhysicsFrictionConeType
    jacobian: PhysicsJacobianType
    iterations: int
    line_search_iterations: int
    no_slip_iterations: int
    convex_collision_iterations: int
    tolerance: float
    line_search_tolerance: float
    no_slip_tolerance: float
    convex_collision_tolerance: float
    impedance_ratio: float
    enable_multiccd: bool
    disable_nativeccd: bool
    disable_gravity: bool
    enable_sleep: bool
    enable_contact_override: bool
    override_margin: float
    override_solref: list[float]
    override_solimp: list[float]
    override_friction: list[float]
    memory_size_mb: int
    dynamic_attachment_pool_mode: DynamicAttachmentPoolMode
    weld_slot_capacity: int
    connect_slot_capacity: int


class DeformableAttachment3D(Node):
    enabled: bool
    deformable_body_path: str
    rigid_link_path: str
    vertex_indices: list[int]
    strength_rate: float


class AttachmentPadMechanism(Enum):
    Vacuum: ClassVar[AttachmentPadMechanism]
    Magnetic: ClassVar[AttachmentPadMechanism]


class AttachmentPadConstraintType(Enum):
    Weld: ClassVar[AttachmentPadConstraintType]
    Connect: ClassVar[AttachmentPadConstraintType]


class AttachmentPad3D(Node3D):
    enabled: bool
    mechanism: AttachmentPadMechanism
    constraint_type: AttachmentPadConstraintType
    pad_normal: Vector3
    pad_radius: float
    contact_point_offsets: list[Vector3]
    engagement_distance: float
    max_alignment_angle_deg: float
    min_engaged_points: int
    max_normal_tension_n: float
    max_tangential_shear_n: float
    max_total_force_n: float
    max_peel_moment_nm: float
    max_twist_moment_nm: float
    max_total_torque_nm: float
    overload_break_time_s: float
    constraint_time_constant: float
    constraint_damping_ratio: float
    constraint_impedance: list[float]
    constraint_torque_scale: float
    visualize_debug: bool


class VelocityCommandDebug3D(Node3D):
    enabled: bool
    show_command_velocity: bool
    show_measured_velocity: bool
    show_yaw_rate: bool
    arrow_scale: float
    z_offset: float


class Robot3D(Node3D):
    collision_exclusions: list[tuple[str, str]]
    source_path: str
    mode: RobotMode


class Link3D(Node3D):
    has_inertial: bool
    mass: float
    center_of_mass: Vector3
    inertia_diagonal: Vector3
    inertia_off_diagonal: Vector3
    inertia_orientation: Quaternion
    gravity_compensation: float
    initial_linear_velocity: Vector3
    initial_angular_velocity: Vector3
    role: LinkRole

    def reset_runtime_state(
        self,
        position: VectorLike,
        orientation: VectorLike = (1.0, 0.0, 0.0, 0.0),
        linear_velocity: VectorLike = (0.0, 0.0, 0.0),
        angular_velocity: VectorLike = (0.0, 0.0, 0.0),
    ) -> None: ...
    def get_runtime_state(self) -> dict[str, Any]: ...
    def set_external_force(
        self, point: VectorLike, force: VectorLike
    ) -> None: ...
    def clear_external_force(self) -> None: ...


class RigidBody3D(Link3D):
    pass


class Joint3D(Node3D):
    joint_type: JointType
    parent_link: str
    child_link: str
    axis: Vector3
    lower_limit: float
    upper_limit: float
    effort_limit: float
    velocity_limit: float
    damping: float
    joint_position: float
    initial_position: float
    initial_velocity: float
    joint_reference_position: float
    mimic_joint: str
    mimic_multiplier: float
    mimic_offset: float
    mimic_stiffness: float
    mimic_damping: float
    mimic_compliance: float
    mimic_damping_ratio: float
    mimic_impedance: list[float]
    armature: float
    friction_loss: float
    actuator_config: dict[str, Any] | None
    affine_actuator_enabled: bool
    affine_actuator_control_gain: float
    affine_actuator_force_offset: float
    affine_actuator_position_gain: float
    affine_actuator_velocity_gain: float
    affine_actuator_inherit_range: float
    drive_mode: JointDriveMode
    drive_stiffness: float
    drive_damping: float
    control_lower_limit: float
    control_upper_limit: float
    force_lower_limit: float
    force_upper_limit: float
    gear: list[float]

    def set_position_target(self, target: float) -> None: ...
    def set_velocity_target(self, target: float) -> None: ...
    def set_effort_target(self, target: float) -> None: ...
    def set_passive(self) -> None: ...
    def set_command(self, command: JointControllerCommand | dict[str, Any]) -> None: ...
    def set_gains(self, gains: JointControllerGains | dict[str, Any]) -> None: ...
    def clear_gains(self) -> None: ...
    def reset_runtime_state(self, position: float, velocity: float = 0.0) -> None: ...
    def get_runtime_state(self) -> dict[str, Any]: ...


class CollisionShape3D(Node3D):
    disabled: bool
    physics_material: dict[str, Any] | None
    collision_layer: int
    collision_mask: int
    contact_offset: float
    rest_offset: float


class MeshInstance3D(Node3D):
    def create_visual_instance(self, material_path: str) -> MeshInstance3D: ...
    surface_color: tuple[float, float, float, float]
    visible_in_rgb: bool
    cast_shadow: bool


class TetrahedralMesh:
    vertices: list[Vector3]
    tetrahedra: npt.NDArray[np.uint32]
    surface_triangles: npt.NDArray[np.uint32]
    vertex_count: int
    tetrahedron_count: int

    def __init__(self) -> None: ...
    def validate(self) -> None: ...


class SurfaceMesh:
    vertices: list[Vector3]
    uv0: list[Vector2]
    triangles: npt.NDArray[np.uint32]
    vertex_count: int
    triangle_count: int

    def __init__(self) -> None: ...
    def validate(self) -> None: ...


class DeformableBodyModel(Enum):
    Volumetric: ClassVar[DeformableBodyModel]
    ThinShell: ClassVar[DeformableBodyModel]


class TactileSensorConfig:
    image_width: int
    image_height: int
    near_plane: float
    far_plane: float
    pixel_size: float
    density: float
    young_modulus: float
    poisson_ratio: float
    damping: float
    friction_coefficient: float
    coat_vertex_indices: list[int]
    stick_vertex_indices: list[int]
    marker_positions: list[Vector2]
    marker_tetrahedra: list[int]
    marker_barycentric: list[Vector4]
    rgb_model: str

    def __init__(self) -> None: ...


class DeformableBody3D(Node3D):
    mesh: TetrahedralMesh | None
    surface_mesh: SurfaceMesh | None
    model: DeformableBodyModel
    density: float
    young_modulus: float
    poisson_ratio: float
    damping: float
    thickness: float
    bending_stiffness: float
    physics_material: dict[str, Any] | None
    kinematic: bool
    collision_layer: int
    collision_mask: int
    self_collision_enabled: bool
    debug_surface_color: tuple[float, float, float, float]
    debug_wireframe_visible: bool
    physics_stable_id: int

    def set_external_forces(self, forces: Sequence[VectorLike]) -> None: ...
    def clear_external_forces(self) -> None: ...
    def get_runtime_state(self) -> dict[str, Any]: ...


class Terrain3D(Node3D):
    box_count: int
    heightfield_count: int
    mesh_patch_count: int
    generator_config: dict[str, Any]
    generation_error: str
    spawn_origins: list[Vector3]
    surface_color: tuple[float, float, float, float]
    color_mode: TerrainColorMode
    height_low_color: tuple[float, float, float, float]
    height_high_color: tuple[float, float, float, float]
    height_range_min: float
    height_range_max: float
    physics_material: dict[str, Any] | None
    collision_layer: int
    collision_mask: int
    contact_offset: float
    rest_offset: float

    def clear_terrain(self) -> None: ...
    def regenerate_terrain(self) -> None: ...
    def add_box(
        self,
        center: Vector3,
        size: Vector3,
        rotation_degrees: Vector3 = (0.0, 0.0, 0.0),
        color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> None: ...
    def add_heightfield(
        self,
        center: Vector3,
        size: VectorLike,
        rows: int,
        cols: int,
        heights: Sequence[float],
        base_thickness: float = 0.1,
        normalized_elevation: Sequence[float] = (),
        z_offset: float = 0.0,
    ) -> None: ...
    def add_mesh_patch(
        self,
        center: Vector3,
        vertices: Sequence[Vector3],
        indices: Sequence[int],
        rotation_degrees: Vector3 = (0.0, 0.0, 0.0),
        color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> None: ...
    def get_heightfield_heights(self, index: int) -> list[float]: ...


class Sensor3D(Node3D):
    enabled: bool
    sensor_period: float
    noise_stddev: float
    noise_model: dict[str, Any] | None
    visualize_debug: bool
    debug_marker_radius: float

    def get_runtime_state(self) -> dict[str, Any]: ...


class IMUSensor3D(Sensor3D):
    pass


class AngularMomentumSensor3D(Sensor3D):
    pass


class ContactSensor3D(Sensor3D):
    radius: float
    min_threshold: float
    max_threshold: float


class TactileSensor3D(Sensor3D):
    config: TactileSensorConfig | None
    gel_mesh: TetrahedralMesh | None
    collision_layer: int
    collision_mask: int


class RayReductionMode(Enum):
    None_: ClassVar[RayReductionMode]
    Min: ClassVar[RayReductionMode]
    Max: ClassVar[RayReductionMode]
    Mean: ClassVar[RayReductionMode]


class RayPatternMode(Enum):
    Custom: ClassVar[RayPatternMode]
    Grid: ClassVar[RayPatternMode]


class RayAlignmentMode(Enum):
    World: ClassVar[RayAlignmentMode]
    Base: ClassVar[RayAlignmentMode]
    Yaw: ClassVar[RayAlignmentMode]


class RayCastSensor3D(Sensor3D):
    sample_offsets: list[Vector3]
    ray_direction: Vector3
    ray_direction_world_space: bool
    max_distance: float
    pattern_mode: RayPatternMode
    grid_size: Vector2
    grid_resolution: float
    ray_alignment: RayAlignmentMode


class TerrainHeightSensor3D(RayCastSensor3D):
    reduction_mode: RayReductionMode


class HeightScanner3D(TerrainHeightSensor3D):
    pass


class RenderBuffer:
    @property
    def name(self) -> str: ...
    @property
    def dtype(self) -> str: ...
    @property
    def device(self) -> str: ...
    @property
    def shape(self) -> list[int]: ...
    @property
    def nbytes(self) -> int: ...
    def numpy(self) -> np.ndarray: ...
    def __dlpack__(self, *, stream: int | None = None) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...


class CameraProjectionType(Enum):
    Perspective: Any
    Orthogonal: Any


class CameraOpticalFrame(Enum):
    OpenGL: Any
    OpenCV: Any


class CameraIntrinsicsMode(Enum):
    FieldOfView: Any
    Pinhole: Any


class Camera3D(Node3D):
    fov_y: float
    z_near: float
    z_far: float
    projection_type: CameraProjectionType
    ortho_size: float
    image_width: int
    image_height: int
    optical_frame: CameraOpticalFrame
    intrinsics_mode: CameraIntrinsicsMode
    fx: float
    fy: float
    cx: float
    cy: float
    stereo_baseline: float
    frame_id: str
    def set_pinhole_intrinsics(
        self, width: int, height: int, fx: float, fy: float, cx: float, cy: float
    ) -> None: ...
    def set_look_at(
        self, eye: Vector3, target: Vector3, up: Vector3 = (0.0, 0.0, 1.0)
    ) -> None: ...
    def intrinsics(self, width: int = 0, height: int = 0) -> dict[str, Any]: ...
    def extrinsics(self) -> dict[str, Any]: ...


class ObservationSnapshot:
    @property
    def simulation_time(self) -> float: ...
    @property
    def simulation_tick(self) -> int: ...
    @property
    def simulation_epoch(self) -> int: ...
    @property
    def environment_epoch(self) -> int: ...
    @property
    def environment_id(self) -> int: ...
    @property
    def has_simulation_state(self) -> bool: ...
    @property
    def cameras(self) -> list[dict[str, Any]]: ...
    def find_camera(self, path_or_name: str) -> dict[str, Any] | None: ...
    @property
    def attachment_pads(self) -> list[dict[str, Any]]: ...
    def find_attachment_pad(self, robot_name: str, pad_name: str) -> dict[str, Any] | None: ...
    @property
    def dynamic_attachments(self) -> list[dict[str, Any]]: ...
    def find_dynamic_attachment(self, attachment_id: str) -> dict[str, Any] | None: ...
    def find_link_state(self, robot_name: str, link_name: str) -> dict[str, Any] | None: ...
    @property
    def physics_state(self) -> dict[str, Any] | None: ...


class RenderFrame:
    @property
    def frame_index(self) -> int: ...
    @property
    def simulation_time(self) -> float: ...
    @property
    def simulation_tick(self) -> int: ...
    @property
    def simulation_epoch(self) -> int: ...
    @property
    def environment_epoch(self) -> int: ...
    @property
    def environment_id(self) -> int: ...
    @property
    def has_simulation_state(self) -> bool: ...
    @property
    def frame_id(self) -> str: ...
    @property
    def camera_name(self) -> str: ...
    @property
    def camera_path(self) -> str: ...
    @property
    def stereo_baseline_m(self) -> float: ...
    @property
    def stereo_pair_id(self) -> str: ...
    @property
    def intrinsics(self) -> dict[str, Any]: ...
    @property
    def extrinsics(self) -> dict[str, Any]: ...
    @property
    def instance_id_to_path(self) -> dict[int, str]: ...
    @property
    def semantic_id_to_label(self) -> dict[int, str]: ...
    def keys(self) -> list[str]: ...
    def __getitem__(self, output: str) -> RenderBuffer: ...
    def __contains__(self, output: object) -> bool: ...
    def __len__(self) -> int: ...


class StereoCameraFrame:
    left: RenderFrame
    right: RenderFrame
    simulation_time: float
    simulation_tick: int
    simulation_epoch: int
    environment_epoch: int
    environment_id: int
    has_simulation_state: bool
    pair_id: str
    baseline_m: float
    @property
    def left_from_right_optical(self) -> np.ndarray: ...
    @property
    def left_from_right_opencv(self) -> np.ndarray: ...


class RenderProduct:
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def device(self) -> str: ...


def set_project_path(project_path: str) -> None: ...
def load_scene(scene_path: str) -> Scene: ...
def create_node(type_name: str, name: str = "") -> Node: ...
def transaction(name: str = "Scene Transaction") -> SceneTransaction: ...
def undo() -> bool: ...
def redo() -> bool: ...
def create_box_collision(name: str, size: Vector3, position: Vector3 = (0.0, 0.0, 0.0)) -> CollisionShape3D: ...
def create_box_visual(name: str, size: Vector3, position: Vector3 = (0.0, 0.0, 0.0)) -> MeshInstance3D: ...
def create_cylinder_collision(name: str, radius: float, height: float, position: Vector3 = (0.0, 0.0, 0.0)) -> CollisionShape3D: ...
def create_cylinder_visual(name: str, radius: float, height: float, position: Vector3 = (0.0, 0.0, 0.0), z_up: bool = True) -> MeshInstance3D: ...
def create_sphere_collision(name: str, radius: float, position: Vector3 = (0.0, 0.0, 0.0)) -> CollisionShape3D: ...
def create_sphere_visual(name: str, radius: float, position: Vector3 = (0.0, 0.0, 0.0)) -> MeshInstance3D: ...
def create_plane_collision(name: str, position: Vector3 = (0.0, 0.0, 0.0)) -> CollisionShape3D: ...
def create_plane_visual(name: str, size: Vector2, position: Vector3 = (0.0, 0.0, 0.0)) -> MeshInstance3D: ...
def save_scene(root: Node, path: str, flatten: bool = False) -> None: ...
def import_mjcf_scene(
    xml_path: str,
    scene_path: str,
    name: str | None = None,
    script: str | None = None,
    import_physics_settings: bool = False,
) -> None: ...
def load_resource(path: str, type_hint: str = "") -> dict[str, Any]: ...
def _node_from_id(id: int, context: AppContext | None = None) -> Node | None: ...
def create_test_scene() -> Scene: ...
def backend_infos() -> list[dict[str, Any]]: ...
def get_build_real_precision() -> str: ...
def extract_scene_descriptor(
    scene_path: str,
    require_double_precision: bool = ...,
    include_compiled_mujoco_artifact: bool = ...,
    fail_on_unresolved_overrides: bool = ...,
    fail_on_compile_warnings: bool = ...,
    require_authored_stable_ids: bool = ...,
) -> dict[str, Any]: ...
def validate_readonly_scene(
    scene_path: str,
    require_double_precision: bool = ...,
    include_compiled_mujoco_artifact: bool = ...,
    fail_on_unresolved_overrides: bool = ...,
    fail_on_compile_warnings: bool = ...,
    require_authored_stable_ids: bool = ...,
    check_initial_self_contacts: bool = ...,
    initial_self_contact_penetration_threshold_m: float = ...,
    fail_on_initial_self_contact: bool = ...,
) -> dict[str, Any]: ...
def export_readonly_scene_bundle(
    scene_path: str,
    output_dir: str,
    require_double_precision: bool = ...,
    include_compiled_mujoco_artifact: bool = ...,
    fail_on_unresolved_overrides: bool = ...,
    fail_on_compile_warnings: bool = ...,
    overwrite: bool = ...,
    require_authored_stable_ids: bool = ...,
    check_initial_self_contacts: bool = ...,
    initial_self_contact_penetration_threshold_m: float = ...,
    fail_on_initial_self_contact: bool = ...,
) -> dict[str, Any]: ...
def verify_readonly_scene_bundle(
    bundle_dir: str,
    require_double_precision: bool = ...,
    verify_sha256: bool = ...,
    against_project_dir: str = ...,
    source_scene_override: str = ...,
) -> dict[str, Any]: ...
def run_scene_catalog_batch(
    catalog_path: str,
    mode: str = ...,
    overwrite: bool = ...,
    allow_f32_override: bool = ...,
    fail_on_warnings_override: bool = ...,
    require_authored_stable_ids_override: bool = ...,
    fail_on_initial_self_contact_override: bool = ...,
) -> dict[str, Any]: ...
def diff_readonly_scene_bundles(
    before_bundle_dir: str,
    after_bundle_dir: str,
    require_double_precision: bool = ...,
    position_tolerance_m: float = ...,
    angle_tolerance_deg: float = ...,
    mass_tolerance_kg: float = ...,
    param_tolerance: float = ...,
) -> dict[str, Any]: ...
def set_debug_arrows(debug_arrows: object) -> None: ...
def clear_debug_arrows() -> None: ...
def version() -> str: ...
def version_info() -> dict[str, Any]: ...

class SimulationMicrostepResult:
    completed: bool
    advanced_time: float
    state_valid: bool
    requires_reset: bool
    error: str
    failure_stage: str
    failing_shard: int
    def __init__(self) -> None: ...

class SimulationEnvironmentProgress:
    completed_microsteps: int
    completed_ticks: int
    advanced_time: float
    completed: bool
    state_valid: bool
    requires_reset: bool
    error: str
    failure_stage: str
    failing_shard: int

class SimulationStepResult:
    completed: bool
    environments: list[SimulationEnvironmentProgress]

class SimulationEnvironmentClock:
    episode: int
    tick: int
    microstep: int
    time: float
    faulted: bool

class SimulationRuntimeInfo:
    provider_name: str
    device: str
    graph_status: str
    environment_count: int
    fixed_time_step: float
    controlled_joint_count: int
    capacities: dict[str, int]

class SimulationContactBody:
    robot_name: str
    link_name: str
    shape_name: str

class SimulationContact:
    environment: int
    body: SimulationContactBody
    other_body: SimulationContactBody
    position: list[float]
    normal: list[float]
    force: list[float]
    torque: list[float]
    normal_impulse: float
    distance: float

class SimulationSnapshot:
    contacts: list[SimulationContact]
    epoch: int
    environments: list[int]
    clocks: list[SimulationEnvironmentClock]
    fields: list[str]
    def buffer(self, name: str) -> Any: ...

class SimulationCompletion:
    operation: str
    epoch: int
    step: SimulationStepResult
    clocks: list[SimulationEnvironmentClock]
    info: SimulationRuntimeInfo
    snapshot: SimulationSnapshot | None
    error: str
    presentation_error: str
    elapsed_seconds: float
    snapshot_skipped: bool

class _SimulationExecutor:
    def __init__(self) -> None: ...
    def advance(self, dt: float) -> list[SimulationMicrostepResult]: ...
    def reset(self, environments: Sequence[int]) -> None: ...
    def close(self) -> None: ...

class _SimulationSession:
    def __init__(self, executor: _SimulationExecutor, environment_count: int,
                 microstep_dt: float, substeps: int = 1) -> None: ...
    def step(self, ticks: int = 1) -> SimulationStepResult: ...
    def reset(self, environments: Sequence[int] = ...) -> None: ...
    def close(self) -> None: ...
    clocks: list[SimulationEnvironmentClock]
    fixed_time_step: float
    closed: bool

class _SimulationDataWorker:
    def __init__(self) -> None: ...
    def install(self, recipe: str, epoch: int, fields: Sequence[str],
                environments: Sequence[int], interval: float) -> bool: ...
    def step(self, commands: dict[str, Any], ticks: int, epoch: int) -> bool: ...
    def reset(self, environments: Sequence[int], epoch: int) -> bool: ...
    def subscribe(self, fields: Sequence[str], environments: Sequence[int],
                  interval: float, epoch: int) -> bool: ...
    def poll(self) -> SimulationCompletion | None: ...
    def retire(self) -> None: ...
    def shutdown(self) -> None: ...
    ready: bool
    pending: bool

class SceneBundleLoadErrorCode:
    Ok: SceneBundleLoadErrorCode
    InvalidArgument: SceneBundleLoadErrorCode
    MissingDirectoryOrFile: SceneBundleLoadErrorCode
    IntegrityMismatch: SceneBundleLoadErrorCode
    UnsupportedSchemaVersion: SceneBundleLoadErrorCode
    JsonParseError: SceneBundleLoadErrorCode
    ValidationError: SceneBundleLoadErrorCode
    PrecisionMismatch: SceneBundleLoadErrorCode
    MissingCompiledPhysicsArtifact: SceneBundleLoadErrorCode
    BackendUnavailable: SceneBundleLoadErrorCode
    PhysicsModelLoadFailed: SceneBundleLoadErrorCode
    ModelDescriptorMismatch: SceneBundleLoadErrorCode
    InitialStateMismatch: SceneBundleLoadErrorCode
    Cancelled: SceneBundleLoadErrorCode

class SceneBundleRuntimeLoadResult:
    ok: bool
    error_code: SceneBundleLoadErrorCode
    error_code_name: str
    error: str
    def __bool__(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...

class BundleRuntimeStepResult:
    ok: bool
    ticks_executed: int
    advanced_time_s: float
    paused: bool
    faulted: bool
    state_valid: bool
    error: str
    def __bool__(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...

class BundleRuntimeCheckpoint:
    def __init__(self) -> None: ...
    valid: bool
    bundle_digest: str
    paused: bool
    accumulator_s: float
    clock: SimulationEnvironmentClock
    def __bool__(self) -> bool: ...

class SceneBundleRuntime:
    def __init__(self) -> None: ...
    def __enter__(self) -> SceneBundleRuntime: ...
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool: ...
    def load(
        self,
        bundle_dir: Any,
        allow_f32_preview: bool = False,
        keyframe_tolerance: float = 0.0,
        start_paused: bool = True,
        default_max_sub_steps: int = 8,
        require_complete_sensor_descriptors: bool = False,
    ) -> SceneBundleRuntimeLoadResult: ...
    def unload(self) -> None: ...
    is_loaded: bool
    last_error: str
    has_incomplete_sensors: bool
    sensor_diagnostics: list[str]
    def validate_required_sensors_for_closed_loop(
        self, sensor_refs: Sequence[str]
    ) -> dict[str, Any]: ...
    def get_bundle_info(self) -> dict[str, Any] | None: ...
    def get_descriptor(self) -> dict[str, Any] | None: ...
    def set_paused(self, paused: bool) -> bool: ...
    def play(self) -> bool: ...
    def pause(self) -> bool: ...
    is_paused: bool
    def step(self, ticks: int = 1) -> BundleRuntimeStepResult: ...
    def advance(self, dt_s: float, max_sub_steps: int = 0) -> BundleRuntimeStepResult: ...
    def reset(self) -> bool: ...
    episode: int
    tick: int
    sim_time_s: float
    fixed_time_step_s: float
    accumulator_s: float
    is_faulted: bool
    is_state_valid: bool
    def set_joint_control(
        self,
        robot_name: str,
        joint_name: str,
        control_mode: PhysicsJointControlMode | str,
        target: float,
    ) -> bool: ...
    def set_joint_command(
        self,
        robot_name: str,
        joint_name: str,
        command: JointControllerCommand | dict[str, Any],
    ) -> bool: ...
    def set_joint_gains(
        self,
        robot_name: str,
        joint_name: str,
        gains: JointControllerGains | dict[str, Any],
    ) -> bool: ...
    def clear_joint_gains(self, robot_name: str, joint_name: str) -> bool: ...
    def set_link_external_force(
        self,
        robot_name: str,
        link_name: str,
        point_world_m: Sequence[float],
        force_world_n: Sequence[float],
    ) -> bool: ...
    def set_link_spring_force(
        self,
        robot_name: str,
        link_name: str,
        local_point_m: Sequence[float],
        target_point_world_m: Sequence[float],
        force_hint_n: Sequence[float],
    ) -> bool: ...
    def clear_external_forces(self) -> None: ...
    def get_dynamic_attachment_pool_capacity(self) -> dict[str, int]: ...
    def create_dynamic_attachment(self, spec: dict[str, Any]) -> dict[str, Any]: ...
    def release_dynamic_attachment(self, handle: dict[str, Any]) -> bool: ...
    def clear_dynamic_attachments(self) -> None: ...
    def query_attachment_pad_engagement(
        self,
        robot_name: str,
        pad_name: str,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    def attach_attachment_pad(
        self,
        robot_name: str,
        pad_name: str,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    def release_attachment_pad(self, robot_name: str, pad_name: str) -> bool: ...
    def query_attachment_pad_wrench(
        self,
        robot_name: str,
        pad_name: str,
        reference_point_world: Sequence[float] | None = None,
    ) -> dict[str, Any]: ...
    def set_attachment_pad_observation_fault(
        self,
        robot_name: str,
        pad_name: str,
        faulted: bool,
        reason: str = "missing_equality_rows",
    ) -> bool: ...
    def get_observation(self, as_numpy: bool = False) -> dict[str, Any]: ...
    def get_generalized_state(self, as_numpy: bool = True) -> dict[str, Any] | None: ...
    def capture_checkpoint(self) -> BundleRuntimeCheckpoint | None: ...
    def restore_checkpoint(self, checkpoint: BundleRuntimeCheckpoint) -> bool: ...

SCENE_DOCUMENT_VERSION: int

app: ModuleType
physics: ModuleType
rl: ModuleType
scene: ModuleType
sim: ModuleType
