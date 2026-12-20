"""Declarative data types for Gobot motion planning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

Link = tuple[str, str]
JointName = tuple[str, str]

TRAJECTORY_SCHEMA_VERSION = 1
TRAJECTORY_FORMAT = "gobot.trajectory"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant '{token}' is not allowed in .gtraj.json")


def _normalize_joint_name_str(item: str | JointName) -> str:
    if isinstance(item, str):
        if not item:
            raise ValueError("joint_names must not contain empty strings")
        return item
    if (
        isinstance(item, tuple)
        and len(item) == 2
        and isinstance(item[0], str)
        and isinstance(item[1], str)
        and item[0]
        and item[1]
    ):
        return f"{item[0]}::{item[1]}"
    raise ValueError(f"Invalid joint name entry {item!r}; expected non-empty str or (robot, joint) tuple")


def _parse_json_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"Field '{label}' must contain finite numbers")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"Field '{label}' contains non-finite value")
    return f


def _parse_json_matrix(raw: Any, rows: int, cols: int, label: str) -> np.ndarray:
    if not isinstance(raw, list) or len(raw) != rows:
        raise ValueError(f"Field '{label}' must be a 2D list of shape [{rows}, {cols}]")
    out = np.empty((rows, cols), dtype=np.float64)
    for r, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != cols:
            raise ValueError(f"Field '{label}' row {r} must be a list of length {cols}")
        for c, val in enumerate(row):
            out[r, c] = _parse_json_float(val, f"{label}[{r}][{c}]")
    return out


def _normalize_tol(value: float | Sequence[float]) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(3, float(arr), dtype=np.float64)
    if arr.shape != (3,) or np.isnan(arr).any() or (arr < 0).any():
        raise ValueError("tolerance must be a nonnegative scalar or 3-vector (inf marks a free axis)")
    return arr


@dataclass(frozen=True)
class PoseConstraint:
    """World-space pose constraint with per-axis tolerances (inf = free axis)."""

    link: Link
    position: Sequence[float] | np.ndarray | None = None
    rotation: Sequence[Sequence[float]] | np.ndarray | None = None
    position_tolerance: float | Sequence[float] = 1e-4
    rotation_tolerance: float | Sequence[float] = 1e-3
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.position is None and self.rotation is None:
            raise ValueError("PoseConstraint requires position, rotation, or both")
        _normalize_tol(self.position_tolerance)
        _normalize_tol(self.rotation_tolerance)
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("weight must be finite and positive")


@dataclass(frozen=True)
class PathConstraint:
    """Apply a PoseConstraint across multiple (or all) trajectory waypoints."""

    constraint: PoseConstraint
    timesteps: slice | Sequence[int] | None = None


@dataclass(frozen=True)
class PlanningGroup:
    """Named subset of movable joints to optimize while holding other joints fixed."""

    name: str
    active_joints: tuple[JointName, ...]


@dataclass(frozen=True)
class SolverConfig:
    """Configuration for hybrid global/local trajectory planning and time-scaling."""

    waypoints: int = 16
    margin: float = 0.002
    world_margin: float | None = None
    collision_substeps: int = 8
    max_segment_length: float | None = None
    iterations: int = 40
    stop_at_endpoints: bool = False
    first_feasible: bool = True
    use_global_seeding: bool = True
    num_seeds: int = 1
    rrt_timeout_s: float = 0.35
    rrt_step_size: float = 0.25
    rrt_max_iterations: int = 4000
    rrt_shortcut_iters: int = 64
    velocity_scale: float = 1.0
    acceleration_scale: float = 1.0
    jerk_scale: float = 1.0
    spline_order: int = 3
    strict_ccd: bool = False
    dt: float | None = None
    retime: bool = True
    retimer: str = "builtin"

    def __post_init__(self) -> None:
        if self.spline_order not in (3, 5):
            raise ValueError("spline_order must be 3 (cubic Hermite) or 5 (quintic Hermite)")
        if self.retimer not in ("builtin", "toppra"):
            raise ValueError("retimer must be 'builtin' or 'toppra'")
        if not math.isfinite(self.velocity_scale) or self.velocity_scale <= 0.0:
            raise ValueError("velocity_scale must be finite and positive")
        if not math.isfinite(self.acceleration_scale) or self.acceleration_scale <= 0.0:
            raise ValueError("acceleration_scale must be finite and positive")
        if not math.isfinite(self.jerk_scale) or self.jerk_scale <= 0.0:
            raise ValueError("jerk_scale must be finite and positive")
        if self.dt is not None and (not math.isfinite(self.dt) or self.dt <= 0.0):
            raise ValueError("dt must be finite and positive")
        if self.retimer == "toppra":
            if self.dt is not None or not self.retime:
                raise ValueError("retimer='toppra' requires free timing (dt=None, retime=True)")
            if not self.stop_at_endpoints:
                raise ValueError(
                    "retimer='toppra' requires stop_at_endpoints=True (stationary goal; explicit moving start is supported)"
                )

    @property
    def effective_world_margin(self) -> float:
        return self.margin if self.world_margin is None else self.world_margin


JointConfig = Sequence[float] | np.ndarray
GoalSpec = JointConfig | Sequence[PoseConstraint] | Sequence[Sequence[PoseConstraint]]


def _validate_manifold_constraints(constraints: Sequence[PoseConstraint]) -> None:
    """Validate that manifold constraints use strictly positive tolerances (> 0 or +inf)."""
    for c in constraints:
        if not isinstance(c, PoseConstraint):
            raise TypeError("manifold_constraints entries must be PoseConstraint instances")
        if c.position is not None:
            pt = _normalize_tol(c.position_tolerance)
            if (pt <= 0.0).any():
                raise ValueError(
                    "manifold_constraints require strictly positive position_tolerance (> 0 or inf); "
                    "zero tolerance is not supported"
                )
        if c.rotation is not None:
            rt = _normalize_tol(c.rotation_tolerance)
            if (rt <= 0.0).any():
                raise ValueError(
                    "manifold_constraints require strictly positive rotation_tolerance (> 0 or inf); "
                    "zero tolerance is not supported"
                )


@dataclass(frozen=True)
class MotionPlanRequest:
    """Declarative request for single- or multi-goal motion planning.

    Note: ``manifold_constraints`` must use strictly positive tolerances (``> 0`` or ``inf``);
    zero tolerances are rejected at request construction.
    """

    start: JointConfig | Sequence[PoseConstraint]
    goal: GoalSpec
    waypoint_targets: Mapping[int, PoseConstraint | JointConfig] | None = None
    path_constraints: Sequence[PathConstraint] = ()
    seed: np.ndarray | None = None
    start_seed: JointConfig | None = None
    goal_seed: JointConfig | None = None
    group: str | PlanningGroup | Sequence[JointName] | None = None
    config: SolverConfig = field(default_factory=SolverConfig)
    manifold_constraints: Sequence[PoseConstraint] = ()
    start_velocity: JointConfig | None = None
    start_acceleration: JointConfig | None = None

    def __post_init__(self) -> None:
        if self.manifold_constraints:
            _validate_manifold_constraints(self.manifold_constraints)
        if self.start_acceleration is not None and self.config.spline_order != 5:
            raise ValueError("start_acceleration is only supported when config.spline_order == 5")


@dataclass(frozen=True)
class Trajectory:
    """Time-parameterized joint trajectory supporting C^1 cubic (order 3) and C^2 quintic (order 5) Hermite sampling."""

    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray
    dt: float | None = None
    spline_order: int = 3
    joint_names: tuple[str, ...] | None = None
    robot_name: str | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.spline_order not in (3, 5):
            raise ValueError("spline_order must be 3 (cubic Hermite) or 5 (quintic Hermite)")

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0]) if len(self.times) else 0.0

    @property
    def num_waypoints(self) -> int:
        return int(self.positions.shape[0])

    def _eval(self, t: float | np.ndarray, *, return_jerk: bool):
        from gobot import _coal_native as _native

        scalar = np.ndim(t) == 0
        ts = np.ascontiguousarray(np.atleast_1d(np.asarray(t, dtype=np.float64)))
        out = _native.evaluate_trajectory(
            np.ascontiguousarray(self.times, dtype=np.float64),
            np.ascontiguousarray(self.positions, dtype=np.float64),
            np.ascontiguousarray(self.velocities, dtype=np.float64),
            np.ascontiguousarray(self.accelerations, dtype=np.float64),
            ts,
            int(self.spline_order),
            bool(return_jerk),
        )
        if scalar:
            return tuple(arr[0] for arr in out)
        return out

    def sample(self, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (position, velocity, acceleration) at time(s) t via the shared C++ spline evaluator."""
        return self._eval(t, return_jerk=False)

    def sample_with_jerk(self, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (position, velocity, acceleration, jerk) at time(s) t via the shared C++ spline evaluator."""
        return self._eval(t, return_jerk=True)

    def to_dict(
        self,
        *,
        joint_names: Sequence[str | JointName] | None = None,
        robot_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Serialize to Gobot `.gtraj.json` Schema v1 dictionary."""
        times = np.asarray(self.times, dtype=np.float64)
        positions = np.asarray(self.positions, dtype=np.float64)
        velocities = np.asarray(self.velocities, dtype=np.float64)
        accelerations = np.asarray(self.accelerations, dtype=np.float64)
        if times.ndim != 1 or times.shape[0] < 2:
            raise ValueError("Trajectory times must be a 1D array of length >= 2")
        T = int(times.shape[0])
        if positions.ndim != 2 or positions.shape[0] != T or positions.shape[1] < 1:
            raise ValueError("Trajectory positions must have shape [T>=2, J>=1]")
        J = int(positions.shape[1])
        if velocities.shape != (T, J) or accelerations.shape != (T, J):
            raise ValueError("Trajectory velocities and accelerations must match positions shape")
        if (
            not np.isfinite(times).all()
            or not np.isfinite(positions).all()
            or not np.isfinite(velocities).all()
            or not np.isfinite(accelerations).all()
        ):
            raise ValueError("Trajectory arrays must be finite")
        if not np.all(np.diff(times) > 0.0):
            raise ValueError("Trajectory timestamps must be strictly increasing")
        if self.dt is not None and (isinstance(self.dt, bool) or not math.isfinite(self.dt) or self.dt <= 0.0):
            raise ValueError("Trajectory dt must be None or a finite positive number")

        raw_names = self.joint_names if joint_names is None else joint_names
        if raw_names is None:
            raise ValueError("joint_names must be provided when exporting a Trajectory without embedded joint_names")
        resolved_names = [_normalize_joint_name_str(item) for item in raw_names]
        if len(resolved_names) != J:
            raise ValueError(f"joint_names length ({len(resolved_names)}) must match trajectory joint count ({J})")
        if len(set(resolved_names)) != J:
            raise ValueError("joint_names must not contain duplicate entries")

        resolved_robot = self.robot_name if robot_name is None else robot_name
        if resolved_robot is None:
            prefixes = {n.split("::", 1)[0] for n in resolved_names if "::" in n}
            resolved_robot = next(iter(prefixes)) if len(prefixes) == 1 else ""
        if not isinstance(resolved_robot, str):
            raise ValueError("robot_name must be a string")

        raw_meta = self.metadata if metadata is None else metadata
        if raw_meta is None:
            resolved_meta: dict[str, Any] = {}
        elif isinstance(raw_meta, Mapping):
            resolved_meta = dict(raw_meta)
        else:
            raise ValueError("metadata must be a mapping or None")

        return {
            "schema_version": TRAJECTORY_SCHEMA_VERSION,
            "format": TRAJECTORY_FORMAT,
            "robot_name": resolved_robot,
            "joint_names": resolved_names,
            "spline_order": int(self.spline_order),
            "dt": None if self.dt is None else float(self.dt),
            "times": [float(t) for t in times.tolist()],
            "positions": positions.tolist(),
            "velocities": velocities.tolist(),
            "accelerations": accelerations.tolist(),
            "metadata": resolved_meta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Trajectory:
        """Deserialize and strictly validate a Gobot `.gtraj.json` Schema v1 dictionary."""
        if not isinstance(data, Mapping):
            raise ValueError("Trajectory JSON root must be an object")

        schema_version = data.get("schema_version")
        if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version != TRAJECTORY_SCHEMA_VERSION:
            raise ValueError(f"Unsupported or missing schema_version (expected integer {TRAJECTORY_SCHEMA_VERSION})")
        if data.get("format") != TRAJECTORY_FORMAT:
            raise ValueError(f"Unsupported or missing format (expected '{TRAJECTORY_FORMAT}')")

        robot_name = data.get("robot_name")
        if not isinstance(robot_name, str):
            raise ValueError("Missing or invalid string field 'robot_name'")

        raw_jnames = data.get("joint_names")
        if not isinstance(raw_jnames, list) or len(raw_jnames) == 0:
            raise ValueError("Missing or empty list field 'joint_names'")
        jnames: list[str] = []
        seen: set[str] = set()
        for idx, entry in enumerate(raw_jnames):
            if not isinstance(entry, str) or not entry:
                raise ValueError(f"joint_names[{idx}] must be a non-empty string")
            if entry in seen:
                raise ValueError(f"joint_names contains duplicate entry '{entry}'")
            seen.add(entry)
            jnames.append(entry)
        J = len(jnames)

        spline_order = data.get("spline_order")
        if isinstance(spline_order, bool) or not isinstance(spline_order, int) or spline_order not in (3, 5):
            raise ValueError("Field 'spline_order' must be integer 3 or 5")

        if "dt" not in data:
            raise ValueError("Missing required field 'dt' (number or null)")
        raw_dt = data["dt"]
        dt_val: float | None
        if raw_dt is None:
            dt_val = None
        else:
            dt_val = _parse_json_float(raw_dt, "dt")
            if dt_val <= 0.0:
                raise ValueError("Field 'dt' must be null or a finite positive number")

        raw_times = data.get("times")
        if not isinstance(raw_times, list) or len(raw_times) < 2:
            raise ValueError("Field 'times' must be a list of at least 2 timestamps")
        times = np.array([_parse_json_float(v, f"times[{i}]") for i, v in enumerate(raw_times)], dtype=np.float64)
        if not np.all(np.diff(times) > 0.0):
            raise ValueError("Field 'times' must be strictly increasing")
        T = int(times.shape[0])

        positions = _parse_json_matrix(data.get("positions"), T, J, "positions")
        velocities = _parse_json_matrix(data.get("velocities"), T, J, "velocities")
        accelerations = _parse_json_matrix(data.get("accelerations"), T, J, "accelerations")

        raw_meta = data.get("metadata")
        if raw_meta is None:
            meta: dict[str, Any] = {}
        elif isinstance(raw_meta, Mapping):
            meta = dict(raw_meta)
        else:
            raise ValueError("Field 'metadata' must be a JSON object or null")

        return cls(
            times=times,
            positions=positions,
            velocities=velocities,
            accelerations=accelerations,
            dt=dt_val,
            spline_order=spline_order,
            joint_names=tuple(jnames),
            robot_name=robot_name,
            metadata=meta,
        )

    def save_json(
        self,
        path: str | os.PathLike[str],
        *,
        joint_names: Sequence[str | JointName] | None = None,
        robot_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        indent: int = 2,
    ) -> Path:
        """Write this trajectory to a `.gtraj.json` Schema v1 UTF-8 file."""
        payload = self.to_dict(joint_names=joint_names, robot_name=robot_name, metadata=metadata)
        text = json.dumps(payload, indent=indent, allow_nan=False) + "\n"
        out_path = Path(path)
        if out_path.parent and not out_path.parent.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | os.PathLike[str]) -> Trajectory:
        """Read and validate a `.gtraj.json` Schema v1 UTF-8 file."""
        text = Path(path).read_text(encoding="utf-8")
        data = json.loads(text, parse_constant=_reject_json_constant)
        return cls.from_dict(data)


@dataclass(frozen=True)
class PlanDiagnostics:
    """Timing breakdown, solver counts, and collision witness diagnostics."""

    total_ms: float = 0.0
    ik_ms: float = 0.0
    seed_ms: float = 0.0
    sqp_ms: float = 0.0
    validate_ms: float = 0.0
    retime_ms: float = 0.0
    qp_calls: int = 0
    sqp_iterations: int = 0
    seed_strategy: str = "straight"
    witnesses: np.ndarray | None = None
    timed_out: bool = False
    cancelled: bool = False
    retimer_solve_path: str = ""
    retimer_used_fallback: bool = False
    retimer_fallback_reason: str = ""


class ExecutionState(str, Enum):
    """State of the online safety-guarded trajectory executor."""

    IDLE = "idle"
    EXECUTING = "executing"
    BRAKING = "braking"
    STOPPED = "stopped"
    EMERGENCY_STOP = "emergency_stop"


class HandoffOutcome(str, Enum):
    """Outcome of a single online executor handoff / safety-gate step."""

    COMMITTED = "committed"
    CONTINUED_ACTIVE = "continued_active"
    ENTERED_BRAKING = "entered_braking"
    CONTINUED_BRAKING = "continued_braking"
    REACHED_STOPPED = "reached_stopped"
    TRIGGERED_EMERGENCY_STOP = "triggered_emergency_stop"
    REJECTED_IN_EMERGENCY_STOP = "rejected_in_emergency_stop"


class PlanDiscardReason(str, Enum):
    """Why a candidate plan was rejected by the online executor."""

    NONE = "none"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    PLAN_FAILED = "plan_failed"
    STALE_WORLD_VERSION = "stale_world_version"
    UNSAFE_EXECUTION_PREFIX = "unsafe_execution_prefix"
    HANDOFF_DISCONTINUITY = "handoff_discontinuity"
    EMERGENCY_STOP_LATCHED = "emergency_stop_latched"
    INVALID_EXECUTOR_STATE = "invalid_executor_state"
    INVALID_EXECUTION_TIME = "invalid_execution_time"
    CANDIDATE_UNCERTIFIED = "candidate_uncertified"


@dataclass(frozen=True)
class ExecutorStepResult:
    """Result returned by OnlineTrajectoryExecutor safety-gate transitions."""

    state: ExecutionState
    outcome: HandoffOutcome
    discard_reason: PlanDiscardReason = PlanDiscardReason.NONE
    world_version: int = 0
    prefix_safe: bool = True
    braking_certified: bool = False
    max_pos_jump: float = 0.0
    max_vel_jump: float = 0.0
    max_acc_jump: float = 0.0
    prefix_validate_ms: float = 0.0
    candidate_certify_ms: float = 0.0
    suffix_validate_ms: float = 0.0
    braking_certify_ms: float = 0.0
    total_ms: float = 0.0
    reason: str | None = None


@dataclass(frozen=True)
class IKResult:
    positions: np.ndarray | None
    reason: str | None = None

    @property
    def success(self) -> bool:
        return self.positions is not None


@dataclass(frozen=True)
class BatchIKResult:
    positions: np.ndarray
    success: np.ndarray
    reasons: tuple[str | None, ...]


@dataclass(frozen=True)
class SyncResult:
    """Summary of an incremental PlanningWorld synchronization."""

    version: int
    topology_version: int
    changed: bool
    poses_updated: int = 0
    shapes_added: int = 0
    shapes_removed: int = 0
    shapes_replaced: int = 0
    robot_bases_updated: int = 0
    export_ms: float = 0.0
    diff_ms: float = 0.0
    commit_ms: float = 0.0


@dataclass(frozen=True)
class PlanResult:
    """A successful trajectory maps request slots to knot rows via `waypoint_indices`.

    On a dense BiRRT fallback, free interior slots refer to the nearest knots
    at uniform joint-space arc-length intervals between the endpoints.
    """

    trajectory: Trajectory | None
    initial_positions: np.ndarray | None = None
    goal_index: int = 0
    reason: str | None = None
    diagnostics: PlanDiagnostics = field(default_factory=PlanDiagnostics)
    world_version: int = 0
    waypoint_indices: np.ndarray | None = None

    @property
    def success(self) -> bool:
        return self.trajectory is not None

    @property
    def positions(self) -> np.ndarray | None:
        return None if self.trajectory is None else self.trajectory.positions

    @property
    def dt(self) -> float | None:
        return None if self.trajectory is None else self.trajectory.dt


@dataclass(frozen=True)
class BatchPlanResult:
    """Batch of individually verified spline trajectories.

    For playback, use `results[i].trajectory.sample(t)`. The `positions` array
    holds the spline knots for inspection, padded by repeating each last knot.
    Use `results[i].trajectory.num_waypoints` for the original row length.
    Linear interpolation of these arrays requires separate polyline validation.
    """

    results: tuple[PlanResult, ...]
    positions: np.ndarray
    success: np.ndarray
    reasons: tuple[str | None, ...]
    initial_positions: np.ndarray
    world_version: int = 0


@dataclass(frozen=True)
class CartesianWaypoint:
    """Target waypoint for linear (MoveL) or directed circular arc (MoveC) Cartesian path planning."""

    position: Sequence[float] | np.ndarray
    rotation: Sequence[Sequence[float]] | np.ndarray | None = None
    motion_type: str = "linear"
    via_position: Sequence[float] | np.ndarray | None = None
    blend_radius: float = 0.0

    def __post_init__(self) -> None:
        if self.motion_type not in ("linear", "circular"):
            raise ValueError("motion_type must be 'linear' or 'circular'")
        pos = np.asarray(self.position, dtype=np.float64)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError("CartesianWaypoint position must be a finite 3-vector")
        if self.rotation is not None:
            rot = np.asarray(self.rotation, dtype=np.float64)
            if rot.shape != (3, 3) or not np.isfinite(rot).all():
                raise ValueError("CartesianWaypoint rotation must be a finite 3x3 matrix")
        if self.motion_type == "circular":
            if self.via_position is None:
                raise ValueError("circular CartesianWaypoint requires via_position")
            via = np.asarray(self.via_position, dtype=np.float64)
            if via.shape != (3,) or not np.isfinite(via).all():
                raise ValueError("CartesianWaypoint via_position must be a finite 3-vector")
        elif self.via_position is not None:
            raise ValueError("via_position is only valid when motion_type='circular'")
        if not math.isfinite(self.blend_radius) or self.blend_radius < 0.0:
            raise ValueError("blend_radius must be finite and nonnegative")


@dataclass(frozen=True)
class CartesianPlanConfig:
    """Configuration for Cartesian TCP path planning, continuity IK, retiming, and continuous verification."""

    max_step: float = 0.01
    max_rot_step: float = 0.05
    max_pos_error: float = 1e-3
    max_rot_error: float = 1e-2
    jump_threshold_revolute: float = 0.5
    jump_threshold_prismatic: float = 0.2
    max_subdivision_depth: int = 4
    ik_iterations: int = 30
    ik_damping: float = 1e-3
    avoid_collisions: bool = True
    margin: float = 0.002
    world_margin: float | None = None
    strict_ccd: bool = False
    collision_substeps: int = 4
    spline_order: int = 3
    velocity_scale: float = 1.0
    acceleration_scale: float = 1.0
    jerk_scale: float = 1.0
    stop_at_endpoints: bool = True
    hold_orientation: bool = False
    verify_original: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_step) or self.max_step <= 0.0:
            raise ValueError("max_step must be finite and positive")
        if not math.isfinite(self.max_rot_step) or self.max_rot_step <= 0.0:
            raise ValueError("max_rot_step must be finite and positive")
        if not math.isfinite(self.max_pos_error) or self.max_pos_error <= 0.0:
            raise ValueError("max_pos_error must be finite and positive")
        if not math.isfinite(self.max_rot_error) or self.max_rot_error <= 0.0:
            raise ValueError("max_rot_error must be finite and positive")
        if math.isnan(self.jump_threshold_revolute) or self.jump_threshold_revolute <= 0.0:
            raise ValueError("jump_threshold_revolute must be positive (or +inf)")
        if math.isnan(self.jump_threshold_prismatic) or self.jump_threshold_prismatic <= 0.0:
            raise ValueError("jump_threshold_prismatic must be positive (or +inf)")
        if self.max_subdivision_depth < 0:
            raise ValueError("max_subdivision_depth must be >= 0")
        if self.ik_iterations < 1:
            raise ValueError("ik_iterations must be >= 1")
        if not math.isfinite(self.ik_damping) or self.ik_damping < 0.0:
            raise ValueError("ik_damping must be finite and nonnegative")
        if not math.isfinite(self.margin) or self.margin < 0.0:
            raise ValueError("margin must be finite and nonnegative")
        if self.world_margin is not None and (not math.isfinite(self.world_margin) or self.world_margin < 0.0):
            raise ValueError("world_margin must be finite and nonnegative")
        if self.collision_substeps < 1:
            raise ValueError("collision_substeps must be >= 1")
        if self.spline_order not in (3, 5):
            raise ValueError("spline_order must be 3 (cubic Hermite) or 5 (quintic Hermite)")
        if not math.isfinite(self.velocity_scale) or self.velocity_scale <= 0.0:
            raise ValueError("velocity_scale must be finite and positive")
        if not math.isfinite(self.acceleration_scale) or self.acceleration_scale <= 0.0:
            raise ValueError("acceleration_scale must be finite and positive")
        if not math.isfinite(self.jerk_scale) or self.jerk_scale <= 0.0:
            raise ValueError("jerk_scale must be finite and positive")

    @property
    def effective_world_margin(self) -> float:
        return self.margin if self.world_margin is None else self.world_margin


@dataclass(frozen=True)
class CartesianPlanResult:
    """Verified executable Cartesian path result with monotone progress fraction."""

    trajectory: Trajectory | None
    fraction: float = 0.0
    completed_waypoints: int = 0
    max_pos_error: float = 0.0
    max_rot_error: float = 0.0
    reason: str | None = None
    diagnostics: PlanDiagnostics = field(default_factory=PlanDiagnostics)
    world_version: int = 0

    @property
    def success(self) -> bool:
        return self.trajectory is not None and self.fraction >= 1.0 - 1e-9 and self.reason is None

    @property
    def positions(self) -> np.ndarray | None:
        return None if self.trajectory is None else self.trajectory.positions


@dataclass(frozen=True)
class LinkSphere:
    """Link-local collision sphere used for fast O(1) ESDF obstacle avoidance."""

    link: Link | str
    shape_name: str
    center: np.ndarray
    radius: float
    collision_layer: int = 1
    collision_mask: int = 1
