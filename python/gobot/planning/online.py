"""Safety-guarded online trajectory execution and handoff state machine backed by C++ gobot_planning."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from gobot import _coal_native

from .planner import (
    CancelToken,
    _config_to_native_dict,
    _joint_vector,
    _trajectory_from_native,
    _trajectory_to_native_dict,
)
from .types import (
    ExecutionState,
    ExecutorStepResult,
    HandoffOutcome,
    JointConfig,
    PlanDiscardReason,
    PlanningGroup,
    PlanResult,
    PoseConstraint,
    SolverConfig,
    Trajectory,
    _validate_manifold_constraints,
)
from .world import PlanningWorld


def _plan_result_to_native_dict(result: PlanResult) -> dict:
    return {
        "success": bool(result.success),
        "world_version": int(result.world_version),
        "reason": result.reason,
        "trajectory": None if result.trajectory is None else _trajectory_to_native_dict(result.trajectory),
        "diagnostics": {
            "timed_out": bool(result.diagnostics.timed_out),
            "cancelled": bool(result.diagnostics.cancelled),
            "seed_strategy": str(result.diagnostics.seed_strategy),
        },
    }


def _step_result_from_native(d: dict) -> ExecutorStepResult:
    return ExecutorStepResult(
        state=ExecutionState(str(d["state"])),
        outcome=HandoffOutcome(str(d["outcome"])),
        discard_reason=PlanDiscardReason(str(d["discard_reason"])),
        world_version=int(d["world_version"]),
        prefix_safe=bool(d["prefix_safe"]),
        braking_certified=bool(d["braking_certified"]),
        max_pos_jump=float(d["max_pos_jump"]),
        max_vel_jump=float(d["max_vel_jump"]),
        max_acc_jump=float(d["max_acc_jump"]),
        prefix_validate_ms=float(d["prefix_validate_ms"]),
        candidate_certify_ms=float(d["candidate_certify_ms"]),
        suffix_validate_ms=float(d["suffix_validate_ms"]),
        braking_certify_ms=float(d["braking_certify_ms"]),
        total_ms=float(d["total_ms"]),
        reason=d["reason"],
    )


class OnlineTrajectoryExecutor:
    """Thin Python wrapper over C++ ``gobot::planning::OnlineTrajectoryExecutor``.

    Enforces online replanning safety invariants against immutable ``WorldSnapshot`` versions:
    - Validates the execution prefix ``[t_now, t_handoff]`` of the active trajectory before
      committing any scheduled handoff; if unsafe, rejects the handoff and enters certified
      safe braking immediately (or latching ``ExecutionState.EMERGENCY_STOP`` if uncertifiable).
    - Rejects cancelled, timed-out, failed, stale ``world_version``, and discontinuous plans.
    - Enters certified safe braking if a candidate is discarded while the remaining active
      trajectory is no longer collision/dynamics-valid on the current snapshot.
    - Latches ``ExecutionState.EMERGENCY_STOP`` when certified braking fails; requires explicit
      ``reset_from_emergency_stop(q_settled)`` once the robot is physically safe at rest.

    Capability boundary:
        All validation and braking operate on immutable ``WorldSnapshot`` instances pinned at
        query time (reactive re-validation upon snapshot updates, not predictive forecasting of
        continuously moving obstacles).
    """

    def __init__(
        self,
        world: PlanningWorld,
        config: SolverConfig | None = None,
        *,
        group: str | PlanningGroup | Sequence[tuple[str, str]] | None = None,
        manifold_constraints: Sequence[PoseConstraint] = (),
    ) -> None:
        self.world = world
        cfg = SolverConfig() if config is None else config
        self._native = _coal_native.OnlineTrajectoryExecutor(world._native, _config_to_native_dict(cfg))
        if group is not None:
            self.set_group(group)
        if manifold_constraints:
            self.set_manifold_constraints(manifold_constraints)

    def set_config(self, config: SolverConfig) -> None:
        self._native.set_config(_config_to_native_dict(config))

    def set_group(self, group: str | PlanningGroup | Sequence[tuple[str, str]] | None) -> None:
        mask = self.world.group_mask(group)
        self._native.set_active_mask(np.ascontiguousarray(mask, dtype=np.bool_))

    def set_manifold_constraints(self, constraints: Sequence[PoseConstraint]) -> None:
        if constraints:
            _validate_manifold_constraints(constraints)
        compiled = [self.world.compile_pose_constraint(c) for c in constraints]
        self._native.set_manifold_constraints(compiled)

    def set_continuity_tolerances(
        self,
        pos_tol: float = 1e-5,
        vel_tol: float = 1e-4,
        acc_tol: float = 1e-3,
        *,
        check_acc: bool = True,
    ) -> None:
        self._native.set_continuity_tolerances(float(pos_tol), float(vel_tol), float(acc_tol), bool(check_acc))

    @property
    def state(self) -> ExecutionState:
        return ExecutionState(str(self._native.state))

    @property
    def has_active_trajectory(self) -> bool:
        return bool(self._native.has_active_trajectory)

    @property
    def active_trajectory(self) -> Trajectory | None:
        return _trajectory_from_native(self._native.active_trajectory)

    @property
    def t_on_active(self) -> float:
        return float(self._native.t_on_active)

    @property
    def active_world_version(self) -> int:
        return int(self._native.active_world_version)

    @property
    def stopped_position(self) -> np.ndarray | None:
        q = self._native.stopped_position
        return None if q is None else np.asarray(q, dtype=np.float64)

    @property
    def last_reason(self) -> str:
        return str(self._native.last_reason)

    def start_trajectory(
        self,
        initial_plan: PlanResult,
        *,
        cancel: CancelToken | None = None,
    ) -> ExecutorStepResult:
        return _step_result_from_native(
            self._native.start_trajectory(_plan_result_to_native_dict(initial_plan), cancel=cancel)
        )

    def validate_prefix_or_brake(
        self,
        t_now: float,
        t_handoff: float,
        *,
        cancel: CancelToken | None = None,
    ) -> ExecutorStepResult:
        """Certify the upcoming active interval ``[t_now, t_handoff]`` or brake from live ``t_now``.

        Args:
            t_now: Actual live execution time along ``active_trajectory`` right now (must satisfy
                ``t_now >= t_on_active - 1e-9``; do not pass a past planning-start timestamp).
            t_handoff: Scheduled future handoff time (``t_handoff >= t_now``).
        """
        return _step_result_from_native(
            self._native.validate_prefix_or_brake(float(t_now), float(t_handoff), cancel=cancel)
        )

    def commit_replan(
        self,
        candidate: PlanResult,
        t_now: float,
        t_handoff: float,
        *,
        brake_at_t_now: bool = True,
        cancel: CancelToken | None = None,
    ) -> ExecutorStepResult:
        """Safety-gated handoff of a replan candidate onto ``active_trajectory``.

        Time-parameter contract:
            - ``t_now`` is the robot's **actual live execution time** along ``active_trajectory``
              right now (must satisfy ``t_now >= t_on_active - 1e-9``; never pass a past
              planning-start timestamp). Any immediate fallback braking starts from ``t_now``.
            - ``t_handoff`` (``>= t_now``) is the scheduled or immediate handoff time.
              For on-time lookahead handoff, pass live ``t_now`` and future ``t_handoff > t_now``.
              For a late wall-clock arrival where the robot already progressed to ``t_actual``
              past the originally planned switch time, pass ``t_now = t_actual`` (e.g.
              ``commit_replan(candidate, t_actual, t_actual)`` or ``(t_actual, t_next)``) so
              continuity checks and fallback braking anchor strictly at the live state ``t_actual``.
        """
        return _step_result_from_native(
            self._native.commit_replan(
                _plan_result_to_native_dict(candidate),
                float(t_now),
                float(t_handoff),
                bool(brake_at_t_now),
                cancel=cancel,
            )
        )

    def advance_braking(self, dt_step: float, *, cancel: CancelToken | None = None) -> ExecutorStepResult:
        return _step_result_from_native(self._native.advance_braking(float(dt_step), cancel=cancel))

    def trigger_braking(
        self,
        q_now: JointConfig,
        dq_now: JointConfig,
        *,
        ddq_now: JointConfig | None = None,
        cancel: CancelToken | None = None,
    ) -> ExecutorStepResult:
        q_arr = self.world.configuration(q_now)
        dq_arr = _joint_vector(self.world, dq_now, "dq_now")
        ddq_arr = None if ddq_now is None else _joint_vector(self.world, ddq_now, "ddq_now")
        return _step_result_from_native(self._native.trigger_braking(q_arr, dq_arr, ddq_arr, cancel=cancel))

    def reset_from_emergency_stop(self, q_settled: JointConfig) -> ExecutorStepResult:
        q_arr = self.world.configuration(q_settled)
        return _step_result_from_native(self._native.reset_from_emergency_stop(q_arr))
