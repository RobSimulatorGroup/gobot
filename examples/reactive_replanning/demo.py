"""Closed-loop 20 Hz reactive replanning demo and 5-scenario benchmark suite for 7-DOF Franka Panda.

Evaluates:
- Full zero-trust OnlineTrajectoryExecutor safety gating (prefix validation, candidate
  re-certification, suffix validation, certified braking, and E-stop latching/recovery).
- Staged latency distributions (P50 / P95 / P99 / max) for perception, planning,
  prefix validation, candidate re-certification, suffix validation, braking certification,
  and full end-to-end 20 Hz tick cost (50 ms budget includes complete certification overhead).
- 6 stress & acceptance scenarios (first 5 advance simulated time by fixed ``dt_tick`` under
  sub-50 ms ticks; scenario 6 advances execution time by real wall-clock ``dt_actual > 50 ms``):
  1. ``static``: static-obstacle continuous replanning (baseline latency & C^1/C^2 handoff continuity).
  2. ``dynamic_intrusion``: moving/intruding obstacle avoidance & braking trigger rate (Coal & ESDF).
  3. ``high_freq_version``: high-frequency world_version updates (stale-result discard rate).
  4. ``timeout_cancel``: forced timeouts & cooperative cancellation (safe fallback behavior).
  5. ``brake_recover``: repeated braking -> Stopped -> recovery (+ E-stop reset) cycles.
  6. ``wallclock_overrun``: real wall-clock ``> 50 ms`` delayed handoff (actual-state late rejection,
     backdated timestamp rejection, safe continuation, and blocked-suffix certified braking + recovery).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import threading
from time import perf_counter, sleep
from typing import Any

import numpy as np

import gobot
from gobot.planning import (
    CancelToken,
    ExecutionState,
    HandoffOutcome,
    MotionPlanner,
    MotionPlanRequest,
    OnlineTrajectoryExecutor,
    PlanDiscardReason,
    PlanningWorld,
    PoseConstraint,
    SolverConfig,
    Trajectory,
)


def _load_panda_world(
    mode: str,
    *,
    jerk_limit: float | None = None,
) -> tuple[PlanningWorld, np.ndarray, np.ndarray, np.ndarray]:
    project = Path(__file__).resolve().parents[1] / "panda_trajopt"
    ctx = gobot.app.context()
    prev = ctx.project_path
    try:
        ctx.set_project_path(str(project))
        ctx.load_scene("res://world.jscn")
        snap = ctx.compile_physics_scene_snapshot()
        root = ctx.root
        start_xyz = np.asarray(root.find("Start").position, dtype=np.float64)
        goal_xyz = np.asarray(root.find("Goal").position, dtype=np.float64)
    finally:
        ctx.clear_scene()
        if prev:
            ctx.set_project_path(prev)

    mounts = (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    world = PlanningWorld.from_snapshot(
        snap,
        {"panda": "panda_link0"},
        ignored_link_pairs=[(("panda", a), ("panda", b)) for a, b in mounts],
        default_acceleration_limit=10.0,
    )
    # Remove static central pillar so each scenario controls its own obstacles deterministically.
    for name in list(world._native.shape_names()):
        if "pillar" in name.lower() or "obstacle" in name.lower():
            world.remove_obstacle(name)
    if jerk_limit is not None:
        world.set_jerk_limits(np.minimum(world.jerk_limits, float(jerk_limit)))
    if mode == "esdf":
        world.set_collision_enabled(("panda", "panda_link0"), "esdf", False)
    return world, start_xyz, goal_xyz, np.diag([-1.0, 1.0, -1.0])


def _obstacle_cloud(center: np.ndarray, half_extents: np.ndarray) -> np.ndarray:
    xs = np.linspace(center[0] - half_extents[0], center[0] + half_extents[0], 4)
    ys = np.linspace(center[1] - half_extents[1], center[1] + half_extents[1], 4)
    zs = np.linspace(center[2] - half_extents[2], center[2] + half_extents[2], 12)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)


def _dist_stats(vals: list[float]) -> dict[str, float | int]:
    if not vals:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def _solve_start_goal_ik(
    planner: MotionPlanner,
    start_xyz: np.ndarray,
    goal_xyz: np.ndarray,
    down: np.ndarray,
    world_margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    hand = ("panda", "panda_hand")
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)
    ik_s = planner.solve_ik(
        [PoseConstraint(hand, start_xyz, down, position_tolerance=1e-4, rotation_tolerance=1e-2)],
        seed=seed,
        margin=0.002,
        world_margin=world_margin,
    )
    ik_g = planner.solve_ik(
        [PoseConstraint(hand, goal_xyz, down, position_tolerance=1e-4, rotation_tolerance=1e-2)],
        seed=seed,
        margin=0.002,
        world_margin=world_margin,
    )
    if not (ik_s.success and ik_g.success):
        raise RuntimeError(f"Initial IK failed: start={ik_s.reason}, goal={ik_g.reason}")
    return ik_s.positions, ik_g.positions


def _default_solver_config(
    *,
    mode: str,
    spline_order: int,
    strict_ccd: bool,
    retimer: str,
    velocity_scale: float = 0.65,
    acceleration_scale: float = 0.65,
    jerk_scale: float = 0.65,
) -> SolverConfig:
    world_margin = 0.015 if mode == "esdf" else 0.01
    return SolverConfig(
        waypoints=14,
        margin=0.002,
        world_margin=world_margin,
        collision_substeps=6,
        iterations=30,
        stop_at_endpoints=True,
        first_feasible=True,
        use_global_seeding=True,
        num_seeds=1,
        rrt_timeout_s=0.03,
        velocity_scale=velocity_scale,
        acceleration_scale=acceleration_scale,
        jerk_scale=jerk_scale,
        spline_order=spline_order,
        strict_ccd=strict_ccd,
        retimer=retimer,
    )


class _MetricsCollector:
    """Aggregates per-stage latency distributions, outcomes, fallbacks, and continuity bounds."""

    def __init__(self, dt_tick: float, spline_order: int) -> None:
        self.dt_tick_ms = dt_tick * 1000.0
        self.spline_order = spline_order
        self.perception_ms: list[float] = []
        self.replan_ms: list[float] = []
        self.prefix_validate_ms: list[float] = []
        self.candidate_certify_ms: list[float] = []
        self.suffix_validate_ms: list[float] = []
        self.braking_certify_ms: list[float] = []
        self.executor_total_ms: list[float] = []
        self.full_tick_ms: list[float] = []
        self.path_times: dict[str, list[float]] = defaultdict(list)

        self.ticks = 0
        self.replan_attempts = 0
        self.replan_success = 0
        self.replan_fresh_attempts = 0
        self.replan_fresh_fallback = 0
        self.commits = 0
        self.timeouts = 0
        self.cancels = 0
        self.overruns = 0
        self.stale_discards = 0
        self.braking_triggers = 0
        self.estop_triggers = 0
        self.recoveries = 0
        self.outcomes: dict[str, int] = defaultdict(int)
        self.discard_reasons: dict[str, int] = defaultdict(int)
        self.solve_paths: dict[str, int] = defaultdict(int)
        self.fallback_reasons: dict[str, int] = defaultdict(int)
        self.max_pos_jump = 0.0
        self.max_vel_jump = 0.0
        self.max_acc_jump = 0.0

    def record_replan(self, res: Any, replan_ms: float) -> None:
        self.replan_ms.append(replan_ms)
        self.replan_attempts += 1
        d = res.diagnostics
        if res.success:
            self.replan_success += 1
            strat = d.seed_strategy
            bucket = (
                "reused_prev"
                if strat == "reused_prev"
                else ("warm_start" if strat == "warm_start" else "global_fallback")
            )
            self.path_times[bucket].append(replan_ms)
            sp = d.retimer_solve_path or "unknown"
            self.solve_paths[sp] += 1
            if sp != "reused_prev":
                self.replan_fresh_attempts += 1
                if d.retimer_used_fallback:
                    self.replan_fresh_fallback += 1
                    fb_r = d.retimer_fallback_reason or "unknown"
                    self.fallback_reasons[fb_r] += 1
        else:
            if d.timed_out:
                self.timeouts += 1
            if d.cancelled:
                self.cancels += 1

    def record_executor_step(self, step: Any, *, was_recovery: bool = False) -> None:
        self.executor_total_ms.append(step.total_ms)
        if step.prefix_validate_ms > 0.0:
            self.prefix_validate_ms.append(step.prefix_validate_ms)
        if step.candidate_certify_ms > 0.0:
            self.candidate_certify_ms.append(step.candidate_certify_ms)
        if step.suffix_validate_ms > 0.0:
            self.suffix_validate_ms.append(step.suffix_validate_ms)
        if step.braking_certify_ms > 0.0:
            self.braking_certify_ms.append(step.braking_certify_ms)

        self.outcomes[step.outcome.value] += 1
        if step.discard_reason != PlanDiscardReason.NONE:
            self.discard_reasons[step.discard_reason.value] += 1
        if step.discard_reason == PlanDiscardReason.STALE_WORLD_VERSION:
            self.stale_discards += 1

        if step.outcome == HandoffOutcome.COMMITTED:
            self.commits += 1
            if was_recovery:
                self.recoveries += 1
            self.max_pos_jump = max(self.max_pos_jump, float(step.max_pos_jump))
            self.max_vel_jump = max(self.max_vel_jump, float(step.max_vel_jump))
            if self.spline_order == 5:
                self.max_acc_jump = max(self.max_acc_jump, float(step.max_acc_jump))
        elif step.outcome == HandoffOutcome.ENTERED_BRAKING:
            self.braking_triggers += 1
        elif step.outcome == HandoffOutcome.TRIGGERED_EMERGENCY_STOP:
            self.estop_triggers += 1

    def record_tick(self, full_ms: float, perception_ms: float = 0.0) -> None:
        self.ticks += 1
        self.perception_ms.append(perception_ms)
        self.full_tick_ms.append(full_ms)
        if full_ms > self.dt_tick_ms:
            self.overruns += 1

    def to_summary(
        self,
        *,
        scenario: str,
        mode: str,
        hz: float,
        retimer: str,
        strict_ccd: bool,
        reached_goal: bool,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        perc = _dist_stats(self.perception_ms)
        rep = _dist_stats(self.replan_ms)
        pref = _dist_stats(self.prefix_validate_ms)
        cert = _dist_stats(self.candidate_certify_ms)
        suff = _dist_stats(self.suffix_validate_ms)
        brk = _dist_stats(self.braking_certify_ms)
        ex_tot = _dist_stats(self.executor_total_ms)
        full = _dist_stats(self.full_tick_ms)

        out: dict[str, Any] = {
            "scenario": scenario,
            "mode": mode,
            "hz": hz,
            "budget_ms": self.dt_tick_ms,
            "retimer": retimer,
            "spline_order": self.spline_order,
            "strict_ccd": strict_ccd,
            "ticks": self.ticks,
            "reached_goal": reached_goal,
            "replan_attempts": self.replan_attempts,
            "success_rate": self.replan_success / max(1, self.replan_attempts),
            "commit_rate": self.commits / max(1, self.replan_attempts),
            "timeout_rate": self.timeouts / max(1, self.replan_attempts),
            "cancel_rate": self.cancels / max(1, self.replan_attempts),
            "overrun_rate": self.overruns / max(1, self.ticks),
            "overrun_count": self.overruns,
            "fallback_rate": (
                self.replan_fresh_fallback / self.replan_fresh_attempts
                if self.replan_fresh_attempts > 0
                else 0.0
            ),
            "fresh_replan_count": self.replan_fresh_attempts,
            "fallback_count": self.replan_fresh_fallback,
            "braking_triggers": self.braking_triggers,
            "braking_trigger_rate": self.braking_triggers / max(1, self.ticks),
            "estop_triggers": self.estop_triggers,
            "recoveries": self.recoveries,
            "stale_discards": self.stale_discards,
            "stale_discard_rate": self.stale_discards / max(1, self.replan_attempts),
            "max_pos_jump": self.max_pos_jump,
            "max_vel_jump": self.max_vel_jump,
            "max_acc_jump": self.max_acc_jump,
            # Legacy top-level percentile aliases kept for backward compatibility.
            "perception_p50_ms": perc["p50_ms"],
            "perception_p95_ms": perc["p95_ms"],
            "full_tick_p50_ms": full["p50_ms"],
            "full_tick_p95_ms": full["p95_ms"],
            "full_tick_p99_ms": full["p99_ms"],
            "full_tick_max_ms": full["max_ms"],
            "stages": {
                "perception": perc,
                "replan": rep,
                "prefix_validate": pref,
                "candidate_certify": cert,
                "suffix_validate": suff,
                "braking_certify": brk,
                "executor_total": ex_tot,
                "full_tick": full,
            },
            "paths": {k: _dist_stats(v) for k, v in self.path_times.items()},
            "solve_paths": dict(self.solve_paths),
            "fallback_reasons": dict(self.fallback_reasons),
            "outcomes": dict(self.outcomes),
            "discard_reasons": dict(self.discard_reasons),
        }
        if extra:
            out.update(extra)
        return out


def print_summary(summary: dict[str, Any]) -> None:
    st = summary["stages"]
    print(
        f"=== [{summary['scenario']}] ({summary['mode'].upper()}, {summary['hz']:.0f} Hz, "
        f"retimer={summary['retimer']}, order={summary['spline_order']}, strict_ccd={summary['strict_ccd']}) ==="
    )
    print(
        f"Ticks: {summary['ticks']} | Reached: {summary['reached_goal']} | "
        f"Plan OK: {summary['success_rate']*100:.1f}% | Commit: {summary['commit_rate']*100:.1f}% | "
        f"Timeout: {summary['timeout_rate']*100:.1f}% | Overrun (>{summary['budget_ms']:.1f} ms): "
        f"{summary['overrun_rate']*100:.1f}% ({summary['overrun_count']}/{summary['ticks']})"
    )
    print(
        f"Fallback: {summary['fallback_rate']*100:.1f}% ({summary['fallback_count']}/{summary['fresh_replan_count']}) | "
        f"Brake: {summary['braking_triggers']} ({summary['braking_trigger_rate']*100:.1f}%) | "
        f"E-Stop: {summary['estop_triggers']} | Recoveries: {summary['recoveries']} | "
        f"Stale discards: {summary['stale_discards']}"
    )
    print(
        f"Continuity: max |dq|={summary['max_pos_jump']:.2e} rad, "
        f"max |dv|={summary['max_vel_jump']:.2e} rad/s"
        + (f", max |da|={summary['max_acc_jump']:.2e} rad/s^2" if summary["spline_order"] == 5 else "")
    )
    for label, key in (
        ("perception       ", "perception"),
        ("replan           ", "replan"),
        ("prefix_validate  ", "prefix_validate"),
        ("candidate_certify", "candidate_certify"),
        ("suffix_validate  ", "suffix_validate"),
        ("braking_certify  ", "braking_certify"),
        ("executor_total   ", "executor_total"),
        ("FULL_TICK (E2E)  ", "full_tick"),
    ):
        d = st[key]
        if d["count"] > 0:
            print(
                f"  {label}: n={d['count']:3d}  "
                f"P50={d['p50_ms']:5.2f} ms  P95={d['p95_ms']:5.2f} ms  "
                f"P99={d['p99_ms']:5.2f} ms  max={d['max_ms']:5.2f} ms"
            )
    if summary["solve_paths"]:
        print(f"  solve_paths    : {summary['solve_paths']}")
    if summary.get("fallback_reasons"):
        print(f"  fallback_reason: {summary['fallback_reasons']}")
    if summary["discard_reasons"]:
        print(f"  discard_reasons: {summary['discard_reasons']}")


def _reached_rest_goal(executor: OnlineTrajectoryExecutor, q_goal: np.ndarray) -> bool:
    if executor.state != ExecutionState.EXECUTING or executor.active_trajectory is None:
        return False
    q_cur, dq_cur, _ = executor.active_trajectory.sample(executor.t_on_active)
    return bool(np.linalg.norm(q_cur - q_goal) < 1e-3 and np.linalg.norm(dq_cur) < 1e-3)


def run_demo(
    *,
    mode: str = "coal",
    hz: float = 20.0,
    spline_order: int = 3,
    strict_ccd: bool = True,
    max_ticks: int = 120,
    retimer: str = "builtin",
    jerk_limit: float | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Default 20 Hz closed-loop dynamic obstacle sweep using OnlineTrajectoryExecutor."""
    world, start_xyz, goal_xyz, down = _load_panda_world(mode, jerk_limit=jerk_limit)
    planner = MotionPlanner(world, backend="coal")
    world_margin = 0.015 if mode == "esdf" else 0.01
    q_start, q_goal = _solve_start_goal_ik(planner, start_xyz, goal_xyz, down, world_margin)

    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    obs_half = np.array([0.04, 0.04, 0.22], dtype=np.float64)
    obs_z = 0.42

    def obstacle_center(t_sim: float) -> np.ndarray:
        # Start clear of the initial trajectory, then smoothly sweep into the central corridor.
        # Under time-optimal TOPP-RA (which reaches the corridor ~35-40% sooner than builtin), start
        # the sweep slightly earlier in Coal mode so the arm gets a physically dodgeable window.
        if retimer == "toppra" and mode == "coal":
            phase = np.clip((t_sim - 0.04) / 0.70, 0.0, 1.0)
        else:
            phase = np.clip((t_sim - 0.15) / 0.70, 0.0, 1.0)
        smooth = phase * phase * (3.0 - 2.0 * phase)
        offset_x = 0.28 * (1.0 - smooth)
        offset_y = 0.24 * (1.0 - smooth)
        return np.array([mid_xy[0] + offset_x, mid_xy[1] + offset_y, obs_z], dtype=np.float64)

    def update_perception(center: np.ndarray) -> float:
        t0 = perf_counter()
        if mode == "coal":
            if "moving_pillar" not in world._native.shape_names():
                world.add_box("moving_pillar", tuple(2.0 * obs_half), center)
            else:
                world.update_obstacle_pose("moving_pillar", center)
        else:
            cloud = _obstacle_cloud(center, obs_half)
            world.set_point_cloud(
                cloud,
                resolution=0.03,
                origin=(mid_xy[0] - 0.55, mid_xy[1] - 0.55, 0.05),
                shape=(38, 38, 28),
                point_radius=0.005,
            )
        return (perf_counter() - t0) * 1000.0

    update_perception(obstacle_center(0.0))

    dt_tick = 1.0 / hz
    budget_s = 0.68 * dt_tick  # reserves ~16 ms inside 50 ms (20 Hz) for perception + full certification
    cfg = _default_solver_config(
        mode=mode,
        spline_order=spline_order,
        strict_ccd=strict_ccd,
        retimer=retimer,
    )

    init_res = planner.plan(MotionPlanRequest(start=q_start, goal=q_goal, config=cfg))
    if not init_res.success or init_res.trajectory is None:
        raise RuntimeError(f"Initial plan failed: {init_res.reason}")

    executor = OnlineTrajectoryExecutor(world, cfg)
    st_init = executor.start_trajectory(init_res)
    if st_init.outcome != HandoffOutcome.COMMITTED:
        raise RuntimeError(f"Executor rejected initial plan: {st_init.reason}")

    metrics = _MetricsCollector(dt_tick, spline_order)
    last_exec_traj: Trajectory | None = init_res.trajectory
    t_sim = 0.0
    reached_goal = False

    for _ in range(max_ticks):
        t_tick0 = perf_counter()
        p_ms = update_perception(obstacle_center(t_sim))

        if executor.state == ExecutionState.EXECUTING:
            active_traj = executor.active_trajectory
            assert active_traj is not None
            last_exec_traj = active_traj
            t_now = executor.t_on_active
            t_switch = min(t_now + dt_tick, float(active_traj.times[-1]))
            q_sw, dq_sw, ddq_sw = active_traj.sample(t_switch)

            t_r0 = perf_counter()
            res = planner.replan(
                q_sw,
                dq_sw,
                prev_traj=active_traj,
                goal=q_goal,
                ddq_now=ddq_sw if spline_order == 5 else None,
                t_on_prev=t_switch,
                reuse_if_valid=True,
                time_budget_s=budget_s,
                config=cfg,
            )
            r_ms = (perf_counter() - t_r0) * 1000.0
            metrics.record_replan(res, r_ms)

            step = executor.commit_replan(res, t_now, t_switch)
            metrics.record_executor_step(step)
        elif executor.state == ExecutionState.BRAKING:
            step = executor.advance_braking(dt_tick)
            metrics.record_executor_step(step)
        elif executor.state == ExecutionState.STOPPED:
            q_stopped = executor.stopped_position
            assert q_stopped is not None
            t_r0 = perf_counter()
            res = planner.replan(
                q_stopped,
                np.zeros_like(q_stopped),
                prev_traj=last_exec_traj,
                goal=q_goal,
                ddq_now=np.zeros_like(q_stopped) if spline_order == 5 else None,
                reuse_if_valid=False,
                time_budget_s=budget_s,
                config=cfg,
            )
            r_ms = (perf_counter() - t_r0) * 1000.0
            metrics.record_replan(res, r_ms)
            step = executor.commit_replan(res, 0.0, 0.0)
            metrics.record_executor_step(step, was_recovery=True)
        else:
            metrics.record_tick((perf_counter() - t_tick0) * 1000.0, p_ms)
            break

        metrics.record_tick((perf_counter() - t_tick0) * 1000.0, p_ms)
        t_sim += dt_tick

        if _reached_rest_goal(executor, q_goal):
            reached_goal = True
            break

    summary = metrics.to_summary(
        scenario="dynamic_intrusion",
        mode=mode,
        hz=hz,
        retimer=retimer,
        strict_ccd=strict_ccd,
        reached_goal=reached_goal,
    )
    if verbose:
        print_summary(summary)
    return summary


def run_static_continuous_scenario(
    *,
    hz: float = 20.0,
    spline_order: int = 5,
    retimer: str = "toppra",
    jerk_limit: float | None = 80.0,
    strict_ccd: bool = True,
    replan_every: int = 6,
    legs: int = 2,
    verbose: bool = True,
) -> dict[str, Any]:
    """Scenario 1: Static-obstacle continuous replanning (baseline latency & C^1/C^2 continuity)."""
    world, start_xyz, goal_xyz, down = _load_panda_world("coal", jerk_limit=jerk_limit)
    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    world.add_box("static_pillar", (0.08, 0.08, 0.44), np.array([mid_xy[0], mid_xy[1], 0.42]))

    planner = MotionPlanner(world, backend="coal")
    q_a, q_b = _solve_start_goal_ik(planner, start_xyz, goal_xyz, down, world_margin=0.01)

    dt_tick = 1.0 / hz
    budget_s = 0.68 * dt_tick
    cfg = _default_solver_config(
        mode="coal", spline_order=spline_order, strict_ccd=strict_ccd, retimer=retimer
    )
    metrics = _MetricsCollector(dt_tick, spline_order)
    legs_reached = 0

    for leg in range(legs):
        q_from, q_to = (q_a, q_b) if (leg % 2 == 0) else (q_b, q_a)
        init_res = planner.plan(MotionPlanRequest(start=q_from, goal=q_to, config=cfg))
        if not init_res.success or init_res.trajectory is None:
            raise RuntimeError(f"Static leg {leg} init failed: {init_res.reason}")
        executor = OnlineTrajectoryExecutor(world, cfg)
        st0 = executor.start_trajectory(init_res)
        if st0.outcome != HandoffOutcome.COMMITTED:
            raise RuntimeError(f"Static leg {leg} start rejected: {st0.reason}")

        fresh_this_leg = 0
        for tick in range(150):
            t_tick0 = perf_counter()
            active = executor.active_trajectory
            assert active is not None
            t_now = executor.t_on_active
            t_sw = min(t_now + dt_tick, float(active.times[-1]))
            q_sw, dq_sw, ddq_sw = active.sample(t_sw)
            # Mix steady-state exact suffix reuse with periodic forced moving-start SQP+TOPP-RA replans
            # (up to 6 fresh mid-motion replans per leg so Head-Blend is thoroughly benchmarked while
            # guaranteeing clean convergence to the goal under both order=3 and jerk-limited order=5).
            force_fresh = (
                (tick > 0)
                and (tick % replan_every == 0)
                and (fresh_this_leg < 6)
                and ((active.duration - t_sw) > 0.30)
            )
            if force_fresh:
                fresh_this_leg += 1
            t_r0 = perf_counter()
            res = planner.replan(
                q_sw,
                dq_sw,
                prev_traj=active,
                goal=q_to,
                ddq_now=ddq_sw if spline_order == 5 else None,
                t_on_prev=t_sw,
                reuse_if_valid=not force_fresh,
                time_budget_s=budget_s,
                config=cfg,
            )
            r_ms = (perf_counter() - t_r0) * 1000.0
            metrics.record_replan(res, r_ms)
            step = executor.commit_replan(res, t_now, t_sw)
            metrics.record_executor_step(step)
            metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
            if _reached_rest_goal(executor, q_to):
                legs_reached += 1
                break

    summary = metrics.to_summary(
        scenario="static",
        mode="coal",
        hz=hz,
        retimer=retimer,
        strict_ccd=strict_ccd,
        reached_goal=(legs_reached == legs),
        extra={"legs_completed": legs_reached, "legs_target": legs},
    )
    if verbose:
        print_summary(summary)
    return summary


def run_high_freq_version_scenario(
    *,
    hz: float = 20.0,
    spline_order: int = 5,
    retimer: str = "toppra",
    jerk_limit: float | None = 80.0,
    strict_ccd: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Scenario 3: High-frequency world_version updates (concurrent thread + deterministic stale checks)."""
    world, start_xyz, goal_xyz, down = _load_panda_world("coal", jerk_limit=jerk_limit)
    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    world.add_box("static_pillar", (0.08, 0.08, 0.44), np.array([mid_xy[0], mid_xy[1], 0.42]))
    # Peripheral obstacle updated at high frequency (does not collide, increments world.version).
    world.add_box("bg_beacon", (0.05, 0.05, 0.05), np.array([mid_xy[0] + 0.65, mid_xy[1] + 0.65, 0.42]))

    planner = MotionPlanner(world, backend="coal")
    q_start, q_goal = _solve_start_goal_ik(planner, start_xyz, goal_xyz, down, world_margin=0.01)

    dt_tick = 1.0 / hz
    budget_s = 0.68 * dt_tick
    cfg = _default_solver_config(
        mode="coal", spline_order=spline_order, strict_ccd=strict_ccd, retimer=retimer
    )
    init_res = planner.plan(MotionPlanRequest(start=q_start, goal=q_goal, config=cfg))
    if not init_res.success or init_res.trajectory is None:
        raise RuntimeError(f"High-freq version init failed: {init_res.reason}")

    executor = OnlineTrajectoryExecutor(world, cfg)
    if executor.start_trajectory(init_res).outcome != HandoffOutcome.COMMITTED:
        raise RuntimeError("Executor rejected initial plan")

    metrics = _MetricsCollector(dt_tick, spline_order)
    injected_stale = 0
    stale_commits = 0
    reached_goal = False

    # Concurrent background publisher mutating bg_beacon at ~150 Hz to stress snapshot atomicity.
    stop_evt = threading.Event()
    bg_updates = [0]

    def _bg_mutator() -> None:
        idx = 0
        while not stop_evt.is_set():
            off = 0.02 * np.sin(0.1 * idx)
            world.update_obstacle_pose("bg_beacon", np.array([mid_xy[0] + 0.65 + off, mid_xy[1] + 0.65, 0.42]))
            bg_updates[0] += 1
            idx += 1
            stop_evt.wait(0.006)

    th = threading.Thread(target=_bg_mutator, daemon=True)
    th.start()
    forced_fresh = 0
    try:
        for tick in range(90):
            t_tick0 = perf_counter()
            active = executor.active_trajectory
            assert active is not None
            t_now = executor.t_on_active
            t_sw = min(t_now + dt_tick, float(active.times[-1]))
            q_sw, dq_sw, ddq_sw = active.sample(t_sw)

            force_fresh = (
                (tick > 0)
                and (tick % 4 == 0)
                and (forced_fresh < 6)
                and ((active.duration - t_sw) > 0.30)
            )
            if force_fresh:
                forced_fresh += 1

            t_r0 = perf_counter()
            res = planner.replan(
                q_sw,
                dq_sw,
                prev_traj=active,
                goal=q_goal,
                ddq_now=ddq_sw if spline_order == 5 else None,
                t_on_prev=t_sw,
                reuse_if_valid=not force_fresh,
                time_budget_s=budget_s,
                config=cfg,
            )
            r_ms = (perf_counter() - t_r0) * 1000.0
            metrics.record_replan(res, r_ms)

            # Deterministically bump world_version right after replan on odd ticks so at least 50%
            # of candidates are guaranteed stale regardless of OS thread scheduling speed.
            forced_stale = (tick % 2 == 1)
            if forced_stale:
                injected_stale += 1
                world.update_obstacle_pose(
                    "bg_beacon",
                    np.array([mid_xy[0] + 0.68, mid_xy[1] + 0.65 + 0.01 * (tick % 3), 0.42]),
                )

            step = executor.commit_replan(res, t_now, t_sw)
            if res.success and res.world_version != step.world_version and step.outcome == HandoffOutcome.COMMITTED:
                stale_commits += 1
            metrics.record_executor_step(step)
            metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)

            if _reached_rest_goal(executor, q_goal):
                reached_goal = True
                break
    finally:
        stop_evt.set()
        th.join(timeout=2.0)

    summary = metrics.to_summary(
        scenario="high_freq_version",
        mode="coal",
        hz=hz,
        retimer=retimer,
        strict_ccd=strict_ccd,
        reached_goal=reached_goal,
        extra={
            "injected_stale_ticks": injected_stale,
            "background_version_updates": bg_updates[0],
            "stale_commits": stale_commits,
            "stale_rejection_integrity": (stale_commits == 0),
        },
    )
    if verbose:
        print_summary(summary)
    return summary


def run_timeout_cancel_scenario(
    *,
    hz: float = 20.0,
    spline_order: int = 5,
    retimer: str = "toppra",
    jerk_limit: float | None = 80.0,
    strict_ccd: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Scenario 4: Forced timeouts & cooperative cancellations (safe continuation + braking fallback)."""
    world, start_xyz, goal_xyz, down = _load_panda_world("coal", jerk_limit=jerk_limit)
    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    world.add_box("far_bg", (0.06, 0.06, 0.16), np.array([mid_xy[0] + 0.60, mid_xy[1] + 0.60, 0.42]))

    planner = MotionPlanner(world, backend="coal")
    q_start, q_goal = _solve_start_goal_ik(planner, start_xyz, goal_xyz, down, world_margin=0.01)

    dt_tick = 1.0 / hz
    budget_s = 0.68 * dt_tick
    cfg = _default_solver_config(
        mode="coal",
        spline_order=spline_order,
        strict_ccd=strict_ccd,
        retimer=retimer,
        velocity_scale=0.55,
        acceleration_scale=0.75,
        jerk_scale=0.75,
    )
    init_res = planner.plan(MotionPlanRequest(start=q_start, goal=q_goal, config=cfg))
    if not init_res.success or init_res.trajectory is None:
        raise RuntimeError(f"Timeout/cancel init failed: {init_res.reason}")

    executor = OnlineTrajectoryExecutor(world, cfg)
    if executor.start_trajectory(init_res).outcome != HandoffOutcome.COMMITTED:
        raise RuntimeError("Executor rejected initial plan")

    metrics = _MetricsCollector(dt_tick, spline_order)
    last_exec_traj: Trajectory = init_res.trajectory
    forced_timeouts = 0
    forced_cancels = 0
    safe_continued_on_fault = 0
    braked_on_blocked_fault = 0
    injected_suffix_block = False
    cleared_suffix_block = False
    reached_goal = False

    for tick in range(120):
        t_tick0 = perf_counter()

        if executor.state == ExecutionState.EXECUTING:
            active = executor.active_trajectory
            assert active is not None
            last_exec_traj = active
            t_now = executor.t_on_active
            t_sw = min(t_now + dt_tick, float(active.times[-1]))
            q_sw, dq_sw, ddq_sw = active.sample(t_sw)

            # Inject a downstream suffix block right before a forced timeout around tick 6 (far
            # enough ahead for certified 3rd-order braking) to prove timeout + unsafe suffix
            # immediately enters certified BRAKING instead of continuing into collision.
            if tick == 6 and not injected_suffix_block and (active.duration - t_sw) > 0.55:
                q_late, _, _ = active.sample(min(t_sw + 0.60, active.duration - 0.05))
                hand_late, _ = world.link_pose(q_late, ("panda", "panda_hand"))
                world.add_box("timeout_block", (0.08, 0.08, 0.24), hand_late)
                injected_suffix_block = True

            tok: CancelToken | None = None
            eff_budget = budget_s
            is_fault_tick = False
            if tick in (2, 6, 18, 26):
                eff_budget = 1e-6
                forced_timeouts += 1
                is_fault_tick = True
            elif tick in (4, 21, 29):
                tok = CancelToken()
                tok.cancel()
                forced_cancels += 1
                is_fault_tick = True

            t_r0 = perf_counter()
            res = planner.replan(
                q_sw,
                dq_sw,
                prev_traj=active,
                goal=q_goal,
                ddq_now=ddq_sw if spline_order == 5 else None,
                t_on_prev=t_sw,
                reuse_if_valid=not is_fault_tick,
                time_budget_s=eff_budget,
                config=cfg,
                cancel=tok,
            )
            r_ms = (perf_counter() - t_r0) * 1000.0
            metrics.record_replan(res, r_ms)

            step = executor.commit_replan(res, t_now, t_sw)
            metrics.record_executor_step(step)
            if is_fault_tick:
                if step.outcome == HandoffOutcome.CONTINUED_ACTIVE:
                    safe_continued_on_fault += 1
                elif step.outcome == HandoffOutcome.ENTERED_BRAKING:
                    braked_on_blocked_fault += 1
        elif executor.state == ExecutionState.BRAKING:
            step = executor.advance_braking(dt_tick)
            metrics.record_executor_step(step)
        elif executor.state == ExecutionState.STOPPED:
            if injected_suffix_block and not cleared_suffix_block:
                world.remove_obstacle("timeout_block")
                cleared_suffix_block = True
            q_st = executor.stopped_position
            assert q_st is not None
            t_r0 = perf_counter()
            res = planner.replan(
                q_st,
                np.zeros_like(q_st),
                prev_traj=last_exec_traj,
                goal=q_goal,
                ddq_now=np.zeros_like(q_st) if spline_order == 5 else None,
                reuse_if_valid=False,
                time_budget_s=budget_s,
                config=cfg,
            )
            r_ms = (perf_counter() - t_r0) * 1000.0
            metrics.record_replan(res, r_ms)
            step = executor.commit_replan(res, 0.0, 0.0)
            metrics.record_executor_step(step, was_recovery=True)
        else:
            metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
            break

        metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
        if _reached_rest_goal(executor, q_goal):
            reached_goal = True
            break

    summary = metrics.to_summary(
        scenario="timeout_cancel",
        mode="coal",
        hz=hz,
        retimer=retimer,
        strict_ccd=strict_ccd,
        reached_goal=reached_goal,
        extra={
            "forced_timeouts": forced_timeouts,
            "forced_cancels": forced_cancels,
            "safe_continued_on_fault": safe_continued_on_fault,
            "braked_on_blocked_fault": braked_on_blocked_fault,
        },
    )
    if verbose:
        print_summary(summary)
    return summary


def run_brake_recover_cycles_scenario(
    *,
    hz: float = 20.0,
    spline_order: int = 5,
    retimer: str = "toppra",
    jerk_limit: float | None = 80.0,
    strict_ccd: bool = True,
    cycles: int = 5,
    verbose: bool = True,
) -> dict[str, Any]:
    """Scenario 5: Repeated braking -> Stopped -> recovery (+ E-stop latch/reset) long-term stability."""
    world, start_xyz, goal_xyz, down = _load_panda_world("coal", jerk_limit=jerk_limit)
    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    world.add_box("far_bg", (0.06, 0.06, 0.16), np.array([mid_xy[0] + 0.60, mid_xy[1] + 0.60, 0.42]))

    planner = MotionPlanner(world, backend="coal")
    q_a, q_b = _solve_start_goal_ik(planner, start_xyz, goal_xyz, down, world_margin=0.01)

    dt_tick = 1.0 / hz
    budget_s = 0.68 * dt_tick
    cfg = _default_solver_config(
        mode="coal",
        spline_order=spline_order,
        strict_ccd=strict_ccd,
        retimer=retimer,
        velocity_scale=0.55,
        acceleration_scale=0.75,
        jerk_scale=0.75,
    )
    metrics = _MetricsCollector(dt_tick, spline_order)

    init_ab = planner.plan(MotionPlanRequest(start=q_a, goal=q_b, config=cfg))
    init_ba = planner.plan(MotionPlanRequest(start=q_b, goal=q_a, config=cfg))
    if not (init_ab.success and init_ab.trajectory is not None and init_ba.success and init_ba.trajectory is not None):
        raise RuntimeError(f"Brake/recover init failed: ab={init_ab.reason}, ba={init_ba.reason}")

    executor = OnlineTrajectoryExecutor(world, cfg)
    if executor.start_trajectory(init_ab).outcome != HandoffOutcome.COMMITTED:
        raise RuntimeError("Executor rejected initial plan")

    completed_brake_cycles = 0
    estop_reset_verified = False
    active_target = q_b
    last_exec_traj: Trajectory = init_ab.trajectory
    ticks_in_executing = 0
    obs_name = "cycle_intruder"
    intruder_present = False
    reached_final_goal = False

    for _ in range(360):
        t_tick0 = perf_counter()

        if executor.state == ExecutionState.EXECUTING:
            ticks_in_executing += 1
            active = executor.active_trajectory
            assert active is not None
            last_exec_traj = active
            t_now = executor.t_on_active
            t_sw = min(t_now + dt_tick, float(active.times[-1]))

            # Alternate goal once we reach rest so we can keep driving repeated moving brake/recover cycles.
            if _reached_rest_goal(executor, active_target):
                if completed_brake_cycles >= cycles and estop_reset_verified:
                    reached_final_goal = True
                    metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
                    break
                active_target = q_a if np.allclose(active_target, q_b) else q_b
                seed_traj = init_ba.trajectory if np.allclose(active_target, q_a) else init_ab.trajectory
                t_r0 = perf_counter()
                q_cur, _, _ = active.sample(t_now)
                res = planner.replan(
                    q_cur,
                    np.zeros_like(q_cur),
                    prev_traj=seed_traj,
                    goal=active_target,
                    ddq_now=np.zeros_like(q_cur) if spline_order == 5 else None,
                    reuse_if_valid=False,
                    time_budget_s=budget_s,
                    config=cfg,
                )
                metrics.record_replan(res, (perf_counter() - t_r0) * 1000.0)
                step = executor.commit_replan(res, t_now, t_now)
                metrics.record_executor_step(step)
                ticks_in_executing = 0
                metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
                continue

            # Trigger an explicit prefix-intrusion braking cycle once the arm is well in motion.
            if (
                completed_brake_cycles < cycles
                and ticks_in_executing >= 4
                and not intruder_present
                and (active.duration - t_now) > 0.62
            ):
                # Place obstacle ~0.58 s ahead on the active trajectory so validate_prefix_or_brake
                # detects the intrusion inside [t_now, t_probe + 0.02] while leaving clean physical
                # headroom for 3rd-order S-curve certified braking to settle to rest before contact.
                t_probe = min(t_now + 0.58, active.duration - 0.06)
                q_probe, _, _ = active.sample(t_probe)
                hand_probe, _ = world.link_pose(q_probe, ("panda", "panda_hand"))
                world.add_box(obs_name, (0.07, 0.07, 0.18), hand_probe)
                intruder_present = True
                step = executor.validate_prefix_or_brake(t_now, min(t_probe + 0.02, active.duration))
                metrics.record_executor_step(step)
                metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
                continue

            # Once all normal brake cycles finish, verify one E-stop latch + safe reset cycle.
            if (
                completed_brake_cycles >= cycles
                and not estop_reset_verified
                and ticks_in_executing >= 4
                and not intruder_present
                and (active.duration - t_now) > 0.25
            ):
                q_now_p, _, _ = active.sample(t_now)
                hand_now, _ = world.link_pose(q_now_p, ("panda", "panda_hand"))
                world.add_box(obs_name, (0.20, 0.20, 0.24), hand_now)
                intruder_present = True
                step = executor.validate_prefix_or_brake(t_now, t_sw)
                metrics.record_executor_step(step)
                metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
                continue

            q_sw, dq_sw, ddq_sw = active.sample(t_sw)
            t_r0 = perf_counter()
            res = planner.replan(
                q_sw,
                dq_sw,
                prev_traj=active,
                goal=active_target,
                ddq_now=ddq_sw if spline_order == 5 else None,
                t_on_prev=t_sw,
                reuse_if_valid=True,
                time_budget_s=budget_s,
                config=cfg,
            )
            metrics.record_replan(res, (perf_counter() - t_r0) * 1000.0)
            step = executor.commit_replan(res, t_now, t_sw)
            metrics.record_executor_step(step)

        elif executor.state == ExecutionState.BRAKING:
            step = executor.advance_braking(dt_tick)
            metrics.record_executor_step(step)
            if step.state == ExecutionState.STOPPED:
                completed_brake_cycles += 1
                ticks_in_executing = 0

        elif executor.state == ExecutionState.EMERGENCY_STOP:
            # Verify latched rejection while obstacle is still present, then clear and reset cleanly.
            q_safe = q_a if np.allclose(active_target, q_b) else q_b
            step_rej = executor.validate_prefix_or_brake(0.0, dt_tick)
            if step_rej.outcome != HandoffOutcome.REJECTED_IN_EMERGENCY_STOP:
                raise RuntimeError(f"Expected latched E-stop rejection, got {step_rej}")
            if intruder_present:
                world.remove_obstacle(obs_name)
                intruder_present = False
            step_rst = executor.reset_from_emergency_stop(q_safe)
            metrics.record_executor_step(step_rst)
            if step_rst.state != ExecutionState.STOPPED:
                raise RuntimeError(f"Failed to reset E-stop: {step_rst}")
            estop_reset_verified = True
            last_exec_traj = init_ba.trajectory if np.allclose(active_target, q_a) else init_ab.trajectory
            ticks_in_executing = 0

        elif executor.state == ExecutionState.STOPPED:
            if intruder_present:
                world.remove_obstacle(obs_name)
                intruder_present = False
            q_st = executor.stopped_position
            assert q_st is not None
            t_r0 = perf_counter()
            res = planner.replan(
                q_st,
                np.zeros_like(q_st),
                prev_traj=last_exec_traj,
                goal=active_target,
                ddq_now=np.zeros_like(q_st) if spline_order == 5 else None,
                reuse_if_valid=False,
                time_budget_s=budget_s,
                config=cfg,
            )
            metrics.record_replan(res, (perf_counter() - t_r0) * 1000.0)
            step = executor.commit_replan(res, 0.0, 0.0)
            metrics.record_executor_step(step, was_recovery=True)
            ticks_in_executing = 0

        metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)

    if intruder_present:
        world.remove_obstacle(obs_name)

    summary = metrics.to_summary(
        scenario="brake_recover",
        mode="coal",
        hz=hz,
        retimer=retimer,
        strict_ccd=strict_ccd,
        reached_goal=reached_final_goal,
        extra={
            "completed_brake_cycles": completed_brake_cycles,
            "target_brake_cycles": cycles,
            "estop_reset_verified": estop_reset_verified,
        },
    )
    if verbose:
        print_summary(summary)
    return summary


def run_wallclock_overrun_handoff_scenario(
    *,
    hz: float = 20.0,
    spline_order: int = 5,
    retimer: str = "toppra",
    jerk_limit: float | None = 80.0,
    strict_ccd: bool = True,
    overrun_delay_s: float = 0.065,
    verbose: bool = True,
) -> dict[str, Any]:
    """Scenario 6 (P2): Real wall-clock > 50 ms computation overrun & late-handoff verification.

    Unlike scenarios 1-5 (which verify sub-50 ms throughput on a fixed simulated ``dt_tick``),
    this scenario advances the active execution clock by real wall-clock elapsed time
    ``dt_actual = max(dt_tick, elapsed_s)`` whenever a tick genuinely overruns ``50 ms``, and
    always passes the robot's **actual live execution time** ``t_actual`` as ``t_now``:
      - Overrun #1 (safe suffix): planner targets ``t_sw = t_plan_start + 0.05``, sleeps > 50 ms
        in real time so the arm reaches ``t_actual > t_sw``. Calling
        ``commit_replan(res, t_actual, t_actual)`` rejects the late candidate with
        ``HANDOFF_DISCONTINUITY``, certifies the remaining suffix, and continues smoothly.
        Attempting to backdate commit to ``(t_plan_start, t_sw)`` afterward is rejected with
        ``INVALID_EXECUTION_TIME`` and ``prefix_safe == False``.
      - Overrun #2 (blocked suffix): an obstacle blocks the downstream suffix during a second
        real > 50 ms delay. Calling ``commit_replan(res, t_actual, t_actual)`` triggers certified
        ``BRAKING`` starting strictly from live ``t_actual`` (verified continuous in pos/vel[/acc]
        against ``active.sample(t_actual)``), settles to ``STOPPED``, clears obstacle, and recovers.
      - Overrun #3 (upcoming prefix collision): after recovery, an obstacle intrudes into the
        upcoming window ``[t_actual, t_next]`` during a third real > 50 ms delay. Calling
        ``commit_replan(res, t_actual, t_next)`` triggers ``UNSAFE_EXECUTION_PREFIX`` certified
        ``BRAKING`` starting strictly from live ``t_actual`` (verified continuous in pos/vel[/acc]),
        settles to ``STOPPED``, clears obstacle, recovers, and reaches the goal.
    """
    world, start_xyz, goal_xyz, down = _load_panda_world("coal", jerk_limit=jerk_limit)
    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    world.add_box("far_bg", (0.06, 0.06, 0.16), np.array([mid_xy[0] + 0.60, mid_xy[1] + 0.60, 0.42]))

    planner = MotionPlanner(world, backend="coal")
    q_start, q_goal = _solve_start_goal_ik(planner, start_xyz, goal_xyz, down, world_margin=0.01)

    dt_tick = 1.0 / hz
    budget_s = 0.68 * dt_tick
    cfg = _default_solver_config(
        mode="coal",
        spline_order=spline_order,
        strict_ccd=strict_ccd,
        retimer=retimer,
        velocity_scale=0.55,
        acceleration_scale=0.75,
        jerk_scale=0.75,
    )
    init_ab = planner.plan(MotionPlanRequest(start=q_start, goal=q_goal, config=cfg))
    init_ba = planner.plan(MotionPlanRequest(start=q_goal, goal=q_start, config=cfg))
    if not (init_ab.success and init_ab.trajectory is not None and init_ba.success and init_ba.trajectory is not None):
        raise RuntimeError(f"Wallclock overrun init failed: ab={init_ab.reason}, ba={init_ba.reason}")

    executor = OnlineTrajectoryExecutor(world, cfg)
    if executor.start_trajectory(init_ab).outcome != HandoffOutcome.COMMITTED:
        raise RuntimeError("Executor rejected initial plan")

    metrics = _MetricsCollector(dt_tick, spline_order)
    active_target = q_goal
    last_exec_traj: Trajectory = init_ab.trajectory
    late_safe_rejected = 0
    backdate_rejected = 0
    late_blocked_braked = 0
    late_prefix_braked = 0
    max_brake_pos_jump = 0.0
    max_brake_vel_jump = 0.0
    max_brake_acc_jump = 0.0
    wallclock_overrun_ticks = 0
    max_overrun_elapsed_ms = 0.0
    active_overrun_obs: str | None = None
    overrun1_done = False
    overrun2_done = False
    overrun3_done = False
    exec_ticks_since_recovery = 0
    reached_goal = False

    def _record_brake_continuity(pre_brake_traj: Trajectory, t_live: float) -> None:
        nonlocal max_brake_pos_jump, max_brake_vel_jump, max_brake_acc_jump
        brake_traj = executor.active_trajectory
        if brake_traj is None:
            return
        q_live, dq_live, ddq_live = pre_brake_traj.sample(t_live)
        bp0, bv0, ba0 = brake_traj.sample(0.0)
        max_brake_pos_jump = max(max_brake_pos_jump, float(np.max(np.abs(bp0 - q_live))))
        max_brake_vel_jump = max(max_brake_vel_jump, float(np.max(np.abs(bv0 - dq_live))))
        if spline_order == 5:
            max_brake_acc_jump = max(max_brake_acc_jump, float(np.max(np.abs(ba0 - ddq_live))))

    for tick in range(200):
        t_tick0 = perf_counter()

        if executor.state == ExecutionState.EXECUTING:
            active = executor.active_trajectory
            assert active is not None
            last_exec_traj = active
            t_plan_start = executor.t_on_active

            # If we reached rest before running overrun #3, reverse target for a fresh leg.
            if _reached_rest_goal(executor, active_target):
                if overrun1_done and overrun2_done and overrun3_done:
                    reached_goal = True
                    metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
                    break
                active_target = q_start if np.allclose(active_target, q_goal) else q_goal
                seed_traj = init_ba.trajectory if np.allclose(active_target, q_start) else init_ab.trajectory
                q_cur, _, _ = active.sample(t_plan_start)
                t_r0 = perf_counter()
                res = planner.replan(
                    q_cur,
                    np.zeros_like(q_cur),
                    prev_traj=seed_traj,
                    goal=active_target,
                    ddq_now=np.zeros_like(q_cur) if spline_order == 5 else None,
                    reuse_if_valid=False,
                    time_budget_s=budget_s,
                    config=cfg,
                )
                metrics.record_replan(res, (perf_counter() - t_r0) * 1000.0)
                step = executor.commit_replan(res, t_plan_start, t_plan_start)
                metrics.record_executor_step(step)
                exec_ticks_since_recovery = 0
                metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
                continue

            exec_ticks_since_recovery += 1
            t_sw = min(t_plan_start + dt_tick, float(active.times[-1]))
            q_sw, dq_sw, ddq_sw = active.sample(t_sw)

            t_r0 = perf_counter()
            res = planner.replan(
                q_sw,
                dq_sw,
                prev_traj=active,
                goal=active_target,
                ddq_now=ddq_sw if spline_order == 5 else None,
                t_on_prev=t_sw,
                reuse_if_valid=True,
                time_budget_s=budget_s,
                config=cfg,
            )
            r_ms = (perf_counter() - t_r0) * 1000.0
            metrics.record_replan(res, r_ms)

            # Inject real > 50 ms wall-clock delays on three distinct mid-motion situations:
            #   1) safe suffix -> HANDOFF_DISCONTINUITY + CONTINUED_ACTIVE at t_actual
            #   2) blocked downstream suffix -> certified BRAKING anchored at live t_actual
            #   3) intruded upcoming prefix [t_actual, t_next] -> UNSAFE_EXECUTION_PREFIX BRAKING at t_actual
            inject_safe_overrun = (not overrun1_done) and (tick == 3) and ((active.duration - t_sw) > 0.35)
            inject_blocked_overrun = (
                overrun1_done
                and (not overrun2_done)
                and (tick == 6)
                and ((active.duration - t_sw) > 0.70)
            )
            inject_prefix_overrun = (
                overrun1_done
                and overrun2_done
                and (not overrun3_done)
                and (exec_ticks_since_recovery >= 3)
                and ((active.duration - t_sw) > 0.72)
            )

            if inject_safe_overrun or inject_blocked_overrun or inject_prefix_overrun:
                sleep(overrun_delay_s)

            # Real wall-clock arrival time: once computation/delay exceeded dt_tick, the robot is
            # already physically at t_actual > t_sw. Always pass t_actual as t_now so neither
            # continuity checks nor fallback braking ever rewind to past t_plan_start!
            elapsed_before_commit_s = perf_counter() - t_tick0
            if elapsed_before_commit_s > dt_tick:
                wallclock_overrun_ticks += 1
                max_overrun_elapsed_ms = max(max_overrun_elapsed_ms, elapsed_before_commit_s * 1000.0)
                t_actual = min(t_plan_start + elapsed_before_commit_s, float(active.times[-1]))

                if inject_blocked_overrun:
                    q_late, _, _ = active.sample(min(t_actual + 0.62, active.duration - 0.05))
                    hand_late, _ = world.link_pose(q_late, ("panda", "panda_hand"))
                    world.add_box("overrun_block", (0.08, 0.08, 0.24), hand_late)
                    active_overrun_obs = "overrun_block"
                    step = executor.commit_replan(res, t_actual, t_actual)
                    metrics.record_executor_step(step)
                    overrun2_done = True
                    if (
                        step.outcome == HandoffOutcome.ENTERED_BRAKING
                        and step.discard_reason in (
                            PlanDiscardReason.STALE_WORLD_VERSION,
                            PlanDiscardReason.HANDOFF_DISCONTINUITY,
                        )
                        and step.braking_certified
                    ):
                        _record_brake_continuity(active, t_actual)
                        late_blocked_braked += 1
                elif inject_prefix_overrun:
                    t_probe = min(t_actual + 0.58, active.duration - 0.06)
                    t_next = min(t_probe + 0.02, active.duration)
                    q_probe, _, _ = active.sample(t_probe)
                    hand_probe, _ = world.link_pose(q_probe, ("panda", "panda_hand"))
                    world.add_box("overrun_prefix_block", (0.07, 0.07, 0.18), hand_probe)
                    active_overrun_obs = "overrun_prefix_block"
                    step = executor.commit_replan(res, t_actual, t_next)
                    metrics.record_executor_step(step)
                    overrun3_done = True
                    if (
                        step.outcome == HandoffOutcome.ENTERED_BRAKING
                        and step.discard_reason == PlanDiscardReason.UNSAFE_EXECUTION_PREFIX
                        and (not step.prefix_safe)
                        and step.braking_certified
                    ):
                        _record_brake_continuity(active, t_actual)
                        late_prefix_braked += 1
                else:
                    step = executor.commit_replan(res, t_actual, t_actual)
                    metrics.record_executor_step(step)
                    if inject_safe_overrun:
                        overrun1_done = True
                        if (
                            step.outcome == HandoffOutcome.CONTINUED_ACTIVE
                            and step.discard_reason == PlanDiscardReason.HANDOFF_DISCONTINUITY
                        ):
                            late_safe_rejected += 1
                        # Verify P1 backdated commit guard + P2 prefix_safe=False when rejected early.
                        t_before_backdate = executor.t_on_active
                        st_back = executor.commit_replan(res, t_plan_start, t_sw)
                        if (
                            st_back.discard_reason == PlanDiscardReason.INVALID_EXECUTION_TIME
                            and (not st_back.prefix_safe)
                            and np.isclose(executor.t_on_active, t_before_backdate, atol=1e-12)
                        ):
                            backdate_rejected += 1
            else:
                step = executor.commit_replan(res, t_plan_start, t_sw)
                metrics.record_executor_step(step)

        elif executor.state == ExecutionState.BRAKING:
            step = executor.advance_braking(dt_tick)
            metrics.record_executor_step(step)

        elif executor.state == ExecutionState.STOPPED:
            if active_overrun_obs is not None:
                world.remove_obstacle(active_overrun_obs)
                active_overrun_obs = None
            q_st = executor.stopped_position
            assert q_st is not None
            t_r0 = perf_counter()
            res = planner.replan(
                q_st,
                np.zeros_like(q_st),
                prev_traj=last_exec_traj,
                goal=active_target,
                ddq_now=np.zeros_like(q_st) if spline_order == 5 else None,
                reuse_if_valid=False,
                time_budget_s=budget_s,
                config=cfg,
            )
            metrics.record_replan(res, (perf_counter() - t_r0) * 1000.0)
            step = executor.commit_replan(res, 0.0, 0.0)
            metrics.record_executor_step(step, was_recovery=True)
            exec_ticks_since_recovery = 0
        else:
            metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
            break

        metrics.record_tick((perf_counter() - t_tick0) * 1000.0, 0.0)
        if overrun1_done and overrun2_done and overrun3_done and _reached_rest_goal(executor, active_target):
            reached_goal = True
            break

    if active_overrun_obs is not None:
        world.remove_obstacle(active_overrun_obs)

    summary = metrics.to_summary(
        scenario="wallclock_overrun",
        mode="coal",
        hz=hz,
        retimer=retimer,
        strict_ccd=strict_ccd,
        reached_goal=reached_goal,
        extra={
            "wallclock_overrun_ticks": wallclock_overrun_ticks,
            "max_overrun_elapsed_ms": max_overrun_elapsed_ms,
            "late_safe_rejected": late_safe_rejected,
            "backdate_rejected": backdate_rejected,
            "late_blocked_braked": late_blocked_braked,
            "late_prefix_braked": late_prefix_braked,
            "max_brake_pos_jump": max_brake_pos_jump,
            "max_brake_vel_jump": max_brake_vel_jump,
            "max_brake_acc_jump": max_brake_acc_jump,
        },
    )
    if verbose:
        print_summary(summary)
    return summary


def run_benchmark_suite(
    *,
    hz: float = 20.0,
    spline_order: int = 5,
    retimer: str = "toppra",
    jerk_limit: float | None = 80.0,
    strict_ccd: bool = True,
    verbose: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run all Step 2b-2c acceptance scenarios (simulated-time throughput + real wall-clock overrun)."""
    results: dict[str, dict[str, Any]] = {}
    results["static"] = run_static_continuous_scenario(
        hz=hz, spline_order=spline_order, retimer=retimer, jerk_limit=jerk_limit, strict_ccd=strict_ccd, verbose=verbose
    )
    results["dynamic_coal"] = run_demo(
        mode="coal", hz=hz, spline_order=spline_order, strict_ccd=strict_ccd, retimer=retimer, jerk_limit=jerk_limit, verbose=verbose
    )
    results["dynamic_esdf"] = run_demo(
        mode="esdf", hz=hz, spline_order=spline_order, strict_ccd=strict_ccd, retimer=retimer, jerk_limit=jerk_limit, verbose=verbose
    )
    results["high_freq_version"] = run_high_freq_version_scenario(
        hz=hz, spline_order=spline_order, retimer=retimer, jerk_limit=jerk_limit, strict_ccd=strict_ccd, verbose=verbose
    )
    results["timeout_cancel"] = run_timeout_cancel_scenario(
        hz=hz, spline_order=spline_order, retimer=retimer, jerk_limit=jerk_limit, strict_ccd=strict_ccd, verbose=verbose
    )
    results["brake_recover"] = run_brake_recover_cycles_scenario(
        hz=hz, spline_order=spline_order, retimer=retimer, jerk_limit=jerk_limit, strict_ccd=strict_ccd, verbose=verbose
    )
    results["wallclock_overrun"] = run_wallclock_overrun_handoff_scenario(
        hz=hz, spline_order=spline_order, retimer=retimer, jerk_limit=jerk_limit, strict_ccd=strict_ccd, verbose=verbose
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop 20 Hz Panda reactive replanning benchmark/demo")
    parser.add_argument("--mode", choices=("coal", "esdf", "both"), default="both")
    parser.add_argument("--hz", type=float, default=20.0)
    parser.add_argument("--spline-order", type=int, choices=(3, 5), default=3)
    parser.add_argument("--retimer", choices=("builtin", "toppra"), default="builtin")
    parser.add_argument("--jerk-limit", type=float, default=None)
    parser.add_argument(
        "--scenario",
        choices=(
            "dynamic_intrusion",
            "static",
            "high_freq_version",
            "timeout_cancel",
            "brake_recover",
            "wallclock_overrun",
            "all",
        ),
        default="dynamic_intrusion",
    )
    parser.add_argument("--no-strict-ccd", action="store_true")
    parser.add_argument("--max-ticks", type=int, default=120)
    args = parser.parse_args()

    strict_ccd = not args.no_strict_ccd
    if args.scenario == "all":
        run_benchmark_suite(
            hz=args.hz,
            spline_order=args.spline_order,
            retimer=args.retimer,
            jerk_limit=args.jerk_limit,
            strict_ccd=strict_ccd,
            verbose=True,
        )
    elif args.scenario == "static":
        run_static_continuous_scenario(
            hz=args.hz, spline_order=args.spline_order, retimer=args.retimer, jerk_limit=args.jerk_limit, strict_ccd=strict_ccd
        )
    elif args.scenario == "high_freq_version":
        run_high_freq_version_scenario(
            hz=args.hz, spline_order=args.spline_order, retimer=args.retimer, jerk_limit=args.jerk_limit, strict_ccd=strict_ccd
        )
    elif args.scenario == "timeout_cancel":
        run_timeout_cancel_scenario(
            hz=args.hz, spline_order=args.spline_order, retimer=args.retimer, jerk_limit=args.jerk_limit, strict_ccd=strict_ccd
        )
    elif args.scenario == "brake_recover":
        run_brake_recover_cycles_scenario(
            hz=args.hz, spline_order=args.spline_order, retimer=args.retimer, jerk_limit=args.jerk_limit, strict_ccd=strict_ccd
        )
    elif args.scenario == "wallclock_overrun":
        run_wallclock_overrun_handoff_scenario(
            hz=args.hz, spline_order=args.spline_order, retimer=args.retimer, jerk_limit=args.jerk_limit, strict_ccd=strict_ccd
        )
    else:
        modes = ("coal", "esdf") if args.mode == "both" else (args.mode,)
        for m in modes:
            run_demo(
                mode=m,
                hz=args.hz,
                spline_order=args.spline_order,
                strict_ccd=strict_ccd,
                max_ticks=args.max_ticks,
                retimer=args.retimer,
                jerk_limit=args.jerk_limit,
                verbose=True,
            )


if __name__ == "__main__":
    main()
