"""Closed-loop 20 Hz reactive replanning visualizer for editor Play mode.

Demonstrates mid-motion obstacle interception with an original-plan ghost arm
and asynchronous background replanning (scheduled switch-time continuity):
- Departure: draws the full original (pink) end-effector path and hides the
  ghost arm while it overlaps the live Panda.
- Mid-motion intercept: after the end-effector covers 28% of the original path
  arc length, smoothly sweeps the 8 cm MovingObstacle over 0.30 s to the
  workspace midline offset 18 cm toward the destination.
- Asynchronous 20 Hz C^2 handoff: a dedicated worker thread owns the planning
  PlanningWorld and solves each upcoming 50 ms swept-obstacle interval starting
  from the scheduled switch state (q, dq, ddq). The main render thread owns a
  separate observer PlanningWorld, plays only verified trajectory intervals at
  frame rate without blocking on SQP/CCD, and holds safely at the end of the
  verified interval if a background replan arrives late.
- Arrival & mirror: pauses briefly at the destination keeping the pink original
  path and yellow executed trail visible, then mirrors on the return leg.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import threading
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

import gobot
from gobot import render
from gobot.planning import (
    MotionPlanner,
    MotionPlanRequest,
    PlanningWorld,
    PoseConstraint,
    SolverConfig,
    Trajectory,
)

ROBOT = "panda"
HAND = (ROBOT, "panda_hand")
LINK_NAMES = [f"panda_link{i}" for i in range(9)] + [HAND[1]]
IGNORED_MOUNTS = (
    ("panda_link0", "panda_link2"),
    ("panda_link4", "panda_link6"),
    ("panda_link7", "panda_hand"),
)
DOWN = np.diag([-1.0, 1.0, -1.0]).astype(np.float64)
IK_SEED = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)

REPLAN_HZ = 20.0
DT_TICK = 1.0 / REPLAN_HZ
REPLAN_TIME_BUDGET_S = 0.85 * DT_TICK
REPLAN_FALLBACK_TIME_BUDGET_S = 0.12
MAX_REPLAN_TIME_BUDGET_S = 5.0
TIME_EPS = 1e-9
# Demo motion limit (rad/s^3), before applying the planner's speed scales.
JOINT_JERK_LIMIT = 150.0

# Mid-motion interception parameters (verified across 3 round-trips / 6 legs).
TRIGGER_ARC_FRACTION = 0.28
SWEEP_DURATION = 0.30
INTERCEPT_OFFSET_M = 0.16  # Leave wrist clearance at the goal during the obstacle sweep.
STANDBY_OUT_M = 0.28
STANDBY_ALONG_M = 0.24

# Visual hold & collision highlight timings.
GHOST_HIT_FLASH_S = 0.55
HOLD_PAUSE_S = 0.35
HOLD_RETRACT_S = 0.50
HOLD_DURATION = HOLD_PAUSE_S + HOLD_RETRACT_S


def _validate_replan_budget_s(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(
            f"{name} must be a finite number in (0, {MAX_REPLAN_TIME_BUDGET_S}] s, got {value!r}"
        )
    budget = float(value)
    if not np.isfinite(budget) or budget <= 0.0 or budget > MAX_REPLAN_TIME_BUDGET_S:
        raise ValueError(
            f"{name} must be finite and in (0, {MAX_REPLAN_TIME_BUDGET_S}] s, got {value!r}"
        )
    return budget


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _fk_poses_batch_xyzw(world: PlanningWorld, q_batch: np.ndarray, link_ids: list[int]) -> np.ndarray:
    pos, rot = world.forward_kinematics(q_batch)
    pos_sel = pos[:, link_ids, :]
    rot_sel = rot[:, link_ids, :, :]
    quat = Rotation.from_matrix(rot_sel.reshape(-1, 3, 3)).as_quat().reshape(*pos_sel.shape[:-1], 4)
    return np.concatenate((pos_sel, quat), axis=-1).astype(np.float32)


def _sample_ee_curve_with_times(
    world: PlanningWorld, traj: Trajectory, samples: int = 72
) -> tuple[np.ndarray, np.ndarray]:
    dur = float(traj.duration)
    if dur <= 1e-4:
        q_end, _, _ = traj.sample(dur)
        pts, _ = world.link_pose(q_end[None, :], HAND)
        return np.array([0.0], dtype=np.float64), pts
    ts = np.linspace(0.0, dur, samples)
    qs, _, _ = traj.sample(ts)
    pts, _ = world.link_pose(qs, HAND)
    return ts, pts


def _arc_length_trigger_time(world: PlanningWorld, traj: Trajectory, fraction: float) -> float:
    ts = np.linspace(0.0, float(traj.duration), 96)
    qs, _, _ = traj.sample(ts)
    pts, _ = world.link_pose(qs, HAND)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(cum[-1])
    if total <= 1e-9:
        return 0.0
    return float(np.interp(float(np.clip(fraction, 0.0, 1.0)) * total, cum, ts))


def _point_to_polyline_distance(point: np.ndarray, polyline: np.ndarray) -> float:
    """Exact minimum Euclidean distance from a 3D point to a piecewise-linear curve."""
    if len(polyline) == 0:
        return 0.0
    if len(polyline) == 1:
        return float(np.linalg.norm(point - polyline[0]))
    a = polyline[:-1]
    ab = polyline[1:] - a
    ap = point[None, :] - a
    ab_len2 = np.sum(ab * ab, axis=-1)
    t = np.where(ab_len2 > 1e-12, np.sum(ap * ab, axis=-1) / np.maximum(ab_len2, 1e-12), 0.0)
    t = np.clip(t, 0.0, 1.0)
    closest = a + t[:, None] * ab
    return float(np.min(np.linalg.norm(point[None, :] - closest, axis=-1)))


def _create_ghost_visuals(parent, links):
    """Create pink original-plan ghost links with red collision-flash overlays."""
    group = parent.add_child(gobot.create_node("Node3D", "OriginalPlanGhost"))
    entries = []
    for link in links:
        frame = group.add_child(gobot.create_node("Node3D", link.name))
        frame.visible = False
        normal_meshes = []
        hit_meshes = []
        for child in link.children:
            if isinstance(child, gobot.MeshInstance3D):
                normal = child.create_visual_instance("res://ghost_material.jres")
                normal.cast_shadow = False
                frame.add_child(normal)
                normal_meshes.append(normal)

                hit = child.create_visual_instance("res://ghost_hit_material.jres")
                hit.cast_shadow = False
                hit.visible = False
                frame.add_child(hit)
                hit_meshes.append(hit)
        entries.append((link.name, frame, normal_meshes, hit_meshes))
    return entries


class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null
    replan_time_budget_s: float = REPLAN_TIME_BUDGET_S
    replan_fallback_time_budget_s: float = REPLAN_FALLBACK_TIME_BUDGET_S

    def set_replan_time_budgets(
        self,
        *,
        primary_s: float | None = None,
        fallback_s: float | None = None,
    ) -> None:
        """Override per-replan wall-clock budgets within strict finite bounds.

        Production runs keep the real-time 20 Hz defaults (REPLAN_TIME_BUDGET_S
        and REPLAN_FALLBACK_TIME_BUDGET_S). Functional regression tests on shared
        runners may pass explicit finite overrides without relaxing strict CCD or
        safe-stop checks.
        """
        new_primary = (
            self.replan_time_budget_s
            if primary_s is None
            else _validate_replan_budget_s(primary_s, "primary_s")
        )
        new_fallback = (
            self.replan_fallback_time_budget_s
            if fallback_s is None
            else _validate_replan_budget_s(fallback_s, "fallback_s")
        )
        self.replan_time_budget_s = new_primary
        self.replan_fallback_time_budget_s = new_fallback

    def _ready(self):
        self.ready = False
        self.init_error: str | None = None
        self.init_event = threading.Event()
        self.init_data: dict | None = None
        self.shutdown_event = threading.Event()
        self.executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="reactive_replan"
        )
        self._pending_replan: dict | None = None
        self._pending_next_leg: Future | None = None

        snapshot = self.context.compile_physics_scene_snapshot()
        robot = next(r for r in snapshot["robots"] if r["name"] == ROBOT)
        self.links_by_name = {
            link["name"]: self.get_node(link["path"].removeprefix(self.node.path + "/"))
            for link in robot["links"]
        }
        self.obstacle_node = self.get_node("MovingObstacle")
        self.obs_shape = self.get_node("MovingObstacle/Collision").path
        self.start_xyz = np.asarray(self.get_node("Start").position, dtype=np.float64)
        self.goal_xyz = np.asarray(self.get_node("Goal").position, dtype=np.float64)
        self.mid_xy = 0.5 * (self.start_xyz[:2] + self.goal_xyz[:2])
        self.obs_z = float(self.obstacle_node.position[2])

        axis = self.goal_xyz[:2] - self.start_xyz[:2]
        axis_norm = float(np.linalg.norm(axis))
        self.corridor_dir_xy = axis / axis_norm if axis_norm > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)
        out = np.array([self.corridor_dir_xy[1], -self.corridor_dir_xy[0]], dtype=np.float64)
        if float(np.dot(out, self.mid_xy)) < 0.0:
            out = -out
        self.out_dir_xy = out

        self.obs_pos = self._leg_standby_center(0)

        def _worker():
            try:
                if self.shutdown_event.is_set():
                    return
                ignored = [((ROBOT, a), (ROBOT, b)) for a, b in IGNORED_MOUNTS]
                # Worker-owned planning world (used exclusively on the single worker thread).
                world = PlanningWorld.from_snapshot(
                    snapshot,
                    {ROBOT: "panda_link0"},
                    ignored_link_pairs=ignored,
                    default_acceleration_limit=10.0,
                )
                world.update_obstacle_pose(self.obs_shape, self.obs_pos)
                world.set_jerk_limits(np.minimum(world.jerk_limits, JOINT_JERK_LIMIT))
                if self.shutdown_event.is_set():
                    return

                # Main-thread-owned observer world (FK, ghost hit checks, hold clearance checks).
                observer_world = PlanningWorld.from_snapshot(
                    snapshot,
                    {ROBOT: "panda_link0"},
                    ignored_link_pairs=ignored,
                    default_acceleration_limit=10.0,
                )
                observer_world.update_obstacle_pose(self.obs_shape, self.obs_pos)
                observer_world.set_jerk_limits(np.minimum(observer_world.jerk_limits, JOINT_JERK_LIMIT))
                if self.shutdown_event.is_set():
                    return

                planner = MotionPlanner(world, backend="coal")
                ik_s = planner.solve_ik(
                    [PoseConstraint(HAND, self.start_xyz, DOWN, position_tolerance=1e-4, rotation_tolerance=1e-2)],
                    seed=world.initial_positions,
                    margin=0.002,
                    world_margin=0.01,
                )
                if self.shutdown_event.is_set():
                    return
                ik_g = planner.solve_ik(
                    [PoseConstraint(HAND, self.goal_xyz, DOWN, position_tolerance=1e-4, rotation_tolerance=1e-2)],
                    seed=IK_SEED,
                    margin=0.002,
                    world_margin=0.01,
                )
                if not (ik_s.success and ik_g.success):
                    raise RuntimeError(f"Initial IK failed: start={ik_s.reason}, goal={ik_g.reason}")
                if self.shutdown_event.is_set():
                    return

                cfg = SolverConfig(
                    waypoints=14,
                    margin=0.002,
                    world_margin=0.01,
                    collision_substeps=6,
                    iterations=30,
                    stop_at_endpoints=True,
                    first_feasible=False,
                    use_global_seeding=True,
                    num_seeds=1,
                    rrt_timeout_s=0.03,
                    velocity_scale=0.65,
                    acceleration_scale=0.65,
                    jerk_scale=0.65,
                    spline_order=5,
                    strict_ccd=True,
                )
                init_res = planner.plan(
                    MotionPlanRequest(start=ik_s.positions, goal=ik_g.positions, config=cfg)
                )
                if self.shutdown_event.is_set():
                    return
                if not init_res.success or init_res.trajectory is None:
                    raise RuntimeError(f"Initial plan failed: {init_res.reason}")

                self.init_data = {
                    "world": world,
                    "observer_world": observer_world,
                    "planner": planner,
                    "q_start": ik_s.positions.copy(),
                    "q_goal": ik_g.positions.copy(),
                    "cfg": cfg,
                    "init_res": init_res,
                }
            except Exception as exc:
                if not self.shutdown_event.is_set():
                    self.init_error = str(exc)
            finally:
                self.init_event.set()

        self.worker = self.executor.submit(_worker)
        print("Reactive Replanning: solving initial IK and trajectory in background...")

    def _leg_sign(self, leg_index: int) -> float:
        return 1.0 if (leg_index % 2 == 0) else -1.0

    def _leg_standby_center(self, leg_index: int) -> np.ndarray:
        sign = self._leg_sign(leg_index)
        xy = self.mid_xy + STANDBY_OUT_M * self.out_dir_xy + (sign * STANDBY_ALONG_M) * self.corridor_dir_xy
        return np.array([xy[0], xy[1], self.obs_z], dtype=np.float64)

    def _leg_intercept_center(self, leg_index: int) -> np.ndarray:
        sign = self._leg_sign(leg_index)
        xy = self.mid_xy + (sign * INTERCEPT_OFFSET_M) * self.corridor_dir_xy
        return np.array([xy[0], xy[1], self.obs_z], dtype=np.float64)

    def _leg_obstacle_center(self, leg_index: int, t_leg: float) -> np.ndarray:
        """Hold at standby until 28% original arc length, then sweep in over 0.30 s."""
        standby = self._leg_standby_center(leg_index)
        intercept = self._leg_intercept_center(leg_index)
        t_trigger = getattr(self, "t_trigger", 0.0)
        if t_leg <= t_trigger:
            return standby
        u = _smoothstep((t_leg - t_trigger) / SWEEP_DURATION)
        return standby + u * (intercept - standby)

    def _hold_obstacle_center(self, next_leg_index: int, hold_elapsed: float) -> np.ndarray:
        """Pause briefly so the user sees the path divergence, then retract smoothly."""
        if hold_elapsed <= HOLD_PAUSE_S:
            return self.hold_start_pos.copy()
        target = self._leg_standby_center(next_leg_index)
        u = _smoothstep((hold_elapsed - HOLD_PAUSE_S) / HOLD_RETRACT_S)
        return self.hold_start_pos + u * (target - self.hold_start_pos)

    def _set_obstacle_sweep(
        self, start_pos: np.ndarray, end_pos: np.ndarray, *, target_world: PlanningWorld | None = None
    ) -> float:
        # Each sweep is a straight translation. Every rendered box is within half
        # the travel distance of the midpoint box throughout this control interval.
        w = self.world if target_world is None else target_world
        w.update_obstacle_pose(self.obs_shape, (start_pos + end_pos) * 0.5)
        return self.cfg.world_margin + 0.5 * float(np.linalg.norm(end_pos - start_pos))

    def _finish_init(self):
        if self.shutdown_event.is_set():
            return
        if self.init_error is not None:
            raise RuntimeError(self.init_error)
        data = self.init_data
        if data is None:
            return
        self.world: PlanningWorld = data["world"]
        self.observer_world: PlanningWorld = data["observer_world"]
        self.planner: MotionPlanner = data["planner"]
        self.q_endpoints = (data["q_start"], data["q_goal"])
        self.cfg: SolverConfig = data["cfg"]
        self.obstacle_pairs = [
            i for i, pair in enumerate(self.observer_world.collision_pairs) if self.obs_shape in pair
        ]

        robot_prefix = f"{ROBOT}/"
        self.obs_pair_links: list[tuple[int, str]] = []
        for idx in self.obstacle_pairs:
            a, b = self.observer_world.collision_pairs[idx]
            robot_label = a if b == self.obs_shape else b
            if robot_label.startswith(robot_prefix):
                self.obs_pair_links.append((idx, robot_label.split("/")[1]))

        self.links = [self.links_by_name[name] for name in LINK_NAMES]
        self.link_ids = [self.observer_world.links[(ROBOT, name)] for name in LINK_NAMES]
        self.ghost_entries = _create_ghost_visuals(self.node, self.links)

        self.replan_counts = {"reused_prev": 0, "warm_start": 0, "global_fallback": 0}
        self.max_switch_pos_jump = 0.0
        self.max_switch_vel_jump = 0.0
        self.max_switch_acc_jump = 0.0
        self.late_replan_frames = 0
        self._begin_leg(0, data["init_res"], self.q_endpoints[0])
        self.ready = True
        print(
            f"Reactive Replanning ready (async 20 Hz Coal C^2, strict CCD): "
            f"orig duration={self.orig_traj.duration:.2f} s, intercept at t={self.t_trigger:.2f} s (28% arc). "
            "Pink = original plan & ghost (colliding links flash red), "
            "Cyan = live replanned path, Yellow = executed EE trail."
        )

    def _begin_leg(self, leg_index: int, plan_res, start_q: np.ndarray):
        self.leg_index = leg_index
        self.orig_traj: Trajectory = plan_res.trajectory
        self.active_traj: Trajectory = plan_res.trajectory
        self.t_trigger = _arc_length_trigger_time(self.observer_world, self.orig_traj, TRIGGER_ARC_FRACTION)
        self.t_on_active = 0.0
        self.t_leg = 0.0
        # The departure plan is strictly valid against the stationary standby obstacle up to t_trigger.
        duration = float(self.active_traj.duration)
        initial_verified = min(DT_TICK, self.t_trigger, duration)
        if duration - initial_verified <= TIME_EPS:
            initial_verified = duration
        self.verified_until = initial_verified
        self.tick_remaining = initial_verified
        self.holding = False
        self.hold_elapsed = 0.0
        self.last_witnesses: np.ndarray | None = None
        self._pending_replan = None
        self._pending_next_leg = None

        self.ghost_hit_triggered = False
        self.ghost_hit_links: set[str] = set()
        self.ghost_hit_flash_remaining = 0.0
        self.max_ee_deviation_m = 0.0
        self.min_live_clearance_m = float("inf")
        self.min_orig_clearance_m = float("inf")
        self.leg_replan_counts = {"reused_prev": 0, "warm_start": 0, "global_fallback": 0}
        self.leg_late_frames = 0

        self.obs_pos = self._leg_standby_center(leg_index)
        self.observer_world.update_obstacle_pose(self.obs_shape, self.obs_pos)
        _, self.orig_ee_pts = _sample_ee_curve_with_times(self.observer_world, self.orig_traj, samples=72)
        self._cache_active_plan_curve()
        self.ee_trail: list[np.ndarray] = []

        self._apply_robot_ghost_and_obstacle(start_q, start_q, self.obs_pos, dt=0.0, check_ghost_hit=False)
        self._refresh_plan_curve()
        self._redraw_debug(show_live_plan=True)

        # Immediately kick off the background replan targeting the first scheduled switch point.
        if self.verified_until < duration - TIME_EPS:
            self._submit_replan_job(
                leg_index=self.leg_index,
                traj=self.active_traj,
                t_switch=self.verified_until,
                t_leg_switch=self.verified_until,
            )

    def _cache_active_plan_curve(self):
        self._plan_curve_ts, self._plan_curve_pts = _sample_ee_curve_with_times(
            self.observer_world, self.active_traj, samples=72
        )

    def _refresh_plan_curve(self):
        t_cur = float(np.clip(self.t_on_active, 0.0, self.active_traj.duration))
        ts = self._plan_curve_ts
        pts = self._plan_curve_pts
        if len(ts) <= 1 or t_cur >= ts[-1] - 1e-6:
            self.plan_ee_pts = pts[-1:]
            return
        idx = int(np.searchsorted(ts, t_cur, side="right"))
        if idx <= 0:
            self.plan_ee_pts = pts
            return
        t0, t1 = float(ts[idx - 1]), float(ts[idx])
        alpha = (t_cur - t0) / max(t1 - t0, 1e-12)
        head = (1.0 - alpha) * pts[idx - 1] + alpha * pts[idx]
        self.plan_ee_pts = np.vstack((head[None, :], pts[idx:]))

    def _check_obstacle_distances(
        self, q: np.ndarray, *, exact_if_below: float | None = None
    ) -> tuple[float, list[str]]:
        if not self.obs_pair_links:
            return float("inf"), []
        # Fast convex-hull broad check first; refine with verify_original=True only when close.
        hull_dists = self.observer_world.collision_distances(q, verify_original=False)
        hull_min = min(float(hull_dists[idx]) for idx, _ in self.obs_pair_links)
        if exact_if_below is not None and hull_min >= exact_if_below:
            return hull_min, []
        distances = self.observer_world.collision_distances(q, verify_original=True)
        min_d = float("inf")
        hits: list[str] = []
        for pair_idx, link_name in self.obs_pair_links:
            d = float(distances[pair_idx])
            if d < min_d:
                min_d = d
            if d < 0.0:
                hits.append(link_name)
        return min_d, hits

    def _apply_robot_ghost_and_obstacle(
        self,
        q_live: np.ndarray,
        q_orig: np.ndarray,
        obs_pos: np.ndarray,
        *,
        dt: float,
        check_ghost_hit: bool,
        hide_ghost: bool = False,
    ):
        orig_poses, live_poses = _fk_poses_batch_xyzw(
            self.observer_world, np.stack((q_orig, q_live), axis=0), self.link_ids
        )
        self.context.apply_link_poses(self.links, live_poses)
        self.obstacle_node.position = obs_pos.tolist()

        ee_live = live_poses[-1, :3].astype(np.float64)
        if not hide_ghost:
            path_dev = _point_to_polyline_distance(ee_live, self.orig_ee_pts)
            self.max_ee_deviation_m = max(self.max_ee_deviation_m, path_dev)
        if not self.ee_trail or float(np.linalg.norm(ee_live - self.ee_trail[-1])) >= 0.008:
            self.ee_trail.append(ee_live)
            if len(self.ee_trail) > 200:
                self.ee_trail = self.ee_trail[-200:]

        if check_ghost_hit:
            self.observer_world.update_obstacle_pose(self.obs_shape, obs_pos)
            live_d, _ = self._check_obstacle_distances(q_live, exact_if_below=0.04)
            # Convex hull encloses the original mesh, so hull_d >= 0 rules out real contact.
            orig_d, hit_links = self._check_obstacle_distances(q_orig, exact_if_below=0.0)
            self.min_live_clearance_m = min(self.min_live_clearance_m, live_d)
            self.min_orig_clearance_m = min(self.min_orig_clearance_m, orig_d)
            if not self.ghost_hit_triggered and hit_links:
                self.ghost_hit_triggered = True
                self.ghost_hit_links = set(hit_links)
                self.ghost_hit_flash_remaining = GHOST_HIT_FLASH_S
                hit_detail = f", d={orig_d * 1000.0:.1f} mm" if np.isfinite(orig_d) else ""
                print(
                    f"[leg {self.leg_index + 1}] original plan hit MovingObstacle "
                    f"({', '.join(sorted(self.ghost_hit_links))}{hit_detail}); "
                    f"live arm clearance={live_d * 1000.0:.1f} mm"
                )
            elif self.ghost_hit_flash_remaining > 0.0 and hit_links:
                self.ghost_hit_links.update(hit_links)

        if self.ghost_hit_flash_remaining > 0.0:
            self.ghost_hit_flash_remaining = max(0.0, self.ghost_hit_flash_remaining - dt)

        sep = np.linalg.norm(orig_poses[:, :3] - live_poses[:, :3], axis=-1)
        align = np.abs((orig_poses[:, 3:] * live_poses[:, 3:]).sum(axis=-1))
        diverged = (sep > 1e-4) | (align < 1.0 - 1e-5)

        for (link_name, frame, normal_meshes, hit_meshes), pose, is_div in zip(
            self.ghost_entries, orig_poses, diverged, strict=True
        ):
            flash_red = (
                (not hide_ghost)
                and self.ghost_hit_flash_remaining > 0.0
                and (link_name in self.ghost_hit_links)
            )
            show = (not hide_ghost) and (bool(is_div) or flash_red)
            frame.visible = show
            if show:
                frame.set_global_transform(pose[:3], (pose[6], *pose[3:6]))
                for m in normal_meshes:
                    m.visible = not flash_red
                for m in hit_meshes:
                    m.visible = flash_red

    def _redraw_debug(self, *, show_live_plan: bool = True):
        arrows = []
        orig_color = (1.0, 0.35, 0.67, 0.88)
        plan_color = (0.10, 0.95, 0.90, 1.0)
        trail_color = (1.0, 0.82, 0.20, 0.95)
        witness_color = (1.0, 0.22, 0.14, 1.0)

        # 1. Full original plan curve (pink) — kept visible throughout the leg and arrival hold.
        if len(self.orig_ee_pts) >= 2:
            for a, b in zip(self.orig_ee_pts[:-1], self.orig_ee_pts[1:]):
                if np.any(a != b):
                    arrows.append(render.DebugArrow(a.tolist(), (b - a).tolist(), color=orig_color, show_head=False))

        # 2. Live replanned remaining curve (cyan).
        if show_live_plan and len(self.plan_ee_pts) >= 2:
            for a, b in zip(self.plan_ee_pts[:-1], self.plan_ee_pts[1:]):
                if np.any(a != b):
                    arrows.append(render.DebugArrow(a.tolist(), (b - a).tolist(), color=plan_color, show_head=False))

        # 3. Executed EE trail (yellow) — kept visible during arrival hold alongside the pink original path.
        if len(self.ee_trail) >= 2:
            for a, b in zip(self.ee_trail[:-1], self.ee_trail[1:]):
                if np.any(a != b):
                    arrows.append(render.DebugArrow(a.tolist(), (b - a).tolist(), color=trail_color, show_head=False))

        # 4. Active collision witnesses from latest replan (red).
        if show_live_plan and self.last_witnesses is not None:
            rows = np.asarray(self.last_witnesses, dtype=np.float64)
            if rows.ndim == 2 and len(rows) > 0:
                dists = np.linalg.norm(rows[:, 3:6] - rows[:, :3], axis=-1)
                order = np.argsort(dists)
                picked: list[np.ndarray] = []
                for idx in order:
                    if dists[idx] <= 1e-6 or dists[idx] > 0.12:
                        continue
                    mid = 0.5 * (rows[idx, :3] + rows[idx, 3:6])
                    if any(np.linalg.norm(mid - p) < 0.06 for p in picked):
                        continue
                    picked.append(mid)
                    a = rows[idx, :3]
                    b = rows[idx, 3:6]
                    arrows.append(render.DebugArrow(a.tolist(), (b - a).tolist(), color=witness_color, show_head=False))
                    if len(picked) >= 4:
                        break

        render.set_debug_arrows(arrows)

    def _run_replan_worker(
        self,
        leg_index: int,
        prev_traj: Trajectory,
        t_switch: float,
        t_leg_switch: float,
    ) -> dict:
        """Worker-thread entry point: solve next 50 ms swept-obstacle window from scheduled switch state."""
        if self.shutdown_event.is_set():
            return {"cancelled": True}

        start_pos = self._leg_obstacle_center(leg_index, t_leg_switch)
        end_pos = self._leg_obstacle_center(leg_index, t_leg_switch + DT_TICK)
        sweep_margin = self._set_obstacle_sweep(start_pos, end_pos, target_world=self.world)
        cfg = replace(self.cfg, world_margin=sweep_margin)
        goal_q = self.q_endpoints[1] if (leg_index % 2 == 0) else self.q_endpoints[0]
        t_clamped = float(np.clip(t_switch, 0.0, prev_traj.duration))
        q_sw, dq_sw, ddq_sw = prev_traj.sample(t_clamped)

        primary_budget_s = _validate_replan_budget_s(
            self.replan_time_budget_s, "replan_time_budget_s"
        )
        fallback_budget_s = _validate_replan_budget_s(
            self.replan_fallback_time_budget_s, "replan_fallback_time_budget_s"
        )

        t0 = perf_counter()
        res = self.planner.replan(
            q_sw,
            dq_sw,
            prev_traj=prev_traj,
            ddq_now=ddq_sw,
            goal=goal_q,
            t_on_prev=t_clamped,
            reuse_if_valid=True,
            time_budget_s=primary_budget_s,
            config=cfg,
        )
        elapsed_ms = (perf_counter() - t0) * 1000.0

        if not (res.success and res.trajectory is not None) and not self.shutdown_event.is_set():
            # Fallback to first-feasible within a wider budget if CPU jitter cut off full SQP polish.
            res = self.planner.replan(
                q_sw,
                dq_sw,
                prev_traj=prev_traj,
                ddq_now=ddq_sw,
                goal=goal_q,
                t_on_prev=t_clamped,
                reuse_if_valid=False,
                time_budget_s=fallback_budget_s,
                config=replace(cfg, first_feasible=True),
            )
            elapsed_ms = (perf_counter() - t0) * 1000.0

        return {
            "cancelled": False,
            "res": res,
            "elapsed_ms": elapsed_ms,
            "world_version": self.world.version,
            "expected_state": (q_sw, dq_sw, ddq_sw),
        }

    def _submit_replan_job(self, *, leg_index: int, traj: Trajectory, t_switch: float, t_leg_switch: float):
        assert self.executor is not None
        future = self.executor.submit(self._run_replan_worker, leg_index, traj, t_switch, t_leg_switch)
        self._pending_replan = {
            "future": future,
            "leg_index": leg_index,
            "source_traj": traj,
            "t_switch": float(t_switch),
            "t_leg_switch": float(t_leg_switch),
        }

    def _try_commit_pending_replan(self, *, wait: bool = False) -> bool:
        """Switch onto the precomputed background trajectory at the scheduled switch boundary.

        Returns True if a switch happened, False if the background worker is still computing.
        """
        pending = self._pending_replan
        if pending is None:
            if self.t_on_active < float(self.active_traj.duration) - TIME_EPS:
                self._submit_replan_job(
                    leg_index=self.leg_index,
                    traj=self.active_traj,
                    t_switch=self.t_on_active,
                    t_leg_switch=self.t_leg,
                )
                pending = self._pending_replan
            else:
                return False

        assert pending is not None
        future: Future = pending["future"]
        if not wait and not future.done():
            return False

        payload = future.result()
        self._pending_replan = None
        if payload.get("cancelled"):
            return False

        # Discard stale job if leg or source trajectory changed.
        if pending["leg_index"] != self.leg_index or pending["source_traj"] is not self.active_traj:
            return False

        res = payload["res"]
        elapsed_ms = float(payload["elapsed_ms"])
        if not res.success or res.trajectory is None:
            raise RuntimeError(f"Replanning stopped before moving the arm or obstacle: {res.reason}")

        # Verify snapshot consistency and exact C^2 continuity at the scheduled switch point.
        new_traj: Trajectory = res.trajectory
        q_exp, dq_exp, ddq_exp = payload["expected_state"]
        q_new, dq_new, ddq_new = new_traj.sample(0.0)
        self.max_switch_pos_jump = max(self.max_switch_pos_jump, float(np.max(np.abs(q_new - q_exp))))
        self.max_switch_vel_jump = max(self.max_switch_vel_jump, float(np.max(np.abs(dq_new - dq_exp))))
        self.max_switch_acc_jump = max(self.max_switch_acc_jump, float(np.max(np.abs(ddq_new - ddq_exp))))

        self.active_traj = new_traj
        self.last_witnesses = res.diagnostics.witnesses
        self.t_on_active = 0.0
        new_duration = float(self.active_traj.duration)
        next_window = min(DT_TICK, new_duration)
        if new_duration - next_window <= TIME_EPS:
            next_window = new_duration
        self.verified_until = next_window
        self.tick_remaining = next_window
        self._cache_active_plan_curve()

        strat = res.diagnostics.seed_strategy
        bucket = strat if strat in self.replan_counts else "global_fallback"
        self.replan_counts[bucket] += 1
        self.leg_replan_counts[bucket] += 1
        if bucket != "reused_prev":
            print(
                f"[leg {self.leg_index + 1}] replan ({bucket}) in {elapsed_ms:.1f} ms | "
                f"remaining={self.active_traj.duration:.2f} s"
            )

        # Pipeline the next 50 ms window immediately while the main thread plays [0, next_window].
        if next_window < new_duration - TIME_EPS:
            self._submit_replan_job(
                leg_index=self.leg_index,
                traj=self.active_traj,
                t_switch=next_window,
                t_leg_switch=self.t_leg + next_window,
            )
        return True

    def _run_next_leg_worker(self, start_q: np.ndarray, goal_q: np.ndarray, obs_pos: np.ndarray) -> dict:
        if self.shutdown_event.is_set():
            return {"cancelled": True}
        self.world.update_obstacle_pose(self.obs_shape, obs_pos)
        res = self.planner.plan(MotionPlanRequest(start=start_q, goal=goal_q, config=self.cfg))
        return {"cancelled": False, "res": res, "start_q": start_q}

    def _submit_next_leg_job(self):
        assert self.executor is not None
        start_q, _, _ = self.active_traj.sample(self.t_on_active)
        goal_q = self.q_endpoints[self.leg_index % 2]
        next_standby = self._leg_standby_center(self.leg_index + 1)
        self._pending_next_leg = self.executor.submit(
            self._run_next_leg_worker, start_q.copy(), goal_q.copy(), next_standby.copy()
        )

    def _start_next_leg(self, *, wait: bool = True) -> bool:
        if self._pending_next_leg is None:
            self._submit_next_leg_job()
        assert self._pending_next_leg is not None
        if not wait and not self._pending_next_leg.done():
            return False
        payload = self._pending_next_leg.result()
        self._pending_next_leg = None
        if payload.get("cancelled"):
            return False
        res = payload["res"]
        if not res.success or res.trajectory is None:
            raise RuntimeError(f"Return plan failed: {res.reason}")
        self._begin_leg(self.leg_index + 1, res, payload["start_q"])
        return True

    def _process(self, delta):
        if self.shutdown_event.is_set():
            return
        if not self.ready:
            if not self.init_event.is_set():
                return
            self._finish_init()
            if not self.ready:
                return

        dt = min(float(delta), DT_TICK)
        if self.holding:
            self.hold_elapsed += dt
            end_pos = self._hold_obstacle_center(self.leg_index + 1, self.hold_elapsed)
            if float(np.linalg.norm(end_pos - self.obs_pos)) > 1e-9:
                margin = self._set_obstacle_sweep(self.obs_pos, end_pos, target_world=self.observer_world)
                q, _, _ = self.active_traj.sample(self.t_on_active)
                distances = self.observer_world.collision_distances(q, verify_original=True)
                if np.any(distances[self.obstacle_pairs] < margin):
                    raise RuntimeError("Obstacle retraction would intersect the resting arm's clearance margin.")
                self.obs_pos = end_pos
                self.obstacle_node.position = self.obs_pos.tolist()
            if self.hold_elapsed >= HOLD_DURATION:
                if self._pending_next_leg is None:
                    self._submit_next_leg_job()
                self._start_next_leg(wait=False)
            return

        dt_frame = dt
        stalled_for_replan = False
        duration = float(self.active_traj.duration)
        while dt > 0.0 and self.t_on_active < duration - TIME_EPS:
            if self.tick_remaining <= TIME_EPS or self.t_on_active >= self.verified_until - TIME_EPS:
                if not self._try_commit_pending_replan(wait=False):
                    # Background replan missed the 50 ms window: hold safely at the end of the verified interval.
                    stalled_for_replan = True
                    self.late_replan_frames += 1
                    self.leg_late_frames += 1
                    break
                duration = float(self.active_traj.duration)
                if self.t_on_active >= duration - TIME_EPS:
                    break
            remaining_in_window = max(0.0, self.verified_until - self.t_on_active)
            remaining_to_end = max(0.0, duration - self.t_on_active)
            step = min(dt, remaining_in_window, remaining_to_end)
            self.t_on_active += step
            self.t_leg += step
            if self.verified_until - self.t_on_active <= TIME_EPS:
                self.t_on_active = self.verified_until
            if duration - self.t_on_active <= TIME_EPS:
                self.t_on_active = duration
            self.tick_remaining = max(0.0, self.verified_until - self.t_on_active)
            dt -= step

        if not stalled_for_replan and duration - self.t_on_active <= TIME_EPS:
            self.t_on_active = duration
            self.tick_remaining = 0.0

        self.obs_pos = self._leg_obstacle_center(self.leg_index, self.t_leg)
        q_cur, _, _ = self.active_traj.sample(self.t_on_active)
        t_orig = float(np.clip(self.t_leg, 0.0, self.orig_traj.duration))
        q_orig, _, _ = self.orig_traj.sample(t_orig)

        reached = (not stalled_for_replan) and (self.t_on_active >= duration - TIME_EPS)
        self._apply_robot_ghost_and_obstacle(
            q_cur,
            q_orig,
            self.obs_pos,
            dt=0.0 if stalled_for_replan else dt_frame,
            check_ghost_hit=True,
            hide_ghost=reached,
        )
        self._refresh_plan_curve()
        self._redraw_debug(show_live_plan=not reached)

        if reached:
            self.holding = True
            self.hold_start_pos = self.obs_pos.copy()
            self.hold_elapsed = 0.0
            self._pending_replan = None
            orig_summary = (
                "collided"
                if self.ghost_hit_triggered
                else f"min_clear={self.min_orig_clearance_m * 1000.0:.1f} mm"
            )
            print(
                f"[leg {self.leg_index + 1}] reached target | "
                f"reused={self.leg_replan_counts['reused_prev']}, "
                f"warm_start={self.leg_replan_counts['warm_start']}, "
                f"global_fallback={self.leg_replan_counts['global_fallback']}, "
                f"late_frames={self.leg_late_frames} | "
                f"max_path_dev={self.max_ee_deviation_m * 100.0:.1f} cm, "
                f"min_live_clear={self.min_live_clearance_m * 1000.0:.1f} mm, "
                f"max_acc_jump={self.max_switch_acc_jump:.2e}, "
                f"orig_plan={orig_summary}"
            )

    def _exit_tree(self):
        self.shutdown_event.set()
        if getattr(self, "executor", None) is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
            self.executor = None
        render.clear_debug_arrows()
