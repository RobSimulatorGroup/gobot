"""Closed-loop 20 Hz reactive replanning visualizer for editor Play mode.

Drives a moving box obstacle across the Panda workspace corridor while running
`MotionPlanner.replan(...)` at 20 Hz with continuous C^1 boundary handoff
(`q(0) = q_now`, `dq(0) = dq_now`) and strict CCD validation.
"""

from __future__ import annotations

import threading
from dataclasses import replace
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
HOLD_DURATION = 0.65


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _fk_poses_xyzw(world: PlanningWorld, q: np.ndarray, link_ids: list[int]) -> np.ndarray:
    pos, rot = world.forward_kinematics(q[None, :])
    pos_sel = pos[0, link_ids, :]
    rot_sel = rot[0, link_ids, :, :]
    quat = Rotation.from_matrix(rot_sel).as_quat()
    return np.concatenate((pos_sel, quat), axis=-1).astype(np.float32)


class Script(gobot.NodeScript):
    def _ready(self):
        self.ready = False
        self.init_error: str | None = None
        self.init_event = threading.Event()
        self.init_data: dict | None = None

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
        self.obs_pos = self._leg_obstacle_center(0, 0.0)

        self.previous_backend = self.context.backend_type
        self.context.backend_type = gobot.PhysicsBackendType.Null

        def _worker():
            try:
                world = PlanningWorld.from_snapshot(
                    snapshot,
                    {ROBOT: "panda_link0"},
                    ignored_link_pairs=[((ROBOT, a), (ROBOT, b)) for a, b in IGNORED_MOUNTS],
                )
                world.update_obstacle_pose(self.obs_shape, self.obs_pos)
                planner = MotionPlanner(world, backend="coal")
                ik_s = planner.solve_ik(
                    [PoseConstraint(HAND, self.start_xyz, DOWN, position_tolerance=1e-4, rotation_tolerance=1e-2)],
                    seed=world.initial_positions,
                    margin=0.002,
                    world_margin=0.01,
                )
                ik_g = planner.solve_ik(
                    [PoseConstraint(HAND, self.goal_xyz, DOWN, position_tolerance=1e-4, rotation_tolerance=1e-2)],
                    seed=IK_SEED,
                    margin=0.002,
                    world_margin=0.01,
                )
                if not (ik_s.success and ik_g.success):
                    raise RuntimeError(f"Initial IK failed: start={ik_s.reason}, goal={ik_g.reason}")

                cfg = SolverConfig(
                    waypoints=14,
                    margin=0.002,
                    world_margin=0.01,
                    collision_substeps=6,
                    iterations=30,
                    stop_at_endpoints=True,
                    first_feasible=True,
                    use_global_seeding=True,
                    num_seeds=1,
                    rrt_timeout_s=0.03,
                    velocity_scale=0.65,
                    acceleration_scale=0.65,
                    jerk_scale=0.65,
                    spline_order=3,
                    strict_ccd=True,
                )
                init_res = planner.plan(
                    MotionPlanRequest(start=ik_s.positions, goal=ik_g.positions, config=cfg)
                )
                if not init_res.success or init_res.trajectory is None:
                    raise RuntimeError(f"Initial plan failed: {init_res.reason}")

                self.init_data = {
                    "world": world,
                    "planner": planner,
                    "q_start": ik_s.positions.copy(),
                    "q_goal": ik_g.positions.copy(),
                    "cfg": cfg,
                    "init_res": init_res,
                }
            except Exception as exc:
                self.init_error = str(exc)
            finally:
                self.init_event.set()

        self.worker = threading.Thread(target=_worker, daemon=True)
        self.worker.start()
        print("Reactive Replanning: solving initial IK and trajectory in background...")

    def _leg_obstacle_center(self, leg_index: int, t_leg: float) -> np.ndarray:
        """Sweep the obstacle smoothly from the side into the center of the corridor."""
        side_sign = 1.0 if (leg_index % 2 == 0) else -1.0
        smooth = _smoothstep(t_leg / 0.40)
        offset_x = 0.28 * (1.0 - smooth)
        offset_y = side_sign * 0.24 * (1.0 - smooth)
        return np.array([self.mid_xy[0] + offset_x, self.mid_xy[1] + offset_y, self.obs_z], dtype=np.float64)

    def _hold_obstacle_center(self, next_leg_index: int, hold_fraction: float) -> np.ndarray:
        """Smoothly retract the obstacle from the center to the next leg's entry side."""
        target = self._leg_obstacle_center(next_leg_index, 0.0)
        return self.hold_start_pos + _smoothstep(hold_fraction) * (target - self.hold_start_pos)

    def _set_obstacle_sweep(self, start_pos: np.ndarray, end_pos: np.ndarray) -> float:
        # Each sweep is a straight translation. Every rendered box is within half
        # the travel distance of the midpoint box throughout this control interval.
        self.world.update_obstacle_pose(self.obs_shape, (start_pos + end_pos) * 0.5)
        return self.cfg.world_margin + 0.5 * float(np.linalg.norm(end_pos - start_pos))

    def _finish_init(self):
        if self.init_error is not None:
            raise RuntimeError(self.init_error)
        data = self.init_data
        assert data is not None
        self.world: PlanningWorld = data["world"]
        self.planner: MotionPlanner = data["planner"]
        self.q_endpoints = (data["q_start"], data["q_goal"])
        self.cfg: SolverConfig = data["cfg"]
        self.obstacle_pairs = [i for i, pair in enumerate(self.world.collision_pairs) if self.obs_shape in pair]

        self.links = [self.links_by_name[name] for name in LINK_NAMES]
        self.link_ids = [self.world.links[(ROBOT, name)] for name in LINK_NAMES]

        self.leg_index = 0
        self.active_traj: Trajectory = data["init_res"].trajectory
        self.t_on_active = 0.0
        self.t_leg = 0.0
        self.tick_remaining = 0.0
        self.holding = False
        self.hold_elapsed = 0.0
        self.replan_counts = {"reused_prev": 0, "warm_start": 0, "global_fallback": 0}
        self.last_witnesses: np.ndarray | None = data["init_res"].diagnostics.witnesses
        self.ee_trail: list[np.ndarray] = []
        self.plan_ee_pts: np.ndarray = np.zeros((0, 3), dtype=np.float64)

        self._apply_robot_and_obstacle(self.q_endpoints[0], self.obs_pos)
        self._refresh_plan_curve()
        self._redraw_debug()
        self.ready = True
        print(
            f"Reactive Replanning ready (20 Hz Coal C^1, strict CCD): "
            f"initial duration={self.active_traj.duration:.2f} s. "
            "Cyan = live replanned path, Yellow = executed EE trail, Red = collision witnesses."
        )

    def _apply_robot_and_obstacle(self, q: np.ndarray, obs_pos: np.ndarray):
        poses = _fk_poses_xyzw(self.world, q, self.link_ids)
        self.context.apply_link_poses(self.links, poses)
        self.obstacle_node.position = obs_pos.tolist()
        ee_pos = poses[-1, :3].astype(np.float64)
        if not self.ee_trail or float(np.linalg.norm(ee_pos - self.ee_trail[-1])) >= 0.008:
            self.ee_trail.append(ee_pos)
            if len(self.ee_trail) > 160:
                self.ee_trail = self.ee_trail[-160:]

    def _refresh_plan_curve(self):
        traj = self.active_traj
        t0 = float(np.clip(self.t_on_active, 0.0, traj.duration))
        t1 = float(traj.duration)
        if t1 - t0 <= 1e-4:
            q_end, _, _ = traj.sample(t1)
            pts, _ = self.world.link_pose(q_end[None, :], HAND)
            self.plan_ee_pts = pts
            return
        ts = np.linspace(t0, t1, 48)
        qs, _, _ = traj.sample(ts)
        pts, _ = self.world.link_pose(qs, HAND)
        self.plan_ee_pts = pts

    def _redraw_debug(self):
        arrows = []
        plan_color = (0.10, 0.95, 0.90, 1.0)
        trail_color = (1.0, 0.78, 0.25, 0.90)
        witness_color = (1.0, 0.25, 0.15, 1.0)

        if len(self.plan_ee_pts) >= 2:
            for a, b in zip(self.plan_ee_pts[:-1], self.plan_ee_pts[1:]):
                if np.any(a != b):
                    arrows.append(render.DebugArrow(a.tolist(), (b - a).tolist(), color=plan_color, show_head=False))

        if len(self.ee_trail) >= 2:
            for a, b in zip(self.ee_trail[:-1], self.ee_trail[1:]):
                if np.any(a != b):
                    arrows.append(render.DebugArrow(a.tolist(), (b - a).tolist(), color=trail_color, show_head=False))

        if self.last_witnesses is not None:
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

    def _step_replan_tick(self):
        start_pos = self._leg_obstacle_center(self.leg_index, self.t_leg)
        end_pos = self._leg_obstacle_center(self.leg_index, self.t_leg + DT_TICK)
        cfg = replace(self.cfg, world_margin=self._set_obstacle_sweep(start_pos, end_pos))
        goal_q = self.q_endpoints[1] if (self.leg_index % 2 == 0) else self.q_endpoints[0]
        t_now = float(np.clip(self.t_on_active, 0.0, self.active_traj.duration))
        q_now, dq_now, _ = self.active_traj.sample(t_now)

        t0 = perf_counter()
        res = self.planner.replan(
            q_now,
            dq_now,
            prev_traj=self.active_traj,
            goal=goal_q,
            t_on_prev=t_now,
            reuse_if_valid=True,
            time_budget_s=0.85 * DT_TICK,
            config=cfg,
        )
        elapsed_ms = (perf_counter() - t0) * 1000.0

        if not (res.success and res.trajectory is not None):
            # Fallback with a slightly wider budget if an aggressive obstacle step missed the 42.5 ms budget.
            res = self.planner.replan(
                q_now,
                dq_now,
                prev_traj=self.active_traj,
                goal=goal_q,
                t_on_prev=t_now,
                reuse_if_valid=False,
                time_budget_s=0.12,
                config=cfg,
            )
            elapsed_ms = (perf_counter() - t0) * 1000.0

        if not res.success or res.trajectory is None:
            raise RuntimeError(f"Replanning stopped before moving the arm or obstacle: {res.reason}")
        self.active_traj = res.trajectory
        self.last_witnesses = res.diagnostics.witnesses
        self.t_on_active = 0.0
        self.tick_remaining = DT_TICK
        strat = res.diagnostics.seed_strategy
        bucket = strat if strat in self.replan_counts else "global_fallback"
        self.replan_counts[bucket] += 1
        if bucket != "reused_prev":
            print(
                f"[leg {self.leg_index + 1}] replan ({bucket}) in {elapsed_ms:.1f} ms | "
                f"remaining={self.active_traj.duration:.2f} s"
            )

    def _start_next_leg(self):
        start_q, _, _ = self.active_traj.sample(self.t_on_active)
        goal_q = self.q_endpoints[self.leg_index % 2]
        self.world.update_obstacle_pose(self.obs_shape, self.obs_pos)
        res = self.planner.plan(MotionPlanRequest(start=start_q, goal=goal_q, config=self.cfg))
        if not res.success or res.trajectory is None:
            raise RuntimeError(f"Return plan failed: {res.reason}")
        self.leg_index += 1
        self.active_traj = res.trajectory
        self.last_witnesses = res.diagnostics.witnesses
        self.t_on_active = 0.0
        self.t_leg = 0.0
        self.tick_remaining = 0.0
        self.holding = False
        self.hold_elapsed = 0.0
        self.ee_trail.clear()
        self._refresh_plan_curve()
        self._redraw_debug()

    def _process(self, delta):
        if not self.ready:
            if not self.init_event.is_set():
                return
            self._finish_init()

        dt = min(float(delta), DT_TICK)
        if self.holding:
            self.hold_elapsed += dt
            u = min(1.0, self.hold_elapsed / HOLD_DURATION)
            end_pos = self._hold_obstacle_center(self.leg_index + 1, u)
            margin = self._set_obstacle_sweep(self.obs_pos, end_pos)
            q, _, _ = self.active_traj.sample(self.t_on_active)
            distances = self.world.collision_distances(q, verify_original=True)
            if np.any(distances[self.obstacle_pairs] < margin):
                raise RuntimeError("Obstacle retraction would intersect the resting arm's clearance margin.")
            self.obs_pos = end_pos
            self.obstacle_node.position = self.obs_pos.tolist()
            if self.hold_elapsed >= HOLD_DURATION:
                self._start_next_leg()
            return

        while dt > 0 and self.t_on_active < self.active_traj.duration:
            if self.tick_remaining == 0:
                self._step_replan_tick()
            step = min(dt, self.tick_remaining, self.active_traj.duration - self.t_on_active)
            self.t_on_active += step
            self.t_leg += step
            self.tick_remaining -= step
            dt -= step
        self.obs_pos = self._leg_obstacle_center(self.leg_index, self.t_leg)
        q_cur, _, _ = self.active_traj.sample(self.t_on_active)
        self._apply_robot_and_obstacle(q_cur, self.obs_pos)
        self._refresh_plan_curve()
        self._redraw_debug()

        if self.t_on_active >= self.active_traj.duration:
            self.holding = True
            self.hold_start_pos = self.obs_pos.copy()
            self.hold_elapsed = 0.0
            print(
                f"[leg {self.leg_index + 1}] reached target | "
                f"reused={self.replan_counts['reused_prev']}, "
                f"warm_start={self.replan_counts['warm_start']}, "
                f"global_fallback={self.replan_counts['global_fallback']}"
            )

    def _exit_tree(self):
        render.clear_debug_arrows()
        if hasattr(self, "previous_backend"):
            self.context.backend_type = self.previous_backend
