"""Comprehensive tests for Gobot's unified C++-backed motion planning architecture."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import gobot
from gobot.planning import (
    CartesianPlanConfig,
    CartesianWaypoint,
    MotionPlanner,
    MotionPlanRequest,
    MuJoCoWarpBackend,
    PathConstraint,
    PlanningWorld,
    PoseConstraint,
    SolverConfig,
    Trajectory,
    retime_trajectory,
)

@pytest.fixture
def simple_snapshot(tmp_path):
    source = tmp_path / "planning.xml"
    source.write_text("""
    <mujoco model="planning">
      <compiler angle="radian"/>
      <worldbody>
        <geom name="obstacle" type="box" pos="0 -0.06 0.5" size="0.16 0.15 0.15"/>
        <geom name="ground" type="plane" size="2 2 0.05"/>
        <body name="base" pos="0 0 0.5">
          <body name="left_x">
            <inertial pos="0 0 0" mass="0.1" diaginertia="0.01 0.01 0.01"/>
            <joint name="x" type="slide" axis="1 0 0" range="-1 1"/>
            <body name="left_tip">
              <joint name="y" type="slide" axis="0 1 0" range="-1 1"/>
              <geom type="sphere" size="0.045"/>
            </body>
          </body>
          <body name="right_arm" pos="0 0.7 0">
            <inertial pos="0 0 0" mass="0.1" diaginertia="0.01 0.01 0.01"/>
            <joint name="hinge" axis="0 0 1"/>
            <body name="right_tip" pos="0.25 0 0">
              <geom type="capsule" size="0.035 0.04"/>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """)
    gobot.set_project_path(str(tmp_path))
    gobot.import_mjcf_scene(str(source), "res://planning.jscn", name="planning")
    ctx = gobot.app.context()
    ctx.set_project_path(str(tmp_path))
    ctx.load_scene("res://planning.jscn")
    snap = ctx.compile_physics_scene_snapshot()
    for robot in snap["robots"]:
        for joint in robot["joints"]:
            if joint["name"] == "x":
                joint["velocity_limit"] = 2.0
            joint.setdefault("acceleration_limit", 10.0)
    yield snap
    ctx.clear_scene()


@pytest.fixture
def panda_snapshot():
    project = Path(__file__).resolve().parents[2] / "examples" / "panda_trajopt"
    ctx = gobot.app.context()
    prev = ctx.project_path
    try:
        ctx.set_project_path(str(project))
        ctx.load_scene("res://world.jscn")
        snap = ctx.compile_physics_scene_snapshot()
        for robot in snap["robots"]:
            for joint in robot["joints"]:
                joint.setdefault("acceleration_limit", 10.0)
        root = ctx.root
        markers = (root.find("Start").position, root.find("Goal").position, root.find("Inspection").position)
    finally:
        ctx.clear_scene()
        if prev:
            ctx.set_project_path(prev)
    return snap, markers


def test_mutable_world_dynamic_obstacles_attach_detach_and_acm(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    q_clear = np.array([-0.6, 0.35, 0.0])
    assert world.collision_distances(q_clear).min() > 0.05

    # 1. Add dynamic obstacle right on top of left_tip -> collision detected.
    tip_pos, _ = world.link_pose(q_clear, ("planning", "left_tip"))
    world.add_box("dyn_box", (0.2, 0.2, 0.2), tip_pos)
    assert world.collision_distances(q_clear).min() < 0.0

    # 2. O(1) obstacle pose update moves it away -> collision clears.
    v_before = world.topology_version
    world.update_obstacle_pose("dyn_box", tip_pos + np.array([0.0, 0.5, 0.0]))
    assert world.topology_version == v_before  # No topology/pair rebuild!
    assert world.collision_distances(q_clear).min() > 0.05

    # 3. Attach obstacle to left_tip -> moves with link, collides with static obstacle when swept.
    world.attach_object("dyn_box", ("planning", "left_tip"), local_position=(0.0, -0.15, 0.0))
    # Moving left_tip near y=0.2 causes attached box (at y=0.05) to collide with static obstacle.
    q_hit = np.array([0.0, 0.20, 0.0])
    assert world.collision_distances(q_hit).min() < 0.0

    # 4. Detach at q_clear returns box to world at its current world pose.
    world.detach_object("dyn_box", q_clear)
    world.remove_obstacle("dyn_box")
    assert world.collision_distances(q_clear).min() > 0.05

    # 5. Mutable ACM toggles collision between left_tip and right_tip.
    q_self = np.array([0.25, 0.7, 0.0])
    assert world.collision_distances(q_self).min() < 0.0
    world.set_collision_enabled(("planning", "left_tip"), ("planning", "right_tip"), False)
    assert world.collision_distances(q_self).min() > 0.02
    world.set_collision_enabled(("planning", "left_tip"), ("planning", "right_tip"), True)
    assert world.collision_distances(q_self).min() < 0.0

    # 6. Mutable robot base pose shifts link world position.
    p0, _ = world.link_pose(q_clear, ("planning", "left_tip"))
    world.set_robot_base_pose("planning", (0.5, 0.0, 0.5))
    p1, _ = world.link_pose(q_clear, ("planning", "left_tip"))
    np.testing.assert_allclose(p1 - p0, [0.5, 0.0, 0.0], atol=1e-10)
    assert planner.world is world


def test_planning_group_locks_inactive_joints(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    world.define_group("left_only", [("planning", "x"), ("planning", "y")])
    planner = MotionPlanner(world, backend="coal")

    start = np.array([-0.7, 0.0, 0.42])
    goal = np.array([0.7, 0.0, 0.42])
    res = planner.plan(MotionPlanRequest(
        start=start, goal=goal, group="left_only",
        config=SolverConfig(waypoints=10, margin=0.02, world_margin=0.02),
    ))
    assert res.success, res.reason
    # Inactive hinge joint stays strictly locked at 0.42 across the entire trajectory.
    np.testing.assert_allclose(res.positions[:, 2], 0.42, atol=1e-12)
    ok, reason = world.validate_trajectory(res.positions, margin=0.02, world_margin=0.02)
    assert ok, reason


def test_cpp_ik_free_rotation_axis_and_goal_set(panda_snapshot):
    snap, (start_xyz, goal_xyz, _) = panda_snapshot
    mounts = (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    world = PlanningWorld.from_snapshot(
        snap, {"panda": "panda_link0"},
        ignored_link_pairs=[(("panda", a), ("panda", b)) for a, b in mounts],
    )
    planner = MotionPlanner(world, backend="coal")
    hand = ("panda", "panda_hand")
    down = np.diag([-1.0, 1.0, -1.0])
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3])

    # Free Z rotation axis (suction cup / cylindrical grasp): align local Z with world -Z at any yaw.
    free_z = PoseConstraint(hand, start_xyz, down, position_tolerance=1e-4, rotation_tolerance=(1e-3, 1e-3, math.inf))
    ik = planner.solve_ik([free_z], seed=seed, margin=0.002, world_margin=0.025)
    assert ik.success, ik.reason
    pos, rot = world.link_pose(ik.positions, hand)
    np.testing.assert_allclose(pos, start_xyz, atol=1e-4)
    # Local Z-axis must align with world -Z (dot >= cos(1e-3)).
    assert float(np.dot(rot[:, 2], down[:, 2])) >= math.cos(1e-3) - 1e-6

    # GoalSet planning: unreachable candidate + two valid candidates -> picks feasible one.
    unreachable = [PoseConstraint(hand, [5.0, 5.0, 5.0], down)]
    valid_a = [PoseConstraint(hand, goal_xyz, down)]
    valid_b = [PoseConstraint(hand, goal_xyz + np.array([0.0, -0.05, 0.04]), down)]
    res = planner.plan(MotionPlanRequest(
        start=ik.positions,
        goal=[unreachable, valid_a, valid_b],
        config=SolverConfig(waypoints=12, margin=0.002, world_margin=0.02, first_feasible=True),
    ))
    assert res.success, res.reason
    assert res.goal_index in (1, 2)
    assert res.diagnostics.total_ms > 0
    assert res.trajectory.duration > 0


def test_full_trajectory_path_constraint(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    tip = ("planning", "left_tip")

    start = np.array([-0.7, 0.35, 0.0])
    goal = np.array([0.7, 0.35, 0.0])
    # Constrain y == 0.42 across all interior waypoints while leaving x and z free!
    corridor = PathConstraint(
        PoseConstraint(tip, position=(0.0, 0.42, 0.5), position_tolerance=(math.inf, 1e-4, math.inf)),
    )
    res = planner.plan(MotionPlanRequest(
        start=start, goal=goal, path_constraints=[corridor],
        config=SolverConfig(waypoints=9, margin=0.02, world_margin=0.02, first_feasible=True),
    ))
    assert res.success, res.reason
    pts, _ = world.link_pose(res.positions[1:-1], tip)
    np.testing.assert_allclose(pts[:, 1], 0.42, atol=1e-4)


def test_birrt_global_seeding_and_batch_racing(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    # Build a U-shaped trap around the straight-line seed so pure local SQP would get blocked.
    world.add_box("trap_front", (0.08, 0.50, 0.30), (0.0, 0.0, 0.5))
    world.add_box("trap_top", (0.50, 0.08, 0.30), (0.0, 0.25, 0.5))
    planner = MotionPlanner(world, backend="coal")

    start = np.array([-0.5, 0.0, 0.0])
    goal = np.array([0.5, 0.0, 0.0])
    # Multi-seed racing with C++ BiRRT global seeding escapes the trap around y < -0.25.
    res = planner.plan(MotionPlanRequest(
        start=start, goal=goal,
        config=SolverConfig(
            waypoints=12, margin=0.01, world_margin=0.01,
            use_global_seeding=True, num_seeds=4, first_feasible=True, rrt_timeout_s=0.5,
        ),
    ))
    assert res.success, res.reason
    ok, reason = world.validate_trajectory(res.positions, margin=0.01, world_margin=0.01)
    assert ok, reason


def test_retime_trajectory_respects_velocity_and_acceleration_limits():
    # Minimal single-segment exact bound test: q=[0, 1], vmax=1, amax=1.
    simple = retime_trajectory(np.array([[0.0], [1.0]]), np.array([1.0]), np.array([1.0]), stop_at_endpoints=True)
    ts_simple = np.linspace(0.0, simple.duration, 1001)
    ps, vs, as_ = simple.sample(ts_simple)
    assert np.max(np.abs(vs)) <= 1.0 + 1e-6
    assert np.max(np.abs(as_)) <= 1.0 + 1e-6
    np.testing.assert_allclose(ps[0], [0.0], atol=1e-12)
    np.testing.assert_allclose(ps[-1], [1.0], atol=1e-12)

    # Multi-waypoint path with sharp corner.
    q = np.linspace([0.0, -1.0, 0.5], [1.5, 0.8, -0.5], 12)
    q[4:8, 1] += 0.35
    vmax = np.array([1.2, 1.5, 1.0])
    amax = np.array([3.0, 4.0, 2.5])
    traj = retime_trajectory(q, vmax, amax, stop_at_endpoints=True)
    assert traj.duration > 0.0
    np.testing.assert_allclose(traj.velocities[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(traj.velocities[-1], 0.0, atol=1e-12)
    assert (np.abs(traj.velocities) <= vmax * (1.0 + 1e-6)).all()
    # Continuous Hermite sampling strictly satisfies velocity and acceleration limits everywhere.
    p_mid, v_mid, a_mid = traj.sample(np.linspace(0.0, traj.duration, 2001))
    assert p_mid.shape == (2001, 3) and v_mid.shape == (2001, 3) and a_mid.shape == (2001, 3)
    assert np.isfinite(p_mid).all() and np.isfinite(v_mid).all() and np.isfinite(a_mid).all()
    assert (np.abs(v_mid) <= vmax * (1.0 + 1e-5)).all(), np.max(np.abs(v_mid) / vmax)
    assert (np.abs(a_mid) <= amax * (1.0 + 1e-5)).all(), np.max(np.abs(a_mid) / amax)
    np.testing.assert_allclose(p_mid[0], q[0], atol=1e-10)
    np.testing.assert_allclose(p_mid[-1], q[-1], atol=1e-10)


def test_touch_links_does_not_disable_robot_self_collision_and_restores_on_detach(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    # Configuration where left_tip (sphere r=0.045) and right_tip (capsule r=0.035) penetrate deeply (~80 mm).
    q_penetrate = np.array([0.25, 0.70, 0.0])
    d_before = float(world.collision_distances(q_penetrate).min())
    assert d_before < -0.05

    # Attach an object to left_tip with touch_links=[right_tip]:
    # Only the attached object <-> right_tip pair may be ignored, NOT left_tip <-> right_tip!
    tip_pos, _ = world.link_pose(q_penetrate, ("planning", "left_tip"))
    world.add_box("held_part", (0.04, 0.04, 0.04), tip_pos)
    world.attach_object("held_part", ("planning", "left_tip"), touch_links=[("planning", "right_tip")])

    # Attached object itself should have no pair with left_tip or right_tip.
    pair_names = world.collision_pairs
    assert not any("held_part" in a and ("left_tip" in b or "right_tip" in b) for a, b in pair_names)
    assert not any("held_part" in b and ("left_tip" in a or "right_tip" in a) for a, b in pair_names)
    # Robot self-collision between left_tip and right_tip must still be detected!
    d_attached = float(world.collision_distances(q_penetrate).min())
    assert d_attached < -0.05
    ok_attached, _ = world.validate_trajectory(np.stack((q_penetrate, q_penetrate)), margin=0.005, world_margin=0.005)
    assert not ok_attached

    # Detach and remove: self-collision detection remains intact.
    world.detach_object("held_part", q_penetrate)
    world.remove_obstacle("held_part")
    d_after = float(world.collision_distances(q_penetrate).min())
    assert d_after < -0.05
    ok_after, _ = world.validate_trajectory(np.stack((q_penetrate, q_penetrate)), margin=0.005, world_margin=0.005)
    assert not ok_after


def test_hermite_curve_clearance_and_corner_overshoot_guard(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    # Plan around the central box with a tight corridor; verify the ACTUAL continuous Hermite curve.
    cfg = SolverConfig(
        waypoints=10, dt=None, retime=True, margin=0.01, world_margin=0.02,
        collision_substeps=8, stop_at_endpoints=True, first_feasible=True,
    )
    res = planner.plan(MotionPlanRequest(
        start=np.array([-0.55, 0.0, 0.0]),
        goal=np.array([0.55, 0.0, 0.0]),
        config=cfg,
    ))
    assert res.success, res.reason
    ok, reason = world.validate_trajectory(
        res.trajectory, margin=0.01, world_margin=0.02, collision_substeps=16, check_acceleration=True,
    )
    assert ok, reason
    ts = np.linspace(0.0, res.trajectory.duration, 401)
    q_s, v_s, a_s = res.trajectory.sample(ts)
    margins = world.pair_margins(0.01, 0.02)
    dists = world.collision_distances(q_s)
    assert (dists >= margins[None, :] - 1e-4).all(), float((dists - margins[None, :]).min())
    assert (np.abs(v_s) <= world.velocity_limits * (1.0 + 1e-5)).all()
    assert (np.abs(a_s) <= world.acceleration_limits * (1.0 + 1e-5)).all()


def test_fixed_dt_rejects_infeasible_velocity_or_acceleration_bounds(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    # Reproduces dt=0.4 on a 0.8 m slide with vmax=2.0, amax=10.0, stop_at_endpoints=True:
    # polyline average speed is 2.0 (passes polyline check), but cubic Hermite reaches v=3.0, a=30.0.
    start = np.array([-0.4, 0.35, 0.0])
    goal = np.array([0.4, 0.35, 0.0])
    infeasible = planner.plan(MotionPlanRequest(
        start=start, goal=goal,
        config=SolverConfig(
            waypoints=4, dt=0.4, stop_at_endpoints=True,
            margin=0.01, world_margin=0.01, use_global_seeding=False,
        ),
    ))
    assert not infeasible.success
    assert infeasible.reason is not None and ("velocity" in infeasible.reason or "acceleration" in infeasible.reason)

    # With sufficient fixed dt (or open endpoints with smooth travel), the Hermite curve passes all limits.
    feasible = planner.plan(MotionPlanRequest(
        start=start, goal=goal,
        config=SolverConfig(
            waypoints=4, dt=0.8, stop_at_endpoints=True,
            margin=0.01, world_margin=0.01, use_global_seeding=False,
        ),
    ))
    assert feasible.success, feasible.reason
    ok, reason = world.validate_trajectory(feasible.trajectory, margin=0.01, world_margin=0.01, check_acceleration=True)
    assert ok, reason
    ts = np.linspace(0.0, feasible.trajectory.duration, 401)
    _, vf, af = feasible.trajectory.sample(ts)
    assert (np.abs(vf) <= world.velocity_limits * (1.0 + 1e-5)).all()
    assert (np.abs(af) <= world.acceleration_limits * (1.0 + 1e-5)).all()


def test_analytic_collision_and_pose_jacobians_match_finite_differences(panda_snapshot):
    snap, (start_xyz, _, _) = panda_snapshot
    mounts = (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    world = PlanningWorld.from_snapshot(
        snap, {"panda": "panda_link0"},
        ignored_link_pairs=[(("panda", a), ("panda", b)) for a, b in mounts],
    )
    q = np.array([0.1, -0.45, 0.15, -1.85, 0.1, 1.45, -1.9], dtype=np.float64)
    eps = 1e-6

    # 1. Check C++ analytic collision residual gradients vs. central finite differences.
    margins = world.pair_margins(0.002, 0.025)
    rows, pids, _, grads, _, _, _ = world._native.eval_collision_rows(
        q[None, :], margins, margins, 0.08, True, 1, False,
    )
    assert len(rows) > 0
    for k in range(min(len(rows), 8)):
        pid = int(pids[k])
        g_ana = grads[k]  # gradient of residual = margin - distance
        g_fd = np.zeros_like(q)
        for j in range(world.num_joints):
            dq = np.zeros_like(q)
            dq[j] = eps
            dp = float(world.collision_distances(q + dq)[pid])
            dm = float(world.collision_distances(q - dq)[pid])
            g_fd[j] = -(dp - dm) / (2.0 * eps)
        np.testing.assert_allclose(g_ana, g_fd, atol=2e-3, rtol=2e-2)

    # 2. Check C++ analytic pose constraint Jacobians (full 6D and free-Z) vs. central finite differences.
    hand = ("panda", "panda_hand")
    down = np.diag([-1.0, 1.0, -1.0])
    specs = [
        world.compile_pose_constraint(PoseConstraint(hand, start_xyz, down)),
        world.compile_pose_constraint(PoseConstraint(hand, start_xyz, down, rotation_tolerance=(1e-3, 1e-3, math.inf))),
    ]
    _, J_ana, _ = world._native.eval_pose_constraints(q, specs, True)
    J_fd = np.zeros_like(J_ana)
    for j in range(world.num_joints):
        dq = np.zeros_like(q)
        dq[j] = eps
        rp, _, _ = world._native.eval_pose_constraints(q + dq, specs, False)
        rm, _, _ = world._native.eval_pose_constraints(q - dq, specs, False)
        J_fd[:, j] = (rp - rm) / (2.0 * eps)
    np.testing.assert_allclose(J_ana, J_fd, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("backend", ["coal", "mujoco_warp"])
def test_batch_planning_and_backend_parity_with_dynamic_mutation(simple_snapshot, backend):
    if backend == "mujoco_warp":
        pytest.importorskip("mujoco_warp")
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend=backend)
    tip = ("planning", "left_tip")
    cfg = SolverConfig(waypoints=8, dt=0.45, margin=0.01, world_margin=0.015,
                       collision_substeps=4, iterations=20, first_feasible=True, use_global_seeding=False)
    requests = [
        MotionPlanRequest(np.array([-0.75, 0.35, 0.0]), np.array([0.75, 0.35, 0.0]),
                          waypoint_targets={2: np.array([-0.18, 0.49, 0.1])}, config=cfg),
        MotionPlanRequest(np.array([-0.65, 0.42, 0.0]), np.array([0.68, 0.42, 0.0]),
                          waypoint_targets={4: PoseConstraint(tip, [0.1, 0.4, 0.5])}, config=cfg),
        MotionPlanRequest(np.array([0.0, 0.0, 0.0]), np.array([0.7, 0.0, 0.0]), config=cfg),  # endpoint collision
    ]
    res = planner.plan_batch(requests)
    assert res.success.tolist() == [True, True, False], res.reasons
    assert "collision" in (res.reasons[2] or "")
    np.testing.assert_allclose(res.positions[0, 2], [-0.18, 0.49, 0.1], atol=1e-4)
    p4, _ = world.link_pose(res.positions[1, 4], tip)
    np.testing.assert_allclose(p4, [0.1, 0.4, 0.5], atol=1e-4)

    # A line through the sphere center has no lateral distance gradient. Allow a global detour.
    lane_y = 0.5
    crossing = MotionPlanRequest(np.array([-0.7, lane_y, 0.0]), np.array([0.7, lane_y, 0.0]),
                                 config=replace(cfg, use_global_seeding=True))
    before = planner.plan(crossing)
    assert before.success, before.reason

    world.add_sphere("extra_ball", 0.06, (0.0, lane_y, 0.5))
    clearance = dict(margin=cfg.margin, world_margin=cfg.world_margin, strict_ccd=True)
    ok, reason = world.validate_trajectory(before.trajectory, **clearance)
    assert not ok and "extra_ball" in (reason or ""), reason

    after = planner.plan(crossing)
    assert after.success, after.reason
    assert before.world_version < after.world_version == world.version
    ok, reason = world.validate_trajectory(after.trajectory, **clearance)
    assert ok, reason


def test_real_examples_panda_and_container_unloading():
    # 1. Panda workcell inspection task.
    panda_dir = Path(__file__).resolve().parents[2] / "examples" / "panda_trajopt"
    ctx = gobot.app.context()
    prev = ctx.project_path
    try:
        ctx.set_project_path(str(panda_dir))
        ctx.load_scene("res://world.jscn")
        snap = ctx.compile_physics_scene_snapshot()
        root = ctx.root
        args = (root.find("Start").position, root.find("Goal").position, root.find("Inspection").position)
    finally:
        ctx.clear_scene()
        if prev:
            ctx.set_project_path(prev)
    solve = runpy.run_path(str(panda_dir / "scripts" / "plan.py"))["solve"]
    out = solve(snap, *args)
    assert out["inspection_error"] < 1e-4
    assert out["inspection_angle"] < 1e-4
    assert out["world_clearance"] >= 0.02
    assert out["result"].trajectory.duration > 0.0
    ts_p = np.linspace(0.0, out["result"].trajectory.duration, 401)
    _, vp, ap = out["result"].trajectory.sample(ts_p)
    assert (np.abs(vp) <= out["world"].velocity_limits * 0.6 * (1.0 + 1e-5)).all()
    assert (np.abs(ap) <= out["world"].acceleration_limits * 0.5 * (1.0 + 1e-5)).all()

    # A caller can change the seed interior while the scene still sets both endpoints.
    original = out["result"]
    assert original.diagnostics.seed_strategy == "straight"
    seed = original.initial_positions.copy()
    seed[8, 0] += 0.01
    seed[:2] = seed[-2:] = 0.0
    seeded_out = solve(snap, *args, seed=seed)
    seeded = seeded_out["result"]
    assert seeded.diagnostics.seed_strategy == "user_seed"
    assert seeded_out["inspection_error"] < 1e-4
    assert seeded_out["inspection_angle"] < 1e-4
    np.testing.assert_allclose(seeded.initial_positions[2:-2], seed[2:-2])
    boundary = [0, 1, -2, -1]
    np.testing.assert_allclose(seeded.initial_positions[boundary], original.initial_positions[boundary])
    np.testing.assert_allclose(seeded.positions[[0, -1]], original.positions[[0, -1]])

    # Play script reports planning failure once and does not raise TypeError on later frames.
    import io, threading
    from contextlib import redirect_stdout
    play_script_cls = runpy.run_path(str(panda_dir / "scripts" / "play.py"))["Script"]
    script = play_script_cls.__new__(play_script_cls)
    script.plan_out = None
    script.plan_error = "pose tolerance at waypoint 8"
    script.plan_ready = threading.Event()
    script.plan_ready.set()
    script.plan_finished = False
    script.seed_frames = None
    buf = io.StringIO()
    with redirect_stdout(buf):
        script._process(0.016)
        script._process(0.016)
    assert buf.getvalue().strip() == "Panda TrajOpt failed: pose tolerance at waypoint 8"

    # 2. Container unloading FANUC M-10iA task.
    cont_dir = Path(__file__).resolve().parents[2] / "examples" / "container_unloading"
    try:
        ctx.set_project_path(str(cont_dir))
        ctx.load_scene("res://world.jscn")
        snap_c = ctx.compile_physics_scene_snapshot()
        targets = [(ctx.root.find(name).position, ctx.root.find(name).rotation_degrees) for name in ("Pick", "Drop")]
    finally:
        ctx.clear_scene()
        if prev:
            ctx.set_project_path(prev)
    out_c = runpy.run_path(str(cont_dir / "plan.py"))["solve"](snap_c, *targets)
    assert out_c["carton_clearance"][0] < -0.20
    assert out_c["carton_clearance"][1] >= 0.014 - 1e-6
    assert out_c["result"].trajectory.duration > 0.0
    assert len(out_c["handoff"]) == 2
    # Verify actual continuous Hermite playback curve passes convex, original mesh, velocity & acceleration limits.
    ok_c, reason_c = out_c["world"].validate_trajectory(
        out_c["result"].trajectory, margin=0.001, world_margin=0.014,
        collision_substeps=24, velocity_scale=0.65, acceleration_scale=0.6, check_acceleration=True,
    )
    assert ok_c, reason_c
    ts_c = np.linspace(0.0, out_c["result"].trajectory.duration, 313)
    qc, vc, ac = out_c["result"].trajectory.sample(ts_c)
    payload_pairs = [i for i, (a, b) in enumerate(out_c["world"].collision_pairs)
                     if a.startswith("M10iA/Parcel/") and not b.startswith("M10iA/")]
    assert float(out_c["world"].collision_distances(qc)[..., payload_pairs].min()) >= 0.014 - 1e-5
    assert float(out_c["world"].collision_distances(qc, verify_original=True)[..., payload_pairs].min()) >= 0.014 - 1e-5
    assert (np.abs(vc) <= out_c["world"].velocity_limits * 0.65 * (1.0 + 1e-5)).all()
    assert (np.abs(ac) <= out_c["world"].acceleration_limits * 0.6 * (1.0 + 1e-5)).all()


def test_debug_draw_helper(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    res = planner.plan(MotionPlanRequest(
        start=np.array([-0.7, 0.0, 0.0]), goal=np.array([0.7, 0.0, 0.0]),
        config=SolverConfig(waypoints=10, margin=0.02, world_margin=0.02),
    ))
    assert res.success, res.reason
    drawn = []

    class DummyDraw:
        def draw_line(self, a, b, color):
            drawn.append((a, b, color))

    planner.debug_draw(DummyDraw(), res, link=("planning", "left_tip"), samples=10)
    assert len(drawn) >= 18

    arrows_out = []

    class DummyRender:
        class DebugArrow:
            def __init__(self, start, vector, color=(1, 1, 1, 1), show_head=True):
                self.start, self.vector, self.color, self.show_head = start, vector, color, show_head

        def set_debug_arrows(self, arrows):
            arrows_out.extend(arrows)

    planner.debug_draw(DummyRender(), res, link=("planning", "left_tip"), samples=32)
    assert len(arrows_out) >= 40


def test_cpp_l1_box_qp_kkt_and_matches_osqp():
    """Verify C++ ProxAL-SSN L1-hinge box QP solver matches OSQP to high precision and supports warm-start."""
    osqp = pytest.importorskip("osqp")
    from scipy import sparse
    from gobot import _coal_native

    rng = np.random.default_rng(7)
    for n, m, penalty in ((12, 8, 10.0), (48, 32, 100.0), (72, 60, 1e4)):
        M = rng.normal(size=(n, n))
        H = M.T @ M + 0.5 * np.eye(n)
        g = rng.normal(size=n)
        A = rng.normal(size=(m, n)) * 0.4
        v = rng.normal(size=m) * 0.1
        lo = -np.full(n, 0.15)
        hi = np.full(n, 0.15)
        # Pin a subset of variables to test pinned-variable elimination.
        lo[0] = hi[0] = 0.0
        lo[n // 2] = hi[n // 2] = 0.02

        x_cpp, solved, _, _, prim_res, dual_res = _coal_native.solve_l1_box_qp(
            H, g, A, v, lo, hi, penalty, 1e-6, 1e-6,
        )
        assert solved
        assert np.all(np.isfinite(x_cpp))
        assert (x_cpp >= lo - 1e-9).all() and (x_cpp <= hi + 1e-9).all()
        assert abs(x_cpp[0] - 0.0) < 1e-12
        assert abs(x_cpp[n // 2] - 0.02) < 1e-12
        assert prim_res < 1e-5
        assert dual_res < 1e-5

        # Reference solve via OSQP.
        scale = max(1.0, penalty / 10.0)
        P = sparse.block_diag([sparse.triu(sparse.csc_matrix(H)), sparse.csc_matrix((m, m))], format="csc") / scale
        q_vec = np.r_[g / scale, np.full(m, penalty / scale)]
        A_mat = sparse.vstack([
            sparse.eye(n + m, format="csc"),
            sparse.hstack([sparse.csc_matrix(A), -sparse.eye(m, format="csc")]),
        ], format="csc")
        l_vec = np.r_[lo, np.zeros(m), np.full(m, -np.inf)]
        u_vec = np.r_[hi, np.full(m, np.inf), -v]
        prob = osqp.OSQP()
        prob.setup(P=P, q=q_vec, A=A_mat, l=l_vec, u=u_vec, verbose=False, eps_abs=1e-7, eps_rel=1e-7, max_iter=10000, polishing=True)
        res = prob.solve()
        x_ref = np.clip(res.x[:n], lo, hi)

        def obj(x):
            return 0.5 * float(x @ (H @ x)) + float(g @ x) + penalty * float(np.maximum(0.0, v + A @ x).sum())

        obj_cpp, obj_ref = obj(x_cpp), obj(x_ref)
        assert np.linalg.norm(x_cpp - x_ref) <= 1e-4, f"solution mismatch: {np.linalg.norm(x_cpp - x_ref)}"
        assert abs(obj_cpp - obj_ref) / scale <= 1e-3 * max(1.0, abs(obj_ref) / scale), f"obj mismatch: {obj_cpp} vs {obj_ref}"

    # Verify warm-started L1BoxQPSolver across shrinking trust-region radii.
    solver = _coal_native.L1BoxQPSolver()
    solver.setup(H, g, A, v, 50.0)
    for radius in (0.2, 0.05, 0.01):
        lo_r = np.full(n, -radius)
        hi_r = np.full(n, radius)
        step = solver.solve(lo_r, hi_r, 1e-5, 1e-5)
        assert step is not None and np.all(np.isfinite(step))
        assert (step >= lo_r - 1e-9).all() and (step <= hi_r + 1e-9).all()


def test_conservative_advancement_ccd_catches_inter_sample_tunneling(simple_snapshot):
    """Conservative Advancement CCD must detect thin obstacles strictly between discrete samples."""
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    # Place a thin blade centered at x=0.0, y=0.0, z=0.5 directly between start x=-0.6 and goal x=+0.6.
    world.add_box("thin_blade", (0.04, 0.25, 0.30), (0.0, 0.0, 0.5))
    q_path = np.array([[-0.6, 0.0, 0.0], [0.6, 0.0, 0.0]], dtype=np.float64)
    margins = world.pair_margins(0.005, 0.01)

    # At substeps=1, discrete samples are ONLY endpoints q_path[0] and q_path[1], both far from x=0.
    (frames,) = world._native.compute_frames(np.ascontiguousarray(q_path), False)
    rows, pids = world._native.screen_aabbs(frames, margins, False, 1)
    assert world._native.first_violation_indexed(frames, rows, pids, margins, False) is None

    # Conservative Advancement must catch the blade at u ~ 0.5 despite zero discrete endpoint violations.
    hit = world._native.first_violation_continuous(q_path, 1, frames, margins, False, 2e-3)
    assert hit is not None
    seg, u_hit, _, dist = hit
    assert seg == 0 and 0.25 < u_hit < 0.75 and dist < 0.01

    # End-to-end planner with collision_substeps=1 must avoid tunneling through the thin blade.
    planner = MotionPlanner(world, backend="coal")
    res = planner.plan(MotionPlanRequest(
        start=q_path[0], goal=q_path[1],
        config=SolverConfig(waypoints=6, margin=0.005, world_margin=0.01, collision_substeps=1, iterations=40),
    ))
    assert res.success, res.reason
    ts = np.linspace(0.0, res.trajectory.duration, 201)
    qs, _, _ = res.trajectory.sample(ts)
    assert float(world.collision_distances(qs).min()) >= 0.005 - 1e-5


def test_missing_acceleration_limit_emits_warning_and_hermite_ccd(simple_snapshot):
    """from_snapshot must warn on implicit acceleration_limit default, stay quiet when explicit, and Hermite CCD must catch curved-spline hits."""
    import copy
    import warnings

    missing_acc_snap = copy.deepcopy(simple_snapshot)
    for robot in missing_acc_snap["robots"]:
        for joint in robot["joints"]:
            joint.pop("acceleration_limit", None)

    with pytest.warns(UserWarning, match="missing acceleration_limit"):
        world = PlanningWorld.from_snapshot(missing_acc_snap, {"planning": "base"})

    # Explicit default_acceleration_limit opts in cleanly without warning noise.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        world_quiet = PlanningWorld.from_snapshot(
            missing_acc_snap, {"planning": "base"}, default_acceleration_limit=12.5
        )
    assert not caught, f"Unexpected warnings when default_acceleration_limit is explicit: {caught}"
    np.testing.assert_allclose(world_quiet.acceleration_limits, 12.5)

    # Place an obstacle directly on the revolute arc of right_tip (radius 0.25 around (0, 0.7, 0.5)):
    # At q_hinge = 0 -> tip at (0.25, 0.7, 0.5); at q_hinge = pi -> tip at (-0.25, 0.7, 0.5);
    # mid-arc passes through (0.0, 0.95, 0.5).
    world.add_box("arc_post", (0.06, 0.06, 0.25), (0.0, 0.95, 0.5))
    q_path = np.array([[-0.6, 0.0, 0.0], [-0.6, 0.0, math.pi]], dtype=np.float64)
    traj = retime_trajectory(q_path, world.velocity_limits, world.acceleration_limits, stop_at_endpoints=True)
    ok, reason = world.validate_trajectory(traj, margin=0.005, world_margin=0.01, collision_substeps=1)
    assert not ok
    assert reason is not None and "continuous" in reason


def test_concurrent_world_mutation_during_planning(simple_snapshot):
    """Mutating PlanningWorld on another thread during plan_batch must be thread-safe via CoW snapshots."""
    import threading
    from gobot import _coal_native

    assert _coal_native.abi_version() >= 1
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    world.add_box("mover", (0.10, 0.10, 0.20), (0.0, 0.30, 0.5))
    planner = MotionPlanner(world, backend="coal")

    stop = threading.Event()
    errors: list[Exception] = []

    def mutator():
        step = 0
        try:
            while not stop.is_set():
                y = 0.28 + 0.06 * math.sin(0.2 * step)
                world.update_obstacle_pose("mover", (0.0, y, 0.5))
                if step % 6 == 0:
                    world.add_sphere("tmp_s", 0.03, (0.85, -0.85, 0.5))
                    world.remove_obstacle("tmp_s")
                step += 1
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=mutator, daemon=True)
    t.start()
    try:
        cfg = SolverConfig(waypoints=10, margin=0.01, world_margin=0.015, collision_substeps=4)
        reqs = [
            MotionPlanRequest(np.array([-0.6, 0.35 + 0.02 * i, 0.0]), np.array([0.6, 0.35 + 0.02 * i, 0.0]), config=cfg)
            for i in range(6)
        ]
        for _ in range(4):
            batch = planner.plan_batch(reqs)
            assert batch.success.all(), batch.reasons
    finally:
        stop.set()
        t.join(timeout=2.0)
    assert not errors, f"mutator thread raised: {errors}"


def test_unbounded_prismatic_hermite_ccd_catches_mid_extension(tmp_path):
    """Unbounded prismatic joint extending mid-segment on a Hermite curve must not underestimate CCD bound."""
    source = tmp_path / "rp_arm.xml"
    source.write_text("""
    <mujoco model="rp_arm">
      <compiler angle="radian"/>
      <worldbody>
        <body name="base" pos="0 0 0">
          <body name="link1">
            <inertial pos="0 0 0" mass="0.1" diaginertia="0.01 0.01 0.01"/>
            <joint name="j_rev" type="hinge" axis="0 0 1" limited="false"/>
            <body name="tip">
              <inertial pos="0 0 0" mass="0.1" diaginertia="0.01 0.01 0.01"/>
              <joint name="j_pris" type="slide" axis="1 0 0" limited="false"/>
              <geom type="sphere" size="0.05"/>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """)
    gobot.set_project_path(str(tmp_path))
    gobot.import_mjcf_scene(str(source), "res://rp_arm.jscn", name="rp_arm")
    ctx = gobot.app.context()
    ctx.set_project_path(str(tmp_path))
    ctx.load_scene("res://rp_arm.jscn")
    try:
        snap = ctx.compile_physics_scene_snapshot()
    finally:
        ctx.clear_scene()
    for robot in snap["robots"]:
        for joint in robot["joints"]:
            joint["velocity_limit"] = 10.0
            joint["acceleration_limit"] = 50.0
    world = PlanningWorld.from_snapshot(snap, {"rp_arm": "base"})
    assert not np.isfinite(world.lower_limits).any() and not np.isfinite(world.upper_limits).any()
    # At u = 0.5: q_rev = pi/2, q_pris = 1.0 m -> tip at (0, 1.0, 0), r = 0.05 -> 10 mm penetration into box at y=1.06.
    world.add_box("post", (0.04, 0.04, 0.20), (0.0, 1.06, 0.0))

    traj = Trajectory(
        times=np.array([0.0, 1.0], dtype=np.float64),
        positions=np.array([[0.0, 0.0], [math.pi, 0.0]], dtype=np.float64),
        velocities=np.array([[0.0, 4.0], [0.0, -4.0]], dtype=np.float64),
        accelerations=np.zeros((2, 2), dtype=np.float64),
    )
    for sub in (1, 2, 4, 8, 16, 24):
        ok, err = world.validate_trajectory(traj, margin=0.0, world_margin=0.0, collision_substeps=sub)
        assert not ok, f"CCD missed 10 mm mid-segment Hermite penetration at substeps={sub}"
        assert err is not None and "clearance" in err


def test_validate_trajectory_snapshot_isolation_and_frame_shape_guard(simple_snapshot):
    """validate_trajectory must pin one immutable snapshot and reject mismatched frames shapes safely."""
    import threading

    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    # Trajectory along x in [-0.5, 0.5], y = 0.35, z = 0.5 (tip sphere r=0.05).
    q_path = np.array([[-0.5, 0.35, 0.0], [0.5, 0.35, 0.0]], dtype=np.float64)

    # State A: obs_a blocks left half (x=-0.25), obs_b parked far away.
    # State B: obs_a parked far away, obs_b blocks right half (x=+0.25).
    # In EVERY valid snapshot (A or B), penetration is ~65 mm, so validate_trajectory must NEVER pass!
    world.add_box("obs_a", (0.14, 0.14, 0.20), (-0.25, 0.35, 0.5))
    world.add_box("obs_b", (0.14, 0.14, 0.20), (2.50, 2.50, 0.5))

    # Defense-in-depth: frames built before adding a shape must fail shape check on newer world,
    # while remaining valid on the pinned WorldSnapshot.
    pinned = world._native.snapshot()
    (old_frames,) = pinned.compute_frames(q_path, False)
    world.add_sphere("extra_obs", 0.05, (2.0, -2.0, 0.5))
    with pytest.raises(ValueError, match="frames shape mismatch"):
        world._native.screen_aabbs(old_frames, world.pair_margins(0.0, 0.0), False, 1)
    # Same frames still work cleanly against the pinned snapshot:
    pinned.screen_aabbs(old_frames, pinned.pair_margins(0.0, 0.0), False, 1)
    world.remove_obstacle("extra_obs")

    stop = threading.Event()
    errors: list[Exception] = []

    def mutator():
        toggle = False
        try:
            while not stop.is_set():
                toggle = not toggle
                if toggle:
                    world.update_obstacle_pose("obs_b", (0.25, 0.35, 0.5))
                    world.update_obstacle_pose("obs_a", (2.50, 2.50, 0.5))
                    world.add_sphere("dyn_tmp", 0.03, (2.0, 2.0, 0.5))
                else:
                    world.update_obstacle_pose("obs_a", (-0.25, 0.35, 0.5))
                    world.update_obstacle_pose("obs_b", (2.50, 2.50, 0.5))
                    world.remove_obstacle("dyn_tmp")
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=mutator, daemon=True)
    t.start()
    try:
        for _ in range(150):
            ok, err = world.validate_trajectory(q_path, margin=0.0, world_margin=0.0, collision_substeps=4)
            assert not ok, "validate_trajectory falsely passed due to torn snapshot read!"
            assert err is not None
    finally:
        stop.set()
        t.join(timeout=2.0)
    assert not errors, f"mutator thread raised: {errors}"


def _make_tf(pos, rot=None):
    mat = np.eye(4, dtype=np.float64)
    if rot is not None:
        mat[:3, :3] = np.asarray(rot, dtype=np.float64)
    mat[:3, 3] = np.asarray(pos, dtype=np.float64)
    return {"matrix": mat.tolist()}


def test_sync_from_snapshot_full_acceptance(simple_snapshot, monkeypatch):
    """Comprehensive acceptance test for PlanningWorld.sync_from_snapshot."""
    import copy
    import gobot.planning.world as world_mod

    # Add two box obstacles + one triangle-mesh obstacle with stable_ids into a mutable snapshot copy.
    cube_verts = np.array([
        [-0.05, -0.05, -0.05], [0.05, -0.05, -0.05], [0.05, 0.05, -0.05], [-0.05, 0.05, -0.05],
        [-0.05, -0.05,  0.05], [0.05, -0.05,  0.05], [0.05, 0.05,  0.05], [-0.05, 0.05,  0.05],
    ], dtype=np.float64)
    cube_idx = np.array([
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
        1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3,
    ], dtype=np.int64)

    snap0 = copy.deepcopy(simple_snapshot)
    snap0["loose_shapes"] = [
        {
            "name": "box_a", "path": "World/box_a", "stable_id": "sid_box_a",
            "type": 1, "size": [0.12, 0.12, 0.20], "transform": _make_tf([0.40, 0.25, 0.50]),
            "collision_layer": 1, "collision_mask": 1, "disabled": False,
        },
        {
            "name": "box_b", "path": "World/box_b", "stable_id": "sid_box_b",
            "type": 1, "size": [0.10, 0.10, 0.10], "transform": _make_tf([-0.40, 0.25, 0.50]),
            "collision_layer": 1, "collision_mask": 1, "disabled": False,
        },
        {
            "name": "mesh_c", "path": "World/mesh_c", "stable_id": "sid_mesh_c",
            "type": 5, "vertices": cube_verts.tolist(), "indices": cube_idx.tolist(),
            "geometry_version": 1,
            "transform": _make_tf([0.0, 0.60, 0.50]),
            "collision_layer": 1, "collision_mask": 1, "disabled": False,
        },
    ]

    world = PlanningWorld.from_snapshot(snap0, {"planning": "base"})
    world.define_group("xy_only", [("planning", "x"), ("planning", "y")])

    # Instrument _make_native_shape to prove pure pose/filter syncs NEVER rebuild convex hulls or BVHs.
    build_calls = []
    orig_make = world_mod._make_native_shape

    def counting_make(spec, label):
        build_calls.append(label)
        return orig_make(spec, label)

    monkeypatch.setattr(world_mod, "_make_native_shape", counting_make)

    # 1. No-op sync: must NOT publish a new version or rebuild geometry.
    v_init = world.version
    tv_init = world.topology_version
    res_noop = world.sync_from_snapshot(snap0)
    assert not res_noop.changed
    assert res_noop.version == v_init
    assert res_noop.topology_version == tv_init
    assert build_calls == []

    # 2. Pure pose update + robot base move + rename/reparent (same stable_id):
    #    exactly ONE new snapshot version, ZERO topology_version bump, ZERO geometry rebuilds!
    snap1 = copy.deepcopy(snap0)
    snap1["loose_shapes"][0]["transform"] = _make_tf([0.20, 0.35, 0.50])
    snap1["loose_shapes"][0]["name"] = "box_a_renamed"
    snap1["loose_shapes"][0]["path"] = "World/Group/box_a_renamed"
    snap1["loose_shapes"][2]["transform"] = _make_tf([0.10, 0.55, 0.50])
    # Shift robot base + all robot links & joints rigidly by (+0.05, 0, 0).
    shift = np.eye(4, dtype=np.float64)
    shift[0, 3] = 0.05
    for rob in snap1["robots"]:
        if rob["name"] == "planning":
            for lk in rob["links"]:
                lk["global_transform"]["matrix"] = (shift @ np.asarray(lk["global_transform"]["matrix"])).tolist()
                for sh in lk.get("shapes", ()):
                    sh["transform"]["matrix"] = (shift @ np.asarray(sh["transform"]["matrix"])).tolist()
            for jt in rob["joints"]:
                jt["global_transform"]["matrix"] = (shift @ np.asarray(jt["global_transform"]["matrix"])).tolist()

    res_pose = world.sync_from_snapshot(snap1)
    assert res_pose.changed
    assert res_pose.version == v_init + 1
    # box_a's path/link_key changed -> link_key metadata updated without rebuilding geometry/BVH.
    assert res_pose.topology_version == tv_init + 1
    assert res_pose.poses_updated == 1
    assert res_pose.robot_bases_updated == 1
    assert res_pose.shapes_added == 0
    assert res_pose.shapes_removed == 0
    assert res_pose.shapes_replaced == 1
    assert build_calls == [], f"Pure pose/rename sync rebuilt geometry: {build_calls}"

    # Verify equivalence against full rebuild at same configuration.
    q_test = np.array([0.15, 0.20, 0.40], dtype=np.float64)
    rebuilt1 = PlanningWorld.from_snapshot(snap1, {"planning": "base"})
    pos_inc, rot_inc = world.forward_kinematics(q_test)
    pos_full, rot_full = rebuilt1.forward_kinematics(q_test)
    assert np.allclose(pos_inc, pos_full, atol=1e-12)
    assert np.allclose(rot_inc, rot_full, atol=1e-12)
    assert np.allclose(np.sort(world.collision_distances(q_test)), np.sort(rebuilt1.collision_distances(q_test)), atol=1e-12)

    # 3. Filter-only change (collision_mask -> 0): must NOT rebuild mesh geometry, MUST update active pairs.
    build_calls.clear()
    snap2 = copy.deepcopy(snap1)
    snap2["loose_shapes"][2]["collision_layer"] = 0
    snap2["loose_shapes"][2]["collision_mask"] = 0
    res_filter = world.sync_from_snapshot(snap2)
    assert res_filter.changed
    assert res_filter.shapes_replaced == 1
    assert res_filter.topology_version == tv_init + 2
    assert build_calls == [], f"Filter-only sync rebuilt mesh geometry: {build_calls}"
    rebuilt2 = PlanningWorld.from_snapshot(snap2, {"planning": "base"})
    assert world.num_pairs == rebuilt2.num_pairs
    assert np.allclose(np.sort(world.collision_distances(q_test)), np.sort(rebuilt2.collision_distances(q_test)), atol=1e-12)

    # 4. Add + disable (remove) + geometry replace (size + mesh geometry_version):
    build_calls.clear()
    snap3 = copy.deepcopy(snap2)
    snap3["loose_shapes"][0]["size"] = [0.24, 0.12, 0.20]   # geometry replace
    snap3["loose_shapes"][1]["disabled"] = True              # remove
    snap3["loose_shapes"][2]["collision_layer"] = 1
    snap3["loose_shapes"][2]["collision_mask"] = 1
    snap3["loose_shapes"][2]["vertices"] = (cube_verts * 1.5).tolist()
    snap3["loose_shapes"][2]["geometry_version"] = 2         # geometry replace
    snap3["loose_shapes"].append({
        "name": "sphere_d", "path": "World/sphere_d", "stable_id": "sid_sphere_d",
        "type": 2, "radius": 0.08, "transform": _make_tf([0.0, -0.45, 0.50]),
        "collision_layer": 1, "collision_mask": 1, "disabled": False,
    })
    res_topo = world.sync_from_snapshot(snap3)
    assert res_topo.changed
    assert res_topo.shapes_added == 1
    assert res_topo.shapes_removed == 1
    assert res_topo.shapes_replaced == 2
    assert len(build_calls) == 3  # 2 geometry replacements + 1 addition
    rebuilt3 = PlanningWorld.from_snapshot(snap3, {"planning": "base"})
    assert world.num_pairs == rebuilt3.num_pairs
    assert np.allclose(np.sort(world.collision_distances(q_test)), np.sort(rebuilt3.collision_distances(q_test)), atol=1e-12)

    # 5. Attached object preservation + User ACM override + PlanningGroup preservation:
    #    Attach World/sphere_d to left_tip, disable World/box_a via user ACM, then move sphere_d in snapshot!
    world.attach_object("World/sphere_d", ("planning", "left_tip"), local_position=(0.0, 0.0, 0.10))
    world.set_collision_enabled(("planning", "left_tip"), "World/box_a", False)
    pairs_before = world.num_pairs

    snap4 = copy.deepcopy(snap3)
    # Stale scene moves sphere_d far away (or even deletes it) -> attached payload must NOT be touched or duplicated!
    snap4["loose_shapes"][-1]["transform"] = _make_tf([5.0, 5.0, 5.0])
    v_before_att = world.version
    res_att = world.sync_from_snapshot(snap4)
    assert not res_att.changed
    assert res_att.version == v_before_att
    assert world.num_pairs == pairs_before
    # PlanningGroup still intact and inactive joint stays part of robot (frozen, not static obstacle).
    mask_xy = world.group_mask("xy_only")
    assert mask_xy.tolist() == [True, True, False]

    # Detach sphere_d -> next sync reconciles its world pose to snap4!
    world.detach_object("World/sphere_d", q_test)
    res_det = world.sync_from_snapshot(snap4)
    assert res_det.changed
    assert res_det.poses_updated == 1

    # 6. Atomic failure: robot topology change or invalid transform must throw and leave world completely unchanged!
    v_safe = world.version
    tv_safe = world.topology_version
    dists_safe = world.collision_distances(q_test).copy()

    snap_bad_topo = copy.deepcopy(snap4)
    snap_bad_topo["loose_shapes"][0]["transform"] = _make_tf([9.0, 9.0, 9.0])
    for rob in snap_bad_topo["robots"]:
        if rob["name"] == "planning":
            rob["joints"].pop()  # remove joint -> topology change!
    with pytest.raises(ValueError, match="robot topology changed"):
        world.sync_from_snapshot(snap_bad_topo)
    assert world.version == v_safe
    assert world.topology_version == tv_safe
    assert np.allclose(world.collision_distances(q_test), dists_safe, atol=1e-12)

    # 7. PlanResult & BatchPlanResult record exact world_version.
    planner = MotionPlanner(world, backend="coal")
    req = MotionPlanRequest(
        start=np.array([0.0, 0.0, 0.0]),
        goal=np.array([0.2, 0.1, 0.0]),
        group="xy_only",
        config=SolverConfig(waypoints=8, margin=0.002, world_margin=0.005),
    )
    pres = planner.plan(req)
    assert pres.success
    assert pres.world_version == world.version
    bres = planner.plan_batch([req, req])
    assert bres.world_version == world.version
    assert all(r.world_version == world.version for r in bres.results)


def test_sync_from_scene_live_engine_context(tmp_path):
    """Verify PlanningWorld.from_scene and sync_from_scene against a live Gobot EngineContext."""
    xml = """<mujoco model="sync_scene_test">
      <worldbody>
        <body name="base" pos="0 0 0">
          <body name="slider" pos="0 0 0.2">
            <joint name="jx" type="slide" axis="1 0 0" range="-1 1"/>
            <geom name="tip" type="sphere" size="0.05"/>
          </body>
        </body>
        <geom name="wall" type="box" pos="0.5 0 0.2" size="0.05 0.1 0.1"/>
      </worldbody>
    </mujoco>"""
    xml_path = tmp_path / "sync_scene_test.xml"
    xml_path.write_text(xml, encoding="utf-8")

    ctx = gobot.app.context()
    prev = ctx.project_path
    try:
        gobot.set_project_path(str(tmp_path))
        gobot.import_mjcf_scene(str(xml_path), "res://sync_scene_test.jscn", name="sync_scene_test")
        ctx.set_project_path(str(tmp_path))
        ctx.load_scene("res://sync_scene_test.jscn")

        world = PlanningWorld.from_scene(ctx, {"sync_scene_test": "base"}, default_acceleration_limit=10.0)
        v0 = world.version

        # No scene edits -> no-op sync.
        r0 = world.sync_from_scene(ctx)
        assert not r0.changed
        assert r0.version == v0
        assert r0.export_ms >= 0.0

        # Move the wall obstacle node directly in the live Gobot Scene!
        root = ctx.root
        wall_node = None
        stack = [root]
        while stack:
            cur = stack.pop()
            if "wall" in cur.name.lower():
                wall_node = cur
                break
            stack.extend(cur.children)
        assert wall_node is not None, "could not find wall node in imported scene"
        old_pos = list(wall_node.position)
        wall_node.position = [old_pos[0] + 0.30, old_pos[1], old_pos[2]]

        r1 = world.sync_from_scene(ctx)
        assert r1.changed
        assert r1.version == v0 + 1
        assert r1.poses_updated == 1
        assert r1.shapes_added == 0 and r1.shapes_removed == 0 and r1.shapes_replaced == 0

        # Distance at q=0 must match a fresh PlanningWorld.from_scene(ctx, ...).
        q0 = np.array([0.0], dtype=np.float64)
        fresh = PlanningWorld.from_scene(ctx, {"sync_scene_test": "base"}, default_acceleration_limit=10.0)
        assert np.allclose(world.collision_distances(q0), fresh.collision_distances(q0), atol=1e-12)
    finally:
        ctx.clear_scene()
        if prev:
            ctx.set_project_path(prev)


def test_quintic_c2_spline_jerk_limits_and_counterexamples(simple_snapshot):
    """Verify shared C^2 quintic spline evaluation, global time scaling, jerk limits, and counterexamples."""
    from gobot.planning.retime import check_trajectory_bounds

    # 1. Standalone C^2 quintic retiming with global time scaling & stop_at_endpoints=True.
    wp = np.array([
        [0.0, 0.0, 0.0],
        [0.2, 0.15, 0.3],
        [0.45, 0.25, -0.2],
        [0.6, 0.10, 0.1],
    ], dtype=np.float64)
    vmax = np.array([1.5, 1.5, 2.0])
    amax = np.array([4.0, 4.0, 5.0])
    jmax = np.array([15.0, 15.0, 20.0])

    traj_loose = retime_trajectory(wp, vmax, amax, stop_at_endpoints=True, spline_order=5)
    traj_jerk = retime_trajectory(wp, vmax, amax, stop_at_endpoints=True, jerk_limits=jmax, spline_order=5)
    assert traj_jerk.spline_order == 5
    assert traj_jerk.duration >= traj_loose.duration

    # Verify global scaling preserves exact geometric path q(s) for normalized progress s in [0, 1]!
    s = np.linspace(0.0, 1.0, 201)
    p_loose, _, _ = traj_loose.sample(s * traj_loose.duration)
    p_jerk, v_jerk, a_jerk, j_jerk = traj_jerk.sample_with_jerk(s * traj_jerk.duration)
    assert np.allclose(p_loose, p_jerk, atol=1e-10), "Global time scaling altered geometric path!"

    # Verify strict v, a, j bounds everywhere and stop_at_endpoints v=a=0.
    assert np.allclose(v_jerk[0], 0.0, atol=1e-10)
    assert np.allclose(a_jerk[0], 0.0, atol=1e-10)
    assert np.allclose(v_jerk[-1], 0.0, atol=1e-10)
    assert np.allclose(a_jerk[-1], 0.0, atol=1e-10)
    assert (np.abs(v_jerk) <= vmax[None, :] * (1.0 + 1e-5)).all()
    assert (np.abs(a_jerk) <= amax[None, :] * (1.0 + 1e-5)).all()
    assert (np.abs(j_jerk) <= jmax[None, :] * (1.0 + 1e-5)).all()

    # Verify C^2 continuity across interior knots & finite left/right jerk within limits.
    eps = 1e-7
    for tk in traj_jerk.times[1:-1]:
        pl, vl, al, jl = traj_jerk.sample_with_jerk(float(tk - eps))
        pr, vr, ar, jr = traj_jerk.sample_with_jerk(float(tk + eps))
        assert np.allclose(pl, pr, atol=1e-5)
        assert np.allclose(vl, vr, atol=1e-5)
        assert np.allclose(al, ar, atol=1e-3)
        assert (np.abs(jl) <= jmax * (1.0 + 1e-4)).all()
        assert (np.abs(jr) <= jmax * (1.0 + 1e-4)).all()

    ok, err, bad = check_trajectory_bounds(traj_jerk, vmax, amax, jerk_limits=jmax)
    assert ok and err is None and bad == []

    # 2. Counterexample A: knots strictly inside joint limits, mid-segment quintic exceeds upper limit!
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    world.set_jerk_limits([25.0, 25.0, 30.0])
    x_hi = float(world.upper_limits[0])
    bad_pos_traj = Trajectory(
        times=np.array([0.0, 1.0]),
        positions=np.array([[x_hi - 0.05, 0.2, 0.0], [x_hi - 0.05, 0.2, 0.0]]),
        velocities=np.array([[0.8, 0.0, 0.0], [-0.8, 0.0, 0.0]]),  # mid-segment overshoots x_hi by +0.20 m!
        accelerations=np.zeros((2, 3)),
        spline_order=5,
    )
    ok_pos, err_pos = world.validate_trajectory(bad_pos_traj, collision_substeps=1)
    assert not ok_pos
    assert err_pos is not None and "position" in err_pos and "segment 0" in err_pos and "joint 0" in err_pos

    # 3. Counterexample B: fixed dt where v & a are well inside limits, ONLY jerk exceeds limit!
    world_tight_j = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    world_tight_j.set_jerk_limits([2.0, 2.0, 2.0])
    wp_2 = np.array([[0.0, 0.2, 0.0], [0.1, 0.2, 0.0]])
    traj_fixed = retime_trajectory(
        wp_2, world_tight_j.velocity_limits, world_tight_j.acceleration_limits,
        stop_at_endpoints=True, dt=0.5, jerk_limits=world_tight_j.jerk_limits, spline_order=5,
    )
    assert np.isclose(traj_fixed.duration, 0.5)
    ok_j, err_j = world_tight_j.validate_trajectory(traj_fixed, collision_substeps=4)
    assert not ok_j
    assert err_j is not None and "jerk" in err_j and "segment 0" in err_j and "joint 0" in err_j

    # 4. End-to-end MotionPlanner.plan with C^2 quintic spline + jerk limits + strict_ccd=True!
    world.add_box("mid_post", (0.12, 0.12, 0.25), (0.0, 0.35, 0.50))
    planner = MotionPlanner(world, backend="coal")
    req = MotionPlanRequest(
        start=np.array([-0.45, 0.35, 0.0]),
        goal=np.array([0.45, 0.35, 0.0]),
        config=SolverConfig(
            waypoints=12,
            margin=0.005,
            world_margin=0.015,
            collision_substeps=6,
            stop_at_endpoints=True,
            spline_order=5,
            strict_ccd=True,
        ),
    )
    res = planner.plan(req)
    assert res.success, res.reason
    assert res.trajectory is not None and res.trajectory.spline_order == 5
    assert res.diagnostics.retime_ms >= 0.0
    ok_val, err_val = world.validate_trajectory(
        res.trajectory, margin=0.005, world_margin=0.015, strict_ccd=True,
    )
    assert ok_val, err_val


def test_review_regressions_quintic_peaks_concurrent_sync_and_attached_rename(simple_snapshot, tmp_path):
    """Regression tests for all P1/P2 findings from 2.1 + 2.2 review."""
    import copy
    import threading
    from gobot.planning.retime import check_trajectory_bounds

    # 1. P1: Quintic near-zero c5 interior acceleration peak (a(0)=0, a(1)=4e-15, a(0.5)=-3.0 > 2.0).
    traj_acc = Trajectory(
        times=np.array([0.0, 1.0]),
        positions=np.array([[0.0], [0.0]]),
        velocities=np.array([[1.0], [-1.0]]),
        accelerations=np.array([[0.0], [4e-15]]),
        spline_order=5,
    )
    ok_acc, err_acc, _ = check_trajectory_bounds(traj_acc, np.array([10.0]), np.array([2.0]))
    assert not ok_acc and err_acc is not None and "acceleration" in err_acc

    # 2. P1/P2: Wrong-length limit vectors & zero-duration moving segment & invalid SolverConfig(spline_order=4).
    with pytest.raises(ValueError, match="length"):
        check_trajectory_bounds(traj_acc, np.array([10.0, 10.0]), np.array([2.0]))
    with pytest.raises(ValueError, match="length"):
        check_trajectory_bounds(traj_acc, np.array([10.0]), np.array([2.0]), jerk_limits=np.array([5.0, 5.0]))
    traj_zdt = Trajectory(
        times=np.array([0.0, 0.0]),
        positions=np.array([[0.0], [0.5]]),
        velocities=np.zeros((2, 1)),
        accelerations=np.zeros((2, 1)),
        spline_order=5,
    )
    ok_zdt, err_zdt, _ = check_trajectory_bounds(traj_zdt, np.array([10.0]), np.array([10.0]))
    assert not ok_zdt and err_zdt is not None and "Zero-duration" in err_zdt
    with pytest.raises(ValueError, match="spline_order"):
        SolverConfig(spline_order=4)

    # 3. P2: Snapshot joint jerk_limit change must be detected by sync_from_snapshot.
    snap_j0 = copy.deepcopy(simple_snapshot)
    snap_j0["robots"][0]["joints"][0]["jerk_limit"] = 20.0
    world_j = PlanningWorld.from_snapshot(snap_j0, {"planning": "base"})
    snap_j1 = copy.deepcopy(snap_j0)
    snap_j1["robots"][0]["joints"][0]["jerk_limit"] = 5.0
    with pytest.raises(ValueError, match="jerk"):
        world_j.sync_from_snapshot(snap_j1)

    # 4. P1: Two concurrent sync_from_snapshot writers must never publish a mixed/hybrid scene!
    #    State A: both boxes at y = +0.55. State B: both boxes at y = -0.55.
    #    At q = [0, 0, 0] (tip at (0, 0, 0.5)), every published snapshot MUST have equal distance to both boxes
    #    (never one box at +0.55 and the other at -0.55, or one at +0.55 and one at +1.55!).
    snap_a = copy.deepcopy(simple_snapshot)
    snap_a["loose_shapes"] = [
        {"name": "b1", "path": "World/b1", "stable_id": "s1", "type": 1, "size": [0.1, 0.1, 0.1],
         "transform": _make_tf([0.3, 0.40, 0.50]), "collision_layer": 1, "collision_mask": 1, "disabled": False},
        {"name": "b2", "path": "World/b2", "stable_id": "s2", "type": 1, "size": [0.1, 0.1, 0.1],
         "transform": _make_tf([-0.3, 0.40, 0.50]), "collision_layer": 1, "collision_mask": 1, "disabled": False},
    ]
    snap_b = copy.deepcopy(snap_a)
    snap_b["loose_shapes"][0]["transform"] = _make_tf([0.3, 1.40, 0.50])
    snap_b["loose_shapes"][1]["transform"] = _make_tf([-0.3, 1.40, 0.50])

    world_c = PlanningWorld.from_snapshot(snap_a, {"planning": "base"})
    q0 = np.array([0.0, 0.0, 0.0])
    d_a = np.sort(world_c.collision_distances(q0))
    d_b = np.sort(PlanningWorld.from_snapshot(snap_b, {"planning": "base"}).collision_distances(q0))

    stop = threading.Event()
    errs = []

    def writer(snap_target):
        try:
            for _ in range(80):
                if stop.is_set():
                    break
                world_c.sync_from_snapshot(snap_target)
        except Exception as exc:
            errs.append(exc)

    ta = threading.Thread(target=writer, args=(snap_a,))
    tb = threading.Thread(target=writer, args=(snap_b,))
    ta.start()
    tb.start()
    while ta.is_alive() or tb.is_alive():
        d_now = np.sort(world_c.collision_distances(q0))
        ok_a = np.allclose(d_now, d_a, atol=1e-9)
        ok_b = np.allclose(d_now, d_b, atol=1e-9)
        assert ok_a or ok_b, f"Observed mixed/hybrid scene from concurrent sync writers: {d_now} vs A={d_a}, B={d_b}"
    ta.join()
    tb.join()
    assert not errs, f"Concurrent sync writer raised: {errs}"

    # 5. P1: Renaming a real attached obstacle node in a live Gobot Scene must NOT duplicate its collision shape!
    xml = """<mujoco model="rename_attached_test">
      <worldbody>
        <body name="base" pos="0 0 0">
          <body name="slider" pos="0 0 0.2">
            <joint name="jx" type="slide" axis="1 0 0" range="-1 1"/>
            <geom name="tip" type="sphere" size="0.05"/>
          </body>
        </body>
        <geom name="payload" type="box" pos="0.5 0 0.2" size="0.05 0.05 0.05"/>
      </worldbody>
    </mujoco>"""
    xml_path = tmp_path / "rename_attached_test.xml"
    xml_path.write_text(xml, encoding="utf-8")

    ctx = gobot.app.context()
    prev = ctx.project_path
    try:
        gobot.set_project_path(str(tmp_path))
        gobot.import_mjcf_scene(str(xml_path), "res://rename_attached_test.jscn", name="rename_attached_test")
        ctx.set_project_path(str(tmp_path))
        ctx.load_scene("res://rename_attached_test.jscn")

        w_live = PlanningWorld.from_scene(ctx, {"rename_attached_test": "base"}, default_acceleration_limit=10.0)
        payload_shape_name = [n for n in w_live._native.shape_names() if "payload" in n.lower()]
        assert len(payload_shape_name) == 1
        w_live.attach_object(payload_shape_name[0], ("rename_attached_test", "slider"), local_position=(0.0, 0.0, 0.12))
        shapes_before = list(w_live._native.shape_names())

        # Rename the real Gobot scene node!
        payload_node = None
        stack = [ctx.root]
        while stack:
            cur = stack.pop()
            if "payload" in cur.name.lower():
                payload_node = cur
                break
            stack.extend(cur.children)
        assert payload_node is not None
        payload_node.name = "payload_renamed"

        sync_res = w_live.sync_from_scene(ctx)
        assert not sync_res.changed, f"Renaming attached real node unexpectedly mutated world: {sync_res}"
        assert sync_res.shapes_added == 0
        assert list(w_live._native.shape_names()) == shapes_before
        assert payload_shape_name[0] in w_live._native.attached_shape_names()

        # 6. P1: Mixing from_scene + sync_from_snapshot (without node_id) must NOT duplicate the attached shape!
        raw_snap = ctx.compile_physics_scene_snapshot()
        mix_res = w_live.sync_from_snapshot(raw_snap)
        assert not mix_res.changed, f"Mixing from_scene and sync_from_snapshot duplicated/mutated world: {mix_res}"
        assert mix_res.shapes_added == 0
        assert list(w_live._native.shape_names()) == shapes_before
    finally:
        ctx.clear_scene()
        if prev:
            ctx.set_project_path(prev)

    # 7. P1: Reparenting a shape to a different link must update link_key and collision filtering!
    snap_lk0 = copy.deepcopy(simple_snapshot)
    snap_lk0["loose_shapes"] = [
        {"name": "panel", "path": "World/link_a", "stable_id": "sid_panel", "type": 1,
         "size": [0.10, 0.10, 0.20], "transform": _make_tf([0.0, 0.35, 0.50]),
         "collision_layer": 1, "collision_mask": 1, "disabled": False},
    ]
    w_lk = PlanningWorld.from_snapshot(snap_lk0, {"planning": "base"})
    w_lk.set_collision_enabled(("planning", "left_tip"), "World/link_a", False)
    pairs_disabled = w_lk.num_pairs
    snap_lk1 = copy.deepcopy(snap_lk0)
    snap_lk1["loose_shapes"][0]["path"] = "World/link_b"  # moved to link_b, where collision is NOT disabled!
    r_lk = w_lk.sync_from_snapshot(snap_lk1)
    assert r_lk.changed and r_lk.shapes_replaced == 1
    assert w_lk.num_pairs > pairs_disabled, "Reparented obstacle kept stale link_key ACM suppression!"

    # 8. P1: validate_trajectory must pin ONE snapshot across jerk_limits and collision checks!
    #    State A: tight jerk limit (traj fails jerk), obstacle far away.
    #    State B: loose jerk limit (traj passes jerk), obstacle dead-on blocking path.
    #    Every valid world version rejects this trajectory; cross-version tearing would falsely pass!
    w_pin = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    w_pin.add_box("gate", (0.14, 0.14, 0.20), (0.0, 0.35, 0.50))
    traj_pin = retime_trajectory(
        np.array([[-0.35, 0.35, 0.0], [0.35, 0.35, 0.0]]),
        w_pin.velocity_limits, w_pin.acceleration_limits, stop_at_endpoints=True, spline_order=5,
    )
    w_pin.set_jerk_limits(1000.0)
    # Verify State B (loose jerk + blocking box) fails collision, and State A (tight jerk + far box) fails jerk.
    ok_b, _ = w_pin.validate_trajectory(traj_pin, margin=0.0, world_margin=0.0)
    assert not ok_b
    w_pin.update_obstacle_pose("gate", (3.0, 3.0, 0.50))
    w_pin.set_jerk_limits(0.1)
    ok_a, _ = w_pin.validate_trajectory(traj_pin, margin=0.0, world_margin=0.0)
    assert not ok_a
    # Prove validate_trajectory reads limits from the pinned C++ WorldSnapshot (not stale/mutated Python attrs)
    # and runs bounds + collision against that exact same snapshot even if another thread mutates world mid-call:
    w_pin.jerk_limits = np.full(3, np.inf)  # corrupt Python attr; pinned C++ snapshot still has 0.1!
    ok_a2, err_a2 = w_pin.validate_trajectory(traj_pin, margin=0.0, world_margin=0.0)
    assert not ok_a2 and err_a2 is not None and "jerk" in err_a2
    w_pin.set_jerk_limits(1000.0)

    # 9. P1/P2: Native quintic CCD missing spline params, empty samples, invalid jerk_scale & polyline dt,
    #    tiny dq jerk retime, tiny positive dt playback & rejection, and one-sided lower_limits enforcement.
    with pytest.raises(ValueError, match="accelerations"):
        w_pin._native.validate_trajectory_collision(
            traj_pin.positions, traj_pin.positions, 1, 0.0, 0.0, False, 5e-4,
            traj_pin.times, traj_pin.velocities, False, None, 5,
        )
    with pytest.raises(ValueError, match="accelerations"):
        w_pin._native.validate_trajectory_collision(
            traj_pin.positions, traj_pin.positions, 1, 0.0, 0.0, False, 5e-4,
            None, None, False, None, 5,
        )
    with pytest.raises(ValueError, match="samples must have shape"):
        w_pin._native.validate_trajectory_collision(
            traj_pin.positions, np.empty((0, 3), dtype=np.float64), 1, 0.0, 0.0, False, 5e-4,
        )
    with pytest.raises(ValueError, match="jerk_scale"):
        SolverConfig(jerk_scale=0.0)
    with pytest.raises(ValueError, match="jerk_scale"):
        w_pin.validate_trajectory(traj_pin, jerk_scale=-1.0)
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        w_pin.validate_trajectory(traj_pin.positions, dt=-0.1)
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        w_pin.validate_trajectory(traj_pin.positions, dt=float("nan"))

    # Tiny positive duration segment playback must reach exact endpoint.
    t_short_end = Trajectory(
        times=np.array([0.0, 5e-13]),
        positions=np.array([[0.0], [1.0]]),
        velocities=np.zeros((2, 1)),
        accelerations=np.zeros((2, 1)),
        spline_order=5,
    )
    p_end_sample, _, _ = t_short_end.sample(5e-13)
    assert np.allclose(p_end_sample, [1.0], atol=1e-12)

    # Tiny non-zero displacement (5e-13) with finite jerk limit must be retimed to satisfy jerk bounds.
    t_tiny = retime_trajectory(
        np.array([[0.0], [5e-13]]), np.array([2.0]), np.array([5.0]),
        stop_at_endpoints=True, jerk_limits=np.array([5.0]), spline_order=5,
    )
    ok_tiny, err_tiny, _ = check_trajectory_bounds(
        t_tiny, np.array([2.0]), np.array([5.0]), jerk_limits=np.array([5.0]),
    )
    assert ok_tiny, err_tiny

    # Tiny positive duration segment (5e-13 s) with non-zero displacement (5e-13 m) must NOT bypass bounds!
    t_short = Trajectory(
        times=np.array([0.0, 5e-13]),
        positions=np.array([[0.0], [5e-13]]),
        velocities=np.zeros((2, 1)),
        accelerations=np.zeros((2, 1)),
        spline_order=5,
    )
    ok_short, _, _ = check_trajectory_bounds(
        t_short, np.array([2.0]), np.array([5.0]), jerk_limits=np.array([5.0]),
    )
    assert not ok_short

    # One-sided lower_limits only must be enforced (never silently ignored).
    t_lo = Trajectory(
        times=np.array([0.0, 1.0]),
        positions=np.array([[-0.5], [-0.5]]),
        velocities=np.zeros((2, 1)),
        accelerations=np.zeros((2, 1)),
        spline_order=5,
    )
    ok_lo, err_lo, _ = check_trajectory_bounds(
        t_lo, np.array([2.0]), np.array([5.0]), lower_limits=np.array([0.0]),
    )
    assert not ok_lo and err_lo is not None and "position" in err_lo


def test_tiny_positive_duration_ccd_matches_playback_for_cubic_and_quintic(simple_snapshot):
    """Time-scaling a colliding spline from h=1.0 s down to h=5e-13 s (scaling v->v/h) preserves
    the exact geometric curve; strict_ccd=True must catch the mid-segment penetration for both
    cubic (order=3) and quintic (order=5) trajectories."""
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    # Endpoints at q = (0.0, 0.35, 0.0) are completely collision-free (~0.215 m clearance).
    # Midpoint dips to y = 0.078 (penetration ~57 mm into obstacle at y in [-0.21, 0.09] with sphere r=0.045).
    q_end = np.array([0.0, 0.35, 0.0], dtype=np.float64)
    y_mid_target = 0.078
    dip = float(q_end[1] - y_mid_target)
    assert float(world.collision_distances(q_end).min()) > 0.15

    for order in (3, 5):
        # cubic:   p(0.5) - p0 = -(h/4)*(v_base/h) = -dip   -> v_base = 4 * dip
        # quintic: p(0.5) - p0 = -(5*h/16)*(v_base/h) = -dip -> v_base = (16/5) * dip
        v_base = (3.2 if order == 5 else 4.0) * dip
        mid_ref = None
        for h_scale in (1.0, 5e-13):
            traj = Trajectory(
                times=np.array([0.0, h_scale], dtype=np.float64),
                positions=np.vstack([q_end, q_end]),
                velocities=np.array([[0.0, -v_base / h_scale, 0.0], [0.0, v_base / h_scale, 0.0]], dtype=np.float64),
                accelerations=np.zeros((2, 3), dtype=np.float64),
                spline_order=order,
            )
            mid_pos, _, _ = traj.sample(0.5 * h_scale)
            assert math.isclose(float(mid_pos[1]), y_mid_target, abs_tol=1e-12)
            if mid_ref is None:
                mid_ref = mid_pos.copy()
            else:
                assert np.allclose(mid_pos, mid_ref, atol=1e-12)

            # Confirm midpoint penetrates ~57 mm into the obstacle.
            assert float(world.collision_distances(mid_pos).min()) < -0.05

            # Relax motion limits so validation isolates collision/CCD with substeps=1 (only safe endpoints sampled).
            ok, reason = world.validate_trajectory(
                traj,
                margin=0.0,
                world_margin=0.0,
                collision_substeps=1,
                strict_ccd=True,
                velocity_scale=1e30,
                acceleration_scale=1e30,
                jerk_scale=1e60,
            )
            assert not ok, f"CCD missed mid-segment penetration for order={order}, h={h_scale}"
            assert reason is not None and "clearance" in reason


def test_cartesian_linear_arc_and_tcp_offset_panda(panda_snapshot):
    """6D Cartesian MoveL + directed MoveC with TCP offset and orientation tracking on 7-DOF Panda (cubic & quintic)."""
    snap, (start_xyz, _, _) = panda_snapshot
    mounts = (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    world = PlanningWorld.from_snapshot(
        snap, {"panda": "panda_link0"},
        ignored_link_pairs=[(("panda", a), ("panda", b)) for a, b in mounts],
    )
    planner = MotionPlanner(world, backend="coal")

    ee = ("panda", "panda_hand")
    down = np.diag([-1.0, 1.0, -1.0])
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)
    ik0 = planner.solve_ik(
        [PoseConstraint(ee, start_xyz + np.array([0.0, 0.0, 0.18]), down)],
        seed=seed, margin=0.002, world_margin=0.02,
    )
    assert ik0.success, ik0.reason
    q_start = ik0.positions

    tcp_pos_local = np.array([0.0, 0.0, 0.08], dtype=np.float64)
    tcp_rot_local = Rotation.from_euler("z", 0.3).as_matrix()

    def eval_tcp(q_arr):
        lp, lr = world.link_pose(q_arr, ee)
        if lp.ndim == 1:
            return lp + lr @ tcp_pos_local, lr @ tcp_rot_local
        return lp + np.einsum("nij,j->ni", lr, tcp_pos_local), lr @ tcp_rot_local

    p0, r0 = eval_tcp(q_start)
    p1 = p0 + np.array([-0.08, -0.06, 0.04], dtype=np.float64)
    r1 = r0 @ Rotation.from_euler("x", 0.12).as_matrix()

    # Directed circular arc from p1 through p_via to p2 in XZ plane (radius 0.045 m), staying clear on -Y side.
    arc_c = p1 + np.array([0.0, 0.0, 0.045], dtype=np.float64)
    p_via = arc_c + np.array([-0.045, 0.0, 0.0], dtype=np.float64)
    p2 = arc_c + np.array([0.0, 0.0, 0.045], dtype=np.float64)
    r2 = r1 @ Rotation.from_euler("y", -0.10).as_matrix()

    waypoints = [
        CartesianWaypoint(position=p1, rotation=r1, motion_type="linear", blend_radius=0.0),
        CartesianWaypoint(position=p2, rotation=r2, motion_type="circular", via_position=p_via, blend_radius=0.0),
    ]

    for order in (3, 5):
        cfg = CartesianPlanConfig(
            max_step=0.015,
            max_rot_step=0.05,
            max_pos_error=1e-3,
            max_rot_error=1e-2,
            spline_order=order,
            strict_ccd=True,
            margin=0.002,
            world_margin=0.002,
        )
        res = planner.plan_cartesian_path(
            q_start,
            waypoints,
            link=ee,
            tcp_offset_position=tcp_pos_local,
            tcp_offset_rotation=tcp_rot_local,
            config=cfg,
        )
        assert res.success, f"order={order}: {res.reason}"
        assert res.trajectory is not None
        assert res.fraction == pytest.approx(1.0)
        assert res.completed_waypoints == 2
        assert res.world_version == world.version
        assert res.diagnostics.total_ms > 0.0
        assert res.diagnostics.seed_strategy == "cartesian"
        assert res.max_pos_error <= cfg.max_pos_error + 1e-6
        assert res.max_rot_error <= cfg.max_rot_error + 1e-5

        # Independent dense verification of continuous spline curve + strict CCD validation.
        ts = np.linspace(res.trajectory.times[0], res.trajectory.times[-1], 160)
        q_dense, _, _ = res.trajectory.sample(ts)
        pts, _ = eval_tcp(q_dense)
        assert np.linalg.norm(pts[0] - p0) < 1e-6
        assert np.linalg.norm(pts[-1] - p2) < cfg.max_pos_error
        passed_via = False
        for pt in pts:
            d_lin = p1 - p0
            u_lin = float(np.clip(np.dot(pt - p0, d_lin) / np.dot(d_lin, d_lin), 0.0, 1.0))
            err_lin = float(np.linalg.norm(pt - (p0 + u_lin * d_lin)))
            rel = pt - arc_c
            err_arc = abs(math.hypot(float(rel[0]), float(rel[2])) - 0.045) + abs(float(rel[1]))
            if rel[0] > 2e-3:
                err_arc += 1.0  # Must follow directed arc through -X via point
            if float(np.linalg.norm(pt - p_via)) < 0.015:
                passed_via = True
            assert min(err_lin, err_arc) <= cfg.max_pos_error + 2e-4
        assert passed_via

        ok_val, err_val = world.validate_trajectory(
            res.trajectory,
            margin=cfg.margin,
            world_margin=cfg.effective_world_margin,
            strict_ccd=True,
        )
        assert ok_val, err_val


def test_cartesian_sharp_corner_vs_blend_and_coarse_spline_refinement(simple_snapshot, panda_snapshot):
    """Verify sharp-corner stop vs bounded corner blend, and continuous spline refinement when coarse knots bow off line."""
    # 1. Sharp vs blended 90-degree corner on simple_snapshot prismatic XY tip.
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    tip = ("planning", "left_tip")
    q_start = np.array([-0.55, 0.30, 0.0], dtype=np.float64)
    p0, _ = world.link_pose(q_start, tip)
    p_corner = p0 + np.array([0.25, 0.0, 0.0])
    p_end = p_corner + np.array([0.0, 0.25, 0.0])

    res_sharp = planner.plan_cartesian_path(
        q_start,
        [CartesianWaypoint(p_corner, blend_radius=0.0), CartesianWaypoint(p_end, blend_radius=0.0)],
        link=tip,
        config=CartesianPlanConfig(max_step=0.05, max_pos_error=1e-3, spline_order=5),
    )
    assert res_sharp.success, res_sharp.reason
    assert res_sharp.trajectory is not None
    knot_pts, _ = world.link_pose(res_sharp.trajectory.positions, tip)
    corner_idx = int(np.argmin(np.linalg.norm(knot_pts - p_corner[None, :], axis=-1)))
    assert 0 < corner_idx < res_sharp.trajectory.num_waypoints - 1
    assert np.linalg.norm(res_sharp.trajectory.velocities[corner_idx]) < 1e-12
    assert np.linalg.norm(res_sharp.trajectory.accelerations[corner_idx]) < 1e-12

    res_blend = planner.plan_cartesian_path(
        q_start,
        [CartesianWaypoint(p_corner, blend_radius=0.06), CartesianWaypoint(p_end, blend_radius=0.0)],
        link=tip,
        config=CartesianPlanConfig(max_step=0.03, max_pos_error=1e-3, spline_order=5),
    )
    assert res_blend.success, res_blend.reason
    assert res_blend.trajectory is not None
    ts = np.linspace(res_blend.trajectory.times[0], res_blend.trajectory.times[-1], 120)
    qs, vs, _ = res_blend.trajectory.sample(ts)
    pts, _ = world.link_pose(qs, tip)
    dists_to_corner = np.linalg.norm(pts - p_corner[None, :], axis=-1)
    min_i = int(np.argmin(dists_to_corner))
    assert 0.005 < float(dists_to_corner[min_i]) <= 0.06
    assert float(np.linalg.norm(vs[min_i])) > 1e-3

    # 2. Coarse max_step on 7-DOF Panda: raw 2-knot joint chord bows off straight line,
    # planner must catch and subdivide so actual spline stays within max_pos_error=1e-3 everywhere.
    psnap, (pstart_xyz, _, _) = panda_snapshot
    mounts = (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    pworld = PlanningWorld.from_snapshot(
        psnap, {"panda": "panda_link0"},
        ignored_link_pairs=[(("panda", a), ("panda", b)) for a, b in mounts],
    )
    pplanner = MotionPlanner(pworld, backend="coal")
    ee = ("panda", "panda_hand")
    down = np.diag([-1.0, 1.0, -1.0])
    pseed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)
    pik = pplanner.solve_ik(
        [PoseConstraint(ee, pstart_xyz + np.array([0.0, 0.0, 0.18]), down)],
        seed=pseed, margin=0.002, world_margin=0.02,
    )
    assert pik.success, pik.reason
    pq0 = pik.positions
    pp0, pr0 = pworld.link_pose(pq0, ee)
    pp1 = pp0 + np.array([-0.14, -0.06, 0.08], dtype=np.float64)
    pres = pplanner.plan_cartesian_path(
        pq0,
        [CartesianWaypoint(pp1, rotation=pr0)],
        link=ee,
        config=CartesianPlanConfig(max_step=0.5, max_pos_error=1e-3, max_rot_error=1e-2, max_subdivision_depth=6),
    )
    assert pres.success, pres.reason
    assert pres.trajectory is not None
    assert pres.trajectory.num_waypoints > 2
    assert pres.max_pos_error <= 1e-3 + 1e-6

    # 3. hold_orientation=True locks start TCP orientation across position-only waypoints on Panda.
    pres_hold = pplanner.plan_cartesian_path(
        pq0,
        [CartesianWaypoint(pp1)],
        link=ee,
        config=CartesianPlanConfig(max_step=0.03, max_pos_error=1e-3, max_rot_error=5e-3, hold_orientation=True),
    )
    assert pres_hold.success, pres_hold.reason
    assert pres_hold.trajectory is not None
    ts_h = np.linspace(pres_hold.trajectory.times[0], pres_hold.trajectory.times[-1], 60)
    qh, _, _ = pres_hold.trajectory.sample(ts_h)
    _, rots_h = pworld.link_pose(qh, ee)
    for r_i in rots_h:
        ang = float(np.linalg.norm(Rotation.from_matrix(pr0.T @ r_i).as_rotvec()))
        assert ang <= 5e-3 + 1e-5


def test_cartesian_obstacle_partial_fraction_jump_and_invalid_arcs(simple_snapshot):
    """Obstacle blocking mid-path yields monotone verified partial prefix; strict jump & degenerate arcs enforced."""
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    tip = ("planning", "left_tip")

    # Path straight into the static obstacle at (0, -0.06, 0.5) with half-extents (0.16, 0.15, 0.15).
    q_start = np.array([0.0, 0.45, 0.0], dtype=np.float64)
    p0, _ = world.link_pose(q_start, tip)
    p_blocked = p0 + np.array([0.0, -0.55, 0.0])

    cfg = CartesianPlanConfig(
        max_step=0.02,
        max_pos_error=1e-3,
        avoid_collisions=True,
        margin=0.002,
        world_margin=0.005,
        strict_ccd=True,
    )
    res = planner.plan_cartesian_path(q_start, [CartesianWaypoint(p_blocked)], link=tip, config=cfg)
    assert not res.success
    assert res.trajectory is not None
    assert 0.1 < res.fraction < 0.85
    assert res.completed_waypoints == 0
    assert res.reason is not None and ("collision" in res.reason.lower() or "clearance" in res.reason.lower())

    # Partial prefix must itself be 100% executable under strict_ccd!
    ok_val, err_val = world.validate_trajectory(
        res.trajectory,
        margin=cfg.margin,
        world_margin=cfg.effective_world_margin,
        strict_ccd=True,
    )
    assert ok_val, err_val

    # Prismatic jump threshold rejected when subdivision disabled, succeeds when subdivision enabled.
    p_clear = p0 + np.array([0.40, 0.0, 0.0])
    j_fail = planner.plan_cartesian_path(
        q_start,
        [CartesianWaypoint(p_clear)],
        link=tip,
        config=CartesianPlanConfig(max_step=0.40, jump_threshold_prismatic=0.10, max_subdivision_depth=0),
    )
    assert not j_fail.success
    assert j_fail.fraction == pytest.approx(0.0)
    assert j_fail.reason is not None and "jump" in j_fail.reason.lower()

    j_ok = planner.plan_cartesian_path(
        q_start,
        [CartesianWaypoint(p_clear)],
        link=tip,
        config=CartesianPlanConfig(max_step=0.40, jump_threshold_prismatic=0.10, max_subdivision_depth=4),
    )
    assert j_ok.success, j_ok.reason
    assert j_ok.fraction == pytest.approx(1.0)

    # Degenerate collinear and duplicate circular arcs raise ValueError.
    with pytest.raises(ValueError, match="collinear"):
        planner.plan_cartesian_path(
            q_start,
            [CartesianWaypoint(p0 + np.array([0.2, 0.0, 0.0]), motion_type="circular",
                               via_position=p0 + np.array([0.1, 0.0, 0.0]))],
            link=tip,
        )
    with pytest.raises(ValueError, match="distinct"):
        planner.plan_cartesian_path(
            q_start,
            [CartesianWaypoint(p0 + np.array([0.2, 0.1, 0.0]), motion_type="circular", via_position=p0)],
            link=tip,
        )


def test_cartesian_review_regressions_movec_via_blend_rot_pure_rot_and_first_seg_prefix(simple_snapshot, tmp_path):
    """Regression tests for 4 Cartesian review counterexamples:
    1. Small near-full YZ circular arc on XY-only tip cannot skip via and report success.
    2. Blended corner transitioning from constrained to free orientation still achieves specified rotation.
    3. Failed trailing pure-rotation waypoint after a free-orientation segment cannot report fraction=1 / completed=2.
    4. Collision inside the first coarse IK segment bisects along path parameter to return verified partial prefix.
    """
    # 1. Near-full 1.5 mm YZ circle on XY-only left_tip must fail (cannot reach +3 mm Z via_position).
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    tip = ("planning", "left_tip")
    q0 = np.array([-0.55, 0.45, 0.0], dtype=np.float64)
    p0, _ = world.link_pose(q0, tip)
    R = 0.0015
    center = p0 + np.array([0.0, 0.0, R])
    p_via = center + np.array([0.0, 0.0, R])
    ang_end = -0.5 * math.pi + 2.0 * math.pi - 0.15
    p_end = center + np.array([0.0, R * math.cos(ang_end), R * math.sin(ang_end)])
    res_arc = planner.plan_cartesian_path(
        q0,
        [CartesianWaypoint(p_end, motion_type="circular", via_position=p_via)],
        link=tip,
        config=CartesianPlanConfig(max_step=0.01, max_pos_error=1e-3, avoid_collisions=False),
    )
    assert not res_arc.success
    assert res_arc.fraction < 1.0
    assert res_arc.completed_waypoints == 0

    # 2. X-Y-Yaw robot: blended corner from constrained yaw=1.0 rad to free orientation must reach yaw=1.0 rad.
    xyyaw_xml = tmp_path / "xyyaw.xml"
    xyyaw_xml.write_text("""
    <mujoco model="xyyaw">
      <compiler angle="radian"/>
      <worldbody>
        <body name="base" pos="0 0 0.5">
          <body name="bx">
            <inertial pos="0 0 0" mass="0.1" diaginertia="0.01 0.01 0.01"/>
            <joint name="jx" type="slide" axis="1 0 0" range="-2 2"/>
            <body name="by">
              <inertial pos="0 0 0" mass="0.1" diaginertia="0.01 0.01 0.01"/>
              <joint name="jy" type="slide" axis="0 1 0" range="-2 2"/>
              <body name="tip">
                <joint name="jyaw" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
                <geom type="sphere" size="0.03"/>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """)
    gobot.set_project_path(str(tmp_path))
    gobot.import_mjcf_scene(str(xyyaw_xml), "res://xyyaw.jscn", name="xyyaw")
    ctx = gobot.app.context()
    ctx.set_project_path(str(tmp_path))
    ctx.load_scene("res://xyyaw.jscn")
    try:
        xyyaw_snap = ctx.compile_physics_scene_snapshot()
    finally:
        ctx.clear_scene()
    w_rot = PlanningWorld.from_snapshot(xyyaw_snap, {"xyyaw": "base"}, default_acceleration_limit=10.0)
    p_rot = MotionPlanner(w_rot, backend="coal")
    rot_tip = ("xyyaw", "tip")
    q_rot0 = np.zeros(3, dtype=np.float64)
    rp0, _ = w_rot.link_pose(q_rot0, rot_tip)
    r_target = Rotation.from_euler("z", 1.0).as_matrix()
    res_blend_rot = p_rot.plan_cartesian_path(
        q_rot0,
        [
            CartesianWaypoint(rp0 + np.array([0.4, 0.0, 0.0]), rotation=r_target, blend_radius=0.15),
            CartesianWaypoint(rp0 + np.array([0.4, 0.4, 0.0]), rotation=None, blend_radius=0.0),
        ],
        link=rot_tip,
        config=CartesianPlanConfig(max_step=0.02, max_pos_error=1e-3, max_rot_error=1e-2, avoid_collisions=False),
    )
    assert res_blend_rot.success, res_blend_rot.reason
    assert res_blend_rot.trajectory is not None
    ts = np.linspace(res_blend_rot.trajectory.times[0], res_blend_rot.trajectory.times[-1], 200)
    qs, _, _ = res_blend_rot.trajectory.sample(ts)
    assert float(np.min(np.abs(qs[:, 2] - 1.0))) <= 1e-2

    # 3. Trailing pure-rotation waypoint failing IK after a free-orientation arc must report fraction < 1 and completed=1.
    # On simple_snapshot left_tip (XY slide only, no rotation DOF), start rot is I; request free arc then target rot=Rz(0.5).
    p_arc_c = p0 + np.array([0.10, 0.0, 0.0])
    p_arc_via = p_arc_c + np.array([0.0, 0.10, 0.0])
    p_arc_end = p_arc_c + np.array([0.10, 0.0, 0.0])
    res_pure_rot = planner.plan_cartesian_path(
        q0,
        [
            CartesianWaypoint(p_arc_end, motion_type="circular", via_position=p_arc_via, rotation=None),
            CartesianWaypoint(p_arc_end, motion_type="linear", rotation=Rotation.from_euler("z", 0.5).as_matrix()),
        ],
        link=tip,
        config=CartesianPlanConfig(max_step=0.02, max_pos_error=1e-3, max_rot_error=1e-2, avoid_collisions=False),
    )
    assert not res_pure_rot.success
    assert res_pure_rot.trajectory is not None
    assert res_pure_rot.completed_waypoints == 1
    assert 0.2 < res_pure_rot.fraction < 1.0

    # 4. Single coarse 1.4 m linear segment hitting obstacle inside seg 0 (start, mid, end all collision-free)
    # must bisect inside seg 0 and return the verified partial prefix under strict_ccd=True.
    world_seg0 = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner_seg0 = MotionPlanner(world_seg0, backend="coal")
    q_s0 = np.array([-0.70, 0.45, 0.0], dtype=np.float64)
    sp0, _ = world_seg0.link_pose(q_s0, tip)
    # Thin wall at x = -0.34 (width 0.04 -> face at -0.36, sphere r=0.045 -> collides around x=-0.405, ~0.295 m from start).
    # Start x=-0.70, midpoint x=0.0, end x=+0.70 are all completely clear of the wall!
    world_seg0.add_box("thin_wall", (0.04, 0.20, 0.20), np.array([-0.34, 0.45, 0.50]))
    cfg_seg0 = CartesianPlanConfig(
        max_step=2.0,
        jump_threshold_prismatic=5.0,
        max_subdivision_depth=0,
        avoid_collisions=True,
        margin=0.002,
        world_margin=0.005,
        strict_ccd=True,
    )
    res_seg0 = planner_seg0.plan_cartesian_path(
        q_s0,
        [CartesianWaypoint(sp0 + np.array([1.40, 0.0, 0.0]))],
        link=tip,
        config=cfg_seg0,
    )
    assert not res_seg0.success
    assert res_seg0.trajectory is not None, res_seg0.reason
    assert 0.15 < res_seg0.fraction < 0.25
    assert res_seg0.completed_waypoints == 0
    ok_s0, err_s0 = world_seg0.validate_trajectory(
        res_seg0.trajectory,
        margin=cfg_seg0.margin,
        world_margin=cfg_seg0.effective_world_margin,
        strict_ccd=True,
    )
    assert ok_s0, err_s0

    # 5. P1: 180-deg hairpin reversal blend (forward 30 mm, back 30 mm, blend=6 mm) must reach ~27 mm apex for order 3 & 5.
    for order in (3, 5):
        res_hairpin = planner.plan_cartesian_path(
            q0,
            [
                CartesianWaypoint(p0 + np.array([0.030, 0.0, 0.0]), blend_radius=0.006),
                CartesianWaypoint(p0, blend_radius=0.0),
            ],
            link=tip,
            config=CartesianPlanConfig(max_step=0.01, max_pos_error=1e-3, spline_order=order, avoid_collisions=False),
        )
        assert res_hairpin.success, f"order={order}: {res_hairpin.reason}"
        assert res_hairpin.trajectory is not None
        ts_h = np.linspace(res_hairpin.trajectory.times[0], res_hairpin.trajectory.times[-1], 200)
        qh, _, _ = res_hairpin.trajectory.sample(ts_h)
        pts_h, _ = world.link_pose(qh, tip)
        max_dx = float(np.max(pts_h[:, 0] - p0[0]))
        assert abs(max_dx - 0.027) <= 1e-3, f"order={order}: hairpin apex reached {max_dx:.6f} m, expected ~0.027 m"

    # 5b. P2: 200 mm hairpin reversal with 38 mm blend and max_step=10 mm: adjacent IK knots must satisfy <= max_step.
    res_big_blend = planner.plan_cartesian_path(
        q0,
        [
            CartesianWaypoint(p0 + np.array([0.200, 0.0, 0.0]), blend_radius=0.038),
            CartesianWaypoint(p0, blend_radius=0.0),
        ],
        link=tip,
        config=CartesianPlanConfig(max_step=0.01, max_pos_error=1e-3, avoid_collisions=False),
    )
    assert res_big_blend.success, res_big_blend.reason
    assert res_big_blend.trajectory is not None
    knot_pts_bb, _ = world.link_pose(res_big_blend.trajectory.positions, tip)
    adj_dists = np.linalg.norm(np.diff(knot_pts_bb, axis=0), axis=-1)
    assert float(np.max(adj_dists)) <= 0.01 + 1e-6, f"max adjacent knot TCP spacing {float(np.max(adj_dists)):.6f} m > 0.01 m"

    # 5c. P2: Same 200 mm hairpin with tiny max_step=0.20 mm (< default 0.25 mm IK tol): actual adjacent IK TCP
    #     spacing MUST still stay <= 0.20 mm (cannot skip steps via IK fast-return and jump 0.40 mm!).
    res_fine_blend = planner.plan_cartesian_path(
        q0,
        [
            CartesianWaypoint(p0 + np.array([0.200, 0.0, 0.0]), blend_radius=0.038),
            CartesianWaypoint(p0, blend_radius=0.0),
        ],
        link=tip,
        config=CartesianPlanConfig(max_step=0.0002, max_pos_error=1e-3, avoid_collisions=False),
    )
    assert res_fine_blend.success, res_fine_blend.reason
    assert res_fine_blend.trajectory is not None
    knot_pts_fb, _ = world.link_pose(res_fine_blend.trajectory.positions, tip)
    adj_dists_fb = np.linalg.norm(np.diff(knot_pts_fb, axis=0), axis=-1)
    assert float(np.max(adj_dists_fb)) <= 0.0002 + 1e-6, (
        f"max adjacent knot TCP spacing {float(np.max(adj_dists_fb)):.6f} m > 0.0002 m"
    )

    # 6. P2: IK-stage collision exhausting max_subdivision_depth on first interval still recovers verified prefix.
    world_ikcol = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner_ikcol = MotionPlanner(world_ikcol, backend="coal")
    # Start x=-0.70, depth-4 node at x=-0.6125; box at x=-0.59, width=0.08 (face at -0.63) + sphere r=0.045 + margin 0.005
    # leaves first ~20 mm clear while covering x=-0.6125!
    world_ikcol.add_box("near_wall", (0.08, 0.20, 0.20), np.array([-0.59, 0.45, 0.50]))
    cfg_ikcol = CartesianPlanConfig(
        max_step=2.0,
        jump_threshold_prismatic=5.0,
        max_subdivision_depth=4,
        avoid_collisions=True,
        margin=0.002,
        world_margin=0.005,
        strict_ccd=True,
    )
    res_ikcol = planner_ikcol.plan_cartesian_path(
        q_s0,
        [CartesianWaypoint(sp0 + np.array([1.40, 0.0, 0.0]))],
        link=tip,
        config=cfg_ikcol,
    )
    assert not res_ikcol.success
    assert res_ikcol.trajectory is not None, res_ikcol.reason
    assert 0.005 < res_ikcol.fraction < 0.04
    ok_ikc, err_ikc = world_ikcol.validate_trajectory(
        res_ikcol.trajectory,
        margin=cfg_ikcol.margin,
        world_margin=cfg_ikcol.effective_world_margin,
        strict_ccd=True,
    )
    assert ok_ikc, err_ikc

    # 7. P2: Later unreachable waypoint IK error must NOT overwrite earlier segment-0 collision truncation reason.
    res_reason = planner_seg0.plan_cartesian_path(
        q_s0,
        [
            CartesianWaypoint(sp0 + np.array([1.40, 0.0, 0.0])),
            CartesianWaypoint(sp0 + np.array([1.40, 0.0, 0.20])),  # unreachable Z
        ],
        link=tip,
        config=cfg_seg0,
    )
    assert not res_reason.success
    assert res_reason.trajectory is not None
    assert res_reason.reason is not None and "clearance" in res_reason.reason and "thin_wall" in res_reason.reason

    # 8. P3: First waypoint equal to start pose preserves completed_waypoints=1 when second waypoint fails.
    res_wp0 = planner.plan_cartesian_path(
        q0,
        [
            CartesianWaypoint(p0),
            CartesianWaypoint(p0 + np.array([0.0, 0.0, 0.20])),  # unreachable Z
        ],
        link=tip,
        config=CartesianPlanConfig(avoid_collisions=False),
    )
    assert not res_wp0.success
    assert res_wp0.trajectory is None
    assert res_wp0.fraction == pytest.approx(0.0)
    assert res_wp0.completed_waypoints == 1


def test_constrained_global_planning_upright_cup_around_pillar_panda(panda_snapshot):
    """2.4 Acceptance test: carry an upright cup (local Z aligned with world -Z within 0.05 rad, free yaw)
    around the central pillar on 7-DOF Panda with continuous manifold + strict_ccd verification."""
    snap, (start_xyz, goal_xyz, _) = panda_snapshot
    mounts = (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    world = PlanningWorld.from_snapshot(
        snap, {"panda": "panda_link0"},
        ignored_link_pairs=[(("panda", a), ("panda", b)) for a, b in mounts],
    )
    planner = MotionPlanner(world, backend="coal")
    hand = ("panda", "panda_hand")
    down = np.diag([-1.0, 1.0, -1.0])
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)

    # Global upright-cup manifold constraint: free yaw around Z, tilt <= 0.05 rad everywhere!
    upright_cup = PoseConstraint(
        hand,
        rotation=down,
        rotation_tolerance=(0.05, 0.05, math.inf),
    )

    ik_start = planner.solve_ik(
        [PoseConstraint(hand, start_xyz, down, position_tolerance=1e-4, rotation_tolerance=(0.01, 0.01, math.inf))],
        seed=seed, margin=0.002, world_margin=0.02,
    )
    ik_goal = planner.solve_ik(
        [PoseConstraint(hand, goal_xyz, down, position_tolerance=1e-4, rotation_tolerance=(0.01, 0.01, math.inf))],
        seed=seed, margin=0.002, world_margin=0.02,
    )
    assert ik_start.success and ik_goal.success

    # 1. Verify existing interior-only PathConstraint semantics are untouched (does NOT reject out-of-manifold endpoints
    # when not passed in manifold_constraints), while manifold_constraints rejects an out-of-manifold start!
    q_tilted = ik_start.positions.copy()
    q_tilted[5] = float(np.clip(q_tilted[5] + 0.5, world.lower_limits[5], world.upper_limits[5]))
    bad_m = planner.plan(MotionPlanRequest(
        start=q_tilted,
        goal=ik_goal.positions,
        manifold_constraints=[upright_cup],
        config=SolverConfig(waypoints=12, margin=0.002, world_margin=0.015),
    ))
    assert not bad_m.success
    assert bad_m.reason is not None and "manifold" in bad_m.reason.lower()

    # 2. Plan globally around the central pillar keeping the cup continuously upright (quintic C^2 + strict_ccd)!
    res = planner.plan(MotionPlanRequest(
        start=ik_start.positions,
        goal=ik_goal.positions,
        manifold_constraints=[upright_cup],
        config=SolverConfig(
            waypoints=16,
            margin=0.002,
            world_margin=0.015,
            spline_order=5,
            strict_ccd=True,
            stop_at_endpoints=True,
            rrt_timeout_s=2.5,
        ),
    ))
    assert res.success, res.reason
    assert res.trajectory is not None
    assert res.world_version == world.version

    # Dense independent check: cup orientation tilt stays <= 0.05 rad at every instant along the retimed spline!
    ts = np.linspace(res.trajectory.times[0], res.trajectory.times[-1], 200)
    q_dense, _, _ = res.trajectory.sample(ts)
    _, rots = world.link_pose(q_dense, hand)
    cos_vals = np.clip(np.einsum("ni,i->n", rots[:, :, 2], down[:, 2]), -1.0, 1.0)
    tilts = np.arccos(cos_vals)
    assert float(np.max(tilts)) <= 0.05 + 1e-4, f"max cup tilt {float(np.max(tilts)):.5f} rad > 0.05 rad"

    # Independent atomic validate_trajectory (bounds + strict_ccd + continuous manifold)!
    ok_val, err_val = world.validate_trajectory(
        res.trajectory,
        margin=0.002,
        world_margin=0.015,
        strict_ccd=True,
        manifold_constraints=[upright_cup],
    )
    assert ok_val, err_val

    # 3. Counterexample: spline whose endpoints are upright (tilt == 0) but mid-segment tilts > 0.05 rad MUST be rejected!
    v_bad = np.zeros((2, world.num_joints), dtype=np.float64)
    v_bad[0, 5] = 1.6
    v_bad[1, 5] = -1.6
    bad_spline = Trajectory(
        times=np.array([0.0, 1.0], dtype=np.float64),
        positions=np.vstack([ik_start.positions, ik_start.positions]),
        velocities=v_bad,
        accelerations=np.zeros((2, world.num_joints), dtype=np.float64),
        spline_order=5,
    )
    ok_bad, err_bad = world.validate_trajectory(
        bad_spline,
        margin=0.0,
        world_margin=0.0,
        velocity_scale=1e3,
        acceleration_scale=1e3,
        jerk_scale=1e4,
        manifold_constraints=[upright_cup],
    )
    assert not ok_bad
    assert err_bad is not None and "manifold" in err_bad.lower()


def test_manifold_review_regressions_positional_args_batch_warp_snapshot_free_pi_and_tiny_tol(simple_snapshot, panda_snapshot):
    """Regression tests for all 9 review findings on 2.4 constrained global planning."""
    # 1. P2 #8: MotionPlanRequest positional arguments keep exact pre-2.4 meaning (seed is 5th arg!).
    seed_arr = np.zeros((8, 3), dtype=np.float64)
    req_pos = MotionPlanRequest(np.zeros(3), np.zeros(3), None, (), seed_arr)
    assert req_pos.seed is seed_arr
    assert req_pos.manifold_constraints == ()

    # 2. P1 #1 & #3 & P2 #9: Unreachable interior waypoint_target cannot be bypassed by raw CBiRRT;
    #    identical start==goal succeeds; tiny tolerance 1e-10 is never silently relaxed to 1e-9.
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    tip = ("planning", "left_tip")
    q_clear = np.array([-0.55, 0.45, 0.0], dtype=np.float64)
    p_clear, _ = world.link_pose(q_clear, tip)
    plane_z = PoseConstraint(tip, position=p_clear, position_tolerance=(math.inf, math.inf, 1e-3))

    res_same = planner.plan(MotionPlanRequest(
        start=q_clear,
        goal=q_clear,
        manifold_constraints=[plane_z],
        config=SolverConfig(waypoints=8, margin=0.002, world_margin=0.005),
    ))
    assert res_same.success, res_same.reason
    assert res_same.trajectory is not None and res_same.trajectory.num_waypoints >= 2

    # Tiny tolerance 1e-10 violated by 5e-10 must be rejected by validate_trajectory!
    tiny_c = PoseConstraint(tip, position=p_clear + np.array([5e-10, 0.0, 0.0]), position_tolerance=1e-10)
    ok_tiny, _ = world.validate_trajectory(
        np.vstack([q_clear, q_clear]),
        margin=0.0,
        world_margin=0.0,
        manifold_constraints=[tiny_c],
    )
    assert not ok_tiny

    # 3. P2 #7: Rotating right_tip freely across pi around Z with free_count==2 (X constrained, Y/Z free) passes!
    rtip = ("planning", "right_tip")
    free_yz = PoseConstraint(rtip, rotation=np.eye(3), rotation_tolerance=(0.05, math.inf, math.inf))
    q_a = np.array([-0.55, 0.45, 2.9], dtype=np.float64)
    q_b = np.array([-0.55, 0.45, 3.3], dtype=np.float64)
    t_pi = Trajectory(
        times=np.array([0.0, 1.0]),
        positions=np.vstack([q_a, q_b]),
        velocities=np.zeros((2, 3)),
        accelerations=np.zeros((2, 3)),
        spline_order=3,
    )
    ok_pi, err_pi = world.validate_trajectory(
        t_pi, margin=0.0, world_margin=0.0, manifold_constraints=[free_yz],
    )
    assert ok_pi, err_pi

    # 4. P2 #4 & #6: Batch plan on Panda with upright manifold_constraints produces finite positions rows
    #    even if mid-segment refinement increases knot count, and plan_with_snapshot pins world_version!
    psnap, (start_xyz, goal_xyz, _) = panda_snapshot
    mounts = (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    pworld = PlanningWorld.from_snapshot(
        psnap, {"panda": "panda_link0"},
        ignored_link_pairs=[(("panda", a), ("panda", b)) for a, b in mounts],
    )
    pplanner = MotionPlanner(pworld, backend="coal")
    hand = ("panda", "panda_hand")
    down = np.diag([-1.0, 1.0, -1.0])
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)
    upright = PoseConstraint(hand, rotation=down, rotation_tolerance=(0.05, 0.05, math.inf))
    ik_s = pplanner.solve_ik(
        [PoseConstraint(hand, start_xyz, down, position_tolerance=1e-4, rotation_tolerance=(0.01, 0.01, math.inf))],
        seed=seed, margin=0.002, world_margin=0.02,
    )
    ik_g = pplanner.solve_ik(
        [PoseConstraint(hand, goal_xyz, down, position_tolerance=1e-4, rotation_tolerance=(0.01, 0.01, math.inf))],
        seed=seed, margin=0.002, world_margin=0.02,
    )
    assert ik_s.success and ik_g.success

    req_b = MotionPlanRequest(
        start=ik_s.positions,
        goal=ik_g.positions,
        manifold_constraints=[upright],
        config=SolverConfig(waypoints=12, margin=0.002, world_margin=0.015, rrt_timeout_s=2.0),
    )
    batch = pplanner.plan_batch([req_b])
    assert batch.success[0], batch.reasons[0]
    assert batch.results[0].positions is not None
    assert batch.positions.shape == (1, batch.results[0].positions.shape[0], pworld.num_joints)
    assert np.isfinite(batch.positions[0]).all()
    assert batch.results[0].waypoint_indices is not None

    # 5. Review Round 2 P1: plan_batch with waypoints=2 around a blocking box MUST preserve ALL verified
    #    obstacle-avoidance knots in batch.positions[0] so validating batch.positions[0] as a polyline passes!
    w_box = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    w_box.add_box("mid_blocker", (0.20, 0.20, 0.40), np.array([0.0, 0.45, 0.50]))
    pl_box = MotionPlanner(w_box, backend="coal")
    q_left = np.array([-0.55, 0.45, 0.0], dtype=np.float64)
    q_right = np.array([0.55, 0.45, 0.0], dtype=np.float64)
    p_left, _ = w_box.link_pose(q_left, tip)
    box_plane_z = PoseConstraint(tip, position=p_left, position_tolerance=(math.inf, math.inf, 1e-3))

    req_coarse = MotionPlanRequest(
        start=q_left,
        goal=q_right,
        manifold_constraints=[box_plane_z],
        config=SolverConfig(
            waypoints=2, margin=0.002, world_margin=0.005,
            rrt_step_size=0.15, rrt_timeout_s=2.0, strict_ccd=True,
        ),
    )
    req_same_b = MotionPlanRequest(
        start=q_left,
        goal=q_left,
        manifold_constraints=[box_plane_z],
        config=SolverConfig(waypoints=2, margin=0.002, world_margin=0.005),
    )
    batch_detour = pl_box.plan_batch([req_coarse, req_same_b])
    assert batch_detour.success[0] and batch_detour.success[1], batch_detour.reasons
    assert batch_detour.results[0].trajectory is not None
    n_detour = batch_detour.results[0].trajectory.num_waypoints
    assert n_detour > 2
    assert batch_detour.positions.shape == (2, n_detour, w_box.num_joints)
    assert np.allclose(batch_detour.positions[0], batch_detour.results[0].positions)
    ok_bp, err_bp = w_box.validate_trajectory(
        batch_detour.positions[0],
        margin=0.002,
        world_margin=0.005,
        manifold_constraints=[box_plane_z],
    )
    assert ok_bp, err_bp
    ok_bp1, err_bp1 = w_box.validate_trajectory(
        batch_detour.positions[1],
        margin=0.002,
        world_margin=0.005,
        manifold_constraints=[box_plane_z],
    )
    assert ok_bp1, err_bp1

    # Also verify multi-seed (num_seeds=4) with waypoints=2 retains dense CBiRRT fallback and succeeds!
    res_ms = pl_box.plan(MotionPlanRequest(
        start=q_left,
        goal=q_right,
        manifold_constraints=[box_plane_z],
        config=SolverConfig(
            waypoints=2, num_seeds=4, margin=0.002, world_margin=0.005,
            rrt_step_size=0.15, rrt_timeout_s=2.0, strict_ccd=True,
        ),
    ))
    assert res_ms.success, res_ms.reason
    assert res_ms.trajectory is not None and res_ms.trajectory.num_waypoints > 2
    np.testing.assert_array_equal(res_ms.waypoint_indices, [0, res_ms.trajectory.num_waypoints - 1])
    np.testing.assert_allclose(res_ms.positions[res_ms.waypoint_indices], [q_left, q_right])

    # 6. Review Round 2 P2: Continuous manifold check MUST reject a spline slightly over tolerance (1.0003 * tol)!
    peak_over = 1e-3 * 1.0003
    v_over = np.zeros((2, 3), dtype=np.float64)
    v_over[0, 0] = 4.0 * peak_over
    v_over[1, 0] = -4.0 * peak_over
    t_over = Trajectory(
        times=np.array([0.0, 1.0]),
        positions=np.vstack([q_clear, q_clear]),
        velocities=v_over,
        accelerations=np.zeros((2, 3)),
        spline_order=3,
    )
    plane_x = PoseConstraint(tip, position=p_clear, position_tolerance=(1e-3, math.inf, math.inf))
    ok_over, _ = world.validate_trajectory(
        t_over, margin=0.0, world_margin=0.0, manifold_constraints=[plane_x],
    )
    assert not ok_over

    # 7. Review Round 2 P3: Zero tolerance in manifold_constraints is explicitly rejected at Python entry points!
    zero_pos_c = PoseConstraint(tip, position=p_clear, position_tolerance=0.0)
    zero_rot_c = PoseConstraint(rtip, rotation=np.eye(3), rotation_tolerance=(0.05, 0.0, math.inf))
    with pytest.raises(ValueError, match="zero tolerance"):
        MotionPlanRequest(start=q_clear, goal=q_clear, manifold_constraints=[zero_pos_c])
    with pytest.raises(ValueError, match="zero tolerance"):
        MotionPlanRequest(start=q_clear, goal=q_clear, manifold_constraints=[zero_rot_c])
    with pytest.raises(ValueError, match="zero tolerance"):
        world.validate_trajectory(np.vstack([q_clear, q_clear]), manifold_constraints=[zero_pos_c])

    # Verify pinned snapshot isolation via _plan_warp_single(req, snap=pinned) after world mutates!
    pinned = pworld._native.snapshot()
    pinned_ver = int(pinned.version)
    pworld.add_box("later_blocker", (0.1, 0.1, 0.1), np.array([0.0, 0.0, 5.0]))
    assert pworld.version > pinned_ver
    res_pinned = pplanner._plan_warp_single(req_b, snap=pinned)
    assert res_pinned.success, res_pinned.reason
    assert res_pinned.world_version == pinned_ver


def test_mixed_batch_keeps_spline_knot_indices(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world)
    start = np.array([-.7, .4, 0.])
    goal = np.array([.7, .4, 0.])
    via = np.array([0., .55, 0.])
    batch = planner.plan_batch([
        MotionPlanRequest(start, goal, waypoint_targets={1: via}, config=SolverConfig(waypoints=3)),
        MotionPlanRequest(start, start, config=SolverConfig(waypoints=7)),
    ])
    assert batch.success.all(), batch.reasons
    row = batch.results[0]
    np.testing.assert_array_equal(batch.positions[0, :3], row.trajectory.positions)
    np.testing.assert_array_equal(batch.positions[0, 3:], np.tile(goal, (4, 1)))
    np.testing.assert_allclose(batch.positions[0, row.waypoint_indices[1]], via)
    assert world.validate_trajectory(row.trajectory, strict_ccd=True)[0]


def test_manifold_free_slide_and_allowed_near_antipodal_pose(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world)
    start = np.array([-.7, .4, 0.])
    goal = np.array([.7, .4, 0.])
    tip = ("planning", "left_tip")
    p, _ = world.link_pose(start, tip)
    plane = PoseConstraint(tip, position=p, position_tolerance=(math.inf, math.inf, .0001))
    for count in (2, 32):
        valid, reason = world.validate_trajectory(np.linspace(start, goal, count), manifold_constraints=[plane])
        assert valid, reason

    arm = ("planning", "right_arm")
    tol = math.radians(179.5)
    rotation = PoseConstraint(arm, rotation=np.eye(3), rotation_tolerance=(math.inf, tol, tol))
    for angle, expected in [(178., True), (179., True), (179.9, False), (180., False)]:
        q = start.copy()
        q[2] = math.radians(angle)
        valid, reason = world.validate_trajectory(np.stack([q, q]), manifold_constraints=[rotation])
        assert valid == expected, reason
        result = planner.plan(MotionPlanRequest(q, q, manifold_constraints=[rotation], config=SolverConfig(waypoints=2)))
        assert result.success == expected, result.reason


def test_voxel_esdf_occupancy_point_cloud_and_custom_esdf_api(simple_snapshot):
    """Phase 3.1: CPU 3D ESDF APIs (occupancy grid, point cloud, custom ESDF), automatic & custom link spheres,
    ESDF-only SQP/IK/Cartesian/CCD collision avoidance, ACM override, and scene-sync preservation."""
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    # Remove any static Coal obstacles so collision avoidance is driven purely by the ESDF.
    for sname in list(world._native.shape_names()):
        if not sname.startswith("planning/"):
            world.remove_obstacle(sname)
    assert not world.has_esdf
    assert world.esdf_info is None
    auto_spheres = world.link_spheres()
    assert len(auto_spheres) >= 2

    v0 = world.version
    world.clear_esdf()
    assert world.version == v0  # no-op clear_esdf does not bump version

    # 1. Occupancy grid ESDF: exact distance & analytic trilinear gradient check.
    occ = np.zeros((25, 25, 15), dtype=np.uint8)
    origin = np.array([-0.625, -0.05, 0.15], dtype=np.float64)
    res = 0.05
    # Place a blocking voxel pillar around x in [-0.125, +0.125], y in [0.35, 0.55], z in [0.15, 0.90].
    occ[10:15, 8:12, :] = 1
    world.set_occupancy_grid(occ, origin, res)
    assert world.has_esdf
    assert world.version == v0 + 1
    info = world.esdf_info
    assert info is not None and info["shape"] == (25, 25, 15) and not info["is_empty"]

    probe = np.array([0.23, 0.44, 0.52], dtype=np.float64)
    d_val, g_val = world.query_esdf(probe, return_gradient=True)
    eps = 1e-5
    for a in range(3):
        dp = np.zeros(3)
        dp[a] = eps
        fd = (world.query_esdf(probe + dp) - world.query_esdf(probe - dp)) / (2.0 * eps)
        assert abs(g_val[a] - fd) < 1e-5

    # 2. Straight chord across the ESDF pillar is rejected by validate_trajectory (even with substeps=1 via CCD!).
    planner = MotionPlanner(world, backend="coal")
    q_start = np.array([-0.55, 0.45, 0.0], dtype=np.float64)
    q_goal = np.array([0.55, 0.45, 0.0], dtype=np.float64)
    ok_bad, err_bad = world.validate_trajectory(
        np.vstack([q_start, q_goal]),
        margin=0.002,
        world_margin=0.01,
        collision_substeps=1,
        strict_ccd=True,
    )
    assert not ok_bad and err_bad is not None and "esdf" in err_bad.lower()

    # 3. MotionPlanner plans a smooth detour around the ESDF pillar (quintic + strict_ccd)!
    plan_res = planner.plan(MotionPlanRequest(
        start=q_start,
        goal=q_goal,
        config=SolverConfig(waypoints=14, margin=0.002, world_margin=0.015, spline_order=5, strict_ccd=True),
    ))
    assert plan_res.success, plan_res.reason
    assert plan_res.trajectory is not None
    assert plan_res.world_version == world.version
    ok_v, err_v = world.validate_trajectory(plan_res.trajectory, margin=0.002, world_margin=0.015, strict_ccd=True)
    assert ok_v, err_v
    ts = np.linspace(plan_res.trajectory.times[0], plan_res.trajectory.times[-1], 80)
    q_dense, _, _ = plan_res.trajectory.sample(ts)
    assert float(world.esdf_distances(q_dense).min()) >= 0.015 - 1e-4

    # 4. Cartesian path planner stops cleanly before the ESDF pillar and recovers a verified partial prefix!
    tip = ("planning", "left_tip")
    p_start, _ = world.link_pose(q_start, tip)
    p_goal, _ = world.link_pose(q_goal, tip)
    cart_res = planner.plan_cartesian_path(
        q_start,
        [CartesianWaypoint(p_goal)],
        link=tip,
        config=CartesianPlanConfig(max_step=0.05, avoid_collisions=True, world_margin=0.01, strict_ccd=True),
    )
    assert not cart_res.success
    assert cart_res.trajectory is not None
    assert 0.1 < cart_res.fraction < 0.6
    ok_c, err_c = world.validate_trajectory(cart_res.trajectory, margin=0.002, world_margin=0.01, strict_ccd=True)
    assert ok_c, err_c

    # 5. Custom ESDF & custom link spheres override + ACM disable + sync_from_snapshot preserves ESDF!
    custom_sdf = np.full((5, 5, 5), 0.5, dtype=np.float64)
    world.set_esdf(custom_sdf, origin=(-1.0, -1.0, 0.0), resolution=0.5)
    assert world.has_esdf
    assert world.query_esdf(np.array([0.0, 0.0, 0.5])) == pytest.approx(0.5, abs=1e-5)

    world.set_link_spheres(tip, [([0.0, 0.0, 0.0], 0.08)])
    tip_spheres = world.link_spheres(tip)
    assert len(tip_spheres) == 1 and tip_spheres[0].radius == pytest.approx(0.08)
    world.clear_link_spheres(tip)
    assert len(world.link_spheres(tip)) >= 1

    # ACM disables ESDF checks on left_tip.
    n_before = len(world.link_spheres(esdf_only=True))
    world.set_collision_enabled(tip, "esdf", False)
    assert len(world.link_spheres(esdf_only=True)) < n_before
    world.set_collision_enabled(tip, "esdf", True)
    assert len(world.link_spheres(esdf_only=True)) == n_before

    # Point cloud with empty array clears obstacles without crashing.
    world.set_point_cloud(np.empty((0, 3), dtype=np.float64), resolution=0.05)
    assert not world.has_esdf
    assert np.isinf(world.query_esdf(np.array([0.0, 0.0, 0.5])))
    world.clear_esdf()
    assert world.esdf_info is None


def test_panda_point_cloud_esdf_obstacle_avoidance_and_speed(panda_snapshot):
    """Phase 3.1 Acceptance: 7-DOF Panda avoids a 3D point-cloud pillar via C++ ESDF + auto link sphere-cover."""
    snap, (start_xyz, goal_xyz, _) = panda_snapshot
    mounts = (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    world = PlanningWorld.from_snapshot(
        snap, {"panda": "panda_link0"},
        ignored_link_pairs=[(("panda", a), ("panda", b)) for a, b in mounts],
    )
    # Remove the static Coal pillar obstacle and replace it with a dense 3D point cloud of the pillar!
    pillar_names = [n for n in world._native.shape_names() if "pillar" in n.lower() or "obstacle" in n.lower()]
    for pname in pillar_names:
        world.remove_obstacle(pname)
    # Disable ESDF on panda_link0 (bolted to the table) just like a real perception pipeline.
    world.set_collision_enabled(("panda", "panda_link0"), "esdf", False)

    # Sample a dense 3D point cloud on the central pillar between start_xyz and goal_xyz.
    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    xs = np.linspace(mid_xy[0] - 0.04, mid_xy[0] + 0.04, 6)
    ys = np.linspace(mid_xy[1] - 0.04, mid_xy[1] + 0.04, 6)
    zs = np.linspace(0.15, 0.70, 22)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    cloud = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

    t0 = perf_counter()
    world.set_point_cloud(cloud, resolution=0.025, padding=0.25, point_radius=0.005)
    esdf_build_ms = (perf_counter() - t0) * 1000.0
    assert world.has_esdf
    assert esdf_build_ms < 250.0, f"point cloud ESDF build took {esdf_build_ms:.1f} ms"
    assert len(world.link_spheres(esdf_only=True)) >= 8

    planner = MotionPlanner(world, backend="coal")
    hand = ("panda", "panda_hand")
    down = np.diag([-1.0, 1.0, -1.0])
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)

    ik_s = planner.solve_ik(
        [PoseConstraint(hand, start_xyz, down, position_tolerance=1e-4, rotation_tolerance=1e-2)],
        seed=seed, margin=0.002, world_margin=0.015,
    )
    ik_g = planner.solve_ik(
        [PoseConstraint(hand, goal_xyz, down, position_tolerance=1e-4, rotation_tolerance=1e-2)],
        seed=seed, margin=0.002, world_margin=0.015,
    )
    assert ik_s.success and ik_g.success, (ik_s.reason, ik_g.reason)

    # Plan around the point-cloud pillar with quintic C^2 spline + strict_ccd!
    res = planner.plan(MotionPlanRequest(
        start=ik_s.positions,
        goal=ik_g.positions,
        config=SolverConfig(
            waypoints=16,
            margin=0.002,
            world_margin=0.015,
            spline_order=5,
            strict_ccd=True,
            rrt_timeout_s=2.0,
        ),
    ))
    assert res.success, res.reason
    assert res.trajectory is not None
    ok_v, err_v = world.validate_trajectory(res.trajectory, margin=0.002, world_margin=0.015, strict_ccd=True)
    assert ok_v, err_v

    ts = np.linspace(res.trajectory.times[0], res.trajectory.times[-1], 100)
    q_dense, _, _ = res.trajectory.sample(ts)
    min_esdf_clear = float(world.esdf_distances(q_dense).min())
    assert min_esdf_clear >= 0.015 - 1e-4, f"min sphere ESDF clearance {min_esdf_clear:.5f} m < 0.015 m"

    # Benchmark 64^3 CPU 3D EDT speed (should be well under 50 ms on multi-core CPU).
    occ64 = np.zeros((64, 64, 64), dtype=np.uint8)
    occ64[28:36, 28:36, 10:54] = 1
    t1 = perf_counter()
    world.set_occupancy_grid(occ64, origin=(-1.0, -1.0, 0.0), resolution=0.03)
    edt64_ms = (perf_counter() - t1) * 1000.0
    assert edt64_ms < 200.0, f"64^3 3D EDT took {edt64_ms:.1f} ms"


def test_esdf_corner_clearance_and_partial_collision_group(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    q_safe = np.array([-.4, .4, 0.])
    q_corner = np.array([.299, .299, 0.])
    tip = ("planning", "left_tip")
    p, _ = world.link_pose(q_corner, tip)
    occ = np.zeros((5, 5, 5), dtype=np.uint8)
    occ[2, 2, 2] = 1
    world.set_occupancy_grid(occ, p - .299, .1)
    # Each coordinate is 1 mm inside the occupied voxel. The tip sphere has radius 45 mm.
    assert world.query_esdf(p) > .045
    assert world.esdf_distances(q_corner).min() < 0
    ok, reason = world.validate_trajectory(np.stack([q_safe, q_corner]), margin=0, strict_ccd=True)
    assert not ok and "ESDF" in reason

    snap = world._native.snapshot()
    q = np.stack([q_safe, q_safe, q_corner])
    margins = np.zeros(snap.num_pairs)
    rows, ids, _, _, frames, groups_ok, _ = snap.eval_collision_rows(q, margins, margins, 0., True, 2, True)
    np.testing.assert_array_equal(groups_ok, [True, False])
    # The CPU ESDF fallback must also work through the public Warp evaluator.
    warp = object.__new__(MuJoCoWarpBackend)
    warp.world = world
    warp_rows = warp.eval_rows(q, margins, margins, 0., True, 2, True, snap=snap)
    np.testing.assert_array_equal(warp_rows.seg_ok, groups_ok)
    assert (warp_rows.pair_ids < 0).any()
    hit = snap.first_violation_continuous(q, 1, frames, margins, verify=True, strict=True)
    assert hit is not None and hit[2] < 0
    esdf_hits = ids < 0
    assert esdf_hits.any()
    with pytest.raises(ValueError, match="Coal pair"):
        snap.query_distances_indexed(frames, rows[esdf_hits], ids[esdf_hits], False)

    assert world.esdf_distances(np.empty((0, 2, 3))).shape == (0, 2, len(world.link_spheres(esdf_only=True)))
    with pytest.raises(ValueError):
        world.esdf_distances(np.zeros(6))
    with pytest.raises(ValueError):
        world.query_esdf([np.nan, 0, 0])
    v = world.version
    with pytest.raises(ValueError, match="safety limit"):
        world.set_point_cloud([], .1, shape=(1 << 22,) * 3)
    with pytest.raises(ValueError, match="float"):
        world.set_esdf(np.full((2, 2, 2), 1e100), (0, 0, 0), .1)
    assert world.version == v

    # A supplied field with slope four crosses zero 2 cm from the tip center.
    # The 4.5 cm sphere intersects that plane even though the raw value is 8 cm.
    h = .01
    values = np.broadcast_to((4 * (np.arange(11) - 5) * h)[:, None, None], (11, 3, 3))
    world.set_esdf(values, p - [7.5 * h, 1.5 * h, 1.5 * h], h)
    assert world.query_esdf(p) == pytest.approx(.08)
    assert world.esdf_distances(q_corner).min() < 0
    ok, reason = world.validate_trajectory(np.stack([q_corner, q_corner]), margin=0, strict_ccd=True)
    assert not ok and "ESDF" in reason


def test_esdf_attached_sphere_uses_payload_frame(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    tip = ("planning", "left_tip")
    q = np.array([-.4, .4, 0.])
    pos, rot = world.link_pose(q, tip)
    offset = np.array([.2, .15, .1])
    local_rot = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    world.add_box("payload", (.02, .02, .02), pos)
    world.attach_object("payload", tip, local_position=offset, local_rotation=local_rot)
    center = np.array([.05, 0, 0])
    world.set_link_spheres("payload", [(center, .005)])
    np.testing.assert_allclose(world.link_spheres("payload")[0].center, center)
    p = pos + rot @ (offset + local_rot @ center)
    world.set_point_cloud([p], .01)
    ok, reason = world.validate_trajectory(np.stack([q, q]), margin=0, strict_ccd=True)
    assert not ok and "payload" in reason and "ESDF" in reason
    old = world._native.snapshot()
    world.detach_object("payload", q)
    assert not world.link_spheres("payload")
    assert "payload" in [s["link_key"].removeprefix("::") for s in old.esdf_spheres()]


def test_start_boundary_retime_and_counterexamples():
    """Phase 3.2: start-velocity/acceleration retiming, exact slicing, and boundary counterexamples."""
    from gobot.planning import retime_trajectory, slice_trajectory_suffix
    from gobot.planning.retime import check_trajectory_bounds

    vmax = np.array([2.0, 2.0], dtype=np.float64)
    amax = np.array([6.0, 6.0], dtype=np.float64)
    jmax = np.array([40.0, 40.0], dtype=np.float64)
    lo = np.array([-3.0, -3.0], dtype=np.float64)
    hi = np.array([3.0, 3.0], dtype=np.float64)
    pos = np.array([[0.0, 0.0], [0.4, 0.2], [0.8, 0.5], [1.2, 0.8]], dtype=np.float64)

    # Cubic & quintic with fixed start boundary.
    v0 = np.array([0.9, -0.5], dtype=np.float64)
    a0 = np.array([1.2, -0.8], dtype=np.float64)
    traj3 = retime_trajectory(pos, vmax, amax, spline_order=3, start_velocity=v0, lower_limits=lo, upper_limits=hi)
    p0, v_eval, _ = traj3.sample(0.0)
    np.testing.assert_allclose(p0, pos[0], atol=1e-12)
    np.testing.assert_allclose(v_eval, v0, atol=1e-12)
    ok3, reason3, _ = check_trajectory_bounds(traj3, vmax, amax, lower_limits=lo, upper_limits=hi)
    assert ok3, reason3

    traj5 = retime_trajectory(
        pos, vmax, amax, jerk_limits=jmax, spline_order=5,
        start_velocity=v0, start_acceleration=a0, lower_limits=lo, upper_limits=hi,
    )
    p0_5, v0_5, a0_5 = traj5.sample(0.0)
    np.testing.assert_allclose(p0_5, pos[0], atol=1e-12)
    np.testing.assert_allclose(v0_5, v0, atol=1e-12)
    np.testing.assert_allclose(a0_5, a0, atol=1e-12)
    ok5, reason5, _ = check_trajectory_bounds(
        traj5, vmax, amax, lower_limits=lo, upper_limits=hi, jerk_limits=jmax, check_jerk=True,
    )
    assert ok5, reason5

    # Exact Hermite suffix slicing equivalence for both cubic and quintic.
    for traj in (traj3, traj5):
        t_cut = 0.42 * traj.duration
        suf = slice_trajectory_suffix(traj, t_cut)
        assert suf.times[0] == 0.0
        assert suf.duration == pytest.approx(traj.duration - t_cut, abs=1e-12)
        dts = np.linspace(0.0, suf.duration, 20)
        po, vo, ao = traj.sample(t_cut + dts)
        ps, vs, a_s = suf.sample(dts)
        np.testing.assert_allclose(ps, po, atol=1e-11)
        np.testing.assert_allclose(vs, vo, atol=1e-10)
        if traj.spline_order == 5:
            np.testing.assert_allclose(a_s, ao, atol=1e-9)

    # Counterexample 1: duplicate first waypoint (q1 == q0) with non-zero start_velocity must preserve v0.
    dup = np.array([[0.0, 0.0], [0.0, 0.0], [0.5, 0.3]], dtype=np.float64)
    traj_dup = retime_trajectory(dup, vmax, amax, spline_order=3, start_velocity=v0, lower_limits=lo, upper_limits=hi)
    np.testing.assert_allclose(traj_dup.sample(0.0)[1], v0, atol=1e-12)
    ok_dup, reason_dup, _ = check_trajectory_bounds(traj_dup, vmax, amax, lower_limits=lo, upper_limits=hi)
    assert ok_dup, reason_dup

    # Counterexample 2: start_acceleration on spline_order == 3 must raise ValueError.
    with pytest.raises(ValueError, match="spline_order == 5"):
        retime_trajectory(pos, vmax, amax, spline_order=3, start_velocity=v0, start_acceleration=a0)
    with pytest.raises(ValueError, match="spline_order == 5"):
        MotionPlanRequest(
            start=pos[0], goal=pos[-1], start_velocity=v0, start_acceleration=a0,
            config=SolverConfig(spline_order=3),
        )

    # Counterexample 3: deterministic infeasible quintic boundary (v0 == +vmax, a0 > 0) must fail bounds check.
    v_lim = np.array([2.0, 0.0], dtype=np.float64)
    a_pos = np.array([1.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="velocity limit"):
        retime_trajectory(pos, vmax, amax, jerk_limits=jmax, spline_order=5,
                          start_velocity=v_lim, start_acceleration=a_pos, lower_limits=lo, upper_limits=hi)


def test_fixed_dt_start_acceleration_and_locked_joint_boundary(simple_snapshot):
    """Phase 3.2: fixed-dt 1/2 a h^2 first-segment bound and locked-joint start_velocity rejection."""
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    world.define_group("xy_only", [("planning", "x"), ("planning", "y")])
    planner = MotionPlanner(world, backend="coal")

    q0 = np.array([-0.6, 0.35, 0.0], dtype=np.float64)
    qg = np.array([0.4, 0.35, 0.0], dtype=np.float64)
    h = 0.25
    v0 = np.array([0.8, 0.0, 0.0], dtype=np.float64)

    res = planner.plan(MotionPlanRequest(
        start=q0, goal=qg, start_velocity=v0,
        config=SolverConfig(waypoints=10, dt=h, stop_at_endpoints=True, margin=0.01, world_margin=0.01),
    ))
    assert res.success, res.reason
    assert res.trajectory is not None
    p_s, v_s, _ = res.trajectory.sample(0.0)
    np.testing.assert_allclose(p_s, q0, atol=1e-9)
    np.testing.assert_allclose(v_s, v0, atol=1e-9)
    # First segment must satisfy |q1 - q0 - h * v0| <= 0.5 * a_max * h^2.
    amax = world.acceleration_limits
    diff = np.abs(res.trajectory.positions[1] - res.trajectory.positions[0] - h * v0)
    assert np.all(diff <= 0.5 * amax * h * h * (1.0 + 1e-5))

    # Non-zero start_velocity on locked inactive joint (index 2) must fail with boundary conflict.
    res_lock = planner.plan(MotionPlanRequest(
        start=q0, goal=qg, group="xy_only",
        start_velocity=np.array([0.2, 0.0, 0.5], dtype=np.float64),
        config=SolverConfig(waypoints=10, margin=0.01, world_margin=0.01),
    ))
    assert not res_lock.success
    assert res_lock.reason is not None and "locked joint" in res_lock.reason.lower()


def test_reactive_replan_reuse_drift_ambiguity_fallback_and_stale_world(simple_snapshot):
    """Phase 3.2: replan reuse/drift/ambiguity/BiRRT-fallback/timeout and stale world_version detection."""
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")

    q_start = np.array([-0.6, 0.40, 0.0], dtype=np.float64)
    q_goal = np.array([0.6, 0.40, 0.0], dtype=np.float64)
    cfg = SolverConfig(waypoints=12, margin=0.005, world_margin=0.01, stop_at_endpoints=True, strict_ccd=True)

    init = planner.plan(MotionPlanRequest(start=q_start, goal=q_goal, config=cfg))
    assert init.success and init.trajectory is not None
    t_cut = 0.35 * init.trajectory.duration
    q_now, dq_now, _ = init.trajectory.sample(t_cut)

    # 1. Exact state + goal=None (keeps prev_traj final config) -> reused_prev.
    r_reuse = planner.replan(q_now, dq_now, prev_traj=init.trajectory, t_on_prev=t_cut, config=cfg)
    assert r_reuse.success and r_reuse.trajectory is not None
    assert r_reuse.diagnostics.seed_strategy == "reused_prev"
    assert r_reuse.world_version == world.version
    np.testing.assert_allclose(r_reuse.trajectory.positions[-1], q_goal, atol=1e-9)

    # 2. Small drift beyond rounding tolerance -> warm_start SQP matching exact (q_now, dq_now).
    q_drift = q_now + np.array([0.0, 0.012, 0.0])
    r_drift = planner.replan(q_drift, dq_now, prev_traj=init.trajectory, t_on_prev=t_cut, config=cfg)
    assert r_drift.success and r_drift.trajectory is not None
    assert r_drift.diagnostics.seed_strategy == "warm_start"
    np.testing.assert_allclose(r_drift.trajectory.sample(0.0)[0], q_drift, atol=1e-9)
    np.testing.assert_allclose(r_drift.trajectory.sample(0.0)[1], dq_now, atol=1e-9)

    # 3. Reversal trajectory without t_on_prev -> ambiguity disables direct reuse, still succeeds via warm_start.
    from gobot.planning import retime_trajectory
    rev_knots = np.array([
        [-0.6, 0.40, 0.0],
        [0.0, 0.40, 0.0],
        [0.6, 0.40, 0.0],
        [0.0, 0.40, 0.0],
        [-0.6, 0.40, 0.0],
    ], dtype=np.float64)
    rev_traj = retime_trajectory(rev_knots, world.velocity_limits, world.acceleration_limits, stop_at_endpoints=True)
    r_ambig = planner.replan(
        np.array([0.0, 0.40, 0.0]),
        np.array([0.0, 0.0, 0.0]),
        prev_traj=rev_traj,
        t_on_prev=None,
        config=cfg,
    )
    assert r_ambig.success and r_ambig.trajectory is not None
    assert r_ambig.diagnostics.seed_strategy != "reused_prev"

    # 4. New waypoint_targets or spline_order mismatch disables direct reuse.
    cfg5 = SolverConfig(waypoints=12, margin=0.005, world_margin=0.01, stop_at_endpoints=True, spline_order=5, strict_ccd=True)
    r_ord = planner.replan(q_now, dq_now, prev_traj=init.trajectory, t_on_prev=t_cut, config=cfg5)
    assert r_ord.success and r_ord.trajectory is not None
    assert r_ord.diagnostics.seed_strategy != "reused_prev"
    assert r_ord.trajectory.spline_order == 5

    # 5. Dynamic obstacle blocks previous path + stale world_version detection before handoff.
    tip_mid, _ = world.link_pose(np.array([0.22, 0.42, 0.0]), ("planning", "left_tip"))
    world.add_box("blocker", (0.14, 0.14, 0.25), tip_mid)
    # Previously planned r_reuse is now stale (world_version mismatch) and invalid on the updated world!
    assert r_reuse.world_version != world.version
    ok_stale, _ = world.validate_trajectory(r_reuse.trajectory, margin=0.005, world_margin=0.01, strict_ccd=True)
    assert not ok_stale

    # Replan on updated world detours around blocker while preserving exact (q_now, dq_now).
    r_detour = planner.replan(q_now, dq_now, prev_traj=init.trajectory, t_on_prev=t_cut, time_budget_s=0.5, config=cfg)
    assert r_detour.success and r_detour.trajectory is not None, r_detour.reason
    assert r_detour.world_version == world.version
    assert r_detour.diagnostics.seed_strategy != "reused_prev"
    np.testing.assert_allclose(r_detour.trajectory.sample(0.0)[0], q_now, atol=1e-9)
    np.testing.assert_allclose(r_detour.trajectory.sample(0.0)[1], dq_now, atol=1e-9)
    ok_det, err_det = world.validate_trajectory(r_detour.trajectory, margin=0.005, world_margin=0.01, strict_ccd=True)
    assert ok_det, err_det

    # 6. Global BiRRT fallback preserving exact start velocity when warm-start SQP is trapped by a wall.
    world.update_obstacle_pose("blocker", tip_mid + np.array([0.0, 0.0, 0.0]))
    world.add_box("wall_extra", (0.12, 0.42, 0.25), tip_mid + np.array([0.0, -0.14, 0.0]))
    r_fb = planner.replan(
        q_now, dq_now, prev_traj=init.trajectory, t_on_prev=t_cut,
        time_budget_s=1.0, config=SolverConfig(
            waypoints=14, margin=0.005, world_margin=0.01, stop_at_endpoints=True,
            iterations=15, use_global_seeding=True, strict_ccd=True, rrt_timeout_s=0.6,
        ),
    )
    assert r_fb.success and r_fb.trajectory is not None, r_fb.reason
    assert r_fb.diagnostics.seed_strategy == "birrt"
    np.testing.assert_allclose(r_fb.trajectory.sample(0.0)[0], q_now, atol=1e-9)
    np.testing.assert_allclose(r_fb.trajectory.sample(0.0)[1], dq_now, atol=1e-9)
    ok_fb, err_fb = world.validate_trajectory(r_fb.trajectory, margin=0.005, world_margin=0.01, strict_ccd=True)
    assert ok_fb, err_fb

    # 7. Exhausted time_budget_s reports timed_out=True cleanly.
    r_to = planner.replan(q_now, dq_now, prev_traj=init.trajectory, t_on_prev=t_cut, time_budget_s=1e-6, config=cfg)
    assert not r_to.success
    assert r_to.diagnostics.timed_out


def test_panda_closed_loop_reactive_replanning_coal_and_esdf(panda_snapshot):
    """Phase 3.2 Acceptance: 7-DOF Panda 20 Hz closed-loop reactive replanning (Coal, ESDF, Quintic C^2)."""
    import importlib.util

    demo_path = Path(__file__).resolve().parents[2] / "examples" / "reactive_replanning" / "demo.py"
    spec = importlib.util.spec_from_file_location("reactive_replanning_demo", demo_path)
    assert spec is not None and spec.loader is not None
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    for mode, order in (("coal", 3), ("esdf", 3), ("coal", 5)):
        summary = demo.run_demo(mode=mode, hz=20.0, spline_order=order, strict_ccd=True, max_ticks=90, verbose=False)
        assert summary["reached_goal"], f"{mode} (order={order}) demo did not reach goal: {summary}"
        assert summary["success_rate"] >= 0.90, f"{mode} (order={order}) low success rate: {summary}"
        assert summary["max_pos_jump"] <= 1e-6, f"{mode} pos jump {summary['max_pos_jump']}"
        assert summary["max_vel_jump"] <= 1e-5, f"{mode} vel jump {summary['max_vel_jump']}"
        if order == 5:
            assert summary["max_acc_jump"] <= 1e-4, f"{mode} acc jump {summary['max_acc_jump']}"
        assert "reused_prev" in summary["paths"]
        assert ("warm_start" in summary["paths"]) or ("global_fallback" in summary["paths"])


def test_reactive_replanning_wrist_collision_surfaces():
    project = Path(__file__).resolve().parents[2] / "examples" / "reactive_replanning"
    ctx = gobot.app.context()
    previous_project = ctx.project_path
    try:
        ctx.set_project_path(str(project))
        ctx.load_scene("res://world.jscn")
        world = PlanningWorld.from_snapshot(
            ctx.compile_physics_scene_snapshot(), {"panda": "panda_link0"}, default_acceleration_limit=10.0
        )
        world.add_sphere("probe", 0.001, [3.0, 3.0, 3.0])
        q = world.initial_positions
        for link, back in (("panda_link6", [-1, 0, 0]), ("panda_link7", [0, 0, -1])):
            p, r = world.link_pose(q, ("panda", link))
            pairs = [i for i, (body, obstacle) in enumerate(world.collision_pairs)
                     if obstacle == "probe" and body.startswith(f"panda/{link}/")]
            assert pairs
            # Probe the exposed hemisphere and the outer end of the cap in link coordinates.
            for point, normal in ((0.046 * np.array(back), back), ([0.018, 0, 0.0515], [0, 0, 1])):
                world.update_obstacle_pose("probe", p + r @ point)
                assert np.min(world.collision_distances(q, verify_original=True)[pairs]) <= 0
                world.update_obstacle_pose("probe", p + r @ (point + 0.004 * np.array(normal)))
                assert np.min(world.collision_distances(q, verify_original=True)[pairs]) == pytest.approx(0.003, abs=1e-6)
    finally:
        ctx.clear_scene()
        if previous_project:
            ctx.set_project_path(previous_project)


_REACTIVE_EDITOR_TEST_PRIMARY_BUDGET_S = 0.30
_REACTIVE_EDITOR_TEST_FALLBACK_BUDGET_S = 0.60


def test_reactive_replanning_editor_round_trip(monkeypatch):
    from types import SimpleNamespace

    project = Path(__file__).resolve().parents[2] / "examples" / "reactive_replanning"
    playback = runpy.run_path(str(project / "scripts" / "play.py"))
    script = playback["Script"]()
    assert script.replan_time_budget_s == pytest.approx(0.85 * playback["DT_TICK"])
    assert script.replan_fallback_time_budget_s == pytest.approx(0.12)
    # Explicit finite budget override for functional round-trip regression on shared CI runners;
    # production real-time defaults, strict CCD, clearance, and safe-stop invariants remain intact.
    script.set_replan_time_budgets(
        primary_s=_REACTIVE_EDITOR_TEST_PRIMARY_BUDGET_S,
        fallback_s=_REACTIVE_EDITOR_TEST_FALLBACK_BUDGET_S,
    )
    ctx = gobot.app.context()
    previous_project = ctx.project_path
    try:
        ctx.set_project_path(str(project))
        ctx.load_scene("res://world.jscn")
        snapshot = ctx.compile_physics_scene_snapshot()
        script._attach(ctx.root, ctx.root, ctx)
        script._ready()
        assert script.init_event.wait(10)
        script._finish_init()
        assert script.cfg.strict_ccd is True
        robot = next(robot for robot in snapshot["robots"] if robot["name"] == "panda")
        current = np.array([j["joint_position"] for j in robot["joints"] if j["type"] != 0])
        np.testing.assert_allclose(script.q_endpoints[0], current, rtol=0, atol=1e-5)
        for link in robot["links"]:
            p, r = script.world.link_pose(current, ("panda", link["name"]))
            rendered = link["global_transform"]["matrix"]
            np.testing.assert_allclose(p, rendered[:3, 3], atol=2e-6)
            np.testing.assert_allclose(r, rendered[:3, :3], atol=2e-6)
        hand = next(link for link in robot["links"] if link["name"] == "panda_hand")
        assert np.linalg.norm(hand["global_transform"]["matrix"][:3, 3] - script.start_xyz) < 1e-4
        observer = PlanningWorld.from_snapshot(snapshot, {"panda": "panda_link0"}, default_acceleration_limit=10.0)
        pairs = [i for i, pair in enumerate(observer.collision_pairs) if script.obs_shape in pair]
        assert pairs

        failure = SimpleNamespace(success=False, trajectory=None, reason="blocked")
        # Wait for the pre-submitted first background job to settle, then verify failure stops cleanly.
        if script._pending_replan is not None:
            script._pending_replan["future"].result(timeout=10)
            script._pending_replan = None
        script.tick_remaining = 0.0
        with monkeypatch.context() as patch:
            patch.setattr(script.planner, "replan", lambda *args, **kwargs: failure)
            script._submit_replan_job(
                leg_index=script.leg_index,
                traj=script.active_traj,
                t_switch=script.t_on_active,
                t_leg_switch=script.t_leg,
            )
            script._pending_replan["future"].result(timeout=10)
            with pytest.raises(RuntimeError, match="blocked"):
                script._process(.025)
        assert script.t_on_active == 0 and script.t_leg == 0
        np.testing.assert_allclose(script.obstacle_node.position, script.obs_pos, atol=1e-6)

        # Verify late background replan holds safely at the end of the verified interval without blocking.
        from concurrent.futures import Future
        held_future: Future = Future()
        script._pending_replan = {
            "future": held_future,
            "leg_index": script.leg_index,
            "source_traj": script.active_traj,
            "t_switch": script.t_on_active,
            "t_leg_switch": script.t_leg,
        }
        script._process(.025)
        assert script.t_on_active == 0 and script.t_leg == 0
        assert script.late_replan_frames == 1
        script._pending_replan = None
        script.late_replan_frames = 0
        script.leg_late_frames = 0
        script.tick_remaining = script.verified_until
        script._submit_replan_job(
            leg_index=script.leg_index,
            traj=script.active_traj,
            t_switch=script.verified_until,
            t_leg_switch=script.verified_until,
        )

        assert all(not entry[1].visible for entry in script.ghost_entries)
        assert len(script.orig_ee_pts) >= 2
        red_flashed_legs: set[int] = set()
        leg_summaries: dict[int, tuple[bool, float]] = {}
        executed_points = {0: [], 1: []}
        commit_replan = script._try_commit_pending_replan

        def check_handoff(*, wait: bool = False):
            # In headless tight-loop tests without wall-clock sleep, wait at switch boundaries so
            # every 50 ms background replan is deterministically verified.
            before = script.active_traj.sample(script.t_on_active)
            switched = commit_replan(wait=True)
            if not switched:
                return False
            trajectory = script.active_traj
            assert trajectory.spline_order == 5
            np.testing.assert_allclose(trajectory.sample(0.), before, atol=1e-8, rtol=0)
            interval = min(trajectory.duration, script.tick_remaining)
            q, _, _ = trajectory.sample(np.linspace(0., interval, 25, endpoint=False))
            points, _ = observer.link_pose(q, ("panda", "panda_hand"))
            executed_points[script.leg_index].extend(points)
            return True

        start_next_leg = script._start_next_leg
        monkeypatch.setattr(script, "_try_commit_pending_replan", check_handoff)
        monkeypatch.setattr(script, "_start_next_leg", lambda *, wait=True: start_next_leg(wait=True))

        # Record the initial verified prefix before the first scheduled switch.
        init_interval = min(script.active_traj.duration, script.verified_until)
        q0_seg, _, _ = script.active_traj.sample(np.linspace(0., init_interval, 25, endpoint=False))
        p0_seg, _ = observer.link_pose(q0_seg, ("panda", "panda_hand"))
        executed_points[0].extend(p0_seg)

        for frame in range(650):
            prev_leg = script.leg_index
            script._process((.012, .025, .016)[frame % 3])
            if script.leg_index != prev_leg:
                seg_len = min(script.active_traj.duration, script.verified_until)
                qs, _, _ = script.active_traj.sample(np.linspace(0., seg_len, 25, endpoint=False))
                ps, _ = observer.link_pose(qs, ("panda", "panda_hand"))
                executed_points[script.leg_index].extend(ps)
            q, _, _ = script.active_traj.sample(script.t_on_active)
            observer.update_obstacle_pose(script.obs_shape, script.obstacle_node.position)
            distances = observer.collision_distances(q, verify_original=True)
            assert np.min(distances[pairs]) >= script.cfg.world_margin - 1e-6
            if any(entry[1].visible and any(m.visible for m in entry[3]) for entry in script.ghost_entries):
                red_flashed_legs.add(script.leg_index)
            if script.holding:
                np.testing.assert_allclose(q, script.q_endpoints[(script.leg_index + 1) % 2], atol=1e-6)
                assert all(not entry[1].visible for entry in script.ghost_entries)
                assert len(script.orig_ee_pts) >= 2 and len(script.ee_trail) >= 2
                assert script.last_witnesses is None
                leg_summaries.setdefault(script.leg_index, (script.ghost_hit_triggered, script.max_ee_deviation_m))
                if script.leg_index == 1:
                    break
        else:
            pytest.fail("Editor playback did not complete the round trip")
        assert script.replan_counts["reused_prev"] > 0
        assert script.replan_counts["warm_start"] + script.replan_counts["global_fallback"] > 0
        assert script.max_switch_pos_jump <= 1e-8
        assert script.max_switch_vel_jump <= 1e-8
        assert script.max_switch_acc_jump <= 1e-8
        for leg in (0, 1):
            hit, max_dev = leg_summaries[leg]
            assert hit and leg in red_flashed_legs
            assert 0.20 <= max_dev <= 0.28
            # Compare tangents at equal distances so slowing down alone cannot hide a kink.
            points = np.asarray(executed_points[leg])
            arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1)].cumsum()
            every_cm = np.arange(0., arc[-1], .01)
            path = np.column_stack([np.interp(every_cm, arc, axis) for axis in points.T])
            tangents = np.diff(path, axis=0)
            tangents /= np.linalg.norm(tangents, axis=1)[:, None]
            assert np.min(np.sum(tangents[1:] * tangents[:-1], axis=1)) > np.cos(np.deg2rad(35))

        monkeypatch.setattr(script.planner, "plan", lambda *args, **kwargs: failure)
        with pytest.raises(RuntimeError, match="blocked"):
            start_next_leg(wait=True)
        assert script.leg_index == 1 and script.holding
        assert script.t_on_active == script.active_traj.duration
    finally:
        script._exit_tree()
        ctx.clear_scene()
        if previous_project:
            ctx.set_project_path(previous_project)


def test_reactive_replanning_editor_stop_during_init_cancels_ik_and_plan(monkeypatch):
    project = Path(__file__).resolve().parents[2] / "examples" / "reactive_replanning"
    playback = runpy.run_path(str(project / "scripts" / "play.py"))
    script = playback["Script"]()
    ctx = gobot.app.context()
    previous_project = ctx.project_path
    ik_calls = 0
    plan_calls = 0

    orig_from_snapshot = PlanningWorld.from_snapshot

    def stop_on_first_world(*args, **kwargs):
        world = orig_from_snapshot(*args, **kwargs)
        script._exit_tree()
        return world

    def count_ik(self, *args, **kwargs):
        nonlocal ik_calls
        ik_calls += 1
        raise AssertionError("solve_ik should not run after Stop during init")

    def count_plan(self, *args, **kwargs):
        nonlocal plan_calls
        plan_calls += 1
        raise AssertionError("plan should not run after Stop during init")

    try:
        ctx.set_project_path(str(project))
        ctx.load_scene("res://world.jscn")
        monkeypatch.setattr(PlanningWorld, "from_snapshot", stop_on_first_world)
        monkeypatch.setattr(MotionPlanner, "solve_ik", count_ik)
        monkeypatch.setattr(MotionPlanner, "plan", count_plan)
        script._attach(ctx.root, ctx.root, ctx)
        script._ready()
        assert script.init_event.wait(10)
        assert ik_calls == 0
        assert plan_calls == 0
        assert script.init_data is None
        assert script.init_error is None
        script._process(0.016)
        assert not script.ready
    finally:
        script._exit_tree()
        ctx.clear_scene()
        if previous_project:
            ctx.set_project_path(previous_project)


def test_reactive_replanning_editor_mid_motion_late_replan_and_tail_rounding():
    from concurrent.futures import Future

    project = Path(__file__).resolve().parents[2] / "examples" / "reactive_replanning"
    playback = runpy.run_path(str(project / "scripts" / "play.py"))
    script = playback["Script"]()
    assert script.replan_time_budget_s == pytest.approx(0.85 * playback["DT_TICK"])
    assert script.replan_fallback_time_budget_s == pytest.approx(0.12)
    script.set_replan_time_budgets(
        primary_s=_REACTIVE_EDITOR_TEST_PRIMARY_BUDGET_S,
        fallback_s=_REACTIVE_EDITOR_TEST_FALLBACK_BUDGET_S,
    )
    ctx = gobot.app.context()
    previous_project = ctx.project_path
    try:
        ctx.set_project_path(str(project))
        ctx.load_scene("res://world.jscn")
        snapshot = ctx.compile_physics_scene_snapshot()
        observer = PlanningWorld.from_snapshot(snapshot, {"panda": "panda_link0"}, default_acceleration_limit=10.0)
        script._attach(ctx.root, ctx.root, ctx)
        script._ready()
        assert script.init_event.wait(10)
        script._finish_init()
        assert script.cfg.strict_ccd is True
        pairs = [i for i, pair in enumerate(observer.collision_pairs) if script.obs_shape in pair]

        # Advance cleanly into mid-motion (non-zero velocity) on the real non-blocking _process path.
        for _ in range(120):
            if script._pending_replan is not None:
                script._pending_replan["future"].result(timeout=10)
            script._process(0.016)
            _, dq, _ = script.active_traj.sample(script.t_on_active)
            if (
                not script.holding
                and np.linalg.norm(dq) > 0.25
                and 0.010 <= script.t_on_active <= script.verified_until - 0.010
                and script._pending_replan is not None
            ):
                break
        else:
            pytest.fail("Did not reach mid-motion state with non-zero velocity")

        # Hold the upcoming background replan with a controllable Future while moving at non-zero speed.
        pending = script._pending_replan
        assert pending is not None
        real_payload = pending["future"].result(timeout=10)
        gate_future: Future = Future()
        pending["future"] = gate_future

        expected_switch_t = script.verified_until
        expected_t_leg = script.t_leg + (script.verified_until - script.t_on_active)
        source_traj = script.active_traj

        # 1. This frame crosses verified_until: must stop exactly at the verified boundary.
        script._process(0.030)
        assert script.active_traj is source_traj
        assert abs(script.t_on_active - expected_switch_t) <= 1e-9
        assert abs(script.t_leg - expected_t_leg) <= 1e-9
        assert script.late_replan_frames == 1
        frozen_obs = np.asarray(script.obstacle_node.position, dtype=np.float64).copy()
        q_at_boundary, dq_at_boundary, _ = script.active_traj.sample(script.t_on_active)
        assert np.linalg.norm(dq_at_boundary) > 0.20

        # 2. Stay frozen across 3 more late frames while maintaining safe obstacle clearance.
        for k in range(3):
            script._process(0.016)
            assert script.active_traj is source_traj
            assert abs(script.t_on_active - expected_switch_t) <= 1e-9
            assert abs(script.t_leg - expected_t_leg) <= 1e-9
            np.testing.assert_allclose(script.obstacle_node.position, frozen_obs, atol=1e-9)
            assert script.late_replan_frames == 2 + k
            observer.update_obstacle_pose(script.obs_shape, script.obstacle_node.position)
            assert np.min(observer.collision_distances(q_at_boundary, verify_original=True)[pairs]) >= script.cfg.world_margin - 1e-6

        # 3. Release the delayed Future: next non-blocking _process() must switch cleanly and resume motion.
        gate_future.set_result(real_payload)
        script._process(0.016)
        assert script.active_traj is real_payload["res"].trajectory
        assert abs(script.t_on_active - 0.016) <= 1e-9
        assert script.t_leg > expected_t_leg + 0.015
        assert script.max_switch_pos_jump <= 1e-8
        assert script.max_switch_vel_jump <= 1e-8
        assert script.max_switch_acc_jump <= 1e-8

        # 4. Complete leg 1 with varied tail frame intervals and verify 1-ULP tail rounding never stalls.
        tail_dts = (0.013, 0.019, 0.007, 0.023, 0.011)
        for step in range(900):
            if script._pending_replan is not None:
                script._pending_replan["future"].result(timeout=10)
            if script._pending_next_leg is not None:
                script._pending_next_leg.result(timeout=10)
            script._process(tail_dts[step % len(tail_dts)])
            if not script.holding:
                q, _, _ = script.active_traj.sample(script.t_on_active)
                observer.update_obstacle_pose(script.obs_shape, script.obstacle_node.position)
                assert np.min(observer.collision_distances(q, verify_original=True)[pairs]) >= script.cfg.world_margin - 1e-6
            if script.holding and script.leg_index == 1:
                break
        else:
            pytest.fail("Round trip stalled after mid-motion late replan recovery")

        # 5. Explicitly verify 1-ULP remaining duration at the final verified window cannot stall.
        if script._pending_next_leg is not None:
            script._pending_next_leg.result(timeout=10)
        script._start_next_leg(wait=True)
        assert not script.holding
        if script._pending_replan is not None:
            script._pending_replan["future"].result(timeout=10)
            script._pending_replan = None
        dur = float(script.active_traj.duration)
        script.verified_until = dur
        script.t_on_active = float(np.nextafter(dur, 0.0))
        script.tick_remaining = 0.0
        script._process(0.013)
        assert script.holding
        assert script.t_on_active == dur
    finally:
        script._exit_tree()
        ctx.clear_scene()
        if previous_project:
            ctx.set_project_path(previous_project)


def test_reactive_replanning_editor_budget_exhaustion_safe_stop():
    project = Path(__file__).resolve().parents[2] / "examples" / "reactive_replanning"
    playback = runpy.run_path(str(project / "scripts" / "play.py"))
    script = playback["Script"]()

    # 1. Production real-time budgets must remain intact on freshly constructed Script instances.
    default_primary = 0.85 * playback["DT_TICK"]
    default_fallback = 0.12
    max_budget = playback["MAX_REPLAN_TIME_BUDGET_S"]
    assert script.replan_time_budget_s == pytest.approx(default_primary)
    assert script.replan_fallback_time_budget_s == pytest.approx(default_fallback)

    # 2. Invalid or unbounded budget overrides (especially 0.0, which disables C++ deadlines)
    # must be rejected atomically with ValueError.
    for bad in (0.0, -0.01, float("nan"), float("inf"), max_budget + 0.1, True, False, "0.1"):
        with pytest.raises(ValueError):
            script.set_replan_time_budgets(primary_s=bad, fallback_s=default_fallback)
        with pytest.raises(ValueError):
            script.set_replan_time_budgets(primary_s=0.25, fallback_s=bad)
        assert script.replan_time_budget_s == pytest.approx(default_primary)
        assert script.replan_fallback_time_budget_s == pytest.approx(default_fallback)

    # Use explicit finite budgets during setup to reach the mid-motion obstacle-intercept phase.
    script.set_replan_time_budgets(
        primary_s=_REACTIVE_EDITOR_TEST_PRIMARY_BUDGET_S,
        fallback_s=_REACTIVE_EDITOR_TEST_FALLBACK_BUDGET_S,
    )
    ctx = gobot.app.context()
    previous_project = ctx.project_path
    try:
        ctx.set_project_path(str(project))
        ctx.load_scene("res://world.jscn")
        snapshot = ctx.compile_physics_scene_snapshot()
        observer = PlanningWorld.from_snapshot(snapshot, {"panda": "panda_link0"}, default_acceleration_limit=10.0)
        script._attach(ctx.root, ctx.root, ctx)
        script._ready()
        assert script.init_event.wait(10)
        script._finish_init()
        assert script.cfg.strict_ccd is True
        pairs = [i for i, pair in enumerate(observer.collision_pairs) if script.obs_shape in pair]
        assert pairs

        last_applied: dict[str, object] = {"calls": 0}
        orig_apply = script._apply_robot_ghost_and_obstacle

        def spy_apply(q_live, q_orig, obs_pos, *args, **kwargs):
            orig_apply(q_live, q_orig, obs_pos, *args, **kwargs)
            last_applied["calls"] = int(last_applied["calls"]) + 1
            last_applied["q_live"] = np.asarray(q_live, dtype=np.float64).copy()
            last_applied["obs_pos"] = np.asarray(obs_pos, dtype=np.float64).copy()

        script._apply_robot_ghost_and_obstacle = spy_apply

        for _ in range(160):
            if script._pending_replan is not None:
                script._pending_replan["future"].result(timeout=10)
            script._process(0.016)
            _, dq, _ = script.active_traj.sample(script.t_on_active)
            if (
                not script.holding
                and script.t_leg >= script.t_trigger + 0.04
                and np.linalg.norm(dq) > 0.20
                and 0.005 <= script.t_on_active <= script.verified_until - 0.005
                and script._pending_replan is not None
            ):
                break
        else:
            pytest.fail("Did not reach mid-motion obstacle-intercept state")

        # Drain the pre-scheduled job, then force real C++ budget exhaustion on BOTH primary and fallback.
        script._pending_replan["future"].result(timeout=10)
        script._pending_replan = None

        tiny_budget_s = 1e-6
        script.set_replan_time_budgets(primary_s=tiny_budget_s, fallback_s=tiny_budget_s)

        orig_replan = script.planner.replan
        observed_calls: list[dict] = []

        def spy_replan(*args, **kwargs):
            res = orig_replan(*args, **kwargs)
            observed_calls.append(
                {
                    "time_budget_s": kwargs.get("time_budget_s"),
                    "reuse_if_valid": kwargs.get("reuse_if_valid"),
                    "first_feasible": kwargs["config"].first_feasible,
                    "strict_ccd": kwargs["config"].strict_ccd,
                    "success": res.success,
                    "timed_out": res.diagnostics.timed_out,
                    "reason": res.reason,
                }
            )
            return res

        script.planner.replan = spy_replan

        def capture_link_local_poses() -> list[tuple[np.ndarray, np.ndarray]]:
            return [
                (
                    np.asarray(link.position, dtype=np.float64).copy(),
                    np.asarray(link.rotation_degrees, dtype=np.float64).copy(),
                )
                for link in script.links
            ]

        t_pre = float(script.t_on_active)
        t_leg_pre = float(script.t_leg)
        expected_verified_until = float(script.verified_until)
        expected_t_leg_boundary = float(t_leg_pre + (expected_verified_until - t_pre))
        source_traj = script.active_traj
        pre_obs = np.asarray(script.obstacle_node.position, dtype=np.float64).copy()
        pre_obs_state = np.asarray(script.obs_pos, dtype=np.float64).copy()
        pre_link_poses = capture_link_local_poses()
        apply_calls_before = int(last_applied["calls"])
        q_pre, _, _ = source_traj.sample(t_pre)
        assert apply_calls_before > 0
        np.testing.assert_allclose(last_applied["q_live"], q_pre, atol=1e-9)
        np.testing.assert_allclose(last_applied["obs_pos"], pre_obs, atol=1e-6)
        np.testing.assert_allclose(
            pre_obs,
            script._leg_obstacle_center(script.leg_index, t_leg_pre),
            atol=1e-6,
        )

        script._submit_replan_job(
            leg_index=script.leg_index,
            traj=source_traj,
            t_switch=expected_verified_until,
            t_leg_switch=expected_t_leg_boundary,
        )
        script._pending_replan["future"].result(timeout=10)

        # Exactly 2 real C++ replan calls (primary + single first-feasible fallback; no infinite retries).
        assert len(observed_calls) == 2
        assert observed_calls[0]["time_budget_s"] == pytest.approx(tiny_budget_s)
        assert observed_calls[0]["reuse_if_valid"] is True
        assert observed_calls[0]["first_feasible"] is False
        assert observed_calls[0]["strict_ccd"] is True
        assert observed_calls[0]["success"] is False
        assert observed_calls[0]["timed_out"] is True
        assert observed_calls[0]["reason"] == "replan time budget exceeded"

        assert observed_calls[1]["time_budget_s"] == pytest.approx(tiny_budget_s)
        assert observed_calls[1]["reuse_if_valid"] is False
        assert observed_calls[1]["first_feasible"] is True
        assert observed_calls[1]["strict_ccd"] is True
        assert observed_calls[1]["success"] is False
        assert observed_calls[1]["timed_out"] is True
        assert observed_calls[1]["reason"] == "replan time budget exceeded"

        # Crossing the verified switch boundary must fail closed with RuntimeError before moving past it.
        with pytest.raises(RuntimeError, match="replan time budget exceeded"):
            script._process(0.030)

        assert script.active_traj is source_traj
        assert script._pending_replan is None
        assert script.t_on_active == pytest.approx(expected_verified_until, abs=1e-9)
        assert script.t_leg == pytest.approx(expected_t_leg_boundary, abs=1e-9)

        # 1) Actual frozen scene state: neither the obstacle nor rendered robot links updated on the failing tick.
        assert int(last_applied["calls"]) == apply_calls_before
        np.testing.assert_allclose(last_applied["q_live"], q_pre, atol=1e-9)
        np.testing.assert_allclose(script.obstacle_node.position, pre_obs, atol=1e-9)
        np.testing.assert_allclose(script.obs_pos, pre_obs_state, atol=1e-9)
        post_link_poses = capture_link_local_poses()
        assert len(post_link_poses) == len(pre_link_poses)
        for (pre_pos, pre_rot), (post_pos, post_rot) in zip(pre_link_poses, post_link_poses, strict=True):
            np.testing.assert_allclose(post_pos, pre_pos, atol=1e-9)
            np.testing.assert_allclose(post_rot, pre_rot, atol=1e-9)
        observer.update_obstacle_pose(script.obs_shape, script.obstacle_node.position)
        assert np.min(observer.collision_distances(q_pre, verify_original=True)[pairs]) >= script.cfg.world_margin - 1e-6

        # 2) Theoretical verified safety boundary: verified_until robot pose vs synchronized obstacle pose at t_leg_boundary.
        q_boundary, _, _ = source_traj.sample(expected_verified_until)
        obs_boundary = script._leg_obstacle_center(script.leg_index, expected_t_leg_boundary)
        assert float(np.linalg.norm(q_boundary - q_pre)) > 1e-3
        assert float(np.linalg.norm(obs_boundary - pre_obs)) > 1e-4
        observer.update_obstacle_pose(script.obs_shape, obs_boundary)
        assert np.min(observer.collision_distances(q_boundary, verify_original=True)[pairs]) >= script.cfg.world_margin - 1e-6

        # Direct attribute tampering with 0.0 (which would disable C++ deadlines) must still be rejected.
        script.replan_time_budget_s = 0.0
        with pytest.raises(ValueError, match="replan_time_budget_s"):
            script._run_replan_worker(
                script.leg_index, source_traj, expected_verified_until, expected_t_leg_boundary
            )
    finally:
        script._exit_tree()
        ctx.clear_scene()
        if previous_project:
            ctx.set_project_path(previous_project)


def test_reactive_retime_rejects_infeasible_boundary_and_preserves_short_knots():
    from gobot.planning import slice_trajectory_suffix

    for order in (3, 5):
        with pytest.raises(ValueError, match="velocity"):
            retime_trajectory([[0.], [.5]], [1.], [2.], dt=.1, start_velocity=[2.], spline_order=order)
        times = np.array([0., 5e-13, 1.])
        q = np.array([[0.], [1.], [0.]])
        prev = Trajectory(times, q, np.zeros_like(q), np.zeros_like(q), spline_order=order)
        suffix = slice_trajectory_suffix(prev, 0.)
        np.testing.assert_array_equal(suffix.times, times)
        np.testing.assert_array_equal(suffix.sample(times)[0], prev.sample(times)[0])
        bad = Trajectory(times[::-1], q, np.zeros_like(q), np.zeros_like(q), spline_order=order)
        with pytest.raises(ValueError, match="non-decreasing"):
            slice_trajectory_suffix(bad, 0.)


def test_short_quintic_acceleration_check_is_translation_invariant():
    from gobot.planning.retime import check_trajectory_bounds

    for offset in (0., .5):
        positions = np.full((2, 1), offset)
        prev = Trajectory(np.array([0., 1e-16]), positions, np.full_like(positions, .1),
                          np.zeros_like(positions), spline_order=5)
        assert abs(prev.sample(2.5e-17)[2][0]) > 1e15
        ok, reason, bad_segments = check_trajectory_bounds(prev, np.ones(1), np.ones(1))
        assert not ok and "acceleration" in reason and bad_segments == [0]


def test_replan_reuse_respects_deadline_state_and_locked_quintic_joint(simple_snapshot):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world)
    q = np.array([-.5, .4, 0.])
    goal = q + [.15, 0., 0.]
    cfg = SolverConfig(waypoints=10, strict_ccd=True, stop_at_endpoints=True, spline_order=5)
    pos = np.stack([q, goal, goal])
    prev = Trajectory(np.arange(3.), pos, np.zeros_like(pos), np.zeros_like(pos), spline_order=5)
    res = planner.replan(q, np.zeros(3), prev, config=cfg, t_on_prev=0.)
    assert res.success and res.diagnostics.seed_strategy == "reused_prev"
    assert len(res.waypoint_indices) == cfg.waypoints
    assert res.waypoint_indices[-1] == 2

    late = planner.replan(q, np.zeros(3), prev, config=cfg, t_on_prev=0., time_budget_s=1e-9)
    assert not late.success and late.diagnostics.timed_out
    drift = q + [0., 5e-7, 0.]
    corrected = planner.replan(drift, np.zeros(3), prev, config=cfg, t_on_prev=0.)
    assert corrected.success and corrected.diagnostics.seed_strategy != "reused_prev"
    np.testing.assert_allclose(corrected.trajectory.positions[0], drift, atol=1e-14, rtol=0.)
    # Equal positions and zero velocities at every knot still allow a quintic joint excursion.
    prev.accelerations[1, 1] = .4
    assert abs(prev.sample(.5)[0][1] - q[1]) > .001
    locked = planner.replan(q, np.zeros(3), prev, config=cfg, group=[("planning", "x")], t_on_prev=0.)
    assert locked.success and locked.diagnostics.seed_strategy != "reused_prev"
    np.testing.assert_allclose(locked.trajectory.sample(np.linspace(0., locked.trajectory.duration, 31))[0][:, 1], q[1])


@pytest.mark.parametrize("order", [3, 5])
def test_replan_anchor_on_nonuniform_loop(simple_snapshot, order):
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world)
    cfg = SolverConfig(waypoints=10, spline_order=order, strict_ccd=True)
    times = np.array([0., 1., 3., 4., 5., 80.])
    positions = np.zeros((len(times), 3))
    positions[:, 0] = [-.375, -.25, -.421875, -.296875, -.20, -.20]
    positions[:, 1] = .4
    velocities = np.zeros_like(positions)
    velocities[:4, 0] = .125
    prev = Trajectory(times, positions, velocities, np.zeros_like(positions), spline_order=order)

    # The initial state occurs a second time inside the short constant-velocity segment.
    q, v, _ = prev.sample(0.)
    t_repeat = 3.375
    np.testing.assert_allclose(prev.sample(t_repeat)[:2], (q, v), atol=1e-14, rtol=0.)
    explicit = planner.replan(q, v, prev, t_on_prev=t_repeat, config=cfg)
    assert explicit.success and explicit.diagnostics.seed_strategy == "reused_prev"
    assert explicit.trajectory.duration == times[-1] - t_repeat
    automatic = planner.replan(q, v, prev, config=cfg)
    assert automatic.success, automatic.reason
    assert automatic.diagnostics.seed_strategy != "reused_prev"


# ---------------------------------------------------------------------------
# Phase 3.3: GPU-Resident Batch Optimizer & Request-Level C++ Batch Verification
# ---------------------------------------------------------------------------

def _has_warp_cuda() -> bool:
    try:
        import warp as wp
        wp.init()
        return len(wp.get_cuda_devices()) > 0
    except Exception:
        return False


def test_batch_candidate_verification_enforces_full_request(simple_snapshot):
    """P1: collision-free candidate missing a specified waypoint or moving a locked joint must be rejected."""
    from gobot.planning.planner import _request_to_native_dict

    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    snap = world._native.snapshot()

    q0 = np.array([-0.7, 0.4, 0.0])
    q1 = np.array([0.2, 0.4, 0.0])
    via_target = np.array([-0.45, 0.4, 0.0])
    cfg = SolverConfig(waypoints=6, margin=0.002, world_margin=0.005, strict_ccd=True)
    req = MotionPlanRequest(start=q0, goal=q1, waypoint_targets={2: via_target}, config=cfg)
    req_dict = _request_to_native_dict(world, req)

    # Candidate 0 is collision-free but misses waypoint 2 by 10 cm (x = -0.55 vs -0.45).
    bad_via = np.linspace(q0, q1, 6)
    bad_via[2, 0] = -0.55
    good_via = np.linspace(q0, q1, 6)
    good_via[2] = via_target

    out_bad = planner._native_planner.finalize_candidates_batch(
        snap, [{"request": req_dict, "candidates": [{"positions": bad_via, "goal_index": 0}]}], False,
    )
    assert out_bad[0]["result"]["trajectory"] is None
    assert out_bad[0]["accepted_candidate_index"] == -1
    assert not out_bad[0]["used_cpu_fallback"]
    assert "waypoint 2" in out_bad[0]["result"]["reason"]

    # Ranked [bad_via, good_via] must reject 0 and accept 1 without CPU fallback.
    out_ranked = planner._native_planner.finalize_candidates_batch(
        snap,
        [{"request": req_dict, "candidates": [
            {"positions": bad_via, "goal_index": 0},
            {"positions": good_via, "goal_index": 0},
        ]}],
        False,
    )
    assert out_ranked[0]["result"]["trajectory"] is not None
    assert out_ranked[0]["accepted_candidate_index"] == 1
    assert not out_ranked[0]["used_cpu_fallback"]
    wp_idx = out_ranked[0]["result"]["waypoint_indices"]
    np.testing.assert_allclose(out_ranked[0]["result"]["trajectory"]["positions"][wp_idx[2]], via_target, atol=1e-4)

    # Locked joint drift must also be strictly rejected even if collision-free.
    req_lock = MotionPlanRequest(start=q0, goal=np.array([0.2, 0.4, 0.0]), group=[("planning", "x")], config=cfg)
    drifted = np.linspace(q0, np.array([0.2, 0.4, 0.0]), 6)
    drifted[2, 1] = 0.45
    out_lock = planner._native_planner.finalize_candidates_batch(
        snap,
        [{"request": _request_to_native_dict(world, req_lock), "candidates": [{"positions": drifted, "goal_index": 0}]}],
        False,
    )
    assert out_lock[0]["result"]["trajectory"] is None
    assert "locked joint" in out_lock[0]["result"]["reason"]


@pytest.mark.skipif(not _has_warp_cuda(), reason="CUDA Warp device unavailable")
def test_gpu_batch_fk_esdf_and_gradient_parity(simple_snapshot):
    """GPU FK, occupancy ESDF (with allowance/inflation), supplied ESDF (with Lipschitz), and gradients match C++."""
    from gobot.planning import GpuBatchConfig

    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    occ = np.zeros((20, 20, 12), dtype=np.uint8)
    occ[9:12, 8:12, 4:8] = 1
    world.set_occupancy_grid(occ, origin=[-0.6, -0.4, 0.15], resolution=0.06, inflation_radius=0.015)

    planner = MotionPlanner(world, backend="gpu_batch", gpu_config=GpuBatchConfig(num_seeds=4))
    opt = planner.backend.optimizer

    rng = np.random.default_rng(11)
    qs = rng.uniform([-0.55, -0.3, -1.0], [0.55, 0.5, 1.0], size=(12, world.num_joints))
    bpos, brot, d_gpu, g_gpu = opt.eval_fk_and_esdf(qs)
    d_cpp = world.esdf_distances(qs)
    exp = world._native.snapshot().export_gpu_scene()
    act = exp["sphere_esdf_active"].astype(bool)

    # FK parity on both moving links (prismatic left_tip and revolute right_tip).
    for ee_link in (("planning", "left_tip"), ("planning", "right_tip")):
        p_cpp, r_cpp = world.link_pose(qs, ee_link)
        bid = world.links[ee_link]
        np.testing.assert_allclose(bpos[:, bid], p_cpp, atol=2e-5)
        np.testing.assert_allclose(brot[:, bid], r_cpp, atol=2e-5)
    # Occupancy ESDF conservative clearance parity.
    np.testing.assert_allclose(d_gpu[:, act], d_cpp, atol=1e-4)

    # Finite-difference check on GPU ESDF analytic joint gradient.
    eps = 1e-3
    q_test = np.array([[-0.32, 0.27, 0.15]], dtype=np.float64)
    _, _, _, g0 = opt.eval_fk_and_esdf(q_test)
    for j in range(world.num_joints):
        qp = q_test.copy(); qp[0, j] += eps
        qm = q_test.copy(); qm[0, j] -= eps
        _, _, dp, _ = opt.eval_fk_and_esdf(qp)
        _, _, dm, _ = opt.eval_fk_and_esdf(qm)
        fd = (dp[0, act] - dm[0, act]) / (2.0 * eps)
        np.testing.assert_allclose(g0[0, act, j], fd, atol=2e-3)

    # Supplied non-unit-Lipschitz ESDF parity (validates Lipschitz division + cache update on set_esdf).
    xs = np.linspace(-0.5, 0.5, 14)
    ys = np.linspace(-0.4, 0.4, 12)
    zs = np.linspace(0.2, 0.8, 10)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    supplied = 2.0 * (np.sqrt(X * X + Y * Y + (Z - 0.5) ** 2) - 0.15)
    res_s = float(xs[1] - xs[0])
    world.set_esdf(supplied, origin=[xs[0] - 0.5 * res_s, ys[0] - 0.5 * res_s, zs[0] - 0.5 * res_s], resolution=res_s)
    _, _, d_gpu2, _ = opt.eval_fk_and_esdf(qs)
    d_cpp2 = world.esdf_distances(qs)
    act2 = world._native.snapshot().export_gpu_scene()["sphere_esdf_active"].astype(bool)
    np.testing.assert_allclose(d_gpu2[:, act2], d_cpp2, atol=2e-4)


@pytest.mark.skipif(not _has_warp_cuda(), reason="CUDA Warp device unavailable")
def test_gpu_batch_cuda_graph_invalidation_across_sphere_and_esdf_changes(simple_snapshot):
    """P1: changing link spheres and ESDF grid shape (same B,K,T,J, version-only bump) must stay exact with Graph ON."""
    from gobot.planning import GpuBatchConfig

    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    occ1 = np.zeros((16, 16, 12), dtype=np.uint8)
    occ1[7:9, 10:12, 4:8] = 1
    world.set_occupancy_grid(occ1, origin=[-0.5, -0.3, 0.15], resolution=0.06)

    cfg_graph = GpuBatchConfig(num_seeds=6, top_k_verify=4, use_cuda_graph=True, cpu_fallback_on_fail=False, rng_seed=7)
    cfg_eager = GpuBatchConfig(num_seeds=6, top_k_verify=4, use_cuda_graph=False, cpu_fallback_on_fail=False, rng_seed=7)
    p_graph = MotionPlanner(world, backend="gpu_batch", gpu_config=cfg_graph)
    p_eager = MotionPlanner(world, backend="gpu_batch", gpu_config=cfg_eager)

    scfg = SolverConfig(waypoints=12, margin=0.002, world_margin=0.01, collision_substeps=4, strict_ccd=True)
    reqs = [
        MotionPlanRequest(start=[-0.45, 0.35, 0.0], goal=[0.45, 0.35, 0.0], config=scfg),
        MotionPlanRequest(start=[-0.45, 0.25, 0.0], goal=[0.45, 0.45, 0.0], config=scfg),
    ]

    r1_g = p_graph.plan_batch(reqs)
    assert p_graph.backend.last_stats.graph_captured
    r2_g = p_graph.plan_batch(reqs)
    assert p_graph.backend.last_stats.graph_reused
    r1_e = p_eager.plan_batch(reqs)
    assert r1_g.success.all() and r2_g.success.all() and r1_e.success.all()
    for rg, re in zip(r2_g.results, r1_e.results):
        assert abs(rg.trajectory.duration - re.trajectory.duration) < 0.05
        np.testing.assert_allclose(rg.positions, re.positions, atol=2e-2)

    # Mutate link_spheres (grow sphere count!) AND replace ESDF with a larger 3D grid that blocks r1_g (version-only bump).
    world.set_link_spheres(("planning", "left_tip"), [([0.0, 0.0, 0.0], 0.045), ([0.01, 0.0, 0.0], 0.035), ([-0.01, 0.0, 0.0], 0.035)])
    occ2 = np.zeros((32, 32, 20), dtype=np.uint8)
    occ2[13:19, 13:21, 6:14] = 1
    world.set_occupancy_grid(occ2, origin=[-0.6, -0.35, 0.1], resolution=0.04)

    # Confirm the old graph-cached trajectory would violate the newly installed larger ESDF.
    old_ok = [world.validate_trajectory(res.trajectory, margin=0.002, world_margin=0.01, strict_ccd=True)[0] for res in r1_g.results]
    assert not all(old_ok), "expected enlarged ESDF to invalidate at least one previous trajectory"

    r3_g = p_graph.plan_batch(reqs)
    r3_e = p_eager.plan_batch(reqs)
    assert r3_g.success.all() and r3_e.success.all()
    assert r3_g.world_version == world.version
    for rg, re in zip(r3_g.results, r3_e.results):
        assert abs(rg.trajectory.duration - re.trajectory.duration) < 0.05
        ok, reason = world.validate_trajectory(rg.trajectory, margin=0.002, world_margin=0.01, strict_ccd=True)
        assert ok, reason


@pytest.mark.skipif(not _has_warp_cuda(), reason="CUDA Warp device unavailable")
def test_gpu_batch_features_narrow_passage_group_goalset_dt_and_quintic(simple_snapshot):
    """End-to-end GPU batch tests: narrow multi-piece slot, PlanningGroup, GoalSet, waypoint/pose targets, dt, quintic."""
    from gobot.planning import GpuBatchConfig

    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    # Two separate static walls forming a passable slot around y = 0.35, z = 0.50 (a single enclosing OBB would seal it!).
    world.add_box("wall_upper", [0.10, 0.24, 0.30], [0.0, 0.62, 0.5])
    world.add_box("wall_lower", [0.10, 0.20, 0.30], [0.0, 0.10, 0.5])

    gpu_cfg = GpuBatchConfig(
        num_seeds=8, top_k_verify=4, cpu_fallback_on_fail=False, use_cuda_graph=True,
        world_margin_cushion=0.001,
    )
    planner = MotionPlanner(world, backend="gpu_batch", gpu_config=gpu_cfg)

    # 1. Narrow passage (must pass strictly through the slot without CPU fallback).
    cfg_slot = SolverConfig(waypoints=14, margin=0.002, world_margin=0.005, collision_substeps=5, strict_ccd=True)
    res_slot = planner.plan(MotionPlanRequest(start=[-0.4, 0.45, 0.0], goal=[0.4, 0.25, 0.0], config=cfg_slot))
    assert res_slot.success, res_slot.reason
    assert planner.backend.last_stats.cpu_fallback_count == 0
    ok, reason = world.validate_trajectory(res_slot.trajectory, margin=0.002, world_margin=0.005, strict_ccd=True)
    assert ok, reason

    # 2. PlanningGroup locked joint + GoalSet + quintic C^2 + stop_at_endpoints + fixed dt.
    cfg_q5 = SolverConfig(
        waypoints=12, dt=0.15, retime=True, margin=0.002, world_margin=0.005,
        stop_at_endpoints=True, spline_order=5, strict_ccd=True,
    )
    req_gs = MotionPlanRequest(
        start=[-0.4, 0.35, 0.25],
        goal=[[0.4, 0.35, 0.9], [0.25, 0.35, 0.25]],
        group=[("planning", "x"), ("planning", "y")],  # lock hinge joint at 0.25
        config=cfg_q5,
    )
    res_gs = planner.plan(req_gs)
    assert res_gs.success, res_gs.reason
    assert res_gs.trajectory.spline_order == 5
    ts = np.linspace(0.0, res_gs.trajectory.duration, 41)
    q_s, v_s, _ = res_gs.trajectory.sample(ts)
    np.testing.assert_allclose(q_s[:, 2], 0.25, atol=1e-5)
    np.testing.assert_allclose(v_s[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(v_s[-1], 0.0, atol=1e-6)
    ok, reason = world.validate_trajectory(res_gs.trajectory, margin=0.002, world_margin=0.005, strict_ccd=True)
    assert ok, reason

    # 3. Waypoint PoseConstraint verified end-to-end.
    via_q = np.array([0.0, 0.35, 0.0])
    via_p, _ = world.link_pose(via_q, ("planning", "left_tip"))
    req_wp = MotionPlanRequest(
        start=[-0.4, 0.40, 0.0],
        goal=[0.4, 0.30, 0.0],
        waypoint_targets={6: PoseConstraint(("planning", "left_tip"), via_p, position_tolerance=2e-3)},
        config=cfg_slot,
    )
    res_wp = planner.plan(req_wp)
    assert res_wp.success, res_wp.reason
    p_mid, _ = world.link_pose(res_wp.trajectory.positions[int(res_wp.waypoint_indices[6])], ("planning", "left_tip"))
    assert np.linalg.norm(p_mid - via_p) <= 2e-3 + 1e-6


@pytest.mark.skipif(not _has_warp_cuda(), reason="CUDA Warp device unavailable")
@pytest.mark.parametrize("use_graph", [False, True])
def test_gpu_converged_iterate_and_exact_joint_endpoints(simple_snapshot, use_graph):
    from gobot.planning import GpuBatchConfig

    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="gpu_batch", gpu_config=GpuBatchConfig(
        num_seeds=1, cpu_fallback_on_fail=False, use_cuda_graph=use_graph,
    ))
    cfg = SolverConfig(waypoints=8, strict_ccd=True)
    q = np.array([-0.65, 0.35, 0.0])
    goal = np.array([-0.65, 0.35, 4.0])
    r = planner.plan(MotionPlanRequest(q, goal, config=cfg))
    assert r.success, r.reason
    np.testing.assert_array_equal(r.positions[[0, -1]], [q, goal])

    for hold in (goal, q):
        r = planner.plan(MotionPlanRequest(hold, hold, config=cfg))
        assert r.success, r.reason
        np.testing.assert_array_equal(r.positions[[0, -1]], [hold, hold])
        np.testing.assert_array_equal(r.positions, np.broadcast_to(hold, r.positions.shape))
        np.testing.assert_array_equal(r.trajectory.velocities, np.zeros_like(r.positions))

    # A single fp32 ULP here is larger than the endpoint comparison tolerance.
    unwrapped = np.array([-0.65, 0.35, 10000.0002])
    r = planner.plan(MotionPlanRequest(unwrapped, unwrapped, config=cfg))
    assert r.success, r.reason
    np.testing.assert_array_equal(r.positions, np.broadcast_to(unwrapped, r.positions.shape))

    invalid = np.array([-1.00005, 0.35, 0.0])
    for start, end in ((invalid, q), (q, invalid)):
        r = planner.plan(MotionPlanRequest(start, end, config=cfg))
        assert not r.success and "joint limits" in r.reason
    r = planner.plan(MotionPlanRequest(q, [invalid, goal], config=cfg))
    assert r.success and r.goal_index == 1


@pytest.mark.skipif(not _has_warp_cuda(), reason="CUDA Warp device unavailable")
def test_gpu_pose_goal_multiseed_and_endpoint_fallback(simple_snapshot):
    from dataclasses import replace
    from gobot.planning import GpuBatchConfig

    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    start = np.array([-0.65, 0.35, 0.0])
    target_link = ("planning", "right_tip")
    xyz, _ = world.link_pose([*start[:2], np.pi], target_link)
    req = MotionPlanRequest(start, [PoseConstraint(target_link, xyz, position_tolerance=1e-4)],
                            config=SolverConfig(waypoints=8, strict_ccd=True, num_seeds=8))
    planner = MotionPlanner(world, backend="gpu_batch", gpu_config=GpuBatchConfig(cpu_fallback_on_fail=False))
    r = planner.plan(req)
    assert r.success, r.reason
    assert planner.backend.last_stats.cpu_fallback_count == 0
    assert np.linalg.norm(world.link_pose(r.positions[-1], target_link)[0] - xyz) <= 1e-4

    unreachable = replace(req, goal=[PoseConstraint(target_link, [10, 10, 10])])
    for fallback in (False, True):
        planner = MotionPlanner(world, backend="gpu_batch", gpu_config=GpuBatchConfig(cpu_fallback_on_fail=fallback))
        r = planner.plan(unreachable)
        assert not r.success and "IK" in r.reason
        assert planner.backend.last_stats.cpu_fallback_count == int(fallback)


@pytest.mark.skipif(not _has_warp_cuda(), reason="CUDA Warp device unavailable")
def test_gpu_pose_cost_gradient_and_isotropic_violation():
    import warp as wp
    from gobot.planning._gpu_kernels import eval_pose_constraints_kernel

    with wp.ScopedDevice("cuda:0"):
        def arr(data, dtype):
            return wp.array(np.asarray(data), dtype=dtype)

        def evaluate(rotvec, rot_tol, *, position_only=False):
            # One free interior knot and a single revolute joint about the world Z-axis.
            rotation = Rotation.from_rotvec(rotvec).as_matrix()
            position = [0.0008, 0.0008, 0.]
            flags = 1 if position_only else 2
            origins = arr([[position], [position]], wp.vec3)
            orientations = arr([[rotation], [rotation]], wp.mat33)
            axes = arr([[[0., 0., 1.]], [[0., 0., 1.]]], wp.vec3)
            cost = wp.zeros(1)
            violation = wp.zeros(1)
            gradient = wp.zeros((1, 3, 1))
            wp.launch(eval_pose_constraints_kernel, dim=1, inputs=[
                1, 2, 1, 3, 1, 1, 1, 1, 0, arr([0], int), origins, orientations, origins, axes,
                arr([[1]], wp.uint8), arr([0], wp.uint8), arr([[1]], wp.uint8),
                arr([0], int), arr([1], int), arr([0], int), arr([flags], int),
                arr([[0., 0., 0.]], wp.vec3), arr([np.eye(3)], wp.mat33),
                arr([[0.001]*3], wp.vec3), arr([rot_tol], wp.vec3),
                arr([1.], float), arr([1.]*14, float), cost, violation, gradient,
            ])
            return cost.numpy()[0], gradient.numpy()[0, 1, 0], violation.numpy()[0]

        for angle in np.deg2rad([30, 90, 120, 179]):
            tol = [-1., 0.001, 0.001]
            _, grad, _ = evaluate([0., 0., angle], tol)
            eps = 0.001
            plus = evaluate([0., 0., angle + eps], tol)[0]
            minus = evaluate([0., 0., angle - eps], tol)[0]
            assert grad == pytest.approx((plus - minus) / (2 * eps), abs=5e-4)

        error = [0.0008, 0.0008, 0.]
        for position_only in (False, True):
            _, _, violation = evaluate(error, [0.001]*3, position_only=position_only)
            assert violation == pytest.approx(np.linalg.norm(error) - 0.001, abs=1e-7)


def test_gpu_benchmark_verifier_checks_endpoints_and_waypoint_mapping(simple_snapshot):
    from dataclasses import replace

    script = Path(__file__).resolve().parents[2] / "examples/gpu_batch_benchmark/benchmark_gpu_batch.py"
    independent_verify = runpy.run_path(str(script))["_independent_verify"]
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    start, goal = [-0.65, 0.35, 0.], [-0.4, 0.35, 0.]
    cfg = SolverConfig(waypoints=8, strict_ccd=True)
    req = MotionPlanRequest(start, goal, config=cfg)
    result = MotionPlanner(world).plan(req)
    assert result.success, result.reason

    def verify(request, candidate=result):
        return independent_verify(world, request, candidate, margin=cfg.margin, world_margin=cfg.margin,
                                  substeps=4, strict_ccd=True)

    assert verify(req)
    assert not verify(replace(req, goal=[-0.8, 0.35, 0.]))
    assert not verify(replace(req, start=goal))
    via = replace(req, waypoint_targets={2: result.positions[result.waypoint_indices[2]]})
    assert verify(via)
    assert not verify(via, replace(result, waypoint_indices=None))
    assert not verify(replace(req, waypoint_targets={2: start}))


def test_toppra_retimer_analytic_bounds_and_step1_guards(simple_snapshot):
    from gobot.planning import has_toppra_retimer, retime_trajectory
    from gobot.planning.retime import check_trajectory_bounds

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    # 1. Analytic 1-DOF optimality: 1 rad, vmax=1 rad/s, amax=1 rad/s^2 -> 2.00 s exact.
    vmax = np.array([1.0], dtype=np.float64)
    amax = np.array([1.0], dtype=np.float64)
    t1 = retime_trajectory(
        np.array([[0.0], [1.0]]), vmax, amax, stop_at_endpoints=True, spline_order=3, retimer="toppra"
    )
    assert t1.duration == pytest.approx(2.0, abs=1e-3)
    ok, reason, _ = check_trajectory_bounds(t1, vmax, amax)
    assert ok, reason

    # 2. Duplicate start/end waypoints preserve identical duration and endpoint velocities.
    t_dup = retime_trajectory(
        np.array([[0.0], [0.0], [0.5], [1.0], [1.0]]), vmax, amax, stop_at_endpoints=True, spline_order=3, retimer="toppra"
    )
    assert t_dup.duration == pytest.approx(2.0, abs=1e-3)
    np.testing.assert_allclose(t_dup.velocities[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(t_dup.velocities[-1], 0.0, atol=1e-12)

    # 2b. Interior duplicate waypoints must preserve an exact mid-trajectory stop (not be erased).
    t_stop = retime_trajectory(
        np.array([[0.0], [0.5], [0.5], [1.0]]), vmax, amax, stop_at_endpoints=True, spline_order=3, retimer="toppra"
    )
    assert t_stop.duration == pytest.approx(2.0 * np.sqrt(2.0), abs=2e-3)
    mid_rows = np.where(np.isclose(t_stop.positions[:, 0], 0.5, atol=1e-9))[0]
    assert len(mid_rows) >= 1 and np.allclose(t_stop.velocities[mid_rows], 0.0, atol=1e-12)

    # 2c. Non-finite waypoints (NaN / Inf) must raise ValueError rather than being skipped as duplicates.
    with pytest.raises(ValueError, match="finite"):
        retime_trajectory(np.array([[0.0], [np.nan], [1.0]]), vmax, amax, stop_at_endpoints=True, retimer="toppra")
    with pytest.raises(ValueError, match="finite"):
        retime_trajectory(np.array([[0.0], [np.inf], [1.0]]), vmax, amax, stop_at_endpoints=True, retimer="toppra")

    # 3. C^2 quintic with explicit jerk limits respects all bounds and zero endpoint vel/acc.
    jmax = np.array([5.0], dtype=np.float64)
    t5 = retime_trajectory(
        np.array([[0.0], [0.25], [0.5], [0.75], [1.0]]),
        vmax, amax, stop_at_endpoints=True, jerk_limits=jmax, spline_order=5, retimer="toppra",
    )
    ok5, reason5, _ = check_trajectory_bounds(t5, vmax, amax, jerk_limits=jmax, check_jerk=True)
    assert ok5, reason5
    np.testing.assert_allclose(t5.velocities[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(t5.velocities[-1], 0.0, atol=1e-12)
    np.testing.assert_allclose(t5.accelerations[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(t5.accelerations[-1], 0.0, atol=1e-12)

    # 4. Guards reject invalid retimer names, fixed dt, free endpoints, and order-3 start_acceleration / ddq_now.
    with pytest.raises(ValueError, match="retimer"):
        SolverConfig(retimer="unknown")
    with pytest.raises(ValueError, match="stop_at_endpoints"):
        SolverConfig(retimer="toppra", stop_at_endpoints=False)
    with pytest.raises(ValueError, match="free timing"):
        SolverConfig(retimer="toppra", stop_at_endpoints=True, dt=0.1)
    with pytest.raises(ValueError, match="free timing"):
        SolverConfig(retimer="toppra", stop_at_endpoints=True, retime=False)

    cfg_toppra = SolverConfig(waypoints=8, stop_at_endpoints=True, strict_ccd=True, retimer="toppra")
    with pytest.raises(ValueError, match="start_acceleration"):
        MotionPlanRequest([0.0, 0.0, 0.0], [0.1, 0.0, 0.0], start_acceleration=[0.1, 0.0, 0.0], config=cfg_toppra)

    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="coal")
    with pytest.raises(ValueError, match="ddq_now"):
        planner.replan(
            [-0.65, 0.35, 0.0], [0.0, 0.0, 0.0], ddq_now=[0.1, 0.0, 0.0],
            goal=[-0.4, 0.35, 0.0], config=cfg_toppra,
        )
    rep_ok = planner.replan([-0.65, 0.35, 0.0], [0.0, 0.0, 0.0], goal=[-0.4, 0.35, 0.0], config=cfg_toppra)
    assert rep_ok.success and rep_ok.trajectory is not None, rep_ok.reason
    assert rep_ok.diagnostics.retimer_solve_path not in ("", "builtin")
    assert (
        (rep_ok.diagnostics.retimer_solve_path == "step1_fallback_order5")
        == rep_ok.diagnostics.retimer_used_fallback
        == bool(rep_ok.diagnostics.retimer_fallback_reason)
    )


def test_toppra_step2a1_collinear_scurve_exact_and_dense_invariance():
    from gobot.planning import has_toppra_retimer, retime_trajectory
    from gobot.planning.retime import check_trajectory_bounds

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    # 1. All 4 closed-form 1-DOF rest-to-rest S-curve regimes match exact analytic durations.
    b1_tj = 4.0 / 20.0
    b1_ta = 0.5 * (-3.0 * b1_tj + np.sqrt(b1_tj * b1_tj + 4.0 * 1.0 / 4.0))
    b2_tj = np.cbrt(0.1 / (2.0 * 20.0))
    regimes = [
        (5.0, 2.0, 4.0, 20.0, 3.2),
        (5.0, 1.0, 10.0, 4.0, 6.0),
        (1.0, 5.0, 4.0, 20.0, 4.0 * b1_tj + 2.0 * b1_ta),
        (0.1, 5.0, 4.0, 20.0, 4.0 * b2_tj),
    ]
    for dist, vm, am, jm, expected_t in regimes:
        vmax = np.array([vm], dtype=np.float64)
        amax = np.array([am], dtype=np.float64)
        jmax = np.array([jm], dtype=np.float64)
        traj = retime_trajectory(
            np.array([[0.0], [dist]], dtype=np.float64),
            vmax, amax, stop_at_endpoints=True, jerk_limits=jmax, spline_order=5, retimer="toppra",
        )
        assert traj.duration == pytest.approx(expected_t, abs=1e-4)
        ok, reason, _ = check_trajectory_bounds(traj, vmax, amax, jerk_limits=jmax, check_jerk=True)
        assert ok, reason

    # 2. 7-DOF straight path: duration stays invariant across 2, 14, and 65 waypoints and beats builtin.
    q0 = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)
    q1 = np.array([1.2, 0.35, -0.6, -1.1, 0.8, 2.2, -0.5], dtype=np.float64)
    vmax = np.array([1.41, 1.41, 1.41, 1.41, 1.70, 1.70, 1.70], dtype=np.float64)
    amax = np.array([9.75, 4.875, 6.5, 8.125, 9.75, 13.0, 13.0], dtype=np.float64)
    jmax = np.full(7, 97.5, dtype=np.float64)

    durations = []
    for n_wp in (2, 14, 65):
        wp = np.linspace(q0, q1, n_wp)
        t_toppra = retime_trajectory(
            wp, vmax, amax, stop_at_endpoints=True, jerk_limits=jmax, spline_order=5, retimer="toppra"
        )
        ok, reason, _ = check_trajectory_bounds(t_toppra, vmax, amax, jerk_limits=jmax, check_jerk=True)
        assert ok, reason
        durations.append(t_toppra.duration)

    assert durations[1] == pytest.approx(durations[0], rel=1e-3)
    assert durations[2] == pytest.approx(durations[0], rel=1e-3)

    t_builtin_14 = retime_trajectory(
        np.linspace(q0, q1, 14), vmax, amax, stop_at_endpoints=True, jerk_limits=jmax, spline_order=5, retimer="builtin"
    )
    t_builtin_65 = retime_trajectory(
        np.linspace(q0, q1, 65), vmax, amax, stop_at_endpoints=True, jerk_limits=jmax, spline_order=5, retimer="builtin"
    )
    assert durations[1] < t_builtin_14.duration * 0.75
    assert durations[2] < t_builtin_65.duration * 0.25


def test_gpu_mujoco_warp_toppra_waypoint_indices(simple_snapshot):
    from gobot.planning import has_toppra_retimer

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")
    pytest.importorskip("mujoco_warp")
    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    planner = MotionPlanner(world, backend="mujoco_warp")
    cfg = SolverConfig(waypoints=8, stop_at_endpoints=True, strict_ccd=True, retimer="toppra")
    start = np.array([-0.65, 0.35, 0.0])
    goal = np.array([-0.40, 0.35, 0.0])
    outbound = MotionPlanRequest(start, goal, waypoint_targets={4: [-0.52, 0.38, 0.0]}, config=cfg)
    inbound = MotionPlanRequest(goal, start, waypoint_targets={3: [-0.49, 0.42, 0.0]}, config=cfg)

    single = planner.plan(outbound)
    batch = planner.plan_batch([outbound, inbound])
    assert len(batch.results) == 2
    for request, result in ((outbound, single), (outbound, batch.results[0]), (inbound, batch.results[1])):
        assert result.success, result.reason
        indices = result.waypoint_indices
        assert indices is not None and len(indices) == cfg.waypoints
        assert result.trajectory.num_waypoints > cfg.waypoints
        knots = result.trajectory.positions[indices]
        np.testing.assert_allclose(knots[0], request.start, atol=1e-6)
        np.testing.assert_allclose(knots[-1], request.goal, atol=1e-6)
        for slot, target in request.waypoint_targets.items():
            np.testing.assert_allclose(knots[slot], target, atol=1e-5)


def test_toppra_curved_panda_obstacle_avoidance_and_strict_ccd(panda_snapshot):
    from gobot.planning import has_toppra_retimer, retime_trajectory
    from gobot.planning.retime import check_trajectory_bounds

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    snapshot, (start_xyz, goal_xyz, _) = panda_snapshot
    ignored = [
        (("panda", a), ("panda", b))
        for a, b in (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    ]
    world = PlanningWorld.from_snapshot(snapshot, {"panda": "panda_link0"}, ignored_link_pairs=ignored)
    world.set_jerk_limits(np.minimum(world.jerk_limits, 150.0))
    planner = MotionPlanner(world, backend="coal")

    down = np.diag([-1.0, 1.0, -1.0]).astype(np.float64)
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)
    ik_s = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), start_xyz, down, 1e-4, 1e-2)],
        seed=world.initial_positions, num_seeds=4, margin=0.002, world_margin=0.002,
    )
    ik_g = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), goal_xyz, down, 1e-4, 1e-2)],
        seed=seed, num_seeds=4, margin=0.002, world_margin=0.002,
    )
    assert ik_s.success and ik_g.success

    for order in (3, 5):
        cfg_b = SolverConfig(
            waypoints=14, margin=0.002, world_margin=0.002,
            stop_at_endpoints=True, first_feasible=False, strict_ccd=True,
            spline_order=order, retimer="builtin",
        )
        cfg_t = SolverConfig(
            waypoints=14, margin=0.002, world_margin=0.002,
            stop_at_endpoints=True, first_feasible=False, strict_ccd=True,
            spline_order=order, retimer="toppra",
        )
        rb = planner.plan(MotionPlanRequest(ik_s.positions, ik_g.positions, config=cfg_b))
        rt = planner.plan(MotionPlanRequest(ik_s.positions, ik_g.positions, config=cfg_t))
        assert rb.success, rb.reason
        assert rt.success, rt.reason
        assert rt.waypoint_indices is not None and len(rt.waypoint_indices) == 14
        np.testing.assert_allclose(rt.trajectory.positions[rt.waypoint_indices[0]], ik_s.positions, atol=1e-6)
        np.testing.assert_allclose(rt.trajectory.positions[rt.waypoint_indices[-1]], ik_g.positions, atol=1e-6)

        ok_b, err_b, _ = check_trajectory_bounds(
            rt.trajectory, world.velocity_limits, world.acceleration_limits,
            lower_limits=world.lower_limits, upper_limits=world.upper_limits,
            jerk_limits=world.jerk_limits, check_jerk=(order == 5),
        )
        assert ok_b, err_b
        ok_c, err_c = world.validate_trajectory(
            rt.trajectory, margin=0.002, world_margin=0.002, strict_ccd=True, verify_original=True
        )
        assert ok_c, err_c

        # Compare playback durations with the same input waypoints and collision margins.
        retimed = retime_trajectory(
            rb.trajectory.positions, world.velocity_limits, world.acceleration_limits,
            stop_at_endpoints=True, jerk_limits=world.jerk_limits, spline_order=order,
            lower_limits=world.lower_limits, upper_limits=world.upper_limits, retimer="toppra",
        )
        ok, reason = world.validate_trajectory(
            retimed, margin=cfg_b.margin, world_margin=cfg_b.world_margin, strict_ccd=True, verify_original=True
        )
        assert ok, reason
        assert retimed.duration < rb.trajectory.duration, (
            f"order={order}: expected toppra ({retimed.duration:.3f}s) < builtin ({rb.trajectory.duration:.3f}s)"
        )


def test_toppra_step2a2_curved_dense_damped_and_diagnostics(panda_snapshot):
    from scipy.interpolate import CubicSpline
    from gobot import _coal_native as cn
    from gobot.planning import has_toppra_retimer, retime_trajectory
    from gobot.planning.retime import check_trajectory_bounds

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    snapshot, (start_xyz, goal_xyz, _) = panda_snapshot
    ignored = [
        (("panda", a), ("panda", b))
        for a, b in (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    ]
    world = PlanningWorld.from_snapshot(snapshot, {"panda": "panda_link0"}, ignored_link_pairs=ignored)
    world.set_jerk_limits(np.minimum(world.jerk_limits, 150.0))
    for name in list(world._native.shape_names()):
        if "pillar" in name.lower() or "obstacle" in name.lower():
            world.remove_obstacle(name)
    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    world.add_box("moving_obs", (0.08, 0.08, 0.44), np.array([mid_xy[0], mid_xy[1], 0.42], dtype=np.float64))
    planner = MotionPlanner(world, backend="coal")

    down = np.diag([-1.0, 1.0, -1.0]).astype(np.float64)
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)
    ik_s = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), start_xyz, down, 1e-4, 1e-2)],
        seed=seed, num_seeds=4, margin=0.002, world_margin=0.01,
    )
    ik_g = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), goal_xyz, down, 1e-4, 1e-2)],
        seed=seed, num_seeds=4, margin=0.002, world_margin=0.01,
    )
    assert ik_s.success and ik_g.success

    rb = planner.plan(
        MotionPlanRequest(
            ik_s.positions, ik_g.positions,
            config=SolverConfig(
                waypoints=14, margin=0.002, world_margin=0.01,
                stop_at_endpoints=True, first_feasible=False, strict_ccd=True,
                velocity_scale=0.65, acceleration_scale=0.65, jerk_scale=0.65,
                spline_order=5, retimer="builtin",
            ),
        )
    )
    assert rb.success, rb.reason

    wp14 = rb.trajectory.positions
    dedup = [wp14[0]]
    for row in wp14[1:]:
        if np.linalg.norm(row - dedup[-1]) > 1e-12:
            dedup.append(row)
    q14 = np.asarray(dedup, dtype=np.float64)
    s14 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q14, axis=0), axis=1))]
    cs = CubicSpline(s14, q14, bc_type="natural")
    wp65 = cs(np.linspace(0.0, s14[-1], 65))
    wp200 = cs(np.linspace(0.0, s14[-1], 200))

    vm = world.velocity_limits * 0.65
    am = world.acceleration_limits * 0.65
    jm = world.jerk_limits * 0.65

    durs = {}
    for n_wp, wp, max_dur in ((14, wp14, 1.55), (65, wp65, 1.80), (200, wp200, 1.90)):
        raw = cn.retime_toppra_with_diagnostics(wp, vm, am, True, None, jm, 5, None, None)
        diag = raw["diagnostics"]
        assert diag["solve_path"] == "curved_jerk_order5", f"n={n_wp}: unexpected diag={diag}"
        assert diag["used_fallback"] is False, f"n={n_wp}: unexpected fallback={diag}"
        wp_idx = raw["waypoint_indices"]
        assert len(wp_idx) == len(wp)
        np.testing.assert_allclose(raw["positions"][wp_idx], wp, atol=1e-11)

        tt = retime_trajectory(
            wp, vm, am, stop_at_endpoints=True, jerk_limits=jm, spline_order=5, retimer="toppra"
        )
        ok_b, err_b, _ = check_trajectory_bounds(tt, vm, am, jerk_limits=jm, check_jerk=True)
        assert ok_b, f"n={n_wp}: {err_b}"
        ok_c, err_c = world.validate_trajectory(
            tt, margin=0.002, world_margin=0.01, strict_ccd=True, verify_original=True
        )
        assert ok_c, f"n={n_wp}: {err_c}"
        assert tt.duration <= max_dur, f"n={n_wp}: duration {tt.duration:.4f}s > {max_dur:.2f}s"
        durs[n_wp] = tt.duration

    assert durs[65] <= durs[14] * 1.15
    assert durs[200] <= durs[14] * 1.25

    # Selective single-knot damping on curved path: only 1 interior stop, no stop-at-every-knot degeneration.
    ks = np.ones(len(wp14), dtype=np.float64)
    ks[len(wp14) // 2] = 0.5
    raw_d = cn.retime_toppra_with_diagnostics(wp14, vm, am, True, ks, jm, 5, None, None)
    assert raw_d["diagnostics"]["used_fallback"] is False
    tt_d = retime_trajectory(
        wp14, vm, am, stop_at_endpoints=True, knot_velocity_scales=ks,
        jerk_limits=jm, spline_order=5, retimer="toppra",
    )
    ok_d, err_d, _ = check_trajectory_bounds(tt_d, vm, am, jerk_limits=jm, check_jerk=True)
    assert ok_d, err_d
    idx_d = raw_d["waypoint_indices"]
    # Count unique interior dedup waypoints with zero speed.
    seen_rows = {idx_d[0], idx_d[-1]}
    interior_stops = 0
    for k in range(1, len(wp14) - 1):
        r = idx_d[k]
        if r in seen_rows:
            continue
        seen_rows.add(r)
        if np.linalg.norm(raw_d["velocities"][r]) < 1e-6:
            interior_stops += 1
    assert interior_stops == 1, f"Expected exactly 1 damped stop, got {interior_stops}"

    # Diagnostic consistency contract: (solve_path == "step1_fallback_order5") == used_fallback == bool(fallback_reason).
    def _assert_diag_consistent(d: dict) -> None:
        is_fb = d["solve_path"] == "step1_fallback_order5"
        assert is_fb == d["used_fallback"], f"Inconsistent fallback flag: {d}"
        assert d["used_fallback"] == bool(d["fallback_reason"]), f"Inconsistent fallback_reason: {d}"

    _assert_diag_consistent(raw_d["diagnostics"])

    raw_no_j = cn.retime_toppra_with_diagnostics(wp14, vm, am, True, None, None, 5, None, None)
    assert raw_no_j["diagnostics"]["solve_path"] == "standard_order5"
    assert raw_no_j["diagnostics"]["used_fallback"] is False
    assert raw_no_j["diagnostics"]["fallback_reason"] == ""
    _assert_diag_consistent(raw_no_j["diagnostics"])

    raw_inf_j = cn.retime_toppra_with_diagnostics(
        wp14, vm, am, True, None, np.full_like(jm, np.inf), 5, None, None
    )
    assert raw_inf_j["diagnostics"]["solve_path"] == "standard_order5"
    assert raw_inf_j["diagnostics"]["used_fallback"] is False
    assert raw_inf_j["diagnostics"]["fallback_reason"] == ""
    _assert_diag_consistent(raw_inf_j["diagnostics"])

    raw_fb = cn.retime_toppra_with_diagnostics(
        wp14, vm, am, True, None, np.full_like(jm, 1e6), 5, None, None
    )
    assert raw_fb["diagnostics"]["solve_path"] == "step1_fallback_order5"
    assert raw_fb["diagnostics"]["used_fallback"] is True
    assert bool(raw_fb["diagnostics"]["fallback_reason"])
    _assert_diag_consistent(raw_fb["diagnostics"])


def test_toppra_step2b1_moving_start_head_blend_and_junction_ccd(panda_snapshot):
    from gobot import _coal_native as cn
    from gobot.planning import has_toppra_retimer, retime_trajectory
    from gobot.planning.retime import check_trajectory_bounds

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    snapshot, (start_xyz, goal_xyz, _) = panda_snapshot
    ignored = [
        (("panda", a), ("panda", b))
        for a, b in (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    ]
    world = PlanningWorld.from_snapshot(snapshot, {"panda": "panda_link0"}, ignored_link_pairs=ignored)
    world.set_jerk_limits(np.minimum(world.jerk_limits, 150.0))
    planner = MotionPlanner(world, backend="coal")

    down = np.diag([-1.0, 1.0, -1.0]).astype(np.float64)
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)
    ik_s = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), start_xyz, down, 1e-4, 1e-2)],
        seed=world.initial_positions, num_seeds=4, margin=0.002, world_margin=0.002,
    )
    ik_g = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), goal_xyz, down, 1e-4, 1e-2)],
        seed=seed, num_seeds=4, margin=0.002, world_margin=0.002,
    )
    assert ik_s.success and ik_g.success

    # Obtain a real collision-free curved 7-DOF Panda path.
    base_res = planner.plan(
        MotionPlanRequest(
            ik_s.positions, ik_g.positions,
            config=SolverConfig(
                waypoints=14, margin=0.002, world_margin=0.002,
                stop_at_endpoints=True, first_feasible=False, strict_ccd=True,
                spline_order=5, retimer="builtin",
            ),
        )
    )
    assert base_res.success, base_res.reason
    wp = base_res.trajectory.positions
    dedup = [wp[0]]
    for row in wp[1:]:
        if np.linalg.norm(row - dedup[-1]) > 1e-12:
            dedup.append(row)
    wp_clean = np.asarray(dedup, dtype=np.float64)
    d0 = wp_clean[1] - wp_clean[0]
    u0 = d0 / np.linalg.norm(d0)
    # Build an orthogonal 7-DOF direction for transverse testing.
    ortho = np.zeros(7, dtype=np.float64)
    ortho[np.argmin(np.abs(u0))] = 1.0
    ortho = ortho - np.dot(ortho, u0) * u0
    ortho /= np.linalg.norm(ortho)

    vm = world.velocity_limits * 0.75
    am = world.acceleration_limits * 0.75
    jm = world.jerk_limits * 0.75
    lo = world.lower_limits
    hi = world.upper_limits

    # 1. Direct retiming with aligned, transverse, reversing v0 and non-zero a0 (order 3 & order 5).
    cases = [
        ("aligned", 0.6 * u0, 0.8 * u0),
        ("transverse", 0.4 * ortho, -0.6 * ortho),
        ("reversing", -0.5 * u0, -0.5 * u0),
        ("zero_v_nonzero_a", np.zeros(7, dtype=np.float64), 1.0 * u0),
    ]
    for name, v0, a0 in cases:
        for order in (3, 5):
            a_arg = a0 if order == 5 else None
            if name == "zero_v_nonzero_a" and order == 3:
                continue
            raw = cn.retime_toppra_with_diagnostics(
                wp_clean, vm, am, True, None, jm if order == 5 else None, order, lo, hi, v0, a_arg
            )
            diag = raw["diagnostics"]
            assert (diag["solve_path"] == "step1_fallback_order5") == diag["used_fallback"] == bool(diag["fallback_reason"])

            traj = retime_trajectory(
                wp_clean, vm, am, stop_at_endpoints=True,
                jerk_limits=jm if order == 5 else None,
                spline_order=order, start_velocity=v0, start_acceleration=a_arg,
                lower_limits=lo, upper_limits=hi, retimer="toppra",
            )
            np.testing.assert_allclose(traj.positions[0], wp_clean[0], atol=1e-11)
            np.testing.assert_allclose(traj.velocities[0], v0, atol=1e-11)
            np.testing.assert_allclose(traj.velocities[-1], 0.0, atol=1e-11)
            if order == 5:
                np.testing.assert_allclose(traj.accelerations[0], a0, atol=1e-11)
                np.testing.assert_allclose(traj.accelerations[-1], 0.0, atol=1e-11)

            # Junction continuity check at knot 1 (C^1 for order=3, C^2 for order=5).
            t1 = float(traj.times[1])
            eps = min(1e-7, 0.25 * t1, 0.25 * float(traj.times[2] - t1))
            pl, vl, al = traj.sample(t1 - eps)
            pr, vr, ar = traj.sample(t1 + eps)
            np.testing.assert_allclose(pl, pr, atol=1e-5, err_msg=f"{name} order={order} pos jump")
            np.testing.assert_allclose(vl, vr, atol=1e-4, err_msg=f"{name} order={order} vel jump")
            if order == 5:
                np.testing.assert_allclose(al, ar, atol=1e-3, err_msg=f"{name} order={order} acc jump")

            ok_b, err_b, _ = check_trajectory_bounds(
                traj, vm, am, lower_limits=lo, upper_limits=hi, jerk_limits=jm, check_jerk=(order == 5)
            )
            assert ok_b, f"{name} order={order}: {err_b}"

    # 2. Infeasible moving starts raise ValueError deterministically.
    v_at_max = np.zeros(7, dtype=np.float64)
    v_at_max[0] = vm[0]
    a_out = np.zeros(7, dtype=np.float64)
    a_out[0] = 1.0
    with pytest.raises(ValueError):
        retime_trajectory(
            wp_clean, vm, am, stop_at_endpoints=True, jerk_limits=jm, spline_order=5,
            start_velocity=v_at_max, start_acceleration=a_out, lower_limits=lo, upper_limits=hi, retimer="toppra",
        )
    # Insufficient braking distance before joint limit.
    wp_wall = wp_clean.copy()
    wp_wall[0, 0] = lo[0] + 0.01
    v_into_wall = np.zeros(7, dtype=np.float64)
    v_into_wall[0] = -1.5
    with pytest.raises(ValueError):
        retime_trajectory(
            wp_wall, vm, am, stop_at_endpoints=True, jerk_limits=jm, spline_order=5,
            start_velocity=v_into_wall, lower_limits=lo, upper_limits=hi, retimer="toppra",
        )

    # 3. End-to-end 7-DOF Panda MotionPlanner.plan() with moving start, obstacle, and strict CCD.
    for order in (3, 5):
        v_start = 0.5 * u0
        a_start = (0.6 * u0) if order == 5 else None
        req = MotionPlanRequest(
            ik_s.positions, ik_g.positions,
            start_velocity=v_start,
            start_acceleration=a_start,
            config=SolverConfig(
                waypoints=14, margin=0.002, world_margin=0.002,
                stop_at_endpoints=True, first_feasible=False, strict_ccd=True,
                spline_order=order, retimer="toppra",
            ),
        )
        res = planner.plan(req)
        assert res.success, f"Panda moving plan order={order}: {res.reason}"
        np.testing.assert_allclose(res.trajectory.velocities[0], v_start, atol=1e-8)
        if order == 5:
            np.testing.assert_allclose(res.trajectory.accelerations[0], a_start, atol=1e-8)
        ok_b, err_b, _ = check_trajectory_bounds(
            res.trajectory, world.velocity_limits, world.acceleration_limits,
            lower_limits=lo, upper_limits=hi, jerk_limits=world.jerk_limits, check_jerk=(order == 5),
        )
        assert ok_b, f"Panda moving bounds order={order}: {err_b}"
        ok_c, err_c = world.validate_trajectory(
            res.trajectory, margin=0.002, world_margin=0.002, strict_ccd=True, verify_original=True
        )
        assert ok_c, f"Panda moving CCD order={order}: {err_c}"


def test_coal_native_abi_layout_singleton_and_mesh_lifecycle(simple_snapshot):
    """Verify ABI layout parity, single ThreadPool across hidden-visibility _coal_native, and mesh lifecycle."""
    from gobot import _coal_native as cn
    from gobot.planning.world import _prepare_mesh_spec

    abi = cn.abi_info()
    assert abi["library"] == abi["module"], f"ABI mismatch between libgobot_planning and _coal_native: {abi}"
    assert abi["library"]["frame_align"] in (16, 32)
    assert abi["library"]["world_shape_size"] > 0
    assert abi["library"]["voxel_esdf_size"] > 0
    assert abi["library"]["l1_box_qp_result_size"] > 0
    assert abi["library"]["trajectory_native_size"] > 0
    assert abi["library"]["world_snapshot_size"] > 0
    assert abi["library"]["sqp_job_spec_size"] > 0
    assert abi["library"]["manifold_spline_check_result_size"] > 0
    assert abi["library"]["cartesian_plan_request_size"] > 0
    assert abi["library"]["preview_ik_result_size"] > 0
    assert abi["library"]["plan_result_size"] > 0

    addrs = cn.thread_pool_addresses()
    assert addrs["library"] != 0
    assert addrs["library"] == addrs["module"], (
        f"Duplicate ThreadPool singleton across hidden-visibility _coal_native: {addrs}"
    )

    world = PlanningWorld.from_snapshot(simple_snapshot, {"planning": "base"})
    q0 = np.array([-0.6, 0.35, 0.0], dtype=np.float64)
    verts = np.array(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
        dtype=np.float64,
    )
    tris = np.array([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3], dtype=np.uint32)
    spec = _prepare_mesh_spec({"type": 5, "vertices": verts, "indices": tris}, "abi_tetra")
    frame = np.eye(3, 4, dtype=np.float64)
    frame[:, 3] = [0.6, 0.6, 0.5]
    for i in range(50):
        name = f"abi_mesh_{i}"
        sh = cn.Shape(name, spec)
        world._native.add_shape(name, f"::{name}", -1, frame, 1, 1, sh)
        dists = world.collision_distances(q0, verify_original=True)
        assert np.isfinite(dists).all()
        world.remove_obstacle(name)


@pytest.mark.parametrize("order", [3, 5])
@pytest.mark.parametrize("points", [[0., 0.], [0., -0.1], [0., -0.1, -0.2]])
def test_toppra_rejects_infeasible_moving_head(order, points):
    from gobot import _coal_native as cn
    from gobot.planning import has_toppra_retimer

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")
    # Stopping requires at least 0.5, but the upper limit leaves only 0.01.
    with pytest.raises(ValueError, match="moving head infeasible on segment 0"):
        cn.retime_toppra_with_diagnostics(
            np.array(points)[:, None], np.array([2.]), np.array([1.]), True, None,
            np.array([10.]) if order == 5 else None, order, np.array([-1.]),
            np.array([0.01]), np.array([1.]), None,
        )


@pytest.mark.parametrize(
    "order,jmax,start_v",
    [
        (3, None, None),
        (3, None, [0.1]),
        (5, None, [0.1]),    # discrete knots stay <= 1.0, continuous quintic overshoots ~1.077
        (5, [10.0], None),
        (5, [10.0], [0.1]),
    ],
)
def test_toppra_diagnostics_and_retime_reject_tail_position_overshoot(order, jmax, start_v):
    from gobot import _coal_native as cn
    from gobot.planning import has_toppra_retimer, retime_trajectory

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    pts = np.array([0.0, 0.2, 0.99, 1.0, 0.2], dtype=np.float64)[:, None]
    vm = np.array([2.0], dtype=np.float64)
    am = np.array([1.0], dtype=np.float64)
    lo = np.array([-1.0], dtype=np.float64)
    hi = np.array([1.0], dtype=np.float64)
    jm = None if jmax is None else np.asarray(jmax, dtype=np.float64)
    v0 = None if start_v is None else np.asarray(start_v, dtype=np.float64)

    with pytest.raises(ValueError, match="joint position limits"):
        cn.retime_toppra_with_diagnostics(pts, vm, am, True, None, jm, order, lo, hi, v0, None)
    with pytest.raises(ValueError, match="joint position limits"):
        retime_trajectory(
            pts, vm, am, stop_at_endpoints=True, jerk_limits=jm, spline_order=order,
            start_velocity=v0, lower_limits=lo, upper_limits=hi, retimer="toppra",
        )

    # Damping the reversal knot recovers a certified trajectory within [-1, 1] while preserving v0.
    if order == 3 and v0 is not None:
        ks = np.array([1.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float64)
        raw = cn.retime_toppra_with_diagnostics(pts, vm, am, True, ks, None, 3, lo, hi, v0, None)
        assert float(np.max(raw["positions"])) <= 1.0 + 1e-6
        np.testing.assert_allclose(raw["velocities"][0], v0, atol=1e-12)


@pytest.mark.parametrize("order", [3, 5])
def test_toppra_step2b2a_online_replan_handoff_and_dynamic_obstacles(panda_snapshot, order):
    from gobot.planning import has_toppra_retimer
    from gobot.planning.retime import check_trajectory_bounds

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    def assert_retimer_diag_invariant(diag, *, allow_reused: bool = False):
        assert diag.retimer_solve_path not in ("", "builtin")
        if not allow_reused:
            assert diag.retimer_solve_path != "reused_prev"
        is_fb = diag.retimer_solve_path == "step1_fallback_order5"
        assert is_fb == diag.retimer_used_fallback == bool(diag.retimer_fallback_reason)

    snapshot, (start_xyz, goal_xyz, _) = panda_snapshot
    ignored = [
        (("panda", a), ("panda", b))
        for a, b in (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    ]
    world = PlanningWorld.from_snapshot(snapshot, {"panda": "panda_link0"}, ignored_link_pairs=ignored)
    for name in list(world._native.shape_names()):
        if "pillar" in name.lower() or "obstacle" in name.lower():
            world.remove_obstacle(name)
    world.set_jerk_limits(np.minimum(world.jerk_limits, 150.0))
    planner = MotionPlanner(world, backend="coal")

    down = np.diag([-1.0, 1.0, -1.0]).astype(np.float64)
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)
    ik_s = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), start_xyz, down, 1e-4, 1e-2)],
        seed=seed, num_seeds=4, margin=0.002, world_margin=0.01,
    )
    ik_g = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), goal_xyz, down, 1e-4, 1e-2)],
        seed=seed, num_seeds=4, margin=0.002, world_margin=0.01,
    )
    assert ik_s.success and ik_g.success
    q_start = ik_s.positions
    q_goal = ik_g.positions

    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    obs_size = (0.08, 0.08, 0.44)
    obs_clear = np.array([mid_xy[0] + 0.35, mid_xy[1] + 0.30, 0.42], dtype=np.float64)
    world.add_box("moving_pillar", obs_size, obs_clear)

    cfg = SolverConfig(
        waypoints=14,
        margin=0.002,
        world_margin=0.01,
        stop_at_endpoints=True,
        strict_ccd=True,
        spline_order=order,
        retimer="toppra",
        velocity_scale=0.8,
        acceleration_scale=0.8,
        jerk_scale=0.8,
    )
    init = planner.plan(MotionPlanRequest(q_start, q_goal, config=cfg))
    assert init.success and init.trajectory is not None, init.reason
    assert init.world_version == world.version
    assert_retimer_diag_invariant(init.diagnostics)
    ok_init, err_init = world.validate_trajectory(
        init.trajectory, margin=0.002, world_margin=0.01, strict_ccd=True, verify_original=True,
    )
    assert ok_init, err_init

    # Tick 1: Harmless obstacle motion + scheduled future handoff -> Stage 1 re-validates & reuses suffix.
    v_before = world.version
    world.update_obstacle_pose("moving_pillar", obs_clear + np.array([0.02, 0.02, 0.0]))
    assert world.version > v_before

    t_sw1 = min(0.15, 0.25 * init.trajectory.duration)
    q_h1, dq_h1, ddq_h1 = init.trajectory.sample(t_sw1)
    r1 = planner.replan(
        q_h1,
        dq_h1,
        ddq_now=(ddq_h1 if order == 5 else None),
        prev_traj=init.trajectory,
        t_on_prev=t_sw1,
        config=cfg,
        time_budget_s=1.0,
    )
    assert r1.success and r1.trajectory is not None, r1.reason
    assert r1.world_version == world.version
    assert r1.diagnostics.seed_strategy == "reused_prev"
    assert r1.diagnostics.retimer_solve_path == "reused_prev"
    assert not r1.diagnostics.retimer_used_fallback
    assert r1.diagnostics.retimer_fallback_reason == ""
    ok_r1, err_r1 = world.validate_trajectory(
        r1.trajectory, margin=0.002, world_margin=0.01, strict_ccd=True, verify_original=True,
    )
    assert ok_r1, err_r1
    p1, v1, a1 = r1.trajectory.sample(0.0)
    np.testing.assert_allclose(p1, q_h1, atol=1e-8)
    np.testing.assert_allclose(v1, dq_h1, atol=1e-8)
    if order == 5:
        np.testing.assert_allclose(a1, ddq_h1, atol=1e-8)

    # Tick 2: Dynamic obstacle sweeps into the remaining corridor -> stale reuse rejected, moving-start TOPP-RA detours.
    t_sw2 = min(0.05, 0.15 * r1.trajectory.duration)
    q_h2, dq_h2, ddq_h2 = r1.trajectory.sample(t_sw2)
    q_mid, _, _ = r1.trajectory.sample(0.55 * r1.trajectory.duration)
    mid_hand_pos, _ = world.link_pose(q_mid, ("panda", "panda_hand"))
    world.update_obstacle_pose("moving_pillar", np.array([mid_hand_pos[0], mid_hand_pos[1], 0.42], dtype=np.float64))
    assert r1.world_version != world.version
    ok_old, _ = world.validate_trajectory(r1.trajectory, margin=0.002, world_margin=0.01, strict_ccd=True)
    assert not ok_old

    r2 = planner.replan(
        q_h2,
        dq_h2,
        ddq_now=(ddq_h2 if order == 5 else None),
        prev_traj=r1.trajectory,
        t_on_prev=t_sw2,
        config=cfg,
        time_budget_s=1.5,
    )
    assert r2.success and r2.trajectory is not None, r2.reason
    assert r2.world_version == world.version
    assert r2.diagnostics.seed_strategy != "reused_prev"
    assert_retimer_diag_invariant(r2.diagnostics)

    p2, v2, a2 = r2.trajectory.sample(0.0)
    np.testing.assert_allclose(p2, q_h2, atol=1e-8)
    np.testing.assert_allclose(v2, dq_h2, atol=1e-8)
    if order == 5:
        np.testing.assert_allclose(a2, ddq_h2, atol=1e-8)
    np.testing.assert_allclose(r2.trajectory.velocities[-1], 0.0, atol=1e-6)
    if order == 5:
        np.testing.assert_allclose(r2.trajectory.accelerations[-1], 0.0, atol=1e-5)

    ok_b2, err_b2, _ = check_trajectory_bounds(
        r2.trajectory,
        world.velocity_limits * cfg.velocity_scale,
        world.acceleration_limits * cfg.acceleration_scale,
        lower_limits=world.lower_limits,
        upper_limits=world.upper_limits,
        jerk_limits=(world.jerk_limits * cfg.jerk_scale if order == 5 else None),
        check_jerk=(order == 5),
    )
    assert ok_b2, err_b2
    ok_c2, err_c2 = world.validate_trajectory(
        r2.trajectory, margin=0.002, world_margin=0.01, strict_ccd=True, verify_original=True,
    )
    assert ok_c2, err_c2

    # Tick 3: Scheduled future handoff + mid-motion goal shift -> C^1 / C^2 smooth redirection.
    t_sw3 = min(0.08, 0.25 * r2.trajectory.duration)
    q_h3, dq_h3, ddq_h3 = r2.trajectory.sample(t_sw3)
    q_goal_alt = q_goal.copy()
    q_goal_alt[6] = np.clip(q_goal_alt[6] + 0.35, world.lower_limits[6] + 0.05, world.upper_limits[6] - 0.05)
    q_goal_alt[5] = np.clip(q_goal_alt[5] + 0.10, world.lower_limits[5] + 0.05, world.upper_limits[5] - 0.05)
    assert world.collision_distances(q_goal_alt).min() > 0.015

    r3 = planner.replan(
        q_h3,
        dq_h3,
        ddq_now=(ddq_h3 if order == 5 else None),
        goal=q_goal_alt,
        prev_traj=r2.trajectory,
        t_on_prev=t_sw3,
        config=cfg,
        time_budget_s=1.5,
    )
    assert r3.success and r3.trajectory is not None, r3.reason
    assert r3.world_version == world.version
    assert r3.diagnostics.seed_strategy != "reused_prev"
    assert_retimer_diag_invariant(r3.diagnostics)

    p3, v3, a3 = r3.trajectory.sample(0.0)
    np.testing.assert_allclose(p3, q_h3, atol=1e-8)
    np.testing.assert_allclose(v3, dq_h3, atol=1e-8)
    if order == 5:
        np.testing.assert_allclose(a3, ddq_h3, atol=1e-8)
    np.testing.assert_allclose(r3.trajectory.positions[-1], q_goal_alt, atol=1e-6)
    ok_b3, err_b3, _ = check_trajectory_bounds(
        r3.trajectory,
        world.velocity_limits * cfg.velocity_scale,
        world.acceleration_limits * cfg.acceleration_scale,
        lower_limits=world.lower_limits,
        upper_limits=world.upper_limits,
        jerk_limits=(world.jerk_limits * cfg.jerk_scale if order == 5 else None),
        check_jerk=(order == 5),
    )
    assert ok_b3, err_b3
    ok_c3, err_c3 = world.validate_trajectory(
        r3.trajectory, margin=0.002, world_margin=0.01, strict_ccd=True, verify_original=True,
    )
    assert ok_c3, err_c3


@pytest.mark.parametrize("order", [3, 5])
def test_toppra_step2b2b_online_safety_braking_prefix_stale_cancel_estop_and_recovery(panda_snapshot, order):
    from gobot.planning import (
        CancelToken,
        ExecutionState,
        HandoffOutcome,
        OnlineTrajectoryExecutor,
        PlanDiscardReason,
        has_toppra_retimer,
        slice_trajectory_interval,
    )
    from gobot.planning.retime import check_trajectory_bounds

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    snapshot, (start_xyz, goal_xyz, _) = panda_snapshot
    ignored = [
        (("panda", a), ("panda", b))
        for a, b in (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    ]
    world = PlanningWorld.from_snapshot(snapshot, {"panda": "panda_link0"}, ignored_link_pairs=ignored)
    for name in list(world._native.shape_names()):
        if "pillar" in name.lower() or "obstacle" in name.lower():
            world.remove_obstacle(name)
    world.set_jerk_limits(np.minimum(world.jerk_limits, 150.0))
    planner = MotionPlanner(world, backend="coal")

    down = np.diag([-1.0, 1.0, -1.0]).astype(np.float64)
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)
    ik_s = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), start_xyz, down, 1e-4, 1e-2)],
        seed=seed, num_seeds=4, margin=0.002, world_margin=0.01,
    )
    ik_g = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), goal_xyz, down, 1e-4, 1e-2)],
        seed=seed, num_seeds=4, margin=0.002, world_margin=0.01,
    )
    assert ik_s.success and ik_g.success
    q_start, q_goal = ik_s.positions, ik_g.positions

    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    world.add_box("far_bg", (0.08, 0.08, 0.20), np.array([mid_xy[0] + 0.55, mid_xy[1] + 0.55, 0.42]))

    cfg = SolverConfig(
        waypoints=14,
        margin=0.002,
        world_margin=0.01,
        stop_at_endpoints=True,
        strict_ccd=True,
        spline_order=order,
        retimer="toppra",
        velocity_scale=0.55,
        acceleration_scale=0.80,
        jerk_scale=0.80,
    )
    init = planner.plan(MotionPlanRequest(q_start, q_goal, config=cfg))
    assert init.success and init.trajectory is not None, init.reason

    # Verify slice_trajectory_interval exactness in Python.
    dur = init.trajectory.duration
    sub = slice_trajectory_interval(init.trajectory, 0.10 * dur, 0.35 * dur)
    np.testing.assert_allclose(sub.duration, 0.25 * dur, atol=1e-11)
    p_orig, v_orig, a_orig = init.trajectory.sample(0.22 * dur)
    p_sub, v_sub, a_sub = sub.sample(0.12 * dur)
    np.testing.assert_allclose(p_sub, p_orig, atol=1e-11)
    np.testing.assert_allclose(v_sub, v_orig, atol=1e-10)
    if order == 5:
        np.testing.assert_allclose(a_sub, a_orig, atol=1e-9)

    executor = OnlineTrajectoryExecutor(world, cfg)
    st0 = executor.start_trajectory(init)
    assert st0.state == ExecutionState.EXECUTING
    assert st0.outcome == HandoffOutcome.COMMITTED

    t_now = 0.05 * dur
    t_handoff = 0.65 * dur
    q_sw, dq_sw, ddq_sw = init.trajectory.sample(t_handoff)

    # 1a. Timeout rejection -> discarded cleanly, continues safe active trajectory.
    ex_1a = OnlineTrajectoryExecutor(world, cfg)
    assert ex_1a.start_trajectory(init).outcome == HandoffOutcome.COMMITTED
    to_res = planner.replan(
        q_sw, dq_sw, prev_traj=init.trajectory, ddq_now=(ddq_sw if order == 5 else None),
        t_on_prev=t_handoff, time_budget_s=1e-6, config=cfg,
    )
    assert not to_res.success and to_res.diagnostics.timed_out
    st_to = ex_1a.commit_replan(to_res, t_now, t_handoff)
    assert st_to.state == ExecutionState.EXECUTING
    assert st_to.outcome == HandoffOutcome.CONTINUED_ACTIVE
    assert st_to.discard_reason == PlanDiscardReason.TIMED_OUT

    # 1b. Cancellation via CancelToken -> discarded cleanly.
    ex_1b = OnlineTrajectoryExecutor(world, cfg)
    assert ex_1b.start_trajectory(init).outcome == HandoffOutcome.COMMITTED
    tok = CancelToken()
    tok.cancel()
    assert tok.is_cancelled
    c_res = planner.replan(
        q_sw, dq_sw, prev_traj=init.trajectory, ddq_now=(ddq_sw if order == 5 else None),
        t_on_prev=t_handoff, config=cfg, cancel=tok,
    )
    assert not c_res.success and c_res.diagnostics.cancelled
    st_c = ex_1b.commit_replan(c_res, t_now, t_handoff)
    assert st_c.state == ExecutionState.EXECUTING
    assert st_c.outcome == HandoffOutcome.CONTINUED_ACTIVE
    assert st_c.discard_reason == PlanDiscardReason.CANCELLED

    # 1c. Stale world_version rejection when world updates while planning on older pinned snapshot (P2).
    ex_1c = OnlineTrajectoryExecutor(world, cfg)
    assert ex_1c.start_trajectory(init).outcome == HandoffOutcome.COMMITTED
    old_snap = world.snapshot()
    world.update_obstacle_pose("far_bg", np.array([mid_xy[0] + 0.58, mid_xy[1] + 0.58, 0.42]))
    stale_res = planner.replan(
        q_sw, dq_sw, prev_traj=init.trajectory, ddq_now=(ddq_sw if order == 5 else None),
        t_on_prev=t_handoff, config=cfg, snapshot=old_snap,
    )
    assert stale_res.success and stale_res.world_version != world.version
    st_stale = ex_1c.commit_replan(stale_res, t_now, t_handoff)
    assert st_stale.state == ExecutionState.EXECUTING
    assert st_stale.outcome == HandoffOutcome.CONTINUED_ACTIVE
    assert st_stale.discard_reason == PlanDiscardReason.STALE_WORLD_VERSION

    # 2. P1: Obstacle intrudes into [t_now, t_handoff] prefix while [t_handoff, T] stays clear.
    #    Replan targeting t_handoff succeeds, but executor rejects handoff and enters certified Braking!
    q_now, dq_now, ddq_now = init.trajectory.sample(t_now)
    q_intrude, _, _ = init.trajectory.sample(0.32 * dur)
    hand_intrude, _ = world.link_pose(q_intrude, ("panda", "panda_hand"))
    world.add_box("prefix_intruder", (0.05, 0.05, 0.16), np.array([hand_intrude[0], hand_intrude[1], hand_intrude[2]]))
    assert world.collision_distances(q_now).min() > 0.02
    assert world.collision_distances(q_sw).min() > 0.02

    ok_suffix_plan = planner.replan(
        q_sw, dq_sw, prev_traj=init.trajectory, ddq_now=(ddq_sw if order == 5 else None),
        t_on_prev=t_handoff, config=cfg, time_budget_s=1.5,
    )
    assert ok_suffix_plan.success and ok_suffix_plan.world_version == world.version, ok_suffix_plan.reason

    st_brk = executor.commit_replan(ok_suffix_plan, t_now, t_handoff)
    assert not st_brk.prefix_safe
    assert st_brk.discard_reason == PlanDiscardReason.UNSAFE_EXECUTION_PREFIX
    assert st_brk.state == ExecutionState.BRAKING
    assert st_brk.outcome == HandoffOutcome.ENTERED_BRAKING
    assert st_brk.braking_certified
    brake_traj = executor.active_trajectory
    assert brake_traj is not None

    bp0, bv0, ba0 = brake_traj.sample(0.0)
    np.testing.assert_allclose(bp0, q_now, atol=1e-8)
    np.testing.assert_allclose(bv0, dq_now, atol=1e-8)
    if order == 5:
        np.testing.assert_allclose(ba0, ddq_now, atol=1e-8)
    np.testing.assert_allclose(brake_traj.velocities[-1], 0.0, atol=1e-6)
    if order == 5:
        np.testing.assert_allclose(brake_traj.accelerations[-1], 0.0, atol=1e-5)

    ok_b, err_b, _ = check_trajectory_bounds(
        brake_traj,
        world.velocity_limits * cfg.velocity_scale,
        world.acceleration_limits * cfg.acceleration_scale,
        lower_limits=world.lower_limits,
        upper_limits=world.upper_limits,
        jerk_limits=(world.jerk_limits * cfg.jerk_scale if order == 5 else None),
        check_jerk=(order == 5),
    )
    assert ok_b, err_b
    ok_c, err_c = world.validate_trajectory(
        brake_traj, margin=cfg.margin, world_margin=cfg.effective_world_margin,
        strict_ccd=True, verify_original=True,
    )
    assert ok_c, err_c

    # 3 & 5. Advance braking to STOPPED, clear intruder, replan with TOPP-RA and recover to EXECUTING.
    for _ in range(60):
        if executor.state != ExecutionState.BRAKING:
            break
        bstep = executor.advance_braking(0.05)
        assert bstep.state != ExecutionState.EMERGENCY_STOP, bstep.reason
    assert executor.state == ExecutionState.STOPPED
    q_stopped = executor.stopped_position
    assert q_stopped is not None

    world.remove_obstacle("prefix_intruder")
    rec_plan = planner.replan(
        q_stopped, np.zeros(7, dtype=np.float64),
        ddq_now=(np.zeros(7, dtype=np.float64) if order == 5 else None),
        goal=q_goal, config=cfg, time_budget_s=1.5,
    )
    assert rec_plan.success and rec_plan.trajectory is not None, rec_plan.reason
    st_rec = executor.commit_replan(rec_plan, 0.0, 0.0)
    assert st_rec.state == ExecutionState.EXECUTING
    assert st_rec.outcome == HandoffOutcome.COMMITTED
    assert executor.active_trajectory is not None
    np.testing.assert_allclose(executor.active_trajectory.positions[-1], q_goal, atol=1e-6)

    # 4. Uncertifiable braking -> independent latching EMERGENCY_STOP -> safe reset -> recovery.
    active = executor.active_trajectory
    t_mid = 0.25 * active.duration
    q_m, dq_m, ddq_m = active.sample(t_mid)
    hand_m, _ = world.link_pose(q_m, ("panda", "panda_hand"))
    world.add_box("estop_blocker", (0.24, 0.24, 0.24), hand_m)

    # Direct plan_braking_trajectory must refuse to return an uncertified braking trajectory.
    fail_brk = planner.plan_braking_trajectory(
        q_m, dq_m, ddq_now=(ddq_m if order == 5 else None), config=cfg,
    )
    assert not fail_brk.success and fail_brk.trajectory is None and fail_brk.reason

    st_estop = executor.validate_prefix_or_brake(t_mid, min(t_mid + 0.05, active.duration))
    assert st_estop.state == ExecutionState.EMERGENCY_STOP
    assert st_estop.outcome == HandoffOutcome.TRIGGERED_EMERGENCY_STOP
    assert not st_estop.braking_certified
    assert not executor.has_active_trajectory

    # Latched: normal commit and colliding reset are rejected.
    st_latched = executor.commit_replan(rec_plan, 0.0, 0.0)
    assert st_latched.state == ExecutionState.EMERGENCY_STOP
    assert st_latched.outcome == HandoffOutcome.REJECTED_IN_EMERGENCY_STOP
    assert st_latched.discard_reason == PlanDiscardReason.EMERGENCY_STOP_LATCHED

    st_bad_rst = executor.reset_from_emergency_stop(q_m)
    assert st_bad_rst.state == ExecutionState.EMERGENCY_STOP
    assert st_bad_rst.outcome == HandoffOutcome.REJECTED_IN_EMERGENCY_STOP

    # Clear blocker -> explicit safe reset unlocks STOPPED -> fresh TOPP-RA plan recovers EXECUTING.
    world.remove_obstacle("estop_blocker")
    st_ok_rst = executor.reset_from_emergency_stop(q_m)
    assert st_ok_rst.state == ExecutionState.STOPPED
    assert st_ok_rst.outcome == HandoffOutcome.REACHED_STOPPED

    post_plan = planner.replan(
        q_m, np.zeros(7, dtype=np.float64),
        ddq_now=(np.zeros(7, dtype=np.float64) if order == 5 else None),
        goal=q_goal, config=cfg, time_budget_s=1.5,
    )
    assert post_plan.success and post_plan.trajectory is not None, post_plan.reason
    st_post = executor.commit_replan(post_plan, 0.0, 0.0)
    assert st_post.state == ExecutionState.EXECUTING
    assert st_post.outcome == HandoffOutcome.COMMITTED


@pytest.mark.parametrize("order", [3, 5])
def test_toppra_step2b2b_executor_start_guards_and_candidate_recertification(panda_snapshot, order):
    from gobot.planning import (
        ExecutionState,
        HandoffOutcome,
        OnlineTrajectoryExecutor,
        PlanDiscardReason,
        PlanResult,
        Trajectory,
        has_toppra_retimer,
    )

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    snapshot, (start_xyz, goal_xyz, _) = panda_snapshot
    ignored = [
        (("panda", a), ("panda", b))
        for a, b in (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    ]
    world = PlanningWorld.from_snapshot(snapshot, {"panda": "panda_link0"}, ignored_link_pairs=ignored)
    for name in list(world._native.shape_names()):
        if "pillar" in name.lower() or "obstacle" in name.lower():
            world.remove_obstacle(name)
    world.set_jerk_limits(np.minimum(world.jerk_limits, 150.0))
    planner = MotionPlanner(world, backend="coal")

    down = np.diag([-1.0, 1.0, -1.0]).astype(np.float64)
    seed = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, -2.3], dtype=np.float64)
    ik_s = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), start_xyz, down, 1e-4, 1e-2)],
        seed=seed, num_seeds=4, margin=0.002, world_margin=0.01,
    )
    ik_g = planner.solve_ik(
        [PoseConstraint(("panda", "panda_hand"), goal_xyz, down, 1e-4, 1e-2)],
        seed=seed, num_seeds=4, margin=0.002, world_margin=0.01,
    )
    assert ik_s.success and ik_g.success
    q_start, q_goal = ik_s.positions, ik_g.positions

    mid_xy = 0.5 * (start_xyz[:2] + goal_xyz[:2])
    world.add_box("far_bg", (0.08, 0.08, 0.20), np.array([mid_xy[0] + 0.55, mid_xy[1] + 0.55, 0.42]))

    cfg = SolverConfig(
        waypoints=14,
        margin=0.002,
        world_margin=0.01,
        stop_at_endpoints=True,
        strict_ccd=True,
        spline_order=order,
        retimer="toppra",
        velocity_scale=0.55,
        acceleration_scale=0.80,
        jerk_scale=0.80,
    )
    init = planner.plan(MotionPlanRequest(q_start, q_goal, config=cfg))
    assert init.success and init.trajectory is not None, init.reason
    dur = init.trajectory.duration

    # P1-2: Mutated trajectory in Python (same world_version!) MUST be rejected by start_trajectory().
    bad_pos = init.trajectory.positions.copy()
    bad_pos[2, 0] = 100.0
    tampered_init = PlanResult(
        trajectory=Trajectory(
            times=init.trajectory.times.copy(),
            positions=bad_pos,
            velocities=init.trajectory.velocities.copy(),
            accelerations=init.trajectory.accelerations.copy(),
            dt=init.trajectory.dt,
            spline_order=init.trajectory.spline_order,
        ),
        initial_positions=init.initial_positions,
        goal_index=init.goal_index,
        reason=init.reason,
        diagnostics=init.diagnostics,
        world_version=init.world_version,
        waypoint_indices=init.waypoint_indices,
    )
    ex_fresh = OnlineTrajectoryExecutor(world, cfg)
    st_tamp = ex_fresh.start_trajectory(tampered_init)
    assert st_tamp.state == ExecutionState.IDLE
    assert st_tamp.discard_reason == PlanDiscardReason.CANDIDATE_UNCERTIFIED
    assert not ex_fresh.has_active_trajectory

    # Mismatched spline_order and non-monotonic timestamps also rejected.
    wrong_order = PlanResult(
        trajectory=Trajectory(
            times=init.trajectory.times.copy(),
            positions=init.trajectory.positions.copy(),
            velocities=init.trajectory.velocities.copy(),
            accelerations=init.trajectory.accelerations.copy(),
            dt=init.trajectory.dt,
            spline_order=(3 if order == 5 else 5),
        ),
        initial_positions=init.initial_positions,
        goal_index=init.goal_index,
        reason=None,
        diagnostics=init.diagnostics,
        world_version=init.world_version,
        waypoint_indices=init.waypoint_indices,
    )
    assert ex_fresh.start_trajectory(wrong_order).discard_reason == PlanDiscardReason.CANDIDATE_UNCERTIFIED

    bad_times = init.trajectory.times.copy()
    bad_times[2] = bad_times[1] - 0.01
    nonmono = PlanResult(
        trajectory=Trajectory(
            times=bad_times,
            positions=init.trajectory.positions.copy(),
            velocities=init.trajectory.velocities.copy(),
            accelerations=init.trajectory.accelerations.copy(),
            dt=None,
            spline_order=order,
        ),
        initial_positions=init.initial_positions,
        goal_index=init.goal_index,
        reason=None,
        diagnostics=init.diagnostics,
        world_version=init.world_version,
        waypoint_indices=init.waypoint_indices,
    )
    assert ex_fresh.start_trajectory(nonmono).discard_reason == PlanDiscardReason.CANDIDATE_UNCERTIFIED

    # P1-1: Start cleanly from IDLE, advance via timeout at 65%, then verify start_trajectory() is BLOCKED!
    executor = OnlineTrajectoryExecutor(world, cfg)
    assert executor.start_trajectory(init).outcome == HandoffOutcome.COMMITTED

    t_now = 0.05 * dur
    t_sw = 0.65 * dur
    q_sw, dq_sw, ddq_sw = init.trajectory.sample(t_sw)
    to_res = planner.replan(
        q_sw, dq_sw, prev_traj=init.trajectory, ddq_now=(ddq_sw if order == 5 else None),
        t_on_prev=t_sw, time_budget_s=1e-6, config=cfg,
    )
    st_to = executor.commit_replan(to_res, t_now, t_sw)
    assert st_to.outcome == HandoffOutcome.CONTINUED_ACTIVE
    assert np.isclose(executor.t_on_active, t_sw, atol=1e-12)

    st_restart = executor.start_trajectory(init)
    assert st_restart.state == ExecutionState.EXECUTING
    assert st_restart.outcome == HandoffOutcome.CONTINUED_ACTIVE
    assert st_restart.discard_reason == PlanDiscardReason.INVALID_EXECUTOR_STATE
    assert not st_restart.prefix_safe
    assert np.isclose(executor.t_on_active, t_sw, atol=1e-12)

    # P1 (time monotonicity) + P2 (prefix_safe=False when rejected without certifying current prefix):
    st_rewind = executor.commit_replan(init, 0.0, 0.0)
    assert st_rewind.state == ExecutionState.EXECUTING
    assert st_rewind.outcome == HandoffOutcome.CONTINUED_ACTIVE
    assert st_rewind.discard_reason == PlanDiscardReason.INVALID_EXECUTION_TIME
    assert not st_rewind.prefix_safe
    assert np.isclose(executor.t_on_active, t_sw, atol=1e-12)
    assert executor.active_trajectory is not None
    assert np.isclose(executor.active_trajectory.duration, dur, atol=1e-12)

    st_rewind_mid = executor.commit_replan(init, 0.30 * dur, t_sw)
    assert st_rewind_mid.state == ExecutionState.EXECUTING
    assert st_rewind_mid.outcome == HandoffOutcome.CONTINUED_ACTIVE
    assert st_rewind_mid.discard_reason == PlanDiscardReason.INVALID_EXECUTION_TIME
    assert not st_rewind_mid.prefix_safe
    assert np.isclose(executor.t_on_active, t_sw, atol=1e-12)

    st_pref_rewind = executor.validate_prefix_or_brake(0.0, 0.05)
    assert st_pref_rewind.state == ExecutionState.EXECUTING
    assert st_pref_rewind.outcome == HandoffOutcome.CONTINUED_ACTIVE
    assert st_pref_rewind.discard_reason == PlanDiscardReason.INVALID_EXECUTION_TIME
    assert not st_pref_rewind.prefix_safe
    assert np.isclose(executor.t_on_active, t_sw, atol=1e-12)

    # P1-2 in commit_replan(): tampered candidate rejected; when old suffix is blocked, triggers certified Braking!
    executor = OnlineTrajectoryExecutor(world, cfg)
    assert executor.start_trajectory(init).outcome == HandoffOutcome.COMMITTED
    t_a = 0.03 * dur
    t_b = 0.08 * dur
    t_c = 0.35 * dur
    qb, dqb, ddqb = init.trajectory.sample(t_b)
    valid_rep = planner.replan(
        qb, dqb, prev_traj=init.trajectory, ddq_now=(ddqb if order == 5 else None),
        t_on_prev=t_b, config=cfg, time_budget_s=1.5,
    )
    assert valid_rep.success and valid_rep.trajectory is not None

    bad_rep_pos = valid_rep.trajectory.positions.copy()
    bad_rep_pos[2, 0] = 100.0
    tampered_rep = PlanResult(
        trajectory=Trajectory(
            times=valid_rep.trajectory.times.copy(),
            positions=bad_rep_pos,
            velocities=valid_rep.trajectory.velocities.copy(),
            accelerations=valid_rep.trajectory.accelerations.copy(),
            dt=valid_rep.trajectory.dt,
            spline_order=order,
        ),
        initial_positions=valid_rep.initial_positions,
        goal_index=valid_rep.goal_index,
        reason=None,
        diagnostics=valid_rep.diagnostics,
        world_version=valid_rep.world_version,
        waypoint_indices=valid_rep.waypoint_indices,
    )
    st_tamp_safe = executor.commit_replan(tampered_rep, t_a, t_b)
    assert st_tamp_safe.state == ExecutionState.EXECUTING
    assert st_tamp_safe.outcome == HandoffOutcome.CONTINUED_ACTIVE
    assert st_tamp_safe.discard_reason == PlanDiscardReason.CANDIDATE_UNCERTIFIED

    # Block remaining suffix beyond t_c while keeping [t_b, t_c] prefix safe -> tampered candidate forces Braking!
    q_late, _, _ = init.trajectory.sample(0.88 * dur)
    hand_late, _ = world.link_pose(q_late, ("panda", "panda_hand"))
    world.add_box("tamper_late_wall", (0.08, 0.08, 0.24), hand_late)
    tampered_rep_cur = PlanResult(
        trajectory=tampered_rep.trajectory,
        initial_positions=tampered_rep.initial_positions,
        goal_index=tampered_rep.goal_index,
        reason=None,
        diagnostics=tampered_rep.diagnostics,
        world_version=world.version,
        waypoint_indices=tampered_rep.waypoint_indices,
    )
    st_tamp_brk = executor.commit_replan(tampered_rep_cur, t_b, t_c)
    assert st_tamp_brk.prefix_safe
    assert st_tamp_brk.discard_reason == PlanDiscardReason.CANDIDATE_UNCERTIFIED
    assert st_tamp_brk.state == ExecutionState.BRAKING
    assert st_tamp_brk.outcome == HandoffOutcome.ENTERED_BRAKING
    assert st_tamp_brk.braking_certified

    # P1-1: start_trajectory() MUST be rejected while BRAKING!
    st_brk_start = executor.start_trajectory(init)
    assert st_brk_start.state == ExecutionState.BRAKING
    assert st_brk_start.outcome == HandoffOutcome.CONTINUED_BRAKING
    assert st_brk_start.discard_reason == PlanDiscardReason.INVALID_EXECUTOR_STATE

    # P1 (braking time monotonicity): advance braking, then verify stale/regressed commit_replan()
    # and validate_prefix_or_brake() are BOTH rejected with INVALID_EXECUTION_TIME!
    assert executor.active_trajectory is not None
    bdur = executor.active_trajectory.duration
    assert bdur > 0.04
    st_brk_step = executor.advance_braking(min(0.05, 0.4 * bdur))
    assert st_brk_step.state == ExecutionState.BRAKING
    t_brk_cur = executor.t_on_active
    assert t_brk_cur > 0.0

    st_brk_rewind = executor.commit_replan(init, 0.0, 0.5 * t_brk_cur)
    assert st_brk_rewind.state == ExecutionState.BRAKING
    assert st_brk_rewind.outcome == HandoffOutcome.CONTINUED_BRAKING
    assert st_brk_rewind.discard_reason == PlanDiscardReason.INVALID_EXECUTION_TIME
    assert not st_brk_rewind.prefix_safe
    assert st_brk_rewind.braking_certified
    assert np.isclose(executor.t_on_active, t_brk_cur, atol=1e-12)

    st_brk_pref_rewind = executor.validate_prefix_or_brake(0.0, 0.5 * t_brk_cur)
    assert st_brk_pref_rewind.state == ExecutionState.BRAKING
    assert st_brk_pref_rewind.outcome == HandoffOutcome.CONTINUED_BRAKING
    assert st_brk_pref_rewind.discard_reason == PlanDiscardReason.INVALID_EXECUTION_TIME
    assert not st_brk_pref_rewind.prefix_safe
    assert st_brk_pref_rewind.braking_certified
    assert np.isclose(executor.t_on_active, t_brk_cur, atol=1e-12)

    # Monotonic commit_replan() while BRAKING advances cleanly without error.
    next_tb = min(t_brk_cur + 0.02, bdur)
    st_brk_fwd = executor.commit_replan(init, t_brk_cur, next_tb)
    assert st_brk_fwd.state != ExecutionState.EMERGENCY_STOP
    assert st_brk_fwd.discard_reason == PlanDiscardReason.NONE
    assert np.isclose(executor.t_on_active, next_tb, atol=1e-12)

    # Finish braking to STOPPED, clear obstacle, verify start_trajectory() from STOPPED enforces continuity!
    for _ in range(60):
        if executor.state != ExecutionState.BRAKING:
            break
        assert executor.advance_braking(0.05).state != ExecutionState.EMERGENCY_STOP
    assert executor.state == ExecutionState.STOPPED
    q_stopped = executor.stopped_position
    assert q_stopped is not None
    world.remove_obstacle("tamper_late_wall")

    # Plan starting at q_start != q_stopped must be rejected with HANDOFF_DISCONTINUITY!
    plan_from_orig = planner.plan(MotionPlanRequest(q_start, q_goal, config=cfg))
    assert plan_from_orig.success
    st_stop_disc = executor.start_trajectory(plan_from_orig)
    assert st_stop_disc.state == ExecutionState.STOPPED
    assert st_stop_disc.discard_reason == PlanDiscardReason.HANDOFF_DISCONTINUITY
    assert st_stop_disc.max_pos_jump > 1e-3

    # Plan starting cleanly at (q_stopped, 0[, 0]) is certified and recovers to EXECUTING!
    plan_from_stop = planner.plan(MotionPlanRequest(q_stopped, q_goal, config=cfg))
    assert plan_from_stop.success
    st_stop_ok = executor.start_trajectory(plan_from_stop)
    assert st_stop_ok.state == ExecutionState.EXECUTING
    assert st_stop_ok.outcome == HandoffOutcome.COMMITTED
    assert st_stop_ok.discard_reason == PlanDiscardReason.NONE


@pytest.mark.parametrize("order", [3, 5])
def test_toppra_step2b2c_20hz_benchmark_and_stress_scenarios(panda_snapshot, order):
    """Step 2b-2c Acceptance: 7-DOF Panda 20 Hz benchmark & 5-scenario stress suite with full certification."""
    import importlib.util
    from gobot.planning import has_toppra_retimer

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    demo_path = Path(__file__).resolve().parents[2] / "examples" / "reactive_replanning" / "demo.py"
    spec = importlib.util.spec_from_file_location("reactive_replanning_demo_step2b2c", demo_path)
    assert spec is not None and spec.loader is not None
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    results = demo.run_benchmark_suite(
        hz=20.0,
        spline_order=order,
        retimer="toppra",
        jerk_limit=(80.0 if order == 5 else None),
        strict_ccd=True,
        verbose=False,
    )
    assert set(results.keys()) == {
        "static",
        "dynamic_coal",
        "dynamic_esdf",
        "high_freq_version",
        "timeout_cancel",
        "brake_recover",
        "wallclock_overrun",
    }

    import os

    is_ci = bool(os.environ.get("CI"))
    p95_budget_ms = 100.0 if is_ci else 50.0
    max_overrun_rate = 0.15 if is_ci else 0.05

    for name, s in results.items():
        assert s["reached_goal"], f"[{name} order={order}] did not reach goal: {s}"
        assert s["max_pos_jump"] <= 1e-6, f"[{name}] pos jump {s['max_pos_jump']}"
        assert s["max_vel_jump"] <= 1e-5, f"[{name}] vel jump {s['max_vel_jump']}"
        if order == 5:
            assert s["max_acc_jump"] <= 1e-4, f"[{name}] acc jump {s['max_acc_jump']}"

        # Verify staged timing breakdown is populated & finite (20 Hz 50 ms budget includes full certification).
        st = s["stages"]
        for stage_key in ("replan", "prefix_validate", "candidate_certify", "executor_total", "full_tick"):
            assert st[stage_key]["count"] > 0, f"[{name}] missing timing samples for {stage_key}"
            for stat_key in ("p50_ms", "p95_ms", "p99_ms", "max_ms"):
                val = st[stage_key][stat_key]
                assert np.isfinite(val) and val >= 0.0, f"[{name}] invalid {stage_key}.{stat_key}={val}"
        if name != "wallclock_overrun":
            assert st["full_tick"]["p50_ms"] <= 50.0, (
                f"[{name} order={order}] full-tick P50 exceeded 50 ms 20 Hz budget: {st['full_tick']}"
            )
            assert st["full_tick"]["p95_ms"] <= p95_budget_ms, (
                f"[{name} order={order}] full-tick P95 exceeded {p95_budget_ms:.0f} ms budget: {st['full_tick']}"
            )
            assert s["overrun_rate"] <= max_overrun_rate, f"[{name} order={order}] overrun rate too high: {s}"

    # Scenario 1: Static continuous replanning.
    st_static = results["static"]
    assert st_static["legs_completed"] == st_static["legs_target"] == 2
    assert st_static["success_rate"] == pytest.approx(1.0)
    assert st_static["braking_triggers"] == 0
    assert st_static["estop_triggers"] == 0
    assert "reused_prev" in st_static["solve_paths"]
    assert st_static["fresh_replan_count"] >= 6

    # Scenario 2: Dynamic obstacle intrusion (Coal & ESDF).
    for dyn_key in ("dynamic_coal", "dynamic_esdf"):
        sd = results[dyn_key]
        assert sd["success_rate"] >= 0.90, f"[{dyn_key} order={order}] low success rate: {sd}"
        assert sd["estop_triggers"] == 0, f"[{dyn_key} order={order}] unexpected E-stop: {sd}"
        assert "reused_prev" in sd["paths"]
        assert ("warm_start" in sd["paths"]) or ("global_fallback" in sd["paths"])

    # Scenario 3: High-frequency world_version updates (stale discard integrity).
    shf = results["high_freq_version"]
    assert shf["stale_rejection_integrity"] and shf["stale_commits"] == 0
    assert shf["injected_stale_ticks"] > 0
    assert shf["stale_discards"] >= shf["injected_stale_ticks"]
    assert shf["background_version_updates"] > 0
    assert shf["estop_triggers"] == 0

    # Scenario 4: Forced timeouts & cooperative cancellations (safe continuation + braking fallback).
    stc = results["timeout_cancel"]
    assert stc["forced_timeouts"] >= 2
    assert stc["forced_cancels"] >= 2
    assert stc["safe_continued_on_fault"] >= 2
    assert stc["braked_on_blocked_fault"] >= 1
    assert stc["recoveries"] >= 1
    assert stc["estop_triggers"] == 0
    assert stc["discard_reasons"].get("timed_out", 0) >= 2
    assert stc["discard_reasons"].get("cancelled", 0) >= 2
    assert stc["stages"]["braking_certify"]["count"] >= 1

    # Scenario 5: Repeated braking -> Stopped -> recovery + E-stop latch/reset long-term stability.
    sbr = results["brake_recover"]
    assert sbr["completed_brake_cycles"] >= 5
    assert sbr["estop_reset_verified"]
    assert sbr["recoveries"] >= 6
    assert sbr["braking_triggers"] >= 5
    assert sbr["stages"]["braking_certify"]["count"] >= 5

    # Scenario 6 (P1/P2): Real wall-clock > 50 ms overrun & late-handoff braking continuity verification.
    swo = results["wallclock_overrun"]
    assert swo["wallclock_overrun_ticks"] == 3
    if is_ci:
        assert swo["overrun_count"] >= 3
    else:
        assert swo["overrun_count"] == 3  # only the 3 artificially delayed > 65 ms ticks overran 50 ms
    assert swo["max_overrun_elapsed_ms"] >= 50.0
    assert swo["late_safe_rejected"] == 1
    assert swo["backdate_rejected"] == 1
    assert swo["late_blocked_braked"] == 1
    assert swo["late_prefix_braked"] == 1
    assert swo["max_brake_pos_jump"] <= 1e-8, f"late brake pos jump {swo['max_brake_pos_jump']}"
    assert swo["max_brake_vel_jump"] <= 1e-8, f"late brake vel jump {swo['max_brake_vel_jump']}"
    if order == 5:
        assert swo["max_brake_acc_jump"] <= 1e-8, f"late brake acc jump {swo['max_brake_acc_jump']}"
    assert swo["recoveries"] >= 2
    assert swo["estop_triggers"] == 0
    assert swo["stages"]["braking_certify"]["count"] >= 2


def test_order5_braking_knot_separation_along_panda_trajectory_and_adversarial_states(panda_snapshot):
    """Regression: order-5 multi-joint S-curve braking must separate near-colliding knots without jerk overshoot."""
    import importlib.util
    from gobot.planning import MotionPlanRequest, MotionPlanner, has_toppra_retimer

    if not has_toppra_retimer():
        pytest.skip("Built with GOB_BUILD_TOPPRA=OFF")

    demo_path = Path(__file__).resolve().parents[2] / "examples" / "reactive_replanning" / "demo.py"
    spec = importlib.util.spec_from_file_location("reactive_replanning_demo_brake_reg", demo_path)
    assert spec is not None and spec.loader is not None
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    world, start_xyz, goal_xyz, down = demo._load_panda_world("coal", jerk_limit=80.0)
    planner = MotionPlanner(world, backend="coal")
    q_start, q_goal = demo._solve_start_goal_ik(planner, start_xyz, goal_xyz, down, world_margin=0.01)
    cfg = demo._default_solver_config(
        mode="coal",
        spline_order=5,
        strict_ccd=True,
        retimer="toppra",
        velocity_scale=0.55,
        acceleration_scale=0.75,
        jerk_scale=0.75,
    )
    init = planner.plan(MotionPlanRequest(start=q_start, goal=q_goal, config=cfg))
    assert init.success and init.trajectory is not None
    traj = init.trajectory

    # 1) Dense sweep across the entire Panda order-5 trajectory must certify 100% of braking states.
    for t in np.linspace(0.0, traj.duration, 150):
        q, dq, ddq = traj.sample(float(t))
        b = planner.plan_braking_trajectory(q, dq, ddq_now=ddq, config=cfg)
        assert b.success and b.trajectory is not None, f"braking failed at t={t:.4f}: {b.reason}"
        bp0, bv0, ba0 = b.trajectory.sample(0.0)
        assert np.max(np.abs(bp0 - q)) <= 1e-8
        assert np.max(np.abs(bv0 - dq)) <= 1e-8
        assert np.max(np.abs(ba0 - ddq)) <= 1e-8

    # 2) Captured CI/wallclock-overrun & adversarial multi-joint knot-collision states in open pose.
    q_open = np.array([-1.5, -0.3, 0.0, -1.8, 0.0, 1.5, 0.5])
    b_ident = planner.plan_braking_trajectory(
        q_open, np.full(7, 0.3), ddq_now=np.full(7, -1.5), config=cfg
    )
    assert b_ident.success and b_ident.trajectory is not None

    adversarial = [
        ("captured_overrun_state",
         np.array([-0.33611, 0.13276, 0.0839, -2.06898, 0.00399, 2.44613, -2.3745]),
         np.array([0.23569, -0.19155, 0.13555, -0.08653, -0.02175, -0.07022, 0.19725]),
         np.array([1.31414, -1.01264, 0.73356, -0.43365, -0.12536, -0.35387, 1.19452]),
         None),
        ("near_identical_7dof_1e-9",
         q_open,
         np.array([0.3 + i * 1e-9 for i in range(7)]),
         np.array([-1.5 + i * 1e-9 for i in range(7)]),
         1.25 * b_ident.trajectory.duration),
        ("near_single_phase_boundary",
         q_open,
         np.array([0.07191, 0.12214, 0.00554, 0.02487, -0.04617, 0.01596, 0.09203]),
         np.array([-2.1592, -3.67995, -0.16356, -0.74882, 1.3895, -0.48076, -2.7648]),
         None),
        ("near_amax_saturation",
         q_open,
         np.full(7, 0.5),
         np.array([-7.5 + e for e in [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1]]),
         None),
        ("mixed_near_rest_residuals",
         q_open,
         np.array([0.4, 1e-6, 1e-5, 1e-4, 1e-3, 5e-3, 0.0]),
         np.array([1.2, 0.0, 1e-5, -1e-4, 1e-3, -0.02, 1e-5]),
         None),
    ]
    for label, q, dq, ddq, max_dur in adversarial:
        b = planner.plan_braking_trajectory(q, dq, ddq_now=ddq, config=cfg)
        assert b.success and b.trajectory is not None, f"[{label}] failed: {b.reason}"
        if max_dur is not None:
            assert b.trajectory.duration <= max_dur, (
                f"[{label}] duration {b.trajectory.duration:.4f}s exceeded bound {max_dur:.4f}s"
            )


@pytest.mark.parametrize("order", [3, 5])
def test_trajectory_json_v1_roundtrip_and_online_executor_certification(panda_snapshot, tmp_path, order):
    """Step B-1b: .gtraj.json Schema v1 round-trip, strict validation, permutation, and OnlineTrajectoryExecutor handoff."""
    import json
    from gobot.planning import (
        ExecutionState,
        HandoffOutcome,
        MotionPlanRequest,
        MotionPlanner,
        OnlineTrajectoryExecutor,
        PlanDiscardReason,
        PlanningWorld,
        SolverConfig,
        Trajectory,
        has_toppra_retimer,
    )

    snapshot, _ = panda_snapshot
    ignored = [
        (("panda", a), ("panda", b))
        for a, b in (("panda_link0", "panda_link2"), ("panda_link4", "panda_link6"), ("panda_link7", "panda_hand"))
    ]
    world = PlanningWorld.from_snapshot(snapshot, {"panda": "panda_link0"}, ignored_link_pairs=ignored)
    if order == 5:
        world.set_jerk_limits(np.full(world.num_joints, 100.0))

    q_start = np.array([0.0, -0.5, 0.0, -1.8, 0.0, 1.5, 0.785], dtype=np.float64)
    q_goal = q_start.copy()
    q_goal[0] += 0.35
    q_goal[3] += 0.20

    cfg = SolverConfig(
        waypoints=12,
        margin=0.002,
        world_margin=0.01,
        spline_order=order,
        retimer=("toppra" if has_toppra_retimer() else "builtin"),
        stop_at_endpoints=True,
        strict_ccd=True,
    )
    planner = MotionPlanner(world, backend="coal")
    plan = planner.plan(MotionPlanRequest(start=q_start, goal=q_goal, config=cfg))
    assert plan.success and plan.trajectory is not None, f"plan failed: {plan.reason}"
    traj = plan.trajectory

    # 1. Save & load .gtraj.json Schema v1 with canonical joint names and metadata.
    out_file = tmp_path / f"panda_order{order}.gtraj.json"
    traj.save_json(
        out_file,
        joint_names=world.joint_names,
        robot_name="panda",
        metadata={"retimer": cfg.retimer, "strict_ccd": True},
    )
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["format"] == "gobot.trajectory"
    assert raw["robot_name"] == "panda"
    assert raw["spline_order"] == order
    assert raw["dt"] is None
    assert raw["joint_names"] == [f"{r}::{j}" for r, j in world.joint_names]

    loaded = Trajectory.load_json(out_file)
    assert loaded.spline_order == order
    assert loaded.robot_name == "panda"
    assert loaded.joint_names == tuple(f"{r}::{j}" for r, j in world.joint_names)
    assert loaded.metadata == {"retimer": cfg.retimer, "strict_ccd": True}
    assert np.allclose(loaded.times, traj.times, atol=1e-12)
    assert np.allclose(loaded.positions, traj.positions, atol=1e-12)
    assert np.allclose(loaded.velocities, traj.velocities, atol=1e-12)
    assert np.allclose(loaded.accelerations, traj.accelerations, atol=1e-12)

    # 2. Certify imported trajectory and start OnlineTrajectoryExecutor without weakening its checks.
    certified = world.certify_trajectory_as_plan_result(loaded, cfg)
    assert certified.success and certified.trajectory is not None, f"certify failed: {certified.reason}"
    assert certified.world_version == world.version

    executor = OnlineTrajectoryExecutor(world, cfg)
    step = executor.start_trajectory(certified)
    assert step.outcome == HandoffOutcome.COMMITTED, f"executor rejected certified trajectory: {step}"
    assert step.state == ExecutionState.EXECUTING

    # 3. Reversed short-name permutation reorders cleanly and passes OnlineTrajectoryExecutor.
    perm_raw = json.loads(out_file.read_text(encoding="utf-8"))
    perm_raw["joint_names"] = [j for _, j in reversed(world.joint_names)]
    for key in ("positions", "velocities", "accelerations"):
        perm_raw[key] = [list(reversed(row)) for row in perm_raw[key]]
    perm_file = tmp_path / f"panda_perm_order{order}.gtraj.json"
    perm_file.write_text(json.dumps(perm_raw, indent=2), encoding="utf-8")

    perm_loaded = Trajectory.load_json(perm_file)
    perm_cert = world.certify_trajectory_as_plan_result(perm_loaded, cfg)
    assert perm_cert.success and perm_cert.trajectory is not None, f"perm certify failed: {perm_cert.reason}"
    assert np.allclose(perm_cert.trajectory.positions, traj.positions, atol=1e-12)
    exec_perm = OnlineTrajectoryExecutor(world, cfg)
    assert exec_perm.start_trajectory(perm_cert).outcome == HandoffOutcome.COMMITTED

    # 4. Strict JSON parser rejections (corrupt schema, NaN/Inf, bool-as-int, non-monotonic, duplicates, ragged).
    for label, mutate in [
        ("bad_schema", lambda d: d.__setitem__("schema_version", 2)),
        ("overflow_schema", lambda d: d.__setitem__("schema_version", 4294967297)),
        ("bool_schema", lambda d: d.__setitem__("schema_version", True)),
        ("bad_format", lambda d: d.__setitem__("format", "other")),
        ("bad_order", lambda d: d.__setitem__("spline_order", 4)),
        ("overflow_order", lambda d: d.__setitem__("spline_order", 4294967301)),
        ("bad_dt", lambda d: d.__setitem__("dt", 0.0)),
        ("dup_time", lambda d: d["times"].__setitem__(1, d["times"][0])),
        ("dup_joint", lambda d: d["joint_names"].__setitem__(1, d["joint_names"][0])),
        ("ragged_row", lambda d: d["positions"][0].pop()),
    ]:
        bad = json.loads(out_file.read_text(encoding="utf-8"))
        mutate(bad)
        with pytest.raises(ValueError, match="."):
            Trajectory.from_dict(bad)

    nan_file = tmp_path / "nan_const.gtraj.json"
    nan_file.write_text(
        out_file.read_text(encoding="utf-8").replace("0.0,", "NaN,", 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-standard JSON"):
        Trajectory.load_json(nan_file)

    # 5. All 6 execution eligibility gates reject bad trajectories with clear reasons.
    # Gate 3: missing joint, unknown joint, spline_order mismatch.
    missing_raw = json.loads(out_file.read_text(encoding="utf-8"))
    missing_raw["joint_names"].pop()
    for key in ("positions", "velocities", "accelerations"):
        missing_raw[key] = [row[:-1] for row in missing_raw[key]]
    assert not world.certify_trajectory_as_plan_result(Trajectory.from_dict(missing_raw), cfg).success

    wrong_robot_raw = json.loads(out_file.read_text(encoding="utf-8"))
    wrong_robot_raw["joint_names"][0] = "other::panda_joint1"
    assert not world.certify_trajectory_as_plan_result(Trajectory.from_dict(wrong_robot_raw), cfg).success

    other_order_cfg = SolverConfig(spline_order=(5 if order == 3 else 3), stop_at_endpoints=True)
    assert not world.certify_trajectory_as_plan_result(loaded, other_order_cfg).success

    # Gate 2: non-zero time origin (both 0.25 s and 5e-10 s > 1e-12 unified contract).
    for shift_s in (0.25, 5e-10):
        t_shift = Trajectory(
            times=loaded.times + shift_s,
            positions=loaded.positions,
            velocities=loaded.velocities,
            accelerations=loaded.accelerations,
            spline_order=order,
            joint_names=loaded.joint_names,
        )
        assert not world.certify_trajectory_as_plan_result(t_shift, cfg).success

    # P2-1: Unified endpoint rest tolerances (|v| <= 1e-6, quintic |a| <= 1e-5) match OnlineTrajectoryExecutor.
    def _make_two_knot(dur: float, *, v0: float = 0.0, v1: float = 0.0, a0: float = 0.0, a1: float = 0.0, p1_delta: float = 0.0) -> Trajectory:
        pos = np.vstack([q_start, q_start])
        pos[1, 0] += p1_delta
        vel = np.zeros_like(pos)
        acc = np.zeros_like(pos)
        vel[0, 0] = v0
        vel[1, 0] = v1
        acc[0, 0] = a0
        acc[1, 0] = a1
        return Trajectory(
            times=np.array([0.0, dur], dtype=np.float64),
            positions=pos,
            velocities=vel,
            accelerations=acc,
            spline_order=order,
            joint_names=loaded.joint_names,
        )

    # 1 s trajectory with v_goal = 5e-5 rad/s (> 1e-6, < old 1e-4) must be rejected by BOTH certifier and executor.
    t_vgoal_small = _make_two_knot(1.0, v1=5e-5)
    assert not world.certify_trajectory_as_plan_result(t_vgoal_small, cfg).success
    from gobot.planning.types import PlanDiagnostics, PlanResult
    raw_vgoal = PlanResult(trajectory=t_vgoal_small, diagnostics=PlanDiagnostics(), world_version=world.version)
    assert OnlineTrajectoryExecutor(world, cfg).start_trajectory(raw_vgoal).discard_reason == PlanDiscardReason.CANDIDATE_UNCERTIFIED

    t_vstart_small = _make_two_knot(1.0, v0=5e-5)
    assert not world.certify_trajectory_as_plan_result(t_vstart_small, cfg, require_stationary_start=True).success

    if order == 5:
        t_agoal_small = _make_two_knot(1.0, a1=5e-5)
        assert not world.certify_trajectory_as_plan_result(t_agoal_small, cfg).success
        raw_agoal = PlanResult(trajectory=t_agoal_small, diagnostics=PlanDiagnostics(), world_version=world.version)
        assert OnlineTrajectoryExecutor(world, cfg).start_trajectory(raw_agoal).discard_reason == PlanDiscardReason.CANDIDATE_UNCERTIFIED

        t_astart_small = _make_two_knot(1.0, a0=5e-5)
        assert not world.certify_trajectory_as_plan_result(t_astart_small, cfg, require_stationary_start=True).success

    # Gate 5: moving start (velocity, plus quintic acceleration).
    v_move = loaded.velocities.copy()
    v_move[0, 0] = 0.05
    t_move_start = Trajectory(
        times=loaded.times,
        positions=loaded.positions,
        velocities=v_move,
        accelerations=loaded.accelerations,
        spline_order=order,
        joint_names=loaded.joint_names,
    )
    assert not world.certify_trajectory_as_plan_result(t_move_start, cfg).success
    if order == 5:
        a_move = loaded.accelerations.copy()
        a_move[0, 0] = 0.05
        t_move_acc = Trajectory(
            times=loaded.times,
            positions=loaded.positions,
            velocities=loaded.velocities,
            accelerations=a_move,
            spline_order=order,
            joint_names=loaded.joint_names,
        )
        assert not world.certify_trajectory_as_plan_result(t_move_acc, cfg).success

    # Gate 6: non-stationary goal.
    v_goal = loaded.velocities.copy()
    v_goal[-1, 0] = 0.05
    t_bad_goal = Trajectory(
        times=loaded.times,
        positions=loaded.positions,
        velocities=v_goal,
        accelerations=loaded.accelerations,
        spline_order=order,
        joint_names=loaded.joint_names,
    )
    assert not world.certify_trajectory_as_plan_result(t_bad_goal, cfg).success

    # Gate 4: locked/inactive joint drift (both discrete waypoint drift AND continuous interior spline drift).
    sub_group = world.joint_names[1:]  # lock panda_joint1
    assert not world.certify_trajectory_as_plan_result(loaded, cfg, group=sub_group).success

    if order == 5:
        drift_cases = [
            ("o5_1000s_9e-7", _make_two_knot(1000.0, a0=9e-7, a1=9e-7)),
            ("o5_40000s_9e-10", _make_two_knot(40000.0, a0=9e-10, a1=9e-10)),
            ("o5_40000s_antisym", _make_two_knot(40000.0, a0=9e-10, a1=-9e-10)),
            ("o5_short_acc_spike", _make_two_knot(0.01, v0=9e-10, v1=-9e-10)),
        ]
    else:
        drift_cases = [
            ("o3_40000s_9e-10", _make_two_knot(40000.0, v0=9e-10, v1=-9e-10)),
            ("o3_short_vel_spike", _make_two_knot(0.01, p1_delta=5e-10)),
        ]
    for label, drift_traj in drift_cases:
        c_drift = world.certify_trajectory_as_plan_result(drift_traj, cfg, group=sub_group)
        assert not c_drift.success, f"[{label}] certifier unexpectedly accepted interior locked-joint drift"
        ex_drift = OnlineTrajectoryExecutor(world, cfg, group=sub_group)
        pr_drift = PlanResult(trajectory=drift_traj, diagnostics=PlanDiagnostics(), world_version=world.version)
        st_drift = ex_drift.start_trajectory(pr_drift)
        assert st_drift.outcome != HandoffOutcome.COMMITTED, f"[{label}] executor unexpectedly committed locked-joint drift"
        assert st_drift.discard_reason == PlanDiscardReason.CANDIDATE_UNCERTIFIED, f"[{label}] unexpected discard: {st_drift}"

    # Verify a genuinely locked trajectory with exact zero drift passes both certifier and executor.
    locked_ok_traj = _make_two_knot(1.0)
    c_lok = world.certify_trajectory_as_plan_result(locked_ok_traj, cfg, group=sub_group)
    assert c_lok.success, f"genuinely locked trajectory rejected: {c_lok.reason}"
    ex_lok = OnlineTrajectoryExecutor(world, cfg, group=sub_group)
    assert ex_lok.start_trajectory(c_lok).outcome == HandoffOutcome.COMMITTED

    # Gate 1: out-of-limits position and world obstacle collision.
    p_oob = loaded.positions.copy()
    p_oob[1, 0] = 100.0
    t_oob = Trajectory(
        times=loaded.times,
        positions=p_oob,
        velocities=loaded.velocities,
        accelerations=loaded.accelerations,
        spline_order=order,
        joint_names=loaded.joint_names,
    )
    assert not world.certify_trajectory_as_plan_result(t_oob, cfg).success

    # Mutating world after certifying must STILL be rejected as STALE_WORLD_VERSION by OnlineTrajectoryExecutor!
    world.add_box("blocking_box", (0.20, 0.20, 0.20), np.array([0.01, 0.0, 0.30]))
    exec_stale = OnlineTrajectoryExecutor(world, cfg)
    stale_step = exec_stale.start_trajectory(certified)
    assert stale_step.discard_reason == PlanDiscardReason.STALE_WORLD_VERSION
    assert not world.certify_trajectory_as_plan_result(loaded, cfg).success
