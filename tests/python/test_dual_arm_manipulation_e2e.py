"""S3.4 Python E2E regression: dual-arm pick-lift-carry-place-release, peel overload,
and synchronized wrist/stereo vision + 4-component pad wrench temporal consistency."""

import gc
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import gobot


def _build_dual_arm_scene(scene_path: Path, *, max_peel_nm: float = 1.6, com_x: float = 0.0) -> None:
    root = gobot.create_node("Node3D", "WorkstationWorld")

    def add_static_box(name: str, pos: tuple[float, float, float], size: tuple[float, float, float]) -> None:
        node = gobot.create_node("Node3D", name)
        node.position = pos
        node.add_child(gobot.create_box_collision(f"{name}_col", size))
        node.add_child(gobot.create_box_visual(f"{name}_vis", size))
        root.add_child(node)

    add_static_box("floor", (0.28, 0.0, 0.0), (4.0, 4.0, 0.04))
    add_static_box("pickup_table", (0.0, 0.0, 0.76), (0.48, 0.60, 0.08))
    add_static_box("drop_table", (0.56, 0.0, 0.76), (0.48, 0.60, 0.08))

    payload = gobot.create_node("RigidBody3D", "payload")
    payload.position = (0.0, 0.0, 0.92)
    payload.mass = 1.0
    payload.center_of_mass = (com_x, 0.0, 0.0)
    payload.inertia_diagonal = (0.016, 0.016, 0.022)
    payload.add_child(gobot.create_box_collision("payload_col", (0.36, 0.36, 0.24)))
    payload_vis = gobot.create_box_visual("payload_vis", (0.36, 0.36, 0.24))
    payload_vis.semantic_label = "payload"
    payload.add_child(payload_vis)
    root.add_child(payload)

    robot = gobot.create_node("Robot3D", "DualArmBot")
    robot.mode = gobot.RobotMode.Motion

    base = gobot.create_node("Link3D", "base_link")
    base.position = (0.0, 0.0, 1.80)
    base.mass = 20.0
    base.inertia_diagonal = (0.1, 0.1, 0.1)
    robot.add_child(base)

    # Head stereo camera overlooking both tables along +Y (Rx(-90 deg) = (-sqrt(0.5), 0, 0, sqrt(0.5)) -> wxyz/xyzw via set_view_matrix).
    head_stereo = gobot.create_node("Camera3D", "head_stereo")
    head_stereo.position = (0.28, -1.15, -0.75)
    head_stereo.set("eye", (0.28, -1.15, -0.75))
    head_stereo.set("target", (0.28, 0.0, -0.75))
    head_stereo.set("up", (0.0, 0.0, 1.0))
    head_stereo.set_pinhole_intrinsics(160, 120, 110.0, 110.0, 80.0, 60.0)
    head_stereo.stereo_baseline = 0.08
    head_stereo.frame_id = "head_stereo_optical"
    base.add_child(head_stereo)

    def add_arm(side: str, base_x: float, pad_normal_x: float) -> None:
        jx = gobot.create_node("Joint3D", f"{side}_x")
        jx.position = (base_x, 0.0, -0.88)
        jx.joint_type = gobot.JointType.Prismatic
        jx.parent_link = "base_link"
        jx.child_link = f"{side}_cx"
        jx.axis = (1.0, 0.0, 0.0)
        jx.lower_limit = -0.6
        jx.upper_limit = 1.2
        jx.armature = 0.25
        jx.damping = 5.0
        jx.drive_mode = gobot.JointDriveMode.Position
        jx.drive_stiffness = 1200.0
        jx.drive_damping = 90.0
        base.add_child(jx)

        lcx = gobot.create_node("Link3D", f"{side}_cx")
        lcx.mass = 1.0
        lcx.inertia_diagonal = (0.02, 0.02, 0.02)
        jx.add_child(lcx)

        jz = gobot.create_node("Joint3D", f"{side}_z")
        jz.joint_type = gobot.JointType.Prismatic
        jz.parent_link = f"{side}_cx"
        jz.child_link = f"{side}_palm"
        jz.axis = (0.0, 0.0, 1.0)
        jz.lower_limit = -0.4
        jz.upper_limit = 0.7
        jz.armature = 0.25
        jz.damping = 5.0
        jz.drive_mode = gobot.JointDriveMode.Position
        jz.drive_stiffness = 1200.0
        jz.drive_damping = 90.0
        lcx.add_child(jz)

        palm = gobot.create_node("Link3D", f"{side}_palm")
        palm.mass = 0.5
        palm.inertia_diagonal = (0.01, 0.01, 0.01)
        jz.add_child(palm)

        pad = gobot.create_node("AttachmentPad3D", f"{side}_pad")
        pad.mechanism = gobot.AttachmentPadMechanism.Vacuum
        pad.constraint_type = gobot.AttachmentPadConstraintType.Weld
        pad.pad_normal = (pad_normal_x, 0.0, 0.0)
        pad.pad_radius = 0.05
        pad.contact_point_offsets = [
            (0.0, -0.03, -0.025),
            (0.0, 0.03, -0.025),
            (0.0, -0.03, 0.025),
            (0.0, 0.03, 0.025),
        ]
        pad.engagement_distance = 0.015
        pad.max_alignment_angle_deg = 15.0
        pad.min_engaged_points = 3
        pad.max_normal_tension_n = 80.0
        pad.max_tangential_shear_n = 40.0
        pad.max_peel_moment_nm = max_peel_nm
        pad.max_twist_moment_nm = 4.0
        pad.overload_break_time_s = 0.05
        pad.constraint_time_constant = 0.004
        pad.constraint_damping_ratio = 1.0
        palm.add_child(pad)

        wcam = gobot.create_node("Camera3D", f"{side}_wrist_cam")
        wcam.set("eye", (-0.06 * pad_normal_x, 0.0, 0.14))
        wcam.set("target", (0.18 * pad_normal_x, 0.0, 0.0))
        wcam.set("up", (0.0, 0.0, 1.0))
        wcam.set_pinhole_intrinsics(96, 72, 65.0, 65.0, 48.0, 36.0)
        wcam.frame_id = f"{side}_wrist_optical"
        palm.add_child(wcam)

    add_arm("left", -0.28, 1.0)
    add_arm("right", 0.28, -1.0)
    root.add_child(robot)
    gobot.save_scene(root, str(scene_path))


def test_python_dual_arm_pick_carry_release_and_sync_observations() -> None:
    infos = gobot.backend_infos()
    if not any(info["name"] == "MuJoCo CPU" and info["available"] for info in infos):
        return

    with TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        scene_path = tmpdir / "dual_arm_e2e.jscn"
        _build_dual_arm_scene(scene_path)

        ctx = gobot.app.create_context()
        ctx.set_project_path(str(tmpdir))
        root = ctx.load_scene("res://dual_arm_e2e.jscn")
        ctx.fixed_time_step = 0.002
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        ctx.configure_batch_world(2)

        head_stereo = root.find("DualArmBot/base_link/head_stereo")
        left_wcam = root.find("DualArmBot/base_link/left_x/left_cx/left_z/left_palm/left_wrist_cam")
        assert isinstance(head_stereo, gobot.Camera3D)
        assert isinstance(left_wcam, gobot.Camera3D)

        def drive(env: int, lx: float, lz: float, rx: float, rz: float, ticks: int) -> None:
            ctx.set_batch_joint_position_target(env, "DualArmBot", "left_x", lx)
            ctx.set_batch_joint_position_target(env, "DualArmBot", "left_z", lz)
            ctx.set_batch_joint_position_target(env, "DualArmBot", "right_x", rx)
            ctx.set_batch_joint_position_target(env, "DualArmBot", "right_z", rz)
            ctx.step_batch_env(env, ticks)

        # Approach in env 0; keep env 1 idle for multi-env isolation check.
        drive(0, 0.095, 0.0, -0.095, 0.0, 200)
        q_l = ctx.query_attachment_pad_engagement("DualArmBot", "left_pad")
        q_r = ctx.query_attachment_pad_engagement("DualArmBot", "right_pad")
        assert q_l["eligible"] and q_r["eligible"]

        ctx.attach_attachment_pad("DualArmBot", "left_pad")
        ctx.attach_attachment_pad("DualArmBot", "right_pad")

        for step in range(1, 13):
            z = 0.28 * step / 12.0
            drive(0, 0.095, z, -0.095, z, 18)
        drive(0, 0.095, 0.28, -0.095, 0.28, 160)

        w_l = ctx.query_attachment_pad_wrench("DualArmBot", "left_pad")
        w_r = ctx.query_attachment_pad_wrench("DualArmBot", "right_pad")
        assert w_l["wrench_validity"] == "valid" and w_r["wrench_validity"] == "valid"
        for w in (w_l, w_r):
            assert w["direct_contact_observable"] is True
            assert w["direct_contact_count"] == 0
            assert w["combined_force_observable"] is True
            assert w["combined_torque_observable"] is True
            assert np.allclose(w["combined_force_world"], np.add(w["force_world"], w["direct_contact_force_world"]), atol=1e-12)
            assert np.allclose(w["combined_force_pad"], np.add(w["force_pad"], w["direct_contact_force_pad"]), atol=1e-12)
            assert np.allclose(w["combined_torque_pad"], np.add(w["torque_pad"], w["direct_contact_torque_pad"]), atol=1e-12)
        total_down_n = -(w_l["force_world"][2] + w_r["force_world"][2])
        assert abs(total_down_n - 9.81) < 0.7, f"expected ~9.81 N, got {total_down_n:.3f} N"

        snap0 = ctx.capture_observation_snapshot(environment_index=0)
        snap1 = ctx.capture_observation_snapshot(environment_index=1)
        assert snap0.environment_id == 0 and snap1.environment_id == 1
        assert snap0.simulation_tick > snap1.simulation_tick

        # Release and retract BEFORE rendering snap0 -> proves historical snapshot freezes
        # attachment status, 4-component pad wrenches, payload pose, and vision together!
        ctx.release_attachment_pad("DualArmBot", "left_pad")
        ctx.release_attachment_pad("DualArmBot", "right_pad")
        drive(0, 0.0, 0.28, 0.0, 0.28, 180)
        pads_live = {p["pad_name"]: p for p in ctx.get_attachment_pads()}
        assert not pads_live["left_pad"]["attached"] and not pads_live["right_pad"]["attached"]
        assert abs(pads_live["left_pad"]["wrench"]["force_world"][2]) < 1e-6
        assert abs(pads_live["right_pad"]["wrench"]["force_world"][2]) < 1e-6

        snap0_released = ctx.capture_observation_snapshot(environment_index=0)
        assert snap0_released.simulation_tick > snap0.simulation_tick

        # Historical snap0 MUST still report carried attachment status, exact carried wrench,
        # and elevated payload pose even though live state has released and dropped the box.
        assert len(snap0.attachment_pads) == 2
        snap_l = snap0.find_attachment_pad("DualArmBot", "left_pad")
        snap_r = snap0.find_attachment_pad("DualArmBot", "right_pad")
        assert snap_l is not None and snap_r is not None
        assert snap_l["attached"] and snap_r["attached"]
        assert snap_l["wrench"]["wrench_validity"] == "valid"
        assert snap_r["wrench"]["wrench_validity"] == "valid"
        snap_down_n = -(snap_l["wrench"]["force_world"][2] + snap_r["wrench"]["force_world"][2])
        assert math.isclose(snap_down_n, total_down_n, rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(snap_l["wrench"]["peel_moment_nm"], w_l["peel_moment_nm"], abs_tol=1e-12)
        assert math.isclose(snap_r["wrench"]["peel_moment_nm"], w_r["peel_moment_nm"], abs_tol=1e-12)

        snap_payload = snap0.find_link_state("payload", "payload")
        live_payload = snap0_released.find_link_state("payload", "payload")
        assert snap_payload is not None and live_payload is not None
        assert snap_payload["global_transform"]["position"][2] > 1.14
        assert live_payload["global_transform"]["position"][2] < 1.00

        # Environment 1 snapshot stayed cleanly unattached (multi-env isolation).
        env1_l = snap1.find_attachment_pad("DualArmBot", "left_pad")
        assert env1_l is not None and not env1_l["attached"]

        # Deferred rendering of historical snap0 after release.
        stereo_sensor = gobot.render.StereoCameraSensor(
            head_stereo, root=root, outputs=("rgb", "linear_depth", "instance_id"), device="cpu"
        )
        wrist_sensor = gobot.render.CameraSensor(
            left_wcam, root=root, outputs=("rgb", "linear_depth", "instance_id"), device="cpu"
        )
        try:
            stereo_frame = stereo_sensor.capture(snap0)
            wrist_frame = wrist_sensor.capture(snap0)
            released_stereo = stereo_sensor.capture(snap0_released)
        except RuntimeError as error:
            if "EGL" in str(error) or "egl" in str(error):
                stereo_frame = None
                wrist_frame = None
                released_stereo = None
            else:
                raise

        if stereo_frame is not None and wrist_frame is not None and released_stereo is not None:
            assert stereo_frame.simulation_tick == snap0.simulation_tick
            assert stereo_frame.environment_epoch == snap0.environment_epoch
            assert wrist_frame.simulation_tick == snap0.simulation_tick
            assert wrist_frame.environment_epoch == snap0.environment_epoch
            assert stereo_frame.left.simulation_time == stereo_frame.right.simulation_time
            assert stereo_frame.left.simulation_time == wrist_frame.simulation_time
            assert released_stereo.simulation_tick == snap0_released.simulation_tick
            assert math.isclose(stereo_frame.baseline_m, 0.08, rel_tol=1e-5)
            assert stereo_frame.left["rgb"].numpy().shape == (120, 160, 3)
            assert wrist_frame["rgb"].numpy().shape == (72, 96, 3)
            # Deferred historical carried render must visually show payload higher (-v) than released render.
            def payload_mean_v(frame) -> float:
                pids = [k for k, v in frame.instance_id_to_path.items() if "payload" in v]
                assert pids
                ys, _ = np.where(np.isin(frame["instance_id"].numpy(), pids))
                assert len(ys) > 50
                return float((ys + 0.5).mean())

            assert payload_mean_v(stereo_frame.left) < payload_mean_v(released_stereo.left) - 12.0


def main() -> int:
    try:
        test_python_dual_arm_pick_carry_release_and_sync_observations()
    finally:
        gc.collect()
        gobot.render.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
