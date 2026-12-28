import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import gobot


def _build_hanging_box_context(tmpdir: Path, pool_mode="explicit", weld_slots=2, connect_slots=1, mass=1.5):
    root = gobot.create_node("Node3D", "dynamic_attachment_scene")
    box = gobot.create_node("RigidBody3D", "payload")
    box.mass = mass
    box.position = (0.0, 0.0, 1.0)
    shape_node = gobot.create_box_collision("shape", (0.2, 0.2, 0.2))
    box.add_child(shape_node)
    root.add_child(box)

    scene_path = tmpdir / "hanging_box.jscn"
    gobot.save_scene(root, str(scene_path))

    ctx = gobot.app.create_context()
    ctx.set_project_path(str(tmpdir))
    ctx.load_scene("res://hanging_box.jscn")
    ctx.fixed_time_step = 0.002
    ctx.set_dynamic_attachment_pool(
        mode=pool_mode,
        weld_slot_capacity=weld_slots,
        connect_slot_capacity=connect_slots,
    )
    ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
    return ctx


def test_python_dynamic_attachment_lifecycle_f64_wrench_and_stale_handle():
    infos = gobot.backend_infos()
    if not any(info["name"] == "MuJoCo CPU" and info["available"] for info in infos):
        pytest.skip("MuJoCo CPU backend unavailable")

    with TemporaryDirectory() as tmp:
        ctx = _build_hanging_box_context(
            Path(tmp), pool_mode="explicit", weld_slots=1, connect_slots=1, mass=1.5
        )
        pool_info = ctx.get_dynamic_attachment_pool()
        assert pool_info["mode"] == "explicit"
        assert pool_info["allocated_weld_slots"] == 1
        assert pool_info["allocated_connect_slots"] == 1
        artifact = ctx.compiled_scene_artifact()
        assert artifact is not None
        assert set(artifact["dimensions"].keys()) == {
            "nq", "nv", "nu", "nbody", "njoint", "ngeom", "nsensor", "nhfield"
        }
        assert artifact["dynamic_weld_slot_count"] == 1
        assert artifact["dynamic_connect_slot_count"] == 1

        handle = ctx.create_dynamic_attachment(
            {
                "attachment_id": "py_hang",
                "type": "weld",
                "body_a": "world",
                "body_b": {"robot_name": "payload", "link_name": "payload"},
                "capture_current_relative_pose": False,
                "anchor_a_local": [0.0, 0.0, 1.0],
                "anchor_b_local": [0.0, 0.0, 0.0],
                "compliance": {"solref": [0.004, 1.0], "torquescale": 1.5},
            }
        )
        assert handle["valid"] is True
        assert handle["slot"] == 0
        assert handle["generation"] >= 1

        # Pool capacity is fixed at compile time: 2nd weld must fail.
        with pytest.raises(RuntimeError):
            ctx.create_dynamic_attachment(
                {
                    "attachment_id": "py_overflow",
                    "type": "weld",
                    "body_a": "world",
                    "body_b": {"robot_name": "payload", "link_name": "payload"},
                }
            )

        ctx.step(300)

        attachments = ctx.get_dynamic_attachments()
        assert len(attachments) == 2
        slot0 = attachments[0]
        assert slot0["active"] is True
        assert slot0["wrench_validity"] == "valid"
        assert slot0["invalid_reason"] == ""
        assert math.isclose(slot0["force_world"][2], -1.5 * 9.81, abs_tol=0.05)
        assert math.isclose(sum(v * v for v in slot0["torque_world"]), 0.0, abs_tol=1e-4)

        # Also published inside runtime state dict.
        state = ctx.get_physics_state()
        assert len(state["dynamic_attachments"]) == 2
        assert state["dynamic_attachments"][0]["attachment_id"] == "py_hang"

        # Update compliance, release, re-create on same slot, verify stale handle is rejected.
        ctx.update_dynamic_attachment_compliance(handle, {"solref": [0.01, 1.0], "torquescale": 2.0})
        ctx.release_dynamic_attachment(handle)
        handle2 = ctx.create_dynamic_attachment(
            {
                "attachment_id": "py_hang_2",
                "type": "weld",
                "body_a": "world",
                "body_b": {"robot_name": "payload", "link_name": "payload"},
            }
        )
        assert handle2["slot"] == handle["slot"]
        assert handle2["generation"] > handle["generation"]
        with pytest.raises(RuntimeError):
            ctx.release_dynamic_attachment(handle)
        ctx.release_dynamic_attachment(handle2)


def test_python_attachment_pad_3d_roundtrip_and_auto_pool_allocation():
    infos = gobot.backend_infos()
    if not any(info["name"] == "MuJoCo CPU" and info["available"] for info in infos):
        pytest.skip("MuJoCo CPU backend unavailable")

    with TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        root = gobot.create_node("Node3D", "pad_scene")
        robot = gobot.create_node("Robot3D", "arm")
        link = gobot.create_node("Link3D", "flange")
        link.has_inertial = True
        link.mass = 1.0
        link.inertia_diagonal = (0.01, 0.01, 0.01)
        link.add_child(gobot.create_box_collision("flange_col", (0.1, 0.1, 0.1)))

        pad = gobot.create_node("AttachmentPad3D", "main_pad")
        assert isinstance(pad, gobot.AttachmentPad3D)
        pad.mechanism = gobot.AttachmentPadMechanism.Vacuum
        pad.constraint_type = gobot.AttachmentPadConstraintType.Weld
        pad.pad_normal = (0.0, 0.0, -1.0)
        pad.pad_radius = 0.03
        pad.contact_point_offsets = [(-0.02, 0.0, 0.0), (0.02, 0.0, 0.0)]
        pad.min_engaged_points = 2
        pad.max_normal_tension_n = 95.0
        pad.max_total_force_n = 80.0
        pad.max_peel_moment_nm = 4.5
        pad.max_total_torque_nm = 4.0
        link.add_child(pad)
        robot.add_child(link)
        root.add_child(robot)

        scene_path = tmpdir / "pad_scene.jscn"
        gobot.save_scene(root, str(scene_path))

        ctx = gobot.app.create_context()
        ctx.set_project_path(str(tmpdir))
        loaded_root = ctx.load_scene("res://pad_scene.jscn")
        # Default pool mode is Auto: 1 enabled Weld AttachmentPad3D -> 1 Weld slot, 0 Connect slots.
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        pool_info = ctx.get_dynamic_attachment_pool()
        assert pool_info["mode"] == "auto"
        assert pool_info["allocated_weld_slots"] == 1
        assert pool_info["allocated_connect_slots"] == 0

        loaded_pad = loaded_root.find("arm/flange/main_pad")
        assert isinstance(loaded_pad, gobot.AttachmentPad3D)
        assert loaded_pad.mechanism == gobot.AttachmentPadMechanism.Vacuum
        assert loaded_pad.constraint_type == gobot.AttachmentPadConstraintType.Weld
        assert loaded_pad.min_engaged_points == 2
        assert math.isclose(loaded_pad.max_normal_tension_n, 95.0, abs_tol=1e-4)
        assert math.isclose(loaded_pad.max_total_force_n, 80.0, abs_tol=1e-4)
        assert math.isclose(loaded_pad.max_peel_moment_nm, 4.5, abs_tol=1e-4)
        assert math.isclose(loaded_pad.max_total_torque_nm, 4.0, abs_tol=1e-4)
        assert len(loaded_pad.contact_point_offsets) == 2
        pads_by_type = ctx.nodes_by_type("AttachmentPad3D")
        assert len(pads_by_type) == 1
        assert isinstance(pads_by_type[0], gobot.AttachmentPad3D)


def test_attachment_pad_engagement_and_attach_release_python():
    infos = gobot.backend_infos()
    if not any(info["name"] == "MuJoCo CPU" and info["available"] for info in infos):
        pytest.skip("MuJoCo CPU backend unavailable")

    with TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        root = gobot.create_node("Node3D", "world")

        gantry = gobot.create_node("Robot3D", "gantry")
        gantry.position = (0.0, 0.0, 1.0)
        tool = gobot.create_node("Link3D", "tool_link")
        tool.has_inertial = True
        tool.mass = 2.0
        tool.inertia_diagonal = (0.02, 0.02, 0.02)

        vac_pad = gobot.create_node("AttachmentPad3D", "vac_pad")
        vac_pad.mechanism = gobot.AttachmentPadMechanism.Vacuum
        vac_pad.constraint_type = gobot.AttachmentPadConstraintType.Weld
        vac_pad.pad_normal = (0.0, 0.0, -1.0)
        vac_pad.contact_point_offsets = [(-0.03, 0.0, 0.0), (0.03, 0.0, 0.0)]
        vac_pad.engagement_distance = 0.015
        vac_pad.max_alignment_angle_deg = 25.0
        vac_pad.min_engaged_points = 2
        tool.add_child(vac_pad)

        mag_pad = gobot.create_node("AttachmentPad3D", "mag_pad")
        mag_pad.mechanism = gobot.AttachmentPadMechanism.Magnetic
        mag_pad.pad_normal = (0.0, 0.0, -1.0)
        tool.add_child(mag_pad)

        gantry.add_child(tool)
        root.add_child(gantry)

        box = gobot.create_node("RigidBody3D", "payload")
        box.position = (0.0, 0.0, 0.935)
        box.mass = 1.0
        box.inertia_diagonal = (0.01, 0.01, 0.01)
        box.add_child(gobot.create_box_collision("box_shape", (0.20, 0.20, 0.12)))
        root.add_child(box)

        scene_path = tmpdir / "pad_engage.jscn"
        gobot.save_scene(root, str(scene_path))

        ctx = gobot.app.create_context()
        ctx.set_project_path(str(tmpdir))
        ctx.load_scene("res://pad_engage.jscn")
        ctx.fixed_time_step = 0.002
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)

        # Magnetic mechanism is explicitly rejected as unsupported.
        mag_res = ctx.query_attachment_pad_engagement("gantry", "mag_pad")
        assert not mag_res["eligible"]
        assert mag_res["reject_reason"] == "unsupported_mechanism"
        with pytest.raises(RuntimeError, match="Magnetic"):
            ctx.attach_attachment_pad("gantry", "mag_pad")

        # Vacuum pad engages 2/2 points on payload box.
        q = ctx.query_attachment_pad_engagement("gantry", "vac_pad")
        assert q["eligible"]
        assert q["candidate_engaged_points"] == 2
        assert q["candidate_body"]["robot_name"] == "payload"
        assert math.isclose(q["mean_candidate_distance_m"], 0.005, abs_tol=1e-4)

        attached = ctx.attach_attachment_pad("gantry", "vac_pad")
        assert attached["handle"]["valid"]
        assert attached["engagement"]["eligible"]

        pads = ctx.get_attachment_pads()
        vac_state = next(p for p in pads if p["pad_name"] == "vac_pad")
        assert vac_state["attached"]
        assert vac_state["attached_body"]["robot_name"] == "payload"

        ctx.step(120)
        state = ctx.get_physics_state()
        assert len(state["attachment_pads"]) == 2
        vac_pad_state = next(p for p in state["attachment_pads"] if p["pad_name"] == "vac_pad")
        assert vac_pad_state["attached"]
        assert vac_pad_state["wrench"]["wrench_validity"] == "valid"
        assert vac_pad_state["wrench"]["linear_forces_observable"] is True
        assert vac_pad_state["wrench"]["rotational_moments_observable"] is True
        assert math.isclose(vac_pad_state["wrench"]["normal_tension_n"], 1.0 * 9.81, rel_tol=0.05)
        assert vac_pad_state["wrench"]["tangential_shear_n"] < 0.2

        queried = ctx.query_attachment_pad_wrench("gantry", "vac_pad")
        assert queried["wrench_validity"] == "valid"
        assert math.isclose(queried["normal_tension_n"], vac_pad_state["wrench"]["normal_tension_n"], abs_tol=1e-12)

        shifted = ctx.query_attachment_pad_wrench("gantry", "vac_pad", [0.1, 0.0, 1.0])
        assert shifted["wrench_validity"] == "valid"
        assert shifted["rotational_moments_observable"] is True
        assert abs(shifted["total_torque_at_ref_world"][1]) > 0.8

        payload_z_held = next(r for r in state["robots"] if r["name"] == "payload")["links"][0]["global_transform"]["position"][2]
        assert abs(payload_z_held - 0.935) < 0.01

        ctx.release_attachment_pad("gantry", "vac_pad")
        pads_after = ctx.get_attachment_pads()
        vac_after = next(p for p in pads_after if p["pad_name"] == "vac_pad")
        assert not vac_after["attached"]
        assert vac_after["wrench"]["wrench_validity"] == "unattached"
        ctx.step(40)
        state_after = ctx.get_physics_state()
        payload_z_dropped = next(r for r in state_after["robots"] if r["name"] == "payload")["links"][0]["global_transform"]["position"][2]
        assert payload_z_dropped < payload_z_held - 0.02


def test_attachment_pad_connect_unobservable_moments_python():
    infos = gobot.backend_infos()
    if not any(info["name"] == "MuJoCo CPU" and info["available"] for info in infos):
        pytest.skip("MuJoCo CPU backend unavailable")

    with TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        root = gobot.create_node("Node3D", "world")

        gantry = gobot.create_node("Robot3D", "gantry")
        gantry.position = (0.0, 0.0, 1.0)
        tool = gobot.create_node("Link3D", "tool_link")
        tool.has_inertial = True
        tool.mass = 2.0
        tool.inertia_diagonal = (0.02, 0.02, 0.02)

        conn_pad = gobot.create_node("AttachmentPad3D", "conn_pad")
        conn_pad.mechanism = gobot.AttachmentPadMechanism.Vacuum
        conn_pad.constraint_type = gobot.AttachmentPadConstraintType.Connect
        conn_pad.pad_normal = (0.0, 0.0, -1.0)
        conn_pad.contact_point_offsets = [(0.0, 0.0, 0.0)]
        conn_pad.engagement_distance = 0.02
        tool.add_child(conn_pad)

        gantry.add_child(tool)
        root.add_child(gantry)

        box = gobot.create_node("RigidBody3D", "payload")
        box.position = (0.0, 0.0, 0.935)
        box.mass = 1.2
        box.center_of_mass = (0.1, 0.0, 0.0)
        box.inertia_diagonal = (0.01, 0.01, 0.01)
        box.add_child(gobot.create_box_collision("box_shape", (0.20, 0.20, 0.12)))
        root.add_child(box)

        scene_path = tmpdir / "pad_conn.jscn"
        gobot.save_scene(root, str(scene_path))

        ctx = gobot.app.create_context()
        ctx.set_project_path(str(tmpdir))
        ctx.load_scene("res://pad_conn.jscn")
        ctx.fixed_time_step = 0.002
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        ctx.attach_attachment_pad("gantry", "conn_pad")
        ctx.step(120)

        w = ctx.query_attachment_pad_wrench("gantry", "conn_pad", [0.1, 0.0, 1.0])
        assert w["wrench_validity"] == "valid"
        assert w["constraint_type"] == "connect"
        assert w["linear_forces_observable"] is True
        assert w["rotational_moments_observable"] is False
        assert w["normal_tension_n"] > 1.0
        assert w["peel_moment_nm"] == 0.0
        assert w["twist_moment_nm"] == 0.0
        assert w["total_torque_at_ref_world"] == [0.0, 0.0, 0.0]
        assert abs(w["lever_arm_torque_world"][1]) > 0.1


def test_attachment_pad_overload_and_invalid_observation_python():
    infos = gobot.backend_infos()
    if not any(info["name"] == "MuJoCo CPU" and info["available"] for info in infos):
        pytest.skip("MuJoCo CPU backend unavailable")

    with TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        root = gobot.create_node("Node3D", "world")

        gantry = gobot.create_node("Robot3D", "gantry")
        gantry.position = (0.0, 0.0, 1.0)
        tool = gobot.create_node("Link3D", "tool_link")
        tool.has_inertial = True
        tool.mass = 2.0
        tool.inertia_diagonal = (0.02, 0.02, 0.02)

        pad = gobot.create_node("AttachmentPad3D", "vac_pad")
        pad.mechanism = gobot.AttachmentPadMechanism.Vacuum
        pad.constraint_type = gobot.AttachmentPadConstraintType.Weld
        pad.pad_normal = (0.0, 0.0, -1.0)
        pad.contact_point_offsets = [(0.0, 0.0, 0.0)]
        pad.engagement_distance = 0.02
        pad.max_normal_tension_n = 12.0
        pad.overload_break_time_s = 0.04
        tool.add_child(pad)

        gantry.add_child(tool)
        root.add_child(gantry)

        box = gobot.create_node("RigidBody3D", "payload")
        box.position = (0.0, 0.0, 0.935)
        box.mass = 2.0  # ~19.62 N > 12.0 N limit
        box.inertia_diagonal = (0.015, 0.015, 0.015)
        box.add_child(gobot.create_box_collision("box_shape", (0.20, 0.20, 0.12)))
        root.add_child(box)

        scene_path = tmpdir / "pad_overload.jscn"
        gobot.save_scene(root, str(scene_path))

        ctx = gobot.app.create_context()
        ctx.set_project_path(str(tmpdir))
        ctx.load_scene("res://pad_overload.jscn")
        ctx.fixed_time_step = 0.002
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)

        # Faulted unattached pad blocks new attachment with invalid_observation.
        ctx.set_attachment_pad_observation_fault("gantry", "vac_pad", True, "non_finite_force")
        q_fault = ctx.query_attachment_pad_engagement("gantry", "vac_pad")
        assert not q_fault["eligible"]
        assert q_fault["reject_reason"] == "invalid_observation"
        with pytest.raises(RuntimeError):
            ctx.attach_attachment_pad("gantry", "vac_pad")

        # Clear fault -> attach -> inject fault mid-carry -> payload stays suspended (no auto-release)!
        ctx.set_attachment_pad_observation_fault("gantry", "vac_pad", False)
        ctx.attach_attachment_pad("gantry", "vac_pad")
        ctx.step(5)
        ctx.set_attachment_pad_observation_fault("gantry", "vac_pad", True, "missing_equality_rows")
        ctx.step(60)  # 0.12 s = 3x break_time

        pad_faulted = ctx.get_attachment_pads()[0]
        assert pad_faulted["attached"] is True
        assert pad_faulted["overload"]["status"] == "invalid_observation"
        assert pad_faulted["overload"]["overload_break_count"] == 0
        assert pad_faulted["wrench"]["wrench_validity"] == "invalid"

        # Clear fault -> sustained valid overload physically releases payload at 0.04 s!
        ctx.set_attachment_pad_observation_fault("gantry", "vac_pad", False)
        ctx.step(25)
        pad_broken = ctx.get_attachment_pads()[0]
        assert pad_broken["attached"] is False
        assert pad_broken["overload"]["status"] == "broken_overload"
        assert pad_broken["overload"]["normal_tension_exceeded"] is True
        assert pad_broken["overload"]["total_force_exceeded"] is False
        assert pad_broken["overload"]["total_torque_exceeded"] is False
        assert pad_broken["overload"]["overload_break_count"] == 1
        assert pad_broken["wrench"]["total_force_n"] >= 0.0
        assert pad_broken["wrench"]["total_torque_nm"] >= 0.0


def test_attachment_pad_optional_total_force_and_torque_limits_python():
    infos = gobot.backend_infos()
    if not any(info["name"] == "MuJoCo CPU" and info["available"] for info in infos):
        pytest.skip("MuJoCo CPU backend unavailable")

    with TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        root = gobot.create_node("Node3D", "world")
        gantry = gobot.create_node("Robot3D", "gantry")
        gantry.position = (0.0, 0.0, 1.0)
        tool = gobot.create_node("Link3D", "tool_link")
        tool.has_inertial = True
        tool.mass = 2.0
        tool.inertia_diagonal = (0.02, 0.02, 0.02)

        pad = gobot.create_node("AttachmentPad3D", "vac_pad")
        assert pad.max_total_force_n == 0.0
        assert pad.max_total_torque_nm == 0.0
        pad.mechanism = gobot.AttachmentPadMechanism.Vacuum
        pad.constraint_type = gobot.AttachmentPadConstraintType.Weld
        pad.pad_normal = (0.0, 0.0, -1.0)
        pad.contact_point_offsets = [(0.0, 0.0, 0.0)]
        pad.engagement_distance = 0.02
        pad.max_normal_tension_n = 80.0
        pad.max_tangential_shear_n = 80.0
        pad.max_total_force_n = 15.0  # 2.0 kg => ~19.62 N > 15.0 N while normal_tension < 80 N
        pad.max_peel_moment_nm = 4.0
        pad.max_twist_moment_nm = 4.0
        pad.max_total_torque_nm = 4.0
        pad.overload_break_time_s = 0.04
        tool.add_child(pad)
        gantry.add_child(tool)
        root.add_child(gantry)

        box = gobot.create_node("RigidBody3D", "payload")
        box.position = (0.0, 0.0, 0.935)
        box.mass = 2.0
        box.inertia_diagonal = (0.015, 0.015, 0.015)
        box.add_child(gobot.create_box_collision("box_shape", (0.20, 0.20, 0.12)))
        root.add_child(box)

        gobot.save_scene(root, str(tmpdir / "total_overload.jscn"))
        ctx = gobot.app.create_context()
        ctx.set_project_path(str(tmpdir))
        ctx.load_scene("res://total_overload.jscn")
        ctx.fixed_time_step = 0.002
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        ctx.attach_attachment_pad("gantry", "vac_pad")
        ctx.step(5)
        mid = ctx.get_attachment_pads()[0]
        assert mid["attached"] is True
        assert mid["overload"]["status"] == "overloaded_pending_break"
        assert mid["overload"]["normal_tension_exceeded"] is False
        assert mid["overload"]["total_force_exceeded"] is True
        assert mid["wrench"]["total_force_n"] > 15.0

        ctx.step(25)
        broken = ctx.get_attachment_pads()[0]
        assert broken["attached"] is False
        assert broken["overload"]["status"] == "broken_overload"
        assert broken["overload"]["total_force_exceeded"] is True
        assert broken["overload"]["normal_tension_exceeded"] is False
        assert broken["overload"]["overload_break_count"] == 1
