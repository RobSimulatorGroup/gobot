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
        pad.max_peel_moment_nm = 4.5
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
        assert math.isclose(loaded_pad.max_peel_moment_nm, 4.5, abs_tol=1e-4)
        assert len(loaded_pad.contact_point_offsets) == 2
        pads_by_type = ctx.nodes_by_type("AttachmentPad3D")
        assert len(pads_by_type) == 1
        assert isinstance(pads_by_type[0], gobot.AttachmentPad3D)
