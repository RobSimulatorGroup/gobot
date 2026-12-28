import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import gobot


def _build_pendulum_world(*, with_physics_settings: bool = True):
    world = gobot.create_node("Node3D", "world")
    if with_physics_settings:
        ps = gobot.create_node("PhysicsSettings", "PhysicsSettings")
        assert isinstance(ps, gobot.PhysicsSettings)
        ps.gravity = (0.0, 0.0, -3.71)
        ps.fixed_time_step = 0.001
        ps.integrator = gobot.PhysicsIntegratorType.ImplicitFast
        ps.cone = gobot.PhysicsFrictionConeType.Elliptic
        ps.impedance_ratio = 10.0
        ps.enable_multiccd = False
        ps.disable_nativeccd = True
        ps.enable_sleep = False
        ps.enable_contact_override = True
        ps.override_margin = 0.0025
        ps.memory_size_mb = 16
        ps.dynamic_attachment_pool_mode = gobot.DynamicAttachmentPoolMode.Explicit
        ps.weld_slot_capacity = 2
        ps.connect_slot_capacity = 1
        world.add_child(ps)

    robot = gobot.create_node("Robot3D", "pendulum")
    base = gobot.create_node("Link3D", "base")
    robot.add_child(base)
    joint = gobot.create_node("Joint3D", "hinge")
    joint.joint_type = gobot.JointType.Revolute
    joint.parent_link = "base"
    joint.child_link = "arm"
    joint.axis = (0.0, 1.0, 0.0)
    joint.lower_limit = -3.14
    joint.upper_limit = 3.14
    joint.drive_mode = gobot.JointDriveMode.Position
    joint.drive_stiffness = 120.0
    joint.drive_damping = 10.0
    joint.effort_limit = 50.0
    base.add_child(joint)

    arm = gobot.create_node("Link3D", "arm")
    arm.position = (0.4, 0.0, 0.0)
    arm.has_inertial = True
    arm.mass = 1.0
    arm.inertia_diagonal = (0.05, 0.05, 0.05)
    arm.add_child(gobot.create_box_collision("arm_col", (0.2, 0.08, 0.08)))
    joint.add_child(arm)
    world.add_child(robot)
    return world


def test_physics_settings_roundtrip_effective_query_and_partial_merge():
    with tempfile.TemporaryDirectory(prefix="gobot_s41_py_") as tmpdir:
        ctx = gobot.app.create_context()
        ctx.set_project_path(tmpdir)

        world = _build_pendulum_world(with_physics_settings=True)
        gobot.save_scene(world, str(Path(tmpdir) / "world_with_settings.jscn"))

        ctx.load_scene("res://world_with_settings.jscn")
        artifact = ctx.compile_scene_artifact(gobot.PhysicsBackendType.MuJoCoCpu)
        xml = artifact["content"]
        option = ET.fromstring(xml).find("option")
        assert option is not None
        assert option.attrib.get("integrator") == "implicitfast"
        assert option.attrib.get("cone") == "elliptic"
        assert math.isclose(float(option.attrib["impratio"]), 10.0, rel_tol=1e-6, abs_tol=1e-9)
        assert math.isclose(float(option.attrib["timestep"]), 0.001, rel_tol=1e-6, abs_tol=1e-9)

        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        eff = ctx.get_effective_physics_settings()
        assert math.isclose(float(option.attrib["timestep"]), eff["fixed_time_step"], rel_tol=0.0, abs_tol=1e-15)
        assert eff["has_scene_authored_settings"] is True
        assert eff["source_scene_path"].endswith("/world/PhysicsSettings"), eff["source_scene_path"]
        assert eff["imperative_overrides"] == []
        np.testing.assert_allclose(eff["gravity"], [0.0, 0.0, -3.71], atol=1e-5)
        assert math.isclose(eff["fixed_time_step"], 0.001, abs_tol=1e-7)
        solver = eff["mujoco_solver"]
        assert solver["integrator"] == gobot.PhysicsIntegratorType.ImplicitFast
        assert solver["cone"] == gobot.PhysicsFrictionConeType.Elliptic
        assert math.isclose(solver["impedance_ratio"], 10.0, abs_tol=1e-5)
        assert solver["enable_multiccd"] is False
        assert solver["disable_nativeccd"] is True
        assert solver["enable_sleep"] is False
        assert solver["enable_contact_override"] is True
        assert math.isclose(solver["override_margin"], 0.0025, abs_tol=1e-6)
        assert solver["memory_size_mb"] == 16
        assert eff["dynamic_attachment_pool"]["mode"] == "explicit"
        assert eff["dynamic_attachment_pool"]["allocated_weld_slots"] == 2
        assert eff["dynamic_attachment_pool"]["allocated_connect_slots"] == 1

        # Partial dict update merges onto effective settings without wiping scene-authored fields.
        ctx.set_mujoco_solver_settings({"iterations": 42})
        eff_after_partial = ctx.get_effective_physics_settings()
        assert eff_after_partial["mujoco_solver"]["iterations"] == 42
        assert eff_after_partial["mujoco_solver"]["integrator"] == gobot.PhysicsIntegratorType.ImplicitFast
        assert eff_after_partial["mujoco_solver"]["cone"] == gobot.PhysicsFrictionConeType.Elliptic
        assert eff_after_partial["mujoco_solver"]["disable_nativeccd"] is True
        assert eff_after_partial["imperative_overrides"] == ["mujoco_solver.iterations"]

        # Writable gravity overrides only gravity; clear_physics_settings_overrides restores scene values.
        ctx.gravity = (0.0, 0.0, -2.0)
        np.testing.assert_allclose(ctx.gravity, [0.0, 0.0, -2.0], atol=1e-5)
        assert set(ctx.get_effective_physics_settings()["imperative_overrides"]) == {
            "gravity",
            "mujoco_solver.iterations",
        }
        ctx.clear_physics_settings_overrides()
        eff_restored = ctx.get_effective_physics_settings()
        assert eff_restored["imperative_overrides"] == []
        np.testing.assert_allclose(eff_restored["gravity"], [0.0, 0.0, -3.71], atol=1e-5)
        assert eff_restored["mujoco_solver"]["iterations"] == 100

        # Switching to a scene without PhysicsSettings resets effective settings to engine defaults.
        plain_world = _build_pendulum_world(with_physics_settings=False)
        gobot.save_scene(plain_world, str(Path(tmpdir) / "world_plain.jscn"))
        ctx.load_scene("res://world_plain.jscn")
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        eff_plain = ctx.get_effective_physics_settings()
        assert eff_plain["has_scene_authored_settings"] is False
        assert eff_plain["source_scene_path"] == ""
        np.testing.assert_allclose(eff_plain["gravity"], [0.0, 0.0, -9.81], atol=1e-5)
        assert math.isclose(eff_plain["fixed_time_step"], 0.002, abs_tol=1e-7)
        assert eff_plain["mujoco_solver"]["integrator"] == gobot.PhysicsIntegratorType.Euler
        assert eff_plain["mujoco_solver"]["enable_multiccd"] is True
        assert eff_plain["mujoco_solver"]["enable_sleep"] is False
        ctx.clear_world()


def test_initial_velocities_and_explicit_zero_override_python():
    with tempfile.TemporaryDirectory(prefix="gobot_s41_py_init_") as tmpdir:
        gobot.set_project_path(tmpdir)
        ctx = gobot.app.create_context()
        ctx.set_project_path(tmpdir)

        # Save reusable robot with non-zero initial_position=0.5.
        robot = gobot.create_node("Robot3D", "pendulum")
        base = gobot.create_node("Link3D", "base")
        robot.add_child(base)
        joint = gobot.create_node("Joint3D", "hinge")
        joint.joint_type = gobot.JointType.Revolute
        joint.parent_link = "base"
        joint.child_link = "arm"
        joint.axis = (0.0, 1.0, 0.0)
        joint.lower_limit = -3.14
        joint.upper_limit = 3.14
        joint.joint_reference_position = 0.0
        joint.initial_position = 0.5
        joint.initial_velocity = 0.2
        base.add_child(joint)
        arm = gobot.create_node("Link3D", "arm")
        arm.position = (0.4, 0.0, 0.0)
        arm.has_inertial = True
        arm.mass = 1.0
        arm.inertia_diagonal = (0.05, 0.05, 0.05)
        arm.add_child(gobot.create_box_collision("arm_col", (0.2, 0.08, 0.08)))
        joint.add_child(arm)
        gobot.save_scene(robot, str(Path(tmpdir) / "pendulum.jscn"))

        # Assemble workstation instantiating pendulum, overriding initial_position -> 0.0 and adding a moving RigidBody3D.
        world = gobot.create_node("Node3D", "world")
        ps = gobot.create_node("PhysicsSettings", "PhysicsSettings")
        ps.gravity = (0.0, 0.0, 0.0)
        ps.fixed_time_step = 0.002
        world.add_child(ps)
        inst = world.add_scene_instance("res://pendulum.jscn")
        inst_joint = inst.find("base/hinge")
        assert inst_joint is not None
        inst_joint.initial_position = 0.0
        inst_joint.initial_velocity = -0.35

        box = gobot.create_node("RigidBody3D", "moving_box")
        box.position = (1.0, 0.0, 1.0)
        box.has_inertial = True
        box.mass = 1.0
        box.inertia_diagonal = (0.04, 0.04, 0.04)
        box.initial_linear_velocity = (1.0, -0.5, 0.0)
        box.initial_angular_velocity = (0.0, 0.0, 1.5)
        box.add_child(gobot.create_box_collision("box_col", (0.2, 0.2, 0.2)))
        world.add_child(box)

        gobot.save_scene(world, str(Path(tmpdir) / "workstation.jscn"))
        ctx.load_scene("res://workstation.jscn")
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)

        # Verify snapshot dict preserves backward-compatible default omission while exposing non-zero S4.1 fields.
        snap = ctx.compile_physics_scene_snapshot()
        pend_snap = next(r for r in snap["robots"] if r["name"] == "pendulum")
        j_snap = pend_snap["joints"][0]
        assert "joint_reference_position" not in j_snap
        assert math.isclose(j_snap["initial_position"], 0.0, abs_tol=1e-6)
        assert math.isclose(j_snap["initial_velocity"], -0.35, abs_tol=1e-6)
        assert "initial_linear_velocity" not in pend_snap["links"][0]
        assert "initial_angular_velocity" not in pend_snap["links"][0]

        box_snap = next(r for r in snap["robots"] if r["name"] == "moving_box")
        np.testing.assert_allclose(box_snap["links"][0]["initial_linear_velocity"], [1.0, -0.5, 0.0], atol=1e-5)
        np.testing.assert_allclose(box_snap["links"][0]["initial_angular_velocity"], [0.0, 0.0, 1.5], atol=1e-5)

        # Verify initial runtime state.
        state = ctx.get_physics_state()
        pend_state = next(r for r in state["robots"] if r["name"] == "pendulum")
        assert math.isclose(pend_state["joints"][0]["position"], 0.0, abs_tol=1e-5)
        assert math.isclose(pend_state["joints"][0]["velocity"], -0.35, abs_tol=1e-5)
        box_state = next(r for r in state["robots"] if r["name"] == "moving_box")
        np.testing.assert_allclose(box_state["links"][0]["linear_velocity"], [1.0, -0.5, 0.0], atol=1e-5)
        np.testing.assert_allclose(box_state["links"][0]["angular_velocity"], [0.0, 0.0, 1.5], atol=1e-5)
        ctx.clear_world()


def test_import_mjcf_scene_physics_settings_opt_in_and_split():
    with tempfile.TemporaryDirectory(prefix="gobot_s41_py_mjcf_") as tmpdir:
        tmp = Path(tmpdir)
        gobot.set_project_path(tmpdir)
        ctx = gobot.app.create_context()
        ctx.set_project_path(tmpdir)

        robot_xml = tmp / "mini_robot.xml"
        robot_xml.write_text(
            """<mujoco model="mini_robot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <body name="arm" pos="0.3 0 0">
        <joint name="j1" type="hinge" axis="0 1 0" ref="0" limited="true" range="-2 2"/>
        <geom name="arm_geom" type="box" size="0.1 0.04 0.04" mass="1.0"/>
      </body>
    </body>
  </worldbody>
  <keyframe>
    <key name="stand" qpos="0.4"/>
  </keyframe>
</mujoco>
""",
            encoding="utf-8",
        )
        world_xml = tmp / "mini_world.xml"
        world_xml.write_text(
            """<mujoco model="mini_world">
  <option timestep="0.004" integrator="implicitfast" gravity="0 0 -3.71"/>
  <include file="mini_robot.xml"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
  </worldbody>
</mujoco>
""",
            encoding="utf-8",
        )

        # Single-file default: import_physics_settings=False -> no PhysicsSettings node.
        gobot.import_mjcf_scene(str(robot_xml), str(tmp / "single_default.jscn"))
        ctx.load_scene("res://single_default.jscn")
        assert ctx.root.find("PhysicsSettings") is None

        # Split-file with import_physics_settings=True: robot asset stays pure, world scene gets PhysicsSettings.
        gobot.import_mjcf_scene(
            str(world_xml), str(tmp / "split_world.jscn"), import_physics_settings=True
        )
        ctx.load_scene("res://mini_robot.jscn")
        assert ctx.root.find("PhysicsSettings") is None

        ctx.load_scene("res://split_world.jscn")
        assert isinstance(ctx.root.find("PhysicsSettings"), gobot.PhysicsSettings)
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        eff = ctx.get_effective_physics_settings()
        assert eff["has_scene_authored_settings"] is True
        assert math.isclose(eff["fixed_time_step"], 0.004, abs_tol=1e-7)
        assert eff["mujoco_solver"]["integrator"] == gobot.PhysicsIntegratorType.ImplicitFast
        np.testing.assert_allclose(eff["gravity"], [0.0, 0.0, -3.71], atol=1e-5)
        ctx.clear_world()


def test_build_time_settings_require_rebuild_and_disable_gravity_python():
    with tempfile.TemporaryDirectory(prefix="gobot_s41_py_p1_p2_") as tmpdir:
        tmp = Path(tmpdir)
        gobot.set_project_path(tmpdir)
        ctx = gobot.app.create_context()
        ctx.set_project_path(tmpdir)

        # 1. Verify MJCF disable_gravity, iterations=0, and stand keyframe qvel import end-to-end in Python.
        xml_path = tmp / "zero_g_qvel.xml"
        xml_path.write_text(
            """<mujoco model="zero_g_qvel">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" iterations="0">
    <flag gravity="disable"/>
  </option>
  <worldbody>
    <body name="slider" pos="0 0 1">
      <joint name="slide_z" type="slide" axis="0 0 1"/>
      <geom name="box" type="box" size="0.1 0.1 0.1" mass="1.0"/>
    </body>
  </worldbody>
  <keyframe>
    <key name="stand" qpos="0.2" qvel="0.6"/>
  </keyframe>
</mujoco>
""",
            encoding="utf-8",
        )
        gobot.import_mjcf_scene(
            str(xml_path), str(tmp / "zero_g_qvel.jscn"), import_physics_settings=True
        )
        root = ctx.load_scene("res://zero_g_qvel.jscn")
        ps = root.find("PhysicsSettings")
        assert isinstance(ps, gobot.PhysicsSettings)
        assert ps.disable_gravity is True
        assert ps.iterations == 0
        ps.memory_size_mb = 8
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)

        eff = ctx.get_effective_physics_settings()
        assert eff["mujoco_solver"]["disable_gravity"] is True
        assert eff["mujoco_solver"]["iterations"] == 0
        assert eff["mujoco_solver"]["memory_size_mb"] == 8
        assert eff["requires_rebuild"] is False
        assert eff["pending_rebuild_fields"] == []
        assert eff["pending_build_settings"] == {}
        assert eff["arena_memory_bytes"] >= 8 * 1024 * 1024

        # Zero gravity + qpos=0.2 + qvel=0.6 -> after 50 steps (0.1 s), position == 0.2 + 0.06 == 0.26!
        ctx.step(50)
        st = ctx.get_physics_state()
        assert math.isclose(st["robots"][0]["joints"][0]["position"], 0.26, abs_tol=1e-5)

        # 2. Modifying build-time settings on a live world marks requires_rebuild without lying about live state!
        ctx.set_mujoco_solver_settings({"memory_size_mb": 32})
        ctx.set_dynamic_attachment_pool("explicit", 4, 2)
        eff_pending = ctx.get_effective_physics_settings()
        assert eff_pending["mujoco_solver"]["memory_size_mb"] == 8  # live world is still 8 MiB!
        assert eff_pending["requires_rebuild"] is True
        assert set(eff_pending["pending_rebuild_fields"]) == {
            "mujoco_solver.memory_size_mb",
            "dynamic_attachment_pool",
        }
        assert eff_pending["pending_build_settings"]["memory_size_mb"] == 32
        assert eff_pending["pending_build_settings"]["dynamic_attachment_pool"]["weld_slot_capacity"] == 4

        # Rebuilding applies staged build-time settings cleanly and clears requires_rebuild.
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        eff_rebuilt = ctx.get_effective_physics_settings()
        assert eff_rebuilt["requires_rebuild"] is False
        assert eff_rebuilt["pending_rebuild_fields"] == []
        assert eff_rebuilt["mujoco_solver"]["memory_size_mb"] == 32
        assert eff_rebuilt["arena_memory_bytes"] >= 32 * 1024 * 1024
        assert eff_rebuilt["dynamic_attachment_pool"]["allocated_weld_slots"] == 4
        assert eff_rebuilt["dynamic_attachment_pool"]["allocated_connect_slots"] == 2
        ctx.clear_world()


if __name__ == "__main__":
    test_physics_settings_roundtrip_effective_query_and_partial_merge()
    test_initial_velocities_and_explicit_zero_override_python()
    test_import_mjcf_scene_physics_settings_opt_in_and_split()
    test_build_time_settings_require_rebuild_and_disable_gravity_python()
    print("test_physics_settings_and_initial_state: PASS")
