import math
import tempfile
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
        assert 'integrator="implicitfast"' in xml
        assert 'cone="elliptic"' in xml
        assert 'impratio="10"' in xml
        assert 'timestep="0.001"' in xml

        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        eff = ctx.get_effective_physics_settings()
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


if __name__ == "__main__":
    test_physics_settings_roundtrip_effective_query_and_partial_merge()
    print("test_physics_settings_and_initial_state: PASS")
