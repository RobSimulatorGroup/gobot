import ast
import dataclasses
import gc
import importlib
import inspect
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import textwrap

import gobot
import numpy as np


def assert_close_tuple(actual, expected, tolerance=1e-9):
    if hasattr(actual, "tolist"):
        actual = actual.tolist()
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected):
        assert abs(left - right) < tolerance


def main():
    expected_build_dir = os.environ.get("GOBOT_TEST_BUILD_PYTHON_DIR")
    if expected_build_dir:
        core_path = Path(gobot._core.__file__).resolve()
        assert core_path.is_relative_to(Path(expected_build_dir).resolve()), core_path
    assert gobot.__version__ == gobot._core.__version__
    assert gobot.version() == gobot.__version__
    assert gobot.get_build_real_precision() == "f64"
    assert gobot.SCENE_DOCUMENT_VERSION == 1
    assert gobot.scene.SCENE_DOCUMENT_VERSION == gobot.SCENE_DOCUMENT_VERSION
    assert gobot._core.SCENE_DOCUMENT_VERSION == gobot.SCENE_DOCUMENT_VERSION
    version_parts = [int(part) for part in gobot.__version__.split(".")[:3]]
    version_info = gobot.version_info()
    assert version_info["major"] == version_parts[0]
    assert version_info["minor"] == version_parts[1]
    assert version_info["patch"] == version_parts[2]
    assert isinstance(version_info["commit"], str)

    coupling = gobot.create_node("PhysicsCoupling", "press_feedback")
    assert isinstance(coupling, gobot.PhysicsCoupling)
    coupling.rigid_link_path = "../press/press_head"
    coupling.mode = gobot.PhysicsCouplingMode.OneWay
    coupling.force_scale = 0.75
    coupling.torque_scale = 0.25
    assert coupling.enabled
    assert coupling.rigid_link_path == "../press/press_head"
    coupling.target_body_path = "../press_body"
    assert coupling.target_body_path == "../press_body"
    assert coupling.rigid_link_path == "../press_body"
    assert coupling.mode == gobot.PhysicsCouplingMode.OneWay
    assert coupling.force_scale == 0.75
    assert coupling.torque_scale == 0.25

    rigid_body = gobot.create_node("RigidBody3D", "press_body")
    assert isinstance(rigid_body, gobot.RigidBody3D)
    assert isinstance(rigid_body, gobot.Link3D)
    assert not isinstance(rigid_body, gobot.Robot3D)
    rigid_body.mass = 2.5
    assert rigid_body.mass == 2.5

    attachment = gobot.create_node(
        "DeformableAttachment3D", "rope_endpoint"
    )
    assert isinstance(attachment, gobot.DeformableAttachment3D)
    attachment.deformable_body_path = "../rope"
    attachment.rigid_link_path = "../robot/tool"
    attachment.vertex_indices = [0, 1, 2]
    attachment.strength_rate = 120.0
    assert attachment.enabled
    assert attachment.deformable_body_path == "../rope"
    assert attachment.rigid_link_path == "../robot/tool"
    assert attachment.vertex_indices == [0, 1, 2]
    assert attachment.strength_rate == 120.0

    infos = gobot.backend_infos()
    assert infos
    assert any(info["name"] == "Null" and info["available"] for info in infos)
    assert any(info["name"] == "MuJoCo CPU" and info["robotics_focused"] for info in infos)
    mujoco_available = any(info["name"] == "MuJoCo CPU" and info["available"] for info in infos)
    assert gobot.PhysicsBackendType.Null == gobot.physics.PhysicsBackendType.Null
    assert gobot.sim.JointControllerGains is gobot.JointControllerGains
    assert gobot.scene.Node is gobot.Node
    assert gobot.scene.Terrain3D is gobot.Terrain3D
    assert "create_terrain_node" in gobot.terrain.__all__
    assert "BatchEnvState" in gobot.rl.__all__
    assert "BatchSimulationRuntime" in gobot.rl.__all__
    assert "CpuBatchEnv" in gobot.rl.__all__
    assert "RobotBatchSpec" in gobot.sim.providers.__all__
    assert "RobotBatchState" in gobot.sim.providers.__all__
    assert "RobotBatchView" in gobot.sim.providers.__all__
    assert "ManagerBasedEnv" not in gobot.rl.__all__
    assert "VectorEnv" not in gobot.rl.__all__
    assert "velocity_actor_observation_schema" in gobot.rl.locomotion.__all__
    assert not hasattr(gobot._core, "NativeVectorEnv")

    action_spec = gobot.rl.ActionSpec(
        "smoke_action_v1",
        (gobot.rl.SpecField("left", 1), gobot.rl.SpecField("right", 1)),
    )
    assert action_spec.names == ("left", "right")
    assert action_spec.dim == 2
    assert action_spec.metadata()["dim"] == 2
    assert np.allclose(action_spec.clip([2.0, -2.0]), [1.0, -1.0])
    gobot.rl.validate_spec_metadata({"version": "smoke_action_v1", "dim": 2}, action_spec, kind="action")
    try:
        gobot.rl.validate_spec_metadata({"version": "wrong", "dim": 2}, action_spec, kind="action")
        raise AssertionError("spec metadata mismatch should fail")
    except RuntimeError as error:
        assert "version mismatch" in str(error)

    state = gobot.rl.BatchEnvState(
        obs={"actor": np.zeros((2, 3), dtype=np.float32)},
        reward=np.zeros(2, dtype=np.float32),
        terminated=np.asarray([False, True]),
        truncated=np.asarray([False, False]),
    )
    assert state.done.tolist() == [False, True]

    context = gobot.app.context()
    assert hasattr(context, "apply_link_poses")
    assert hasattr(context, "_apply_link_pose_batch")
    assert context.backend_type == gobot.PhysicsBackendType.Null
    assert context.has_scene is False
    assert context.has_world is False
    assert context.frame_count == 0
    physics_debug_settings = context.get_physics_debug_settings()
    assert isinstance(physics_debug_settings["draw_contacts"], bool)
    assert physics_debug_settings["draw_contact_forces"] is False
    assert abs(physics_debug_settings["contact_force_scale"] - 0.08) < 1e-6
    assert abs(physics_debug_settings["contact_force_max_length"] - 0.8) < 1e-6
    physics_debug_settings["draw_contact_forces"] = True
    assert context.get_physics_debug_settings()["draw_contact_forces"] is False
    assert not hasattr(gobot, "set_editor_tick_callback")
    assert not hasattr(gobot, "set_editor_physics_callback")
    assert not hasattr(gobot.app, "set_editor_tick_callback")
    assert not hasattr(gobot.app, "set_editor_physics_callback")

    try:
        context.build_world()
        raise AssertionError("build_world should fail without a loaded scene")
    except RuntimeError as error:
        assert "loaded scene" in str(error)

    reflected_gains = gobot.JointControllerGains()
    reflected_gains.position_stiffness = 12.0
    reflected_gains.velocity_damping = 1.5
    gains_dict = reflected_gains.to_dict()
    assert gains_dict["position_stiffness"] == 12.0
    reflected_gains_from_dict = gobot.JointControllerGains.from_dict(
        {"position_stiffness": 13.0, "velocity_damping": 2.5}
    )
    assert reflected_gains_from_dict.position_stiffness == 13.0
    assert reflected_gains_from_dict.velocity_damping == 2.5

    scene = gobot.create_test_scene()
    root = scene.root
    assert root.name == "robot"
    assert root.type == "Robot3D"
    assert root.type_name == "Robot3D"
    assert root.valid is True
    assert isinstance(root.id, int)
    assert root.child_count == 2
    assert [child.name for child in root.children] == ["base", "joint"]

    base = root.child(0)
    assert base.type == "Link3D"
    assert isinstance(base.position, np.ndarray)
    assert base.position.shape == (3,)
    assert_close_tuple(base.get("position"), (0.0, 0.0, 1.0))
    base.set("position", np.array([1.0, 2.0, 3.0]))
    assert_close_tuple(base.get("position"), (1.0, 2.0, 3.0))
    assert gobot.undo() is True
    assert_close_tuple(base.get("position"), (0.0, 0.0, 1.0))
    assert gobot.redo() is True
    assert_close_tuple(base.get("position"), (1.0, 2.0, 3.0))
    assert "position" in base.property_names()

    with gobot.transaction("Batch transform"):
        base.name = "renamed_base"
        base.position = (4.0, 5.0, 6.0)
        base.scale = (2.0, 2.0, 2.0)
    assert base.name == "renamed_base"
    assert_close_tuple(base.position, (4.0, 5.0, 6.0))
    assert_close_tuple(base.scale, (2.0, 2.0, 2.0))
    assert gobot.undo() is True
    assert base.name == "base"
    assert_close_tuple(base.position, (1.0, 2.0, 3.0))
    assert_close_tuple(base.scale, (1.0, 1.0, 1.0))
    assert gobot.redo() is True
    assert base.name == "renamed_base"

    # Detaching a child with delete=False transfers ownership to the caller, so the
    # detached node stays alive and re-attachable even after clearing scene history.
    detachable = gobot.create_node("Node3D", "detachable")
    base.add_child(detachable)
    detached_handle = base.remove_child(detachable, delete=False)
    assert detached_handle.name == "detachable"
    assert base.find("detachable") is None
    detached_handle.name = "detached_still_alive"
    assert detached_handle.name == "detached_still_alive"
    base.add_child(detached_handle)
    assert base.find("detached_still_alive") is not None
    detached_again = base.remove_child(detached_handle, delete=False)
    # Cancelled transaction adding a node must not leave it attached.
    try:
        with gobot.transaction("Cancel add"):
            temp_child = gobot.create_node("Node3D", "cancelled_child")
            base.add_child(temp_child)
            raise RuntimeError("abort transaction")
    except RuntimeError:
        pass
    assert base.find("cancelled_child") is None
    assert detached_again.name == "detached_still_alive"

    # This handle owns its node after remove(delete=False). There is no redo
    # entry to keep it alive when a temporary attachment is rolled back.
    previous_id = detached_again.id
    assert not context.can_redo
    context.begin_transaction("Try attaching owned node")
    root.add_child(detached_again)
    context.cancel_transaction()
    assert detached_again.valid and detached_again.parent is None
    assert detached_again.id == previous_id
    assert not context.can_redo

    base.add_child(detached_again)
    assert base.find("detached_still_alive").id == previous_id
    assert context.undo()
    context.begin_transaction("Try another parent")
    root.add_child(detached_again)
    context.cancel_transaction()
    assert context.redo()
    assert detached_again.parent.id == base.id

    # A remove(delete=False) handle and an undone add can both own the detached node.
    borrowed = base.find("detached_still_alive")
    owner = base.remove_child(detached_again, delete=False)
    assert context.undo()
    assert context.undo()
    del detachable, detached_handle, detached_again, owner
    assert context.redo()
    assert borrowed.parent.id == base.id

    # Committing an add transfers ownership permanently to the tree/history.
    committed = gobot.create_node("Node3D", "committed_child")
    with gobot.transaction("Commit add"):
        base.add_child(committed)
    assert context.undo()
    assert committed.valid
    base.name = "new_branch"
    assert not committed.valid

    # P2.0: remove_child(delete=True) tombstones deleted subtree in undo history, hides it
    # from independent Borrowed handles and _node_from_id, and preserves ObjectID on Undo.
    del_parent = gobot.create_node("Node3D", "del_parent")
    del_leaf = gobot.create_node("Node3D", "del_leaf")
    base.add_child(del_parent)
    del_parent.add_child(del_leaf)
    del_parent_id = del_parent.id
    del_leaf_id = del_leaf.id
    del_parent.position = (1.5, 2.5, 3.5)
    borrowed_parent = base.find("del_parent")
    borrowed_leaf = base.find("del_parent/del_leaf")
    assert borrowed_parent is not None and borrowed_parent.valid
    assert borrowed_leaf is not None and borrowed_leaf.valid

    base.remove_child(del_parent, delete=True)
    assert not del_parent.valid
    assert not borrowed_parent.valid
    assert not borrowed_leaf.valid
    assert gobot._node_from_id(del_parent_id) is None
    assert gobot._node_from_id(del_leaf_id) is None
    try:
        _ = borrowed_leaf.name
        raise AssertionError("expected ReferenceError for tombstoned node handle")
    except ReferenceError:
        pass

    assert context.undo() is True
    assert not del_parent.valid  # handle passed to remove_child(..., delete=True) stays explicitly invalidated
    assert borrowed_parent.valid and borrowed_parent.id == del_parent_id
    assert borrowed_leaf.valid and borrowed_leaf.id == del_leaf_id
    assert_close_tuple(borrowed_parent.position, (1.5, 2.5, 3.5))
    # Earlier property edit before delete can now be undone across the preserved ObjectID.
    assert context.undo() is True
    assert_close_tuple(borrowed_parent.position, (0.0, 0.0, 0.0))
    assert context.redo() is True
    assert context.redo() is True
    assert not borrowed_parent.valid
    assert not borrowed_leaf.valid
    assert gobot._node_from_id(del_parent_id) is None
    assert gobot._node_from_id(del_leaf_id) is None

    # P2.0 review: CameraSensor bound to a deleted-in-undo camera must fail capture until Undo restores it.
    cam_node = gobot.create_node("Camera3D", "smoke_cam")
    base.add_child(cam_node)
    cam_sensor = gobot.render.CameraSensor(cam_node, root=root, width=8, height=6, device="cpu")
    egl_available = True
    try:
        assert cam_sensor.capture()["rgb"].numpy().shape == (6, 8, 3)
    except RuntimeError as error:
        if "EGL" in str(error) or "egl" in str(error):
            egl_available = False
        else:
            raise
    if egl_available:
        base.remove_child(cam_node, delete=True)
        assert not cam_node.valid
        try:
            cam_sensor.capture()
            raise AssertionError("expected RuntimeError when capturing from tombstoned camera")
        except RuntimeError:
            pass
        assert context.undo() is True
        assert cam_sensor.capture()["rgb"].numpy().shape == (6, 8, 3)
        cam_sensor = None
        gc.collect()
        gobot.render._shutdown_headless_render_context()
    else:
        cam_sensor = None

    # P2.0: `with context.transaction(...)` rollback + explicit abort_transaction escape hatch.
    tx_victim = gobot.create_node("Node3D", "tx_victim")
    base.add_child(tx_victim)
    caught_value_error = False
    try:
        with context.transaction("normal rollback"):
            tx_victim.position = (4.0, 5.0, 6.0)
            raise ValueError("trigger rollback")
    except ValueError:
        caught_value_error = True
    assert caught_value_error
    assert_close_tuple(tx_victim.position, (0.0, 0.0, 0.0))

    # Explicit abort_transaction exits cleanly, marks dirty, and allows subsequent transactions.
    context.mark_scene_clean()
    context.begin_transaction("explicit abort")
    tx_victim.position = (9.0, 0.0, 0.0)
    context.abort_transaction()
    assert context.scene_dirty
    with context.transaction("post-abort tx"):
        tx_victim.position = (1.0, 0.0, 0.0)
    assert_close_tuple(tx_victim.position, (1.0, 0.0, 0.0))

    with TemporaryDirectory() as directory:
        save_path = Path(directory) / "transaction.jscn"
        saved = gobot.create_node("Node3D", "Original")
        context.begin_transaction("Save during edit")
        saved.name = "Written"
        gobot.save_scene(saved, str(save_path))
        context.mark_scene_clean()
        assert not context.scene_dirty
        context.cancel_transaction()
        assert saved.name == "Original"
        assert json.loads(save_path.read_text())["__NODES__"][0]["name"] == "Written"
        assert context.scene_dirty

    authored = gobot.create_node("Robot3D", "authored")
    link = gobot.create_node("Link3D", "link")
    authored.add_child(link)
    collision = gobot.create_box_collision("collision", (0.2, 0.3, 0.4))
    collision.physics_material = {
        "sliding_friction": 0.8,
        "torsional_friction": 0.01,
        "rolling_friction": 0.001,
    }
    link.add_child(collision)
    visual = gobot.create_box_visual("visual", (0.2, 0.3, 0.4))
    link.add_child(visual)
    imu = gobot.create_node("IMUSensor3D", "imu")
    imu.sensor_period = 0.01
    imu.noise_stddev = 0.02
    imu.noise_model = {
        "white_noise_stddev": 0.02,
        "bias_stddev": 0.001,
        "seed_offset": 7,
    }
    link.add_child(imu)
    contact = gobot.create_node("ContactSensor3D", "foot_contact")
    contact.radius = 0.05
    contact.min_threshold = 0.1
    contact.max_threshold = 10.0
    link.add_child(contact)
    angular_momentum = gobot.create_node("AngularMomentumSensor3D", "root_angmom")
    link.add_child(angular_momentum)
    authored_joint = gobot.create_node("Joint3D", "authored_joint")
    authored_joint.friction_loss = 0.25
    authored_joint.actuator_config = {
        "command_delay_steps": 2,
        "command_deadband": 0.01,
        "strength_scale": 0.9,
    }
    authored_joint.affine_actuator_enabled = True
    authored_joint.affine_actuator_control_gain = 500.0
    authored_joint.affine_actuator_force_offset = 0.125
    authored_joint.affine_actuator_position_gain = -500.0
    authored_joint.affine_actuator_velocity_gain = 1.0
    authored_joint.affine_actuator_inherit_range = 1.0
    authored.add_child(authored_joint)
    assert abs(authored_joint.friction_loss - 0.25) < 1e-6
    assert authored_joint.affine_actuator_enabled
    assert abs(authored_joint.affine_actuator_control_gain - 500.0) < 1e-6
    assert abs(authored_joint.affine_actuator_force_offset - 0.125) < 1e-6
    assert abs(authored_joint.affine_actuator_position_gain + 500.0) < 1e-6
    assert abs(authored_joint.affine_actuator_velocity_gain - 1.0) < 1e-6
    assert abs(authored_joint.affine_actuator_inherit_range - 1.0) < 1e-6
    assert authored.find("link/collision").name == "collision"
    assert abs(collision.physics_material["sliding_friction"] - 0.8) < 1e-6
    assert authored_joint.actuator_config["command_delay_steps"] == 2
    assert abs(authored_joint.actuator_config["strength_scale"] - 0.9) < 1e-6
    assert imu.noise_model["seed_offset"] == 7
    assert authored.find("link/imu").type == "IMUSensor3D"
    assert authored.find("link/root_angmom").type == "AngularMomentumSensor3D"
    assert abs(authored.find("link/foot_contact").radius - 0.05) < 1e-6
    assert visual.type == "MeshInstance3D"

    context.clear_scene()
    assert context.scene_epoch > 0
    assert context.root is None
    assert base.valid is False
    try:
        _ = base.name
        raise AssertionError("old scene handle should raise ReferenceError after scene clear")
    except ReferenceError as error:
        assert "inactive scene epoch" in str(error)

    cartpole_root = gobot.scene.create_cartpole_scene()
    assert cartpole_root.name == "cartpole"
    assert cartpole_root.find("rail/slider/cart/hinge/pole").name == "pole"
    context.set_project_path("/tmp")
    context.clear_scene()
    gobot.save_scene(cartpole_root, "res://gobot_python_binding_cartpole.jscn")
    context.load_scene("res://gobot_python_binding_cartpole.jscn")
    if mujoco_available:
        compiled_artifact = context.compile_scene_artifact(gobot.PhysicsBackendType.MuJoCoCpu)
        assert compiled_artifact["schema_version"] == 3
        assert compiled_artifact["producer"] == "mujoco"
        assert compiled_artifact["format"] == "mjcf"
        assert compiled_artifact["producer_version"]
        assert compiled_artifact["robot_names"] == ["cartpole"]
        assert compiled_artifact["terrain_geom_groups"] == []
        assert compiled_artifact["dimensions"]["nq"] == 2
        assert len(compiled_artifact["robots"]) == 1
        robot_topology = compiled_artifact["robots"][0]
        assert robot_topology["name"] == "cartpole"
        assert robot_topology["runtime_prefix"] == "cartpole_"
        controls = compiled_artifact["controls"]
        assert len(controls) == compiled_artifact["dimensions"]["nu"]
        assert [control["index"] for control in controls] == list(range(len(controls)))
        assert robot_topology["control_indices"] == [
            control["index"] for control in controls if control["robot"] == "cartpole"
        ]
        assert all(control["mode"] in {"position", "velocity", "direct"} for control in controls)
        assert context.has_world is False
    context.build_world(gobot.PhysicsBackendType.Null)
    try:
        context.compiled_scene_artifact()
        raise AssertionError("Null backend must not expose a compiled scene artifact")
    except RuntimeError as error:
        assert "does not expose" in str(error)
    runtime_cartpole = context.root
    assert runtime_cartpole is not None
    slider = runtime_cartpole.find("rail/slider")
    hinge = runtime_cartpole.find("rail/slider/cart/hinge")
    slider_state = slider.get_runtime_state()
    assert slider_state["name"] == "slider"
    assert slider_state["commanded_target"] == 0.0
    assert slider_state["applied_target"] == 0.0
    assert slider_state["command_delayed"] is False
    assert slider_state["effort_saturated"] is False
    assert hinge.get_runtime_state()["name"] == "hinge"
    assert not hasattr(context, "get_runtime_state")
    assert not hasattr(context, "get_runtime_name_map")
    assert not hasattr(context, "set_joint_position_target")
    assert not hasattr(runtime_cartpole, "get_runtime_state")
    assert not hasattr(runtime_cartpole, "set_joint_position_target")
    slider.set_position_target(0.0)
    slider.set_velocity_target(0.0)
    slider.set_effort_target(0.0)
    slider.set_passive()
    slider.reset_runtime_state(0.0, 0.0)

    # Step B-2a: Backend-neutral composite joint command, per-joint gains override, and Python bindings.
    assert gobot.PhysicsJointControlMode.Position == gobot.sim.PhysicsJointControlMode.Position
    cmd = gobot.JointControllerCommand()
    cmd.mode = gobot.PhysicsJointControlMode.Position
    cmd.target_position = 0.4
    cmd.target_velocity = -0.2
    cmd.target_effort = 1.5
    cmd.compensate_bias = True
    cmd_rt = gobot.sim.JointControllerCommand.from_dict(cmd.to_dict())
    assert cmd_rt.mode == gobot.PhysicsJointControlMode.Position
    assert math.isclose(cmd_rt.target_position, 0.4, abs_tol=1e-6)
    assert math.isclose(cmd_rt.target_velocity, -0.2, abs_tol=1e-6)
    assert math.isclose(cmd_rt.target_effort, 1.5, abs_tol=1e-6)
    assert cmd_rt.compensate_bias is True

    gains_obj = gobot.JointControllerGains()
    gains_obj.position_stiffness = 120.0
    gains_obj.velocity_damping = 14.0
    gains_obj.integral_gain = 0.5
    gains_obj.integral_limit = 2.0
    slider.set_gains(gains_obj)
    slider.set_command(cmd)
    comp_state = slider.get_runtime_state()
    assert comp_state["control_mode"] == "position"
    assert math.isclose(comp_state["target_position"], 0.4, abs_tol=1e-6)
    assert math.isclose(comp_state["target_velocity"], -0.2, abs_tol=1e-6)
    assert math.isclose(comp_state["target_effort"], 1.5, abs_tol=1e-6)
    assert comp_state["compensate_bias"] is True
    assert math.isclose(comp_state["joint_gains_override"]["position_stiffness"], 120.0, abs_tol=1e-6)
    assert math.isclose(comp_state["joint_gains_override"]["velocity_damping"], 14.0, abs_tol=1e-6)

    # Dict-based command (case-insensitive mode string) and batch API parity on env 0.
    context.set_batch_joint_gains(0, "cartpole", "slider", {"position_stiffness": 90.0, "velocity_damping": 9.0})
    context.set_batch_joint_command(
        0,
        "cartpole",
        "slider",
        {"mode": "velocity", "target_velocity": 0.75, "target_effort": 0.5, "compensate_bias": True},
    )
    batch_comp = slider.get_runtime_state()
    assert batch_comp["control_mode"] == "velocity"
    assert math.isclose(batch_comp["target_velocity"], 0.75, abs_tol=1e-6)
    assert math.isclose(batch_comp["target_effort"], 0.5, abs_tol=1e-6)
    assert batch_comp["compensate_bias"] is True
    assert math.isclose(batch_comp["joint_gains_override"]["position_stiffness"], 90.0, abs_tol=1e-6)

    # Legacy set_position_target clears stale composite velocity/effort/compensate_bias; clear_gains clears override.
    slider.set_position_target(0.1)
    legacy_state = slider.get_runtime_state()
    assert legacy_state["control_mode"] == "position"
    assert math.isclose(legacy_state["target_position"], 0.1, abs_tol=1e-6)
    assert legacy_state["target_velocity"] == 0.0
    assert legacy_state["target_effort"] == 0.0
    assert legacy_state["compensate_bias"] is False
    assert legacy_state["joint_gains_override"] is not None
    context.clear_batch_joint_gains(0, "cartpole", "slider")
    assert slider.get_runtime_state()["joint_gains_override"] is None
    slider.set_gains({"position_stiffness": 50.0, "velocity_damping": 5.0})
    assert math.isclose(slider.get_runtime_state()["joint_gains_override"]["position_stiffness"], 50.0, abs_tol=1e-6)
    # Single-joint reset clears active command and compensate_bias while preserving gain override.
    slider.set_command({"mode": "position", "target_position": 0.2, "target_effort": 1.0, "compensate_bias": True})
    slider.reset_runtime_state(0.0, 0.0)
    reset_state = slider.get_runtime_state()
    assert reset_state["control_mode"] == "passive"
    assert reset_state["target_velocity"] == 0.0
    assert reset_state["target_effort"] == 0.0
    assert reset_state["compensate_bias"] is False
    assert math.isclose(reset_state["joint_gains_override"]["position_stiffness"], 50.0, abs_tol=1e-6)
    slider.clear_gains()
    assert slider.get_runtime_state()["joint_gains_override"] is None

    # Invalid command/gains rejections (unknown key, negative gains, non-finite target, bool-as-float).
    for bad_call in [
        lambda: slider.set_command({"mode": "position", "unknown_field": 1.0}),
        lambda: slider.set_command({"mode": "position", "target_velocity": float("nan")}),
        lambda: slider.set_command({"mode": "position", "compensate_bias": 1}),
        lambda: slider.set_gains({"position_stiffness": -1.0}),
        lambda: context.set_batch_joint_command(1, "cartpole", "slider", cmd),
    ]:
        try:
            bad_call()
            raise AssertionError("expected invalid composite command or gains call to raise")
        except (ValueError, RuntimeError, TypeError):
            pass
    slider.set_passive()
    slider.reset_runtime_state(0.0, 0.0)

    eval_context = gobot.app.create_context()
    assert eval_context is not context
    eval_context.set_project_path("/tmp")
    eval_context.load_scene("res://gobot_python_binding_cartpole.jscn")
    eval_root = eval_context.root
    main_root = context.root
    assert eval_root is not None
    assert main_root is not None
    assert eval_root.id != main_root.id
    assert eval_root.name == main_root.name == "cartpole"
    eval_root.name = "eval_cartpole"
    assert eval_context.root.name == "eval_cartpole"
    assert context.root.name == "cartpole"
    eval_child = eval_context.root.find("rail")
    assert eval_child is not None
    assert eval_child.name == "rail"
    eval_context.build_world(gobot.PhysicsBackendType.Null)
    assert eval_context.has_world is True
    if mujoco_available:
        eval_context.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        eval_context.configure_batch_world(2)
        eval_context.set_batch_joint_position_target(0, "eval_cartpole", "slider", -0.25)
        eval_context.set_batch_joint_gains(
            1, "eval_cartpole", "slider", {"position_stiffness": 80.0, "velocity_damping": 8.0}
        )
        eval_context.set_batch_joint_command(
            1,
            "eval_cartpole",
            "slider",
            {
                "mode": "position",
                "target_position": 0.45,
                "target_velocity": 0.2,
                "target_effort": 1.0,
                "compensate_bias": True,
            },
        )
        eval_context.step_batch(10)
        batch_cart = eval_context.get_batch_robot_state(
            "eval_cartpole", "cart", ["slider"], ["cart"], []
        )
        assert batch_cart["env_count"] == 2
        assert float(batch_cart["joint_position"][0, 0]) < 0.0
        assert float(batch_cart["joint_position"][1, 0]) > 0.0
        eval_context.clear_batch_joint_gains(1, "eval_cartpole", "slider")
        try:
            eval_context.set_batch_joint_command(2, "eval_cartpole", "slider", cmd)
            raise AssertionError("expected out-of-range env 2 batch command to fail")
        except RuntimeError:
            pass
        eval_context.build_world(gobot.PhysicsBackendType.Null)
    assert context.has_world is True
    stale_eval_root = eval_context.root
    eval_context.clear_scene()
    assert eval_context.root is None
    try:
        _ = stale_eval_root.name
        raise AssertionError("old eval context handle should raise ReferenceError after scene clear")
    except ReferenceError as error:
        assert "inactive scene epoch" in str(error)
    assert context.root.name == "cartpole"

    sensor_root = gobot.create_node("Robot3D", "sensor_bot")
    sensor_link = gobot.create_node("Link3D", "base")
    sensor_root.add_child(sensor_link)
    sensor_imu = gobot.create_node("IMUSensor3D", "imu")
    sensor_link.add_child(sensor_imu)
    sensor_angular_momentum = gobot.create_node("AngularMomentumSensor3D", "root_angmom")
    sensor_link.add_child(sensor_angular_momentum)
    sensor_contact = gobot.create_node("ContactSensor3D", "contact")
    sensor_link.add_child(sensor_contact)
    sensor_height = gobot.create_node("HeightScanner3D", "terrain_scan")
    sensor_height.position = (0.0, 0.0, 1.0)
    sensor_height.sample_offsets = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)]
    sensor_height.ray_direction = (0.0, 0.0, -1.0)
    sensor_height.ray_direction_world_space = True
    sensor_height.max_distance = 2.0
    sensor_link.add_child(sensor_height)
    terrain_for_sensor = gobot.create_node("Terrain3D", "sensor_terrain")
    terrain_for_sensor.add_box((0.0, 0.0, -0.05), (2.0, 2.0, 0.1))
    sensor_world = gobot.create_node("Node3D", "sensor_world")
    sensor_world.add_child(sensor_root)
    sensor_world.add_child(terrain_for_sensor)
    context.clear_scene()
    gobot.save_scene(sensor_world, "res://gobot_python_binding_sensor_scene.jscn")
    context.load_scene("res://gobot_python_binding_sensor_scene.jscn")
    context.build_world(gobot.PhysicsBackendType.Null)
    context.configure_batch_world(1)
    assert context.resolved_batch_workers(0) == 1
    assert context.resolved_batch_workers(8) == 1
    context.step_batch(2, workers=2)
    context.set_batch_joint_position_targets("sensor_bot", [], np.zeros((1, 0), dtype=np.float64))
    batch_state = context.get_batch_robot_state(
        "sensor_bot",
        "base",
        [],
        ["base"],
        ["terrain_scan"],
    )
    assert batch_state["env_count"] == 1
    assert batch_state["base_position"].shape == (1, 3)
    assert batch_state["base_quaternion"].shape == (1, 4)
    assert batch_state["link_position"].shape == (1, 1, 3)
    assert batch_state["sensor_values"].shape == (1, 1, 2)
    assert batch_state["sensor_hit"].shape == (1, 1, 2)
    assert batch_state["sensor_hit_point"].shape == (1, 1, 2, 3)
    assert batch_state["contact_link_index"].shape[0] == 1
    assert tuple(batch_state["sensor_names"]) == ("terrain_scan",)
    assert tuple(batch_state["link_names"]) == ("base",)
    runtime_sensor_bot = context.root.find("sensor_bot")
    assert runtime_sensor_bot is not None
    terrain_scan_node = runtime_sensor_bot.find("base/terrain_scan")
    assert terrain_scan_node is not None
    assert len(terrain_scan_node.sample_offsets) == 2
    assert np.asarray(terrain_scan_node.ray_direction).shape == (3,)
    assert tuple(terrain_scan_node.ray_direction) == (0.0, 0.0, -1.0)
    assert terrain_scan_node.ray_direction_world_space is True
    assert abs(float(terrain_scan_node.max_distance) - 2.0) < 1e-6
    sensors = [
        runtime_sensor_bot.find("base/imu").get_runtime_state(),
        runtime_sensor_bot.find("base/root_angmom").get_runtime_state(),
        runtime_sensor_bot.find("base/contact").get_runtime_state(),
        terrain_scan_node.get_runtime_state(),
    ]
    assert sensors[0]["type"] == "imu"
    assert len(sensors[0]["values"]) == 13
    assert sensors[0]["channel_names"][7:10] == [
        "linear_velocity_x",
        "linear_velocity_y",
        "linear_velocity_z",
    ]
    assert sensors[1]["type"] == "angular_momentum"
    assert len(sensors[1]["values"]) == 3
    assert sensors[2]["type"] == "contact"
    assert len(sensors[2]["values"]) == 1
    assert sensors[3]["type"] == "height_scanner"
    assert sensors[3]["channel_names"] == ["distance_0", "distance_1"]
    assert len(sensors[3]["values"]) == 2
    assert all(abs(float(value) - 1.0) < 1e-6 for value in sensors[3]["values"])
    assert len(sensors[3]["hits"]) == 2
    assert all(hit["hit"] for hit in sensors[3]["hits"])
    assert all(abs(float(hit["distance"]) - 1.0) < 1e-6 for hit in sensors[3]["hits"])
    assert tuple(sensors[3]["global_transform"]["position"]) == (0.0, 0.0, 1.0)

    terrain_cfg = gobot.terrain.TerrainGeneratorCfg(
        size=(2.0, 2.0),
        num_rows=1,
        num_cols=1,
        seed=42,
        sub_terrains={"rough": gobot.terrain.random_rough(noise_range=(-0.02, 0.02))},
        horizontal_scale=0.5,
    )
    terrain_a = gobot.terrain.create_terrain_node(terrain_cfg, "terrain_a")
    terrain_b = gobot.terrain.create_terrain_node(terrain_cfg, "terrain_b")
    assert isinstance(terrain_a, gobot.Terrain3D)
    assert terrain_a.heightfield_count == 1
    assert terrain_a.color_mode == gobot.TerrainColorMode.Palette
    assert terrain_a.get_heightfield_heights(0) == terrain_b.get_heightfield_heights(0)
    assert len(terrain_a.spawn_origins) == 1
    terrain_root = gobot.create_node("Node3D", "terrain_world")
    terrain_root.add_child(terrain_a)
    gobot.save_scene(terrain_root, "res://gobot_python_binding_terrain_scene.jscn")
    context.load_scene("res://gobot_python_binding_terrain_scene.jscn")
    loaded_terrain = context.root.find("terrain_a")
    assert loaded_terrain.type == "Terrain3D"
    assert loaded_terrain.color_mode == gobot.TerrainColorMode.Palette
    context.build_world(gobot.PhysicsBackendType.Null)

    script_path = "/tmp/gobot_python_binding_smoke.py"
    with open(script_path, "w", encoding="utf-8") as script_file:
        script_file.write("class Script(gobot.NodeScript):\\n    pass\\n")
    script = gobot.load_resource(script_path, "PythonScript")
    assert script["type"] == "PythonScript"
    assert "class Script" in script["source_code"]

    mujoco_available = any(
        info["name"] == "MuJoCo CPU" and info["available"]
        for info in infos
    )
    if mujoco_available:
        split_project = "/tmp/gobot_python_mjcf_split"
        os.makedirs(split_project, exist_ok=True)
        with open(os.path.join(split_project, "robot.xml"), "w", encoding="utf-8") as robot_file:
            robot_file.write(
                textwrap.dedent(
                    """
                    <mujoco model="test_bot">
                      <worldbody>
                        <body name="base" pos="0 0 0.2">
                          <freejoint name="floating_base_joint"/>
                          <geom name="base_collision" type="box" size="0.1 0.1 0.1"/>
                          <body name="arm" pos="0 0 0.2">
                            <joint name="hinge" type="hinge" axis="0 1 0"/>
                            <geom name="arm_collision" type="box" size="0.05 0.05 0.05"/>
                          </body>
                        </body>
                      </worldbody>
                    </mujoco>
                    """
                ).strip()
            )
        with open(os.path.join(split_project, "world.xml"), "w", encoding="utf-8") as world_file:
            world_file.write(
                textwrap.dedent(
                    """
                    <mujoco model="test_world">
                      <default>
                        <joint damping="3"/>
                      </default>
                      <include file="robot.xml"/>
                      <worldbody>
                        <geom name="ground" type="plane" size="5 5 0.1" rgba="0.8 0.8 0.8 1"/>
                      </worldbody>
                    </mujoco>
                    """
                ).strip()
            )
        with open(os.path.join(split_project, "script.py"), "w", encoding="utf-8") as split_script_file:
            split_script_file.write("class Script(gobot.NodeScript):\\n    pass\\n")

        context.set_project_path(split_project)
        gobot.import_mjcf_scene(
            "res://world.xml",
            "res://world.jscn",
            name="world",
            script="res://script.py",
        )

        with open(os.path.join(split_project, "world.jscn"), encoding="utf-8") as world_scene_file:
            world_scene = json.load(world_scene_file)
        ext_paths = {resource["__PATH__"] for resource in world_scene["__EXT_RESOURCES__"]}
        assert "res://robot.jscn" in ext_paths
        assert "res://script.py" in ext_paths
        assert world_scene["__NODES__"][0]["name"] == "world"
        assert world_scene["__NODES__"][0]["type"] == "Node3D"
        assert str(world_scene["__NODES__"][0]["properties"]["script"]).startswith("ExtResource(")
        assert any(node["name"] == "ground" and node["type"] == "Node3D" for node in world_scene["__NODES__"])
        robot_instance_nodes = [node for node in world_scene["__NODES__"] if node["name"] == "test_bot"]
        assert len(robot_instance_nodes) == 1
        assert world_scene["__VERSION__"] == gobot.SCENE_DOCUMENT_VERSION
        assert str(robot_instance_nodes[0]["instance"]).startswith("ExtResource(")
        assert "properties" not in robot_instance_nodes[0]

        with open(os.path.join(split_project, "robot.jscn"), encoding="utf-8") as robot_scene_file:
            robot_scene = json.load(robot_scene_file)
        assert robot_scene["__NODES__"][0]["name"] == "test_bot"
        assert robot_scene["__NODES__"][0]["type"] == "Robot3D"
        assert robot_scene["__NODES__"][0]["properties"]["source_path"] == "res://robot.xml"
        hinge_nodes = [node for node in robot_scene["__NODES__"] if node["name"] == "hinge"]
        assert len(hinge_nodes) == 1
        assert hinge_nodes[0]["properties"]["damping"] == 3.0

        context.load_scene("res://world.jscn")
        instantiated_robot = context.root.find("test_bot")
        assert instantiated_robot is not None
        assert instantiated_robot.source_path == "res://robot.xml"
        context.clear_scene()

    # S1.2: importing an external MJCF stages meshes into res://assets/, clears external source_path,
    # and the resulting .jscn loads and compiles after the external MJCF directory is deleted.
    with TemporaryDirectory() as ext_src_dir, TemporaryDirectory() as standalone_proj:
        ext_mesh_dir = os.path.join(ext_src_dir, "meshes")
        os.makedirs(ext_mesh_dir, exist_ok=True)
        with open(os.path.join(ext_mesh_dir, "link.obj"), "w", encoding="utf-8") as mf:
            mf.write("v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n")
        ext_xml = os.path.join(ext_src_dir, "ext_robot.xml")
        with open(ext_xml, "w", encoding="utf-8") as xf:
            xf.write(
                """
                <mujoco model="ext_robot">
                  <compiler angle="radian" meshdir="meshes"/>
                  <asset><mesh name="link_mesh" file="link.obj"/></asset>
                  <worldbody>
                    <body name="base_link" pos="0 0 0.4" gravcomp="1">
                      <inertial pos="0 0 0" mass="1.5" diaginertia="0.01 0.01 0.01"/>
                      <geom name="base_vis" type="mesh" mesh="link_mesh" contype="0" conaffinity="0" group="2" rgba="0.3 0.4 0.5 1"/>
                      <geom name="base_pad" type="cylinder" size="0.03 0.04" group="2" rgba="0.2 0.2 0.2 1"/>
                      <site name="tcp_site" pos="0 0 -0.05"/>
                    </body>
                  </worldbody>
                </mujoco>
                """.strip()
            )
        context.set_project_path(standalone_proj)
        gobot.import_mjcf_scene(ext_xml, "res://ext_robot.jscn", name="ext_robot")
        assert os.path.isfile(os.path.join(standalone_proj, "assets", "ext_robot", "link.obj"))
        # Delete the original external XML and mesh directory completely.
        import shutil
        shutil.rmtree(ext_src_dir)
        assert not os.path.exists(ext_xml)
        with open(os.path.join(standalone_proj, "ext_robot.jscn"), encoding="utf-8") as sf:
            ext_scene_text = sf.read()
        assert "res://assets/ext_robot/link.obj" in ext_scene_text
        assert "ext_robot.xml" not in ext_scene_text

        context.load_scene("res://ext_robot.jscn")
        assert context.root.source_path == ""
        base_link = context.root.find("base_link")
        assert base_link is not None and abs(base_link.gravity_compensation - 1.0) < 1e-6
        assert context.root.find("base_link/base_pad__visual") is not None
        assert context.root.find("base_link/tcp_site") is not None
        artifact = context.compile_scene_artifact(gobot.PhysicsBackendType.MuJoCoCpu)
        assert artifact["dimensions"]["nbody"] >= 2
        context.clear_scene()

        # Verify generic cylinder/sphere/plane visual + collision helpers and Joint3D mimic properties.
        cyl_vis = gobot.create_cylinder_visual("cyl_v", 0.02, 0.1, (0.0, 0.0, 0.0))
        cyl_col = gobot.create_cylinder_collision("cyl_c", 0.02, 0.1, (0.0, 0.0, 0.0))
        sph_vis = gobot.create_sphere_visual("sph_v", 0.03)
        sph_col = gobot.create_sphere_collision("sph_c", 0.03)
        pln_vis = gobot.create_plane_visual("pln_v", (4.0, 4.0))
        pln_col = gobot.create_plane_collision("pln_c")
        assert abs(float(cyl_vis.rotation_degrees[0]) - 90.0) < 1e-4
        assert cyl_col.type_name == "CollisionShape3D"
        assert sph_vis.type_name == "MeshInstance3D" and sph_col.type_name == "CollisionShape3D"
        assert pln_vis.type_name == "MeshInstance3D" and pln_col.type_name == "CollisionShape3D"
        test_joint = gobot.create_node("Joint3D", "follower")
        test_joint.joint_reference_position = 0.25
        test_joint.mimic_joint = "master"
        test_joint.mimic_multiplier = -1.0
        test_joint.mimic_offset = 0.1
        test_joint.mimic_compliance = 1.6e-5
        test_joint.mimic_damping_ratio = 1.0
        test_joint.mimic_impedance = [0.95, 0.99, 0.001, 0.5, 2.0]
        assert abs(test_joint.joint_reference_position - 0.25) < 1e-6
        assert test_joint.mimic_joint == "master"
        assert abs(test_joint.mimic_compliance - 1.6e-5) < 1e-8
        assert len(test_joint.mimic_impedance) == 5
        assert abs(test_joint.mimic_impedance[0] - 0.95) < 1e-5
        assert abs(test_joint.mimic_impedance[1] - 0.99) < 1e-5
        try:
            test_joint.mimic_impedance = [0.99, 0.5, 0.001, 0.5, 2.0]
            raise AssertionError("expected invalid mimic_impedance to be rejected")
        except RuntimeError:
            pass
        assert abs(test_joint.mimic_impedance[0] - 0.95) < 1e-5

    # P1.2f: Python set_transform / set_global_transform must author instance overrides,
    # support undo/redo, and survive disk save/reload; dangling literal strings colliding
    # with real ExtResource IDs must not be renumbered on re-save.
    with TemporaryDirectory() as override_project:
        context.set_project_path(override_project)

        def _v4_scene(nodes, ext_resources=None):
            return {
                "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                "__META_TYPE__": "SCENE",
                "__TYPE__": "PackedScene",
                "__EXT_RESOURCES__": ext_resources or [],
                "__SUB_RESOURCES__": [],
                "__NODES__": nodes,
            }

        robot_asset_doc = _v4_scene(
            [
                {"name": "Robot", "type": "Node3D", "parent": -1, "properties": {}},
                {"name": "Left", "type": "Joint3D", "parent": 0, "properties": {"drive_stiffness": 100.0}},
                {"name": "Right", "type": "Joint3D", "parent": 0, "properties": {"drive_stiffness": 200.0}},
            ]
        )
        world_doc = _v4_scene(
            [
                {"name": "World", "type": "Node3D", "parent": -1, "properties": {}},
                {"name": "Robot", "type": "Node3D", "parent": 0, "instance": "ExtResource(1_asset)"},
            ],
            [{"__ID__": "1_asset", "__PATH__": "res://robot.jscn", "__TYPE__": "PackedScene"}],
        )
        with open(os.path.join(override_project, "robot.jscn"), "w", encoding="utf-8") as handle:
            json.dump(robot_asset_doc, handle)
        with open(os.path.join(override_project, "world.jscn"), "w", encoding="utf-8") as handle:
            json.dump(world_doc, handle)

        context.load_scene("res://world.jscn")
        inst_robot = context.root.child(0)
        inst_left = inst_robot.child(0)
        inst_right = inst_robot.child(1)
        inst_robot.set_transform([1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0])
        inst_left.set_global_transform([6.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0])
        inst_right.position = [7.0, 0.0, 0.0]

        assert_close_tuple(inst_robot.position, (1.0, 2.0, 3.0), tolerance=1e-5)
        assert_close_tuple(inst_left.position, (5.0, 0.0, 0.0), tolerance=1e-5)
        assert_close_tuple(inst_right.position, (7.0, 0.0, 0.0), tolerance=1e-5)

        gobot.save_scene(context.root, "res://poses.jscn")
        with open(os.path.join(override_project, "poses.jscn"), encoding="utf-8") as handle:
            saved_poses = json.load(handle)
        saved_overrides = saved_poses["__NODES__"][1]["overrides"]
        assert "." in saved_overrides and "position" in saved_overrides["."]
        assert "Left" in saved_overrides and "position" in saved_overrides["Left"]
        assert "Right" in saved_overrides and "position" in saved_overrides["Right"]

        # Undo/redo works for set_global_transform and set_transform too.
        assert context.undo() is True  # undo right.position
        assert_close_tuple(inst_right.position, (0.0, 0.0, 0.0), tolerance=1e-5)
        assert context.undo() is True  # undo left.set_global_transform
        assert_close_tuple(inst_left.position, (0.0, 0.0, 0.0), tolerance=1e-5)
        assert context.undo() is True  # undo robot.set_transform
        assert_close_tuple(inst_robot.position, (0.0, 0.0, 0.0), tolerance=1e-5)
        assert context.redo() is True
        assert_close_tuple(inst_robot.position, (1.0, 2.0, 3.0), tolerance=1e-5)
        assert context.redo() is True
        assert_close_tuple(inst_left.position, (5.0, 0.0, 0.0), tolerance=1e-5)

        context.clear_scene()
        context.load_scene("res://poses.jscn")
        reloaded_robot = context.root.child(0)
        assert_close_tuple(reloaded_robot.position, (1.0, 2.0, 3.0), tolerance=1e-5)
        assert_close_tuple(reloaded_robot.child(0).position, (5.0, 0.0, 0.0), tolerance=1e-5)
        assert_close_tuple(reloaded_robot.child(1).position, (7.0, 0.0, 0.0), tolerance=1e-5)
        context.clear_scene()

        # Dangling string colliding with real ExtResource(1_asset) ID survives load -> save unchanged.
        robot_asset_doc["__NODES__"][1]["name"] = "Left_v2"
        world_doc["__NODES__"][1]["overrides"] = {"Left": {"semantic_label": "ExtResource(1_asset)"}}
        with open(os.path.join(override_project, "robot.jscn"), "w", encoding="utf-8") as handle:
            json.dump(robot_asset_doc, handle)
        with open(os.path.join(override_project, "world.jscn"), "w", encoding="utf-8") as handle:
            json.dump(world_doc, handle)

        context.load_scene("res://world.jscn")
        gobot.save_scene(context.root, "res://collided.jscn")
        with open(os.path.join(override_project, "collided.jscn"), encoding="utf-8") as handle:
            collided_doc = json.load(handle)
        assert collided_doc["__NODES__"][1]["overrides"]["Left"]["semantic_label"] == "ExtResource(1_asset)"
        assert collided_doc["__NODES__"][1]["override_types"]["Left"]["semantic_label"] == "String"
        context.clear_scene()

        # P1.2g: Joint3D kinematic state consistency (edit order, limit decoupling, Motion edit guards, consecutive Undo, axis refresh).
        def make_motion_world(prefix, initial_q):
            source_doc = {
                "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                "__META_TYPE__": "SCENE",
                "__TYPE__": "PackedScene",
                "__EXT_RESOURCES__": [],
                "__SUB_RESOURCES__": [],
                "__NODES__": [
                    {"name": "Robot", "type": "Robot3D", "parent": -1, "properties": {"mode": "Assembly"}},
                    {
                        "name": "Slider",
                        "type": "Joint3D",
                        "parent": 0,
                        "properties": {
                            "joint_type": "Prismatic",
                            "lower_limit": 0.0,
                            "upper_limit": 10.0,
                            "joint_position": initial_q,
                            "axis": {"matrix_data": {"rows": 3, "cols": 1, "storage": [1.0, 0.0, 0.0]}},
                        },
                    },
                    {"name": "Link", "type": "Link3D", "parent": 1, "properties": {}},
                ],
            }
            scene_doc = {
                "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                "__META_TYPE__": "SCENE",
                "__TYPE__": "PackedScene",
                "__EXT_RESOURCES__": [
                    {"__ID__": "1_asset", "__PATH__": f"res://{prefix}_source.jscn", "__TYPE__": "PackedScene"}
                ],
                "__SUB_RESOURCES__": [],
                "__NODES__": [
                    {"name": "World", "type": "Node3D", "parent": -1, "properties": {}},
                    {"name": "Robot", "type": "Robot3D", "parent": 0, "instance": "ExtResource(1_asset)"},
                ],
            }
            with open(os.path.join(override_project, f"{prefix}_source.jscn"), "w", encoding="utf-8") as handle:
                json.dump(source_doc, handle)
            with open(os.path.join(override_project, f"{prefix}.jscn"), "w", encoding="utf-8") as handle:
                json.dump(scene_doc, handle)

        # 1. q_first vs mode_first both produce identical pose (Link.x = 2.0) live and reloaded.
        for kind in ("p12g_mode_first", "p12g_q_first"):
            make_motion_world(kind, 0.0)
            context.load_scene(f"res://{kind}.jscn")
            r = context.root.child(0)
            j = r.child(0)
            l = j.child(0)
            if kind == "p12g_q_first":
                j.joint_position = 2.0
                r.mode = gobot.RobotMode.Motion
            else:
                r.mode = gobot.RobotMode.Motion
                j.joint_position = 2.0
            assert_close_tuple(l.position, (2.0, 0.0, 0.0), tolerance=1e-5)
            assert abs(j.get("motion_reference_position") - 0.0) < 1e-6
            gobot.save_scene(context.root, f"res://{kind}_saved.jscn")
            context.clear_scene()
            context.load_scene(f"res://{kind}_saved.jscn")
            r2 = context.root.child(0)
            j2 = r2.child(0)
            l2 = j2.child(0)
            assert abs(j2.joint_position - 2.0) < 1e-6
            assert abs(j2.get("motion_reference_position") - 0.0) < 1e-6
            assert_close_tuple(l2.position, (2.0, 0.0, 0.0), tolerance=1e-5)
            context.clear_scene()

        # 2. Limit change keeps historical q_ref = 4.0 across live edit and disk reload.
        make_motion_world("p12g_limit", 4.0)
        context.load_scene("res://p12g_limit.jscn")
        r = context.root.child(0)
        j = r.child(0)
        l = j.child(0)
        r.mode = gobot.RobotMode.Motion
        j.joint_position = 1.0
        j.upper_limit = 2.0
        assert abs(j.get("motion_reference_position") - 4.0) < 1e-6
        assert_close_tuple(l.position, (-3.0, 0.0, 0.0), tolerance=1e-5)
        gobot.save_scene(context.root, "res://p12g_limit_saved.jscn")
        context.clear_scene()
        context.load_scene("res://p12g_limit_saved.jscn")
        j2 = context.root.child(0).child(0)
        l2 = j2.child(0)
        assert abs(j2.joint_position - 1.0) < 1e-6
        assert abs(j2.get("motion_reference_position") - 4.0) < 1e-6
        assert_close_tuple(l2.position, (-3.0, 0.0, 0.0), tolerance=1e-5)
        context.clear_scene()

        # 3. Motion mode blocks Joint3D and driven child assembly transforms, while Assembly edit + consecutive Undo + axis refresh work.
        make_motion_world("p12g_edit", 0.0)
        context.load_scene("res://p12g_edit.jscn")
        r = context.root.child(0)
        j = r.child(0)
        l = j.child(0)
        l.position = [5.0, 0.0, 0.0]
        r.mode = gobot.RobotMode.Motion
        j.joint_position = 2.0
        assert_close_tuple(l.position, (7.0, 0.0, 0.0), tolerance=1e-5)

        for blocked_fn in (
            lambda: setattr(l, "position", [9.0, 0.0, 0.0]),
            lambda: l.set_transform([9.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
            lambda: setattr(j, "position", [3.0, 0.0, 0.0]),
            lambda: j.set_transform([3.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
        ):
            blocked = False
            try:
                blocked_fn()
            except RuntimeError:
                blocked = True
            assert blocked, "expected Motion-mode assembly transform edit to raise RuntimeError"
        assert_close_tuple(l.position, (7.0, 0.0, 0.0), tolerance=1e-5)
        assert_close_tuple(j.position, (0.0, 0.0, 0.0), tolerance=1e-5)

        # Axis update in Motion refreshes live pose immediately and undoes cleanly.
        j.axis = [0.0, 1.0, 0.0]
        assert_close_tuple(l.position, (5.0, 2.0, 0.0), tolerance=1e-5)
        assert context.undo() is True
        assert_close_tuple(l.position, (7.0, 0.0, 0.0), tolerance=1e-5)

        # Consecutive Undo after Assembly switch + joint_position edit restores Motion pose.
        r.mode = gobot.RobotMode.Assembly
        j.joint_position = 3.0
        assert context.undo() is True
        assert context.undo() is True
        assert r.mode == gobot.RobotMode.Motion
        assert abs(j.joint_position - 2.0) < 1e-6
        assert abs(j.get("motion_reference_position") - 0.0) < 1e-6
        assert_close_tuple(l.position, (7.0, 0.0, 0.0), tolerance=1e-5)

        gobot.save_scene(context.root, "res://p12g_edit_saved.jscn")
        context.clear_scene()
        context.load_scene("res://p12g_edit_saved.jscn")
        l2 = context.root.child(0).child(0).child(0)
        assert_close_tuple(l2.position, (7.0, 0.0, 0.0), tolerance=1e-5)
        context.clear_scene()

        # P1.2h: Subscene Link/Joint instances inside plain Robot3D, Motion hierarchy guards, and initial_position limits.
        plain_robot_nodes = [
            {"name": "Robot", "type": "Robot3D", "parent": -1, "properties": {"mode": "Assembly"}},
            {
                "name": "Slider",
                "type": "Joint3D",
                "parent": 0,
                "properties": {
                    "joint_type": "Prismatic",
                    "lower_limit": 0.0,
                    "upper_limit": 10.0,
                    "joint_position": 0.0,
                    "axis": {"matrix_data": {"rows": 3, "cols": 1, "storage": [1.0, 0.0, 0.0]}},
                },
            },
            {"name": "Link", "type": "Link3D", "parent": 1, "properties": {}},
        ]
        for split_index in (2, 1):
            sub_nodes = [dict(node) for node in plain_robot_nodes[split_index:]]
            sub_type = sub_nodes[0]["type"]
            for node in sub_nodes:
                node["parent"] -= split_index
            sub_name = f"p12h_sub_{sub_type}"
            with open(os.path.join(override_project, f"{sub_name}.jscn"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                        "__META_TYPE__": "SCENE",
                        "__TYPE__": "PackedScene",
                        "__EXT_RESOURCES__": [],
                        "__SUB_RESOURCES__": [],
                        "__NODES__": sub_nodes,
                    },
                    handle,
                )
            outer_nodes = [dict(node) for node in plain_robot_nodes[:split_index]] + [
                {
                    "name": sub_nodes[0]["name"],
                    "type": sub_type,
                    "parent": split_index - 1,
                    "instance": "ExtResource(1_asset)",
                }
            ]
            outer_name = f"p12h_robot_{sub_type}"
            with open(os.path.join(override_project, f"{outer_name}.jscn"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                        "__META_TYPE__": "SCENE",
                        "__TYPE__": "PackedScene",
                        "__EXT_RESOURCES__": [
                            {"__ID__": "1_asset", "__PATH__": f"res://{sub_name}.jscn", "__TYPE__": "PackedScene"}
                        ],
                        "__SUB_RESOURCES__": [],
                        "__NODES__": outer_nodes,
                    },
                    handle,
                )

            context.load_scene(f"res://{outer_name}.jscn")
            r = context.root
            j = r.child(0)
            l = j.child(0)
            l.position = [5.0, 0.0, 0.0]
            r.mode = gobot.RobotMode.Motion
            j.joint_position = 2.0
            assert_close_tuple(l.position, (7.0, 0.0, 0.0), tolerance=1e-5)

            gobot.save_scene(context.root, f"res://{outer_name}_saved.jscn")
            context.clear_scene()
            context.load_scene(f"res://{outer_name}_saved.jscn")
            r2 = context.root
            j2 = r2.child(0)
            l2 = j2.child(0)
            assert abs(j2.joint_position - 2.0) < 1e-6
            assert_close_tuple(l2.position, (7.0, 0.0, 0.0), tolerance=1e-5)
            j2.joint_position = 3.0
            assert_close_tuple(l2.position, (8.0, 0.0, 0.0), tolerance=1e-5)
            r2.mode = gobot.RobotMode.Assembly
            assert_close_tuple(l2.position, (5.0, 0.0, 0.0), tolerance=1e-5)
            context.clear_scene()

        # Plain Robot3D: Motion mode blocks structural reparent/remove/add, and initial_position clamps & undoes.
        with open(os.path.join(override_project, "p12h_plain.jscn"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                    "__META_TYPE__": "SCENE",
                    "__TYPE__": "PackedScene",
                    "__EXT_RESOURCES__": [],
                    "__SUB_RESOURCES__": [],
                    "__NODES__": plain_robot_nodes,
                },
                handle,
            )
        context.load_scene("res://p12h_plain.jscn")
        r = context.root
        j = r.child(0)
        l = j.child(0)
        j.initial_position = 4.0
        j.upper_limit = 2.0
        assert abs(j.initial_position - 2.0) < 1e-6
        gobot.save_scene(context.root, "res://p12h_plain_saved.jscn")
        assert context.undo() is True
        assert abs(j.upper_limit - 10.0) < 1e-6
        assert abs(j.initial_position - 4.0) < 1e-6

        r.mode = gobot.RobotMode.Motion
        j.joint_position = 2.0
        extra_child = gobot.create_node("Node3D", "Extra")
        for blocked_struct_fn in (
            lambda: l.reparent(r),
            lambda: j.remove_child(l, False),
            lambda: j.add_child(extra_child),
        ):
            blocked = False
            try:
                blocked_struct_fn()
            except RuntimeError:
                blocked = True
            assert blocked, "expected Motion-mode hierarchy mutation to raise RuntimeError"
        assert l.parent.name == "Slider"
        context.clear_scene()

        context.load_scene("res://p12h_plain_saved.jscn")
        assert abs(context.root.child(0).initial_position - 2.0) < 1e-6
        context.clear_scene()

        # P1.2i: Merged consecutive limit edits must Redo to exact clamped state matching disk and scene_dirty.
        context.load_scene("res://p12h_plain.jscn")
        r = context.root
        j = r.child(0)
        l = j.child(0)
        j.initial_position = 4.0
        r.mode = gobot.RobotMode.Motion
        j.joint_position = 4.0
        j.upper_limit = 2.0
        j.upper_limit = 6.0
        assert abs(j.upper_limit - 6.0) < 1e-6
        assert abs(j.joint_position - 2.0) < 1e-6
        assert abs(j.initial_position - 2.0) < 1e-6
        assert_close_tuple(l.position, (2.0, 0.0, 0.0), tolerance=1e-5)

        gobot.save_scene(context.root, "res://p12i_merged_saved.jscn")
        context.mark_scene_clean()
        assert context.scene_dirty is False
        assert context.undo() is True
        assert context.scene_dirty is True
        assert abs(j.upper_limit - 10.0) < 1e-6
        assert abs(j.joint_position - 4.0) < 1e-6
        assert abs(j.initial_position - 4.0) < 1e-6
        assert_close_tuple(l.position, (4.0, 0.0, 0.0), tolerance=1e-5)

        assert context.redo() is True
        assert context.scene_dirty is False
        assert abs(j.upper_limit - 6.0) < 1e-6
        assert abs(j.joint_position - 2.0) < 1e-6
        assert abs(j.initial_position - 2.0) < 1e-6
        assert_close_tuple(l.position, (2.0, 0.0, 0.0), tolerance=1e-5)
        context.clear_scene()

        context.load_scene("res://p12i_merged_saved.jscn")
        assert abs(context.root.child(0).upper_limit - 6.0) < 1e-6
        assert abs(context.root.child(0).joint_position - 2.0) < 1e-6
        assert abs(context.root.child(0).initial_position - 2.0) < 1e-6
        assert_close_tuple(context.root.child(0).child(0).position, (2.0, 0.0, 0.0), tolerance=1e-5)
        context.clear_scene()

        # P1.2i: Empty Robot3D in Motion mode syncs joints attached directly or via Link3D.
        cartpole_live = gobot.scene.create_cartpole_scene()
        cp_slider = cartpole_live.find("rail/slider")
        cp_cart = cartpole_live.find("rail/slider/cart")
        cp_slider.joint_position = 1.0
        assert_close_tuple(cp_cart.position, (1.0, 0.0, 0.0), tolerance=1e-5)
        gobot.save_scene(cartpole_live, "res://p12i_cartpole_live.jscn")
        context.load_scene("res://p12i_cartpole_live.jscn")
        assert_close_tuple(context.root.find("rail/slider/cart").position, (1.0, 0.0, 0.0), tolerance=1e-5)
        context.clear_scene()

        motion_empty_root = gobot.create_node("Node3D", "MotionAttachWorld")
        motion_empty_robot = gobot.create_node("Robot3D", "EmptyMotionBot")
        motion_empty_robot.mode = gobot.RobotMode.Motion
        motion_empty_root.add_child(motion_empty_robot)
        detached_frame = gobot.create_node("Link3D", "Frame")
        detached_joint = gobot.create_node("Joint3D", "Slider")
        detached_joint.joint_type = gobot.JointType.Prismatic
        detached_joint.axis = (1.0, 0.0, 0.0)
        detached_joint.lower_limit = 0.0
        detached_joint.upper_limit = 10.0
        detached_link = gobot.create_node("Link3D", "Link")
        detached_joint.add_child(detached_link)
        detached_frame.add_child(detached_joint)
        motion_empty_root.add_child(detached_frame)
        detached_frame.reparent(motion_empty_robot)
        detached_joint.joint_position = 2.0
        assert_close_tuple(detached_link.position, (2.0, 0.0, 0.0), tolerance=1e-5)
        gobot.save_scene(motion_empty_robot, "res://p12i_attach_saved.jscn")
        context.load_scene("res://p12i_attach_saved.jscn")
        assert_close_tuple(context.root.find("Frame/Slider/Link").position, (2.0, 0.0, 0.0), tolerance=1e-5)
        context.clear_scene()

        # P1.2i: Undoing first joint drive in Motion mode clears assembly pose cache & edit lock.
        empty_seed = gobot.create_node("Robot3D", "UndoDriveActive")
        gobot.save_scene(empty_seed, "res://p12i_empty_active.jscn")
        context.load_scene("res://p12i_empty_active.jscn")
        active_bot = context.root
        active_bot.mode = gobot.RobotMode.Motion
        active_joint = gobot.create_node("Joint3D", "Slider")
        active_joint.joint_type = gobot.JointType.Prismatic
        active_joint.axis = (1.0, 0.0, 0.0)
        active_joint.lower_limit = -10.0
        active_joint.upper_limit = 10.0
        active_link = gobot.create_node("Link3D", "Link")
        active_joint.add_child(active_link)
        active_bot.add_child(active_joint)

        active_link.position = (5.0, 0.0, 0.0)
        assert_close_tuple(active_link.position, (5.0, 0.0, 0.0), tolerance=1e-5)
        active_joint.joint_position = 2.0
        assert_close_tuple(active_link.position, (7.0, 0.0, 0.0), tolerance=1e-5)

        assert context.undo() is True
        assert abs(active_joint.joint_position - 0.0) < 1e-6
        assert_close_tuple(active_link.position, (5.0, 0.0, 0.0), tolerance=1e-5)
        assert context.undo() is True
        assert_close_tuple(active_link.position, (0.0, 0.0, 0.0), tolerance=1e-5)

        gobot.save_scene(context.root, "res://p12i_after_double_undo.jscn")
        recheck_ctx = gobot.app.create_context()
        recheck_ctx.set_project_path(override_project)
        recheck_ctx.load_scene("res://p12i_after_double_undo.jscn")
        assert_close_tuple(recheck_ctx.root.find("Slider/Link").position, (0.0, 0.0, 0.0), tolerance=1e-5)
        recheck_ctx.clear_scene()

        assert context.redo() is True
        assert_close_tuple(active_link.position, (5.0, 0.0, 0.0), tolerance=1e-5)
        assert context.redo() is True
        assert_close_tuple(active_link.position, (7.0, 0.0, 0.0), tolerance=1e-5)

        # Undo first drive and immediately author a new assembly offset.
        assert context.undo() is True
        active_link.position = (9.0, 0.0, 0.0)
        assert_close_tuple(active_link.position, (9.0, 0.0, 0.0), tolerance=1e-5)
        active_joint.joint_position = 2.0
        assert_close_tuple(active_link.position, (11.0, 0.0, 0.0), tolerance=1e-5)

        # Nested Assembly Robot3D inside locked Motion Robot3D remains editable.
        inner_bot = gobot.create_node("Robot3D", "InnerAssembly")
        inner_bot.mode = gobot.RobotMode.Assembly
        inner_link = gobot.create_node("Link3D", "InnerLink")
        inner_bot.add_child(inner_link)
        active_bot.add_child(inner_bot)
        inner_joint_direct = gobot.create_node("Joint3D", "InnerDirectJoint")
        inner_bot.add_child(inner_joint_direct)
        inner_joint_indirect = gobot.create_node("Joint3D", "InnerIndirectJoint")
        inner_link.add_child(inner_joint_indirect)
        assert inner_bot.find("InnerDirectJoint") is not None
        assert inner_bot.find("InnerLink/InnerIndirectJoint") is not None
        context.clear_scene()

        # P1.2i: Adjacent Joint3D chain (MJCF multi-joint body) preserves pose across both edit orders,
        # disk save/reload, Assembly/Motion toggle, and Undo/Redo.
        two_mjcf_path = os.path.join(override_project, "p12i_two_joints.mjcf")
        with open(two_mjcf_path, "w", encoding="utf-8") as handle:
            handle.write(
                '<mujoco model="Stage">\n'
                "  <worldbody>\n"
                '    <body name="Tip">\n'
                '      <joint name="X" type="slide" axis="1 0 0"/>\n'
                '      <joint name="Y" type="slide" axis="0 1 0"/>\n'
                '      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>\n'
                "    </body>\n"
                "  </worldbody>\n"
                "</mujoco>\n"
            )
        mjcf_world_src = os.path.join(override_project, "p12i_mjcf_world_src.jscn")
        with open(mjcf_world_src, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                    "__META_TYPE__": "SCENE",
                    "__TYPE__": "PackedScene",
                    "__EXT_RESOURCES__": [
                        {
                            "__ID__": "1_stage",
                            "__TYPE__": "PackedScene",
                            "__PATH__": "res://p12i_two_joints.mjcf",
                        }
                    ],
                    "__SUB_RESOURCES__": [],
                    "__NODES__": [
                        {"name": "World", "type": "Node3D", "parent": -1, "properties": {}},
                        {
                            "name": "Bot",
                            "type": "Robot3D",
                            "parent": 0,
                            "instance": "ExtResource(1_stage)",
                            "overrides": {},
                        },
                    ],
                },
                handle,
            )

        for order_tag, x_first in (("x_first", True), ("y_first", False)):
            context.load_scene("res://p12i_mjcf_world_src.jscn")
            bot = context.root.find("Bot")
            bot.mode = gobot.RobotMode.Motion
            if x_first:
                bot.find("X").joint_position = 2.0
                bot.find("X/Y").joint_position = 3.0
            else:
                bot.find("X/Y").joint_position = 3.0
                bot.find("X").joint_position = 2.0

            def tip_sum(b):
                return tuple((b.find("X").position + b.find("X/Y").position + b.find("X/Y/Tip").position).tolist())

            assert_close_tuple(tip_sum(bot), (2.0, 3.0, 0.0), tolerance=1e-5)
            saved_name = f"res://p12i_mjcf_saved_{order_tag}.jscn"
            gobot.save_scene(context.root, saved_name)
            context.clear_scene()
            context.load_scene(saved_name)
            reopened = context.root.find("Bot")
            assert abs(reopened.find("X").joint_position - 2.0) < 1e-6
            assert abs(reopened.find("X/Y").joint_position - 3.0) < 1e-6
            assert_close_tuple(tip_sum(reopened), (2.0, 3.0, 0.0), tolerance=1e-5)
            context.clear_scene()

        for dynamic_attach in (True, False):
            seed_name = f"res://p12i_chain_seed_{dynamic_attach}.jscn"
            gobot.save_scene(gobot.create_node("Robot3D", "Stage"), seed_name)
            context.load_scene(seed_name)
            stage_bot = context.root
            if dynamic_attach:
                stage_bot.mode = gobot.RobotMode.Motion
            jx = gobot.create_node("Joint3D", "X")
            jx.joint_type = gobot.JointType.Prismatic
            jx.axis = (1.0, 0.0, 0.0)
            jy = gobot.create_node("Joint3D", "Y")
            jy.joint_type = gobot.JointType.Prismatic
            jy.axis = (0.0, 1.0, 0.0)
            jtip = gobot.create_node("Link3D", "Tip")
            jy.add_child(jtip)
            jx.add_child(jy)
            stage_bot.add_child(jx)
            stage_bot.mode = gobot.RobotMode.Motion
            jx.joint_position = 2.0
            assert_close_tuple(jy.position, (2.0, 0.0, 0.0), tolerance=1e-5)
            jy.joint_position = 3.0
            assert_close_tuple(jy.position, (2.0, 0.0, 0.0), tolerance=1e-5)
            assert_close_tuple(jtip.position, (0.0, 3.0, 0.0), tolerance=1e-5)

            chain_saved = f"res://p12i_chain_saved_{dynamic_attach}.jscn"
            gobot.save_scene(stage_bot, chain_saved)
            cold_ctx = gobot.app.create_context()
            cold_ctx.set_project_path(override_project)
            cold_ctx.load_scene(chain_saved)
            assert_close_tuple(cold_ctx.root.find("X/Y").position, (2.0, 0.0, 0.0), tolerance=1e-5)
            assert_close_tuple(cold_ctx.root.find("X/Y/Tip").position, (0.0, 3.0, 0.0), tolerance=1e-5)
            cold_ctx.clear_scene()

            stage_bot.mode = gobot.RobotMode.Assembly
            assert_close_tuple(jy.position, (0.0, 0.0, 0.0), tolerance=1e-5)
            assert_close_tuple(jtip.position, (0.0, 0.0, 0.0), tolerance=1e-5)
            assert context.undo() is True
            assert_close_tuple(jy.position, (2.0, 0.0, 0.0), tolerance=1e-5)
            assert_close_tuple(jtip.position, (0.0, 3.0, 0.0), tolerance=1e-5)
            assert context.undo() is True
            assert_close_tuple(jy.position, (2.0, 0.0, 0.0), tolerance=1e-5)
            assert_close_tuple(jtip.position, (0.0, 0.0, 0.0), tolerance=1e-5)
            assert context.undo() is True
            assert_close_tuple(jy.position, (0.0, 0.0, 0.0), tolerance=1e-5)
            assert_close_tuple(jtip.position, (0.0, 0.0, 0.0), tolerance=1e-5)
            assert context.redo() is True
            assert_close_tuple(jy.position, (2.0, 0.0, 0.0), tolerance=1e-5)
            assert_close_tuple(jtip.position, (0.0, 0.0, 0.0), tolerance=1e-5)
            assert context.redo() is True
            assert_close_tuple(jy.position, (2.0, 0.0, 0.0), tolerance=1e-5)
            assert_close_tuple(jtip.position, (0.0, 3.0, 0.0), tolerance=1e-5)
            context.clear_scene()

        # P1.3: Non-finite override writes (NaN / inf) on scene instances must be rejected before save/reload.
        cam_asset = gobot.create_node("Camera3D", "CamAsset")
        cam_asset.set("fov_y", 75.0)
        gobot.save_scene(cam_asset, "res://p13_cam_asset.jscn")
        cam_world_path = os.path.join(override_project, "p13_cam_world.jscn")
        with open(cam_world_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                    "__META_TYPE__": "SCENE",
                    "__TYPE__": "PackedScene",
                    "__EXT_RESOURCES__": [
                        {
                            "__ID__": "1_cam",
                            "__TYPE__": "PackedScene",
                            "__PATH__": "res://p13_cam_asset.jscn",
                        }
                    ],
                    "__SUB_RESOURCES__": [],
                    "__NODES__": [
                        {"name": "World", "type": "Node3D", "parent": -1, "properties": {}},
                        {
                            "name": "CamInst",
                            "type": "Camera3D",
                            "parent": 0,
                            "instance": "ExtResource(1_cam)",
                            "overrides": {},
                        },
                    ],
                },
                handle,
            )
        context.load_scene("res://p13_cam_world.jscn")
        context.mark_scene_clean()
        cam_inst = context.root.find("CamInst")
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            threw_nan = False
            try:
                cam_inst.set("fov_y", bad_val)
            except RuntimeError:
                threw_nan = True
            assert threw_nan, f"expected RuntimeError for non-finite fov_y={bad_val}"
            assert abs(cam_inst.get("fov_y") - 75.0) < 1e-6
        assert context.scene_dirty is False
        gobot.save_scene(context.root, "res://p13_cam_world_saved.jscn")
        saved_cam_doc = json.loads(Path(override_project, "p13_cam_world_saved.jscn").read_text(encoding="utf-8"))
        assert "overrides" not in saved_cam_doc["__NODES__"][1]
        context.clear_scene()

        # P1.3: Singular parent scale must reject set_global_transform without leaving NaN on child pose.
        base_asset_path = os.path.join(override_project, "p13_singular_base.jscn")
        singular_world_path = os.path.join(override_project, "p13_singular_world.jscn")
        with open(base_asset_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                    "__META_TYPE__": "SCENE",
                    "__TYPE__": "PackedScene",
                    "__EXT_RESOURCES__": [],
                    "__SUB_RESOURCES__": [],
                    "__NODES__": [{"name": "Base", "type": "Node3D", "parent": -1, "properties": {}}],
                },
                handle,
            )
        with open(singular_world_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                    "__META_TYPE__": "SCENE",
                    "__TYPE__": "PackedScene",
                    "__EXT_RESOURCES__": [
                        {"__ID__": "base", "__PATH__": "res://p13_singular_base.jscn", "__TYPE__": "PackedScene"}
                    ],
                    "__SUB_RESOURCES__": [],
                    "__NODES__": [
                        {"name": "World", "type": "Node3D", "parent": -1, "properties": {}},
                        {"name": "Instance", "type": "Node3D", "parent": 0, "instance": "ExtResource(base)"},
                    ],
                },
                handle,
            )
        context.load_scene("res://p13_singular_world.jscn")
        context.root.scale = (0.0, 1.0, 1.0)
        singular_child = context.root.child(0)
        singular_child.position = (1.0, 2.0, 3.0)
        threw_singular = False
        try:
            singular_child.set_global_transform((4.0, 5.0, 6.0), (1.0, 0.0, 0.0, 0.0))
        except RuntimeError:
            threw_singular = True
        assert threw_singular, "expected RuntimeError for set_global_transform under singular parent"
        assert_close_tuple(singular_child.position, (1.0, 2.0, 3.0), tolerance=1e-6)
        assert_close_tuple(singular_child.scale, (1.0, 1.0, 1.0), tolerance=1e-6)
        gobot.save_scene(context.root, "res://p13_singular_saved.jscn")
        saved_singular = json.loads(Path(override_project, "p13_singular_saved.jscn").read_text(encoding="utf-8"))
        assert_close_tuple(
            saved_singular["__NODES__"][1]["overrides"]["."]["position"]["matrix_data"]["storage"],
            (1.0, 2.0, 3.0),
            tolerance=1e-6,
        )
        context.clear_scene()

        # P1.3: Rotated singular ancestor hierarchy (det != 0 due to fp rounding) must also reject
        # set_global_transform without mutating pose, undo stack, or persisted .jscn overrides.
        rotated_singular_world_path = os.path.join(override_project, "p13_rotated_singular_world.jscn")
        with open(rotated_singular_world_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                    "__META_TYPE__": "SCENE",
                    "__TYPE__": "PackedScene",
                    "__EXT_RESOURCES__": [
                        {"__ID__": "base", "__PATH__": "res://p13_singular_base.jscn", "__TYPE__": "PackedScene"}
                    ],
                    "__SUB_RESOURCES__": [],
                    "__NODES__": [
                        {"name": "World", "type": "Node3D", "parent": -1, "properties": {}},
                        {"name": "Tilt", "type": "Node3D", "parent": 0, "properties": {}},
                        {"name": "Instance", "type": "Node3D", "parent": 1, "instance": "ExtResource(base)"},
                    ],
                },
                handle,
            )
        context.load_scene("res://p13_rotated_singular_world.jscn")
        context.root.rotation_degrees = (30.0, 20.0, 10.0)
        context.root.scale = (0.0, 1.0, 1.0)
        tilt_parent = context.root.child(0)
        tilt_parent.rotation_degrees = (18.0, 33.0, 60.0)
        rotated_instance = tilt_parent.child(0)
        rotated_instance.position = (1.0, 2.0, 3.0)
        threw_rotated_singular = False
        try:
            rotated_instance.set_global_transform((4.0, 5.0, 6.0), (1.0, 0.0, 0.0, 0.0))
        except RuntimeError:
            threw_rotated_singular = True
        assert threw_rotated_singular, "expected RuntimeError under rotated singular ancestor"
        assert_close_tuple(rotated_instance.position, (1.0, 2.0, 3.0), tolerance=1e-6)
        assert_close_tuple(rotated_instance.rotation_degrees, (0.0, 0.0, 0.0), tolerance=1e-6)
        assert_close_tuple(rotated_instance.scale, (1.0, 1.0, 1.0), tolerance=1e-6)
        gobot.save_scene(context.root, "res://p13_rotated_singular_saved.jscn")
        saved_rotated_singular = json.loads(
            Path(override_project, "p13_rotated_singular_saved.jscn").read_text(encoding="utf-8")
        )
        assert saved_rotated_singular["__NODES__"][2]["overrides"]["."].keys() == {"position"}
        assert_close_tuple(
            saved_rotated_singular["__NODES__"][2]["overrides"]["."]["position"]["matrix_data"]["storage"],
            (1.0, 2.0, 3.0),
            tolerance=1e-6,
        )
        assert context.undo() is True
        assert_close_tuple(rotated_instance.position, (0.0, 0.0, 0.0), tolerance=1e-6)
        context.clear_scene()

    # Multi-AppContext isolation: cross-context attachment, transaction dispatch,
    # NodeSetName scoping, and NodeIsValid liveness/epoch checking.
    ctx_a = gobot.app.create_context()
    ctx_b = gobot.app.create_context()
    ctx_a.set_project_path("/tmp")
    ctx_b.set_project_path("/tmp")
    ctx_a.load_scene("res://gobot_python_binding_cartpole.jscn")
    ctx_b.load_scene("res://gobot_python_binding_cartpole.jscn")
    ctx_a.mark_scene_clean()
    ctx_b.mark_scene_clean()

    # Create detached node while default context is active, then attach into ctx_a.
    orphan = gobot.create_node("Node3D", "orphan")
    attached = ctx_a.root.add_child(orphan)
    assert ctx_a.scene_dirty is True
    assert ctx_b.scene_dirty is False
    ctx_a.mark_scene_clean()
    ctx_b.mark_scene_clean()

    # Rename via original handle and via ctx_a.transaction using returned handle.
    orphan.name = "renamed_via_orig"
    assert ctx_a.scene_dirty is True
    assert ctx_b.scene_dirty is False
    assert ctx_b.undo() is False

    with ctx_a.transaction("rename_in_ctx_a"):
        attached.name = "renamed_via_attached"
    assert attached.name == "renamed_via_attached"
    assert orphan.name == "renamed_via_attached"
    assert ctx_a.scene_dirty is True
    assert ctx_b.scene_dirty is False

    # Both undos must belong strictly to ctx_a.
    assert ctx_a.undo() is True
    assert attached.name == "renamed_via_orig"
    assert ctx_a.undo() is True
    assert attached.name == "orphan"
    assert ctx_a.scene_dirty is False

    # Independently created handles follow the live scene through reparent and undo.
    attached.reparent(ctx_b.root)
    ctx_a.mark_scene_clean()
    ctx_b.mark_scene_clean()
    orphan.name = "moved"
    assert ctx_b.scene_dirty and not ctx_a.scene_dirty
    assert ctx_b.undo() and attached.name == "orphan"
    assert ctx_b.undo() and attached.parent.id == ctx_a.root.id
    ctx_a.mark_scene_clean()
    ctx_b.mark_scene_clean()
    attached.name = "restored"
    assert ctx_a.scene_dirty and not ctx_b.scene_dirty
    assert ctx_a.undo() and orphan.name == "orphan"

    # Clearing the source (default) context and unrelated ctx_b must keep both handles valid.
    context.clear_scene()
    ctx_b.clear_scene()
    assert orphan.valid is True
    assert attached.valid is True
    assert orphan.name == "orphan"
    assert attached.name == "orphan"

    # An alias may first be used after its old context has already been cleared.
    ctx_b.load_scene("res://gobot_python_binding_cartpole.jscn")
    old_alias = ctx_a.root.add_child(gobot.create_node("Node3D", "survivor"))
    moved = ctx_a.root.find("survivor")
    moved.reparent(ctx_b.root)

    # Clearing ctx_a invalidates the two nodes' handles according to their current tree.
    ctx_a.clear_scene()
    assert orphan.valid is False
    assert attached.valid is False
    assert moved.valid and old_alias.valid and old_alias.parent.id == ctx_b.root.id
    ctx_b.clear_scene()
    assert not old_alias.valid and not moved.valid

    # P2.1b: End-to-end local child additions, local nested scene instances, cycle protection,
    # and unresolved attachment delete/reattach with Undo/Redo & tombstone handle isolation.
    with TemporaryDirectory() as p21b_project:
        gobot.set_project_path(p21b_project)
        p21b_ctx = gobot.app.create_context()
        p21b_ctx.set_project_path(p21b_project)

        # Build source Robot.jscn (Robot -> BaseLink, Wrist) and Gripper.jscn (Gripper -> Finger).
        robot_src = gobot.create_node("Node3D", "Robot")
        robot_src.add_child(gobot.create_node("Node3D", "BaseLink"))
        robot_src.add_child(gobot.create_node("Node3D", "Wrist"))
        gobot.save_scene(robot_src, "res://robot.jscn")

        gripper_src = gobot.create_node("Node3D", "Gripper")
        finger_src = gobot.create_node("Joint3D", "Finger")
        finger_src.set("drive_stiffness", 50.0)
        gripper_src.add_child(finger_src)
        gobot.save_scene(gripper_src, "res://gripper.jscn")

        # Create empty world.jscn and load it into p21b_ctx.
        world_seed = gobot.create_node("Node3D", "World")
        gobot.save_scene(world_seed, "res://world.jscn")
        world_root = p21b_ctx.load_scene("res://world.jscn")

        # Mount Robot at root, then mount local Camera3D and local nested Gripper under Robot/Wrist.
        robot = world_root.add_scene_instance("res://robot.jscn")
        assert robot.is_scene_instance is True
        assert robot.scene_instance_path == "res://robot.jscn"
        assert robot.is_inherited is False
        assert robot.is_local_child is False

        wrist = robot.find("Wrist")
        assert wrist is not None
        assert wrist.is_inherited is True
        assert wrist.is_local_child is False

        # Inherited nodes remain structurally protected.
        try:
            wrist.name = "IllegalRename"
            raise AssertionError("expected renaming inherited node to fail")
        except RuntimeError:
            pass
        try:
            wrist.reparent(world_root)
            raise AssertionError("expected reparenting inherited node to fail")
        except RuntimeError:
            pass

        cam = wrist.add_child(gobot.create_node("Camera3D", "RGBCam"), True)
        assert cam.is_local_child is True
        assert cam.is_inherited is False
        assert cam.is_scene_instance is False
        cam.set("fov_y", 72.0)

        gripper = wrist.add_scene_instance("res://gripper.jscn")
        assert gripper.is_local_child is True
        assert gripper.is_scene_instance is True
        assert gripper.scene_instance_path == "res://gripper.jscn"
        assert gripper.is_inherited is False
        finger = gripper.find("Finger")
        assert finger is not None
        assert finger.is_inherited is True
        assert finger.is_local_child is False
        finger.set("drive_stiffness", 160.0)

        # Self-cycle and transitive cycle (World -> Wrapper -> World) are rejected.
        try:
            world_root.add_scene_instance("res://world.jscn")
            raise AssertionError("expected self-cycle add_scene_instance to fail")
        except RuntimeError:
            pass

        gobot.save_scene(world_root, "res://world.jscn")

        # Wrap world.jscn inside wrapper.jscn and verify adding wrapper.jscn back into world.jscn fails.
        wrap_ctx = gobot.app.create_context()
        wrap_ctx.set_project_path(p21b_project)
        wrap_seed = gobot.create_node("Node3D", "Wrap")
        gobot.save_scene(wrap_seed, "res://wrapper.jscn")
        wrap_root = wrap_ctx.load_scene("res://wrapper.jscn")
        wrap_root.add_scene_instance("res://world.jscn")
        gobot.save_scene(wrap_root, "res://wrapper.jscn")
        wrap_ctx.clear_scene()

        try:
            world_root.add_scene_instance("res://wrapper.jscn")
            raise AssertionError("expected transitive cycle add_scene_instance to fail")
        except RuntimeError:
            pass

        # Mutate robot.jscn: rename Wrist -> NewWrist so both RGBCam and Gripper become MissingParent unresolved attachments!
        robot_src_v2 = gobot.create_node("Node3D", "Robot")
        robot_src_v2.add_child(gobot.create_node("Node3D", "BaseLink"))
        new_wrist_src = gobot.create_node("Node3D", "NewWrist")
        new_wrist_src.add_child(gobot.create_node("Node3D", "RGBCam"))  # triggers NameConflict if reattached without rename
        robot_src_v2.add_child(new_wrist_src)
        gobot.save_scene(robot_src_v2, "res://robot.jscn")

        # Reload world.jscn and inspect unresolved_attachments.
        reloaded_world = p21b_ctx.load_scene("res://world.jscn")
        reloaded_robot = reloaded_world.find("Robot")
        assert reloaded_robot is not None
        attachments = reloaded_robot.unresolved_attachments
        assert len(attachments) == 2
        by_name = {entry["node_name"]: entry for entry in attachments}
        assert set(by_name.keys()) == {"RGBCam", "Gripper"}
        assert by_name["RGBCam"]["reason"] == "missing_parent"
        assert by_name["RGBCam"]["parent_subpath"] == "Wrist"
        assert by_name["Gripper"]["reason"] == "missing_parent"

        # Invalid raw parent_subpath with empty segment MUST raise ValueError BEFORE NodePath construction.
        try:
            reloaded_robot.reattach_unresolved_attachment(by_name["RGBCam"]["id"], "NewWrist//Sub")
            raise AssertionError("expected ValueError on Wrist//Sub empty path segment")
        except ValueError:
            pass

        # NameConflict under NewWrist is rejected without explicit name, succeeds with explicit name="RGBCam2".
        try:
            reloaded_robot.reattach_unresolved_attachment(by_name["RGBCam"]["id"], "NewWrist")
            raise AssertionError("expected RuntimeError on NameConflict without explicit rename")
        except RuntimeError:
            pass

        reattached_cam = reloaded_robot.reattach_unresolved_attachment(
            by_name["RGBCam"]["id"], "NewWrist", name="RGBCam2"
        )
        assert reattached_cam.valid is True
        assert reattached_cam.name == "RGBCam2"
        assert reattached_cam.is_local_child is True
        assert abs(float(reattached_cam.get("fov_y")) - 72.0) < 1e-5
        reattached_cam_id = reattached_cam.id
        assert len(reloaded_robot.unresolved_attachments) == 1

        # Undo reattach tombstones handle and restores unresolved attachment; Redo restores exact same ObjectID!
        assert p21b_ctx.undo() is True
        assert reattached_cam.valid is False
        assert len(reloaded_robot.unresolved_attachments) == 2
        assert p21b_ctx.redo() is True
        assert reattached_cam.valid is True
        assert reattached_cam.id == reattached_cam_id
        assert len(reloaded_robot.unresolved_attachments) == 1

        # Reattach local nested Gripper and verify its preserved override survived!
        reattached_gripper = reloaded_robot.reattach_unresolved_attachment(
            by_name["Gripper"]["id"], "NewWrist"
        )
        assert reattached_gripper.is_local_child is True
        assert reattached_gripper.is_scene_instance is True
        assert abs(float(reattached_gripper.find("Finger").get("drive_stiffness")) - 160.0) < 1e-5
        assert len(reloaded_robot.unresolved_attachments) == 0

        # Undo Gripper reattach -> delete_unresolved_attachment -> Undo restores it.
        assert p21b_ctx.undo() is True
        assert len(reloaded_robot.unresolved_attachments) == 1
        reloaded_robot.delete_unresolved_attachment(by_name["Gripper"]["id"])
        assert len(reloaded_robot.unresolved_attachments) == 0
        assert p21b_ctx.undo() is True
        assert len(reloaded_robot.unresolved_attachments) == 1

        p21b_ctx.clear_scene()

        # P2.1b-4 review regressions:
        # 1) Two contexts opening A & B and mutually mounting each other: saving B succeeds,
        #    saving A MUST reject via on-disk cycle scan and preserve A's bytes intact.
        import json as _json

        a_path = "res://p21b4_a.jscn"
        b_path = "res://p21b4_b.jscn"
        c_path = "res://p21b4_c.jscn"
        for root_name, path in (("SceneA", a_path), ("SceneB", b_path), ("SceneC", c_path)):
            n = gobot.create_node("Node3D", root_name)
            if path == b_path:
                n.add_child(gobot.create_node("Node3D", "Wrist"))
            gobot.save_scene(n, path)

        left_ctx = gobot.app.create_context()
        right_ctx = gobot.app.create_context()
        left_ctx.set_project_path(p21b_project)
        right_ctx.set_project_path(p21b_project)
        left_a = left_ctx.load_scene(a_path)
        right_b = right_ctx.load_scene(b_path)
        left_a.add_scene_instance(b_path)
        right_b.add_scene_instance(a_path)
        gobot.save_scene(right_b, b_path)

        a_disk = Path(p21b_project) / "p21b4_a.jscn"
        original_a_bytes = a_disk.read_bytes()
        try:
            gobot.save_scene(left_a, a_path)
            raise AssertionError("expected two-context mutual cycle save to fail")
        except RuntimeError:
            pass
        assert a_disk.read_bytes() == original_a_bytes
        left_ctx.load_scene(a_path)
        right_ctx.load_scene(b_path)
        left_ctx.clear_scene()
        right_ctx.clear_scene()

        # 2) Standalone gobot.load_scene(A) rejects self-mount AND reports accurate ownership
        #    even when the active app context has a different scene C loaded.
        active_ctx = gobot.app.context()
        active_ctx.set_project_path(p21b_project)
        # Re-seed clean B (without A) and A mounting B + local Cam.
        clean_b = gobot.create_node("Node3D", "SceneB")
        clean_b.add_child(gobot.create_node("Node3D", "Wrist"))
        gobot.save_scene(clean_b, b_path)
        seeded_a = left_ctx.load_scene(a_path)
        mounted_b = seeded_a.add_scene_instance(b_path)
        mounted_b.find("Wrist").add_child(gobot.create_node("Camera3D", "Cam"))
        gobot.save_scene(seeded_a, a_path)
        left_ctx.clear_scene()

        active_ctx.load_scene(c_path)
        standalone_a = gobot.load_scene(a_path)
        standalone_wrist = standalone_a.root.find("SceneB/Wrist")
        assert standalone_wrist is not None
        assert standalone_wrist.is_inherited is True
        standalone_cam = standalone_wrist.find("Cam")
        assert standalone_cam is not None
        assert standalone_cam.is_local_child is True

        before_children = standalone_a.root.child_count
        try:
            standalone_a.root.add_scene_instance(a_path)
            raise AssertionError("expected standalone gobot.load_scene self-mount to fail")
        except RuntimeError:
            pass
        assert standalone_a.root.child_count == before_children
        try:
            standalone_wrist.add_scene_instance(a_path)
            raise AssertionError("expected standalone descendant self-mount to fail")
        except RuntimeError:
            pass
        active_ctx.clear_scene()

        # 3) Legacy non-v1 documents and v1 documents with non-string 'name' on an instance child
        #    must fail load cleanly.
        bad_v4_disk = Path(p21b_project) / "p21b4_bad_v4.jscn"
        bad_doc = _json.loads(a_disk.read_text(encoding="utf-8"))
        bad_doc["__VERSION__"] = 4
        bad_v4_disk.write_text(_json.dumps(bad_doc), encoding="utf-8")
        try:
            left_ctx.load_scene("res://p21b4_bad_v4.jscn")
            raise AssertionError("expected legacy v4 document to fail load")
        except RuntimeError:
            pass
        bad_name_disk = Path(p21b_project) / "p21b4_bad_v1_name.jscn"
        bad_name_doc = _json.loads(a_disk.read_text(encoding="utf-8"))
        bad_name_doc["__NODES__"][-1]["name"] = {"invalid": 1}
        bad_name_disk.write_text(_json.dumps(bad_name_doc), encoding="utf-8")
        try:
            left_ctx.load_scene("res://p21b4_bad_v1_name.jscn")
            raise AssertionError("expected malformed v1 non-string name to fail load")
        except RuntimeError:
            pass
        left_ctx.clear_scene()

        # 4) P2.1b-5: Plain relative host paths and backslash external resource paths must not
        #    bypass direct self-mount or save-time cycle guards.
        sub_a_path = "res://sub/p21b5_a.jscn"
        deep_a_path = "res://deep/nested/p21b5_a2.jscn"
        sub_b_path = "res://p21b5_b.jscn"
        gobot.save_scene(gobot.create_node("Node3D", "SubA"), sub_a_path)
        gobot.save_scene(gobot.create_node("Node3D", "DeepA"), deep_a_path)
        gobot.save_scene(gobot.create_node("Node3D", "SubB"), sub_b_path)

        for rel_host in ("sub/p21b5_a.jscn", "./sub/p21b5_a.jscn", r"sub\p21b5_a.jscn"):
            standalone_rel = gobot.load_scene(rel_host)
            before_count = standalone_rel.root.child_count
            for candidate in (sub_a_path, "./sub/p21b5_a.jscn", r"sub\p21b5_a.jscn"):
                try:
                    standalone_rel.root.add_scene_instance(candidate)
                    raise AssertionError(f"expected self-mount rejection for {rel_host} <- {candidate}")
                except RuntimeError:
                    pass
                assert standalone_rel.root.child_count == before_count

            ctx_rel_root = left_ctx.load_scene(rel_host)
            before_ctx_count = ctx_rel_root.child_count
            try:
                ctx_rel_root.add_scene_instance(sub_a_path)
                raise AssertionError(f"expected context self-mount rejection for {rel_host}")
            except RuntimeError:
                pass
            assert ctx_rel_root.child_count == before_ctx_count
            left_ctx.clear_scene()

        # Pinning standalone source path at load time keeps self-mount guarded even after
        # switching the active project path.
        pinned_rel = gobot.load_scene("sub/p21b5_a.jscn")
        sub_a_disk = Path(p21b_project) / "sub" / "p21b5_a.jscn"
        with TemporaryDirectory() as other_project:
            gobot.set_project_path(other_project)
            try:
                pinned_rel.root.add_scene_instance(str(sub_a_disk))
                raise AssertionError("expected pinned standalone self-mount rejection across project switch")
            except RuntimeError:
                pass
        gobot.set_project_path(p21b_project)

        def _rewrite_b_ext_ref(target_res_path, raw_ext_path):
            gobot.save_scene(gobot.create_node("Node3D", "SubB"), sub_b_path)
            b_root = left_ctx.load_scene(sub_b_path)
            b_root.add_scene_instance(target_res_path)
            gobot.save_scene(b_root, sub_b_path)
            left_ctx.clear_scene()
            b_file = Path(p21b_project) / "p21b5_b.jscn"
            b_doc = _json.loads(b_file.read_text(encoding="utf-8"))
            assert len(b_doc["__EXT_RESOURCES__"]) == 1
            b_doc["__EXT_RESOURCES__"][0]["__PATH__"] = raw_ext_path
            b_file.write_text(_json.dumps(b_doc), encoding="utf-8")
            reloaded_b = left_ctx.load_scene(sub_b_path)
            assert reloaded_b.child_count == 1
            left_ctx.clear_scene()

        for target_res, target_rel_disk, raw_bs_path in (
            (sub_a_path, Path("sub") / "p21b5_a.jscn", r"sub\p21b5_a.jscn"),
            (deep_a_path, Path("deep") / "nested" / "p21b5_a2.jscn", r"deep\nested\p21b5_a2.jscn"),
        ):
            _rewrite_b_ext_ref(target_res, raw_bs_path)
            host_a = left_ctx.load_scene(target_res)
            try:
                host_a.add_scene_instance(sub_b_path)
                raise AssertionError(f"expected mount cycle rejection for backslash ref {raw_bs_path}")
            except RuntimeError:
                pass
            left_ctx.clear_scene()

            new_a_root = gobot.create_node("Node3D", "NewA")
            new_a_root.add_scene_instance(sub_b_path)
            target_disk = Path(p21b_project) / target_rel_disk
            before_bytes = target_disk.read_bytes()
            try:
                gobot.save_scene(new_a_root, target_res)
                raise AssertionError(f"expected save cycle rejection for backslash ref {raw_bs_path}")
            except RuntimeError:
                pass
            assert target_disk.read_bytes() == before_bytes
            left_ctx.load_scene(target_res)
            left_ctx.load_scene(sub_b_path)
            left_ctx.clear_scene()

        # 5) P2.1b-6: EngineContext pins scene source path identity on load so switching projects
        #    preserves user-visible scene_path while keeping cross-project cycle detection accurate
        #    (even when a same-named res:// scene from the previous project stays live in ResourceCache).
        with TemporaryDirectory() as proj_a, TemporaryDirectory() as proj_b:
            for project_dir, root_name in ((proj_a, "ProjA"), (proj_b, "ProjB")):
                gobot.set_project_path(project_dir)
                scene_root = gobot.create_node("Node3D", root_name)
                scene_root.add_child(gobot.create_node("Node3D", "MountPoint"))
                gobot.save_scene(scene_root, "res://sub/A.jscn")

            disk_a = str(Path(proj_a) / "sub" / "A.jscn")
            disk_b = str(Path(proj_b) / "sub" / "A.jscn")

            # Uncached path: load A in proj_a, switch context to proj_b.
            switch_ctx = gobot.app.create_context()
            switch_ctx.set_project_path(proj_a)
            root_a = switch_ctx.load_scene("sub/A.jscn")
            assert switch_ctx.scene_path == "res://sub/A.jscn"
            switch_ctx.set_project_path(proj_b)
            assert switch_ctx.scene_path == "res://sub/A.jscn"

            before_children = root_a.child_count
            try:
                root_a.add_scene_instance(disk_a)
                raise AssertionError("expected self-mount rejection for original project scene after project switch")
            except RuntimeError:
                pass
            assert root_a.child_count == before_children

            mount_point = root_a.find("MountPoint")
            assert mount_point is not None
            try:
                mount_point.add_scene_instance(disk_a)
                raise AssertionError("expected descendant self-mount rejection after project switch")
            except RuntimeError:
                pass
            assert mount_point.child_count == 0

            mounted_b_abs = root_a.add_scene_instance(disk_b)
            assert mounted_b_abs.name == "ProjB"
            mounted_b_res = root_a.add_scene_instance("res://sub/A.jscn")
            assert mounted_b_res.is_scene_instance
            mounted_b_rel = root_a.add_scene_instance("sub/A.jscn")
            assert mounted_b_rel.is_scene_instance
            assert root_a.child_count == before_children + 3

            # Cached cross-project PackedScene: keep proj_a's res://sub/A.jscn live in ResourceCache.
            gobot.set_project_path(proj_a)
            cache_holder = gobot.create_node("Node3D", "CacheHolder")
            cache_holder.add_scene_instance("res://sub/A.jscn")

            # Under proj_b, proj_a's open scene must still reject disk_a even when ResourceCache returns
            # the cached PackedScene whose GetPath() is "res://sub/A.jscn".
            try:
                root_a.add_scene_instance(disk_a)
                raise AssertionError("expected cached self-mount rejection across project switch")
            except RuntimeError:
                pass

            # Reloading sub/A.jscn under proj_b pins identity to proj_b: reject proj_b, allow cached proj_a.
            root_b = switch_ctx.load_scene("sub/A.jscn")
            assert switch_ctx.scene_path == "res://sub/A.jscn"
            for self_b_candidate in (disk_b, "res://sub/A.jscn", "sub/A.jscn"):
                try:
                    root_b.add_scene_instance(self_b_candidate)
                    raise AssertionError(f"expected proj_b self-mount rejection for {self_b_candidate}")
                except RuntimeError:
                    pass
            mounted_cached_a = root_b.add_scene_instance(disk_a)
            assert mounted_cached_a.name == "ProjA"
            switch_ctx.clear_scene()
            assert switch_ctx.scene_path == ""
        gobot.set_project_path(p21b_project)

        # 6) P2.2: Non-destructive save_scene(..., flatten=True), >1 MiB ArrayMesh no-sidecar guarantee,
        #    and undoable edit-mode Node.flatten_scene_instance() preserving local nested instances.
        with TemporaryDirectory() as p22_project:
            gobot.set_project_path(p22_project)
            p22_ctx = gobot.app.create_context()
            p22_ctx.set_project_path(p22_project)

            # Build Hand -> Finger, Robot -> Wrist -> Hand[inst], Gripper -> JawCam.
            hand_root = gobot.create_node("Node3D", "Hand")
            hand_finger = gobot.create_node("Camera3D", "FingerCam")
            hand_finger.set("fov_y", 52.0)
            hand_root.add_child(hand_finger)
            gobot.save_scene(hand_root, "res://p22_hand.jscn")

            robot_root = gobot.create_node("Node3D", "Robot")
            wrist_node = gobot.create_node("Node3D", "Wrist")
            old_mount = gobot.create_node("Node3D", "OldMount")
            wrist_node.add_child(old_mount)
            wrist_node.add_scene_instance("res://p22_hand.jscn")
            robot_root.add_child(wrist_node)
            gobot.save_scene(robot_root, "res://p22_robot.jscn")

            gripper_root = gobot.create_node("Node3D", "Gripper")
            jaw_cam = gobot.create_node("Camera3D", "JawCam")
            jaw_cam.set("fov_y", 45.0)
            gripper_root.add_child(jaw_cam)
            gobot.save_scene(gripper_root, "res://p22_gripper.jscn")

            # Compose World -> Robot[inst] with override + local RGBCam + local Gripper[inst] + stale mount child.
            world_root = gobot.create_node("Node3D", "World")
            inst_robot = world_root.add_scene_instance("res://p22_robot.jscn")
            inst_wrist = inst_robot.find("Wrist")
            inst_old_mount = inst_robot.find("Wrist/OldMount")
            inst_finger = inst_robot.find("Wrist/Hand/FingerCam")
            assert inst_wrist is not None and inst_old_mount is not None and inst_finger is not None
            inst_finger.set("fov_y", 68.0)

            local_cam = gobot.create_node("Camera3D", "RGBCam")
            local_cam.set("fov_y", 63.0)
            inst_wrist.add_child(local_cam)

            local_gripper = inst_wrist.add_scene_instance("res://p22_gripper.jscn")
            local_jaw = local_gripper.find("JawCam")
            assert local_jaw is not None
            local_jaw.set("fov_y", 74.0)

            inst_old_mount.add_child(gobot.create_node("Node3D", "LostAttachment"))
            gobot.save_scene(world_root, "res://p22_world.jscn")

            # Remove OldMount from source Robot so reload creates 1 unresolved local attachment.
            robot_v2 = gobot.create_node("Node3D", "Robot")
            wrist_v2 = gobot.create_node("Node3D", "Wrist")
            wrist_v2.add_scene_instance("res://p22_hand.jscn")
            robot_v2.add_child(wrist_v2)
            gobot.save_scene(robot_v2, "res://p22_robot.jscn")

            loaded_world = p22_ctx.load_scene("res://p22_world.jscn")
            loaded_robot = loaded_world.find("Robot")
            loaded_hand = loaded_world.find("Robot/Wrist/Hand")
            loaded_finger = loaded_world.find("Robot/Wrist/Hand/FingerCam")
            loaded_rgb = loaded_world.find("Robot/Wrist/RGBCam")
            loaded_gripper = loaded_world.find("Robot/Wrist/Gripper")
            loaded_jaw = loaded_world.find("Robot/Wrist/Gripper/JawCam")
            assert all(
                n is not None
                for n in (loaded_robot, loaded_hand, loaded_finger, loaded_rgb, loaded_gripper, loaded_jaw)
            )
            assert len(loaded_robot.unresolved_attachments) == 1

            # 6a. Non-destructive save_scene(..., flatten=True): zero instances, original scene untouched.
            snapshot_path = "res://p22_snapshot.jscn"
            gobot.save_scene(loaded_world, snapshot_path, flatten=True)
            assert loaded_robot.is_scene_instance
            assert loaded_gripper.is_scene_instance
            assert len(loaded_robot.unresolved_attachments) == 1

            snapshot_doc = json.loads((Path(p22_project) / "p22_snapshot.jscn").read_text(encoding="utf-8"))
            assert snapshot_doc["__VERSION__"] == gobot.SCENE_DOCUMENT_VERSION
            assert all(ext["__TYPE__"] != "PackedScene" for ext in snapshot_doc["__EXT_RESOURCES__"])
            for node_doc in snapshot_doc["__NODES__"]:
                assert "instance" not in node_doc
                assert "parent_subpath" not in node_doc
                assert "overrides" not in node_doc

            # Mutate source Hand and Gripper on disk, then verify snapshot reload is completely independent.
            hand_mut = gobot.create_node("Node3D", "Hand")
            hand_finger_mut = gobot.create_node("Camera3D", "FingerCam")
            hand_finger_mut.set("fov_y", 19.0)
            hand_mut.add_child(hand_finger_mut)
            gobot.save_scene(hand_mut, "res://p22_hand.jscn")

            gripper_mut = gobot.create_node("Node3D", "Gripper")
            jaw_mut = gobot.create_node("Camera3D", "JawCam")
            jaw_mut.set("fov_y", 17.0)
            gripper_mut.add_child(jaw_mut)
            gobot.save_scene(gripper_mut, "res://p22_gripper.jscn")

            snap_scene = gobot.load_scene(snapshot_path)
            snap_robot = snap_scene.root.find("Robot")
            snap_finger = snap_scene.root.find("Robot/Wrist/Hand/FingerCam")
            snap_rgb = snap_scene.root.find("Robot/Wrist/RGBCam")
            snap_jaw = snap_scene.root.find("Robot/Wrist/Gripper/JawCam")
            assert snap_robot is not None and not snap_robot.is_scene_instance
            assert snap_finger is not None and abs(snap_finger.get("fov_y") - 68.0) < 1e-4
            assert snap_rgb is not None and abs(snap_rgb.get("fov_y") - 63.0) < 1e-4
            assert snap_jaw is not None and abs(snap_jaw.get("fov_y") - 74.0) < 1e-4

            # 6b. Large (>1 MiB) built-in ArrayMesh: flatten=True MUST skip ExternalizeLargeSceneMeshes
            #     (no .meshes sidecar created; mesh stays embedded in __SUB_RESOURCES__).
            big_mesh_doc = {
                "__VERSION__": gobot.SCENE_DOCUMENT_VERSION,
                "__META_TYPE__": "SCENE",
                "__TYPE__": "PackedScene",
                "__EXT_RESOURCES__": [],
                "__SUB_RESOURCES__": [
                    {
                        "__TYPE__": "ArrayMesh",
                        "__ID__": "ArrayMesh_big01",
                        "surfaces": [
                            {
                                "vertices": [
                                    {"matrix_data": {"rows": 3, "cols": 1, "storage": [0.0, 0.0, 0.0]}},
                                    {"matrix_data": {"rows": 3, "cols": 1, "storage": [1.0, 0.0, 0.0]}},
                                    {"matrix_data": {"rows": 3, "cols": 1, "storage": [0.0, 1.0, 0.0]}},
                                ],
                                "indices": [0, 1, 2] * 90000,
                                "normals": [],
                                "tangents": [],
                                "uv0": [],
                                "colors": [],
                                "material": None,
                            }
                        ],
                        "material": None,
                    }
                ],
                "__NODES__": [
                    {
                        "type": "MeshInstance3D",
                        "name": "BigMesh",
                        "parent": -1,
                        "properties": {
                            "mesh": "SubResource(ArrayMesh_big01)",
                        },
                    }
                ],
            }
            (Path(p22_project) / "p22_big_mesh_asset.jscn").write_text(
                json.dumps(big_mesh_doc), encoding="utf-8"
            )
            big_world = gobot.create_node("Node3D", "BigWorld")
            big_world.add_scene_instance("res://p22_big_mesh_asset.jscn")
            gobot.save_scene(big_world, "res://p22_big_snapshot.jscn", flatten=True)
            assert not (Path(p22_project) / "p22_big_snapshot.meshes").exists()
            big_snap_doc = json.loads((Path(p22_project) / "p22_big_snapshot.jscn").read_text(encoding="utf-8"))
            assert any(sub["__TYPE__"] == "ArrayMesh" for sub in big_snap_doc.get("__SUB_RESOURCES__", []))
            assert all(not ext["__PATH__"].endswith(".ply") for ext in big_snap_doc["__EXT_RESOURCES__"])
            reloaded_big = gobot.load_scene("res://p22_big_snapshot.jscn")
            assert reloaded_big.root.find("BigMesh") is not None
            # Sanity check: the same >1 MiB built-in mesh crosses ExternalizeLargeSceneMeshes under flatten=False.
            gobot.save_scene(reloaded_big.root, "res://p22_big_nonflatten.jscn", flatten=False)
            assert (Path(p22_project) / "p22_big_nonflatten.meshes" / "mesh_0000.ply").is_file()

            # 6c. In-place Node.flatten_scene_instance() + undo/redo + local nested instance preservation.
            robot_id = loaded_robot.id
            hand_id = loaded_hand.id
            finger_id = loaded_finger.id
            gripper_id = loaded_gripper.id

            # Inherited nested instance and local non-instance reject flatten_scene_instance().
            for invalid_target in (loaded_hand, loaded_rgb, loaded_world):
                try:
                    invalid_target.flatten_scene_instance()
                    raise AssertionError(f"expected flatten_scene_instance failure on {invalid_target.name}")
                except RuntimeError:
                    pass

            # Pre-flatten override -> Flatten -> post-flatten rename/edit -> Undo all -> Redo.
            loaded_finger.set("fov_y", 81.0)
            loaded_robot.flatten_scene_instance()
            assert loaded_robot.id == robot_id
            assert loaded_hand.id == hand_id
            assert loaded_finger.id == finger_id
            assert loaded_gripper.id == gripper_id
            assert not loaded_robot.is_scene_instance
            assert not loaded_hand.is_scene_instance
            assert not loaded_hand.is_inherited
            assert not loaded_finger.is_inherited
            assert len(loaded_robot.unresolved_attachments) == 0
            # Local nested Gripper remains an independent scene instance!
            assert loaded_gripper.is_scene_instance
            assert not loaded_gripper.is_inherited
            assert loaded_jaw.is_inherited

            loaded_hand.name = "HandFlattened"
            assert loaded_hand.name == "HandFlattened"

            assert p22_ctx.undo()  # undo rename
            assert loaded_hand.name == "Hand"
            assert p22_ctx.undo()  # undo flatten
            assert loaded_robot.is_scene_instance
            assert loaded_hand.is_inherited
            assert loaded_finger.is_inherited
            assert len(loaded_robot.unresolved_attachments) == 1
            assert abs(loaded_finger.get("fov_y") - 81.0) < 1e-4
            assert p22_ctx.undo()  # undo pre-flatten override 81 -> 68
            assert abs(loaded_finger.get("fov_y") - 68.0) < 1e-4

            assert p22_ctx.redo()  # redo 81
            assert p22_ctx.redo()  # redo flatten
            assert not loaded_robot.is_scene_instance
            assert loaded_gripper.is_scene_instance

            # Independently flatten the local nested Gripper instance.
            loaded_gripper.flatten_scene_instance()
            assert not loaded_gripper.is_scene_instance
            assert not loaded_jaw.is_inherited

            # 6d. P2.2-4 review regressions:
            # - Flattening a standalone gobot.load_scene() must NOT dirty or pollute the active EngineContext undo stack.
            # - Uppercase .JSCN snapshot export must write __META_TYPE__ == "SCENE" and reload cleanly.
            import gc as _gc

            default_ctx = gobot.app.context()
            default_ctx.set_project_path(p22_project)
            active_world = default_ctx.load_scene("res://p22_world.jscn")
            active_world.name = "ActiveEditedWorld"
            default_ctx.mark_scene_clean()
            assert not default_ctx.scene_dirty
            assert default_ctx.undo_name == "Rename Node"

            p22_ctx.load_scene("res://p22_world.jscn")
            p22_ctx.mark_scene_clean()

            standalone_world = gobot.load_scene("res://p22_world.jscn")
            standalone_robot = standalone_world.root.find("Robot")
            assert standalone_robot is not None and standalone_robot.is_scene_instance
            standalone_robot.flatten_scene_instance()
            assert not standalone_robot.is_scene_instance
            assert not default_ctx.scene_dirty
            assert default_ctx.undo_name == "Rename Node"
            assert not p22_ctx.scene_dirty

            del standalone_robot
            del standalone_world
            _gc.collect()
            assert default_ctx.undo() is True
            assert active_world.name == "World"

            upper_snapshot = "res://p22_4_UPPER.JSCN"
            gobot.save_scene(active_world, upper_snapshot, flatten=True)
            upper_doc = json.loads((Path(p22_project) / "p22_4_UPPER.JSCN").read_text(encoding="utf-8"))
            assert upper_doc["__META_TYPE__"] == "SCENE"
            assert len(upper_doc.get("__NODES__", [])) >= 6
            reloaded_upper = gobot.load_scene(upper_snapshot)
            assert reloaded_upper.root.name == "World"
            assert reloaded_upper.root.find("Robot/Wrist/Hand/FingerCam") is not None

            # 6d. S4.7a.2: save_scene(..., flatten=True) rejects duplicate flattened stable_ids
            #     before touching disk, reports conflicting ID + both node paths, preserves existing bytes,
            #     and succeeds once unique per-instance stable_id overrides are applied.
            mod_root = gobot.create_node("Node3D", "SharedMod")
            mod_pad = gobot.create_node("Node3D", "Pad")
            mod_pad.set("stable_id", "shared_pad")
            mod_root.add_child(mod_pad)
            mod_path = "res://s47a2_py_shared_mod.jscn"
            gobot.save_scene(mod_root, mod_path)

            conflict_world = gobot.create_node("Node3D", "ConflictWorld")
            left_inst = conflict_world.add_scene_instance(mod_path)
            left_inst.name = "LeftInst"
            left_inst.set("stable_id", "left_inst")
            right_inst = conflict_world.add_scene_instance(mod_path)
            right_inst.name = "RightInst"
            right_inst.set("stable_id", "right_inst")

            conflict_snap_res = "res://s47a2_py_conflict_snap.jscn"
            conflict_snap_disk = Path(p22_project) / "s47a2_py_conflict_snap.jscn"
            sentinel_bytes = b"PYTHON_FLATTEN_SENTINEL_V1\n"
            conflict_snap_disk.write_bytes(sentinel_bytes)

            try:
                gobot.save_scene(conflict_world, conflict_snap_res, flatten=True)
                raise AssertionError("expected flatten=True to reject duplicate flattened stable_id")
            except RuntimeError as exc:
                msg = str(exc)
                assert "shared_pad" in msg, msg
                assert "/ConflictWorld/LeftInst/Pad" in msg, msg
                assert "/ConflictWorld/RightInst/Pad" in msg, msg
            assert conflict_snap_disk.read_bytes() == sentinel_bytes
            assert conflict_world.find("LeftInst/Pad").get("stable_id") == "shared_pad"
            assert conflict_world.find("RightInst/Pad").get("stable_id") == "shared_pad"

            conflict_world.find("LeftInst/Pad").set("stable_id", "left_pad")
            conflict_world.find("RightInst/Pad").set("stable_id", "right_pad")
            gobot.save_scene(conflict_world, conflict_snap_res, flatten=True)
            assert conflict_snap_disk.read_bytes() != sentinel_bytes
            reloaded_valid = gobot.load_scene(conflict_snap_res)
            assert reloaded_valid.root.find("LeftInst/Pad").get("stable_id") == "left_pad"
            assert reloaded_valid.root.find("RightInst/Pad").get("stable_id") == "right_pad"

            default_ctx.clear_scene()
            p22_ctx.clear_scene()

        # 7. P2.3-4: edit-mode guided override & attachment repair APIs:
        #    inspect_override_repair(), apply_safe_override_repairs(),
        #    rebind_property_override(), delete_property_override(),
        #    Undo/Redo, tombstoned-handle ReferenceError, and standalone scene isolation.
        with TemporaryDirectory() as p23_project:
            gobot.set_project_path(p23_project)
            p23_ctx = gobot.app.create_context()
            p23_ctx.set_project_path(p23_project)

            # Build Robot v1 (Arm/Wrist, Arm/Elbow, LeftArm/Gripper).
            robot_v1 = gobot.create_node("Robot3D", "Robot")
            arm_v1 = gobot.create_node("Link3D", "Arm")
            wrist_v1 = gobot.create_node("Joint3D", "Wrist")
            wrist_v1.set("joint_type", gobot.JointType.Revolute)
            wrist_v1.set("lower_limit", -1.0)
            wrist_v1.set("upper_limit", 1.0)
            wrist_v1.set("drive_stiffness", 10.0)
            elbow_v1 = gobot.create_node("Joint3D", "Elbow")
            elbow_v1.set("joint_type", gobot.JointType.Revolute)
            elbow_v1.set("lower_limit", -1.0)
            elbow_v1.set("upper_limit", 1.0)
            elbow_v1.set("joint_position", 0.0)
            arm_v1.add_child(wrist_v1)
            arm_v1.add_child(elbow_v1)
            robot_v1.add_child(arm_v1)
            left_arm_v1 = gobot.create_node("Link3D", "LeftArm")
            gripper_v1 = gobot.create_node("Node3D", "Gripper")
            gripper_v1.set("position", (0.0, 0.0, 0.0))
            left_arm_v1.add_child(gripper_v1)
            robot_v1.add_child(left_arm_v1)
            gobot.save_scene(robot_v1, "res://p23_robot.jscn")

            # Build World referencing p23_robot.jscn with 3 overrides + 1 local attachment.
            world_v1 = gobot.create_node("Node3D", "World")
            inst_v1 = world_v1.add_scene_instance("res://p23_robot.jscn")
            inst_v1.find("Arm/Wrist").set("drive_stiffness", 80.0)
            inst_v1.find("Arm/Elbow").set("joint_position", 0.75)
            inst_v1.find("LeftArm/Gripper").set("position", (1.0, 2.0, 3.0))
            cam_local = gobot.create_node("Camera3D", "WristCam")
            cam_local.set("fov_y", 75.0)
            inst_v1.find("Arm/Wrist").add_child(cam_local)
            gobot.save_scene(world_v1, "res://p23_world.jscn")

            # Patch serialized Elbow override value to 2.5 so Robot v2 (upper_limit=1.0) hits ValueWouldChange.
            world_file = Path(p23_project) / "p23_world.jscn"
            world_doc = json.loads(world_file.read_text(encoding="utf-8"))
            patched_elbow = False
            for nd in world_doc.get("__NODES__", []):
                ov_map = nd.get("overrides")
                if isinstance(ov_map, dict) and "Arm/Elbow" in ov_map and "joint_position" in ov_map["Arm/Elbow"]:
                    ov_map["Arm/Elbow"]["joint_position"] = 2.5
                    patched_elbow = True
            assert patched_elbow
            world_file.write_text(json.dumps(world_doc, indent=2), encoding="utf-8")

            # Overwrite p23_robot.jscn with Robot v2:
            # - Arm/Mid/Wrist (ancestor-preserving High match for Arm/Wrist override & WristCam attachment)
            # - Arm/Mid/Elbow (ancestor-preserving path, but 2.5 -> 1.0 ValueWouldChange)
            # - RightArm/Gripper (UniqueLeafName Medium match for LeftArm/Gripper)
            robot_v2 = gobot.create_node("Robot3D", "Robot")
            arm_v2 = gobot.create_node("Link3D", "Arm")
            mid_v2 = gobot.create_node("Link3D", "Mid")
            wrist_v2 = gobot.create_node("Joint3D", "Wrist")
            wrist_v2.set("joint_type", gobot.JointType.Revolute)
            wrist_v2.set("lower_limit", -1.0)
            wrist_v2.set("upper_limit", 1.0)
            wrist_v2.set("drive_stiffness", 10.0)
            elbow_v2 = gobot.create_node("Joint3D", "Elbow")
            elbow_v2.set("joint_type", gobot.JointType.Revolute)
            elbow_v2.set("lower_limit", -1.0)
            elbow_v2.set("upper_limit", 1.0)
            elbow_v2.set("joint_position", 0.0)
            mid_v2.add_child(wrist_v2)
            mid_v2.add_child(elbow_v2)
            arm_v2.add_child(mid_v2)
            robot_v2.add_child(arm_v2)
            right_arm_v2 = gobot.create_node("Link3D", "RightArm")
            gripper_v2 = gobot.create_node("Node3D", "Gripper")
            gripper_v2.set("position", (0.0, 0.0, 0.0))
            right_arm_v2.add_child(gripper_v2)
            robot_v2.add_child(right_arm_v2)
            gobot.save_scene(robot_v2, "res://p23_robot.jscn")

            # Load p23_world.jscn into p23_ctx and inspect repair plan.
            p23_world_root = p23_ctx.load_scene("res://p23_world.jscn")
            p23_robot = p23_world_root.find("Robot")
            assert p23_robot is not None and p23_robot.is_scene_instance
            p23_ctx.mark_scene_clean()

            # Non-owning nodes report valid=False on inspect and reject mutating repair APIs.
            inherited_wrist = p23_robot.find("Arm/Mid/Wrist")
            assert inherited_wrist is not None and inherited_wrist.is_inherited
            non_owning_report = inherited_wrist.inspect_override_repair()
            assert non_owning_report["valid"] is False
            assert non_owning_report["safe_count"] == 0
            assert non_owning_report["manual_count"] == 0
            for bad_target in (p23_world_root, inherited_wrist):
                for bad_call in (
                    lambda t=bad_target: t.apply_safe_override_repairs(),
                    lambda t=bad_target: t.rebind_property_override("Arm/Wrist", "drive_stiffness", "Arm/Mid/Wrist"),
                    lambda t=bad_target: t.delete_property_override("Arm/Wrist", "drive_stiffness"),
                ):
                    try:
                        bad_call()
                        raise AssertionError(f"expected RuntimeError on non-owning node {bad_target.name}")
                    except RuntimeError:
                        pass

            # Verify structured inspect_override_repair() output.
            report = p23_robot.inspect_override_repair()
            assert report["valid"] is True
            assert report["safe_count"] == 2
            assert report["manual_count"] == 2
            assert len(report["safe_overrides"]) == 1
            assert report["safe_overrides"][0]["old_target"] == "Arm/Wrist"
            assert report["safe_overrides"][0]["new_target"] == "Arm/Mid/Wrist"
            assert report["safe_overrides"][0]["confidence"] == "high"
            assert report["safe_overrides"][0]["match_reason"] == "unique_ancestor_preserving_path"
            assert report["safe_overrides"][0]["value_would_change"] is False
            assert len(report["safe_attachments"]) == 1
            assert report["safe_attachments"][0]["old_parent_subpath"] == "Arm/Wrist"
            assert report["safe_attachments"][0]["new_parent_subpath"] == "Arm/Mid/Wrist"
            assert report["safe_attachments"][0]["effective_node_name"] == "WristCam"
            assert report["safe_attachments"][0]["confidence"] == "high"

            manual_by_target = {item["old_target"]: item for item in report["manual_overrides"]}
            assert manual_by_target["Arm/Elbow"]["block_reason"] == "value_would_change"
            assert manual_by_target["Arm/Elbow"]["unresolved_cause"] == "missing_target"
            assert manual_by_target["Arm/Elbow"]["suggested_candidate"]["value_would_change"] is True
            assert abs(float(manual_by_target["Arm/Elbow"]["suggested_candidate"]["original_value"]) - 2.5) < 1e-6
            assert abs(float(manual_by_target["Arm/Elbow"]["suggested_candidate"]["expected_effective_value"]) - 1.0) < 1e-6
            assert manual_by_target["LeftArm/Gripper"]["block_reason"] == "below_high_confidence"
            assert manual_by_target["LeftArm/Gripper"]["suggested_candidate"]["confidence"] == "medium"
            assert manual_by_target["LeftArm/Gripper"]["suggested_candidate"]["match_reason"] == "unique_leaf_name"

            # Apply safe repairs in a single undoable step (ValueWouldChange and Medium excluded).
            apply_res = p23_robot.apply_safe_override_repairs()
            assert apply_res["status"] == "applied"
            assert apply_res["changed"] is True
            assert apply_res["applied_overrides"] == 1
            assert apply_res["applied_attachments"] == 1
            assert apply_res["remaining_overrides"] == 2
            assert apply_res["remaining_attachments"] == 0
            assert len(apply_res["reattached_node_ids"]) == 1
            assert apply_res["error"] == ""
            assert p23_ctx.scene_dirty is True

            mounted_cam = p23_robot.find("Arm/Mid/Wrist/WristCam")
            assert mounted_cam is not None
            mounted_cam_id = mounted_cam.id
            assert mounted_cam_id == apply_res["reattached_node_ids"][0]
            assert abs(float(inherited_wrist.get("drive_stiffness")) - 80.0) < 1e-6
            assert abs(float(p23_robot.find("Arm/Mid/Elbow").get("joint_position")) - 0.0) < 1e-6

            # Calling apply_safe_override_repairs() when 0 safe items remain is a clean no-op.
            p23_ctx.mark_scene_clean()
            noop_res = p23_robot.apply_safe_override_repairs()
            assert noop_res["status"] == "nothing_to_apply"
            assert noop_res["changed"] is False
            assert noop_res["applied_overrides"] == 0
            assert noop_res["applied_attachments"] == 0
            assert noop_res["remaining_overrides"] == 2
            assert noop_res["remaining_attachments"] == 0
            assert p23_ctx.scene_dirty is False

            # Single Undo reverts both safe override and safe attachment; tombstoned handle raises ReferenceError.
            assert p23_ctx.undo() is True
            assert abs(float(inherited_wrist.get("drive_stiffness")) - 10.0) < 1e-6
            assert p23_robot.find("Arm/Mid/Wrist/WristCam") is None
            assert mounted_cam.valid is False
            try:
                mounted_cam.inspect_override_repair()
                raise AssertionError("expected ReferenceError on tombstoned node handle")
            except ReferenceError:
                pass

            # Single Redo resurrects exact ObjectID and reapplies drive_stiffness=80.
            assert p23_ctx.redo() is True
            redone_cam = p23_robot.find("Arm/Mid/Wrist/WristCam")
            assert redone_cam is not None and redone_cam.id == mounted_cam_id
            assert abs(float(inherited_wrist.get("drive_stiffness")) - 80.0) < 1e-6

            # Validation errors on malformed raw paths / empty properties / missing records.
            for bad_args in (
                ("Arm//Elbow", "joint_position", "Arm/Mid/Elbow", ""),
                ("Arm/Elbow", "", "Arm/Mid/Elbow", ""),
                ("Arm/Elbow", "joint_position", "/Arm/Mid/Elbow", ""),
                ("Arm/Elbow", "joint_position", "Arm/../Elbow", ""),
            ):
                try:
                    p23_robot.rebind_property_override(*bad_args)
                    raise AssertionError(f"expected ValueError for {bad_args}")
                except ValueError:
                    pass
            for bad_del in (("Arm//Elbow", "joint_position"), ("Arm/Elbow", "")):
                try:
                    p23_robot.delete_property_override(*bad_del)
                    raise AssertionError(f"expected ValueError for {bad_del}")
                except ValueError:
                    pass
            try:
                p23_robot.delete_property_override("NoSuch/Node", "position")
                raise AssertionError("expected RuntimeError deleting nonexistent override")
            except RuntimeError:
                pass

            # Manual rebind_property_override + Undo/Redo.
            p23_robot.rebind_property_override("LeftArm/Gripper", "position", "RightArm/Gripper")
            rebound_gripper = p23_robot.find("RightArm/Gripper")
            assert rebound_gripper is not None
            assert tuple(round(v, 5) for v in rebound_gripper.get("position")) == (1.0, 2.0, 3.0)
            assert p23_ctx.undo() is True
            assert tuple(round(v, 5) for v in rebound_gripper.get("position")) == (0.0, 0.0, 0.0)
            assert p23_ctx.redo() is True
            assert tuple(round(v, 5) for v in rebound_gripper.get("position")) == (1.0, 2.0, 3.0)

            # Manual delete_property_override + Undo/Redo.
            p23_robot.delete_property_override("Arm/Elbow", "joint_position")
            assert p23_robot.inspect_override_repair()["manual_count"] == 0
            assert p23_ctx.undo() is True
            assert p23_robot.inspect_override_repair()["manual_count"] == 1
            assert p23_ctx.redo() is True
            assert p23_robot.inspect_override_repair()["manual_count"] == 0

            # Save repaired world and reload cleanly from disk with 0 remaining warnings.
            gobot.save_scene(p23_world_root, "res://p23_world_repaired.jscn")
            reloaded_p23 = gobot.load_scene("res://p23_world_repaired.jscn")
            reloaded_p23_robot = reloaded_p23.root.find("Robot")
            assert reloaded_p23_robot is not None
            reloaded_report = reloaded_p23_robot.inspect_override_repair()
            assert reloaded_report["safe_count"] == 0
            assert reloaded_report["manual_count"] == 0
            assert abs(float(reloaded_p23_robot.find("Arm/Mid/Wrist").get("drive_stiffness")) - 80.0) < 1e-6
            assert reloaded_p23_robot.find("Arm/Mid/Wrist/WristCam") is not None

            # Standalone gobot.load_scene() repair APIs must NOT pollute active EngineContext undo stack.
            import gc as _gc_p23

            default_ctx = gobot.app.context()
            default_ctx.set_project_path(p23_project)
            active_p23 = default_ctx.load_scene("res://p23_world_repaired.jscn")
            active_p23.name = "ActiveP23World"
            default_ctx.mark_scene_clean()
            assert not default_ctx.scene_dirty
            assert default_ctx.undo_name == "Rename Node"

            standalone_p23 = gobot.load_scene("res://p23_world.jscn")
            standalone_p23_robot = standalone_p23.root.find("Robot")
            assert standalone_p23_robot is not None
            sa_res = standalone_p23_robot.apply_safe_override_repairs()
            assert sa_res["status"] == "applied"
            standalone_p23_robot.rebind_property_override("LeftArm/Gripper", "position", "RightArm/Gripper")
            standalone_p23_robot.delete_property_override("Arm/Elbow", "joint_position")
            assert standalone_p23_robot.inspect_override_repair()["manual_count"] == 0
            assert not default_ctx.scene_dirty
            assert default_ctx.undo_name == "Rename Node"

            del standalone_p23_robot
            del standalone_p23
            _gc_p23.collect()
            assert default_ctx.undo() is True
            assert active_p23.name == "World"

            default_ctx.clear_scene()
            p23_ctx.clear_scene()
        gobot.set_project_path(p21b_project)

    # Format v1 consolidation: offline migrator converts legacy v3/v4/v5 documents into valid v1
    # scenes loadable by gobot.load_scene(), while loader strictly rejects non-v1 versions.
    migrator_path = Path(__file__).resolve().parents[2] / "tools" / "migrate_scene_format_to_v1.py"
    if migrator_path.is_file():
        import importlib.util as _importlib_util
        import sys as _sys

        _spec = _importlib_util.spec_from_file_location("_gobot_migrate_v1_smoke", migrator_path)
        assert _spec is not None and _spec.loader is not None
        _migrator = _importlib_util.module_from_spec(_spec)
        _sys.modules[_spec.name] = _migrator
        _spec.loader.exec_module(_migrator)

        with TemporaryDirectory() as mig_project:
            gobot.set_project_path(mig_project)
            mig_dir = Path(mig_project)

            # Base robot asset (saved as canonical v1)
            base_robot = gobot.create_node("Robot3D", "Robot")
            base_wrist = gobot.create_node("Node3D", "Wrist")
            base_robot.add_child(base_wrist)
            gobot.save_scene(base_robot, "res://robot.jscn")

            # Legacy v3 world: instance root properties + non-overridable mesh_material + direct child
            v3_world_path = mig_dir / "legacy_v3_world.jscn"
            v3_doc = {
                "__VERSION__": 3,
                "__META_TYPE__": "SCENE",
                "__TYPE__": "PackedScene",
                "__EXT_RESOURCES__": [
                    {"__ID__": "1_robot", "__TYPE__": "PackedScene", "__PATH__": "res://robot.jscn"}
                ],
                "__SUB_RESOURCES__": [],
                "__NODES__": [
                    {"type": "Node3D", "name": "World", "parent": -1, "properties": {}},
                    {
                        "type": "Robot3D",
                        "name": "RobotInst",
                        "parent": 0,
                        "instance": "ExtResource(1_robot)",
                        "properties": {
                            "name": "IgnoredName",
                            "position": {"matrix_data": {"rows": 3, "cols": 1, "storage": [2.0, 0.0, 0.0]}},
                        },
                    },
                    {"type": "Node3D", "parent": 1, "properties": {"semantic_label": "legacy_unnamed"}},
                ],
            }
            v3_world_path.write_text(json.dumps(v3_doc, indent=2) + "\n", encoding="utf-8")

            # Loader must reject legacy v3 before migration.
            try:
                gobot.load_scene("res://legacy_v3_world.jscn")
                raise AssertionError("expected legacy v3 scene to be rejected by v1 loader")
            except RuntimeError:
                pass

            # --check fails before migration; migrating converts cleanly and makes --check pass.
            assert _migrator.main(["--check", str(v3_world_path)]) == 1
            stats = _migrator.migrate_file(v3_world_path)
            assert stats.migrated is True
            assert stats.instance_roots_converted == 1
            assert stats.instance_properties_moved == 1
            assert stats.instance_properties_skipped == 1
            assert stats.direct_instance_children_migrated == 1
            assert stats.legacy_names_synthesized == 1
            assert _migrator.main(["--check", str(v3_world_path)]) == 0
            # Re-running migration on v1 is a no-op.
            assert _migrator.migrate_file(v3_world_path).migrated is False

            migrated_doc = json.loads(v3_world_path.read_text(encoding="utf-8"))
            assert migrated_doc["__VERSION__"] == gobot.SCENE_DOCUMENT_VERSION
            assert "properties" not in migrated_doc["__NODES__"][1]
            assert "position" in migrated_doc["__NODES__"][1]["overrides"]["."]
            assert "name" not in migrated_doc["__NODES__"][1]["overrides"]["."]

            migrated_scene = gobot.load_scene("res://legacy_v3_world.jscn")
            migrated_robot = migrated_scene.root.find("RobotInst")
            assert migrated_robot is not None
            assert abs(float(migrated_robot.position[0]) - 2.0) < 1e-6
            assert migrated_robot.child_count == 2
            assert migrated_robot.children[1].semantic_label == "legacy_unnamed"

            # Legacy v3 Motion-mode robot missing motion_reference_position.
            v3_motion_path = mig_dir / "legacy_v3_motion.jscn"
            v3_motion_doc = {
                "__VERSION__": 3,
                "__META_TYPE__": "SCENE",
                "__TYPE__": "PackedScene",
                "__EXT_RESOURCES__": [],
                "__SUB_RESOURCES__": [],
                "__NODES__": [
                    {"type": "Robot3D", "name": "Bot", "parent": -1, "properties": {"mode": "Motion"}},
                    {
                        "type": "Joint3D",
                        "name": "Hinge",
                        "parent": 0,
                        "properties": {
                            "joint_type": "Revolute",
                            "axis": {"matrix_data": {"rows": 3, "cols": 1, "storage": [0.0, 0.0, 1.0]}},
                            "lower_limit": -3.0,
                            "upper_limit": 3.0,
                            "joint_position": 1.0,
                        },
                    },
                    {
                        "type": "Link3D",
                        "name": "Arm",
                        "parent": 1,
                        "properties": {
                            "position": {"matrix_data": {"rows": 3, "cols": 1, "storage": [1.0, 0.0, 0.0]}}
                        },
                    },
                ],
            }
            v3_motion_path.write_text(json.dumps(v3_motion_doc, indent=2) + "\n", encoding="utf-8")
            m_stats = _migrator.migrate_file(v3_motion_path)
            assert m_stats.motion_references_backfilled == 1
            motion_scene = gobot.load_scene("res://legacy_v3_motion.jscn")
            arm = motion_scene.root.find("Hinge/Arm")
            assert arm is not None
            assert abs(float(arm.position[0]) - 1.0) < 1e-5
            assert abs(float(arm.position[1])) < 1e-5

            # Legacy v4 containing parent_subpath is rejected by offline migrator too.
            try:
                _migrator.migrate_document_to_v1(
                    {
                        "__VERSION__": 4,
                        "__META_TYPE__": "SCENE",
                        "__TYPE__": "PackedScene",
                        "__NODES__": [{"type": "Node3D", "name": "Root", "parent": -1, "parent_subpath": "."}],
                    }
                )
                raise AssertionError("expected v4 with parent_subpath to fail offline migration")
            except _migrator.MigrationError:
                pass

    assert_stubs_match_runtime()


def assert_stubs_match_runtime():
    stub_root = Path(__file__).resolve().parents[2] / "python" / "gobot"
    if not stub_root.is_dir():
        return

    for submodule in sorted(getattr(gobot, "_LAZY_SUBMODULES", ())):
        importlib.import_module(f"gobot.{submodule}")

    enum_aliases = set()
    for name in dir(gobot._core):
        obj = getattr(gobot._core, name)
        if isinstance(obj, type) and hasattr(obj, "__members__"):
            enum_aliases.update(obj.__members__.keys())

    def extract_ast_params(fn_node):
        params = []
        positional = list(fn_node.args.posonlyargs) + list(fn_node.args.args)
        default_start = len(positional) - len(fn_node.args.defaults)
        for index, arg in enumerate(positional):
            kind = "/" if index < len(fn_node.args.posonlyargs) else ""
            params.append((arg.arg, kind, index >= default_start))
        if fn_node.args.vararg is not None:
            params.append(("*" + fn_node.args.vararg.arg, "*", False))
        for arg, default in zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults):
            params.append((arg.arg, "kw", default is not None))
        if fn_node.args.kwarg is not None:
            params.append(("**" + fn_node.args.kwarg.arg, "**", False))
        return params

    def extract_runtime_params(fn):
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return None
        params = []
        for param in sig.parameters.values():
            has_default = param.default is not inspect.Parameter.empty
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                params.append((param.name, "/", has_default))
            elif param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
                params.append((param.name, "", has_default))
            elif param.kind == inspect.Parameter.VAR_POSITIONAL:
                params.append(("*" + param.name, "*", False))
            elif param.kind == inspect.Parameter.KEYWORD_ONLY:
                params.append((param.name, "kw", has_default))
            elif param.kind == inspect.Parameter.VAR_KEYWORD:
                params.append(("**" + param.name, "**", False))
        return params

    def is_stub_dataclass(cls_node):
        for dec in cls_node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            if isinstance(target, ast.Name) and target.id == "dataclass":
                return True
            if isinstance(target, ast.Attribute) and target.attr == "dataclass":
                return True
        return False

    failures = []
    defined_runtime_types = {}
    for stub in sorted(stub_root.rglob("*.pyi")):
        rel = stub.relative_to(stub_root.parent).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mod_name = ".".join(parts)
        mod = importlib.import_module(mod_name)

        tree = ast.parse(stub.read_text(encoding="utf-8"), filename=str(stub))
        literal_all = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                literal_all.add(elt.value)

        top_names = set()
        stub_classes = {}
        stub_funcs = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if alias.asname == alias.name or bound in literal_all:
                        top_names.add(bound)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    if alias.asname == alias.name or bound in literal_all:
                        top_names.add(bound)
            elif isinstance(node, ast.ClassDef):
                top_names.add(node.name)
                members = set()
                methods = {}
                ann_field_defaults = {}
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        members.add(item.name)
                        methods.setdefault(item.name, []).append(extract_ast_params(item))
                    elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        members.add(item.target.id)
                        ann_field_defaults[item.target.id] = item.value is not None
                    elif isinstance(item, ast.Assign):
                        for target in item.targets:
                            if isinstance(target, ast.Name):
                                members.add(target.id)
                stub_classes[node.name] = (node, members, methods, ann_field_defaults)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top_names.add(node.name)
                stub_funcs.setdefault(node.name, []).append(extract_ast_params(node))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                top_names.add(node.target.id)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        top_names.add(target.id)

        runtime_exports = {
            name for name in (getattr(mod, "__all__", None) or dir(mod))
            if not name.startswith("_")
        }
        if mod_name in {"gobot", "gobot._core"}:
            runtime_exports -= enum_aliases

        missing_exports = sorted(runtime_exports - top_names)
        if missing_exports:
            failures.append(f"{mod_name}: missing stub exports {missing_exports}")

        for cls_name, (cls_node, stub_members, stub_methods, ann_field_defaults) in sorted(stub_classes.items()):
            rt_cls = getattr(mod, cls_name, None)
            if not isinstance(rt_cls, type):
                continue

            previous_def = defined_runtime_types.get(rt_cls)
            if previous_def is not None:
                failures.append(
                    f"{mod_name}.{cls_name}: duplicates runtime type already defined in {previous_def} "
                    "(re-export instead of redefining)"
                )
            else:
                defined_runtime_types[rt_cls] = f"{mod_name}.{cls_name}"

            if hasattr(rt_cls, "__members__"):
                rt_members = {k for k in rt_cls.__members__ if not k.startswith("_")}
                missing_members = sorted(rt_members - stub_members)
                if missing_members:
                    failures.append(f"{mod_name}.{cls_name}: missing enum members {missing_members}")
                continue

            own_members = {k for k in rt_cls.__dict__ if not k.startswith("_")}
            if dataclasses.is_dataclass(rt_cls):
                own_members |= {field.name for field in dataclasses.fields(rt_cls)}
                if not is_stub_dataclass(cls_node) and "__init__" not in stub_methods:
                    failures.append(
                        f"{mod_name}.{cls_name}: runtime dataclass missing @dataclass or __init__ in stub"
                    )
                elif is_stub_dataclass(cls_node):
                    for field in dataclasses.fields(rt_cls):
                        rt_has_default = (
                            field.default is not dataclasses.MISSING
                            or field.default_factory is not dataclasses.MISSING
                        )
                        if (
                            field.name in ann_field_defaults
                            and ann_field_defaults[field.name] != rt_has_default
                        ):
                            failures.append(
                                f"{mod_name}.{cls_name}.{field.name}: dataclass default presence "
                                f"stub={ann_field_defaults[field.name]} != runtime={rt_has_default}"
                            )
            missing_members = sorted(own_members - stub_members)
            if missing_members:
                failures.append(f"{mod_name}.{cls_name}: missing class members {missing_members}")

            for member_name, raw_member in sorted(rt_cls.__dict__.items()):
                if member_name.startswith("_") and member_name != "__init__":
                    continue
                if member_name == "__init__" and dataclasses.is_dataclass(rt_cls):
                    continue
                if isinstance(raw_member, property):
                    continue
                fn = (
                    raw_member.__func__
                    if isinstance(raw_member, (staticmethod, classmethod))
                    else raw_member
                )
                if not inspect.isfunction(fn):
                    continue
                rt_params = extract_runtime_params(fn)
                if rt_params is None:
                    continue
                if member_name not in stub_methods:
                    failures.append(
                        f"{mod_name}.{cls_name}.{member_name}: missing method/constructor signature in stub"
                    )
                elif rt_params not in stub_methods[member_name]:
                    failures.append(
                        f"{mod_name}.{cls_name}.{member_name}: stub params {stub_methods[member_name]} "
                        f"!= runtime params {rt_params}"
                    )

        for fn_name, stub_param_lists in sorted(stub_funcs.items()):
            rt_fn = getattr(mod, fn_name, None)
            if rt_fn is None or not inspect.isfunction(rt_fn):
                continue
            rt_params = extract_runtime_params(rt_fn)
            if rt_params is None:
                continue
            if rt_params not in stub_param_lists:
                failures.append(
                    f"{mod_name}.{fn_name}: stub params {stub_param_lists} != runtime params {rt_params}"
                )

    assert not failures, "Python .pyi stubs drifted from runtime:\n" + "\n".join(failures)


if __name__ == "__main__":
    main()
