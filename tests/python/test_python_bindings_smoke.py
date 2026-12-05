import ast
import dataclasses
import importlib
import inspect
import json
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
        assert str(robot_instance_nodes[0]["instance"]).startswith("ExtResource(")
        assert robot_instance_nodes[0]["properties"]["source_path"] == "res://robot.xml"

        with open(os.path.join(split_project, "robot.jscn"), encoding="utf-8") as robot_scene_file:
            robot_scene = json.load(robot_scene_file)
        assert robot_scene["__NODES__"][0]["name"] == "test_bot"
        assert robot_scene["__NODES__"][0]["type"] == "Robot3D"
        assert robot_scene["__NODES__"][0]["properties"]["source_path"] == "res://robot.xml"
        hinge_nodes = [node for node in robot_scene["__NODES__"] if node["name"] == "hinge"]
        assert len(hinge_nodes) == 1
        assert hinge_nodes[0]["properties"]["damping"] == 3.0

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
