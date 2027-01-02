#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/io/resource_loader.hpp>
#include <gobot/physics/physics_server.hpp>
#include <gobot/physics/physics_scene_compiler.hpp>
#include <gobot/physics/backends/mujoco_scene_compiler.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/box_shape_3d.hpp>
#include <gobot/scene/resources/convex_mesh_shape_3d.hpp>
#include <gobot/scene/resources/joint_actuator_config.hpp>
#include <gobot/scene/resources/mesh.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/resources/physics_material_3d.hpp>
#include <gobot/scene/resources/sensor_noise_model.hpp>
#include <gobot/scene/rigid_body_3d.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/scene_initializer.hpp>
#include <gobot/scene/sensor_3d.hpp>
#include <gobot/scene/terrain_3d.hpp>
#include <gobot/simulation/simulation_server.hpp>

namespace {

bool BuildWorldFromScene(const gobot::Ref<gobot::PhysicsWorld>& world, const gobot::Node* scene_root) {
    gobot::CompiledPhysicsScene compiled_scene;
    std::string error;
    if (!gobot::PhysicsSceneCompiler::Compile(scene_root, &compiled_scene, &error)) {
        return false;
    }
    return world->Build(std::move(compiled_scene.snapshot));
}

gobot::Ref<gobot::ArrayMesh> CreateTetrahedronMesh() {
    auto mesh = gobot::MakeRef<gobot::ArrayMesh>();
    mesh->SetSurface(
            {
                    {0.0, 0.0, 0.0},
                    {1.0, 0.0, 0.0},
                    {0.0, 1.0, 0.0},
                    {0.0, 0.0, 1.0},
            },
            {
                    0, 2, 1,
                    0, 1, 3,
                    1, 2, 3,
                    2, 0, 3,
            });
    return mesh;
}

std::size_t CountOccurrences(std::string_view value, std::string_view needle) {
    std::size_t count = 0;
    for (std::size_t offset = 0;
         (offset = value.find(needle, offset)) != std::string_view::npos;
         offset += needle.size()) {
        ++count;
    }
    return count;
}

std::vector<double> ParseXmlElementNumericAttr(const std::string& xml,
                                               const std::string& element_marker,
                                               const std::string& attr_name) {
    const std::size_t marker_pos = xml.find(element_marker);
    if (marker_pos == std::string::npos) {
        return {};
    }
    const std::size_t tag_start = xml.rfind('<', marker_pos);
    const std::size_t tag_end = xml.find('>', marker_pos);
    if (tag_start == std::string::npos || tag_end == std::string::npos) {
        return {};
    }
    const std::string tag = xml.substr(tag_start, tag_end - tag_start + 1);
    const std::string needle = " " + attr_name + "=\"";
    const std::size_t attr_pos = tag.find(needle);
    if (attr_pos == std::string::npos) {
        return {};
    }
    const std::size_t val_start = attr_pos + needle.size();
    const std::size_t val_end = tag.find('"', val_start);
    if (val_end == std::string::npos) {
        return {};
    }
    std::istringstream iss(tag.substr(val_start, val_end - val_start));
    std::vector<double> values;
    double value = 0.0;
    while (iss >> value) {
        values.push_back(value);
    }
    return values;
}

} // namespace

TEST(TestPhysicsServer, exposes_backend_capabilities_without_optional_dependencies) {
    gobot::PhysicsServer physics_server;

    const gobot::PhysicsBackendInfo null_info =
            physics_server.GetBackendInfo(gobot::PhysicsBackendType::Null);
    EXPECT_TRUE(null_info.available);
    EXPECT_TRUE(null_info.cpu);
    EXPECT_FALSE(null_info.gpu);

    const gobot::PhysicsBackendInfo mujoco_info =
            physics_server.GetBackendInfo(gobot::PhysicsBackendType::MuJoCoCpu);
    EXPECT_TRUE(mujoco_info.cpu);
    EXPECT_FALSE(mujoco_info.gpu);
    EXPECT_TRUE(mujoco_info.robotics_focused);

#ifndef GOBOT_HAS_MUJOCO
    EXPECT_FALSE(mujoco_info.available);
    EXPECT_FALSE(mujoco_info.status.empty());
#endif

    EXPECT_EQ(physics_server.GetBackendInfos().size(), 2);
}

TEST(TestPhysicsServer, creates_world_for_selected_backend) {
    gobot::PhysicsServer physics_server;

    gobot::PhysicsWorldSettings settings;
    settings.fixed_time_step = 1.0 / 120.0;
    settings.gravity = {0.0, 0.0, -1.0};
    settings.default_joint_gains.position_stiffness = 25.0;
    settings.default_joint_gains.velocity_damping = 5.0;
    settings.default_joint_gains.integral_gain = 1.5;
    settings.default_joint_gains.integral_limit = 0.25;

    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(
            gobot::PhysicsBackendType::Null, settings);
    ASSERT_TRUE(world.IsValid());
    EXPECT_EQ(world->GetBackendType(), gobot::PhysicsBackendType::Null);
    EXPECT_TRUE(world->IsAvailable());
    EXPECT_DOUBLE_EQ(world->GetSettings().fixed_time_step, settings.fixed_time_step);
    EXPECT_TRUE(world->GetSettings().gravity.isApprox(settings.gravity, CMP_EPSILON));
    EXPECT_DOUBLE_EQ(world->GetSettings().default_joint_gains.position_stiffness, 25.0);
    EXPECT_DOUBLE_EQ(world->GetSettings().default_joint_gains.velocity_damping, 5.0);
    EXPECT_DOUBLE_EQ(world->GetSettings().default_joint_gains.integral_gain, 1.5);
    EXPECT_DOUBLE_EQ(world->GetSettings().default_joint_gains.integral_limit, 0.25);
}

TEST(TestPhysicsServer, captures_robot_scene_snapshot) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");
    robot->SetSourcePath("res://robot.urdf");

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base_link");
    base_link->SetMass(2.5);
    base_link->SetCenterOfMass({0.0, 0.0, 0.1});

    auto* collision_shape = gobot::Object::New<gobot::CollisionShape3D>();
    collision_shape->SetName("base_collision");
    auto box_shape = gobot::MakeRef<gobot::BoxShape3D>();
    box_shape->SetSize({1.0, 2.0, 3.0});
    collision_shape->SetShape(box_shape);

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("joint1");
    joint->SetJointType(gobot::JointType::Revolute);
    joint->SetParentLink("base_link");
    joint->SetChildLink("tip_link");
    joint->SetAxis({0.0, 0.0, 1.0});
    joint->SetLowerLimit(-1.0);
    joint->SetUpperLimit(1.0);
    joint->SetJointPosition(0.25);
    joint->SetAffineActuatorEnabled(true);
    joint->SetAffineActuatorControlGain(18.0);
    joint->SetAffineActuatorForceOffset(0.25);
    joint->SetAffineActuatorPositionGain(-18.0);
    joint->SetAffineActuatorVelocityGain(0.75);
    joint->SetAffineActuatorInheritRange(0.8);

    robot->AddChild(base_link);
    base_link->AddChild(collision_shape);
    robot->AddChild(joint);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, robot));

    const gobot::PhysicsSceneSnapshot& snapshot = world->GetSceneSnapshot();
    ASSERT_EQ(snapshot.robots.size(), 1);
    EXPECT_EQ(snapshot.robots[0].name, "robot");
    ASSERT_EQ(snapshot.robots[0].links.size(), 1);
    EXPECT_EQ(snapshot.robots[0].links[0].name, "base_link");
    EXPECT_EQ(snapshot.robots[0].links[0].role, gobot::PhysicsLinkRole::Physical);
    EXPECT_DOUBLE_EQ(snapshot.robots[0].links[0].mass, 2.5);
    ASSERT_EQ(snapshot.robots[0].links[0].collision_shapes.size(), 1);
    EXPECT_EQ(snapshot.robots[0].links[0].collision_shapes[0].type, gobot::PhysicsShapeType::Box);
    EXPECT_TRUE(snapshot.robots[0].links[0].collision_shapes[0].box_size.isApprox(
            gobot::Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    ASSERT_EQ(snapshot.robots[0].joints.size(), 1);
    EXPECT_EQ(snapshot.robots[0].joints[0].name, "joint1");
    EXPECT_EQ(snapshot.robots[0].joints[0].parent_link, "base_link");
    EXPECT_EQ(snapshot.robots[0].joints[0].child_link, "tip_link");
    EXPECT_DOUBLE_EQ(snapshot.robots[0].joints[0].joint_position, 0.25);
    EXPECT_TRUE(snapshot.robots[0].joints[0].affine_actuator_enabled);
    EXPECT_DOUBLE_EQ(snapshot.robots[0].joints[0].affine_actuator_control_gain, 18.0);
    EXPECT_DOUBLE_EQ(snapshot.robots[0].joints[0].affine_actuator_force_offset, 0.25);
    EXPECT_DOUBLE_EQ(snapshot.robots[0].joints[0].affine_actuator_position_gain, -18.0);
    EXPECT_DOUBLE_EQ(snapshot.robots[0].joints[0].affine_actuator_velocity_gain, 0.75);
    EXPECT_NEAR(snapshot.robots[0].joints[0].affine_actuator_inherit_range, 0.8, 1.0e-6);
    EXPECT_EQ(snapshot.total_link_count, 1);
    EXPECT_EQ(snapshot.total_joint_count, 1);
    EXPECT_EQ(snapshot.total_collision_shape_count, 1);

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, builds_backend_neutral_indexed_topology_from_snapshot) {
    gobot::PhysicsSceneSnapshot snapshot;

    gobot::PhysicsRobotSnapshot first_robot;
    first_robot.name = "first_robot";
    gobot::PhysicsLinkSnapshot base_link;
    base_link.name = "base";
    gobot::PhysicsLinkSnapshot tip_link;
    tip_link.name = "tip";
    tip_link.role = gobot::PhysicsLinkRole::VirtualRoot;
    first_robot.links = {base_link, tip_link};

    gobot::PhysicsJointSnapshot hinge_joint;
    hinge_joint.name = "hinge";
    hinge_joint.parent_link = "base";
    hinge_joint.child_link = "tip";
    hinge_joint.joint_type = static_cast<int>(gobot::JointType::Revolute);
    gobot::PhysicsJointSnapshot dangling_joint;
    dangling_joint.name = "dangling";
    dangling_joint.parent_link = "tip";
    dangling_joint.child_link = "missing_link";
    dangling_joint.joint_type = static_cast<int>(gobot::JointType::Prismatic);
    first_robot.joints = {hinge_joint, dangling_joint};

    gobot::PhysicsRobotSnapshot second_robot;
    second_robot.name = "second_robot";
    gobot::PhysicsLinkSnapshot second_base;
    second_base.name = "root";
    second_robot.links = {second_base};

    snapshot.robots = {first_robot, second_robot};
    // The topology is derived from authored arrays instead of trusting cached
    // snapshot counters, which may come from an older serializer.
    snapshot.total_link_count = 99;
    snapshot.total_joint_count = 99;

    gobot::PhysicsServer physics_server;
    const gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(world.IsValid());
    ASSERT_TRUE(world->Build(std::move(snapshot)));

    const gobot::PhysicsSceneTopology& topology = world->GetSceneTopology();
    ASSERT_EQ(topology.robots.size(), 2);
    EXPECT_EQ(topology.total_link_count, 3);
    EXPECT_EQ(topology.total_joint_count, 2);

    const gobot::PhysicsRobotTopology& first = topology.robots[0];
    EXPECT_EQ(first.index, 0);
    EXPECT_EQ(first.name, "first_robot");
    ASSERT_EQ(first.links.size(), 2);
    ASSERT_EQ(first.joints.size(), 2);
    EXPECT_EQ(first.links[0].index, 0);
    EXPECT_EQ(first.links[0].scene_index, 0);
    EXPECT_EQ(first.links[1].index, 1);
    EXPECT_EQ(first.links[1].scene_index, 1);
    EXPECT_EQ(first.links[1].role, gobot::PhysicsLinkRole::VirtualRoot);
    EXPECT_EQ(first.joints[0].index, 0);
    EXPECT_EQ(first.joints[0].scene_index, 0);
    EXPECT_EQ(first.joints[0].parent_link_index, 0);
    EXPECT_EQ(first.joints[0].child_link_index, 1);
    EXPECT_EQ(first.joints[1].parent_link_index, 1);
    EXPECT_EQ(first.joints[1].child_link_index, gobot::kInvalidPhysicsTopologyIndex);
    EXPECT_EQ(first.links[0].outgoing_joint_indices, std::vector<std::size_t>({0}));
    EXPECT_TRUE(first.links[0].incoming_joint_indices.empty());
    EXPECT_EQ(first.links[1].incoming_joint_indices, std::vector<std::size_t>({0}));
    EXPECT_EQ(first.links[1].outgoing_joint_indices, std::vector<std::size_t>({1}));

    const gobot::PhysicsRobotTopology& second = topology.robots[1];
    EXPECT_EQ(second.index, 1);
    ASSERT_EQ(second.links.size(), 1);
    EXPECT_EQ(second.links[0].scene_index, 2);
}

TEST(TestPhysicsServer, runtime_state_changes_do_not_rebuild_scene_topology) {
    gobot::PhysicsSceneSnapshot snapshot;
    gobot::PhysicsRobotSnapshot robot;
    robot.name = "robot";
    gobot::PhysicsLinkSnapshot link;
    link.name = "base";
    robot.links.push_back(link);
    gobot::PhysicsJointSnapshot joint;
    joint.name = "joint";
    joint.parent_link = "base";
    joint.joint_position = 0.25;
    robot.joints.push_back(joint);
    snapshot.robots.push_back(robot);

    gobot::PhysicsServer physics_server;
    const gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(world.IsValid());
    ASSERT_TRUE(world->Build(std::move(snapshot)));

    const gobot::PhysicsSceneTopology* topology = &world->GetSceneTopology();
    ASSERT_EQ(topology->robots.size(), 1);
    ASSERT_EQ(topology->robots[0].joints.size(), 1);
    const gobot::PhysicsRobotTopology* robot_topology = &topology->robots[0];
    const gobot::PhysicsJointTopology* joint_topology = &robot_topology->joints[0];
    EXPECT_TRUE(world->ResetJointState("robot", "joint", 0.75, 0.5));
    world->Step(0.01);
    world->Reset();

    EXPECT_EQ(&world->GetSceneTopology(), topology);
    EXPECT_EQ(&topology->robots[0], robot_topology);
    EXPECT_EQ(&topology->robots[0].joints[0], joint_topology);
    EXPECT_EQ(topology->robots[0].joints[0].name, "joint");
    EXPECT_EQ(topology->robots[0].joints[0].parent_link_index, 0);
}

TEST(TestPhysicsServer, mujoco_compiles_primary_and_affine_joint_actuators) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("affine_robot");

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetMass(2.0);
    base->SetInertiaDiagonal({0.1, 0.1, 0.1});
    robot->AddChild(base);

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("hinge");
    joint->SetJointType(gobot::JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("tip");
    joint->SetAxis(gobot::Vector3::UnitZ());
    joint->SetLowerLimit(-1.0);
    joint->SetUpperLimit(1.0);
    joint->SetDriveMode(gobot::JointDriveMode::Position);
    joint->SetDriveStiffness(30.0);
    joint->SetDriveDamping(2.0);
    joint->SetAffineActuatorEnabled(true);
    joint->SetAffineActuatorControlGain(500.0);
    joint->SetAffineActuatorPositionGain(-500.0);
    joint->SetAffineActuatorVelocityGain(1.0);
    joint->SetAffineActuatorInheritRange(1.0);
    base->AddChild(joint);

    auto* tip = gobot::Object::New<gobot::Link3D>();
    tip->SetName("tip");
    tip->SetMass(1.0);
    tip->SetCenterOfMass({0.2, 0.0, 0.0});
    tip->SetInertiaDiagonal({0.01, 0.05, 0.05});
    joint->AddChild(tip);

    gobot::PhysicsServer physics_server;
    const gobot::Ref<gobot::PhysicsWorld> world =
            physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();

    const gobot::PhysicsSceneArtifact* artifact = world->GetSceneArtifact();
    ASSERT_NE(artifact, nullptr);
    EXPECT_EQ(artifact->schema_version, gobot::MuJoCoSceneCompiler::kArtifactSchemaVersion);
    EXPECT_EQ(artifact->producer, "mujoco");
    EXPECT_EQ(artifact->format, "mjcf");
    EXPECT_FALSE(artifact->producer_version.empty());
    EXPECT_EQ(artifact->nu, 2);
    ASSERT_EQ(artifact->robots.size(), 1);
    EXPECT_EQ(artifact->robots[0].name, "affine_robot");
    EXPECT_EQ(artifact->robots[0].runtime_prefix, "affine_robot_");
    EXPECT_EQ(artifact->robots[0].control_indices,
              std::vector<std::int32_t>({0, 1}));
    EXPECT_NE(std::find(artifact->robots[0].body_names.begin(),
                        artifact->robots[0].body_names.end(),
                        "affine_robot_tip"),
              artifact->robots[0].body_names.end());
    EXPECT_NE(std::find(artifact->robots[0].joint_names.begin(),
                        artifact->robots[0].joint_names.end(),
                        "affine_robot_hinge"),
              artifact->robots[0].joint_names.end());
    ASSERT_EQ(artifact->controls.size(), 2);
    EXPECT_EQ(artifact->controls[0].index, 0);
    EXPECT_EQ(artifact->controls[0].name, "affine_robot_hinge_position");
    EXPECT_EQ(artifact->controls[0].joint, "affine_robot_hinge");
    EXPECT_EQ(artifact->controls[0].mode, "position");
    EXPECT_EQ(artifact->controls[0].robot, "affine_robot");
    EXPECT_EQ(artifact->controls[1].index, 1);
    EXPECT_EQ(artifact->controls[1].name, "affine_robot_hinge_affine");
    EXPECT_EQ(artifact->controls[1].joint, "affine_robot_hinge");
    EXPECT_EQ(artifact->controls[1].mode, "direct");
    EXPECT_EQ(artifact->controls[1].robot, "affine_robot");
    EXPECT_NE(artifact->content.find("name=\"affine_robot_hinge_position\""),
              std::string::npos);
    EXPECT_NE(artifact->content.find("name=\"affine_robot_hinge_affine\""),
              std::string::npos);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, scene_compiler_flattens_convex_mesh_surfaces) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("mesh_robot");
    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("base");
    robot->AddChild(link);

    gobot::MeshSurfaceData indexed_surface;
    indexed_surface.vertices = {
            {0.0, 0.0, 0.0},
            {1.0, 0.0, 0.0},
            {1.0, 1.0, 0.0},
            {0.0, 1.0, 0.0},
    };
    indexed_surface.indices = {0, 1, 2, 0, 2, 3};
    gobot::MeshSurfaceData unindexed_surface;
    unindexed_surface.vertices = {
            {0.0, 0.0, 1.0},
            {1.0, 0.0, 1.0},
            {0.0, 1.0, 1.0},
            {0.0, 0.0, 2.0},
            {1.0, 0.0, 2.0},
            {0.0, 1.0, 2.0},
    };
    auto mesh = gobot::MakeRef<gobot::ArrayMesh>();
    mesh->SetSurfaces({std::move(indexed_surface), std::move(unindexed_surface)});
    auto convex_shape = gobot::MakeRef<gobot::ConvexMeshShape3D>();
    convex_shape->SetMesh(mesh);

    auto* collision = gobot::Object::New<gobot::CollisionShape3D>();
    collision->SetName("convex_collision");
    collision->SetShape(convex_shape);
    link->AddChild(collision);

    gobot::CompiledPhysicsScene compiled;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(robot, &compiled));
    ASSERT_EQ(compiled.snapshot.robots.size(), 1);
    ASSERT_EQ(compiled.snapshot.robots[0].links.size(), 1);
    ASSERT_EQ(compiled.snapshot.robots[0].links[0].collision_shapes.size(), 1);
    const gobot::PhysicsShapeSnapshot& snapshot =
            compiled.snapshot.robots[0].links[0].collision_shapes[0];
    EXPECT_EQ(snapshot.type, gobot::PhysicsShapeType::Mesh);
    ASSERT_EQ(snapshot.vertices.size(), 10);
    EXPECT_EQ(snapshot.indices,
              (std::vector<std::uint32_t>{0, 1, 2, 0, 2, 3, 4, 5, 6, 7, 8, 9}));

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, scene_compiler_keeps_import_provenance_out_of_runtime_snapshot) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");
    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("base");
    link->SetMass(1.5);
    robot->AddChild(link);

    gobot::CompiledPhysicsScene first;
    robot->SetSourcePath("res://first.xml");
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(robot, &first));

    gobot::CompiledPhysicsScene second;
    robot->SetSourcePath("res://second.xml");
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(robot, &second));

    ASSERT_EQ(first.snapshot.robots.size(), 1);
    ASSERT_EQ(second.snapshot.robots.size(), 1);
    EXPECT_EQ(first.snapshot.robots[0].name, second.snapshot.robots[0].name);
    ASSERT_EQ(first.snapshot.robots[0].links.size(), 1);
    ASSERT_EQ(second.snapshot.robots[0].links.size(), 1);
    EXPECT_EQ(first.snapshot.robots[0].links[0].name, second.snapshot.robots[0].links[0].name);
    EXPECT_DOUBLE_EQ(first.snapshot.robots[0].links[0].mass,
                     second.snapshot.robots[0].links[0].mass);
    EXPECT_EQ(first.bindings.scene_root_id, robot->GetInstanceId());
    ASSERT_EQ(first.bindings.robots.size(), 1);
    EXPECT_EQ(first.bindings.robots[0].robot_id, robot->GetInstanceId());
    ASSERT_EQ(first.bindings.robots[0].link_ids.size(), 1);
    EXPECT_EQ(first.bindings.robots[0].link_ids[0], link->GetInstanceId());

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, scene_compiler_keeps_standalone_rigid_body_as_one_free_link) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("world");
    auto* body = gobot::Object::New<gobot::RigidBody3D>();
    body->SetName("fixture");
    body->SetMass(0.5);
    body->SetInertiaDiagonal({0.1, 0.1, 0.1});
    root->AddChild(body);
    auto* collision = gobot::Object::New<gobot::CollisionShape3D>();
    collision->SetName("fixture_collision");
    collision->SetShape(gobot::MakeRef<gobot::BoxShape3D>());
    body->AddChild(collision);

    gobot::CompiledPhysicsScene compiled;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(root, &compiled));
    ASSERT_EQ(compiled.snapshot.robots.size(), 1u);
    const gobot::PhysicsRobotSnapshot& rigid_system = compiled.snapshot.robots[0];
    EXPECT_TRUE(rigid_system.standalone_rigid_body);
    EXPECT_EQ(rigid_system.name, "fixture");
    ASSERT_EQ(rigid_system.links.size(), 1u);
    EXPECT_TRUE(rigid_system.joints.empty());
    EXPECT_EQ(rigid_system.scene_path, rigid_system.links[0].scene_path);
    EXPECT_EQ(rigid_system.stable_id, rigid_system.links[0].stable_id);
    EXPECT_EQ(rigid_system.links[0].name, "fixture");
    ASSERT_EQ(compiled.bindings.robots.size(), 1u);
    EXPECT_EQ(compiled.bindings.robots[0].robot_id, body->GetInstanceId());
    ASSERT_EQ(compiled.bindings.robots[0].link_ids.size(), 1u);
    EXPECT_EQ(compiled.bindings.robots[0].link_ids[0], body->GetInstanceId());

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, stable_ids_are_derived_from_canonical_paths) {
    auto* root = gobot::Object::New<gobot::Node>();
    root->SetName("world");
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");
    root->AddChild(robot);
    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("base");
    robot->AddChild(link);
    auto* sensor = gobot::Object::New<gobot::IMUSensor3D>();
    sensor->SetName("imu");
    link->AddChild(sensor);

    gobot::CompiledPhysicsScene first;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(root, &first));
    const gobot::PhysicsSensorSnapshot& first_sensor =
            first.snapshot.robots[0].sensors[0];
    EXPECT_EQ(first_sensor.scene_path, "/world/robot/base/imu");
    EXPECT_NE(first_sensor.stable_id, 0u);

    auto* unrelated = gobot::Object::New<gobot::Node>();
    unrelated->SetName("aaa_unrelated");
    root->AddChild(unrelated);
    gobot::CompiledPhysicsScene second;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(root, &second));
    const gobot::PhysicsSensorSnapshot& second_sensor =
            second.snapshot.robots[0].sensors[0];
    EXPECT_EQ(second_sensor.scene_path, first_sensor.scene_path);
    EXPECT_EQ(second_sensor.stable_id, first_sensor.stable_id);

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, scene_compiler_assigns_unique_identities_to_duplicate_authored_names) {
    auto* root = gobot::Object::New<gobot::Node>();
    root->SetName("world");
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");
    root->AddChild(robot);
    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("base");
    robot->AddChild(link);
    auto* collision = gobot::Object::New<gobot::CollisionShape3D>();
    collision->SetName("shared_name");
    collision->SetShape(gobot::MakeRef<gobot::BoxShape3D>());
    link->AddChild(collision);
    auto* sensor = gobot::Object::New<gobot::IMUSensor3D>();
    sensor->SetName("shared_name");
    link->AddChild(sensor);

    gobot::CompiledPhysicsScene compiled;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(root, &compiled));
    ASSERT_EQ(compiled.snapshot.robots.size(), 1u);
    ASSERT_EQ(compiled.snapshot.robots[0].links.size(), 1u);
    ASSERT_EQ(compiled.snapshot.robots[0].links[0].collision_shapes.size(), 1u);
    ASSERT_EQ(compiled.snapshot.robots[0].sensors.size(), 1u);
    const gobot::PhysicsShapeSnapshot& shape =
            compiled.snapshot.robots[0].links[0].collision_shapes[0];
    const gobot::PhysicsSensorSnapshot& sensor_snapshot =
            compiled.snapshot.robots[0].sensors[0];
    EXPECT_NE(shape.scene_path, sensor_snapshot.scene_path);
    EXPECT_NE(shape.stable_id, sensor_snapshot.stable_id);

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, scene_compiler_validates_loose_sensor_noise) {
    auto* root = gobot::Object::New<gobot::Node>();
    root->SetName("world");
    auto* sensor = gobot::Object::New<gobot::IMUSensor3D>();
    sensor->SetName("imu");
    auto noise = gobot::MakeRef<gobot::SensorNoiseModel>();
    noise->SetWhiteNoiseStddev(-0.01);
    sensor->SetNoiseModel(noise);
    root->AddChild(sensor);

    gobot::CompiledPhysicsScene compiled;
    std::string error;
    EXPECT_FALSE(gobot::PhysicsSceneCompiler::Compile(root, &compiled, &error));
    EXPECT_NE(error.find("SensorNoiseModel"), std::string::npos);

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, scene_compiler_captures_nested_link_shapes_and_sensors) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("base");
    auto* mount = gobot::Object::New<gobot::Node3D>();
    mount->SetName("sensor_mount");
    mount->SetPosition({0.1, 0.2, 0.3});

    auto* collision = gobot::Object::New<gobot::CollisionShape3D>();
    collision->SetName("nested_collision");
    collision->SetPosition({0.0, 0.0, -0.1});
    auto shape = gobot::MakeRef<gobot::BoxShape3D>();
    shape->SetSize({0.2, 0.3, 0.4});
    collision->SetShape(shape);

    auto* imu = gobot::Object::New<gobot::IMUSensor3D>();
    imu->SetName("nested_imu");
    imu->SetPosition({0.0, 0.0, 0.1});

    robot->AddChild(link);
    link->AddChild(mount);
    mount->AddChild(collision);
    mount->AddChild(imu);

    gobot::CompiledPhysicsScene compiled_scene;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(robot, &compiled_scene));
    ASSERT_EQ(compiled_scene.snapshot.robots.size(), 1);
    ASSERT_EQ(compiled_scene.snapshot.robots[0].links.size(), 1);
    ASSERT_EQ(compiled_scene.snapshot.robots[0].links[0].collision_shapes.size(), 1);
    EXPECT_EQ(compiled_scene.snapshot.robots[0].links[0].collision_shapes[0].name,
              "nested_collision");
    EXPECT_TRUE(compiled_scene.snapshot.robots[0].links[0].collision_shapes[0]
                        .global_transform.translation().isApprox(
                                gobot::Vector3(0.1, 0.2, 0.2), CMP_EPSILON));
    ASSERT_EQ(compiled_scene.snapshot.robots[0].sensors.size(), 1);
    EXPECT_EQ(compiled_scene.snapshot.robots[0].sensors[0].name, "nested_imu");
    EXPECT_EQ(compiled_scene.snapshot.robots[0].sensors[0].link_name, "base");
    EXPECT_TRUE(compiled_scene.snapshot.robots[0].sensors[0]
                        .global_transform.translation().isApprox(
                                gobot::Vector3(0.1, 0.2, 0.4), CMP_EPSILON));

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, scene_compiler_rejects_duplicate_runtime_names) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");
    for (int index = 0; index < 2; ++index) {
        auto* group = gobot::Object::New<gobot::Node3D>();
        group->SetName(index == 0 ? "first_group" : "second_group");
        auto* robot = gobot::Object::New<gobot::Robot3D>();
        robot->SetName("robot");
        auto* link = gobot::Object::New<gobot::Link3D>();
        link->SetName(index == 0 ? "base" : "other_base");
        robot->AddChild(link);
        group->AddChild(robot);
        root->AddChild(group);
    }

    gobot::CompiledPhysicsScene compiled_scene;
    std::string error;
    EXPECT_FALSE(gobot::PhysicsSceneCompiler::Compile(root, &compiled_scene, &error));
    EXPECT_NE(error.find("Duplicate robot name 'robot'"), std::string::npos);
    EXPECT_TRUE(std::any_of(
            compiled_scene.diagnostics.begin(),
            compiled_scene.diagnostics.end(),
            [](const gobot::PhysicsSceneCompileDiagnostic& diagnostic) {
                return diagnostic.severity == gobot::PhysicsSceneCompileSeverity::Error;
            }));

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, scene_compiler_rejects_duplicate_named_collision_shapes_within_robot) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");
    for (int index = 0; index < 2; ++index) {
        auto* link = gobot::Object::New<gobot::Link3D>();
        link->SetName(index == 0 ? "base" : "tip");
        auto* collision = gobot::Object::New<gobot::CollisionShape3D>();
        collision->SetName("shared_collision");
        collision->SetShape(gobot::MakeRef<gobot::BoxShape3D>());
        link->AddChild(collision);
        robot->AddChild(link);
    }

    gobot::CompiledPhysicsScene compiled_scene;
    std::string error;
    EXPECT_FALSE(gobot::PhysicsSceneCompiler::Compile(robot, &compiled_scene, &error));
    EXPECT_NE(error.find("Duplicate collision shape name 'shared_collision'"), std::string::npos);

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, initializes_scene_state_from_robot_snapshot) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("joint1");
    joint->SetJointType(gobot::JointType::Revolute);
    joint->SetLowerLimit(-1.0);
    joint->SetUpperLimit(1.0);
    joint->SetJointPosition(0.5);

    robot->AddChild(joint);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, robot));

    const gobot::PhysicsSceneState& state = world->GetSceneState();
    ASSERT_EQ(state.robots.size(), 1);
    EXPECT_EQ(state.robots[0].name, "robot");
    EXPECT_EQ(state.total_link_count, 0);
    ASSERT_EQ(state.robots[0].joints.size(), 1);
    EXPECT_EQ(state.robots[0].joints[0].joint_name, "joint1");
    EXPECT_EQ(state.robots[0].joints[0].robot_name, "robot");
    EXPECT_DOUBLE_EQ(state.robots[0].joints[0].position, 0.5);
    EXPECT_EQ(state.total_joint_count, 1);

    joint->SetJointPosition(-0.5);
    world->Reset();
    EXPECT_DOUBLE_EQ(world->GetSceneState().robots[0].joints[0].position, 0.5);

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, initializes_link_state_from_robot_snapshot) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base");
    base_link->SetPosition({1.0, 2.0, 3.0});

    robot->AddChild(base_link);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, robot));

    const gobot::PhysicsSceneState& state = world->GetSceneState();
    ASSERT_EQ(state.robots.size(), 1);
    ASSERT_EQ(state.robots[0].links.size(), 1);
    EXPECT_EQ(state.robots[0].links[0].link_name, "base");
    EXPECT_EQ(state.robots[0].links[0].robot_name, "robot");
    EXPECT_TRUE(state.robots[0].links[0].global_transform.translation().isApprox(
            gobot::Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    EXPECT_EQ(state.total_link_count, 1);

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, captures_sensor_nodes_in_snapshot_and_state) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base");
    base_link->SetPosition({1.0, 2.0, 3.0});

    auto* imu = gobot::Object::New<gobot::IMUSensor3D>();
    imu->SetName("imu");
    imu->SetPosition({0.1, 0.2, 0.3});
    imu->SetSensorPeriod(0.01);
    imu->SetNoiseStddev(0.02);
    base_link->AddChild(imu);

    auto* angular_momentum = gobot::Object::New<gobot::AngularMomentumSensor3D>();
    angular_momentum->SetName("root_angmom");
    angular_momentum->SetSensorPeriod(0.02);
    base_link->AddChild(angular_momentum);

    auto* contact = gobot::Object::New<gobot::ContactSensor3D>();
    contact->SetName("foot_contact");
    contact->SetPosition({0.0, 0.0, -0.2});
    contact->SetRadius(0.05);
    contact->SetMinThreshold(0.1);
    contact->SetMaxThreshold(100.0);
    base_link->AddChild(contact);

    auto* terrain_height = gobot::Object::New<gobot::HeightScanner3D>();
    terrain_height->SetName("terrain_scan");
    terrain_height->SetPosition({0.0, 0.0, 0.4});
    terrain_height->SetSampleOffsets({{0.0, 0.0, 0.0}, {0.2, 0.0, 0.0}});
    terrain_height->SetRayDirection({0.0, 0.0, -1.0});
    terrain_height->SetMaxDistance(2.0);
    base_link->AddChild(terrain_height);
    robot->AddChild(base_link);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, robot));

    const gobot::PhysicsSceneSnapshot& snapshot = world->GetSceneSnapshot();
    ASSERT_EQ(snapshot.robots.size(), 1);
    ASSERT_EQ(snapshot.robots[0].sensors.size(), 4);
    EXPECT_EQ(snapshot.total_sensor_count, 4);

    const gobot::PhysicsSensorSnapshot& imu_snapshot = snapshot.robots[0].sensors[0];
    EXPECT_EQ(imu_snapshot.name, "imu");
    EXPECT_EQ(imu_snapshot.link_name, "base");
    EXPECT_EQ(imu_snapshot.type, gobot::PhysicsSensorType::IMU);
    ASSERT_EQ(imu_snapshot.channel_names.size(), 13);
    EXPECT_EQ(imu_snapshot.channel_names[7], "linear_velocity_x");
    EXPECT_EQ(imu_snapshot.channel_names[8], "linear_velocity_y");
    EXPECT_EQ(imu_snapshot.channel_names[9], "linear_velocity_z");
    EXPECT_TRUE(imu_snapshot.global_transform.translation().isApprox(
            gobot::Vector3(1.1, 2.2, 3.3), CMP_EPSILON));

    const gobot::PhysicsSensorSnapshot& angular_momentum_snapshot = snapshot.robots[0].sensors[1];
    EXPECT_EQ(angular_momentum_snapshot.name, "root_angmom");
    EXPECT_EQ(angular_momentum_snapshot.type, gobot::PhysicsSensorType::AngularMomentum);
    ASSERT_EQ(angular_momentum_snapshot.channel_names.size(), 3);
    EXPECT_EQ(angular_momentum_snapshot.channel_names[0], "angular_momentum_x");

    const gobot::PhysicsSensorSnapshot& contact_snapshot = snapshot.robots[0].sensors[2];
    EXPECT_EQ(contact_snapshot.name, "foot_contact");
    EXPECT_EQ(contact_snapshot.type, gobot::PhysicsSensorType::Contact);
    EXPECT_NEAR(contact_snapshot.radius, 0.05, 1.0e-6);
    EXPECT_NEAR(contact_snapshot.min_threshold, 0.1, 1.0e-6);
    EXPECT_NEAR(contact_snapshot.max_threshold, 100.0, 1.0e-6);
    ASSERT_EQ(contact_snapshot.channel_names.size(), 1);
    EXPECT_EQ(contact_snapshot.channel_names[0], "contact_strength");

    const gobot::PhysicsSensorSnapshot& terrain_height_snapshot = snapshot.robots[0].sensors[3];
    EXPECT_EQ(terrain_height_snapshot.name, "terrain_scan");
    EXPECT_EQ(terrain_height_snapshot.type, gobot::PhysicsSensorType::HeightScanner);
    ASSERT_EQ(terrain_height_snapshot.sample_offsets.size(), 2);
    EXPECT_TRUE(terrain_height_snapshot.ray_direction.isApprox(gobot::Vector3(0.0, 0.0, -1.0), CMP_EPSILON));
    EXPECT_TRUE(terrain_height_snapshot.ray_direction_world_space);
    EXPECT_NEAR(terrain_height_snapshot.max_distance, 2.0, 1.0e-6);
    ASSERT_EQ(terrain_height_snapshot.channel_names.size(), 2);
    EXPECT_EQ(terrain_height_snapshot.channel_names[0], "distance_0");
    EXPECT_EQ(terrain_height_snapshot.channel_names[1], "distance_1");
    EXPECT_TRUE(terrain_height_snapshot.local_transform.translation().isApprox(
            gobot::Vector3(0.0, 0.0, 0.4), CMP_EPSILON));

    const gobot::PhysicsSceneState& state = world->GetSceneState();
    ASSERT_EQ(state.robots.size(), 1);
    ASSERT_EQ(state.robots[0].sensors.size(), 4);
    EXPECT_EQ(state.total_sensor_count, 4);
    ASSERT_EQ(state.robots[0].sensors[0].values.size(), 13);
    EXPECT_DOUBLE_EQ(state.robots[0].sensors[0].values[0], 1.0);
    ASSERT_EQ(state.robots[0].sensors[1].values.size(), 3);
    ASSERT_EQ(state.robots[0].sensors[2].values.size(), 1);
    EXPECT_DOUBLE_EQ(state.robots[0].sensors[2].values[0], 0.0);
    ASSERT_EQ(state.robots[0].sensors[3].values.size(), 2);
    ASSERT_EQ(state.robots[0].sensors[3].hits.size(), 2);
    EXPECT_TRUE(state.robots[0].sensors[3].global_transform.translation().isApprox(
            gobot::Vector3(1.0, 2.0, 3.4), CMP_EPSILON));

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, height_scanner_raycast_queries_box_heightfield_and_mesh_patch) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    auto* terrain = gobot::Object::New<gobot::Terrain3D>();
    terrain->SetName("terrain");
    terrain->AddBox({0.0, 0.0, -0.1}, {1.0, 1.0, 0.2});

    gobot::TerrainHeightField heightfield;
    heightfield.center = {2.0, 0.0, 0.0};
    heightfield.size = {2.0, 2.0};
    heightfield.rows = 2;
    heightfield.cols = 2;
    heightfield.heights = {0.0, 0.2, 0.4, 0.6};
    terrain->AddHeightField(heightfield);

    gobot::TerrainMeshPatch mesh_patch;
    mesh_patch.center = {4.0, 0.0, 0.0};
    mesh_patch.vertices = {{-0.5, -0.5, 0.3}, {0.5, -0.5, 0.3}, {-0.5, 0.5, 0.3}};
    mesh_patch.indices = {0, 1, 2};
    terrain->AddMeshPatch(mesh_patch);
    root->AddChild(terrain);

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");
    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("base");
    link->SetPosition({0.0, 0.0, 1.0});
    auto* sensor = gobot::Object::New<gobot::HeightScanner3D>();
    sensor->SetName("terrain_scan");
    sensor->SetSampleOffsets({{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {4.0, -0.25, 0.0}});
    sensor->SetMaxDistance(2.0);
    link->AddChild(sensor);
    robot->AddChild(link);
    root->AddChild(robot);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, root));
    const gobot::PhysicsSceneSnapshot& snapshot = world->GetSceneSnapshot();
    ASSERT_EQ(snapshot.terrains.size(), 1);
    ASSERT_EQ(snapshot.terrains[0].boxes.size(), 1);
    ASSERT_EQ(snapshot.terrains[0].heightfields.size(), 1);
    ASSERT_EQ(snapshot.terrains[0].mesh_patches.size(), 1);
    EXPECT_TRUE(snapshot.terrains[0].boxes[0].has_xy_bounds);
    EXPECT_TRUE(snapshot.terrains[0].heightfields[0].has_xy_bounds);
    EXPECT_TRUE(snapshot.terrains[0].mesh_patches[0].has_xy_bounds);
    EXPECT_TRUE(snapshot.terrains[0].heightfields[0].xy_min.isApprox(gobot::Vector2(1.0, -1.0), CMP_EPSILON));
    EXPECT_TRUE(snapshot.terrains[0].heightfields[0].xy_max.isApprox(gobot::Vector2(3.0, 1.0), CMP_EPSILON));

    const gobot::PhysicsSceneState& state = world->GetSceneState();
    ASSERT_EQ(state.robots.size(), 1);
    ASSERT_EQ(state.robots[0].sensors.size(), 1);
    const gobot::PhysicsSensorState& sensor_state = state.robots[0].sensors[0];
    ASSERT_EQ(sensor_state.values.size(), 3);
    EXPECT_NEAR(sensor_state.values[0], 1.0, 1.0e-6);
    EXPECT_NEAR(sensor_state.values[1], 0.7, 1.0e-6);
    EXPECT_NEAR(sensor_state.values[2], 0.7, 1.0e-6);
    ASSERT_EQ(sensor_state.hits.size(), 3);
    EXPECT_TRUE(sensor_state.hits[0].hit);
    EXPECT_TRUE(sensor_state.hits[1].hit);
    EXPECT_TRUE(sensor_state.hits[2].hit);
    EXPECT_NEAR(sensor_state.hits[0].point.x(), 0.0, 1.0e-6);
    EXPECT_NEAR(sensor_state.hits[0].point.y(), 0.0, 1.0e-6);
    EXPECT_NEAR(sensor_state.hits[0].point.z(), 0.0, 1.0e-6);
    EXPECT_TRUE(sensor_state.hits[1].normal.z() < 0.99);
    EXPECT_TRUE(sensor_state.hits[1].normal.z() > 0.0);

    const gobot::PhysicsRaycastHit heightfield_hit = world->RaycastTerrain({
            {2.0, 0.0, 1.0},
            {0.0, 0.0, -1.0},
            2.0
    });
    EXPECT_TRUE(heightfield_hit.hit);
    EXPECT_NEAR(heightfield_hit.point.z(), 0.3, 1.0e-6);

    const gobot::PhysicsRaycastHit heightfield_bounds_miss = world->RaycastTerrain({
            {3.25, 0.0, 1.0},
            {0.0, 0.0, -1.0},
            2.0
    });
    EXPECT_FALSE(heightfield_bounds_miss.hit);

    ASSERT_TRUE(world->ResetLinkState("robot", "base", {0.0, 0.0, 1.2}));
    const gobot::PhysicsSensorState& moved_sensor_state = world->GetSceneState().robots[0].sensors[0];
    EXPECT_NEAR(moved_sensor_state.values[0], 1.2, 1.0e-6);
    EXPECT_TRUE(moved_sensor_state.global_transform.translation().isApprox(
            gobot::Vector3(0.0, 0.0, 1.2), CMP_EPSILON));

    auto* loose_sensor = gobot::Object::New<gobot::TerrainHeightSensor3D>();
    loose_sensor->SetName("preview_height");
    loose_sensor->SetPosition({0.0, 0.0, 1.0});
    loose_sensor->SetSampleOffsets({{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}});
    loose_sensor->SetMaxDistance(2.0);
    root->AddChild(loose_sensor);

    ASSERT_TRUE(BuildWorldFromScene(world, root));
    const gobot::PhysicsSceneState& preview_state = world->GetSceneState();
    ASSERT_EQ(preview_state.loose_sensors.size(), 1);
    const gobot::PhysicsSensorState& loose_sensor_state = preview_state.loose_sensors[0];
    EXPECT_EQ(loose_sensor_state.type, gobot::PhysicsSensorType::TerrainHeight);
    ASSERT_EQ(loose_sensor_state.values.size(), 1);
    EXPECT_NEAR(loose_sensor_state.values[0], 0.7, 1.0e-6);
    ASSERT_EQ(loose_sensor_state.hits.size(), 2);
    EXPECT_TRUE(loose_sensor_state.hits[0].hit);
    EXPECT_TRUE(loose_sensor_state.hits[1].hit);

    const gobot::PhysicsRaycastHit miss = world->RaycastTerrain({
            {10.0, 10.0, 1.0},
            {0.0, 0.0, -1.0},
            1.5
    });
    EXPECT_FALSE(miss.hit);
    EXPECT_NEAR(miss.distance, 1.5, 1.0e-6);

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, sensor_noise_is_deterministic_across_reset_and_checkpoint_restore) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    auto* terrain = gobot::Object::New<gobot::Terrain3D>();
    terrain->SetName("ground");
    terrain->AddBox({0.0, 0.0, -0.1}, {2.0, 2.0, 0.2});
    root->AddChild(terrain);

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");
    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("base");
    link->SetPosition({0.0, 0.0, 1.0});
    auto* sensor = gobot::Object::New<gobot::TerrainHeightSensor3D>();
    sensor->SetName("height");
    sensor->SetSampleOffsets({{0.0, 0.0, 0.0}});
    sensor->SetMaxDistance(2.0);
    auto noise = gobot::MakeRef<gobot::SensorNoiseModel>();
    noise->SetWhiteNoiseStddev(0.02);
    noise->SetBiasMean(0.03);
    noise->SetBiasStddev(0.01);
    noise->SetRandomWalkStddev(0.1);
    noise->SetSeedOffset(17);
    sensor->SetNoiseModel(noise);
    link->AddChild(sensor);
    robot->AddChild(link);
    root->AddChild(robot);

    gobot::PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.01;
    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(
            gobot::PhysicsBackendType::Null, settings);
    ASSERT_TRUE(BuildWorldFromScene(world, root));

    const gobot::PhysicsSensorState initial = world->GetSceneState().robots[0].sensors[0];
    ASSERT_EQ(initial.sample_count, 1);
    ASSERT_EQ(initial.noise_bias.size(), 1);
    ASSERT_EQ(initial.noise_random_walk.size(), 1);
    const gobot::Ref<gobot::PhysicsRuntimeCheckpoint> checkpoint = world->CaptureCheckpoint();
    ASSERT_TRUE(checkpoint.IsValid());

    ASSERT_TRUE(world->ResetLinkState("robot", "base", {0.0, 0.0, 1.25}));
    const gobot::PhysicsSensorState advanced = world->GetSceneState().robots[0].sensors[0];
    ASSERT_EQ(advanced.sample_count, 2);
    EXPECT_NE(advanced.values[0], initial.values[0]);

    ASSERT_TRUE(world->RestoreCheckpoint(checkpoint));
    const gobot::PhysicsSensorState restored = world->GetSceneState().robots[0].sensors[0];
    EXPECT_EQ(restored.sample_count, initial.sample_count);
    EXPECT_DOUBLE_EQ(restored.values[0], initial.values[0]);
    EXPECT_DOUBLE_EQ(restored.noise_bias[0], initial.noise_bias[0]);
    EXPECT_DOUBLE_EQ(restored.noise_random_walk[0], initial.noise_random_walk[0]);

    ASSERT_TRUE(world->ResetLinkState("robot", "base", {0.0, 0.0, 1.25}));
    const gobot::PhysicsSensorState replayed = world->GetSceneState().robots[0].sensors[0];
    EXPECT_DOUBLE_EQ(replayed.values[0], advanced.values[0]);
    EXPECT_DOUBLE_EQ(replayed.noise_random_walk[0], advanced.noise_random_walk[0]);

    world->Reset();
    const gobot::PhysicsSensorState reset = world->GetSceneState().robots[0].sensors[0];
    EXPECT_DOUBLE_EQ(reset.values[0], initial.values[0]);
    EXPECT_DOUBLE_EQ(reset.noise_bias[0], initial.noise_bias[0]);
    EXPECT_EQ(reset.sample_count, initial.sample_count);

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, sensor_noise_quantizes_then_clips_samples) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");
    auto* terrain = gobot::Object::New<gobot::Terrain3D>();
    terrain->SetName("ground");
    terrain->AddBox({0.0, 0.0, -0.1}, {2.0, 2.0, 0.2});
    root->AddChild(terrain);
    auto* sensor = gobot::Object::New<gobot::TerrainHeightSensor3D>();
    sensor->SetName("height");
    sensor->SetPosition({0.0, 0.0, 1.0});
    sensor->SetSampleOffsets({{0.0, 0.0, 0.0}});
    sensor->SetMaxDistance(2.0);
    auto noise = gobot::MakeRef<gobot::SensorNoiseModel>();
    noise->SetBiasMean(0.137);
    noise->SetQuantizationStep(0.05);
    noise->SetClipMin(0.0);
    noise->SetClipMax(1.12);
    sensor->SetNoiseModel(noise);
    root->AddChild(sensor);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, root));
    const gobot::PhysicsSensorState& state = world->GetSceneState().loose_sensors[0];
    ASSERT_EQ(state.values.size(), 1);
    EXPECT_NEAR(state.values[0], 1.12, 1.0e-7);

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, checkpoint_rejects_changed_backend_neutral_runtime_contract) {
    auto* root = gobot::Object::New<gobot::Node>();
    root->SetName("world");
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");
    root->AddChild(robot);
    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("base");
    robot->AddChild(link);
    auto* sensor = gobot::Object::New<gobot::IMUSensor3D>();
    sensor->SetName("imu");
    link->AddChild(sensor);
    auto noise = gobot::MakeRef<gobot::SensorNoiseModel>();
    noise->SetWhiteNoiseStddev(0.01);
    sensor->SetNoiseModel(noise);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world =
            physics_server.CreateWorld(gobot::PhysicsBackendType::Null);
    ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();
    gobot::Ref<gobot::PhysicsRuntimeCheckpoint> checkpoint = world->CaptureCheckpoint();
    ASSERT_TRUE(checkpoint.IsValid());

    noise->SetWhiteNoiseStddev(0.02);
    ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();
    EXPECT_FALSE(world->RestoreCheckpoint(checkpoint));
    EXPECT_NE(world->GetLastError().find("artifact digest"), std::string::npos);

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, terrain_height_sensor_falls_back_to_clamped_frame_height_when_all_rays_miss) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");
    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("base");
    link->SetPosition({0.0, 0.0, 0.4});
    auto* sensor = gobot::Object::New<gobot::TerrainHeightSensor3D>();
    sensor->SetName("foot_height");
    sensor->SetSampleOffsets({{0.0, 0.0, 0.0}, {0.1, 0.0, 0.0}});
    sensor->SetMaxDistance(1.0);
    sensor->SetReductionMode(gobot::RayReductionMode::Min);
    link->AddChild(sensor);
    robot->AddChild(link);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, robot));
    const gobot::PhysicsSensorState& sensor_state =
            world->GetSceneState().robots[0].sensors[0];
    ASSERT_EQ(sensor_state.values.size(), 1);
    EXPECT_NEAR(sensor_state.values[0], 0.4, 1.0e-6);
    ASSERT_EQ(sensor_state.hits.size(), 2);
    EXPECT_FALSE(sensor_state.hits[0].hit);
    EXPECT_FALSE(sensor_state.hits[1].hit);

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, raycast_grid_pattern_can_follow_yaw_without_pitch_roll) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    auto* terrain = gobot::Object::New<gobot::Terrain3D>();
    terrain->SetName("terrain");
    terrain->AddBox({0.0, 0.0, -0.1}, {10.0, 10.0, 0.2});
    root->AddChild(terrain);

    auto* sensor = gobot::Object::New<gobot::RayCastSensor3D>();
    sensor->SetName("terrain_scan");
    sensor->SetPosition({0.0, 0.0, 1.0});
    sensor->SetEulerDegree({20.0, 30.0, 90.0});
    sensor->SetPatternMode(gobot::RayPatternMode::Grid);
    sensor->SetGridSize({0.2, 0.2});
    sensor->SetGridResolution(0.2);
    sensor->SetRayAlignment(gobot::RayAlignmentMode::Yaw);
    sensor->SetMaxDistance(2.0);
    root->AddChild(sensor);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, root));

    const gobot::PhysicsSceneState& state = world->GetSceneState();
    ASSERT_EQ(state.loose_sensors.size(), 1);
    const gobot::PhysicsSensorState& sensor_state = state.loose_sensors[0];
    ASSERT_EQ(sensor_state.hits.size(), 4);
    for (const gobot::PhysicsSensorRaycastHit& hit : sensor_state.hits) {
        EXPECT_TRUE(hit.hit);
        EXPECT_NEAR(hit.origin.z(), 1.0, 1.0e-6);
        EXPECT_NEAR(hit.point.z(), 0.0, 1.0e-6);
    }

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, captures_terrain_nodes_in_snapshot) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    auto* terrain = gobot::Object::New<gobot::Terrain3D>();
    terrain->SetName("terrain");
    terrain->SetPosition({1.0, 2.0, 0.0});
    auto terrain_material = gobot::MakeRef<gobot::PhysicsMaterial3D>();
    terrain_material->SetSlidingFriction(1.2);
    terrain_material->SetTorsionalFriction(0.01);
    terrain_material->SetRollingFriction(0.0002);
    terrain->SetPhysicsMaterial(terrain_material);
    terrain->AddBox({0.0, 0.0, -0.5}, {4.0, 3.0, 1.0});

    gobot::TerrainHeightField heightfield;
    heightfield.center = {0.5, 0.0, 0.0};
    heightfield.size = {2.0, 2.0};
    heightfield.rows = 2;
    heightfield.cols = 2;
    heightfield.heights = {0.0, 0.1, 0.2, 0.3};
    heightfield.normalized_elevation = {0.0, 0.33, 0.66, 1.0};
    heightfield.base_thickness = 0.15;
    heightfield.z_offset = -0.1;
    terrain->AddHeightField(heightfield);
    gobot::TerrainMeshPatch mesh_patch;
    mesh_patch.center = {0.0, -0.5, 0.0};
    mesh_patch.vertices = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.0, 0.5, 0.0}};
    mesh_patch.indices = {0, 1, 2};
    mesh_patch.color = {0.5f, 0.6f, 0.7f, 1.0f};
    terrain->AddMeshPatch(mesh_patch);
    terrain->SetSpawnOrigins({{1.0, 2.0, 0.3}});
    root->AddChild(terrain);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, root));

    const gobot::PhysicsSceneSnapshot& snapshot = world->GetSceneSnapshot();
    ASSERT_EQ(snapshot.terrains.size(), 1);
    EXPECT_EQ(snapshot.total_terrain_count, 1);
    EXPECT_EQ(snapshot.total_collision_shape_count, 3);
    EXPECT_NEAR(snapshot.terrains[0].material.sliding_friction, 1.2, CMP_EPSILON);
    EXPECT_NEAR(snapshot.terrains[0].material.torsional_friction, 0.01, CMP_EPSILON);
    EXPECT_NEAR(snapshot.terrains[0].material.rolling_friction, 0.0002, CMP_EPSILON);
    ASSERT_EQ(snapshot.terrains[0].boxes.size(), 1);
    ASSERT_EQ(snapshot.terrains[0].heightfields.size(), 1);
    ASSERT_EQ(snapshot.terrains[0].mesh_patches.size(), 1);
    EXPECT_TRUE(snapshot.terrains[0].boxes[0].global_transform.translation().isApprox(
            gobot::Vector3(1.0, 2.0, -0.5), CMP_EPSILON));
    EXPECT_TRUE(snapshot.terrains[0].heightfields[0].global_transform.translation().isApprox(
            gobot::Vector3(1.5, 2.0, 0.0), CMP_EPSILON));
    EXPECT_EQ(snapshot.terrains[0].heightfields[0].normalized_elevation.size(), 4);
    EXPECT_FLOAT_EQ(snapshot.terrains[0].heightfields[0].z_offset, -0.1);
    EXPECT_TRUE(snapshot.terrains[0].mesh_patches[0].global_transform.translation().isApprox(
            gobot::Vector3(1.0, 1.5, 0.0), CMP_EPSILON));
    ASSERT_EQ(snapshot.terrains[0].spawn_origins.size(), 1);
    EXPECT_TRUE(snapshot.terrains[0].spawn_origins[0].isApprox(gobot::Vector3(1.0, 2.0, 0.3), CMP_EPSILON));

    gobot::Object::Delete(root);
}

TEST(TestPhysicsServer, preserves_virtual_root_link_role_in_snapshot_and_state) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* root_link = gobot::Object::New<gobot::Link3D>();
    root_link->SetName("world");
    root_link->SetRole(gobot::LinkRole::VirtualRoot);

    robot->AddChild(root_link);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, robot));

    const gobot::PhysicsSceneSnapshot& snapshot = world->GetSceneSnapshot();
    ASSERT_EQ(snapshot.robots.size(), 1);
    ASSERT_EQ(snapshot.robots[0].links.size(), 1);
    EXPECT_EQ(snapshot.robots[0].links[0].role, gobot::PhysicsLinkRole::VirtualRoot);

    const gobot::PhysicsSceneState& state = world->GetSceneState();
    ASSERT_EQ(state.robots.size(), 1);
    ASSERT_EQ(state.robots[0].links.size(), 1);
    EXPECT_EQ(state.robots[0].links[0].role, gobot::PhysicsLinkRole::VirtualRoot);

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, infers_implicit_virtual_root_link_from_structure) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* root_link = gobot::Object::New<gobot::Link3D>();
    root_link->SetName("world");

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("world_to_base");
    joint->SetJointType(gobot::JointType::Fixed);
    joint->SetParentLink("world");
    joint->SetChildLink("base_link");

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base_link");
    auto* visual = gobot::Object::New<gobot::MeshInstance3D>();
    visual->SetName("base_visual");
    visual->SetMesh(gobot::MakeRef<gobot::Mesh>());

    robot->AddChild(root_link);
    root_link->AddChild(joint);
    joint->AddChild(base_link);
    base_link->AddChild(visual);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, robot));

    const gobot::PhysicsSceneSnapshot& snapshot = world->GetSceneSnapshot();
    ASSERT_EQ(snapshot.robots.size(), 1);
    ASSERT_EQ(snapshot.robots[0].links.size(), 2);
    EXPECT_EQ(snapshot.robots[0].links[0].name, "world");
    EXPECT_EQ(snapshot.robots[0].links[0].role, gobot::PhysicsLinkRole::VirtualRoot);
    EXPECT_EQ(snapshot.robots[0].links[1].name, "base_link");
    EXPECT_EQ(snapshot.robots[0].links[1].role, gobot::PhysicsLinkRole::Physical);

    const gobot::PhysicsSceneState& state = world->GetSceneState();
    ASSERT_EQ(state.robots.size(), 1);
    ASSERT_EQ(state.robots[0].links.size(), 2);
    EXPECT_EQ(state.robots[0].links[0].role, gobot::PhysicsLinkRole::VirtualRoot);
    EXPECT_EQ(state.robots[0].links[1].role, gobot::PhysicsLinkRole::Physical);

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, keeps_root_link_with_own_visual_physical) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* root_link = gobot::Object::New<gobot::Link3D>();
    root_link->SetName("base_link");
    auto* visual = gobot::Object::New<gobot::MeshInstance3D>();
    visual->SetName("base_visual");
    visual->SetMesh(gobot::MakeRef<gobot::Mesh>());

    robot->AddChild(root_link);
    root_link->AddChild(visual);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, robot));

    const gobot::PhysicsSceneSnapshot& snapshot = world->GetSceneSnapshot();
    ASSERT_EQ(snapshot.robots.size(), 1);
    ASSERT_EQ(snapshot.robots[0].links.size(), 1);
    EXPECT_EQ(snapshot.robots[0].links[0].role, gobot::PhysicsLinkRole::Physical);

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, stores_joint_control_targets_in_scene_state) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("joint1");
    joint->SetJointType(gobot::JointType::Revolute);
    joint->SetLowerLimit(-1.0);
    joint->SetUpperLimit(1.0);
    joint->SetJointPosition(0.25);
    robot->AddChild(joint);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld();
    ASSERT_TRUE(BuildWorldFromScene(world, robot));

    ASSERT_TRUE(world->SetJointControl("robot", "joint1", gobot::PhysicsJointControlMode::Position, 0.5));
    const gobot::PhysicsJointState& position_state = world->GetSceneState().robots[0].joints[0];
    EXPECT_EQ(position_state.control_mode, gobot::PhysicsJointControlMode::Position);
    EXPECT_DOUBLE_EQ(position_state.target_position, 0.5);

    ASSERT_TRUE(world->SetJointControl("robot", "joint1", gobot::PhysicsJointControlMode::Velocity, 1.25));
    const gobot::PhysicsJointState& velocity_state = world->GetSceneState().robots[0].joints[0];
    EXPECT_EQ(velocity_state.control_mode, gobot::PhysicsJointControlMode::Velocity);
    EXPECT_DOUBLE_EQ(velocity_state.target_velocity, 1.25);

    ASSERT_TRUE(world->SetJointControl("robot", "joint1", gobot::PhysicsJointControlMode::Effort, 2.5));
    const gobot::PhysicsJointState& effort_state = world->GetSceneState().robots[0].joints[0];
    EXPECT_EQ(effort_state.control_mode, gobot::PhysicsJointControlMode::Effort);
    EXPECT_DOUBLE_EQ(effort_state.target_effort, 2.5);

    ASSERT_TRUE(world->SetJointControl("robot", "joint1", gobot::PhysicsJointControlMode::Passive, 0.0));
    const gobot::PhysicsJointState& passive_state = world->GetSceneState().robots[0].joints[0];
    EXPECT_EQ(passive_state.control_mode, gobot::PhysicsJointControlMode::Passive);
    EXPECT_DOUBLE_EQ(passive_state.target_position, passive_state.position);
    EXPECT_DOUBLE_EQ(passive_state.target_velocity, 0.0);
    EXPECT_DOUBLE_EQ(passive_state.target_effort, 0.0);

    EXPECT_FALSE(world->SetJointControl("robot", "missing", gobot::PhysicsJointControlMode::Position, 0.0));
    EXPECT_FALSE(world->GetLastError().empty());

    gobot::Object::Delete(robot);
}

TEST(TestPhysicsServer, mujoco_world_reports_unavailable_when_not_built) {
    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);

#ifndef GOBOT_HAS_MUJOCO
    EXPECT_FALSE(world.IsValid());
    const gobot::PhysicsBackendInfo info =
            physics_server.GetBackendInfo(gobot::PhysicsBackendType::MuJoCoCpu);
    EXPECT_FALSE(info.available);
    EXPECT_FALSE(info.status.empty());
#else
    ASSERT_TRUE(world.IsValid());
    EXPECT_EQ(world->GetBackendType(), gobot::PhysicsBackendType::MuJoCoCpu);
    EXPECT_TRUE(world->IsAvailable());
#endif
}

TEST(TestPhysicsServer, mujoco_compiles_authored_floating_joint) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("free_base_bot");

    auto* floating_joint = gobot::Object::New<gobot::Joint3D>();
    floating_joint->SetName("floating_base_joint");
    floating_joint->SetJointType(gobot::JointType::Floating);
    floating_joint->SetChildLink("base");
    robot->AddChild(floating_joint);

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    floating_joint->AddChild(base);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();
    ASSERT_EQ(world->GetSceneState().robots.size(), 1);
    ASSERT_EQ(world->GetSceneState().robots[0].joints.size(), 1);
    EXPECT_EQ(world->GetSceneState().robots[0].joints[0].joint_name, "floating_base_joint");

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_compiles_standalone_rigid_body_with_internal_free_joint) {
#ifdef GOBOT_HAS_MUJOCO
    auto* body = gobot::Object::New<gobot::RigidBody3D>();
    body->SetName("fixture");
    body->SetMass(0.5);
    body->SetInertiaDiagonal({0.1, 0.1, 0.1});
    auto* collision = gobot::Object::New<gobot::CollisionShape3D>();
    collision->SetName("fixture_collision");
    collision->SetShape(gobot::MakeRef<gobot::BoxShape3D>());
    body->AddChild(collision);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world =
            physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, body)) << world->GetLastError();
    const gobot::PhysicsSceneArtifact* artifact = world->GetSceneArtifact();
    ASSERT_NE(artifact, nullptr);
    EXPECT_EQ(artifact->nq, 7);
    EXPECT_EQ(artifact->nv, 6);
    EXPECT_NE(artifact->content.find("fixture_free_joint"), std::string::npos);
    ASSERT_EQ(world->GetSceneState().robots.size(), 1u);
    EXPECT_EQ(world->GetSceneState().robots[0].name, "fixture");
    EXPECT_TRUE(world->GetSceneState().robots[0].joints.empty());
    ASSERT_TRUE(world->ResetLinkState(
            "fixture", "fixture", {0.2, -0.1, 0.8},
            gobot::Quaternion::Identity(), {0.1, 0.2, 0.3},
            {0.4, 0.5, 0.6}));
    const gobot::PhysicsLinkState& state =
            world->GetSceneState().robots[0].links[0];
    EXPECT_TRUE(state.global_transform.translation().isApprox(
            gobot::Vector3(0.2, -0.1, 0.8)));
    EXPECT_TRUE(state.linear_velocity.isApprox(gobot::Vector3(0.1, 0.2, 0.3)));
    EXPECT_TRUE(state.angular_velocity.isApprox(gobot::Vector3(0.4, 0.5, 0.6)));

    gobot::Object::Delete(body);
#endif
}

TEST(TestPhysicsServer, mujoco_exposes_backend_neutral_batch_robot_state) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("batch_robot");

    auto* floating_joint = gobot::Object::New<gobot::Joint3D>();
    floating_joint->SetName("floating_base_joint");
    floating_joint->SetJointType(gobot::JointType::Floating);
    floating_joint->SetChildLink("base");
    robot->AddChild(floating_joint);

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetMass(1.0);
    base->SetInertiaDiagonal({0.01, 0.01, 0.01});
    floating_joint->AddChild(base);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(3)) << world->GetLastError();

    gobot::PhysicsRobotBatchStepRequest request;
    request.robot_name = "batch_robot";
    request.base_link = "base";
    request.link_names = {"base"};
    request.ticks = 2;
    request.worker_count = 2;
    gobot::PhysicsRobotBatchStepResult arrays;
    ASSERT_TRUE(world->StepRobotBatch(request, arrays)) << world->GetLastError();
    EXPECT_EQ(arrays.environment_count, 3);
    EXPECT_EQ(arrays.robot_name, "batch_robot");
    EXPECT_EQ(arrays.base_link, "base");
    ASSERT_EQ(arrays.base_position.size(), 9);
    ASSERT_EQ(arrays.base_quaternion.size(), 12);
    ASSERT_EQ(arrays.link_position.size(), 9);
    for (gobot::RealType value : arrays.base_position) {
        EXPECT_TRUE(std::isfinite(value));
    }

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_batch_paths_reject_invalid_dt_and_report_native_reset) {
#ifdef GOBOT_HAS_MUJOCO
    auto* body = gobot::Node::New<gobot::RigidBody3D>();
    body->SetName("body");
    body->SetMass(1);
    body->SetInertiaDiagonal({0.01, 0.01, 0.01});
    auto world = gobot::PhysicsServer::CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, body)) << world->GetLastError();
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(2));
    gobot::PhysicsRobotBatchStepRequest request;
    request.robot_name = "body";
    request.base_link = "body";
    request.link_names = {"body"};
    request.ticks = 4;
    request.worker_count = 2;
    gobot::PhysicsRobotBatchStepResult arrays;
    const auto settings = world->GetSettings();
    for (gobot::RealType dt : {gobot::RealType(0), gobot::RealType(-1),
            std::numeric_limits<gobot::RealType>::quiet_NaN(),
            std::numeric_limits<gobot::RealType>::infinity()}) {
        EXPECT_FALSE(world->StepEnvironment(0, dt));
        EXPECT_FALSE(world->StepEnvironmentBatch(dt, 4, 2));
        auto invalid_settings = settings;
        invalid_settings.fixed_time_step = dt;
        world->SetSettings(invalid_settings);
        EXPECT_FALSE(world->StepRobotBatch(request, arrays));
        EXPECT_NE(world->GetLastError().find("finite and positive"), std::string::npos);
        world->SetSettings(settings);
    }
    for (int path = 0; path < 3; ++path) {
        world->Reset();
        world->ClearExternalForces();
        if (path < 2) {
            ASSERT_TRUE(world->SetLinkExternalForce("body", "body", gobot::Vector3::Zero(),
                    gobot::Vector3::Constant(1e30)));
            if (path == 0) {
                EXPECT_FALSE(world->StepEnvironment(0, settings.fixed_time_step));
            } else {
                EXPECT_FALSE(world->StepEnvironmentBatch(settings.fixed_time_step, 4, 2));
            }
        } else {
            request.external_wrench_link = "body";
            request.external_force.assign(6, 1e30);
            EXPECT_FALSE(world->StepRobotBatch(request, arrays));
        }
        EXPECT_NE(world->GetLastError().find("reset or produced invalid state"), std::string::npos);
    }
    world->ClearExternalForces();
    world->Reset();
    request.external_force.clear();
    ASSERT_TRUE(world->StepRobotBatch(request, arrays)) << world->GetLastError();
    gobot::Node::Delete(body);
#endif
}

TEST(TestPhysicsServer, mujoco_environment_batch_matches_single_ticks_for_software_pd_and_actual_dt) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("pd_parity_robot");

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetMass(5.0);
    base->SetInertiaDiagonal({1.0, 1.0, 1.0});
    robot->AddChild(base);

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("hinge");
    joint->SetJointType(gobot::JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("tip");
    joint->SetAxis({0.0, 0.0, 1.0});
    joint->SetLowerLimit(-1.5);
    joint->SetUpperLimit(1.5);
    joint->SetEffortLimit(100.0);
    base->AddChild(joint);

    auto* tip = gobot::Object::New<gobot::Link3D>();
    tip->SetName("tip");
    tip->SetMass(1.0);
    tip->SetCenterOfMass({0.3, 0.0, 0.0});
    tip->SetInertiaDiagonal({0.01, 0.05, 0.05});
    joint->AddChild(tip);

    constexpr gobot::RealType step_delta_time = 0.002;
    constexpr std::uint64_t tick_count = 25;
    constexpr std::size_t environment_count = 2;

    gobot::PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.02;
    settings.gravity = gobot::Vector3::Zero();
    settings.default_joint_gains.position_stiffness = 8.0;
    settings.default_joint_gains.velocity_damping = 0.5;
    settings.default_joint_gains.integral_gain = 30.0;
    settings.default_joint_gains.integral_limit = 1.0;
    gobot::PhysicsWorldSettings actual_dt_settings = settings;
    actual_dt_settings.fixed_time_step = step_delta_time;

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> batch_world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    gobot::Ref<gobot::PhysicsWorld> single_world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    gobot::Ref<gobot::PhysicsWorld> actual_dt_reference_world =
            physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, actual_dt_settings);
    ASSERT_TRUE(BuildWorldFromScene(batch_world, robot)) << batch_world->GetLastError();
    ASSERT_TRUE(BuildWorldFromScene(single_world, robot)) << single_world->GetLastError();
    ASSERT_TRUE(BuildWorldFromScene(actual_dt_reference_world, robot))
            << actual_dt_reference_world->GetLastError();
    ASSERT_TRUE(batch_world->ConfigureEnvironmentBatch(environment_count)) << batch_world->GetLastError();
    ASSERT_TRUE(single_world->ConfigureEnvironmentBatch(environment_count)) << single_world->GetLastError();
    ASSERT_TRUE(actual_dt_reference_world->ConfigureEnvironmentBatch(environment_count))
            << actual_dt_reference_world->GetLastError();

    const std::array<gobot::RealType, environment_count> targets{0.75, -0.4};
    for (std::size_t environment_index = 0; environment_index < environment_count; ++environment_index) {
        for (const gobot::Ref<gobot::PhysicsWorld>& world :
             {batch_world, single_world, actual_dt_reference_world}) {
            ASSERT_TRUE(world->SetEnvironmentJointControl(environment_index,
                                                          "pd_parity_robot",
                                                          "hinge",
                                                          gobot::PhysicsJointControlMode::Position,
                                                          targets[environment_index]))
                    << world->GetLastError();
        }
    }

    ASSERT_TRUE(batch_world->StepEnvironmentBatch(step_delta_time, tick_count, 2))
            << batch_world->GetLastError();
    for (std::uint64_t tick = 0; tick < tick_count; ++tick) {
        for (std::size_t environment_index = 0; environment_index < environment_count; ++environment_index) {
            ASSERT_TRUE(single_world->StepEnvironment(environment_index, step_delta_time))
                    << single_world->GetLastError();
            ASSERT_TRUE(actual_dt_reference_world->StepEnvironment(environment_index, step_delta_time))
                    << actual_dt_reference_world->GetLastError();
        }
    }

    for (std::size_t environment_index = 0; environment_index < environment_count; ++environment_index) {
        const gobot::PhysicsSceneState* batch_state = batch_world->GetEnvironmentState(environment_index);
        const gobot::PhysicsSceneState* single_state = single_world->GetEnvironmentState(environment_index);
        const gobot::PhysicsSceneState* actual_dt_state =
                actual_dt_reference_world->GetEnvironmentState(environment_index);
        ASSERT_NE(batch_state, nullptr);
        ASSERT_NE(single_state, nullptr);
        ASSERT_NE(actual_dt_state, nullptr);
        ASSERT_EQ(batch_state->robots[0].joints.size(), 1);
        const gobot::PhysicsJointState& batch_joint = batch_state->robots[0].joints[0];
        const gobot::PhysicsJointState& single_joint = single_state->robots[0].joints[0];
        const gobot::PhysicsJointState& actual_dt_joint = actual_dt_state->robots[0].joints[0];
        EXPECT_NEAR(batch_joint.position, single_joint.position, 1.0e-10);
        EXPECT_NEAR(batch_joint.velocity, single_joint.velocity, 1.0e-10);
        EXPECT_NEAR(single_joint.position, actual_dt_joint.position, 1.0e-10);
        EXPECT_NEAR(single_joint.velocity, actual_dt_joint.velocity, 1.0e-10);
        EXPECT_GT(std::abs(batch_joint.position), 1.0e-6);
    }

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_environment_batch_recomputes_spring_wrench_each_tick) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("spring_parity_robot");

    auto* floating_joint = gobot::Object::New<gobot::Joint3D>();
    floating_joint->SetName("floating_base_joint");
    floating_joint->SetJointType(gobot::JointType::Floating);
    floating_joint->SetChildLink("base");
    robot->AddChild(floating_joint);

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetMass(1.0);
    base->SetInertiaDiagonal({0.05, 0.05, 0.05});
    floating_joint->AddChild(base);

    gobot::PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.01;
    settings.gravity = gobot::Vector3::Zero();
    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> batch_world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    gobot::Ref<gobot::PhysicsWorld> single_world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(batch_world, robot)) << batch_world->GetLastError();
    ASSERT_TRUE(BuildWorldFromScene(single_world, robot)) << single_world->GetLastError();
    ASSERT_TRUE(batch_world->ConfigureEnvironmentBatch(2)) << batch_world->GetLastError();
    ASSERT_TRUE(single_world->ConfigureEnvironmentBatch(2)) << single_world->GetLastError();

    for (const gobot::Ref<gobot::PhysicsWorld>& world : {batch_world, single_world}) {
        ASSERT_TRUE(world->SetLinkSpringForce("spring_parity_robot",
                                              "base",
                                              gobot::Vector3::Zero(),
                                              {0.5, 0.0, 0.0},
                                              {1.0, 0.0, 0.0}))
                << world->GetLastError();
    }

    constexpr gobot::RealType delta_time = 0.004;
    constexpr std::uint64_t tick_count = 40;
    ASSERT_TRUE(batch_world->StepEnvironmentBatch(delta_time, tick_count, 2))
            << batch_world->GetLastError();
    for (std::uint64_t tick = 0; tick < tick_count; ++tick) {
        for (std::size_t environment_index = 0; environment_index < 2; ++environment_index) {
            ASSERT_TRUE(single_world->StepEnvironment(environment_index, delta_time))
                    << single_world->GetLastError();
        }
    }

    for (std::size_t environment_index = 0; environment_index < 2; ++environment_index) {
        const gobot::PhysicsSceneState* batch_state = batch_world->GetEnvironmentState(environment_index);
        const gobot::PhysicsSceneState* single_state = single_world->GetEnvironmentState(environment_index);
        ASSERT_NE(batch_state, nullptr);
        ASSERT_NE(single_state, nullptr);
        ASSERT_EQ(batch_state->robots[0].links.size(), 1);
        const gobot::PhysicsLinkState& batch_link = batch_state->robots[0].links[0];
        const gobot::PhysicsLinkState& single_link = single_state->robots[0].links[0];
        EXPECT_TRUE(batch_link.global_transform.matrix().isApprox(
                single_link.global_transform.matrix(), 1.0e-10));
        EXPECT_TRUE(batch_link.linear_velocity.isApprox(single_link.linear_velocity, 1.0e-10));
        EXPECT_TRUE(batch_link.angular_velocity.isApprox(single_link.angular_velocity, 1.0e-10));
        EXPECT_GT(batch_link.global_transform.translation().x(), 1.0e-3);
    }

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_sets_floating_link_velocity_per_environment) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("velocity_robot");

    auto* floating_joint = gobot::Object::New<gobot::Joint3D>();
    floating_joint->SetName("floating_base_joint");
    floating_joint->SetJointType(gobot::JointType::Floating);
    floating_joint->SetChildLink("base");
    robot->AddChild(floating_joint);

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetMass(1.0);
    base->SetInertiaDiagonal({0.01, 0.01, 0.01});
    floating_joint->AddChild(base);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(2)) << world->GetLastError();

    ASSERT_TRUE(world->WriteEnvironmentLinkVelocity(
            1,
            "velocity_robot",
            "base",
            {1.0, -2.0, 3.0},
            {0.1, -0.2, 0.3})) << world->GetLastError();

    gobot::PhysicsRobotBatchStepRequest request;
    request.robot_name = "velocity_robot";
    request.base_link = "base";
    request.link_names = {"base"};
    request.ticks = 0;
    gobot::PhysicsRobotBatchStepResult arrays;
    ASSERT_TRUE(world->StepRobotBatch(request, arrays)) << world->GetLastError();
    ASSERT_EQ(arrays.base_linear_velocity.size(), 6);
    ASSERT_EQ(arrays.base_angular_velocity.size(), 6);
    EXPECT_NEAR(arrays.base_linear_velocity[0], 0.0, 1.0e-6);
    EXPECT_NEAR(arrays.base_linear_velocity[1], 0.0, 1.0e-6);
    EXPECT_NEAR(arrays.base_linear_velocity[2], 0.0, 1.0e-6);
    EXPECT_NEAR(arrays.base_linear_velocity[3], 1.0, 1.0e-6);
    EXPECT_NEAR(arrays.base_linear_velocity[4], -2.0, 1.0e-6);
    EXPECT_NEAR(arrays.base_linear_velocity[5], 3.0, 1.0e-6);
    EXPECT_NEAR(arrays.base_angular_velocity[3], 0.1, 1.0e-6);
    EXPECT_NEAR(arrays.base_angular_velocity[4], -0.2, 1.0e-6);
    EXPECT_NEAR(arrays.base_angular_velocity[5], 0.3, 1.0e-6);

    const gobot::Quaternion rotated_base(
            gobot::AngleAxis(0.5 * std::acos(-1.0), gobot::Vector3::UnitZ()));
    gobot::PhysicsEnvironmentRobotResetState reset_state;
    reset_state.environment_index = 1;
    reset_state.robot_name = "velocity_robot";
    reset_state.base_link_name = "base";
    reset_state.base_orientation = rotated_base;
    reset_state.base_angular_velocity = {0.4, 0.5, -0.6};
    ASSERT_TRUE(world->ResetEnvironmentRobotStates({reset_state})) << world->GetLastError();
    request.ticks = 0;
    ASSERT_TRUE(world->StepRobotBatch(request, arrays)) << world->GetLastError();
    EXPECT_NEAR(arrays.base_angular_velocity[3], 0.4, 1.0e-6);
    EXPECT_NEAR(arrays.base_angular_velocity[4], 0.5, 1.0e-6);
    EXPECT_NEAR(arrays.base_angular_velocity[5], -0.6, 1.0e-6);

    ASSERT_TRUE(world->WriteEnvironmentLinkVelocity(
            1,
            "velocity_robot",
            "base",
            {1.0, -2.0, 3.0},
            {-0.7, 0.8, 0.9})) << world->GetLastError();
    ASSERT_TRUE(world->StepRobotBatch(request, arrays)) << world->GetLastError();
    EXPECT_NEAR(arrays.base_angular_velocity[3], -0.7, 1.0e-6);
    EXPECT_NEAR(arrays.base_angular_velocity[4], 0.8, 1.0e-6);
    EXPECT_NEAR(arrays.base_angular_velocity[5], 0.9, 1.0e-6);

    request.ticks = 1;
    ASSERT_TRUE(world->StepRobotBatch(request, arrays)) << world->GetLastError();
    const gobot::RealType pre_forward_x = arrays.base_position[3];
    request.ticks = 0;
    ASSERT_TRUE(world->StepRobotBatch(request, arrays)) << world->GetLastError();
    EXPECT_GT(arrays.base_position[3], pre_forward_x);

    EXPECT_FALSE(world->WriteEnvironmentLinkVelocity(
            1,
            "velocity_robot",
            "missing",
            gobot::Vector3::Zero(),
            gobot::Vector3::Zero()));
    EXPECT_FALSE(world->GetLastError().empty());

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_batch_step_applies_named_link_overrides_and_wrenches) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("override_robot");

    auto* floating_joint = gobot::Object::New<gobot::Joint3D>();
    floating_joint->SetName("floating_base_joint");
    floating_joint->SetJointType(gobot::JointType::Floating);
    floating_joint->SetChildLink("base");
    robot->AddChild(floating_joint);

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetMass(1.0);
    base->SetInertiaDiagonal({0.01, 0.01, 0.01});
    floating_joint->AddChild(base);

    gobot::PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.01;
    settings.gravity = gobot::Vector3::Zero();
    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(2)) << world->GetLastError();

    gobot::PhysicsRobotBatchStepRequest request;
    request.robot_name = "override_robot";
    request.base_link = "base";
    request.link_names = {"base"};
    request.override_link_names = {"base"};
    request.link_mass_delta = {0.0, 1.0};
    request.link_center_of_mass_offset = {0.0, 0.0, 0.0,
                                          0.0, 0.0, 0.0};
    request.external_wrench_link = "base";
    request.external_force = {1.0, 0.0, 0.0,
                              1.0, 0.0, 0.0};
    request.external_torque.assign(6, 0.0);
    request.ticks = 10;
    request.worker_count = 2;

    gobot::PhysicsRobotBatchStepResult arrays;
    ASSERT_TRUE(world->StepRobotBatch(request, arrays)) << world->GetLastError();
    ASSERT_EQ(arrays.base_linear_velocity.size(), 6);
    const gobot::RealType unit_mass_velocity = arrays.base_linear_velocity[0];
    const gobot::RealType double_mass_velocity = arrays.base_linear_velocity[3];
    EXPECT_GT(unit_mass_velocity, 0.0);
    EXPECT_GT(double_mass_velocity, 0.0);
    EXPECT_NEAR(unit_mass_velocity / double_mass_velocity, 2.0, 0.05);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_batch_step_accepts_zero_pd_gains_and_rejects_invalid_gains) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("gain_robot");

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetMass(10.0);
    base->SetInertiaDiagonal({1.0, 1.0, 1.0});
    robot->AddChild(base);

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("hinge");
    joint->SetJointType(gobot::JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("tip");
    joint->SetAxis({0.0, 0.0, 1.0});
    joint->SetLowerLimit(-2.0);
    joint->SetUpperLimit(2.0);
    joint->SetDriveMode(gobot::JointDriveMode::Position);
    joint->SetDriveStiffness(30.0);
    joint->SetDriveDamping(1.0);
    base->AddChild(joint);

    auto* tip = gobot::Object::New<gobot::Link3D>();
    tip->SetName("tip");
    tip->SetMass(1.0);
    tip->SetCenterOfMass({0.2, 0.0, 0.0});
    tip->SetInertiaDiagonal({0.01, 0.05, 0.05});
    joint->AddChild(tip);

    gobot::PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.005;
    settings.gravity = gobot::Vector3::Zero();
    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(2)) << world->GetLastError();

    gobot::PhysicsRobotBatchStepRequest request;
    request.robot_name = "gain_robot";
    request.base_link = "base";
    request.joint_names = {"hinge"};
    request.link_names = {"base", "tip"};
    request.target_positions = {1.0, 1.0};
    request.joint_position_stiffness = {0.0, 30.0};
    request.joint_velocity_damping = {0.0, 1.0};
    request.ticks = 100;

    gobot::PhysicsRobotBatchStepResult arrays;
    ASSERT_TRUE(world->StepRobotBatch(request, arrays)) << world->GetLastError();
    ASSERT_EQ(arrays.joint_position.size(), 2);
    EXPECT_NEAR(arrays.joint_position[0], 0.0, 1.0e-8);
    EXPECT_GT(arrays.joint_position[1], 0.05);

    request.joint_position_stiffness[0] = -1.0;
    EXPECT_FALSE(world->StepRobotBatch(request, arrays));
    EXPECT_NE(world->GetLastError().find("finite and non-negative"), std::string::npos);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_batch_step_reports_named_contact_history) {
#ifdef GOBOT_HAS_MUJOCO
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");
    auto* terrain = gobot::Object::New<gobot::Terrain3D>();
    terrain->SetName("terrain");
    terrain->AddBox({0.0, 0.0, -0.05}, {4.0, 4.0, 0.1});
    root->AddChild(terrain);

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("contact_robot");
    auto* floating_joint = gobot::Object::New<gobot::Joint3D>();
    floating_joint->SetName("floating_base_joint");
    floating_joint->SetJointType(gobot::JointType::Floating);
    floating_joint->SetChildLink("base");
    robot->AddChild(floating_joint);

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetPosition({0.0, 0.0, 0.08});
    base->SetMass(1.0);
    base->SetInertiaDiagonal({0.01, 0.01, 0.01});
    auto* collision = gobot::Object::New<gobot::CollisionShape3D>();
    collision->SetName("base_collision");
    auto shape = gobot::MakeRef<gobot::BoxShape3D>();
    shape->SetSize({0.2, 0.2, 0.2});
    collision->SetShape(shape);
    base->AddChild(collision);
    floating_joint->AddChild(base);
    root->AddChild(robot);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(1)) << world->GetLastError();

    gobot::PhysicsRobotBatchStepRequest request;
    request.robot_name = "contact_robot";
    request.base_link = "base";
    request.link_names = {"base"};
    request.override_shape_names = {"base_collision"};
    request.shape_friction = {0.8, 0.02, 0.001};
    request.shape_friction_enabled = {1};
    request.contact_shape_groups = {{"base_group", {"base_collision"}, 0.0}};
    request.collect_contact_history = true;
    request.ticks = 8;

    gobot::PhysicsRobotBatchStepResult arrays;
    ASSERT_TRUE(world->StepRobotBatch(request, arrays)) << world->GetLastError();
    ASSERT_EQ(arrays.shape_names.size(), 1);
    EXPECT_EQ(arrays.shape_names[0], "base_collision");
    ASSERT_EQ(arrays.shape_paths.size(), 1);
    EXPECT_NE(arrays.shape_paths[0].find("base_collision"), std::string::npos);
    ASSERT_EQ(arrays.shape_stable_ids.size(), 1);
    EXPECT_NE(arrays.shape_stable_ids[0], 0);
    ASSERT_EQ(arrays.link_contact_tick_count.size(), 1);
    EXPECT_GT(arrays.link_contact_tick_count[0], 0);
    ASSERT_EQ(arrays.contact_shape_group_names, std::vector<std::string>{"base_group"});
    ASSERT_EQ(arrays.contact_shape_group_tick_count.size(), 1);
    EXPECT_GT(arrays.contact_shape_group_tick_count[0], 0);
    EXPECT_LE(arrays.contact_shape_group_tick_count[0], request.ticks);
    ASSERT_EQ(arrays.contact_count.size(), 1);
    EXPECT_GT(arrays.contact_count[0], 0);
    ASSERT_GE(arrays.contact_shape_index.size(), 2);
    EXPECT_TRUE(arrays.contact_shape_index[0] == 0 || arrays.contact_shape_index[1] == 0);
    ASSERT_GE(arrays.contact_force.size(), 3);
    ASSERT_GE(arrays.contact_tangent_force.size(), 3);
    ASSERT_GE(arrays.contact_torque.size(), 3);
    ASSERT_GE(arrays.contact_normal.size(), 3);
    ASSERT_GE(arrays.contact_normal_force.size(), 1);
    ASSERT_GE(arrays.contact_normal_impulse.size(), 1);
    const gobot::Vector3 contact_force(
            arrays.contact_force[0], arrays.contact_force[1], arrays.contact_force[2]);
    const gobot::Vector3 contact_normal(
            arrays.contact_normal[0], arrays.contact_normal[1], arrays.contact_normal[2]);
    const gobot::Vector3 tangent_force(
            arrays.contact_tangent_force[0],
            arrays.contact_tangent_force[1],
            arrays.contact_tangent_force[2]);
    const gobot::Vector3 contact_torque(
            arrays.contact_torque[0], arrays.contact_torque[1], arrays.contact_torque[2]);
    EXPECT_TRUE(contact_force.allFinite());
    EXPECT_TRUE(contact_torque.allFinite());
    EXPECT_GT(arrays.contact_normal_force[0], 0.0);
    EXPECT_NEAR(tangent_force.dot(contact_normal), 0.0, 1.0e-8);
    EXPECT_TRUE(tangent_force.isApprox(
            contact_force - contact_normal * arrays.contact_normal_force[0],
            1.0e-8));
    EXPECT_NEAR(
            arrays.contact_normal_impulse[0],
            arrays.contact_normal_force[0] * world->GetSettings().fixed_time_step,
            1.0e-10);

    const gobot::PhysicsSceneState* runtime_state = world->GetEnvironmentState(0);
    ASSERT_NE(runtime_state, nullptr);
    const auto runtime_contact = std::ranges::find_if(
            runtime_state->contacts,
            [](const gobot::PhysicsContactState& contact) {
                return contact.shape_name == "base_collision";
            });
    ASSERT_NE(runtime_contact, runtime_state->contacts.end());
    EXPECT_NE(runtime_contact->shape_stable_id, 0);
    EXPECT_NE(runtime_contact->other_shape_stable_id, 0);
    EXPECT_NE(runtime_contact->shape_path.find("base_collision"), std::string::npos);
    EXPECT_NE(runtime_contact->other_shape_path.find("terrain"), std::string::npos);
    EXPECT_NE(runtime_contact->other_shape_name.find("gobot_terrain_box_"),
              std::string::npos);

    gobot::Object::Delete(root);
#endif
}

TEST(TestPhysicsServer, mujoco_authored_sensor_nodes_produce_runtime_values) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("sensor_bot");

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetMass(1.0);
    base->SetCenterOfMass({0.0, 0.0, 0.0});
    base->SetInertiaDiagonal({0.01, 0.01, 0.01});

    auto* imu = gobot::Object::New<gobot::IMUSensor3D>();
    imu->SetName("imu");
    imu->SetPosition({0.0, 0.0, 0.0});
    base->AddChild(imu);

    auto* angular_momentum = gobot::Object::New<gobot::AngularMomentumSensor3D>();
    angular_momentum->SetName("root_angmom");
    base->AddChild(angular_momentum);

    auto* contact = gobot::Object::New<gobot::ContactSensor3D>();
    contact->SetName("contact");
    contact->SetRadius(0.05);
    contact->SetPosition({0.0, 0.0, 0.0});
    base->AddChild(contact);
    robot->AddChild(base);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();
    world->Step(0.002);

    const gobot::PhysicsSceneState& state = world->GetSceneState();
    ASSERT_EQ(state.robots.size(), 1);
    ASSERT_EQ(state.robots[0].sensors.size(), 3);
    EXPECT_EQ(state.total_sensor_count, 3);

    const gobot::PhysicsSensorState& imu_state = state.robots[0].sensors[0];
    EXPECT_EQ(imu_state.type, gobot::PhysicsSensorType::IMU);
    ASSERT_EQ(imu_state.values.size(), 13);
    for (gobot::RealType value : imu_state.values) {
        EXPECT_TRUE(std::isfinite(value));
    }
    EXPECT_GT(imu_state.timestamp, 0.0);

    const gobot::PhysicsSensorState& angular_momentum_state = state.robots[0].sensors[1];
    EXPECT_EQ(angular_momentum_state.type, gobot::PhysicsSensorType::AngularMomentum);
    ASSERT_EQ(angular_momentum_state.values.size(), 3);
    for (gobot::RealType value : angular_momentum_state.values) {
        EXPECT_TRUE(std::isfinite(value));
    }
    EXPECT_GT(angular_momentum_state.timestamp, 0.0);

    const gobot::PhysicsSensorState& contact_state = state.robots[0].sensors[2];
    EXPECT_EQ(contact_state.type, gobot::PhysicsSensorType::Contact);
    ASSERT_EQ(contact_state.values.size(), 1);
    EXPECT_TRUE(std::isfinite(contact_state.values[0]));
    EXPECT_GT(contact_state.timestamp, 0.0);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_compiles_robot_and_loose_convex_mesh_shapes) {
#ifdef GOBOT_HAS_MUJOCO
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    auto mesh = CreateTetrahedronMesh();
    auto convex_shape = gobot::MakeRef<gobot::ConvexMeshShape3D>();
    convex_shape->SetMesh(mesh);

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("mesh_robot");
    auto* link = gobot::Object::New<gobot::Link3D>();
    link->SetName("base");
    link->SetPosition({1.0, 2.0, 3.0});
    link->SetMass(1.0);
    link->SetCenterOfMass({0.1, 0.1, 0.1});
    link->SetInertiaDiagonal({0.1, 0.1, 0.1});
    auto* robot_collision = gobot::Object::New<gobot::CollisionShape3D>();
    robot_collision->SetName("robot_convex");
    robot_collision->SetPosition({0.1, 0.2, 0.3});
    auto robot_material = gobot::MakeRef<gobot::PhysicsMaterial3D>();
    robot_material->SetSlidingFriction(0.7);
    robot_material->SetTorsionalFriction(0.02);
    robot_material->SetRollingFriction(0.003);
    robot_collision->SetPhysicsMaterial(robot_material);
    robot_collision->SetContactOffset(0.01);
    robot_collision->SetRestOffset(0.008);
    robot_collision->SetShape(convex_shape);
    link->AddChild(robot_collision);
    robot->AddChild(link);
    root->AddChild(robot);

    auto* loose_collision = gobot::Object::New<gobot::CollisionShape3D>();
    loose_collision->SetName("loose_convex");
    loose_collision->SetPosition({-2.0, 0.0, 0.0});
    loose_collision->SetShape(convex_shape);
    root->AddChild(loose_collision);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();

    const gobot::PhysicsSceneArtifact* artifact = world->GetSceneArtifact();
    ASSERT_NE(artifact, nullptr);
    EXPECT_EQ(artifact->ngeom, 2);
    EXPECT_EQ(CountOccurrences(artifact->content, "<mesh name="), 2);
    EXPECT_EQ(CountOccurrences(artifact->content, "type=\"mesh\""), 2);
    EXPECT_NE(artifact->content.find("vertex=\""), std::string::npos);
    EXPECT_NE(artifact->content.find("face=\""), std::string::npos);
    EXPECT_NE(artifact->content.find("name=\"mesh_robot_robot_convex_mesh\""),
              std::string::npos);
    EXPECT_NE(artifact->content.find("mesh=\"mesh_robot_robot_convex_mesh\""),
              std::string::npos);
    EXPECT_NE(artifact->content.find("name=\"loose_convex_mesh\""),
              std::string::npos);
    EXPECT_NE(artifact->content.find("mesh=\"loose_convex_mesh\""),
              std::string::npos);

    gobot::Object::Delete(root);
#endif
}

TEST(TestPhysicsServer, mujoco_authored_terrain_compiles) {
#ifdef GOBOT_HAS_MUJOCO
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    auto* terrain = gobot::Object::New<gobot::Terrain3D>();
    terrain->SetName("terrain");
    terrain->AddBox({0.0, 0.0, -0.5}, {4.0, 4.0, 1.0});

    gobot::TerrainHeightField heightfield;
    heightfield.center = {3.0, 0.0, 0.0};
    heightfield.size = {2.0, 2.0};
    heightfield.rows = 3;
    heightfield.cols = 3;
    heightfield.heights = {0.0, 0.1, 0.0, 0.2, 0.3, 0.2, 0.0, 0.1, 0.0};
    terrain->AddHeightField(heightfield);
    root->AddChild(terrain);

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("terrain_bot");
    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetMass(1.0);
    base->SetCenterOfMass({0.0, 0.0, 0.0});
    base->SetInertiaDiagonal({0.01, 0.01, 0.01});
    robot->AddChild(base);
    root->AddChild(robot);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();
    world->Step(0.002);
    EXPECT_EQ(world->GetSceneSnapshot().total_terrain_count, 1);
    EXPECT_EQ(world->GetSceneSnapshot().terrains[0].heightfields.size(), 1);

    const gobot::PhysicsSceneArtifact* artifact = world->GetSceneArtifact();
    ASSERT_NE(artifact, nullptr);
    EXPECT_EQ(artifact->schema_version, gobot::MuJoCoSceneCompiler::kArtifactSchemaVersion);
    EXPECT_EQ(artifact->backend, gobot::PhysicsBackendType::MuJoCoCpu);
    EXPECT_EQ(artifact->format, "mjcf");
    EXPECT_FALSE(artifact->content_digest.empty());
    EXPECT_FALSE(artifact->backend_version.empty());
    EXPECT_NE(artifact->content.find("<hfield"), std::string::npos);
    EXPECT_NE(artifact->content.find("elevation="), std::string::npos);
    EXPECT_EQ(artifact->nhfield, 1);
    ASSERT_EQ(artifact->robot_names, std::vector<std::string>{"terrain_bot"});
    ASSERT_EQ(artifact->robot_prefixes, std::vector<std::string>{"terrain_bot_"});
    ASSERT_EQ(artifact->terrain_geom_groups, std::vector<std::int32_t>{5});

    gobot::PhysicsSceneArtifact recompiled_artifact;
    std::string compile_error;
    ASSERT_TRUE(gobot::PhysicsServer::CompileSceneArtifact(
            gobot::PhysicsBackendType::MuJoCoCpu,
            world->GetSceneSnapshot(),
            world->GetSettings(),
            &recompiled_artifact,
            &compile_error)) << compile_error;
    EXPECT_EQ(recompiled_artifact.content_digest, artifact->content_digest);
    EXPECT_EQ(recompiled_artifact.content, artifact->content);
    EXPECT_EQ(recompiled_artifact.nq, artifact->nq);
    EXPECT_EQ(recompiled_artifact.nv, artifact->nv);
    EXPECT_EQ(recompiled_artifact.nu, artifact->nu);
    EXPECT_EQ(recompiled_artifact.terrain_geom_groups, artifact->terrain_geom_groups);

    gobot::Object::Delete(root);
#endif
}

TEST(TestPhysicsServer, mujoco_terrain_raycast_ignores_robot_collision_geoms) {
#ifdef GOBOT_HAS_MUJOCO
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    auto* terrain = gobot::Object::New<gobot::Terrain3D>();
    terrain->SetName("terrain");
    terrain->AddBox({0.0, 0.0, -0.05}, {4.0, 4.0, 0.1});
    root->AddChild(terrain);

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("raycast_bot");
    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetPosition({0.0, 0.0, 0.5});
    base->SetMass(1.0);
    base->SetCenterOfMass({0.0, 0.0, 0.0});
    base->SetInertiaDiagonal({0.01, 0.01, 0.01});

    auto* collision = gobot::Object::New<gobot::CollisionShape3D>();
    collision->SetName("base_collision");
    auto shape = gobot::MakeRef<gobot::BoxShape3D>();
    shape->SetSize({0.5, 0.5, 0.5});
    collision->SetShape(shape);
    base->AddChild(collision);
    robot->AddChild(base);
    root->AddChild(robot);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();

    const gobot::PhysicsRaycastHit hit = world->RaycastTerrain({
            {0.0, 0.0, 2.0},
            {0.0, 0.0, -1.0},
            4.0
    });
    ASSERT_TRUE(hit.hit);
    EXPECT_NEAR(hit.point.z(), 0.0, 1.0e-6);
    EXPECT_GT(hit.distance, 1.9);
    EXPECT_NE(hit.terrain_name.find("gobot_terrain_box_0"), std::string::npos);

    gobot::Object::Delete(root);
#endif
}

TEST(TestPhysicsServer, mujoco_heightfield_raycast_uses_visible_heights_not_palette_values) {
#ifdef GOBOT_HAS_MUJOCO
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    auto* terrain = gobot::Object::New<gobot::Terrain3D>();
    terrain->SetName("terrain");

    gobot::TerrainHeightField heightfield;
    heightfield.size = {2.0, 2.0};
    heightfield.rows = 2;
    heightfield.cols = 2;
    heightfield.heights = {0.2, 0.2, 0.2, 0.2};
    heightfield.normalized_elevation = {0.0, 1.0, 0.0, 1.0};
    heightfield.z_offset = -0.1;
    terrain->AddHeightField(heightfield);
    root->AddChild(terrain);

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("hfield_probe_bot");
    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetPosition({4.0, 4.0, 1.0});
    base->SetMass(1.0);
    base->SetCenterOfMass({0.0, 0.0, 0.0});
    base->SetInertiaDiagonal({0.01, 0.01, 0.01});
    robot->AddChild(base);
    root->AddChild(robot);

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();

    const gobot::PhysicsRaycastHit hit = world->RaycastTerrain({
            {0.0, 0.0, 1.0},
            {0.0, 0.0, -1.0},
            2.0
    });
    ASSERT_TRUE(hit.hit);
    EXPECT_NEAR(hit.point.z(), 0.1, 1.0e-5);
    EXPECT_NE(hit.terrain_name.find("hfield"), std::string::npos);

    gobot::Object::Delete(root);
#endif
}

TEST(TestPhysicsServer, mujoco_free_fall_first_step_velocity_matches_analytic_single_and_batch) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("freefall_bot");

    auto* floating = gobot::Object::New<gobot::Joint3D>();
    floating->SetName("floating_base_joint");
    floating->SetJointType(gobot::JointType::Floating);
    floating->SetChildLink("base");
    robot->AddChild(floating);

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetPosition({0.0, 0.0, 2.0});
    base->SetMass(1.0);
    base->SetInertiaDiagonal({0.02, 0.02, 0.02});
    floating->AddChild(base);

    auto* arm_joint = gobot::Object::New<gobot::Joint3D>();
    arm_joint->SetName("arm_fixed");
    arm_joint->SetJointType(gobot::JointType::Fixed);
    arm_joint->SetParentLink("base");
    arm_joint->SetChildLink("arm");
    base->AddChild(arm_joint);

    auto* arm = gobot::Object::New<gobot::Link3D>();
    arm->SetName("arm");
    arm->SetPosition({0.5, 0.0, 0.0});
    arm->SetMass(1.0);
    arm->SetInertiaDiagonal({0.02, 0.02, 0.02});
    arm_joint->AddChild(arm);

    constexpr gobot::RealType dt = 0.01;
    constexpr gobot::RealType gravity_z = -9.81;
    const gobot::RealType expected_vz = gravity_z * dt;

    gobot::PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, gravity_z};
    settings.fixed_time_step = dt;

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> single_world =
            physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    gobot::Ref<gobot::PhysicsWorld> batch_world =
            physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(single_world, robot)) << single_world->GetLastError();
    ASSERT_TRUE(BuildWorldFromScene(batch_world, robot)) << batch_world->GetLastError();
    ASSERT_TRUE(batch_world->ConfigureEnvironmentBatch(1)) << batch_world->GetLastError();

    const gobot::PhysicsStepResult step_result = single_world->Step(dt);
    ASSERT_TRUE(step_result.completed) << step_result.error;
    const auto& single_links = single_world->GetSceneState().robots[0].links;
    ASSERT_EQ(single_links.size(), 2);
    EXPECT_NEAR(single_links[0].linear_velocity.z(), expected_vz, 1.0e-4);
    EXPECT_NEAR(single_links[1].linear_velocity.z(), expected_vz, 1.0e-4);

    // kinematic_readback = false reads pre-integration cvel (expected 0 on first step).
    gobot::PhysicsRobotBatchStepRequest request;
    request.robot_name = "freefall_bot";
    request.base_link = "base";
    request.link_names = {"base", "arm"};
    request.ticks = 1;
    request.worker_count = 1;
    request.kinematic_readback = false;
    gobot::PhysicsRobotBatchStepResult no_refresh_arrays;
    ASSERT_TRUE(batch_world->StepRobotBatch(request, no_refresh_arrays)) << batch_world->GetLastError();
    ASSERT_EQ(no_refresh_arrays.base_linear_velocity.size(), 3);
    ASSERT_EQ(no_refresh_arrays.link_linear_velocity.size(), 6);
    EXPECT_NEAR(no_refresh_arrays.base_linear_velocity[2], 0.0, 1.0e-6);
    EXPECT_NEAR(no_refresh_arrays.link_linear_velocity[5], 0.0, 1.0e-6);

    // kinematic_readback = true refreshes kinematics and matches analytic and single-env.
    ASSERT_TRUE(batch_world->ResetEnvironment(0)) << batch_world->GetLastError();
    request.kinematic_readback = true;
    gobot::PhysicsRobotBatchStepResult refreshed_arrays;
    ASSERT_TRUE(batch_world->StepRobotBatch(request, refreshed_arrays)) << batch_world->GetLastError();
    ASSERT_EQ(refreshed_arrays.base_linear_velocity.size(), 3);
    ASSERT_EQ(refreshed_arrays.link_linear_velocity.size(), 6);
    EXPECT_NEAR(refreshed_arrays.base_linear_velocity[2], expected_vz, 1.0e-4);
    EXPECT_NEAR(refreshed_arrays.link_linear_velocity[2], expected_vz, 1.0e-4);
    EXPECT_NEAR(refreshed_arrays.link_linear_velocity[5], expected_vz, 1.0e-4);
    EXPECT_NEAR(single_links[0].linear_velocity.z(), refreshed_arrays.link_linear_velocity[2], 1.0e-6);
    EXPECT_NEAR(single_links[1].linear_velocity.z(), refreshed_arrays.link_linear_velocity[5], 1.0e-6);

    request.joint_names = {"floating_base_joint"};
    request.target_positions = {1.0};
    EXPECT_FALSE(batch_world->StepRobotBatch(request, refreshed_arrays));
    EXPECT_NE(batch_world->GetLastError().find("scalar position control"), std::string::npos);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_rotating_offset_link_velocity_matches_analytic_single_and_batch) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("rot_bot");

    auto* floating = gobot::Object::New<gobot::Joint3D>();
    floating->SetName("floating_base_joint");
    floating->SetJointType(gobot::JointType::Floating);
    floating->SetChildLink("base");
    robot->AddChild(floating);

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetPosition({0.0, 0.0, 1.0});
    base->SetMass(1.0);
    base->SetInertiaDiagonal({0.05, 0.05, 0.05});
    floating->AddChild(base);

    auto* arm_joint = gobot::Object::New<gobot::Joint3D>();
    arm_joint->SetName("arm_fixed");
    arm_joint->SetJointType(gobot::JointType::Fixed);
    arm_joint->SetParentLink("base");
    arm_joint->SetChildLink("arm");
    base->AddChild(arm_joint);

    auto* arm = gobot::Object::New<gobot::Link3D>();
    arm->SetName("arm");
    arm->SetPosition({0.5, 0.0, 0.0});
    arm->SetMass(2.0);
    arm->SetInertiaDiagonal({0.05, 0.05, 0.05});
    arm_joint->AddChild(arm);

    constexpr gobot::RealType dt = 0.002;
    gobot::PhysicsWorldSettings settings;
    settings.gravity = gobot::Vector3::Zero();
    settings.fixed_time_step = dt;

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> single_world =
            physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    gobot::Ref<gobot::PhysicsWorld> batch_world =
            physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(single_world, robot)) << single_world->GetLastError();
    ASSERT_TRUE(BuildWorldFromScene(batch_world, robot)) << batch_world->GetLastError();
    ASSERT_TRUE(batch_world->ConfigureEnvironmentBatch(1)) << batch_world->GetLastError();

    const gobot::Vector3 init_pos{0.0, 0.0, 1.0};
    const gobot::Vector3 init_lin{0.2, -0.1, 0.05};
    const gobot::Vector3 init_ang{0.0, 0.0, 2.5};
    ASSERT_TRUE(single_world->ResetLinkState(
            "rot_bot", "base", init_pos, gobot::Quaternion::Identity(), init_lin, init_ang));
    ASSERT_TRUE(batch_world->ResetEnvironmentLinkState(
            0, "rot_bot", "base", init_pos, gobot::Quaternion::Identity(), init_lin, init_ang));

    ASSERT_TRUE(single_world->Step(dt).completed);

    gobot::PhysicsRobotBatchStepRequest request;
    request.robot_name = "rot_bot";
    request.base_link = "base";
    request.link_names = {"base", "arm"};
    request.ticks = 1;
    request.worker_count = 1;
    request.kinematic_readback = true;
    gobot::PhysicsRobotBatchStepResult arrays;
    ASSERT_TRUE(batch_world->StepRobotBatch(request, arrays)) << batch_world->GetLastError();

    const auto& links = single_world->GetSceneState().robots[0].links;
    ASSERT_EQ(links.size(), 2);
    const gobot::Vector3 base_pos = links[0].global_transform.translation();
    const gobot::Vector3 arm_pos = links[1].global_transform.translation();
    const gobot::Vector3 omega = links[0].angular_velocity;
    const gobot::Vector3 analytic_arm_vel = links[0].linear_velocity + omega.cross(arm_pos - base_pos);

    EXPECT_TRUE(links[1].linear_velocity.isApprox(analytic_arm_vel, 1.0e-4))
            << "single arm vel=" << links[1].linear_velocity.transpose()
            << " analytic=" << analytic_arm_vel.transpose();

    const gobot::Vector3 batch_base_vel{arrays.link_linear_velocity[0],
                                        arrays.link_linear_velocity[1],
                                        arrays.link_linear_velocity[2]};
    const gobot::Vector3 batch_arm_vel{arrays.link_linear_velocity[3],
                                       arrays.link_linear_velocity[4],
                                       arrays.link_linear_velocity[5]};
    EXPECT_TRUE(links[0].linear_velocity.isApprox(batch_base_vel, 1.0e-5))
            << "single base vel=" << links[0].linear_velocity.transpose()
            << " batch base vel=" << batch_base_vel.transpose();
    EXPECT_TRUE(links[1].linear_velocity.isApprox(batch_arm_vel, 1.0e-5))
            << "single arm vel=" << links[1].linear_velocity.transpose()
            << " batch arm vel=" << batch_arm_vel.transpose();

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_spring_external_force_damping_uses_subtree_com_reference) {
#ifdef GOBOT_HAS_MUJOCO
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("spring_ref_bot");

    auto* floating = gobot::Object::New<gobot::Joint3D>();
    floating->SetName("floating_base_joint");
    floating->SetJointType(gobot::JointType::Floating);
    floating->SetChildLink("base");
    robot->AddChild(floating);

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetPosition({0.0, 0.0, 1.0});
    base->SetMass(1.0);
    base->SetInertiaDiagonal({0.05, 0.05, 0.05});
    floating->AddChild(base);

    auto* arm_joint = gobot::Object::New<gobot::Joint3D>();
    arm_joint->SetName("arm_fixed");
    arm_joint->SetJointType(gobot::JointType::Fixed);
    arm_joint->SetParentLink("base");
    arm_joint->SetChildLink("arm");
    base->AddChild(arm_joint);

    auto* arm = gobot::Object::New<gobot::Link3D>();
    arm->SetName("arm");
    arm->SetPosition({0.8, 0.0, 0.0});
    arm->SetMass(3.0);
    arm->SetInertiaDiagonal({0.05, 0.05, 0.05});
    arm_joint->AddChild(arm);

    constexpr gobot::RealType dt = 0.01;
    gobot::PhysicsWorldSettings settings;
    settings.gravity = gobot::Vector3::Zero();
    settings.fixed_time_step = dt;

    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world =
            physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();

    // Rotate rigidly about the base origin: base origin has zero linear velocity,
    // while subtree_com at (+0.6, 0, 1.0) moves with velocity (0, 1.2, 0).
    ASSERT_TRUE(world->ResetLinkState(
            "spring_ref_bot",
            "base",
            {0.0, 0.0, 1.0},
            gobot::Quaternion::Identity(),
            gobot::Vector3::Zero(),
            {0.0, 0.0, 2.0}));

    // Spring attached at base origin with target equal to base origin:
    // true displacement is 0 and true attachment-point velocity is 0, so wrench must be 0.
    ASSERT_TRUE(world->SetLinkSpringForce(
            "spring_ref_bot",
            "base",
            gobot::Vector3::Zero(),
            {0.0, 0.0, 1.0},
            gobot::Vector3::Zero()));

    ASSERT_TRUE(world->Step(dt).completed);
    const auto& links = world->GetSceneState().robots[0].links;
    ASSERT_EQ(links.size(), 2);
    // Without spurious damping torque, omega_z stays 2.0 rad/s.
    EXPECT_NEAR(links[0].angular_velocity.z(), 2.0, 1.0e-3);
    // Without spurious damping force, system COM velocity stays (0, 1.2, 0).
    const gobot::Vector3 com_velocity =
            (1.0 * links[0].linear_velocity + 3.0 * links[1].linear_velocity) / 4.0;
    EXPECT_NEAR(com_velocity.y(), 1.2, 1.0e-3);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestPhysicsServer, mujoco_actuator_parity_velocity_envelope_motor_only_and_custom_affine) {
#ifdef GOBOT_HAS_MUJOCO
    constexpr gobot::RealType dt = 0.01;
    constexpr std::uint64_t ticks = 5;

    auto make_single_hinge_robot = [](const std::string& name,
                                      gobot::JointDriveMode drive_mode,
                                      gobot::RealType stiffness,
                                      gobot::RealType damping,
                                      gobot::RealType motor_vel_limit,
                                      bool custom_affine) {
        auto* robot = gobot::Object::New<gobot::Robot3D>();
        robot->SetName(name);

        auto* base = gobot::Object::New<gobot::Link3D>();
        base->SetName("base");
        base->SetMass(1.0);
        base->SetInertiaDiagonal({0.05, 0.05, 0.05});
        robot->AddChild(base);

        auto* joint = gobot::Object::New<gobot::Joint3D>();
        joint->SetName("hinge");
        joint->SetJointType(gobot::JointType::Revolute);
        joint->SetParentLink("base");
        joint->SetChildLink("pendulum");
        joint->SetAxis({0.0, 1.0, 0.0});
        joint->SetEffortLimit(100.0);
        joint->SetDriveMode(drive_mode);
        joint->SetDriveStiffness(stiffness);
        joint->SetDriveDamping(damping);
        if (motor_vel_limit > 0.0) {
            auto config = gobot::MakeRef<gobot::JointActuatorConfig>();
            config->SetMotorVelocityLimit(motor_vel_limit);
            joint->SetActuatorConfig(config);
        }
        if (custom_affine) {
            joint->SetAffineActuatorEnabled(true);
            joint->SetAffineActuatorControlGain(15.0);
            joint->SetAffineActuatorForceOffset(4.0);
            joint->SetAffineActuatorPositionGain(-10.0);
            joint->SetAffineActuatorVelocityGain(-1.0);
        }
        base->AddChild(joint);

        auto* pendulum = gobot::Object::New<gobot::Link3D>();
        pendulum->SetName("pendulum");
        pendulum->SetPosition({0.4, 0.0, 0.0});
        pendulum->SetMass(1.0);
        pendulum->SetInertiaDiagonal({0.05, 0.05, 0.05});
        joint->AddChild(pendulum);
        return robot;
    };

    gobot::PhysicsWorldSettings settings;
    settings.gravity = gobot::Vector3::Zero();
    settings.fixed_time_step = dt;
    settings.default_joint_gains.position_stiffness = 30.0;
    settings.default_joint_gains.velocity_damping = 3.0;
    gobot::PhysicsServer physics_server;

    // (a) Velocity-envelope position servo: runtime gain scaling must actually apply,
    // match between single-env and StepRobotBatch over multiple ticks, and restore on Reset.
    {
        auto* env_robot = make_single_hinge_robot(
                "vel_env_bot", gobot::JointDriveMode::Position, 20.0, 2.0, 4.0, false);
        auto* baseline_robot = make_single_hinge_robot(
                "vel_base_bot", gobot::JointDriveMode::Position, 20.0, 2.0, 0.0, false);

        auto single_world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
        auto batch_world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
        auto baseline_world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(BuildWorldFromScene(single_world, env_robot)) << single_world->GetLastError();
        ASSERT_TRUE(BuildWorldFromScene(batch_world, env_robot)) << batch_world->GetLastError();
        ASSERT_TRUE(BuildWorldFromScene(baseline_world, baseline_robot)) << baseline_world->GetLastError();
        ASSERT_TRUE(batch_world->ConfigureEnvironmentBatch(1)) << batch_world->GetLastError();

        ASSERT_TRUE(single_world->ResetJointState("vel_env_bot", "hinge", 0.0, 2.0));
        ASSERT_TRUE(batch_world->ResetEnvironmentJointState(0, "vel_env_bot", "hinge", 0.0, 2.0));
        ASSERT_TRUE(baseline_world->ResetJointState("vel_base_bot", "hinge", 0.0, 2.0));

        ASSERT_TRUE(single_world->SetJointControl(
                "vel_env_bot", "hinge", gobot::PhysicsJointControlMode::Position, 0.8));
        ASSERT_TRUE(baseline_world->SetJointControl(
                "vel_base_bot", "hinge", gobot::PhysicsJointControlMode::Position, 0.8));

        for (std::uint64_t t = 0; t < ticks; ++t) {
            ASSERT_TRUE(single_world->Step(dt).completed);
            ASSERT_TRUE(baseline_world->Step(dt).completed);
        }

        gobot::PhysicsRobotBatchStepRequest request;
        request.robot_name = "vel_env_bot";
        request.base_link = "base";
        request.joint_names = {"hinge"};
        request.target_positions = {0.8};
        request.ticks = ticks;
        request.worker_count = 1;
        request.kinematic_readback = true;
        gobot::PhysicsRobotBatchStepResult arrays;
        ASSERT_TRUE(batch_world->StepRobotBatch(request, arrays)) << batch_world->GetLastError();

        const auto& single_joint = single_world->GetSceneState().robots[0].joints[0];
        const auto& baseline_joint = baseline_world->GetSceneState().robots[0].joints[0];
        EXPECT_LT(std::abs(single_joint.effort), std::abs(baseline_joint.effort) - 0.5);
        EXPECT_NEAR(single_joint.position, arrays.joint_position[0], 1.0e-4);
        EXPECT_NEAR(single_joint.velocity, arrays.joint_velocity[0], 1.0e-4);
        EXPECT_NEAR(single_joint.effort, arrays.joint_effort[0], 1.0e-3);

        // Reset must restore baseline gains (at zero velocity, scale = 1.0 matches baseline).
        single_world->Reset();
        baseline_world->Reset();
        ASSERT_TRUE(single_world->SetJointControl(
                "vel_env_bot", "hinge", gobot::PhysicsJointControlMode::Position, 0.8));
        ASSERT_TRUE(baseline_world->SetJointControl(
                "vel_base_bot", "hinge", gobot::PhysicsJointControlMode::Position, 0.8));
        ASSERT_TRUE(single_world->Step(dt).completed);
        ASSERT_TRUE(baseline_world->Step(dt).completed);
        EXPECT_NEAR(single_world->GetSceneState().robots[0].joints[0].effort,
                    baseline_world->GetSceneState().robots[0].joints[0].effort,
                    1.0e-4);

        // Returning to zero speed must restore full strength without resetting the model.
        request.ticks = 1;
        ASSERT_TRUE(batch_world->ResetEnvironmentJointState(0, "vel_env_bot", "hinge", 0.0, 2.0));
        ASSERT_TRUE(batch_world->StepRobotBatch(request, arrays));
        ASSERT_TRUE(batch_world->ResetEnvironmentJointState(0, "vel_env_bot", "hinge", 0.0, 0.0));
        ASSERT_TRUE(batch_world->StepRobotBatch(request, arrays));
        EXPECT_NEAR(arrays.joint_effort[0], 20.0 * 0.8, 1.0e-4);

        gobot::Object::Delete(env_robot);
        gobot::Object::Delete(baseline_robot);
    }

    // (b) Motor-only joint under Position targets: batch must compute PD feedback torque
    // each tick rather than forwarding target_positions straight into motor.ctrl.
    {
        auto* motor_robot = make_single_hinge_robot(
                "motor_only_bot", gobot::JointDriveMode::Motor, 0.0, 0.0, 0.0, false);

        auto single_world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
        auto batch_world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(BuildWorldFromScene(single_world, motor_robot)) << single_world->GetLastError();
        ASSERT_TRUE(BuildWorldFromScene(batch_world, motor_robot)) << batch_world->GetLastError();
        ASSERT_TRUE(batch_world->ConfigureEnvironmentBatch(1)) << batch_world->GetLastError();

        ASSERT_TRUE(single_world->SetJointControl(
                "motor_only_bot", "hinge", gobot::PhysicsJointControlMode::Position, 0.5));
        for (std::uint64_t t = 0; t < ticks; ++t) {
            ASSERT_TRUE(single_world->Step(dt).completed);
        }

        gobot::PhysicsRobotBatchStepRequest request;
        request.robot_name = "motor_only_bot";
        request.base_link = "base";
        request.joint_names = {"hinge"};
        request.target_positions = {0.5};
        request.ticks = ticks;
        request.worker_count = 1;
        request.kinematic_readback = true;
        gobot::PhysicsRobotBatchStepResult arrays;
        ASSERT_TRUE(batch_world->StepRobotBatch(request, arrays)) << batch_world->GetLastError();

        const auto& single_joint = single_world->GetSceneState().robots[0].joints[0];
        EXPECT_GT(single_joint.effort, 5.0);
        EXPECT_NEAR(single_joint.position, arrays.joint_position[0], 1.0e-4);
        EXPECT_NEAR(single_joint.velocity, arrays.joint_velocity[0], 1.0e-4);
        EXPECT_NEAR(single_joint.effort, arrays.joint_effort[0], 1.0e-3);

        gobot::Object::Delete(motor_robot);
    }

    // Reading state between ticks must preserve command delay and default damping.
    {
        auto* robot = make_single_hinge_robot(
                "delayed", gobot::JointDriveMode::Position, 20.0, 0.0, 0.0, false);
        auto config = gobot::MakeRef<gobot::JointActuatorConfig>();
        config->SetCommandDelaySteps(1);
        auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(robot->GetChild(0)->GetChild(0));
        ASSERT_NE(joint, nullptr);
        joint->SetActuatorConfig(config);
        auto single = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
        auto batch = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(BuildWorldFromScene(single, robot));
        ASSERT_TRUE(BuildWorldFromScene(batch, robot));
        ASSERT_TRUE(batch->ConfigureEnvironmentBatch(1));
        ASSERT_TRUE(single->ResetJointState("delayed", "hinge", 0.0, 1.0));
        ASSERT_TRUE(batch->ResetEnvironmentJointState(0, "delayed", "hinge", 0.0, 1.0));
        ASSERT_TRUE(single->SetJointControl("delayed", "hinge", gobot::PhysicsJointControlMode::Position, 0.5));

        gobot::PhysicsRobotBatchStepRequest request;
        request.robot_name = "delayed";
        request.base_link = "base";
        request.joint_names = {"hinge"};
        request.target_positions = {0.5};
        request.kinematic_readback = true;
        gobot::PhysicsRobotBatchStepResult arrays;
        for (int step = 0; step < 4; ++step) {
            request.ticks = 0;
            ASSERT_TRUE(batch->StepRobotBatch(request, arrays));
            ASSERT_TRUE(batch->StepRobotBatch(request, arrays));
            request.ticks = 1;
            ASSERT_TRUE(batch->StepRobotBatch(request, arrays));
            ASSERT_TRUE(single->Step(dt).completed);
            const auto& state = single->GetSceneState().robots[0].joints[0];
            EXPECT_NEAR(arrays.joint_velocity[0], state.velocity, 1e-5);
            EXPECT_NEAR(arrays.joint_effort[0], state.effort, 1e-4);
        }
        gobot::Object::Delete(robot);
    }

    // (c) Custom FIXED + AFFINE actuator (gain[0]=15, bias={4, -10, -1}) must preserve its force law.
    {
        auto* affine_robot = make_single_hinge_robot(
                "custom_affine_bot", gobot::JointDriveMode::Passive, 0.0, 0.0, 0.0, true);

        auto world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(BuildWorldFromScene(world, affine_robot)) << world->GetLastError();
        ASSERT_TRUE(world->ResetJointState("custom_affine_bot", "hinge", 0.2, 0.0));
        ASSERT_TRUE(world->SetJointControl(
                "custom_affine_bot", "hinge", gobot::PhysicsJointControlMode::Position, 0.5));
        ASSERT_TRUE(world->Step(dt).completed);
        // Expected force = gain[0]*ctrl + bias[0] + bias[1]*q + bias[2]*v
        //                = 15 * 0.5 + 4 + (-10) * 0.2 + 0 = 9.5 Nm.
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, 9.5, 1.0e-3);

        gobot::Object::Delete(affine_robot);
    }
#endif
}

TEST(TestPhysicsServer, tilted_scaled_heightfield_raycast_and_mujoco_sensor_parity) {
#ifdef GOBOT_HAS_MUJOCO
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("root");

    auto* terrain = gobot::Object::New<gobot::Terrain3D>();
    terrain->SetName("tilted_terrain");
    terrain->SetPosition({1.0, -0.5, 0.3});
    terrain->SetEulerDegree({20.0, -15.0, 25.0});
    terrain->SetScale({1.8, 1.4, 1.2});

    gobot::TerrainHeightField heightfield;
    heightfield.size = {4.0, 4.0};
    heightfield.rows = 3;
    heightfield.cols = 3;
    heightfield.heights.assign(9, 0.5);
    heightfield.z_offset = 0.2;
    terrain->AddHeightField(heightfield);
    root->AddChild(terrain);

    const gobot::Affine3 terrain_transform = terrain->GetTransform();
    const gobot::Vector3 plane_point = terrain_transform * gobot::Vector3(0.0, 0.0, 0.7);
    gobot::Vector3 analytic_normal =
            (terrain_transform.linear().inverse().transpose() * gobot::Vector3::UnitZ()).normalized();
    if (analytic_normal.z() < 0.0) {
        analytic_normal = -analytic_normal;
    }
    const gobot::RealType query_x = 1.1;
    const gobot::RealType query_y = -0.4;
    const gobot::RealType analytic_z =
            plane_point.z() -
            (analytic_normal.x() * (query_x - plane_point.x()) +
             analytic_normal.y() * (query_y - plane_point.y())) /
                    analytic_normal.z();

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("sensor_bot");
    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetPosition({query_x, query_y, static_cast<gobot::RealType>(analytic_z + 1.5)});
    base->SetMass(1.0);
    base->SetInertiaDiagonal({0.02, 0.02, 0.02});

    auto* ray_sensor = gobot::Object::New<gobot::RayCastSensor3D>();
    ray_sensor->SetName("down_ray");
    ray_sensor->SetRayDirection({0.0, 0.0, -1.0});
    ray_sensor->SetMaxDistance(6.0);
    base->AddChild(ray_sensor);
    robot->AddChild(base);
    root->AddChild(robot);

    gobot::PhysicsWorldSettings settings;
    settings.gravity = gobot::Vector3::Zero();
    settings.fixed_time_step = 0.01;
    gobot::PhysicsServer physics_server;

    auto null_world = physics_server.CreateWorld(gobot::PhysicsBackendType::Null, settings);
    auto mj_world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(null_world, root)) << null_world->GetLastError();
    ASSERT_TRUE(BuildWorldFromScene(mj_world, root)) << mj_world->GetLastError();
    ASSERT_TRUE(mj_world->ConfigureEnvironmentBatch(1)) << mj_world->GetLastError();

    const gobot::PhysicsRaycastQuery low_ray{
            {query_x, query_y, static_cast<gobot::RealType>(analytic_z + 1.5)},
            {0.0, 0.0, -1.0},
            6.0};
    const gobot::PhysicsRaycastQuery high_ray{
            {query_x, query_y, static_cast<gobot::RealType>(analytic_z + 4.0)},
            {0.0, 0.0, -1.0},
            8.0};

    // Fallback heightfield raycast (Null world) must hit the exact same point and normal from both heights.
    const gobot::PhysicsRaycastHit null_low = null_world->RaycastTerrain(low_ray);
    const gobot::PhysicsRaycastHit null_high = null_world->RaycastTerrain(high_ray);
    ASSERT_TRUE(null_low.hit);
    ASSERT_TRUE(null_high.hit);
    EXPECT_NEAR(null_low.point.x(), query_x, 1.0e-4);
    EXPECT_NEAR(null_low.point.y(), query_y, 1.0e-4);
    EXPECT_NEAR(null_low.point.z(), analytic_z, 1.0e-4);
    EXPECT_TRUE(null_low.point.isApprox(null_high.point, 1.0e-4))
            << "low=" << null_low.point.transpose() << " high=" << null_high.point.transpose();
    EXPECT_TRUE(null_low.normal.isApprox(analytic_normal, 1.0e-4))
            << "got=" << null_low.normal.transpose() << " expected=" << analytic_normal.transpose();
    EXPECT_TRUE(null_high.normal.isApprox(analytic_normal, 1.0e-4));

    // Native MuJoCo raycast must also match the exact same point and normal from both heights.
    const gobot::PhysicsRaycastHit mj_low = mj_world->RaycastTerrain(low_ray);
    const gobot::PhysicsRaycastHit mj_high = mj_world->RaycastTerrain(high_ray);
    ASSERT_TRUE(mj_low.hit);
    ASSERT_TRUE(mj_high.hit);
    EXPECT_NEAR(mj_low.point.z(), analytic_z, 1.0e-3);
    EXPECT_TRUE(mj_low.point.isApprox(mj_high.point, 1.0e-4));
    EXPECT_TRUE(mj_low.normal.isApprox(analytic_normal, 1.0e-3))
            << "mj normal=" << mj_low.normal.transpose() << " expected=" << analytic_normal.transpose();

    // Single-env sensor (fallback) vs batch sensor (native MuJoCo mj_ray) must agree.
    ASSERT_TRUE(mj_world->Step(0.01).completed);
    const auto& single_sensor = mj_world->GetSceneState().robots[0].sensors[0];
    ASSERT_EQ(single_sensor.hits.size(), 1);
    ASSERT_TRUE(single_sensor.hits[0].hit);

    gobot::PhysicsRobotBatchStepRequest request;
    request.robot_name = "sensor_bot";
    request.base_link = "base";
    request.sensor_names = {"down_ray"};
    request.ticks = 0;
    request.worker_count = 1;
    request.kinematic_readback = true;
    gobot::PhysicsRobotBatchStepResult arrays;
    ASSERT_TRUE(mj_world->StepRobotBatch(request, arrays)) << mj_world->GetLastError();
    ASSERT_EQ(arrays.sensor_hit.size(), 1);
    ASSERT_EQ(arrays.sensor_hit[0], 1);
    const gobot::Vector3 batch_hit_point{arrays.sensor_hit_point[0],
                                         arrays.sensor_hit_point[1],
                                         arrays.sensor_hit_point[2]};
    const gobot::Vector3 batch_hit_normal{arrays.sensor_hit_normal[0],
                                          arrays.sensor_hit_normal[1],
                                          arrays.sensor_hit_normal[2]};
    EXPECT_TRUE(single_sensor.hits[0].point.isApprox(batch_hit_point, 1.0e-3))
            << "single=" << single_sensor.hits[0].point.transpose()
            << " batch=" << batch_hit_point.transpose();
    EXPECT_TRUE(single_sensor.hits[0].normal.isApprox(batch_hit_normal, 1.0e-3))
            << "single=" << single_sensor.hits[0].normal.transpose()
            << " batch=" << batch_hit_normal.transpose();

    // A non-coplanar cell distinguishes the two possible tessellations.
    terrain->ClearTerrain();
    terrain->SetTransform(gobot::Affine3::Identity());
    heightfield.size = {2.0, 2.0};
    heightfield.rows = heightfield.cols = 2;
    heightfield.heights = {1.0, 0.0, 0.0, 0.0};
    heightfield.z_offset = 0.0;
    terrain->AddHeightField(heightfield);
    base->SetPosition({0.1, 0.0, 2.0});
    ASSERT_TRUE(BuildWorldFromScene(mj_world, root));
    ASSERT_TRUE(mj_world->ConfigureEnvironmentBatch(1));
    ASSERT_TRUE(mj_world->Step(0.01).completed);
    const auto& hit = mj_world->GetSceneState().robots[0].sensors[0].hits.at(0);
    ASSERT_TRUE(hit.hit);
    ASSERT_TRUE(mj_world->StepRobotBatch(request, arrays));
    ASSERT_EQ(arrays.sensor_hit[0], 1);
    EXPECT_NEAR(hit.point.z(), 0.0, 1e-5);
    EXPECT_NEAR(arrays.sensor_hit_point[2], hit.point.z(), 1e-5);
    EXPECT_TRUE(hit.normal.isApprox(gobot::Vector3::UnitZ(), 1e-5));
    EXPECT_NEAR(arrays.sensor_hit_normal[2], hit.normal.z(), 1e-5);

    gobot::Object::Delete(root);
#endif
}

TEST(TestPhysicsServer, p21a3_local_attachments_and_nested_robot_instance_physics_compile_boundaries) {
    using namespace gobot;

    // Build Arm Robot3D asset: base_link -> arm_joint -> wrist_link
    auto arm_scene = MakeRef<PackedScene>();
    {
        auto* arm = Object::New<Robot3D>();
        arm->SetName("Arm");
        auto* base_link = Object::New<Link3D>();
        base_link->SetName("base_link");
        base_link->SetMass(2.0);
        base_link->SetInertiaDiagonal({0.1, 0.1, 0.1});
        arm->AddChild(base_link);

        auto* arm_joint = Object::New<Joint3D>();
        arm_joint->SetName("arm_joint");
        arm_joint->SetJointType(JointType::Revolute);
        arm_joint->SetParentLink("base_link");
        arm_joint->SetChildLink("wrist_link");
        base_link->AddChild(arm_joint);

        auto* wrist_link = Object::New<Link3D>();
        wrist_link->SetName("wrist_link");
        wrist_link->SetMass(1.0);
        wrist_link->SetInertiaDiagonal({0.05, 0.05, 0.05});
        arm_joint->AddChild(wrist_link);

        ASSERT_TRUE(arm_scene->Pack(arm));
        Object::Delete(arm);
    }

    // Build independent Gripper Robot3D asset: gripper_base -> finger_joint -> finger_link
    auto gripper_scene = MakeRef<PackedScene>();
    {
        auto* gripper = Object::New<Robot3D>();
        gripper->SetName("Gripper");
        auto* gripper_base = Object::New<Link3D>();
        gripper_base->SetName("gripper_base");
        gripper_base->SetMass(0.4);
        gripper_base->SetInertiaDiagonal({0.02, 0.02, 0.02});
        gripper->AddChild(gripper_base);

        auto* finger_joint = Object::New<Joint3D>();
        finger_joint->SetName("finger_joint");
        finger_joint->SetJointType(JointType::Prismatic);
        finger_joint->SetParentLink("gripper_base");
        finger_joint->SetChildLink("finger_link");
        gripper_base->AddChild(finger_joint);

        auto* finger_link = Object::New<Link3D>();
        finger_link->SetName("finger_link");
        finger_link->SetMass(0.1);
        finger_link->SetInertiaDiagonal({0.01, 0.01, 0.01});
        finger_joint->AddChild(finger_link);

        ASSERT_TRUE(gripper_scene->Pack(gripper));
        Object::Delete(gripper);
    }

    // Assemble World with Arm instance + local Camera3D, IMUSensor3D, CollisionShape3D,
    // MeshInstance3D, independent nested Robot3D Gripper, AND one unresolved attachment.
    auto world_scene = MakeRef<PackedScene>();
    {
        auto* world = Object::New<Node3D>();
        world->SetName("World");

        Node* arm_inst = arm_scene->Instantiate();
        ASSERT_NE(arm_inst, nullptr);
        arm_inst->SetSceneInstance(arm_scene);
        world->AddChild(arm_inst);

        Node* wrist = arm_inst->GetNodeOrNull(NodePath("base_link/arm_joint/wrist_link"));
        ASSERT_NE(wrist, nullptr);

        auto* cam = Object::New<Camera3D>();
        cam->SetName("WristCamera");
        wrist->AddChild(cam);

        auto* imu = Object::New<IMUSensor3D>();
        imu->SetName("WristIMU");
        wrist->AddChild(imu);

        auto* collider = Object::New<CollisionShape3D>();
        collider->SetName("WristGuard");
        auto box = MakeRef<BoxShape3D>();
        box->SetSize({0.1, 0.1, 0.1});
        collider->SetShape(box);
        wrist->AddChild(collider);

        auto* visual = Object::New<MeshInstance3D>();
        visual->SetName("WristBracket");
        wrist->AddChild(visual);

        Node* gripper_inst = gripper_scene->Instantiate();
        ASSERT_NE(gripper_inst, nullptr);
        gripper_inst->SetSceneInstance(gripper_scene);
        wrist->AddChild(gripper_inst);

        // Add an unresolved attachment containing a sensor; it must NEVER enter PhysicsSceneCompiler output.
        auto ghost_scene = MakeRef<PackedScene>();
        {
            auto* ghost_imu = Object::New<IMUSensor3D>();
            ghost_imu->SetName("GhostIMU");
            ASSERT_TRUE(ghost_scene->Pack(ghost_imu));
            Object::Delete(ghost_imu);
        }
        UnresolvedInstanceAttachment unresolved;
        unresolved.parent_subpath = NodePath("missing_link");
        unresolved.node_name = "GhostIMU";
        unresolved.node_type = "IMUSensor3D";
        unresolved.reason = UnresolvedAttachmentReason::MissingParent;
        unresolved.subtree = ghost_scene;
        arm_inst->AddUnresolvedInstanceAttachment(std::move(unresolved));

        ASSERT_TRUE(world_scene->Pack(world, PackedScene::PackMode::Authoring));
        Object::Delete(world);
    }

    // Re-instantiate via P2.1a-3 parse-before-instantiate and compile physics snapshot.
    Node* reloaded_world = world_scene->Instantiate();
    ASSERT_NE(reloaded_world, nullptr);

    Node* reloaded_arm = reloaded_world->GetNodeOrNull(NodePath("Arm"));
    ASSERT_NE(reloaded_arm, nullptr);
    ASSERT_EQ(reloaded_arm->GetUnresolvedInstanceAttachments().size(), 1u);

    CompiledPhysicsScene compiled;
    std::string error;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(reloaded_world, &compiled, &error)) << error;

    // P2.1 physics boundary: Arm and locally mounted Robot3D Gripper compile as 2 independent
    // PhysicsRobotSnapshots (no implicit rigid joint between separate Robot3D instances).
    ASSERT_EQ(compiled.snapshot.robots.size(), 2u);

    const PhysicsRobotSnapshot* arm_snap = nullptr;
    const PhysicsRobotSnapshot* gripper_snap = nullptr;
    for (const auto& r : compiled.snapshot.robots) {
        if (r.name == "Arm") arm_snap = &r;
        if (r.name == "Gripper") gripper_snap = &r;
    }
    ASSERT_NE(arm_snap, nullptr);
    ASSERT_NE(gripper_snap, nullptr);

    // Local CollisionShape3D attaches to Arm's wrist_link.
    const PhysicsLinkSnapshot* wrist_snap = nullptr;
    for (const auto& link : arm_snap->links) {
        if (link.name == "wrist_link") {
            wrist_snap = &link;
            break;
        }
    }
    ASSERT_NE(wrist_snap, nullptr);
    ASSERT_EQ(wrist_snap->collision_shapes.size(), 1u);
    EXPECT_EQ(wrist_snap->collision_shapes[0].name, "WristGuard");

    // Local IMUSensor3D attaches to Arm's wrist_link, while unresolved GhostIMU is excluded.
    ASSERT_EQ(arm_snap->sensors.size(), 1u);
    EXPECT_EQ(arm_snap->sensors[0].name, "WristIMU");
    EXPECT_EQ(arm_snap->sensors[0].link_name, "wrist_link");

    // Independent Gripper compiles its own links and joint cleanly.
    ASSERT_EQ(gripper_snap->links.size(), 2u);
    ASSERT_EQ(gripper_snap->joints.size(), 1u);
    EXPECT_EQ(gripper_snap->joints[0].name, "finger_joint");

    Object::Delete(reloaded_world);
}

TEST(TestPhysicsServer, composite_joint_command_gains_legacy_clearing_and_checkpoint_roundtrip) {
    using namespace gobot;
    auto* robot = Object::New<Robot3D>();
    robot->SetName("robot");
    auto* base = Object::New<Link3D>();
    base->SetName("base");
    auto* arm = Object::New<Link3D>();
    arm->SetName("arm");
    auto* joint = Object::New<Joint3D>();
    joint->SetName("joint1");
    joint->SetJointType(JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("arm");
    robot->AddChild(base);
    robot->AddChild(arm);
    robot->AddChild(joint);

    PhysicsServer physics_server;
    Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::Null);
    ASSERT_TRUE(BuildWorldFromScene(world, robot));

    // 1. Set composite command & per-joint gains override.
    JointControllerCommand cmd;
    cmd.mode = PhysicsJointControlMode::Position;
    cmd.target_position = 0.6;
    cmd.target_velocity = -0.4;
    cmd.target_effort = 1.75;
    cmd.compensate_bias = true;
    ASSERT_TRUE(world->SetJointCommand("robot", "joint1", cmd)) << world->GetLastError();

    JointControllerGains gains{250.0, 22.0, 1.5, 4.0};
    ASSERT_TRUE(world->SetJointGains("robot", "joint1", gains)) << world->GetLastError();

    {
        const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
        EXPECT_EQ(js.control_mode, PhysicsJointControlMode::Position);
        EXPECT_NEAR(js.target_position, 0.6, CMP_EPSILON);
        EXPECT_NEAR(js.target_velocity, -0.4, CMP_EPSILON);
        EXPECT_NEAR(js.target_effort, 1.75, CMP_EPSILON);
        EXPECT_TRUE(js.compensate_bias);
        ASSERT_TRUE(js.joint_gains_override.has_value());
        EXPECT_NEAR(js.joint_gains_override->position_stiffness, 250.0, CMP_EPSILON);
        EXPECT_NEAR(js.joint_gains_override->velocity_damping, 22.0, CMP_EPSILON);
        EXPECT_NEAR(js.joint_gains_override->integral_gain, 1.5, CMP_EPSILON);
        EXPECT_NEAR(js.joint_gains_override->integral_limit, 4.0, CMP_EPSILON);
    }

    // 2. Invalid commands / gains must fail atomically without mutating prior state.
    JointControllerCommand bad_cmd = cmd;
    bad_cmd.target_velocity = std::numeric_limits<RealType>::quiet_NaN();
    EXPECT_FALSE(world->SetJointCommand("robot", "joint1", bad_cmd));
    EXPECT_FALSE(world->GetLastError().empty());

    JointControllerGains bad_gains = gains;
    bad_gains.velocity_damping = -1.0;
    EXPECT_FALSE(world->SetJointGains("robot", "joint1", bad_gains));
    EXPECT_FALSE(world->SetEnvironmentJointGains(1, "robot", "joint1", gains));
    EXPECT_FALSE(world->SetEnvironmentJointCommand(1, "robot", "joint1", cmd));
    EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].target_velocity, -0.4, CMP_EPSILON);
    EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].joint_gains_override->velocity_damping, 22.0, CMP_EPSILON);

    // 3. Checkpoint capture + mutate/clear + RestoreCheckpoint must restore composite command and gains.
    const Ref<PhysicsRuntimeCheckpoint> cp = world->CaptureCheckpoint();
    ASSERT_TRUE(cp.IsValid());

    // 4. Legacy SetJointControl must zero stale velocity/effort/compensate_bias for 100% backward compatibility.
    ASSERT_TRUE(world->SetJointControl("robot", "joint1", PhysicsJointControlMode::Position, 0.2));
    {
        const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
        EXPECT_EQ(js.control_mode, PhysicsJointControlMode::Position);
        EXPECT_NEAR(js.target_position, 0.2, CMP_EPSILON);
        EXPECT_DOUBLE_EQ(js.target_velocity, 0.0);
        EXPECT_DOUBLE_EQ(js.target_effort, 0.0);
        EXPECT_FALSE(js.compensate_bias);
        EXPECT_TRUE(js.joint_gains_override.has_value());
    }
    ASSERT_TRUE(world->ClearJointGains("robot", "joint1"));
    EXPECT_FALSE(world->GetSceneState().robots[0].joints[0].joint_gains_override.has_value());

    // 5. RestoreCheckpoint restores composite command & gains override identically.
    ASSERT_TRUE(world->RestoreCheckpoint(cp)) << world->GetLastError();
    {
        const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
        EXPECT_EQ(js.control_mode, PhysicsJointControlMode::Position);
        EXPECT_NEAR(js.target_position, 0.6, CMP_EPSILON);
        EXPECT_NEAR(js.target_velocity, -0.4, CMP_EPSILON);
        EXPECT_NEAR(js.target_effort, 1.75, CMP_EPSILON);
        EXPECT_TRUE(js.compensate_bias);
        ASSERT_TRUE(js.joint_gains_override.has_value());
        EXPECT_NEAR(js.joint_gains_override->position_stiffness, 250.0, CMP_EPSILON);
    }

    // 6. Single-joint ResetJointState clears active command & compensate_bias while preserving gains override.
    ASSERT_TRUE(world->ResetJointState("robot", "joint1", 0.15, -0.25)) << world->GetLastError();
    {
        const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
        EXPECT_NEAR(js.position, 0.15, CMP_EPSILON);
        EXPECT_NEAR(js.velocity, -0.25, CMP_EPSILON);
        EXPECT_EQ(js.control_mode, PhysicsJointControlMode::Passive);
        EXPECT_NEAR(js.target_position, 0.15, CMP_EPSILON);
        EXPECT_DOUBLE_EQ(js.target_velocity, 0.0);
        EXPECT_DOUBLE_EQ(js.target_effort, 0.0);
        EXPECT_FALSE(js.compensate_bias);
        ASSERT_TRUE(js.joint_gains_override.has_value());
        EXPECT_NEAR(js.joint_gains_override->position_stiffness, 250.0, CMP_EPSILON);
    }

    // Re-restore checkpoint before checking full Reset() + RestoreCompatibleState().
    ASSERT_TRUE(world->RestoreCheckpoint(cp)) << world->GetLastError();

    // 7. RestoreCompatibleState preserves compensate_bias and joint_gains_override across compatible rebuild.
    const PhysicsSceneState saved = world->GetSceneState();
    world->Reset();
    EXPECT_FALSE(world->GetSceneState().robots[0].joints[0].compensate_bias);
    EXPECT_FALSE(world->GetSceneState().robots[0].joints[0].joint_gains_override.has_value());
    ASSERT_TRUE(world->RestoreCompatibleState(saved));
    {
        const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
        EXPECT_NEAR(js.target_position, 0.6, CMP_EPSILON);
        EXPECT_NEAR(js.target_velocity, -0.4, CMP_EPSILON);
        EXPECT_NEAR(js.target_effort, 1.75, CMP_EPSILON);
        EXPECT_TRUE(js.compensate_bias);
        ASSERT_TRUE(js.joint_gains_override.has_value());
        EXPECT_NEAR(js.joint_gains_override->position_stiffness, 250.0, CMP_EPSILON);
    }

    Object::Delete(robot);
}

TEST(TestPhysicsServer, mujoco_multi_env_composite_command_gains_isolation_and_checkpoint_roundtrip) {
    using namespace gobot;
    PhysicsServer physics_server;
    if (!physics_server.IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto make_pendulum = [](const char* robot_name) {
        auto* robot = Object::New<Robot3D>();
        robot->SetName(robot_name);
        auto* base = Object::New<Link3D>();
        base->SetName("base");
        robot->AddChild(base);

        auto* joint = Object::New<Joint3D>();
        joint->SetName("hinge");
        joint->SetJointType(JointType::Revolute);
        joint->SetParentLink("base");
        joint->SetChildLink("arm");
        joint->SetAxis({0.0, 1.0, 0.0});
        joint->SetLowerLimit(-3.14);
        joint->SetUpperLimit(3.14);
        joint->SetEffortLimit(5.0);
        joint->SetDriveMode(JointDriveMode::Position);
        joint->SetDriveStiffness(40.0);
        joint->SetDriveDamping(4.0);
        base->AddChild(joint);

        auto* arm = Object::New<Link3D>();
        arm->SetName("arm");
        arm->SetPosition({0.45, 0.0, 0.0});
        arm->SetHasInertial(true);
        arm->SetMass(1.2);
        arm->SetInertiaDiagonal({0.05, 0.05, 0.05});
        joint->AddChild(arm);
        return robot;
    };

    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.002;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.default_joint_gains = {40.0, 4.0, 0.0, 0.0};

    auto* batch_robot = make_pendulum("pendulum");
    auto* legacy_ref_robot = make_pendulum("pendulum");

    Ref<PhysicsWorld> batch_world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    Ref<PhysicsWorld> legacy_ref = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(batch_world, batch_robot)) << batch_world->GetLastError();
    ASSERT_TRUE(BuildWorldFromScene(legacy_ref, legacy_ref_robot)) << legacy_ref->GetLastError();
    ASSERT_TRUE(batch_world->ConfigureEnvironmentBatch(2)) << batch_world->GetLastError();

    // Env 0 stays in pure legacy single-scalar mode; env 1 runs composite command + per-joint gains + bias compensation.
    ASSERT_TRUE(batch_world->SetEnvironmentJointControl(0, "pendulum", "hinge", PhysicsJointControlMode::Position, 0.4))
            << batch_world->GetLastError();
    ASSERT_TRUE(legacy_ref->SetJointControl("pendulum", "hinge", PhysicsJointControlMode::Position, 0.4))
            << legacy_ref->GetLastError();

    JointControllerGains env1_gains{160.0, 14.0, 0.0, 0.0};
    JointControllerCommand env1_cmd;
    env1_cmd.mode = PhysicsJointControlMode::Position;
    env1_cmd.target_position = -0.35;
    env1_cmd.target_velocity = -0.5;
    env1_cmd.target_effort = 0.75;
    env1_cmd.compensate_bias = true;
    ASSERT_TRUE(batch_world->SetEnvironmentJointGains(1, "pendulum", "hinge", env1_gains))
            << batch_world->GetLastError();
    ASSERT_TRUE(batch_world->SetEnvironmentJointCommand(1, "pendulum", "hinge", env1_cmd))
            << batch_world->GetLastError();
    EXPECT_FALSE(batch_world->SetEnvironmentJointCommand(2, "pendulum", "hinge", env1_cmd));
    EXPECT_FALSE(batch_world->SetEnvironmentJointGains(2, "pendulum", "hinge", env1_gains));
    EXPECT_FALSE(batch_world->ClearEnvironmentJointGains(2, "pendulum", "hinge"));

    ASSERT_TRUE(batch_world->StepEnvironmentBatch(0.002, 10, 2)) << batch_world->GetLastError();
    for (int i = 0; i < 10; ++i) {
        ASSERT_TRUE(legacy_ref->Step(0.002).completed) << legacy_ref->GetLastError();
    }

    // Env 0 must remain bit-for-bit identical to the isolated legacy reference world (no cross-env actuator muting).
    {
        const PhysicsJointState& env0 = batch_world->GetEnvironmentState(0)->robots[0].joints[0];
        const PhysicsJointState& ref0 = legacy_ref->GetSceneState().robots[0].joints[0];
        const PhysicsJointState& env1 = batch_world->GetEnvironmentState(1)->robots[0].joints[0];
        EXPECT_FLOAT_EQ(env0.position, ref0.position);
        EXPECT_FLOAT_EQ(env0.velocity, ref0.velocity);
        EXPECT_FLOAT_EQ(env0.effort, ref0.effort);
        EXPECT_FALSE(env0.compensate_bias);
        EXPECT_FALSE(env0.joint_gains_override.has_value());

        EXPECT_TRUE(env1.compensate_bias);
        ASSERT_TRUE(env1.joint_gains_override.has_value());
        EXPECT_NEAR(env1.joint_gains_override->position_stiffness, 160.0, CMP_EPSILON);
        EXPECT_LE(std::abs(env1.effort), 5.0 + 1e-5);
        EXPECT_GT(std::abs(env1.position - env0.position), 1e-3);
    }

    // Capture checkpoint, advance to get expected post-checkpoint rollout, mutate both envs,
    // then test partial RestoreCheckpoint({1}) preserves env 0 while restoring env 1 bit-exactly.
    const Ref<PhysicsRuntimeCheckpoint> cp = batch_world->CaptureCheckpoint();
    ASSERT_TRUE(cp.IsValid());

    ASSERT_TRUE(batch_world->StepEnvironmentBatch(0.002, 5, 2)) << batch_world->GetLastError();
    const PhysicsJointState expected_env1_after_5 = batch_world->GetEnvironmentState(1)->robots[0].joints[0];

    // Mutate both env 0 (new command) and env 1 (clear gains + legacy mode + step).
    ASSERT_TRUE(batch_world->SetEnvironmentJointControl(0, "pendulum", "hinge", PhysicsJointControlMode::Position, -0.8));
    ASSERT_TRUE(batch_world->ClearEnvironmentJointGains(1, "pendulum", "hinge"));
    ASSERT_TRUE(batch_world->SetEnvironmentJointControl(1, "pendulum", "hinge", PhysicsJointControlMode::Position, 0.9));
    ASSERT_TRUE(batch_world->StepEnvironment(1, 0.002));

    ASSERT_TRUE(batch_world->RestoreCheckpoint(cp, {1})) << batch_world->GetLastError();
    // Env 0's post-checkpoint target (-0.8) must NOT be clobbered by partial restore of env 1.
    EXPECT_NEAR(batch_world->GetEnvironmentState(0)->robots[0].joints[0].target_position, -0.8, CMP_EPSILON);
    // Env 1's gains override & compensate_bias must be restored and replay bit-exact over 5 steps.
    ASSERT_TRUE(batch_world->GetEnvironmentState(1)->robots[0].joints[0].joint_gains_override.has_value());
    EXPECT_TRUE(batch_world->GetEnvironmentState(1)->robots[0].joints[0].compensate_bias);
    for (int i = 0; i < 5; ++i) {
        ASSERT_TRUE(batch_world->StepEnvironment(1, 0.002)) << batch_world->GetLastError();
    }
    {
        const PhysicsJointState& replayed_env1 = batch_world->GetEnvironmentState(1)->robots[0].joints[0];
        EXPECT_FLOAT_EQ(replayed_env1.position, expected_env1_after_5.position);
        EXPECT_FLOAT_EQ(replayed_env1.velocity, expected_env1_after_5.velocity);
        EXPECT_FLOAT_EQ(replayed_env1.effort, expected_env1_after_5.effort);
    }

    // ResetEnvironment(1) clears env 1 composite state & restores native actuator gains without affecting env 0.
    ASSERT_TRUE(batch_world->ResetEnvironment(1)) << batch_world->GetLastError();
    EXPECT_FALSE(batch_world->GetEnvironmentState(1)->robots[0].joints[0].compensate_bias);
    EXPECT_FALSE(batch_world->GetEnvironmentState(1)->robots[0].joints[0].joint_gains_override.has_value());
    EXPECT_NEAR(batch_world->GetEnvironmentState(0)->robots[0].joints[0].target_position, -0.8, CMP_EPSILON);

    Object::Delete(batch_robot);
    Object::Delete(legacy_ref_robot);
}

TEST(TestPhysicsServer, mujoco_unified_torque_clamping_across_actuator_topologies_and_motor_envelope) {
    using namespace gobot;
    PhysicsServer physics_server;
    if (!physics_server.IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto build_single_joint_robot = [](JointDriveMode drive_mode,
                                       RealType effort_limit,
                                       RealType drive_stiffness,
                                       RealType drive_damping,
                                       RealType ctrl_limit = 0.0,
                                       RealType motor_stall = 0.0,
                                       RealType motor_vel_limit = 0.0) {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("clamp_bot");
        auto* base = Object::New<Link3D>();
        base->SetName("base");
        robot->AddChild(base);

        auto* joint = Object::New<Joint3D>();
        joint->SetName("hinge");
        joint->SetJointType(JointType::Revolute);
        joint->SetParentLink("base");
        joint->SetChildLink("arm");
        joint->SetAxis({0.0, 1.0, 0.0});
        joint->SetLowerLimit(-3.14);
        joint->SetUpperLimit(3.14);
        joint->SetEffortLimit(effort_limit);
        joint->SetDriveMode(drive_mode);
        joint->SetDriveStiffness(drive_stiffness);
        joint->SetDriveDamping(drive_damping);
        if (ctrl_limit > 0.0) {
            joint->SetControlLowerLimit(-ctrl_limit);
            joint->SetControlUpperLimit(ctrl_limit);
        }
        if (motor_stall > 0.0 || motor_vel_limit > 0.0) {
            auto config = MakeRef<JointActuatorConfig>();
            config->SetMotorStallEffort(motor_stall);
            config->SetMotorVelocityLimit(motor_vel_limit);
            joint->SetActuatorConfig(config);
        }
        base->AddChild(joint);

        auto* arm = Object::New<Link3D>();
        arm->SetName("arm");
        arm->SetPosition({0.5, 0.0, 0.0});
        arm->SetHasInertial(true);
        arm->SetMass(1.5);
        arm->SetInertiaDiagonal({0.06, 0.06, 0.06});
        joint->AddChild(arm);
        return robot;
    };

    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.002;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.default_joint_gains = {50.0, 5.0, 0.0, 0.0};

    // Part 1: Verify actual generalized control force (|qfrc_actuator + qfrc_applied| <= effort_limit)
    // across Passive, Motor, Motor+tight ctrl_range, Position (high native kp+kd), and Velocity (high native kd).
    struct TopologyCase {
        const char* label;
        JointDriveMode mode;
        RealType effort_limit;
        RealType kp;
        RealType kd;
        RealType ctrl_limit;
        RealType expected_cap;
    };
    const std::array<TopologyCase, 5> cases{{
            {"passive", JointDriveMode::Passive, 3.0, 0.0, 0.0, 0.0, 3.0},
            {"motor", JointDriveMode::Motor, 3.0, 0.0, 0.0, 0.0, 3.0},
            {"motor_tight_ctrl", JointDriveMode::Motor, 5.0, 0.0, 0.0, 2.0, 2.0},
            {"position_with_damping", JointDriveMode::Position, 3.0, 200.0, 15.0, 0.0, 3.0},
            {"velocity", JointDriveMode::Velocity, 3.0, 0.0, 60.0, 0.0, 3.0},
    }};

    for (const TopologyCase& tc : cases) {
        SCOPED_TRACE(tc.label);
        auto* robot = build_single_joint_robot(tc.mode, tc.effort_limit, tc.kp, tc.kd, tc.ctrl_limit);
        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();

        // Start off-zero so an unmuted native Position/Velocity actuator would inject huge extra torque.
        ASSERT_TRUE(world->ResetJointState("clamp_bot", "hinge", -0.6, -2.0));
        ASSERT_TRUE(world->SetJointGains("clamp_bot", "hinge", {400.0, 30.0, 0.0, 0.0})) << world->GetLastError();

        JointControllerCommand pos_cmd;
        pos_cmd.mode = PhysicsJointControlMode::Position;
        pos_cmd.target_position = 1.5;
        pos_cmd.target_velocity = 8.0;
        pos_cmd.target_effort = 20.0;
        pos_cmd.compensate_bias = true;
        ASSERT_TRUE(world->SetJointCommand("clamp_bot", "hinge", pos_cmd)) << world->GetLastError();

        for (int step = 0; step < 5; ++step) {
            ASSERT_TRUE(world->Step(0.002).completed) << world->GetLastError();
            const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
            EXPECT_NEAR(js.effort, tc.expected_cap, 1e-4);
            EXPECT_FLOAT_EQ(js.applied_effort, js.effort);
            EXPECT_TRUE(js.effort_saturated);
        }

        // Also check negative saturation.
        pos_cmd.target_position = -2.0;
        pos_cmd.target_velocity = -8.0;
        pos_cmd.target_effort = -20.0;
        ASSERT_TRUE(world->SetJointCommand("clamp_bot", "hinge", pos_cmd)) << world->GetLastError();
        ASSERT_TRUE(world->Step(0.002).completed) << world->GetLastError();
        {
            const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
            EXPECT_NEAR(js.effort, -tc.expected_cap, 1e-4);
            EXPECT_FLOAT_EQ(js.applied_effort, js.effort);
            EXPECT_TRUE(js.effort_saturated);
        }

        // Cross-mode plain Effort (without gains override or compensate_bias) must also mute
        // native Position/Velocity actuators so actual effort never doubles past effort_limit.
        ASSERT_TRUE(world->ClearJointGains("clamp_bot", "hinge"));
        ASSERT_TRUE(world->ResetJointState("clamp_bot", "hinge", -0.6, -2.0));
        ASSERT_TRUE(world->SetJointControl("clamp_bot", "hinge", PhysicsJointControlMode::Effort, 20.0));
        ASSERT_TRUE(world->Step(0.002).completed) << world->GetLastError();
        {
            const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
            EXPECT_NEAR(js.effort, tc.expected_cap, 1e-4);
            EXPECT_FLOAT_EQ(js.applied_effort, js.effort);
        }

        Object::Delete(robot);
    }

    // Part 2: Dynamic motor speed-torque envelope inside MuJoCo (v = 4.5 -> 1.0 N*m, v = 5.0/6.0 -> 0.0 N*m)
    // on a Position-authored joint with native spring/damper explicitly muted.
    {
        auto* robot = build_single_joint_robot(
                JointDriveMode::Position, 5.0, 120.0, 10.0, 0.0, 10.0, 5.0);
        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();

        ASSERT_TRUE(world->SetJointGains("clamp_bot", "hinge", {0.0, 0.0, 0.0, 0.0}));
        JointControllerCommand cmd;
        cmd.mode = PhysicsJointControlMode::Position;
        cmd.target_position = 1.0;
        cmd.target_effort = 10.0;
        cmd.compensate_bias = true;

        // v = 4.5 -> motor_limit = 10 * (1 - 4.5/5) = 1.0 < effort_limit = 5.0
        ASSERT_TRUE(world->ResetJointState("clamp_bot", "hinge", 0.5, 4.5));
        ASSERT_TRUE(world->SetJointCommand("clamp_bot", "hinge", cmd));
        ASSERT_TRUE(world->Step(0.002).completed);
        {
            const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
            EXPECT_NEAR(js.effort, 1.0, 1e-4);
            EXPECT_TRUE(js.effort_saturated);
        }

        // v = 5.0 and v = 6.0 -> motor_limit = 0.0 -> actual generalized control torque must be strictly 0.0!
        for (RealType v : {RealType{5.0}, RealType{6.0}, RealType{-6.0}}) {
            ASSERT_TRUE(world->ResetJointState("clamp_bot", "hinge", 0.5, v));
            ASSERT_TRUE(world->SetJointCommand("clamp_bot", "hinge", cmd));
            ASSERT_TRUE(world->Step(0.002).completed);
            const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
            EXPECT_NEAR(js.effort, 0.0, 1e-6);
            EXPECT_FLOAT_EQ(js.applied_effort, js.effort);
            EXPECT_TRUE(js.effort_saturated);
        }
        Object::Delete(robot);
    }

    // Part 3: Entering unified mode (muting native Position actuator) then clearing gains & returning
    // to legacy SetJointControl must restore native actuator baseline gains bit-for-bit.
    {
        auto* r_switched = build_single_joint_robot(JointDriveMode::Position, 20.0, 80.0, 6.0);
        auto* r_fresh = build_single_joint_robot(JointDriveMode::Position, 20.0, 80.0, 6.0);
        Ref<PhysicsWorld> w_switched = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
        Ref<PhysicsWorld> w_fresh = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(BuildWorldFromScene(w_switched, r_switched));
        ASSERT_TRUE(BuildWorldFromScene(w_fresh, r_fresh));

        // Drive w_switched in unified mode (muting native Position actuator).
        ASSERT_TRUE(w_switched->SetJointGains("clamp_bot", "hinge", {250.0, 20.0, 0.0, 0.0}));
        JointControllerCommand comp_cmd;
        comp_cmd.mode = PhysicsJointControlMode::Position;
        comp_cmd.target_position = 0.8;
        comp_cmd.target_velocity = 0.5;
        comp_cmd.compensate_bias = true;
        ASSERT_TRUE(w_switched->SetJointCommand("clamp_bot", "hinge", comp_cmd));
        for (int i = 0; i < 5; ++i) {
            ASSERT_TRUE(w_switched->Step(0.002).completed);
        }

        // Now exit unified mode WITHOUT calling full world Reset(): clear gains + reset single joint + legacy control.
        ASSERT_TRUE(w_switched->ClearJointGains("clamp_bot", "hinge"));
        ASSERT_TRUE(w_switched->ResetJointState("clamp_bot", "hinge", 0.0, 0.0));
        ASSERT_TRUE(w_switched->SetJointControl("clamp_bot", "hinge", PhysicsJointControlMode::Position, 0.45));
        ASSERT_TRUE(w_fresh->SetJointControl("clamp_bot", "hinge", PhysicsJointControlMode::Position, 0.45));

        for (int i = 0; i < 20; ++i) {
            ASSERT_TRUE(w_switched->Step(0.002).completed);
            ASSERT_TRUE(w_fresh->Step(0.002).completed);
        }
        const PhysicsJointState& js_s = w_switched->GetSceneState().robots[0].joints[0];
        const PhysicsJointState& js_f = w_fresh->GetSceneState().robots[0].joints[0];
        EXPECT_NEAR(js_s.position, js_f.position, 1e-6);
        EXPECT_NEAR(js_s.velocity, js_f.velocity, 1e-6);
        EXPECT_NEAR(js_s.effort, js_f.effort, 1e-5);

        Object::Delete(r_switched);
        Object::Delete(r_fresh);
    }
}

TEST(TestPhysicsServer, mujoco_composite_control_rejects_unsupported_actuator_topologies) {
    using namespace gobot;
    PhysicsServer physics_server;
    if (!physics_server.IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto make_robot_with_joint = [](std::function<void(Joint3D*)> configure_joint) {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("bad_topo_bot");
        auto* base = Object::New<Link3D>();
        base->SetName("base");
        robot->AddChild(base);

        auto* joint = Object::New<Joint3D>();
        joint->SetName("hinge");
        joint->SetJointType(JointType::Revolute);
        joint->SetParentLink("base");
        joint->SetChildLink("arm");
        joint->SetAxis({0.0, 1.0, 0.0});
        joint->SetEffortLimit(10.0);
        configure_joint(joint);
        base->AddChild(joint);

        auto* arm = Object::New<Link3D>();
        arm->SetName("arm");
        arm->SetPosition({0.3, 0.0, 0.0});
        arm->SetHasInertial(true);
        arm->SetMass(1.0);
        arm->SetInertiaDiagonal({0.02, 0.02, 0.02});
        joint->AddChild(arm);
        return robot;
    };

    const std::array<std::pair<const char*, std::function<void(Joint3D*)>>, 5> bad_cases{{
            {"pure_affine",
             [](Joint3D* j) {
                 j->SetDriveMode(JointDriveMode::Passive);
                 j->SetAffineActuatorEnabled(true);
                 j->SetAffineActuatorControlGain(15.0);
                 j->SetAffineActuatorForceOffset(2.0);
                 j->SetAffineActuatorPositionGain(-10.0);
                 j->SetAffineActuatorVelocityGain(-1.0);
             }},
            {"position_plus_affine",
             [](Joint3D* j) {
                 j->SetDriveMode(JointDriveMode::Position);
                 j->SetDriveStiffness(30.0);
                 j->SetAffineActuatorEnabled(true);
                 j->SetAffineActuatorControlGain(10.0);
                 j->SetAffineActuatorPositionGain(-10.0);
             }},
            {"geared_position",
             [](Joint3D* j) {
                 j->SetDriveMode(JointDriveMode::Position);
                 j->SetDriveStiffness(40.0);
                 j->SetGear({2.0, 0.0, 0.0, 0.0, 0.0, 0.0});
             }},
            {"geared_motor",
             [](Joint3D* j) {
                 j->SetDriveMode(JointDriveMode::Motor);
                 j->SetGear({3.0, 0.0, 0.0, 0.0, 0.0, 0.0});
             }},
            {"asymmetric_force_range",
             [](Joint3D* j) {
                 j->SetDriveMode(JointDriveMode::Position);
                 j->SetDriveStiffness(40.0);
                 j->SetForceLowerLimit(-5.0);
                 j->SetForceUpperLimit(15.0);
             }},
    }};

    JointControllerCommand comp_cmd;
    comp_cmd.mode = PhysicsJointControlMode::Position;
    comp_cmd.target_position = 0.5;
    comp_cmd.target_velocity = 0.2;
    comp_cmd.compensate_bias = true;

    JointControllerCommand bias_only_cmd;
    bias_only_cmd.mode = PhysicsJointControlMode::Position;
    bias_only_cmd.target_position = 0.5;
    bias_only_cmd.compensate_bias = true;

    JointControllerGains override_gains{120.0, 12.0, 0.0, 0.0};

    for (const auto& [label, configure] : bad_cases) {
        SCOPED_TRACE(label);
        auto* robot = make_robot_with_joint(configure);
        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        ASSERT_TRUE(BuildWorldFromScene(world, robot)) << world->GetLastError();

        // Legacy scalar control remains allowed on affine/geared topologies.
        ASSERT_TRUE(world->SetJointControl("bad_topo_bot", "hinge", PhysicsJointControlMode::Position, 0.25))
                << world->GetLastError();

        // Composite command, bias compensation, and per-joint gain override must all fail without mutating state.
        EXPECT_FALSE(world->SetJointCommand("bad_topo_bot", "hinge", comp_cmd));
        EXPECT_FALSE(world->GetLastError().empty());
        EXPECT_FALSE(world->SetJointCommand("bad_topo_bot", "hinge", bias_only_cmd));
        EXPECT_FALSE(world->GetLastError().empty());
        EXPECT_FALSE(world->SetJointGains("bad_topo_bot", "hinge", override_gains));
        EXPECT_FALSE(world->GetLastError().empty());

        const PhysicsJointState& js = world->GetSceneState().robots[0].joints[0];
        EXPECT_EQ(js.control_mode, PhysicsJointControlMode::Position);
        EXPECT_NEAR(js.target_position, 0.25, CMP_EPSILON);
        EXPECT_DOUBLE_EQ(js.target_velocity, 0.0);
        EXPECT_DOUBLE_EQ(js.target_effort, 0.0);
        EXPECT_FALSE(js.compensate_bias);
        EXPECT_FALSE(js.joint_gains_override.has_value());

        // Legacy-equivalent SetJointCommand (no velocity/effort/bias) stays permitted.
        JointControllerCommand scalar_cmd;
        scalar_cmd.mode = PhysicsJointControlMode::Position;
        scalar_cmd.target_position = 0.3;
        EXPECT_TRUE(world->SetJointCommand("bad_topo_bot", "hinge", scalar_cmd)) << world->GetLastError();

        Object::Delete(robot);
    }
}

TEST(TestPhysicsServer, mujoco_bias_compensation_static_panda_gravity_hold_and_moving_coriolis) {
    using namespace gobot;
    PhysicsServer physics_server;
    if (!physics_server.IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    // Part A: Real 7-DOF Panda static gravity hold using examples/panda_trajopt/panda.jscn.
    {
        struct ScopedSceneInit {
            ScopedSceneInit() { SceneInitializer::Init(); }
            ~ScopedSceneInit() { SceneInitializer::Destroy(); }
        } scene_init_guard;

        const std::filesystem::path panda_dir =
                std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "panda_trajopt";
        ASSERT_TRUE(std::filesystem::exists(panda_dir / "panda.jscn"));

        ProjectSettings settings;
        ASSERT_TRUE(settings.SetProjectPath(panda_dir.string()));
        ProjectSettings::Scope scope(&settings);

        Ref<Resource> res = ResourceLoader::Load(
                "res://panda.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Ignore);
        Ref<PackedScene> packed = dynamic_pointer_cast<PackedScene>(res);
        ASSERT_TRUE(packed.IsValid());
        Node* panda_root = packed->Instantiate();
        ASSERT_NE(panda_root, nullptr);

        PhysicsWorldSettings world_settings;
        world_settings.fixed_time_step = 0.002;
        world_settings.gravity = {0.0, 0.0, -9.81};
        world_settings.default_joint_gains = {0.0, 0.0, 0.0, 0.0};

        Ref<PhysicsWorld> w_comp = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, world_settings);
        Ref<PhysicsWorld> w_nocomp = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, world_settings);
        ASSERT_TRUE(BuildWorldFromScene(w_comp, panda_root)) << w_comp->GetLastError();
        ASSERT_TRUE(BuildWorldFromScene(w_nocomp, panda_root)) << w_nocomp->GetLastError();

        const std::string robot_name = w_comp->GetSceneState().robots[0].name;
        const std::array<std::string, 7> joint_names{{
                "panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4",
                "panda_joint5", "panda_joint6", "panda_joint7",
        }};
        // Outstretched non-singular pose with large gravitational torque on joints 2, 4, and 6.
        const std::array<RealType, 7> hold_q{{0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.785}};
        const std::array<RealType, 7> effort_limits{{87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0}};
        const JointControllerGains soft_gains{40.0, 8.0, 0.0, 0.0};

        for (std::size_t i = 0; i < joint_names.size(); ++i) {
            ASSERT_TRUE(w_comp->ResetJointState(robot_name, joint_names[i], hold_q[i], 0.0));
            ASSERT_TRUE(w_nocomp->ResetJointState(robot_name, joint_names[i], hold_q[i], 0.0));
            ASSERT_TRUE(w_comp->SetJointGains(robot_name, joint_names[i], soft_gains))
                    << w_comp->GetLastError();
            ASSERT_TRUE(w_nocomp->SetJointGains(robot_name, joint_names[i], soft_gains))
                    << w_nocomp->GetLastError();

            JointControllerCommand cmd;
            cmd.mode = PhysicsJointControlMode::Position;
            cmd.target_position = hold_q[i];
            cmd.compensate_bias = true;
            ASSERT_TRUE(w_comp->SetJointCommand(robot_name, joint_names[i], cmd))
                    << w_comp->GetLastError();
            cmd.compensate_bias = false;
            ASSERT_TRUE(w_nocomp->SetJointCommand(robot_name, joint_names[i], cmd))
                    << w_nocomp->GetLastError();
        }

        // Hold for 0.5 s (250 steps at 500 Hz).
        for (int step = 0; step < 250; ++step) {
            ASSERT_TRUE(w_comp->Step(0.002).completed) << w_comp->GetLastError();
            ASSERT_TRUE(w_nocomp->Step(0.002).completed) << w_nocomp->GetLastError();
            for (std::size_t i = 0; i < joint_names.size(); ++i) {
                const PhysicsJointState* js = nullptr;
                for (const auto& j : w_comp->GetSceneState().robots[0].joints) {
                    if (j.joint_name == joint_names[i]) {
                        js = &j;
                        break;
                    }
                }
                ASSERT_NE(js, nullptr);
                EXPECT_LE(std::abs(js->effort), effort_limits[i] + 1e-4);
            }
        }

        RealType max_droop_comp = 0.0;
        RealType max_droop_nocomp = 0.0;
        for (std::size_t i = 0; i < joint_names.size(); ++i) {
            for (const auto& j : w_comp->GetSceneState().robots[0].joints) {
                if (j.joint_name == joint_names[i]) {
                    max_droop_comp = std::max(max_droop_comp, std::abs(j.position - hold_q[i]));
                }
            }
            for (const auto& j : w_nocomp->GetSceneState().robots[0].joints) {
                if (j.joint_name == joint_names[i]) {
                    max_droop_nocomp = std::max(max_droop_nocomp, std::abs(j.position - hold_q[i]));
                }
            }
        }
        EXPECT_LT(max_droop_comp, 0.005) << "Panda static hold droop with compensate_bias exceeded 0.005 rad";
        EXPECT_GT(max_droop_nocomp, 0.05) << "Expected substantial gravity droop without compensate_bias";

        Object::Delete(panda_root);
    }

    // Part B: Moving-state Coriolis/centrifugal mj_rne compensation (zero gravity, 2-link planar arm).
    // Verifies mj_rne preserves qvel and cancels centrifugal coupling torque when joint1 spins.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("planar2");
        auto* base = Object::New<Link3D>();
        base->SetName("base");
        robot->AddChild(base);

        auto* j1 = Object::New<Joint3D>();
        j1->SetName("j1");
        j1->SetJointType(JointType::Revolute);
        j1->SetParentLink("base");
        j1->SetChildLink("link1");
        j1->SetAxis({0.0, 0.0, 1.0});
        j1->SetEffortLimit(100.0);
        base->AddChild(j1);

        auto* link1 = Object::New<Link3D>();
        link1->SetName("link1");
        link1->SetPosition({0.5, 0.0, 0.0});
        link1->SetHasInertial(true);
        link1->SetMass(1.0);
        link1->SetInertiaDiagonal({0.02, 0.02, 0.02});
        j1->AddChild(link1);

        auto* j2 = Object::New<Joint3D>();
        j2->SetName("j2");
        j2->SetJointType(JointType::Revolute);
        j2->SetParentLink("link1");
        j2->SetChildLink("link2");
        j2->SetPosition({0.5, 0.0, 0.0});
        j2->SetAxis({0.0, 0.0, 1.0});
        j2->SetEffortLimit(100.0);
        link1->AddChild(j2);

        auto* link2 = Object::New<Link3D>();
        link2->SetName("link2");
        link2->SetPosition({0.5, 0.0, 0.0});
        link2->SetHasInertial(true);
        link2->SetMass(2.0);
        link2->SetInertiaDiagonal({0.02, 0.02, 0.02});
        j2->AddChild(link2);

        PhysicsWorldSettings zero_g;
        zero_g.fixed_time_step = 0.002;
        zero_g.gravity = Vector3::Zero();
        zero_g.default_joint_gains = {0.0, 0.0, 0.0, 0.0};

        Ref<PhysicsWorld> w_comp = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
        Ref<PhysicsWorld> w_nocomp = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
        ASSERT_TRUE(BuildWorldFromScene(w_comp, robot));
        ASSERT_TRUE(BuildWorldFromScene(w_nocomp, robot));

        // First confirm bias effort at rest (qvel == 0) in zero gravity is strictly 0.
        ASSERT_TRUE(w_comp->ResetJointState("planar2", "j1", 0.0, 0.0));
        ASSERT_TRUE(w_comp->ResetJointState("planar2", "j2", 1.5707963, 0.0));
        JointControllerCommand zero_effort_bias;
        zero_effort_bias.mode = PhysicsJointControlMode::Effort;
        zero_effort_bias.target_effort = 0.0;
        zero_effort_bias.compensate_bias = true;
        ASSERT_TRUE(w_comp->SetJointCommand("planar2", "j1", zero_effort_bias));
        ASSERT_TRUE(w_comp->SetJointCommand("planar2", "j2", zero_effort_bias));
        ASSERT_TRUE(w_comp->Step(0.002).completed);
        EXPECT_NEAR(w_comp->GetSceneState().robots[0].joints[1].effort, 0.0, 1e-6);

        // Now spin j1 at 4.0 rad/s with j2 bent at pi/2: centrifugal bias torque on j2 is non-zero!
        ASSERT_TRUE(w_comp->ResetJointState("planar2", "j1", 0.0, 4.0));
        ASSERT_TRUE(w_comp->ResetJointState("planar2", "j2", 1.5707963, 0.0));
        ASSERT_TRUE(w_nocomp->ResetJointState("planar2", "j1", 0.0, 4.0));
        ASSERT_TRUE(w_nocomp->ResetJointState("planar2", "j2", 1.5707963, 0.0));

        ASSERT_TRUE(w_comp->SetJointCommand("planar2", "j1", zero_effort_bias));
        ASSERT_TRUE(w_comp->SetJointCommand("planar2", "j2", zero_effort_bias));
        JointControllerCommand zero_effort_nobias = zero_effort_bias;
        zero_effort_nobias.compensate_bias = false;
        ASSERT_TRUE(w_nocomp->SetJointCommand("planar2", "j1", zero_effort_nobias));
        ASSERT_TRUE(w_nocomp->SetJointCommand("planar2", "j2", zero_effort_nobias));

        for (int step = 0; step < 15; ++step) {
            ASSERT_TRUE(w_comp->Step(0.002).completed);
            ASSERT_TRUE(w_nocomp->Step(0.002).completed);
        }

        const PhysicsJointState& j1_comp = w_comp->GetSceneState().robots[0].joints[0];
        const PhysicsJointState& j2_comp = w_comp->GetSceneState().robots[0].joints[1];
        const PhysicsJointState& j2_nocomp = w_nocomp->GetSceneState().robots[0].joints[1];

        // Spinning velocity qvel on j1 is preserved (not zeroed by mj_rne), j2 receives non-zero
        // centrifugal bias compensation torque, and j2 stays at pi/2 instead of flinging outward!
        EXPECT_NEAR(j1_comp.velocity, 4.0, 1e-3);
        EXPECT_GT(std::abs(j2_comp.effort), 1.0);
        EXPECT_NEAR(j2_nocomp.effort, 0.0, 1e-6);
        EXPECT_LT(std::abs(j2_comp.position - 1.5707963), 1e-3);
        EXPECT_GT(std::abs(j2_nocomp.position - 1.5707963), 0.01);

        Object::Delete(robot);
    }
}

TEST(TestPhysicsServer, mujoco_velocity_and_torque_feedforward_improve_tracking) {
    using namespace gobot;
    PhysicsServer physics_server;
    if (!physics_server.IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto* robot = Object::New<Robot3D>();
    robot->SetName("ff_bot");
    auto* base = Object::New<Link3D>();
    base->SetName("base");
    robot->AddChild(base);

    auto* joint = Object::New<Joint3D>();
    joint->SetName("hinge");
    joint->SetJointType(JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("arm");
    joint->SetAxis({0.0, 1.0, 0.0});
    joint->SetEffortLimit(50.0);
    joint->SetDriveMode(JointDriveMode::Position);
    joint->SetDriveStiffness(60.0);
    joint->SetDriveDamping(12.0);
    base->AddChild(joint);

    auto* arm = Object::New<Link3D>();
    arm->SetName("arm");
    arm->SetPosition({0.35, 0.0, 0.0});
    arm->SetHasInertial(true);
    arm->SetMass(1.0);
    arm->SetInertiaDiagonal({0.03, 0.03, 0.03});
    joint->AddChild(arm);

    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.002;
    settings.gravity = {0.0, 0.0, -9.81};

    Ref<PhysicsWorld> w_pd = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    Ref<PhysicsWorld> w_ff = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(w_pd, robot));
    ASSERT_TRUE(BuildWorldFromScene(w_ff, robot));

    const JointControllerGains gains{60.0, 12.0, 0.0, 0.0};
    ASSERT_TRUE(w_pd->SetJointGains("ff_bot", "hinge", gains));
    ASSERT_TRUE(w_ff->SetJointGains("ff_bot", "hinge", gains));

    // Track a smooth sinusoidal trajectory q_d(t) = 0.5 * (1 - cos(w*t)), qd_d(t) = 0.5 * w * sin(w*t).
    constexpr RealType dt = 0.002;
    constexpr RealType omega = 3.0;
    RealType peak_err_pd = 0.0;
    RealType peak_err_ff = 0.0;
    for (int step = 0; step < 250; ++step) {
        const RealType t = static_cast<RealType>(step) * dt;
        const RealType q_d = 0.5 * (1.0 - std::cos(omega * t));
        const RealType qd_d = 0.5 * omega * std::sin(omega * t);

        JointControllerCommand pd_cmd;
        pd_cmd.mode = PhysicsJointControlMode::Position;
        pd_cmd.target_position = q_d;
        pd_cmd.compensate_bias = true;
        ASSERT_TRUE(w_pd->SetJointCommand("ff_bot", "hinge", pd_cmd));

        JointControllerCommand ff_cmd = pd_cmd;
        ff_cmd.target_velocity = qd_d;
        ASSERT_TRUE(w_ff->SetJointCommand("ff_bot", "hinge", ff_cmd));

        ASSERT_TRUE(w_pd->Step(dt).completed);
        ASSERT_TRUE(w_ff->Step(dt).completed);

        const RealType q_next = 0.5 * (1.0 - std::cos(omega * (t + dt)));
        peak_err_pd = std::max(peak_err_pd, std::abs(w_pd->GetSceneState().robots[0].joints[0].position - q_next));
        peak_err_ff = std::max(peak_err_ff, std::abs(w_ff->GetSceneState().robots[0].joints[0].position - q_next));
    }
    // Velocity feedforward eliminates the kd*qd_d drag lag, cutting peak tracking error by >3x.
    EXPECT_LT(peak_err_ff, peak_err_pd * 0.35);

    Object::Delete(robot);
}

TEST(TestPhysicsServer, mujoco_delayed_command_routing_preserves_feedforward_bias_and_mode_switches) {
    using namespace gobot;
    PhysicsServer physics_server;
    if (!physics_server.IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto make_delayed_arm = [](std::uint32_t delay_steps) {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("delay_bot");
        auto* base = Object::New<Link3D>();
        base->SetName("base");
        robot->AddChild(base);

        auto* joint = Object::New<Joint3D>();
        joint->SetName("hinge");
        joint->SetJointType(JointType::Revolute);
        joint->SetParentLink("base");
        joint->SetChildLink("arm");
        joint->SetAxis({0.0, 1.0, 0.0});
        joint->SetLowerLimit(-3.14);
        joint->SetUpperLimit(3.14);
        joint->SetEffortLimit(3.0);
        joint->SetDriveMode(JointDriveMode::Position);
        joint->SetDriveStiffness(200.0);
        joint->SetDriveDamping(15.0);
        auto cfg = MakeRef<JointActuatorConfig>();
        cfg->SetCommandDelaySteps(delay_steps);
        joint->SetActuatorConfig(cfg);
        base->AddChild(joint);

        auto* arm = Object::New<Link3D>();
        arm->SetName("arm");
        arm->SetPosition({0.5, 0.0, 0.0});
        arm->SetHasInertial(true);
        arm->SetMass(1.5);
        arm->SetInertiaDiagonal({0.06, 0.06, 0.06});
        joint->AddChild(arm);
        return robot;
    };

    // Part A: Feedforward zeroing on step 1/2 must NOT alter the emerging delayed command's applied torque
    // for both command_delay_steps=1 and command_delay_steps=2 (zero gravity, native Position actuator).
    for (std::uint32_t delay_steps : {1U, 2U}) {
        SCOPED_TRACE(delay_steps);
        PhysicsWorldSettings zero_g;
        zero_g.fixed_time_step = 0.002;
        zero_g.gravity = Vector3::Zero();

        auto* r_zero = make_delayed_arm(delay_steps);
        auto* r_nonzero = make_delayed_arm(delay_steps);
        Ref<PhysicsWorld> w_zero = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
        Ref<PhysicsWorld> w_nonzero = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
        ASSERT_TRUE(BuildWorldFromScene(w_zero, r_zero));
        ASSERT_TRUE(BuildWorldFromScene(w_nonzero, r_nonzero));

        JointControllerCommand first_cmd;
        first_cmd.mode = PhysicsJointControlMode::Position;
        first_cmd.target_position = 0.0;
        first_cmd.target_effort = 2.0;

        ASSERT_TRUE(w_zero->SetJointCommand("delay_bot", "hinge", first_cmd));
        ASSERT_TRUE(w_nonzero->SetJointCommand("delay_bot", "hinge", first_cmd));
        // Step 0: inside delay warm-up -> zero effort.
        ASSERT_TRUE(w_zero->Step(0.002).completed);
        ASSERT_TRUE(w_nonzero->Step(0.002).completed);
        EXPECT_NEAR(w_zero->GetSceneState().robots[0].joints[0].effort, 0.0, 1e-6);

        // Next steps submit different future feedforward (0.0 vs 1.0): neither can affect step `delay_steps`!
        JointControllerCommand zero_ff = first_cmd;
        zero_ff.target_effort = 0.0;
        JointControllerCommand one_ff = first_cmd;
        one_ff.target_effort = 1.0;
        ASSERT_TRUE(w_zero->SetJointCommand("delay_bot", "hinge", zero_ff));
        ASSERT_TRUE(w_nonzero->SetJointCommand("delay_bot", "hinge", one_ff));

        for (std::uint32_t s = 1; s < delay_steps; ++s) {
            ASSERT_TRUE(w_zero->Step(0.002).completed);
            ASSERT_TRUE(w_nonzero->Step(0.002).completed);
            EXPECT_NEAR(w_zero->GetSceneState().robots[0].joints[0].effort, 0.0, 1e-6);
        }

        // At step == delay_steps, first_cmd (target_effort=2.0) emerges identically in both worlds!
        ASSERT_TRUE(w_zero->Step(0.002).completed);
        ASSERT_TRUE(w_nonzero->Step(0.002).completed);
        EXPECT_NEAR(w_zero->GetSceneState().robots[0].joints[0].effort, 2.0, 1e-4);
        EXPECT_FLOAT_EQ(w_zero->GetSceneState().robots[0].joints[0].effort,
                        w_nonzero->GetSceneState().robots[0].joints[0].effort);

        // Next step pops zero_ff vs one_ff: they now diverge cleanly.
        ASSERT_TRUE(w_zero->Step(0.002).completed);
        ASSERT_TRUE(w_nonzero->Step(0.002).completed);
        EXPECT_GT(w_nonzero->GetSceneState().robots[0].joints[0].effort -
                          w_zero->GetSceneState().robots[0].joints[0].effort,
                  0.5);

        Object::Delete(r_zero);
        Object::Delete(r_nonzero);
    }

    // Part B: Turning compensate_bias OFF while an earlier compensate_bias=true command is still
    // in the delay queue must still run mj_rne and apply bias compensation when that command emerges.
    {
        PhysicsWorldSettings with_g;
        with_g.fixed_time_step = 0.002;
        with_g.gravity = {0.0, 0.0, -9.81};

        auto* r_toggle = make_delayed_arm(1);
        auto* r_hold = make_delayed_arm(1);
        Ref<PhysicsWorld> w_toggle = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, with_g);
        Ref<PhysicsWorld> w_hold = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, with_g);
        ASSERT_TRUE(BuildWorldFromScene(w_toggle, r_toggle));
        ASSERT_TRUE(BuildWorldFromScene(w_hold, r_hold));

        ASSERT_TRUE(w_toggle->SetJointGains("delay_bot", "hinge", {0.0, 0.0, 0.0, 0.0}));
        ASSERT_TRUE(w_hold->SetJointGains("delay_bot", "hinge", {0.0, 0.0, 0.0, 0.0}));

        JointControllerCommand bias_on;
        bias_on.mode = PhysicsJointControlMode::Position;
        bias_on.target_position = 0.0;
        bias_on.compensate_bias = true;
        ASSERT_TRUE(w_toggle->SetJointCommand("delay_bot", "hinge", bias_on));
        ASSERT_TRUE(w_hold->SetJointCommand("delay_bot", "hinge", bias_on));
        ASSERT_TRUE(w_toggle->Step(0.002).completed);
        ASSERT_TRUE(w_hold->Step(0.002).completed);

        // Now turn compensate_bias OFF in w_toggle while keeping it ON in w_hold.
        JointControllerCommand bias_off = bias_on;
        bias_off.compensate_bias = false;
        ASSERT_TRUE(w_toggle->SetJointCommand("delay_bot", "hinge", bias_off));
        ASSERT_TRUE(w_toggle->Step(0.002).completed);
        ASSERT_TRUE(w_hold->Step(0.002).completed);

        // Step 1 executes step 0's bias_on command -> both must apply identical non-zero gravity bias torque!
        EXPECT_GT(std::abs(w_toggle->GetSceneState().robots[0].joints[0].effort), 1.0);
        EXPECT_FLOAT_EQ(w_toggle->GetSceneState().robots[0].joints[0].effort,
                        w_hold->GetSceneState().robots[0].joints[0].effort);

        // Step 2 executes step 1's bias_off command -> w_toggle drops to 0.0 while w_hold keeps compensating.
        ASSERT_TRUE(w_toggle->Step(0.002).completed);
        ASSERT_TRUE(w_hold->Step(0.002).completed);
        EXPECT_NEAR(w_toggle->GetSceneState().robots[0].joints[0].effort, 0.0, 1e-6);
        EXPECT_GT(std::abs(w_hold->GetSceneState().robots[0].joints[0].effort), 1.0);

        Object::Delete(r_toggle);
        Object::Delete(r_hold);
    }

    // Part C: Cross-mode switch (Effort -> Position) across command_delay_steps=1 executes Effort on step 1
    // (with native Position actuator muted) and switches to Position on step 2.
    {
        PhysicsWorldSettings zero_g;
        zero_g.fixed_time_step = 0.002;
        zero_g.gravity = Vector3::Zero();

        auto* robot = make_delayed_arm(1);
        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
        ASSERT_TRUE(BuildWorldFromScene(world, robot));
        ASSERT_TRUE(world->ResetJointState("delay_bot", "hinge", -0.5, 0.0));

        JointControllerCommand eff_cmd;
        eff_cmd.mode = PhysicsJointControlMode::Effort;
        eff_cmd.target_effort = 2.0;
        ASSERT_TRUE(world->SetJointCommand("delay_bot", "hinge", eff_cmd));
        ASSERT_TRUE(world->Step(0.002).completed);  // warm-up -> 0 effort
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, 0.0, 1e-6);

        // Submit Position(-0.5) on step 1; step 1 must STILL execute step 0's Effort(2.0), NOT Position!
        ASSERT_TRUE(world->SetJointControl("delay_bot", "hinge", PhysicsJointControlMode::Position, -0.5));
        ASSERT_TRUE(world->Step(0.002).completed);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, 2.0, 1e-4);

        // Step 2 now executes Position(-0.5) with native Position actuator restored (pulls back toward -0.5).
        ASSERT_TRUE(world->Step(0.002).completed);
        EXPECT_LT(world->GetSceneState().robots[0].joints[0].effort, 0.0);

        Object::Delete(robot);
    }
}

TEST(TestPhysicsServer, mujoco_single_joint_reset_clears_controller_delay_queue_and_integral_per_env) {
    using namespace gobot;
    PhysicsServer physics_server;
    if (!physics_server.IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto* robot = Object::New<Robot3D>();
    robot->SetName("reset_bot");
    auto* base = Object::New<Link3D>();
    base->SetName("base");
    robot->AddChild(base);

    auto* joint = Object::New<Joint3D>();
    joint->SetName("hinge");
    joint->SetJointType(JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("arm");
    joint->SetAxis({0.0, 1.0, 0.0});
    joint->SetLowerLimit(-3.14);
    joint->SetUpperLimit(3.14);
    joint->SetEffortLimit(10.0);
    joint->SetDriveMode(JointDriveMode::Position);
    joint->SetDriveStiffness(200.0);
    joint->SetDriveDamping(15.0);
    auto cfg = MakeRef<JointActuatorConfig>();
    cfg->SetCommandDelaySteps(1);
    joint->SetActuatorConfig(cfg);
    base->AddChild(joint);

    auto* arm = Object::New<Link3D>();
    arm->SetName("arm");
    arm->SetPosition({0.5, 0.0, 0.0});
    arm->SetHasInertial(true);
    arm->SetMass(1.5);
    arm->SetInertiaDiagonal({0.06, 0.06, 0.06});
    joint->AddChild(arm);

    PhysicsWorldSettings zero_g;
    zero_g.fixed_time_step = 0.002;
    zero_g.gravity = Vector3::Zero();

    // Part A: Single-env ResetJointState clears queued delayed command & integral while preserving gains override.
    {
        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
        ASSERT_TRUE(BuildWorldFromScene(world, robot));
        ASSERT_TRUE(world->SetJointGains("reset_bot", "hinge", {0.0, 0.0, 50.0, 2.0}));

        JointControllerCommand cmd1;
        cmd1.mode = PhysicsJointControlMode::Position;
        cmd1.target_position = 1.0;
        cmd1.target_effort = 2.0;
        ASSERT_TRUE(world->SetJointCommand("reset_bot", "hinge", cmd1));
        ASSERT_TRUE(world->Step(0.002).completed);  // warm-up queues cmd1

        ASSERT_TRUE(world->ResetJointState("reset_bot", "hinge", 0.0, 0.0));
        // Gains override is preserved, telemetry & active command are cleared.
        ASSERT_TRUE(world->GetSceneState().robots[0].joints[0].joint_gains_override.has_value());
        EXPECT_FALSE(world->GetSceneState().robots[0].joints[0].command_delayed);

        // Submit new command cmd2 (target_effort=1.0): first step post-reset MUST be warm-up (effort == 0, v == 0),
        // NOT stale cmd1 (effort == 2.0)!
        JointControllerCommand cmd2;
        cmd2.mode = PhysicsJointControlMode::Position;
        cmd2.target_position = 0.0;
        cmd2.target_effort = 1.0;
        ASSERT_TRUE(world->SetJointCommand("reset_bot", "hinge", cmd2));
        ASSERT_TRUE(world->Step(0.002).completed);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, 0.0, 1e-6);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].velocity, 0.0, 1e-6);

        // Second step post-reset applies cmd2 (1.0), not cmd1 (2.0).
        ASSERT_TRUE(world->Step(0.002).completed);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, 1.0, 1e-4);
    }

    // Part B: Multi-env ResetEnvironmentJointState(1, ...) clears ONLY env 1's delay queue; env 0 still pops cmd1!
    {
        Ref<PhysicsWorld> batch = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
        ASSERT_TRUE(BuildWorldFromScene(batch, robot));
        ASSERT_TRUE(batch->ConfigureEnvironmentBatch(2));

        JointControllerCommand cmd1;
        cmd1.mode = PhysicsJointControlMode::Position;
        cmd1.target_position = 0.0;
        cmd1.target_effort = 2.0;
        ASSERT_TRUE(batch->SetEnvironmentJointCommand(0, "reset_bot", "hinge", cmd1));
        ASSERT_TRUE(batch->SetEnvironmentJointCommand(1, "reset_bot", "hinge", cmd1));
        ASSERT_TRUE(batch->StepEnvironmentBatch(0.002, 1, 2));  // warm-up on both envs

        ASSERT_TRUE(batch->ResetEnvironmentJointState(1, "reset_bot", "hinge", 0.0, 0.0));
        JointControllerCommand cmd2 = cmd1;
        cmd2.target_effort = 1.0;
        ASSERT_TRUE(batch->SetEnvironmentJointCommand(1, "reset_bot", "hinge", cmd2));

        ASSERT_TRUE(batch->StepEnvironmentBatch(0.002, 1, 2));
        EXPECT_NEAR(batch->GetEnvironmentState(0)->robots[0].joints[0].effort, 2.0, 1e-4);
        EXPECT_NEAR(batch->GetEnvironmentState(1)->robots[0].joints[0].effort, 0.0, 1e-6);
        EXPECT_NEAR(batch->GetEnvironmentState(1)->robots[0].joints[0].velocity, 0.0, 1e-6);

        ASSERT_TRUE(batch->StepEnvironmentBatch(0.002, 1, 2));
        EXPECT_NEAR(batch->GetEnvironmentState(1)->robots[0].joints[0].effort, 1.0, 1e-4);
    }

    Object::Delete(robot);
}

TEST(TestPhysicsServer, mujoco_checkpoint_restores_integral_error_after_integral_limit_reduction) {
    using namespace gobot;
    PhysicsServer physics_server;
    if (!physics_server.IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto* robot = Object::New<Robot3D>();
    robot->SetName("pid_bot");
    auto* base = Object::New<Link3D>();
    base->SetName("base");
    robot->AddChild(base);

    auto* joint = Object::New<Joint3D>();
    joint->SetName("hinge");
    joint->SetJointType(JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("arm");
    joint->SetAxis({0.0, 1.0, 0.0});
    joint->SetLowerLimit(-3.14);
    joint->SetUpperLimit(3.14);
    joint->SetEffortLimit(50.0);
    joint->SetDriveMode(JointDriveMode::Position);
    joint->SetDriveStiffness(0.0);
    joint->SetDriveDamping(0.0);
    base->AddChild(joint);

    auto* arm = Object::New<Link3D>();
    arm->SetName("arm");
    arm->SetPosition({0.5, 0.0, 0.0});
    arm->SetHasInertial(true);
    arm->SetMass(1.5);
    arm->SetInertiaDiagonal({0.06, 0.06, 0.06});
    joint->AddChild(arm);

    PhysicsWorldSettings zero_g;
    zero_g.fixed_time_step = 0.002;
    zero_g.gravity = Vector3::Zero();

    Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
    ASSERT_TRUE(BuildWorldFromScene(world, robot));
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(2));

    const JointControllerGains wide_pid{0.0, 0.0, 100.0, 1.0};
    const JointControllerGains tiny_pid{0.0, 0.0, 100.0, 0.0001};
    JointControllerCommand cmd;
    cmd.mode = PhysicsJointControlMode::Position;
    cmd.target_position = 1.0;

    for (std::size_t env : {std::size_t{0}, std::size_t{1}}) {
        ASSERT_TRUE(world->SetEnvironmentJointGains(env, "pid_bot", "hinge", wide_pid));
        ASSERT_TRUE(world->SetEnvironmentJointCommand(env, "pid_bot", "hinge", cmd));
    }
    ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 2, 2));

    const Ref<PhysicsRuntimeCheckpoint> cp = world->CaptureCheckpoint();
    ASSERT_TRUE(cp.IsValid());

    // Reference continuous rollout: step 3 without mutating integral_limit.
    ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 1, 2));
    const PhysicsJointState expected_env0 = world->GetEnvironmentState(0)->robots[0].joints[0];
    const PhysicsJointState expected_env1 = world->GetEnvironmentState(1)->robots[0].joints[0];
    EXPECT_GT(expected_env0.effort, 0.5);

    // Mutate BOTH envs to tiny integral_limit=0.0001 and step so controller.gains_.integral_limit shrinks!
    for (std::size_t env : {std::size_t{0}, std::size_t{1}}) {
        ASSERT_TRUE(world->SetEnvironmentJointGains(env, "pid_bot", "hinge", tiny_pid));
    }
    ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 1, 2));
    EXPECT_LT(world->GetEnvironmentState(0)->robots[0].joints[0].effort, 0.05);
    EXPECT_LT(world->GetEnvironmentState(1)->robots[0].joints[0].effort, 0.05);

    // Partial restore of env 1 only: env 1 must replay expected_env1 bit-exact (no integral truncation!),
    // while env 0 keeps its tiny_pid override intact.
    ASSERT_TRUE(world->RestoreCheckpoint(cp, {1})) << world->GetLastError();
    EXPECT_NEAR(world->GetEnvironmentState(0)->robots[0].joints[0].joint_gains_override->integral_limit,
                0.0001,
                1e-6);
    ASSERT_TRUE(world->StepEnvironment(1, 0.002));
    {
        const PhysicsJointState& replayed1 = world->GetEnvironmentState(1)->robots[0].joints[0];
        EXPECT_FLOAT_EQ(replayed1.effort, expected_env1.effort);
        EXPECT_FLOAT_EQ(replayed1.position, expected_env1.position);
        EXPECT_FLOAT_EQ(replayed1.velocity, expected_env1.velocity);
    }

    // Full restore of both envs after another tiny_pid mutation on env 1 -> both replay bit-exact!
    ASSERT_TRUE(world->SetEnvironmentJointGains(1, "pid_bot", "hinge", tiny_pid));
    ASSERT_TRUE(world->StepEnvironment(1, 0.002));
    ASSERT_TRUE(world->RestoreCheckpoint(cp)) << world->GetLastError();
    ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 1, 2));
    {
        const PhysicsJointState& replayed0 = world->GetEnvironmentState(0)->robots[0].joints[0];
        const PhysicsJointState& replayed1 = world->GetEnvironmentState(1)->robots[0].joints[0];
        EXPECT_FLOAT_EQ(replayed0.effort, expected_env0.effort);
        EXPECT_FLOAT_EQ(replayed0.position, expected_env0.position);
        EXPECT_FLOAT_EQ(replayed1.effort, expected_env1.effort);
        EXPECT_FLOAT_EQ(replayed1.position, expected_env1.position);
    }

    Object::Delete(robot);
}

TEST(TestPhysicsServer, mujoco_reset_joint_state_clears_immediate_effort_and_preserves_siblings_and_envs) {
    using namespace gobot;
    PhysicsServer physics_server;
    if (!physics_server.IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto make_single_joint_robot = [](const std::string& name,
                                      JointDriveMode drive_mode,
                                      RealType initial_position) {
        auto* robot = Object::New<Robot3D>();
        robot->SetName(name);
        auto* base = Object::New<Link3D>();
        base->SetName("base");
        robot->AddChild(base);

        auto* joint = Object::New<Joint3D>();
        joint->SetName("hinge");
        joint->SetJointType(JointType::Revolute);
        joint->SetParentLink("base");
        joint->SetChildLink("arm");
        joint->SetAxis({0.0, 1.0, 0.0});
        joint->SetLowerLimit(-3.14);
        joint->SetUpperLimit(3.14);
        joint->SetJointPosition(initial_position);
        joint->SetEffortLimit(3.0);
        joint->SetDriveMode(drive_mode);
        if (drive_mode == JointDriveMode::Position) {
            joint->SetDriveStiffness(200.0);
            joint->SetDriveDamping(15.0);
        }
        base->AddChild(joint);

        auto* arm = Object::New<Link3D>();
        arm->SetName("arm");
        arm->SetPosition({0.5, 0.0, 0.0});
        arm->SetHasInertial(true);
        arm->SetMass(1.5);
        arm->SetInertiaDiagonal({0.06, 0.06, 0.06});
        joint->AddChild(arm);
        return robot;
    };

    PhysicsWorldSettings zero_g;
    zero_g.fixed_time_step = 0.002;
    zero_g.gravity = Vector3::Zero();
    zero_g.default_joint_gains = {0.0, 0.0, 0.0, 0.0};

    // Part A: Passive, Motor, and Position topologies must NOT leak stale pre-reset effort immediately after ResetJointState.
    for (JointDriveMode drive_mode :
         {JointDriveMode::Passive, JointDriveMode::Motor, JointDriveMode::Position}) {
        auto* robot = make_single_joint_robot("reset_effort_bot", drive_mode, 0.6);
        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
        ASSERT_TRUE(BuildWorldFromScene(world, robot));
        const RealType fresh_effort_at_06 = world->GetSceneState().robots[0].joints[0].effort;

        // Freshly built joint has d->ctrl aligned with its authored initial_position (0.6) and velocity (0.0),
        // so equilibrium initial effort is 0.0 across Passive, Motor, and Position drive modes.
        EXPECT_NEAR(fresh_effort_at_06, 0.0, 1e-6);

        // ResetJointState explicitly transitions the joint into Passive mode with d->ctrl = 0.0 and
        // baseline actuator gains restored; a native Position actuator (kp=200, limit=3.0) at q=0.6
        // with ctrl=0.0 therefore produces -3.0 N*m immediately and on the next Passive step.
        const RealType expected_passive_reset_effort =
                drive_mode == JointDriveMode::Position ? RealType{-3.0} : RealType{0.0};

        // Apply +2.0 feedforward effort in unified torque mode and verify it actually takes effect.
        JointControllerCommand ff_cmd;
        ff_cmd.mode = PhysicsJointControlMode::Position;
        ff_cmd.target_position = 0.6;
        ff_cmd.target_effort = 2.0;
        ASSERT_TRUE(world->SetJointCommand("reset_effort_bot", "hinge", ff_cmd))
                << world->GetLastError();
        ASSERT_TRUE(world->Step(0.002).completed);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, 2.0, 1e-4);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].applied_effort, 2.0, 1e-4);

        // Immediately after ResetJointState (BEFORE any subsequent Step):
        // effort & applied_effort must match Passive mode with baseline gains and ctrl=0 (NO stale 2.0!).
        ASSERT_TRUE(world->ResetJointState("reset_effort_bot", "hinge", 0.6, 0.0))
                << world->GetLastError();
        {
            const PhysicsJointState& immediate = world->GetSceneState().robots[0].joints[0];
            EXPECT_EQ(immediate.control_mode, PhysicsJointControlMode::Passive);
            EXPECT_NEAR(immediate.position, 0.6, 1e-6);
            EXPECT_NEAR(immediate.velocity, 0.0, 1e-6);
            EXPECT_NEAR(immediate.effort, expected_passive_reset_effort, 1e-4);
            EXPECT_NEAR(immediate.applied_effort, expected_passive_reset_effort, 1e-4);
        }

        // Next Step in Passive mode matches the immediate post-reset effort consistently.
        ASSERT_TRUE(world->Step(0.002).completed);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, expected_passive_reset_effort, 1e-4);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].applied_effort, expected_passive_reset_effort, 1e-4);

        // Position topology history-independence: legacy Position (unmuted) -> ResetJointState(0.6, 0.0)
        // produces the exact same immediate effort (-3.0), and ResetJointState(0.0, 0.0) produces 0.0.
        if (drive_mode == JointDriveMode::Position) {
            ASSERT_TRUE(world->SetJointControl(
                    "reset_effort_bot", "hinge", PhysicsJointControlMode::Position, 1.0));
            ASSERT_TRUE(world->Step(0.002).completed);
            EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, 3.0, 1e-4);

            ASSERT_TRUE(world->ResetJointState("reset_effort_bot", "hinge", 0.6, 0.0));
            EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, -3.0, 1e-4);
            EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].applied_effort, -3.0, 1e-4);

            ASSERT_TRUE(world->ResetJointState("reset_effort_bot", "hinge", 0.0, 0.0));
            EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, 0.0, 1e-6);
            EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].applied_effort, 0.0, 1e-6);
        }

        Object::Delete(robot);
    }

    // Part B: Sibling joint isolation — resetting j1 clears ONLY j1's effort, leaving j2's effort intact.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("two_joint_bot");
        auto* base = Object::New<Link3D>();
        base->SetName("base");
        robot->AddChild(base);

        auto* j1 = Object::New<Joint3D>();
        j1->SetName("j1");
        j1->SetJointType(JointType::Revolute);
        j1->SetParentLink("base");
        j1->SetChildLink("arm1");
        j1->SetAxis({0.0, 1.0, 0.0});
        j1->SetLowerLimit(-3.14);
        j1->SetUpperLimit(3.14);
        j1->SetEffortLimit(5.0);
        j1->SetDriveMode(JointDriveMode::Motor);
        base->AddChild(j1);

        auto* arm1 = Object::New<Link3D>();
        arm1->SetName("arm1");
        arm1->SetPosition({0.3, 0.0, 0.0});
        arm1->SetHasInertial(true);
        arm1->SetMass(1.0);
        arm1->SetInertiaDiagonal({0.04, 0.04, 0.04});
        j1->AddChild(arm1);

        auto* j2 = Object::New<Joint3D>();
        j2->SetName("j2");
        j2->SetJointType(JointType::Revolute);
        j2->SetParentLink("base");
        j2->SetChildLink("arm2");
        j2->SetAxis({0.0, 1.0, 0.0});
        j2->SetLowerLimit(-3.14);
        j2->SetUpperLimit(3.14);
        j2->SetEffortLimit(5.0);
        j2->SetDriveMode(JointDriveMode::Motor);
        base->AddChild(j2);

        auto* arm2 = Object::New<Link3D>();
        arm2->SetName("arm2");
        arm2->SetPosition({-0.3, 0.0, 0.0});
        arm2->SetHasInertial(true);
        arm2->SetMass(1.0);
        arm2->SetInertiaDiagonal({0.04, 0.04, 0.04});
        j2->AddChild(arm2);

        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
        ASSERT_TRUE(BuildWorldFromScene(world, robot));
        ASSERT_TRUE(world->SetJointControl("two_joint_bot", "j1", PhysicsJointControlMode::Effort, 2.0));
        ASSERT_TRUE(world->SetJointControl("two_joint_bot", "j2", PhysicsJointControlMode::Effort, 1.5));
        ASSERT_TRUE(world->Step(0.002).completed);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, 2.0, 1e-4);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[1].effort, 1.5, 1e-4);

        ASSERT_TRUE(world->ResetJointState("two_joint_bot", "j1", 0.4, 0.0));
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].effort, 0.0, 1e-6);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[0].applied_effort, 0.0, 1e-6);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[1].effort, 1.5, 1e-4);
        EXPECT_NEAR(world->GetSceneState().robots[0].joints[1].applied_effort, 1.5, 1e-4);

        Object::Delete(robot);
    }

    // Part C: Multi-env isolation — ResetEnvironmentJointState(1, ...) clears ONLY env 1 immediately;
    // env 0 retains its pre-reset effort untouched.
    {
        auto* robot = make_single_joint_robot("batch_reset_effort_bot", JointDriveMode::Motor, 0.6);
        Ref<PhysicsWorld> batch = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, zero_g);
        ASSERT_TRUE(BuildWorldFromScene(batch, robot));
        ASSERT_TRUE(batch->ConfigureEnvironmentBatch(2));

        ASSERT_TRUE(batch->SetEnvironmentJointControl(
                0, "batch_reset_effort_bot", "hinge", PhysicsJointControlMode::Effort, 2.0));
        ASSERT_TRUE(batch->SetEnvironmentJointControl(
                1, "batch_reset_effort_bot", "hinge", PhysicsJointControlMode::Effort, 2.0));
        ASSERT_TRUE(batch->StepEnvironmentBatch(0.002, 1, 2));
        EXPECT_NEAR(batch->GetEnvironmentState(0)->robots[0].joints[0].effort, 2.0, 1e-4);
        EXPECT_NEAR(batch->GetEnvironmentState(1)->robots[0].joints[0].effort, 2.0, 1e-4);

        ASSERT_TRUE(batch->ResetEnvironmentJointState(1, "batch_reset_effort_bot", "hinge", 0.6, 0.0));
        EXPECT_NEAR(batch->GetEnvironmentState(1)->robots[0].joints[0].effort, 0.0, 1e-6);
        EXPECT_NEAR(batch->GetEnvironmentState(1)->robots[0].joints[0].applied_effort, 0.0, 1e-6);
        EXPECT_NEAR(batch->GetEnvironmentState(0)->robots[0].joints[0].effort, 2.0, 1e-4);
        EXPECT_NEAR(batch->GetEnvironmentState(0)->robots[0].joints[0].applied_effort, 2.0, 1e-4);

        Object::Delete(robot);
    }
}

TEST(TestPhysicsServer, mujoco_fixed_base_excludes_adjacent_parent_child_but_keeps_world_obstacle_contacts) {
    using namespace gobot;
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto* scene_root = Object::New<Node3D>();
    scene_root->SetName("Scene");

    auto* robot = Object::New<Robot3D>();
    robot->SetName("FixedBaseBot");
    scene_root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    auto* base_col = Object::New<CollisionShape3D>();
    base_col->SetName("base_col");
    base_col->SetPosition({0.0, 0.0, 0.20});
    auto base_box = MakeRef<BoxShape3D>();
    base_box->SetSize({0.40, 0.40, 0.40});
    base_col->SetShape(base_box);
    base->AddChild(base_col);
    robot->AddChild(base);

    auto* j1 = Object::New<Joint3D>();
    j1->SetName("joint1");
    j1->SetJointType(JointType::Revolute);
    j1->SetParentLink("base_link");
    j1->SetChildLink("link1");
    j1->SetPosition({0.0, 0.0, 0.30});
    j1->SetAxis({0.0, 0.0, 1.0});
    base->AddChild(j1);

    // link1 box overlaps base_link box vertically across joint1 AND touches a loose world wall.
    auto* link1 = Object::New<Link3D>();
    link1->SetName("link1");
    auto* l1_col = Object::New<CollisionShape3D>();
    l1_col->SetName("link1_col");
    auto l1_box = MakeRef<BoxShape3D>();
    l1_box->SetSize({0.40, 0.40, 0.40});
    l1_col->SetShape(l1_box);
    link1->AddChild(l1_col);
    j1->AddChild(link1);

    auto* wall = Object::New<Node3D>();
    wall->SetName("WorldWall");
    wall->SetPosition({0.35, 0.0, 0.30});
    auto* wall_col = Object::New<CollisionShape3D>();
    wall_col->SetName("WallShape");
    auto wall_box = MakeRef<BoxShape3D>();
    wall_box->SetSize({0.40, 0.40, 0.40});
    wall_col->SetShape(wall_box);
    wall->AddChild(wall_col);
    scene_root->AddChild(wall);

    PhysicsServer physics_server;
    PhysicsWorldSettings settings;
    settings.gravity = Vector3::Zero();
    settings.fixed_time_step = 0.002;
    Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(world, scene_root));

    ASSERT_TRUE(world->Step(0.002).completed);
    const PhysicsSceneState& state = world->GetSceneState();
    bool saw_parent_child_contact = false;
    bool saw_wall_contact = false;
    for (const PhysicsContactState& c : state.contacts) {
        const bool is_parent_child =
                (c.robot_name == "FixedBaseBot" && c.other_robot_name == "FixedBaseBot") &&
                ((c.link_name == "base_link" && c.other_link_name == "link1") ||
                 (c.link_name == "link1" && c.other_link_name == "base_link"));
        if (is_parent_child) {
            saw_parent_child_contact = true;
        }
        if (c.robot_name == "FixedBaseBot" && c.link_name == "link1" && c.other_robot_name.empty()) {
            saw_wall_contact = true;
        }
    }
    EXPECT_FALSE(saw_parent_child_contact);
    EXPECT_TRUE(saw_wall_contact);

    Object::Delete(scene_root);
}

#ifdef GOBOT_HAS_MUJOCO
TEST(TestPhysicsServer, mujoco_multi_joint_body_planar_base_and_validation) {
    using namespace gobot;

    auto* root = Object::New<Node3D>();
    root->SetName("SceneRoot");

    auto* robot = Object::New<Robot3D>();
    robot->SetName("mobile_bot");
    root->AddChild(robot);

    // Chained 3-DoF planar mobile base on one body: base_x -> base_y -> base_yaw -> base_link.
    auto* jx = Object::New<Joint3D>();
    jx->SetName("base_x_joint");
    jx->SetJointType(JointType::Prismatic);
    jx->SetChildLink("base_link");
    jx->SetAxis({1.0, 0.0, 0.0});
    jx->SetJointPosition(0.25);
    jx->SetInitialPosition(0.25);
    jx->SetDriveMode(JointDriveMode::Velocity);
    jx->SetDriveDamping(500.0);
    jx->SetForceLowerLimit(-5000.0);
    jx->SetForceUpperLimit(5000.0);
    robot->AddChild(jx);

    auto* jy = Object::New<Joint3D>();
    jy->SetName("base_y_joint");
    jy->SetJointType(JointType::Prismatic);
    jy->SetChildLink("base_link");
    jy->SetAxis({0.0, 1.0, 0.0});
    jy->SetJointPosition(-0.15);
    jy->SetInitialPosition(-0.15);
    jy->SetDriveMode(JointDriveMode::Velocity);
    jy->SetDriveDamping(500.0);
    jy->SetForceLowerLimit(-5000.0);
    jy->SetForceUpperLimit(5000.0);
    jx->AddChild(jy);

    auto* jyaw = Object::New<Joint3D>();
    jyaw->SetName("base_yaw_joint");
    jyaw->SetJointType(JointType::Revolute);
    jyaw->SetChildLink("base_link");
    jyaw->SetAxis({0.0, 0.0, 1.0});
    jyaw->SetJointPosition(0.35);
    jyaw->SetInitialPosition(0.35);
    jyaw->SetDriveMode(JointDriveMode::Velocity);
    jyaw->SetDriveDamping(200.0);
    jyaw->SetForceLowerLimit(-2000.0);
    jyaw->SetForceUpperLimit(2000.0);
    jy->AddChild(jyaw);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetHasInertial(true);
    base->SetMass(20.0);
    base->SetInertiaDiagonal({1.0, 1.0, 1.5});
    base->SetGravityCompensation(1.0);
    jyaw->AddChild(base);

    PhysicsServer physics_server;
    PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.fixed_time_step = 0.002;
    Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();

    const PhysicsSceneArtifact* artifact = world->GetSceneArtifact();
    ASSERT_NE(artifact, nullptr);
    EXPECT_EQ(artifact->nq, 3);
    EXPECT_EQ(artifact->nv, 3);
    EXPECT_EQ(artifact->nu, 3);
    EXPECT_EQ(artifact->njoint, 3);
    EXPECT_NE(artifact->content.find("name=\"mobile_bot_base_x_joint\""), std::string::npos);
    EXPECT_NE(artifact->content.find("name=\"mobile_bot_base_y_joint\""), std::string::npos);
    EXPECT_NE(artifact->content.find("name=\"mobile_bot_base_yaw_joint\""), std::string::npos);

    // Initial positions should be synchronized onto all 3 joints on the same body.
    const auto find_joint = [](const PhysicsSceneState& s, const std::string& name) -> const PhysicsJointState* {
        for (const auto& j : s.robots.front().joints) {
            if (j.joint_name == name) return &j;
        }
        return nullptr;
    };
    const PhysicsSceneState& init_state = world->GetSceneState();
    ASSERT_EQ(init_state.robots.size(), 1);
    ASSERT_NE(find_joint(init_state, "base_x_joint"), nullptr);
    EXPECT_NEAR(find_joint(init_state, "base_x_joint")->position, 0.25, 1e-6);
    EXPECT_NEAR(find_joint(init_state, "base_y_joint")->position, -0.15, 1e-6);
    EXPECT_NEAR(find_joint(init_state, "base_yaw_joint")->position, 0.35, 1e-6);

    // Command velocity on all 3 planar DOFs simultaneously and verify motion.
    ASSERT_TRUE(world->SetJointControl("mobile_bot", "base_x_joint", PhysicsJointControlMode::Velocity, RealType(0.5)));
    ASSERT_TRUE(world->SetJointControl("mobile_bot", "base_y_joint", PhysicsJointControlMode::Velocity, RealType(-0.25)));
    ASSERT_TRUE(world->SetJointControl("mobile_bot", "base_yaw_joint", PhysicsJointControlMode::Velocity, RealType(0.4)));
    for (int step = 0; step < 100; ++step) {
        ASSERT_TRUE(world->Step(0.002).completed);
    }
    const PhysicsSceneState& moved = world->GetSceneState();
    EXPECT_GT(find_joint(moved, "base_x_joint")->position, 0.30);
    EXPECT_LT(find_joint(moved, "base_y_joint")->position, -0.17);
    EXPECT_GT(find_joint(moved, "base_yaw_joint")->position, 0.39);
    Object::Delete(root);

    // Negative validations on multi-joint bodies (direct MuJoCoSceneCompiler checks).
    auto make_bad_snapshot = []() {
        PhysicsSceneSnapshot snap;
        PhysicsRobotSnapshot r;
        r.name = "bad_bot";
        PhysicsLinkSnapshot l0;
        l0.name = "link0";
        l0.mass = 1.0;
        l0.inertia_diagonal = {0.1, 0.1, 0.1};
        PhysicsLinkSnapshot l1;
        l1.name = "link1";
        l1.mass = 1.0;
        l1.inertia_diagonal = {0.1, 0.1, 0.1};
        PhysicsLinkSnapshot l2;
        l2.name = "link2";
        l2.mass = 1.0;
        l2.inertia_diagonal = {0.1, 0.1, 0.1};
        r.links = {l0, l1, l2};
        snap.robots = {r};
        return snap;
    };

    // 1. Conflicting parent_link across multi-joint body.
    {
        PhysicsSceneSnapshot snap = make_bad_snapshot();
        PhysicsJointSnapshot j1;
        j1.name = "j1";
        j1.joint_type = static_cast<int>(JointType::Revolute);
        j1.parent_link = "link0";
        j1.child_link = "link2";
        PhysicsJointSnapshot j2 = j1;
        j2.name = "j2";
        j2.parent_link = "link1";
        snap.robots[0].joints = {j1, j2};
        PhysicsSceneArtifact out;
        std::string err;
        EXPECT_FALSE(MuJoCoSceneCompiler::Compile(snap, {}, &out, &err));
        EXPECT_NE(err.find("conflicting parent_link"), std::string::npos) << err;
    }

    // 2. Mixing Fixed and Revolute on same body.
    {
        PhysicsSceneSnapshot snap = make_bad_snapshot();
        PhysicsJointSnapshot j1;
        j1.name = "j1";
        j1.joint_type = static_cast<int>(JointType::Fixed);
        j1.parent_link = "link0";
        j1.child_link = "link1";
        PhysicsJointSnapshot j2 = j1;
        j2.name = "j2";
        j2.joint_type = static_cast<int>(JointType::Revolute);
        snap.robots[0].joints = {j1, j2};
        PhysicsSceneArtifact out;
        std::string err;
        EXPECT_FALSE(MuJoCoSceneCompiler::Compile(snap, {}, &out, &err));
        EXPECT_NE(err.find("mix Fixed and movable"), std::string::npos) << err;
    }

    // 3. Combining Floating with another joint on same body.
    {
        PhysicsSceneSnapshot snap = make_bad_snapshot();
        PhysicsJointSnapshot j1;
        j1.name = "j1";
        j1.joint_type = static_cast<int>(JointType::Floating);
        j1.child_link = "link0";
        PhysicsJointSnapshot j2 = j1;
        j2.name = "j2";
        j2.joint_type = static_cast<int>(JointType::Revolute);
        snap.robots[0].joints = {j1, j2};
        PhysicsSceneArtifact out;
        std::string err;
        EXPECT_FALSE(MuJoCoSceneCompiler::Compile(snap, {}, &out, &err));
        EXPECT_NE(err.find("Floating"), std::string::npos) << err;
    }

    // 4. Monolithic JointType::Planar rejected explicitly instead of degrading to hinge.
    {
        PhysicsSceneSnapshot snap = make_bad_snapshot();
        PhysicsJointSnapshot j1;
        j1.name = "j_planar";
        j1.joint_type = static_cast<int>(JointType::Planar);
        j1.child_link = "link0";
        snap.robots[0].joints = {j1};
        PhysicsSceneArtifact out;
        std::string err;
        EXPECT_FALSE(MuJoCoSceneCompiler::Compile(snap, {}, &out, &err));
        EXPECT_NE(err.find("Planar"), std::string::npos) << err;
    }
}

TEST(TestPhysicsServer, mujoco_link_gravity_compensation_cancels_sag) {
    using namespace gobot;

    auto* root = Object::New<Node3D>();
    root->SetName("GravCompScene");

    auto build_pendulum = [&](const std::string& name, RealType gravcomp, RealType y_pos) {
        auto* robot = Object::New<Robot3D>();
        robot->SetName(name);
        robot->SetPosition({0.0, y_pos, 1.0});
        root->AddChild(robot);

        auto* mount = Object::New<Link3D>();
        mount->SetName("mount");
        robot->AddChild(mount);

        auto* hinge = Object::New<Joint3D>();
        hinge->SetName("shoulder");
        hinge->SetJointType(JointType::Revolute);
        hinge->SetParentLink("mount");
        hinge->SetChildLink("arm");
        hinge->SetAxis({0.0, 1.0, 0.0});
        mount->AddChild(hinge);

        auto* arm = Object::New<Link3D>();
        arm->SetName("arm");
        arm->SetHasInertial(true);
        arm->SetMass(2.0);
        arm->SetCenterOfMass({0.3, 0.0, 0.0});
        arm->SetInertiaDiagonal({0.02, 0.05, 0.05});
        arm->SetGravityCompensation(gravcomp);
        hinge->AddChild(arm);
        return arm;
    };

    auto* comp_arm = build_pendulum("comp_bot", 1.0, 0.0);
    build_pendulum("uncomp_bot", 0.0, 1.0);

    // Property validator rejects negative or NaN gravcomp.
    EXPECT_FALSE(comp_arm->ValidatePropertyValue("gravity_compensation", Variant(RealType(-0.5))));
    EXPECT_FALSE(comp_arm->ValidatePropertyValue(
            "gravity_compensation", Variant(std::numeric_limits<RealType>::quiet_NaN())));
    EXPECT_TRUE(comp_arm->ValidatePropertyValue("gravity_compensation", Variant(RealType(1.0))));

    PhysicsServer physics_server;
    PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.fixed_time_step = 0.002;
    Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();

    const PhysicsSceneArtifact* artifact = world->GetSceneArtifact();
    ASSERT_NE(artifact, nullptr);
    EXPECT_NE(artifact->content.find("name=\"comp_bot_arm\""), std::string::npos);
    EXPECT_NE(artifact->content.find("gravcomp=\"1\""), std::string::npos);

    for (int step = 0; step < 100; ++step) {
        ASSERT_TRUE(world->Step(0.002).completed);
    }

    const PhysicsSceneState& state = world->GetSceneState();
    ASSERT_EQ(state.robots.size(), 2);
    const double q_comp = state.robots[0].joints[0].position;
    const double q_uncomp = state.robots[1].joints[0].position;
    EXPECT_NEAR(q_comp, 0.0, 1e-6);
    EXPECT_GT(std::abs(q_uncomp), 0.15);

    Object::Delete(root);
}

TEST(TestPhysicsServer, mujoco_mimic_joint_equality_tracks_master_and_validates) {
    using namespace gobot;

    auto* root = Object::New<Node3D>();
    root->SetName("MimicScene");

    auto* robot = Object::New<Robot3D>();
    robot->SetName("gripper_bot");
    root->AddChild(robot);

    auto* palm = Object::New<Link3D>();
    palm->SetName("palm");
    robot->AddChild(palm);

    auto* master = Object::New<Joint3D>();
    master->SetName("moving_jaw_joint");
    master->SetJointType(JointType::Prismatic);
    master->SetParentLink("palm");
    master->SetChildLink("moving_jaw");
    master->SetAxis({1.0, 0.0, 0.0});
    master->SetLowerLimit(-0.10);
    master->SetUpperLimit(0.10);
    master->SetDamping(2.0);
    master->SetDriveMode(JointDriveMode::Position);
    master->SetDriveStiffness(800.0);
    master->SetDriveDamping(40.0);
    master->SetForceLowerLimit(-200.0);
    master->SetForceUpperLimit(200.0);
    palm->AddChild(master);

    auto* jaw1 = Object::New<Link3D>();
    jaw1->SetName("moving_jaw");
    jaw1->SetHasInertial(true);
    jaw1->SetMass(0.2);
    jaw1->SetInertiaDiagonal({0.001, 0.001, 0.001});
    jaw1->SetGravityCompensation(1.0);
    master->AddChild(jaw1);

    auto* follower = Object::New<Joint3D>();
    follower->SetName("counter_jaw_joint");
    follower->SetJointType(JointType::Prismatic);
    follower->SetParentLink("palm");
    follower->SetChildLink("counter_jaw");
    follower->SetAxis({1.0, 0.0, 0.0});
    follower->SetLowerLimit(-0.20);
    follower->SetUpperLimit(0.20);
    follower->SetDamping(1.0);
    follower->SetMimicJoint("moving_jaw_joint");
    follower->SetMimicMultiplier(-1.5);
    follower->SetMimicOffset(0.02);
    follower->SetMimicCompliance(RealType(0.006 * 0.006));
    follower->SetMimicDampingRatio(RealType(0.95));
    follower->SetMimicImpedance({RealType(0.95), RealType(0.99), RealType(0.001), RealType(0.5), RealType(2.0)});
    palm->AddChild(follower);

    auto* jaw2 = Object::New<Link3D>();
    jaw2->SetName("counter_jaw");
    jaw2->SetHasInertial(true);
    jaw2->SetMass(0.2);
    jaw2->SetInertiaDiagonal({0.001, 0.001, 0.001});
    jaw2->SetGravityCompensation(1.0);
    follower->AddChild(jaw2);

    PhysicsServer physics_server;
    PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.fixed_time_step = 0.002;
    Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();

    const PhysicsSceneArtifact* artifact = world->GetSceneArtifact();
    ASSERT_NE(artifact, nullptr);
    EXPECT_NE(artifact->content.find("<equality>"), std::string::npos);
    EXPECT_NE(artifact->content.find("joint1=\"gripper_bot_counter_jaw_joint\""), std::string::npos);
    EXPECT_NE(artifact->content.find("joint2=\"gripper_bot_moving_jaw_joint\""), std::string::npos);
    constexpr double kAttrTol = 1e-12;
    const auto eq_solref = ParseXmlElementNumericAttr(
            artifact->content, "name=\"gripper_bot_counter_jaw_joint_mimic\"", "solref");
    ASSERT_EQ(eq_solref.size(), 2u) << artifact->content;
    EXPECT_NEAR(eq_solref[0], 0.006, kAttrTol);
    EXPECT_NEAR(eq_solref[1], 0.95, kAttrTol);

    const auto eq_solimp = ParseXmlElementNumericAttr(
            artifact->content, "name=\"gripper_bot_counter_jaw_joint_mimic\"", "solimp");
    ASSERT_GE(eq_solimp.size(), 2u) << artifact->content;
    ASSERT_LE(eq_solimp.size(), 5u) << artifact->content;
    constexpr std::array<double, 5> kDefaultSolimp{0.9, 0.95, 0.001, 0.5, 2.0};
    constexpr std::array<double, 5> kExpectedSolimp{0.95, 0.99, 0.001, 0.5, 2.0};
    for (std::size_t i = 0; i < 5; ++i) {
        const double effective = i < eq_solimp.size() ? eq_solimp[i] : kDefaultSolimp[i];
        EXPECT_NEAR(effective, kExpectedSolimp[i], kAttrTol);
    }

    ASSERT_TRUE(world->SetJointControl("gripper_bot", "moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.04)));
    for (int step = 0; step < 250; ++step) {
        ASSERT_TRUE(world->Step(0.002).completed);
    }

    const PhysicsSceneState& state = world->GetSceneState();
    ASSERT_EQ(state.robots.size(), 1);
    double q_master = 0.0;
    double q_follower = 0.0;
    for (const auto& j : state.robots[0].joints) {
        if (j.joint_name == "moving_jaw_joint") q_master = j.position;
        if (j.joint_name == "counter_jaw_joint") q_follower = j.position;
    }
    EXPECT_NEAR(q_master, 0.04, 2e-3);
    EXPECT_NEAR(q_follower, 0.02 + (-1.5) * q_master, 2e-3);

    // Negative validation checks in PhysicsSceneCompiler.
    {
        // Self-mimic.
        follower->SetMimicJoint("counter_jaw_joint");
        CompiledPhysicsScene compiled;
        std::string err;
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &err));
        EXPECT_NE(err.find("cannot mimic itself"), std::string::npos) << err;
    }
    {
        // Missing target joint.
        follower->SetMimicJoint("nonexistent_joint");
        CompiledPhysicsScene compiled;
        std::string err;
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &err));
        EXPECT_NE(err.find("not authored"), std::string::npos) << err;
    }
    {
        // Cyclic mimic (moving_jaw -> counter_jaw -> moving_jaw).
        follower->SetMimicJoint("moving_jaw_joint");
        master->SetMimicJoint("counter_jaw_joint");
        CompiledPhysicsScene compiled;
        std::string err;
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &err));
        EXPECT_NE(err.find("Cyclic mimic_joint"), std::string::npos) << err;
        master->SetMimicJoint("");
    }
    {
        // Non-1-DoF mimic target rejected.
        master->SetJointType(JointType::Ball);
        follower->SetMimicJoint("moving_jaw_joint");
        CompiledPhysicsScene compiled;
        std::string err;
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &err));
        EXPECT_NE(err.find("1-DoF"), std::string::npos) << err;
        master->SetJointType(JointType::Prismatic);
    }
    {
        // Invalid mimic_impedance and zero damping ratio in compliance mode rejected by MuJoCo compiler.
        CompiledPhysicsScene compiled;
        std::string err;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(root, &compiled, &err)) << err;
        PhysicsSceneSnapshot bad_imp = compiled.snapshot;
        bad_imp.robots.front().joints[1].mimic_impedance = {0.99f, 0.5f, 0.001f, 0.5f, 2.0f};
        PhysicsSceneArtifact dummy;
        EXPECT_FALSE(PhysicsServer::CompileSceneArtifact(
                PhysicsBackendType::MuJoCoCpu, bad_imp, settings, &dummy, &err));
        EXPECT_NE(err.find("Invalid constraint"), std::string::npos) << err;

        PhysicsSceneSnapshot bad_ratio = compiled.snapshot;
        bad_ratio.robots.front().joints[1].mimic_damping_ratio = 0.0;
        EXPECT_FALSE(PhysicsServer::CompileSceneArtifact(
                PhysicsBackendType::MuJoCoCpu, bad_ratio, settings, &dummy, &err));
        EXPECT_NE(err.find("Invalid constraint"), std::string::npos) << err;

        PhysicsSceneSnapshot bad_ref = compiled.snapshot;
        bad_ref.robots.front().joints[0].joint_reference_position =
                std::numeric_limits<RealType>::quiet_NaN();
        EXPECT_FALSE(PhysicsServer::CompileSceneArtifact(
                PhysicsBackendType::MuJoCoCpu, bad_ref, settings, &dummy, &err));
        EXPECT_NE(err.find("joint_reference_position"), std::string::npos) << err;
    }

    Object::Delete(root);
}

TEST(TestPhysicsServer, mujoco_loose_static_collision_preserves_stable_names_and_dedups) {
    using namespace gobot;

    auto* root = Object::New<Node3D>();
    root->SetName("Workstation");

    auto* box_body = Object::New<RigidBody3D>();
    box_body->SetName("parcel_0");
    box_body->SetPosition({0.0, 0.0, 0.11});
    box_body->SetHasInertial(true);
    box_body->SetMass(1.0);
    box_body->SetInertiaDiagonal({0.01, 0.01, 0.01});
    auto* box_col = Object::New<CollisionShape3D>();
    box_col->SetName("parcel_geom");
    auto parcel_box = MakeRef<BoxShape3D>();
    parcel_box->SetSize({0.2, 0.2, 0.2});
    box_col->SetShape(parcel_box);
    box_body->AddChild(box_col);
    root->AddChild(box_body);

    auto add_loose = [&](const std::string& parent_name,
                         const std::string& shape_name,
                         const Vector3& pos) {
        auto* parent = Object::New<Node3D>();
        parent->SetName(parent_name);
        parent->SetPosition(pos);
        auto* col = Object::New<CollisionShape3D>();
        col->SetName(shape_name);
        auto shape = MakeRef<BoxShape3D>();
        shape->SetSize({1.0, 1.0, 0.1});
        col->SetShape(shape);
        parent->AddChild(col);
        root->AddChild(parent);
        return col;
    };

    // 1. Named pickup table top right under parcel_0.
    add_loose("PickupTable", "pickup_table_top", {0.0, 0.0, -0.05});
    // 2. Name with special characters (sanitized).
    add_loose("Pallet", "pallet-deck-0", {2.0, 0.0, -0.05});
    // 3. Duplicate loose name under a different parent (deterministically deduped to _2).
    add_loose("DropTable", "pickup_table_top", {4.0, 0.0, -0.05});
    // 4. Loose name colliding with a robot geom name (`parcel_0_parcel_geom` -> deduped to _2).
    add_loose("CollisionCheck", "parcel_0_parcel_geom", {6.0, 0.0, -0.05});

    CompiledPhysicsScene compiled;
    std::string compile_err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(root, &compiled, &compile_err)) << compile_err;
    ASSERT_EQ(compiled.snapshot.loose_collision_shapes.size(), 4);
    const std::uint64_t expected_table_stable_id =
            compiled.snapshot.loose_collision_shapes[0].stable_id;

    PhysicsServer physics_server;
    PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.fixed_time_step = 0.002;
    Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(world->Build(compiled.snapshot)) << world->GetLastError();

    const PhysicsSceneArtifact* artifact = world->GetSceneArtifact();
    ASSERT_NE(artifact, nullptr);
    EXPECT_NE(artifact->content.find("name=\"pickup_table_top\""), std::string::npos) << artifact->content;
    EXPECT_NE(artifact->content.find("name=\"pallet_deck_0\""), std::string::npos) << artifact->content;
    EXPECT_NE(artifact->content.find("name=\"pickup_table_top_2\""), std::string::npos) << artifact->content;
    EXPECT_NE(artifact->content.find("name=\"parcel_0_parcel_geom_2\""), std::string::npos) << artifact->content;

    // Step until parcel_0 contacts pickup_table_top and verify contact binding reports preserved name + stable_id.
    bool saw_pickup_contact = false;
    for (int step = 0; step < 50; ++step) {
        ASSERT_TRUE(world->Step(0.002).completed);
        for (const PhysicsContactState& c : world->GetSceneState().contacts) {
            if (c.robot_name == "parcel_0" && c.other_robot_name.empty()) {
                if (c.other_shape_name == "pickup_table_top" &&
                    c.other_shape_stable_id == expected_table_stable_id) {
                    saw_pickup_contact = true;
                }
            }
        }
        if (saw_pickup_contact) {
            break;
        }
    }
    EXPECT_TRUE(saw_pickup_contact);

    Object::Delete(root);
}

TEST(TestPhysicsServer, mujoco_joint_mounted_dual_arm_shared_tool_parity_and_isolation) {
    using namespace gobot;

    const auto make_box_col = [](const std::string& name, const Vector3& size, const Vector3& pos) {
        auto* col = Object::New<CollisionShape3D>();
        col->SetName(name);
        col->SetPosition(pos);
        auto box = MakeRef<BoxShape3D>();
        box->SetSize(size);
        col->SetShape(box);
        return col;
    };

    // Build ONE standalone reusable articulated gripper Robot3D asset with actuators,
    // mimic equality (custom solref/solimp), IMU sensor, named collisions, and exclusions.
    const auto build_gripper_subtree = [&](Robot3D* container,
                                           const std::string& pfx,
                                           Link3D* attach_parent_link) {
        const auto scoped = [&](const std::string& n) { return pfx.empty() ? n : (pfx + n); };
        auto* palm = Object::New<Link3D>();
        palm->SetName(scoped("palm"));
        palm->SetPosition({0.0, 0.0, -0.05});
        palm->SetHasInertial(true);
        palm->SetMass(0.45);
        palm->SetCenterOfMass({0.0, 0.0, -0.01});
        palm->SetInertiaDiagonal({0.002, 0.0025, 0.0015});
        palm->SetGravityCompensation(1.0);
        palm->AddChild(make_box_col(scoped("palm_col"), {0.06, 0.08, 0.04}, {0.0, 0.0, 0.0}));

        auto* imu = Object::New<IMUSensor3D>();
        imu->SetName(scoped("palm_imu"));
        imu->SetPosition({0.0, 0.0, -0.02});
        palm->AddChild(imu);

        auto* master = Object::New<Joint3D>();
        master->SetName(scoped("moving_jaw_joint"));
        master->SetPosition({-0.06, 0.0, -0.03});
        master->SetJointType(JointType::Prismatic);
        master->SetParentLink(scoped("palm"));
        master->SetChildLink(scoped("moving_jaw"));
        master->SetAxis({1.0, 0.0, 0.0});
        master->SetLowerLimit(-0.08);
        master->SetUpperLimit(0.08);
        master->SetDamping(1.5);
        master->SetDriveMode(JointDriveMode::Position);
        master->SetDriveStiffness(900.0);
        master->SetDriveDamping(45.0);
        master->SetForceLowerLimit(-150.0);
        master->SetForceUpperLimit(150.0);
        palm->AddChild(master);

        auto* jaw1 = Object::New<Link3D>();
        jaw1->SetName(scoped("moving_jaw"));
        jaw1->SetHasInertial(true);
        jaw1->SetMass(0.15);
        jaw1->SetInertiaDiagonal({0.0005, 0.0005, 0.0005});
        jaw1->SetGravityCompensation(1.0);
        jaw1->AddChild(make_box_col(scoped("moving_jaw_col"), {0.015, 0.04, 0.05}, {0.0, 0.0, -0.025}));
        master->AddChild(jaw1);

        auto* follower = Object::New<Joint3D>();
        follower->SetName(scoped("counter_jaw_joint"));
        follower->SetPosition({0.06, 0.0, -0.03});
        follower->SetJointType(JointType::Prismatic);
        follower->SetParentLink(scoped("palm"));
        follower->SetChildLink(scoped("counter_jaw"));
        follower->SetAxis({1.0, 0.0, 0.0});
        follower->SetLowerLimit(-0.15);
        follower->SetUpperLimit(0.15);
        follower->SetDamping(1.0);
        follower->SetMimicJoint(scoped("moving_jaw_joint"));
        follower->SetMimicMultiplier(-1.5);
        follower->SetMimicOffset(0.02);
        follower->SetMimicCompliance(RealType(0.005 * 0.005));
        follower->SetMimicDampingRatio(RealType(0.95));
        follower->SetMimicImpedance({RealType(0.95), RealType(0.99), RealType(0.001), RealType(0.5), RealType(2.0)});
        palm->AddChild(follower);

        auto* jaw2 = Object::New<Link3D>();
        jaw2->SetName(scoped("counter_jaw"));
        jaw2->SetHasInertial(true);
        jaw2->SetMass(0.15);
        jaw2->SetInertiaDiagonal({0.0005, 0.0005, 0.0005});
        jaw2->SetGravityCompensation(1.0);
        jaw2->AddChild(make_box_col(scoped("counter_jaw_col"), {0.015, 0.04, 0.05}, {0.0, 0.0, -0.025}));
        follower->AddChild(jaw2);

        if (attach_parent_link != nullptr) {
            auto* weld = Object::New<Joint3D>();
            weld->SetName(scoped("mount"));
            weld->SetJointType(JointType::Fixed);
            weld->SetParentLink(attach_parent_link->GetName());
            weld->SetChildLink(palm->GetName());
            attach_parent_link->AddChild(weld);
            weld->AddChild(palm);
        } else {
            container->AddChild(palm);
        }
        auto excl = container->GetCollisionExclusions();
        excl.push_back({scoped("palm"), scoped("moving_jaw")});
        excl.push_back({scoped("palm"), scoped("counter_jaw")});
        container->SetCollisionExclusions(std::move(excl));
    };

    auto* tool_template = Object::New<Robot3D>();
    tool_template->SetName("gripper_tool");
    build_gripper_subtree(tool_template, "", nullptr);
    auto tool_packed = MakeRef<PackedScene>();
    ASSERT_TRUE(tool_packed->Pack(tool_template));
    Object::Delete(tool_template);

    const auto build_dual_arm_base = [&](const std::string& scene_name,
                                         Robot3D** out_bot,
                                         Link3D** out_left_flange,
                                         Link3D** out_right_flange) {
        auto* root = Object::New<Node3D>();
        root->SetName(scene_name);

        auto* bot = Object::New<Robot3D>();
        bot->SetName("dual_arm_bot");
        root->AddChild(bot);

        auto* torso = Object::New<Link3D>();
        torso->SetName("torso");
        torso->SetPosition({0.0, 0.0, 0.8});
        torso->SetHasInertial(true);
        torso->SetMass(5.0);
        torso->SetInertiaDiagonal({0.1, 0.1, 0.1});
        torso->AddChild(make_box_col("torso_col", {0.2, 0.3, 0.4}, {0.0, 0.0, 0.0}));
        bot->AddChild(torso);

        const auto add_arm = [&](const std::string& side, RealType y_offset) -> Link3D* {
            auto* shoulder = Object::New<Joint3D>();
            shoulder->SetName(side + "_shoulder");
            shoulder->SetPosition({0.0, y_offset, 0.1});
            shoulder->SetJointType(JointType::Revolute);
            shoulder->SetParentLink("torso");
            shoulder->SetChildLink(side + "_arm");
            shoulder->SetAxis({0.0, 1.0, 0.0});
            shoulder->SetLowerLimit(-1.5);
            shoulder->SetUpperLimit(1.5);
            shoulder->SetDamping(2.0);
            shoulder->SetDriveMode(JointDriveMode::Position);
            shoulder->SetDriveStiffness(600.0);
            shoulder->SetDriveDamping(40.0);
            shoulder->SetForceLowerLimit(-200.0);
            shoulder->SetForceUpperLimit(200.0);
            torso->AddChild(shoulder);

            auto* arm = Object::New<Link3D>();
            arm->SetName(side + "_arm");
            arm->SetPosition({0.25, 0.0, 0.0});
            arm->SetHasInertial(true);
            arm->SetMass(1.2);
            arm->SetInertiaDiagonal({0.01, 0.02, 0.02});
            arm->SetGravityCompensation(1.0);
            arm->AddChild(make_box_col(side + "_arm_col", {0.2, 0.06, 0.06}, {-0.1, 0.0, 0.0}));
            shoulder->AddChild(arm);

            auto* flange_joint = Object::New<Joint3D>();
            flange_joint->SetName(side + "_flange_joint");
            flange_joint->SetPosition({0.15, 0.0, 0.0});
            flange_joint->SetJointType(JointType::Fixed);
            flange_joint->SetParentLink(side + "_arm");
            flange_joint->SetChildLink(side + "_flange");
            arm->AddChild(flange_joint);

            auto* flange = Object::New<Link3D>();
            flange->SetName(side + "_flange");
            flange->SetHasInertial(true);
            flange->SetMass(0.0);
            flange->SetInertiaDiagonal({0.0, 0.0, 0.0});
            flange_joint->AddChild(flange);
            return flange;
        };

        *out_left_flange = add_arm("left", 0.25);
        *out_right_flange = add_arm("right", -0.25);
        *out_bot = bot;
        return root;
    };

    // 1. Modular scene: mount the EXACT SAME tool_packed onto BOTH left_tool and right_tool!
    Robot3D* mod_bot = nullptr;
    Link3D* mod_left_flange = nullptr;
    Link3D* mod_right_flange = nullptr;
    Node3D* mod_root = build_dual_arm_base("ModularScene", &mod_bot, &mod_left_flange, &mod_right_flange);

    auto* left_mount = Object::New<Joint3D>();
    left_mount->SetName("left_tool");
    left_mount->SetJointType(JointType::Fixed);
    // Intentionally leave parent_link & child_link empty to verify automatic structural binding.
    mod_left_flange->AddChild(left_mount);
    auto* left_tool_inst = Object::PointerCastTo<Robot3D>(tool_packed->Instantiate());
    ASSERT_NE(left_tool_inst, nullptr);
    left_tool_inst->SetSceneInstance(tool_packed);
    // Keep default root name "gripper_tool" on BOTH sides to prove scope prefix disambiguates!
    left_mount->AddChild(left_tool_inst);

    auto* right_mount = Object::New<Joint3D>();
    right_mount->SetName("right_tool");
    right_mount->SetJointType(JointType::Fixed);
    mod_right_flange->AddChild(right_mount);
    auto* right_tool_inst = Object::PointerCastTo<Robot3D>(tool_packed->Instantiate());
    ASSERT_NE(right_tool_inst, nullptr);
    right_tool_inst->SetSceneInstance(tool_packed);
    right_mount->AddChild(right_tool_inst);

    EXPECT_TRUE(left_tool_inst->IsMountedSubRobot());
    EXPECT_TRUE(right_tool_inst->IsMountedSubRobot());
    EXPECT_FALSE(mod_bot->IsMountedSubRobot());
    EXPECT_EQ(Robot3D::FindOwningRobot(left_tool_inst), mod_bot);
    EXPECT_EQ(Robot3D::FindOwningRobot(right_tool_inst), mod_bot);

    // 2. Monolithic baseline scene with identical geometry, inertias, joints, and exclusions.
    Robot3D* mono_bot = nullptr;
    Link3D* mono_left_flange = nullptr;
    Link3D* mono_right_flange = nullptr;
    Node3D* mono_root = build_dual_arm_base("MonolithicScene", &mono_bot, &mono_left_flange, &mono_right_flange);
    build_gripper_subtree(mono_bot, "left_mono_", mono_left_flange);
    build_gripper_subtree(mono_bot, "right_mono_", mono_right_flange);

    CompiledPhysicsScene mod_compiled;
    CompiledPhysicsScene mono_compiled;
    std::string err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(mod_root, &mod_compiled, &err)) << err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(mono_root, &mono_compiled, &err)) << err;

    ASSERT_EQ(mod_compiled.snapshot.robots.size(), 1u);
    ASSERT_EQ(mono_compiled.snapshot.robots.size(), 1u);
    const PhysicsRobotSnapshot& mod_robot = mod_compiled.snapshot.robots.front();
    const PhysicsRobotSnapshot& mono_robot = mono_compiled.snapshot.robots.front();

    EXPECT_EQ(mod_robot.links.size(), mono_robot.links.size());
    EXPECT_EQ(mod_robot.joints.size(), mono_robot.joints.size());
    EXPECT_EQ(mod_robot.sensors.size(), mono_robot.sensors.size());
    EXPECT_EQ(mod_robot.collision_exclusions.size(), mono_robot.collision_exclusions.size());

    // Verify exact total mass and CoM parity between modular and monolithic compilation.
    const auto compute_mass_and_com = [](const PhysicsRobotSnapshot& r) {
        double total_m = 0.0;
        Vector3 weighted_com = Vector3::Zero();
        for (const auto& l : r.links) {
            total_m += static_cast<double>(l.mass);
            weighted_com += static_cast<RealType>(l.mass) * (l.global_transform * l.center_of_mass);
        }
        return std::pair<double, Vector3>{total_m, weighted_com / static_cast<RealType>(total_m)};
    };
    const auto [mod_mass, mod_com] = compute_mass_and_com(mod_robot);
    const auto [mono_mass, mono_com] = compute_mass_and_com(mono_robot);
    EXPECT_NEAR(mod_mass, mono_mass, 1e-9);
    EXPECT_NEAR((mod_com - mono_com).norm(), 0.0, 1e-6);

    // Verify scoped names, mimic isolation, and unique stable_ids.
    const auto find_joint = [&](const std::string& name) -> const PhysicsJointSnapshot* {
        for (const auto& j : mod_robot.joints) {
            if (j.name == name) return &j;
        }
        return nullptr;
    };
    const auto* lj_mount = find_joint("left_tool");
    const auto* rj_mount = find_joint("right_tool");
    const auto* lj_master = find_joint("left_tool/moving_jaw_joint");
    const auto* lj_follower = find_joint("left_tool/counter_jaw_joint");
    const auto* rj_master = find_joint("right_tool/moving_jaw_joint");
    const auto* rj_follower = find_joint("right_tool/counter_jaw_joint");
    ASSERT_NE(lj_mount, nullptr);
    ASSERT_NE(rj_mount, nullptr);
    ASSERT_NE(lj_master, nullptr);
    ASSERT_NE(lj_follower, nullptr);
    ASSERT_NE(rj_master, nullptr);
    ASSERT_NE(rj_follower, nullptr);
    EXPECT_EQ(lj_mount->parent_link, "left_flange");
    EXPECT_EQ(lj_mount->child_link, "left_tool/palm");
    EXPECT_EQ(rj_mount->parent_link, "right_flange");
    EXPECT_EQ(rj_mount->child_link, "right_tool/palm");
    EXPECT_EQ(lj_follower->mimic_joint, "left_tool/moving_jaw_joint");
    EXPECT_EQ(rj_follower->mimic_joint, "right_tool/moving_jaw_joint");
    EXPECT_NE(lj_master->stable_id, rj_master->stable_id);
    EXPECT_NE(lj_master->scene_path, rj_master->scene_path);

    // 3. Simulate BOTH modular and monolithic in MuJoCo and verify FK parity & zero cross-talk!
    PhysicsServer physics_server;
    PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.fixed_time_step = 0.002;
    Ref<PhysicsWorld> mod_world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    Ref<PhysicsWorld> mono_world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(mod_world->Build(mod_compiled.snapshot)) << mod_world->GetLastError();
    ASSERT_TRUE(mono_world->Build(mono_compiled.snapshot)) << mono_world->GetLastError();

    // Command left shoulder + left jaw; hold right shoulder + right jaw at 0.
    ASSERT_TRUE(mod_world->SetJointControl("dual_arm_bot", "left_shoulder", PhysicsJointControlMode::Position, RealType(0.35)));
    ASSERT_TRUE(mod_world->SetJointControl("dual_arm_bot", "right_shoulder", PhysicsJointControlMode::Position, RealType(0.0)));
    ASSERT_TRUE(mod_world->SetJointControl("dual_arm_bot", "left_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.04)));
    ASSERT_TRUE(mod_world->SetJointControl("dual_arm_bot", "right_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.0)));

    ASSERT_TRUE(mono_world->SetJointControl("dual_arm_bot", "left_shoulder", PhysicsJointControlMode::Position, RealType(0.35)));
    ASSERT_TRUE(mono_world->SetJointControl("dual_arm_bot", "right_shoulder", PhysicsJointControlMode::Position, RealType(0.0)));
    ASSERT_TRUE(mono_world->SetJointControl("dual_arm_bot", "left_mono_moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.04)));
    ASSERT_TRUE(mono_world->SetJointControl("dual_arm_bot", "right_mono_moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.0)));

    for (int step = 0; step < 300; ++step) {
        ASSERT_TRUE(mod_world->Step(0.002).completed);
        ASSERT_TRUE(mono_world->Step(0.002).completed);
    }

    const auto get_joint_pos = [](const PhysicsRobotState& st, const std::string& name) {
        for (const auto& j : st.joints) {
            if (j.joint_name == name) return static_cast<double>(j.position);
        }
        return std::numeric_limits<double>::quiet_NaN();
    };
    const auto get_link_pos = [](const PhysicsRobotState& st, const std::string& name) -> Vector3 {
        for (const auto& l : st.links) {
            if (l.link_name == name) return Vector3(l.global_transform.translation());
        }
        return Vector3(std::numeric_limits<RealType>::quiet_NaN(), 0.0, 0.0);
    };

    const PhysicsRobotState& mod_st = mod_world->GetSceneState().robots.front();
    const PhysicsRobotState& mono_st = mono_world->GetSceneState().robots.front();

    // Independent left/right jaw actuation & mimic isolation.
    const double q_l_master = get_joint_pos(mod_st, "left_tool/moving_jaw_joint");
    const double q_l_follower = get_joint_pos(mod_st, "left_tool/counter_jaw_joint");
    const double q_r_master = get_joint_pos(mod_st, "right_tool/moving_jaw_joint");
    const double q_r_follower = get_joint_pos(mod_st, "right_tool/counter_jaw_joint");
    EXPECT_NEAR(q_l_master, 0.04, 2e-3);
    EXPECT_NEAR(q_l_follower, 0.02 + (-1.5) * q_l_master, 2e-3);
    EXPECT_NEAR(q_r_master, 0.0, 2e-3);
    EXPECT_NEAR(q_r_follower, 0.02, 2e-3);

    // Dynamic & FK parity against monolithic baseline across both arms and jaws!
    EXPECT_NEAR(q_l_master, get_joint_pos(mono_st, "left_mono_moving_jaw_joint"), 1e-5);
    EXPECT_NEAR(q_l_follower, get_joint_pos(mono_st, "left_mono_counter_jaw_joint"), 1e-5);
    EXPECT_NEAR(q_r_master, get_joint_pos(mono_st, "right_mono_moving_jaw_joint"), 1e-5);
    EXPECT_NEAR((get_link_pos(mod_st, "left_tool/moving_jaw") -
                 get_link_pos(mono_st, "left_mono_moving_jaw")).norm(), 0.0, 1e-5);
    EXPECT_NEAR((get_link_pos(mod_st, "right_tool/moving_jaw") -
                 get_link_pos(mono_st, "right_mono_moving_jaw")).norm(), 0.0, 1e-5);

    // Scoped IMU sensors on both sides must both exist and report finite readings.
    bool saw_left_imu = false;
    bool saw_right_imu = false;
    for (const auto& s : mod_st.sensors) {
        if (s.sensor_name == "left_tool/palm_imu" && !s.values.empty()) saw_left_imu = true;
        if (s.sensor_name == "right_tool/palm_imu" && !s.values.empty()) saw_right_imu = true;
    }
    EXPECT_TRUE(saw_left_imu);
    EXPECT_TRUE(saw_right_imu);

    // 4. Motion mode propagation + SimulationServer::SyncSceneFromState into mounted tool joints.
    mod_bot->SetMode(RobotMode::Motion);
    auto* left_jaw_node = Object::PointerCastTo<Joint3D>(
            left_tool_inst->GetNodeOrNull(NodePath("palm/moving_jaw_joint")));
    auto* right_jaw_node = Object::PointerCastTo<Joint3D>(
            right_tool_inst->GetNodeOrNull(NodePath("palm/moving_jaw_joint")));
    ASSERT_NE(left_jaw_node, nullptr);
    ASSERT_NE(right_jaw_node, nullptr);
    EXPECT_TRUE(left_jaw_node->IsMotionModeEnabled());
    EXPECT_TRUE(right_jaw_node->IsMotionModeEnabled());

    SimulationServer sim_server(PhysicsBackendType::MuJoCoCpu, false);
    sim_server.SetPhysicsWorldSettings(settings);
    sim_server.SetPaused(false);
    ASSERT_TRUE(sim_server.BuildWorldFromScene(mod_root)) << sim_server.GetLastError();
    ASSERT_TRUE(sim_server.GetWorld()->SetJointControl(
            "dual_arm_bot", "left_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(0.035)));
    ASSERT_TRUE(sim_server.GetWorld()->SetJointControl(
            "dual_arm_bot", "right_tool/moving_jaw_joint", PhysicsJointControlMode::Position, RealType(-0.02)));
    for (int step = 0; step < 250; ++step) {
        ASSERT_EQ(sim_server.Step(0.002), 1);
    }
    EXPECT_NEAR(left_jaw_node->GetJointPosition(), 0.035, 3e-3);
    EXPECT_NEAR(right_jaw_node->GetJointPosition(), -0.02, 3e-3);
    sim_server.ClearWorld();
    mod_bot->SetMode(RobotMode::Assembly);
    EXPECT_FALSE(left_jaw_node->IsMotionModeEnabled());
    EXPECT_FALSE(right_jaw_node->IsMotionModeEnabled());

    // 5. Independent property override on left_tool + PackedScene round-trip + left-only tool swap.
    ASSERT_TRUE(left_tool_inst->SetPropertyOverride(
            NodePath("palm/moving_jaw_joint"), "drive_stiffness", Variant(RealType(1234.0))));
    EXPECT_NEAR(left_jaw_node->GetDriveStiffness(), 1234.0, 1e-4);
    EXPECT_NEAR(right_jaw_node->GetDriveStiffness(), 900.0, 1e-4);

    for (const auto pack_mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
        auto scene_pack = MakeRef<PackedScene>();
        ASSERT_TRUE(scene_pack->Pack(mod_root, pack_mode));
        auto* reloaded = Object::PointerCastTo<Node3D>(scene_pack->Instantiate());
        ASSERT_NE(reloaded, nullptr);
        CompiledPhysicsScene re_compiled;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(reloaded, &re_compiled, &err)) << err;
        ASSERT_EQ(re_compiled.snapshot.robots.size(), 1u);
        double l_kp = 0.0;
        double r_kp = 0.0;
        for (const auto& j : re_compiled.snapshot.robots.front().joints) {
            if (j.name == "left_tool/moving_jaw_joint") l_kp = j.drive_stiffness;
            if (j.name == "right_tool/moving_jaw_joint") r_kp = j.drive_stiffness;
        }
        EXPECT_NEAR(l_kp, 1234.0, 1e-4);
        EXPECT_NEAR(r_kp, 900.0, 1e-4);
        Object::Delete(reloaded);
    }

    // Swap ONLY left_tool's child to an alternate 1-link rigid tool; right_tool must remain intact.
    auto* alt_tool = Object::New<Robot3D>();
    alt_tool->SetName("rigid_probe");
    auto* probe_link = Object::New<Link3D>();
    probe_link->SetName("probe_tip");
    probe_link->SetPosition({0.0, 0.0, -0.08});
    probe_link->SetHasInertial(true);
    probe_link->SetMass(0.25);
    probe_link->SetInertiaDiagonal({0.001, 0.001, 0.001});
    alt_tool->AddChild(probe_link);

    left_mount->RemoveChild(left_tool_inst);
    Object::Delete(left_tool_inst);
    left_mount->AddChild(alt_tool);

    CompiledPhysicsScene swapped_compiled;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(mod_root, &swapped_compiled, &err)) << err;
    ASSERT_EQ(swapped_compiled.snapshot.robots.size(), 1u);
    bool has_probe = false;
    bool has_right_palm = false;
    bool has_right_mimic = false;
    for (const auto& l : swapped_compiled.snapshot.robots.front().links) {
        if (l.name == "left_tool/probe_tip") has_probe = true;
        if (l.name == "right_tool/palm") has_right_palm = true;
        EXPECT_NE(l.name, "left_tool/palm");
    }
    for (const auto& j : swapped_compiled.snapshot.robots.front().joints) {
        if (j.name == "right_tool/counter_jaw_joint" && j.mimic_joint == "right_tool/moving_jaw_joint") {
            has_right_mimic = true;
        }
    }
    EXPECT_TRUE(has_probe);
    EXPECT_TRUE(has_right_palm);
    EXPECT_TRUE(has_right_mimic);
    Ref<PhysicsWorld> swapped_world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(swapped_world->Build(swapped_compiled.snapshot)) << swapped_world->GetLastError();

    Object::Delete(mod_root);
    Object::Delete(mono_root);
}

TEST(TestPhysicsServer, mujoco_joint_mounted_recursive_movable_virtual_root_and_independent_nested) {
    using namespace gobot;

    PhysicsServer physics_server;
    PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, -9.81};
    settings.fixed_time_step = 0.002;
    std::string err;

    // 1. Nested Robot3D NOT under a Joint3D preserves independent robot semantics!
    {
        auto* root = Object::New<Node3D>();
        root->SetName("NestedIndependent");
        auto* outer = Object::New<Robot3D>();
        outer->SetName("outer_bot");
        root->AddChild(outer);

        auto* base = Object::New<Link3D>();
        base->SetName("base");
        base->SetHasInertial(true);
        base->SetMass(2.0);
        base->SetInertiaDiagonal({0.05, 0.05, 0.05});
        outer->AddChild(base);

        auto* companion = Object::New<Robot3D>();
        companion->SetName("companion_bot");
        base->AddChild(companion); // Directly under Link3D, NO Joint3D!
        EXPECT_FALSE(companion->IsMountedSubRobot());

        auto* comp_link = Object::New<Link3D>();
        comp_link->SetName("base"); // Same link name is legal because it's a separate robot!
        comp_link->SetPosition({1.0, 0.0, 0.5});
        comp_link->SetHasInertial(true);
        comp_link->SetMass(1.0);
        comp_link->SetInertiaDiagonal({0.01, 0.01, 0.01});
        companion->AddChild(comp_link);

        CompiledPhysicsScene compiled;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(root, &compiled, &err)) << err;
        EXPECT_EQ(compiled.snapshot.robots.size(), 2u);
        Object::Delete(root);
    }

    // 2. Recursive 2-level mounting + movable Revolute mount + VirtualRoot bridging + shape collision guard.
    {
        auto* root = Object::New<Node3D>();
        root->SetName("RecursiveMountScene");
        auto* bot = Object::New<Robot3D>();
        bot->SetName("carrier_bot");
        root->AddChild(bot);

        auto* base = Object::New<Link3D>();
        base->SetName("base");
        base->SetPosition({0.0, 0.0, 1.0});
        base->SetHasInertial(true);
        base->SetMass(5.0);
        base->SetInertiaDiagonal({0.1, 0.1, 0.1});
        // Intentionally collide sanitized underscore form `arm_mount_arm_col` against scoped `arm_mount/arm_col`!
        auto* base_col = Object::New<CollisionShape3D>();
        base_col->SetName("arm_mount_arm_col");
        auto box_s = MakeRef<BoxShape3D>();
        box_s->SetSize({0.1, 0.1, 0.1});
        base_col->SetShape(box_s);
        base->AddChild(base_col);
        bot->AddChild(base);

        // Level 1: Fixed mount -> arm sub-robot (with VirtualRoot -> Fixed -> arm_link).
        auto* arm_mount = Object::New<Joint3D>();
        arm_mount->SetName("arm_mount");
        arm_mount->SetJointType(JointType::Fixed);
        base->AddChild(arm_mount);

        auto* arm_sub = Object::New<Robot3D>();
        arm_sub->SetName("arm_module");
        arm_mount->AddChild(arm_sub);

        auto* arm_vr = Object::New<Link3D>();
        arm_vr->SetName("arm_root");
        arm_vr->SetRole(LinkRole::VirtualRoot);
        arm_sub->AddChild(arm_vr);

        auto* arm_vr_fix = Object::New<Joint3D>();
        arm_vr_fix->SetName("arm_root_fix");
        arm_vr_fix->SetJointType(JointType::Fixed);
        arm_vr_fix->SetParentLink("arm_root");
        arm_vr_fix->SetChildLink("arm_link");
        arm_vr->AddChild(arm_vr_fix);

        auto* arm_link = Object::New<Link3D>();
        arm_link->SetName("arm_link");
        arm_link->SetPosition({0.3, 0.0, 0.0});
        arm_link->SetHasInertial(true);
        arm_link->SetMass(1.0);
        arm_link->SetInertiaDiagonal({0.01, 0.01, 0.01});
        auto* arm_col = Object::New<CollisionShape3D>();
        arm_col->SetName("arm_col"); // Becomes `arm_mount/arm_col` (must NOT collide with `arm_mount_arm_col`!)
        arm_col->SetShape(box_s);
        arm_link->AddChild(arm_col);
        arm_vr_fix->AddChild(arm_link);

        // Level 2: Movable Revolute mount -> tool sub-robot (with VirtualRoot -> Fixed -> tip).
        auto* wrist_roll = Object::New<Joint3D>();
        wrist_roll->SetName("wrist_roll");
        wrist_roll->SetPosition({0.2, 0.0, 0.0});
        wrist_roll->SetJointType(JointType::Revolute);
        wrist_roll->SetAxis({1.0, 0.0, 0.0});
        wrist_roll->SetLowerLimit(-3.0);
        wrist_roll->SetUpperLimit(3.0);
        wrist_roll->SetDamping(1.0);
        wrist_roll->SetDriveMode(JointDriveMode::Position);
        wrist_roll->SetDriveStiffness(300.0);
        wrist_roll->SetDriveDamping(4.0);
        wrist_roll->SetForceLowerLimit(-50.0);
        wrist_roll->SetForceUpperLimit(50.0);
        arm_link->AddChild(wrist_roll);

        auto* tool_sub = Object::New<Robot3D>();
        tool_sub->SetName("end_tool");
        wrist_roll->AddChild(tool_sub);

        auto* tool_vr = Object::New<Link3D>();
        tool_vr->SetName("tool_vr");
        tool_vr->SetRole(LinkRole::VirtualRoot);
        tool_sub->AddChild(tool_vr);

        auto* tool_vr_fix = Object::New<Joint3D>();
        tool_vr_fix->SetName("tool_vr_fix");
        tool_vr_fix->SetJointType(JointType::Fixed);
        tool_vr_fix->SetParentLink("tool_vr");
        tool_vr_fix->SetChildLink("tip");
        tool_vr->AddChild(tool_vr_fix);

        auto* tip = Object::New<Link3D>();
        tip->SetName("tip");
        tip->SetPosition({0.0, 0.15, 0.0});
        tip->SetHasInertial(true);
        tip->SetMass(0.3);
        tip->SetInertiaDiagonal({0.002, 0.002, 0.002});
        tip->SetGravityCompensation(1.0);
        tool_vr_fix->AddChild(tip);

        // Also mount a VirtualRoot -> Prismatic rail under a Fixed mount on base!
        auto* rail_mount = Object::New<Joint3D>();
        rail_mount->SetName("rail_mount");
        rail_mount->SetJointType(JointType::Fixed);
        base->AddChild(rail_mount);

        auto* rail_sub = Object::New<Robot3D>();
        rail_sub->SetName("rail_tool");
        rail_mount->AddChild(rail_sub);

        auto* rail_vr = Object::New<Link3D>();
        rail_vr->SetName("rail_world");
        rail_vr->SetRole(LinkRole::VirtualRoot);
        rail_sub->AddChild(rail_vr);

        auto* rail_slide = Object::New<Joint3D>();
        rail_slide->SetName("slide_joint");
        rail_slide->SetJointType(JointType::Prismatic);
        rail_slide->SetParentLink("rail_world");
        rail_slide->SetChildLink("carriage");
        rail_slide->SetAxis({0.0, 0.0, 1.0});
        rail_slide->SetLowerLimit(-0.2);
        rail_slide->SetUpperLimit(0.2);
        rail_slide->SetDamping(2.0);
        rail_slide->SetDriveMode(JointDriveMode::Position);
        rail_slide->SetDriveStiffness(500.0);
        rail_slide->SetDriveDamping(30.0);
        rail_slide->SetForceLowerLimit(-100.0);
        rail_slide->SetForceUpperLimit(100.0);
        rail_vr->AddChild(rail_slide);

        auto* carriage = Object::New<Link3D>();
        carriage->SetName("carriage");
        carriage->SetPosition({-0.3, 0.0, 0.0});
        carriage->SetHasInertial(true);
        carriage->SetMass(0.5);
        carriage->SetInertiaDiagonal({0.005, 0.005, 0.005});
        carriage->SetGravityCompensation(1.0);
        rail_slide->AddChild(carriage);

        CompiledPhysicsScene compiled;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(root, &compiled, &err)) << err;
        ASSERT_EQ(compiled.snapshot.robots.size(), 1u);

        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(world->Build(compiled.snapshot)) << world->GetLastError();

        // Actuate both the nested movable mount joint and the VirtualRoot prismatic rail!
        ASSERT_TRUE(world->SetJointControl("carrier_bot", "arm_mount/wrist_roll", PhysicsJointControlMode::Position, RealType(1.5707963)));
        ASSERT_TRUE(world->SetJointControl("carrier_bot", "rail_mount/slide_joint", PhysicsJointControlMode::Position, RealType(0.12)));
        for (int step = 0; step < 300; ++step) {
            ASSERT_TRUE(world->Step(0.002).completed);
        }

        const PhysicsRobotState& st = world->GetSceneState().robots.front();
        double wrist_q = 0.0;
        double rail_q = 0.0;
        Vector3 tip_pos = Vector3::Zero();
        for (const auto& j : st.joints) {
            if (j.joint_name == "arm_mount/wrist_roll") wrist_q = j.position;
            if (j.joint_name == "rail_mount/slide_joint") rail_q = j.position;
        }
        for (const auto& l : st.links) {
            if (l.link_name == "arm_mount/wrist_roll/tip") tip_pos = l.global_transform.translation();
        }
        EXPECT_NEAR(wrist_q, 1.5707963, 2e-2);
        EXPECT_NEAR(rail_q, 0.12, 5e-3);
        // Tip starts at local (0, 0.15, 0) from wrist_roll; after +90 deg about +X, +Y rotates to +Z!
        EXPECT_NEAR(tip_pos.z(), 1.15, 1e-2);
        Object::Delete(root);
    }
}

TEST(TestPhysicsServer, joint_mounted_sub_robot_validation_rejects_invalid_topologies) {
    using namespace gobot;

    const auto make_host = [](Link3D** out_base, Joint3D** out_mount) {
        auto* root = Object::New<Node3D>();
        root->SetName("HostScene");
        auto* bot = Object::New<Robot3D>();
        bot->SetName("host_bot");
        root->AddChild(bot);
        auto* base = Object::New<Link3D>();
        base->SetName("base");
        base->SetHasInertial(true);
        base->SetMass(1.0);
        base->SetInertiaDiagonal({0.01, 0.01, 0.01});
        bot->AddChild(base);
        auto* mount = Object::New<Joint3D>();
        mount->SetName("tool_mount");
        mount->SetJointType(JointType::Fixed);
        base->AddChild(mount);
        *out_base = base;
        *out_mount = mount;
        return root;
    };

    CompiledPhysicsScene compiled;
    std::string err;

    // 1. Mounted sub-robot with 0 links rejected.
    {
        Link3D* base = nullptr;
        Joint3D* mount = nullptr;
        Node3D* root = make_host(&base, &mount);
        auto* sub = Object::New<Robot3D>();
        sub->SetName("empty_tool");
        mount->AddChild(sub);
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &err));
        EXPECT_NE(err.find("contains no Link3D"), std::string::npos) << err;
        Object::Delete(root);
    }

    // 2. Mounted sub-robot with root Floating joint rejected.
    {
        Link3D* base = nullptr;
        Joint3D* mount = nullptr;
        Node3D* root = make_host(&base, &mount);
        auto* sub = Object::New<Robot3D>();
        sub->SetName("floating_tool");
        mount->AddChild(sub);
        auto* fj = Object::New<Joint3D>();
        fj->SetName("free");
        fj->SetJointType(JointType::Floating);
        fj->SetChildLink("body");
        sub->AddChild(fj);
        auto* body = Object::New<Link3D>();
        body->SetName("body");
        body->SetHasInertial(true);
        body->SetMass(0.5);
        body->SetInertiaDiagonal({0.01, 0.01, 0.01});
        fj->AddChild(body);
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &err));
        EXPECT_NE(err.find("Floating"), std::string::npos) << err;
        Object::Delete(root);
    }

    // 3. Mounted sub-robot with 2 disconnected physical root links rejected.
    {
        Link3D* base = nullptr;
        Joint3D* mount = nullptr;
        Node3D* root = make_host(&base, &mount);
        auto* sub = Object::New<Robot3D>();
        sub->SetName("two_root_tool");
        mount->AddChild(sub);
        for (const char* name : {"root_a", "root_b"}) {
            auto* l = Object::New<Link3D>();
            l->SetName(name);
            l->SetHasInertial(true);
            l->SetMass(0.2);
            l->SetInertiaDiagonal({0.001, 0.001, 0.001});
            sub->AddChild(l);
        }
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &err));
        EXPECT_NE(err.find("unattached root Link3D"), std::string::npos) << err;
        Object::Delete(root);
    }

    // 4. Mount Joint3D mixing a direct Link3D child and a mounted Robot3D rejected.
    {
        Link3D* base = nullptr;
        Joint3D* mount = nullptr;
        Node3D* root = make_host(&base, &mount);
        auto* direct = Object::New<Link3D>();
        direct->SetName("direct_link");
        direct->SetHasInertial(true);
        direct->SetMass(0.2);
        direct->SetInertiaDiagonal({0.001, 0.001, 0.001});
        mount->AddChild(direct);
        auto* sub = Object::New<Robot3D>();
        sub->SetName("tool_sub");
        auto* sub_link = Object::New<Link3D>();
        sub_link->SetName("palm");
        sub_link->SetHasInertial(true);
        sub_link->SetMass(0.2);
        sub_link->SetInertiaDiagonal({0.001, 0.001, 0.001});
        sub->AddChild(sub_link);
        mount->AddChild(sub);
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &err));
        EXPECT_NE(err.find("cannot mix a mounted Robot3D"), std::string::npos) << err;
        Object::Delete(root);
    }

    // 5. Mount Joint3D with no enclosing parent Link3D and empty parent_link rejected.
    {
        auto* root = Object::New<Node3D>();
        root->SetName("NoParentLinkScene");
        auto* bot = Object::New<Robot3D>();
        bot->SetName("host_bot");
        root->AddChild(bot);
        auto* mount = Object::New<Joint3D>();
        mount->SetName("orphan_mount");
        mount->SetJointType(JointType::Fixed);
        bot->AddChild(mount);
        auto* sub = Object::New<Robot3D>();
        sub->SetName("tool_sub");
        auto* sub_link = Object::New<Link3D>();
        sub_link->SetName("palm");
        sub_link->SetHasInertial(true);
        sub_link->SetMass(0.2);
        sub_link->SetInertiaDiagonal({0.001, 0.001, 0.001});
        sub->AddChild(sub_link);
        mount->AddChild(sub);
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &err));
        EXPECT_NE(err.find("parent Link3D"), std::string::npos) << err;
        Object::Delete(root);
    }

    // 6. Movable mount Joint3D onto a VirtualRoot with a movable outgoing joint rejected.
    {
        Link3D* base = nullptr;
        Joint3D* mount = nullptr;
        Node3D* root = make_host(&base, &mount);
        mount->SetJointType(JointType::Revolute);
        auto* sub = Object::New<Robot3D>();
        sub->SetName("rail_sub");
        mount->AddChild(sub);
        auto* vr = Object::New<Link3D>();
        vr->SetName("vr");
        vr->SetRole(LinkRole::VirtualRoot);
        sub->AddChild(vr);
        auto* slide = Object::New<Joint3D>();
        slide->SetName("slide");
        slide->SetJointType(JointType::Prismatic);
        slide->SetParentLink("vr");
        slide->SetChildLink("carriage");
        vr->AddChild(slide);
        auto* carriage = Object::New<Link3D>();
        carriage->SetName("carriage");
        carriage->SetHasInertial(true);
        carriage->SetMass(0.3);
        carriage->SetInertiaDiagonal({0.002, 0.002, 0.002});
        slide->AddChild(carriage);
        EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &err));
        EXPECT_NE(err.find("Movable mount Joint3D"), std::string::npos) << err;
        Object::Delete(root);
    }
}

TEST(TestPhysicsServer, mujoco_lazy_artifact_matches_compile_scene_artifact_and_preserves_keyframe_and_memory) {
    using namespace gobot;

    auto* root = Object::New<Node3D>();
    root->SetName("LazyArtifactScene");

    // Include terrain heightfield + articulated robot with mimic equality + free body with non-zero
    // initial state to exercise single-compile XML estimation, keyframe injection, and solimp fidelity.
    auto* terrain = Object::New<Terrain3D>();
    terrain->SetName("terrain");
    TerrainHeightField hf;
    hf.center = {0.0, 0.0, -0.5};
    hf.size = {4.0, 4.0};
    hf.rows = 5;
    hf.cols = 5;
    hf.heights.assign(25, 0.05);
    terrain->AddHeightField(hf);
    root->AddChild(terrain);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("opt_bot");
    root->AddChild(robot);

    auto* palm = Object::New<Link3D>();
    palm->SetName("palm");
    palm->SetHasInertial(true);
    palm->SetMass(2.0);
    palm->SetInertiaDiagonal({0.02, 0.02, 0.02});
    robot->AddChild(palm);

    auto* master = Object::New<Joint3D>();
    master->SetName("master_joint");
    master->SetJointType(JointType::Revolute);
    master->SetParentLink("palm");
    master->SetChildLink("arm");
    master->SetAxis({0.0, 1.0, 0.0});
    master->SetLowerLimit(-1.5);
    master->SetUpperLimit(1.5);
    master->SetJointReferencePosition(0.0);
    master->SetInitialPosition(0.25);
    master->SetInitialVelocity(-0.15);
    master->SetDriveMode(JointDriveMode::Position);
    master->SetDriveStiffness(150.0);
    master->SetDriveDamping(12.0);
    palm->AddChild(master);

    auto* arm = Object::New<Link3D>();
    arm->SetName("arm");
    arm->SetHasInertial(true);
    arm->SetMass(0.8);
    arm->SetInertiaDiagonal({0.01, 0.01, 0.01});
    master->AddChild(arm);

    auto* follower = Object::New<Joint3D>();
    follower->SetName("follower_joint");
    follower->SetJointType(JointType::Revolute);
    follower->SetParentLink("palm");
    follower->SetChildLink("counter");
    follower->SetAxis({0.0, 1.0, 0.0});
    follower->SetLowerLimit(-1.5);
    follower->SetUpperLimit(1.5);
    follower->SetMimicJoint("master_joint");
    follower->SetMimicMultiplier(-0.5);
    follower->SetMimicOffset(0.01);
    follower->SetMimicCompliance(RealType(0.004 * 0.004));
    follower->SetMimicDampingRatio(RealType(0.92));
    follower->SetMimicImpedance({RealType(0.94), RealType(0.98), RealType(0.002), RealType(0.45), RealType(2.2)});
    palm->AddChild(follower);

    auto* counter = Object::New<Link3D>();
    counter->SetName("counter");
    counter->SetHasInertial(true);
    counter->SetMass(0.4);
    counter->SetInertiaDiagonal({0.005, 0.005, 0.005});
    follower->AddChild(counter);

    auto* cargo = Object::New<RigidBody3D>();
    cargo->SetName("cargo");
    cargo->SetPosition({0.8, 0.1, 0.6});
    cargo->SetHasInertial(true);
    cargo->SetMass(1.0);
    cargo->SetInertiaDiagonal({0.01, 0.01, 0.01});
    cargo->SetInitialLinearVelocity({0.1, -0.2, 0.0});
    cargo->SetInitialAngularVelocity({0.0, 0.0, 0.3});
    auto* cargo_col = Object::New<CollisionShape3D>();
    cargo_col->SetName("cargo_box");
    auto cargo_box = MakeRef<BoxShape3D>();
    cargo_box->SetSize({0.15, 0.15, 0.15});
    cargo_col->SetShape(cargo_box);
    cargo->AddChild(cargo_col);
    root->AddChild(cargo);

    CompiledPhysicsScene compiled;
    std::string err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(root, &compiled, &err)) << err;

    for (const int memory_mb : {0, 64}) {
        PhysicsWorldSettings settings;
        settings.fixed_time_step = RealType(0.002);
        settings.gravity = {0.0, 0.0, -9.81};
        settings.mujoco_solver.memory_size_mb = memory_mb;

        PhysicsSceneArtifact direct_artifact;
        ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
                PhysicsBackendType::MuJoCoCpu, compiled.snapshot, settings, &direct_artifact, &err))
                << err;

        PhysicsServer physics_server;
        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(world.IsValid());
        ASSERT_TRUE(world->Build(compiled.snapshot)) << world->GetLastError();

        // Mutate runtime settings and step physics BEFORE ever calling GetSceneArtifact():
        // lazy serialization must still reproduce the exact build-time artifact byte-for-byte.
        PhysicsWorldSettings mutated = settings;
        mutated.gravity = {0.0, 0.0, -1.62};
        world->SetSettings(mutated);
        for (int s = 0; s < 5; ++s) {
            ASSERT_TRUE(world->Step(mutated.fixed_time_step).completed);
        }

        const PhysicsSceneArtifact* lazy_artifact = world->GetSceneArtifact();
        ASSERT_NE(lazy_artifact, nullptr);
        EXPECT_EQ(lazy_artifact->content_digest, direct_artifact.content_digest);
        EXPECT_EQ(lazy_artifact->content, direct_artifact.content);
        EXPECT_EQ(world->GetSceneArtifact(), lazy_artifact);

        if (memory_mb == 0) {
            EXPECT_NE(lazy_artifact->content.find("<size nkey=\"1\"/>"), std::string::npos);
        } else {
            EXPECT_NE(lazy_artifact->content.find("<size memory=\"64M\" nkey=\"1\"/>"), std::string::npos);
        }
        EXPECT_NE(lazy_artifact->content.find("<keyframe>"), std::string::npos);
        EXPECT_NE(lazy_artifact->content.find("<key name=\"initial_state\""), std::string::npos);
        EXPECT_NE(lazy_artifact->content.find("qpos=\""), std::string::npos);
        EXPECT_NE(lazy_artifact->content.find("qvel=\""), std::string::npos);
        EXPECT_NE(lazy_artifact->content.find("ctrl=\""), std::string::npos);

        // Verify single-compile preserved authored mimic solimp without double-compile mutation.
        constexpr double kTol = 1e-12;
        const auto eq_solimp = ParseXmlElementNumericAttr(
                lazy_artifact->content, "name=\"opt_bot_follower_joint_mimic\"", "solimp");
        ASSERT_EQ(eq_solimp.size(), 5u) << lazy_artifact->content;
        EXPECT_NEAR(eq_solimp[0], 0.94, kTol);
        EXPECT_NEAR(eq_solimp[1], 0.98, kTol);
        EXPECT_NEAR(eq_solimp[2], 0.002, kTol);
        EXPECT_NEAR(eq_solimp[3], 0.45, kTol);
        EXPECT_NEAR(eq_solimp[4], 2.2, kTol);
    }

    // Negative control: non-finite initial velocity must fail closed immediately during Build()
    // even when GetSceneArtifact() is never called.
    {
        PhysicsSceneSnapshot bad_snapshot = compiled.snapshot;
        ASSERT_FALSE(bad_snapshot.robots.empty());
        ASSERT_FALSE(bad_snapshot.robots.front().joints.empty());
        bad_snapshot.robots.front().joints.front().initial_velocity =
                std::numeric_limits<RealType>::quiet_NaN();

        PhysicsServer physics_server;
        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        ASSERT_TRUE(world.IsValid());
        EXPECT_FALSE(world->Build(bad_snapshot));
        EXPECT_NE(world->GetLastError().find("non-finite"), std::string::npos) << world->GetLastError();
    }

    Object::Delete(root);
}
#endif
