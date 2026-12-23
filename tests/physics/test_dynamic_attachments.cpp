/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "gobot/physics/backends/mujoco_physics_world.hpp"
#include "gobot/physics/physics_commands.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/physics/physics_types.hpp"
#include "gobot/simulation/queued_physics_world.hpp"
#include "gobot/simulation/simulation_state_frame.hpp"

namespace {

using namespace gobot;

PhysicsShapeSnapshot MakeBoxShape(const std::string& name,
                                  const Vector3& full_size,
                                  const Affine3& global_transform) {
    PhysicsShapeSnapshot shape;
    shape.name = name;
    shape.scene_path = "/" + name;
    shape.type = PhysicsShapeType::Box;
    shape.box_size = full_size;
    shape.global_transform = global_transform;
    return shape;
}

PhysicsRobotSnapshot MakeFreeBoxSnapshot(const std::string& name,
                                         const Vector3& pos,
                                         RealType mass,
                                         const Vector3& full_size = Vector3(0.2, 0.2, 0.2),
                                         const Vector3& com_offset = Vector3::Zero(),
                                         const Quaternion& orientation = Quaternion::Identity()) {
    PhysicsRobotSnapshot robot;
    robot.name = name;
    robot.scene_path = "/" + name;
    robot.standalone_rigid_body = true;
    robot.global_transform = Affine3::Identity();
    robot.global_transform.translation() = pos;
    robot.global_transform.linear() = orientation.normalized().toRotationMatrix();

    PhysicsLinkSnapshot link;
    link.name = name;
    link.scene_path = "/" + name;
    link.role = PhysicsLinkRole::Physical;
    link.has_inertial = true;
    link.global_transform = robot.global_transform;
    link.mass = mass;
    link.center_of_mass = com_offset;
    const RealType ix = mass * (full_size.y() * full_size.y() + full_size.z() * full_size.z()) / 12.0;
    const RealType iy = mass * (full_size.x() * full_size.x() + full_size.z() * full_size.z()) / 12.0;
    const RealType iz = mass * (full_size.x() * full_size.x() + full_size.y() * full_size.y()) / 12.0;
    link.inertia_diagonal = Vector3(ix, iy, iz);
    link.collision_shapes.push_back(MakeBoxShape(name + "_shape", full_size, link.global_transform));
    robot.links.push_back(std::move(link));
    return robot;
}

// Builds a 2-DOF overhead gantry robot (prismatic X + prismatic Z) with a tool flange link.
PhysicsRobotSnapshot MakeOverheadGantryRobot(const std::string& name, const Vector3& start_pos) {
    PhysicsRobotSnapshot robot;
    robot.name = name;
    robot.scene_path = "/" + name;
    robot.standalone_rigid_body = false;

    PhysicsLinkSnapshot base;
    base.name = "base";
    base.scene_path = "/" + name + "/base";
    base.has_inertial = true;
    base.mass = 10.0;
    base.inertia_diagonal = Vector3(0.2, 0.2, 0.2);
    base.global_transform = Affine3::Identity();
    base.global_transform.translation() = start_pos;
    robot.links.push_back(base);

    PhysicsLinkSnapshot carriage;
    carriage.name = "carriage_x";
    carriage.scene_path = "/" + name + "/carriage_x";
    carriage.has_inertial = true;
    carriage.mass = 2.0;
    carriage.inertia_diagonal = Vector3(0.05, 0.05, 0.05);
    carriage.global_transform = base.global_transform;
    robot.links.push_back(carriage);

    PhysicsLinkSnapshot tool;
    tool.name = "tool";
    tool.scene_path = "/" + name + "/tool";
    tool.has_inertial = true;
    tool.mass = 1.0;
    tool.inertia_diagonal = Vector3(0.02, 0.02, 0.02);
    tool.global_transform = base.global_transform;
    tool.collision_shapes.push_back(
            MakeBoxShape("tool_pad", Vector3(0.08, 0.08, 0.04), tool.global_transform));
    robot.links.push_back(tool);

    PhysicsJointSnapshot jx;
    jx.name = "slide_x";
    jx.scene_path = "/" + name + "/slide_x";
    jx.joint_type = static_cast<int>(JointType::Prismatic);
    jx.parent_link = "base";
    jx.child_link = "carriage_x";
    jx.global_transform = base.global_transform;
    jx.axis = Vector3::UnitX();
    jx.lower_limit = -2.0;
    jx.upper_limit = 2.0;
    jx.effort_limit = 2000.0;
    jx.velocity_limit = 5.0;
    jx.damping = 10.0;
    jx.drive_mode = static_cast<int>(JointDriveMode::Position);
    jx.drive_stiffness = 4000.0;
    jx.drive_damping = 200.0;
    robot.joints.push_back(jx);

    PhysicsJointSnapshot jz;
    jz.name = "slide_z";
    jz.scene_path = "/" + name + "/slide_z";
    jz.joint_type = static_cast<int>(JointType::Prismatic);
    jz.parent_link = "carriage_x";
    jz.child_link = "tool";
    jz.global_transform = base.global_transform;
    jz.axis = Vector3::UnitZ();
    jz.lower_limit = -2.0;
    jz.upper_limit = 2.0;
    jz.effort_limit = 2000.0;
    jz.velocity_limit = 5.0;
    jz.damping = 10.0;
    jz.drive_mode = static_cast<int>(JointDriveMode::Position);
    jz.drive_stiffness = 4000.0;
    jz.drive_damping = 200.0;
    robot.joints.push_back(jz);

    return robot;
}

// Floating rigid assembly with two rigidly attached opposite lever arms so pure zero-force
// torque couples can be applied via public PhysicsWorld::SetLinkExternalForce.
PhysicsRobotSnapshot MakeFloatingCoupledPayload(const std::string& name,
                                                const Vector3& pos,
                                                RealType mass,
                                                const Quaternion& orientation,
                                                RealType arm_half_span = 0.25) {
    PhysicsRobotSnapshot robot;
    robot.name = name;
    robot.scene_path = "/" + name;
    robot.standalone_rigid_body = false;

    Affine3 root_tf = Affine3::Identity();
    root_tf.translation() = pos;
    root_tf.linear() = orientation.normalized().toRotationMatrix();

    PhysicsLinkSnapshot world_virtual;
    world_virtual.name = "world_root";
    world_virtual.scene_path = "/" + name + "/world_root";
    world_virtual.role = PhysicsLinkRole::VirtualRoot;
    robot.links.push_back(world_virtual);

    PhysicsLinkSnapshot core;
    core.name = "core";
    core.scene_path = "/" + name + "/core";
    core.has_inertial = true;
    core.mass = mass;
    core.inertia_diagonal = Vector3(0.02, 0.02, 0.02);
    core.global_transform = root_tf;
    core.collision_shapes.push_back(
            MakeBoxShape(name + "_core", Vector3(0.16, 0.16, 0.16), core.global_transform));
    robot.links.push_back(core);

    const auto make_arm_link = [&](const std::string& link_name, const Vector3& local_offset) {
        PhysicsLinkSnapshot arm;
        arm.name = link_name;
        arm.scene_path = "/" + name + "/" + link_name;
        arm.has_inertial = true;
        arm.mass = 1.0e-4;
        arm.inertia_diagonal = Vector3(1.0e-6, 1.0e-6, 1.0e-6);
        arm.global_transform = root_tf;
        arm.global_transform.translation() = root_tf * local_offset;
        return arm;
    };
    robot.links.push_back(make_arm_link("arm_pos", Vector3(arm_half_span, 0.0, 0.0)));
    robot.links.push_back(make_arm_link("arm_neg", Vector3(-arm_half_span, 0.0, 0.0)));

    PhysicsJointSnapshot free_j;
    free_j.name = "root_free";
    free_j.scene_path = "/" + name + "/root_free";
    free_j.joint_type = static_cast<int>(JointType::Floating);
    free_j.parent_link = "world_root";
    free_j.child_link = "core";
    free_j.global_transform = root_tf;
    robot.joints.push_back(free_j);

    const auto make_fixed_joint = [&](const std::string& jname, const std::string& child) {
        PhysicsJointSnapshot j;
        j.name = jname;
        j.scene_path = "/" + name + "/" + jname;
        j.joint_type = static_cast<int>(JointType::Fixed);
        j.parent_link = "core";
        j.child_link = child;
        j.global_transform = root_tf;
        return j;
    };
    robot.joints.push_back(make_fixed_joint("fix_pos", "arm_pos"));
    robot.joints.push_back(make_fixed_joint("fix_neg", "arm_neg"));
    return robot;
}

PhysicsSceneSnapshot MakeTwoBoxGantryScene() {
    PhysicsSceneSnapshot snapshot;
    snapshot.scene_name = "gantry_two_box";
    snapshot.robots.push_back(MakeOverheadGantryRobot("gantry", Vector3(0.0, 0.0, 1.0)));
    snapshot.robots.push_back(MakeFreeBoxSnapshot("box_a", Vector3(0.0, 0.0, 0.85), 1.2));
    snapshot.robots.push_back(MakeFreeBoxSnapshot("box_b", Vector3(0.6, 0.0, 0.85), 2.3));
    return snapshot;
}

const PhysicsLinkState* FindLink(const PhysicsSceneState& state,
                                 const std::string& robot_name,
                                 const std::string& link_name) {
    for (const auto& robot : state.robots) {
        if (robot.name != robot_name) continue;
        for (const auto& link : robot.links) {
            if (link.link_name == link_name) return &link;
        }
    }
    return nullptr;
}

Ref<PhysicsWorld> BuildMuJoCoWorld(const PhysicsSceneSnapshot& snapshot,
                                   const PhysicsWorldSettings& settings) {
    PhysicsServer server;
    Ref<PhysicsWorld> world = server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    if (!world.IsValid() || !world->IsAvailable()) return {};
    if (!world->Build(snapshot)) return {};
    return world;
}

TEST(TestDynamicAttachments, S31a_PoolCapacitySemanticsAutoDisabledExplicit) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    // 1. Default Auto with 0 scene demand -> 0 slots, zero extra equalities, no runtime expansion.
    {
        PhysicsWorldSettings settings;
        EXPECT_EQ(settings.dynamic_attachment_pool.mode, DynamicAttachmentPoolMode::Auto);
        auto world = BuildMuJoCoWorld(MakeTwoBoxGantryScene(), settings);
        ASSERT_TRUE(world.IsValid());
        EXPECT_TRUE(world->GetCapabilities().dynamic_attachments);
        EXPECT_EQ(world->GetDynamicAttachmentPoolCapacity(), (DynamicAttachmentPoolCapacity{0, 0}));
        ASSERT_NE(world->GetSceneArtifact(), nullptr);
        EXPECT_EQ(world->GetSceneArtifact()->dynamic_weld_slot_count, 0u);
        EXPECT_EQ(world->GetSceneArtifact()->dynamic_connect_slot_count, 0u);
        EXPECT_EQ(world->GetSceneArtifact()->content.find("gobot_dyn_weld_"), std::string::npos);
        EXPECT_TRUE(world->GetSceneState().dynamic_attachments.empty());

        DynamicAttachmentSpec spec;
        spec.body_a = {"gantry", "tool"};
        spec.body_b = {"box_a", "box_a"};
        std::string err;
        EXPECT_FALSE(world->CreateDynamicAttachment(spec, 0, &err).IsValid());
        EXPECT_FALSE(err.empty());
    }

    // 2. Auto with scene-declared demand (weld=2, connect=1) -> allocates exact (2, 1).
    {
        auto snapshot = MakeTwoBoxGantryScene();
        snapshot.required_dynamic_weld_slots = 2;
        snapshot.required_dynamic_connect_slots = 1;
        PhysicsWorldSettings settings;
        auto world = BuildMuJoCoWorld(snapshot, settings);
        ASSERT_TRUE(world.IsValid());
        EXPECT_EQ(world->GetDynamicAttachmentPoolCapacity(), (DynamicAttachmentPoolCapacity{2, 1}));
        EXPECT_EQ(world->GetSceneState().dynamic_attachments.size(), 3u);
    }

    // 3. Disabled rejects scene with > 0 demand; succeeds when demand == 0.
    {
        PhysicsServer server;
        PhysicsWorldSettings settings;
        settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Disabled();

        auto snapshot_with_demand = MakeTwoBoxGantryScene();
        snapshot_with_demand.required_dynamic_weld_slots = 1;
        auto failing_world = server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(failing_world.IsValid());
        EXPECT_FALSE(failing_world->Build(snapshot_with_demand));
        EXPECT_FALSE(failing_world->GetLastError().empty());

        auto ok_world = BuildMuJoCoWorld(MakeTwoBoxGantryScene(), settings);
        ASSERT_TRUE(ok_world.IsValid());
        EXPECT_EQ(ok_world->GetDynamicAttachmentPoolCapacity(), (DynamicAttachmentPoolCapacity{0, 0}));
    }

    // 4. Explicit smaller than scene demand fails at compile time.
    {
        PhysicsServer server;
        PhysicsWorldSettings settings;
        settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(1, 0);
        auto snapshot = MakeTwoBoxGantryScene();
        snapshot.required_dynamic_weld_slots = 2;
        auto world = server.CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
        ASSERT_TRUE(world.IsValid());
        EXPECT_FALSE(world->Build(snapshot));
        EXPECT_FALSE(world->GetLastError().empty());
    }

    // 5. Separate Weld / Connect pools: filling Weld pool does not exhaust Connect pool,
    //    no runtime auto-expansion, and cross-pool rebind is rejected.
    {
        PhysicsWorldSettings settings;
        settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(1, 1);
        auto world = BuildMuJoCoWorld(MakeTwoBoxGantryScene(), settings);
        ASSERT_TRUE(world.IsValid());
        EXPECT_EQ(world->GetDynamicAttachmentPoolCapacity(), (DynamicAttachmentPoolCapacity{1, 1}));

        DynamicAttachmentSpec weld_a;
        weld_a.attachment_id = "w_a";
        weld_a.type = DynamicAttachmentType::Weld;
        weld_a.body_a = {"gantry", "tool"};
        weld_a.body_b = {"box_a", "box_a"};
        const auto h_w = world->CreateDynamicAttachment(weld_a);
        ASSERT_TRUE(h_w.IsValid());

        DynamicAttachmentSpec weld_b = weld_a;
        weld_b.attachment_id = "w_b";
        weld_b.body_b = {"box_b", "box_b"};
        std::string err;
        EXPECT_FALSE(world->CreateDynamicAttachment(weld_b, 0, &err).IsValid());

        DynamicAttachmentSpec conn_b = weld_b;
        conn_b.attachment_id = "c_b";
        conn_b.type = DynamicAttachmentType::Connect;
        const auto h_c = world->CreateDynamicAttachment(conn_b);
        ASSERT_TRUE(h_c.IsValid());
        EXPECT_EQ(h_c.slot, 1u);

        // Cross-pool rebind rejected; existing Weld remains intact.
        DynamicAttachmentHandle ignored;
        EXPECT_FALSE(world->RebindDynamicAttachment(h_w, conn_b, 0, &ignored, &err));
        ASSERT_NE(world->GetDynamicAttachmentState(h_w), nullptr);
        EXPECT_TRUE(world->GetDynamicAttachmentState(h_w)->active);
    }
}

TEST(TestDynamicAttachments, S31a_AttachLiftCarryReleaseAndValidationGuards) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.002;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(2, 1);
    auto world = BuildMuJoCoWorld(MakeTwoBoxGantryScene(), settings);
    ASSERT_TRUE(world.IsValid());
    const std::string initial_digest = world->GetSceneArtifact()->content_digest;

    // Validation guards: self-attach, world-world, missing body, non-finite, bad torquescale.
    {
        std::string err;
        DynamicAttachmentSpec bad;
        bad.body_a = {"box_a", "box_a"};
        bad.body_b = {"box_a", "box_a"};
        EXPECT_FALSE(world->CreateDynamicAttachment(bad, 0, &err).IsValid());

        bad.body_a = DynamicAttachmentBodyRef::World();
        bad.body_b = DynamicAttachmentBodyRef::World();
        EXPECT_FALSE(world->CreateDynamicAttachment(bad, 0, &err).IsValid());

        bad.body_a = {"gantry", "nonexistent_link"};
        bad.body_b = {"box_a", "box_a"};
        EXPECT_FALSE(world->CreateDynamicAttachment(bad, 0, &err).IsValid());

        bad.body_a = {"gantry", "tool"};
        bad.anchor_a_local = Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0);
        EXPECT_FALSE(world->CreateDynamicAttachment(bad, 0, &err).IsValid());

        bad.anchor_a_local = Vector3d::Zero();
        bad.compliance.torquescale = 0.0;
        EXPECT_FALSE(world->CreateDynamicAttachment(bad, 0, &err).IsValid());
    }

    // Hold gantry at origin, attach box_a via Weld.
    ASSERT_TRUE(world->SetJointControl("gantry", "slide_x", PhysicsJointControlMode::Position, 0.0));
    ASSERT_TRUE(world->SetJointControl("gantry", "slide_z", PhysicsJointControlMode::Position, 0.0));

    DynamicAttachmentSpec spec_a;
    spec_a.attachment_id = "carry_a";
    spec_a.type = DynamicAttachmentType::Weld;
    spec_a.body_a = {"gantry", "tool"};
    spec_a.body_b = {"box_a", "box_a"};
    spec_a.capture_current_relative_pose = true;
    const auto h_a = world->CreateDynamicAttachment(spec_a);
    ASSERT_TRUE(h_a.IsValid());

    // Duplicate non-empty attachment_id rejected.
    EXPECT_FALSE(world->CreateDynamicAttachment(spec_a).IsValid());

    // Immediately after attach, before first step: PendingFirstStep with zero wrench.
    const auto* pre_step = world->GetDynamicAttachmentState(h_a);
    ASSERT_NE(pre_step, nullptr);
    EXPECT_TRUE(pre_step->active);
    EXPECT_EQ(pre_step->wrench_validity, AttachmentWrenchValidity::PendingFirstStep);
    EXPECT_DOUBLE_EQ(pre_step->force_world.norm(), 0.0);
    EXPECT_DOUBLE_EQ(pre_step->torque_world.norm(), 0.0);

    // Lift +0.40 m and translate +0.30 m horizontally while carrying box_a.
    ASSERT_TRUE(world->SetJointControl("gantry", "slide_z", PhysicsJointControlMode::Position, 0.40));
    ASSERT_TRUE(world->SetJointControl("gantry", "slide_x", PhysicsJointControlMode::Position, 0.30));
    for (int i = 0; i < 400; ++i) {
        ASSERT_TRUE(world->Step(settings.fixed_time_step).completed);
    }

    // Zero model recompilation occurred.
    EXPECT_EQ(world->GetSceneArtifact()->content_digest, initial_digest);

    const auto* tool_after = FindLink(world->GetSceneState(), "gantry", "tool");
    const auto* box_a_after = FindLink(world->GetSceneState(), "box_a", "box_a");
    ASSERT_NE(tool_after, nullptr);
    ASSERT_NE(box_a_after, nullptr);
    EXPECT_NEAR(tool_after->global_transform.translation().x(), 0.30, 0.02);
    EXPECT_NEAR(tool_after->global_transform.translation().z(), 1.40, 0.02);
    EXPECT_NEAR(box_a_after->global_transform.translation().x(), 0.30, 0.02);
    EXPECT_NEAR(box_a_after->global_transform.translation().z(), 1.25, 0.02);

    const auto* carried_state = world->GetDynamicAttachmentState(h_a);
    ASSERT_NE(carried_state, nullptr);
    EXPECT_EQ(carried_state->wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_NEAR(carried_state->force_world.z(), -1.2 * 9.81, 0.25);

    // Update compliance live while attached.
    DynamicAttachmentCompliance softer;
    softer.solref = {0.015, 1.0};
    softer.torquescale = 1.5;
    ASSERT_TRUE(world->UpdateDynamicAttachmentCompliance(h_a, softer));
    EXPECT_DOUBLE_EQ(world->GetDynamicAttachmentState(h_a)->compliance.solref[0], 0.015);
    EXPECT_DOUBLE_EQ(world->GetDynamicAttachmentState(h_a)->compliance.torquescale, 1.5);

    // Release box_a and verify free fall.
    const double z_before_release = box_a_after->global_transform.translation().z();
    ASSERT_TRUE(world->ReleaseDynamicAttachment(h_a));
    EXPECT_EQ(world->GetDynamicAttachmentState(h_a), nullptr);
    for (int i = 0; i < 80; ++i) {
        ASSERT_TRUE(world->Step(settings.fixed_time_step).completed);
    }
    const double z_after_release =
            FindLink(world->GetSceneState(), "box_a", "box_a")->global_transform.translation().z();
    EXPECT_LT(z_after_release, z_before_release - 0.10);

    // Test Connect (3-DOF ball joint): hanging from offset anchor produces pure force and zero couple.
    world->Reset();
    DynamicAttachmentSpec conn_spec;
    conn_spec.attachment_id = "pendulum";
    conn_spec.type = DynamicAttachmentType::Connect;
    conn_spec.body_a = DynamicAttachmentBodyRef::World();
    conn_spec.body_b = {"box_a", "box_a"};
    conn_spec.capture_current_relative_pose = false;
    conn_spec.anchor_a_local = Vector3d(0.08, 0.0, 0.95);
    conn_spec.anchor_b_local = Vector3d(0.08, 0.0, 0.10);
    const auto h_conn = world->CreateDynamicAttachment(conn_spec);
    ASSERT_TRUE(h_conn.IsValid());
    for (int i = 0; i < 100; ++i) {
        ASSERT_TRUE(world->Step(settings.fixed_time_step).completed);
    }
    const auto* conn_state = world->GetDynamicAttachmentState(h_conn);
    ASSERT_NE(conn_state, nullptr);
    EXPECT_EQ(conn_state->wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_DOUBLE_EQ(conn_state->torque_world.norm(), 0.0);
    EXPECT_LT(conn_state->force_world.z(), -5.0);
    // Box should have swung/tilted freely about the ball joint.
    const auto* box_swing = FindLink(world->GetSceneState(), "box_a", "box_a");
    EXPECT_GT(std::abs(box_swing->angular_velocity.norm()), 0.1);
}

TEST(TestDynamicAttachments, S31a_GenerationalHandlesRejectStaleCommands) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsWorldSettings settings;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(1, 0);
    auto world = BuildMuJoCoWorld(MakeTwoBoxGantryScene(), settings);
    ASSERT_TRUE(world.IsValid());

    DynamicAttachmentSpec spec_a;
    spec_a.attachment_id = "slot_reuse_a";
    spec_a.body_a = {"gantry", "tool"};
    spec_a.body_b = {"box_a", "box_a"};

    DynamicAttachmentSpec spec_b;
    spec_b.attachment_id = "slot_reuse_b";
    spec_b.body_a = {"gantry", "tool"};
    spec_b.body_b = {"box_b", "box_b"};

    // Attach A -> slot 0 gen1; release A; attach B -> reuses slot 0 with gen2 > gen1.
    const auto h_a = world->CreateDynamicAttachment(spec_a);
    ASSERT_TRUE(h_a.IsValid());
    ASSERT_TRUE(world->ReleaseDynamicAttachment(h_a));
    const auto h_b = world->CreateDynamicAttachment(spec_b);
    ASSERT_TRUE(h_b.IsValid());
    EXPECT_EQ(h_b.slot, h_a.slot);
    EXPECT_GT(h_b.generation, h_a.generation);

    // Late release / compliance / rebind carrying stale h_a MUST be rejected without harming box_b!
    std::string err;
    EXPECT_FALSE(world->ReleaseDynamicAttachment(h_a, 0, &err));
    EXPECT_FALSE(world->UpdateDynamicAttachmentCompliance(h_a, DynamicAttachmentCompliance{}, 0, &err));
    DynamicAttachmentHandle ignored;
    EXPECT_FALSE(world->RebindDynamicAttachment(h_a, spec_a, 0, &ignored, &err));
    ASSERT_NE(world->GetDynamicAttachmentState(h_b), nullptr);
    EXPECT_EQ(world->GetDynamicAttachmentState(h_b)->attachment_id, "slot_reuse_b");

    // Atomic Rebind bumps generation and invalidates h_b.
    DynamicAttachmentHandle h_rebound;
    ASSERT_TRUE(world->RebindDynamicAttachment(h_b, spec_a, 0, &h_rebound, &err));
    EXPECT_EQ(h_rebound.slot, h_b.slot);
    EXPECT_GT(h_rebound.generation, h_b.generation);
    EXPECT_FALSE(world->ReleaseDynamicAttachment(h_b, 0, &err));
    ASSERT_NE(world->GetDynamicAttachmentState(h_rebound), nullptr);
    EXPECT_EQ(world->GetDynamicAttachmentState(h_rebound)->attachment_id, "slot_reuse_a");

    // Checkpoint capture -> release -> attach B -> restore checkpoint invalidates BOTH h_rebound AND h_b2!
    ASSERT_TRUE(world->Step(settings.fixed_time_step).completed);
    const auto ckpt = world->CaptureCheckpoint();
    ASSERT_TRUE(ckpt.IsValid());
    ASSERT_TRUE(world->ReleaseDynamicAttachment(h_rebound));
    const auto h_b2 = world->CreateDynamicAttachment(spec_b);
    ASSERT_TRUE(h_b2.IsValid());
    ASSERT_TRUE(world->Step(settings.fixed_time_step).completed);

    ASSERT_TRUE(world->RestoreCheckpoint(ckpt));
    EXPECT_FALSE(world->ReleaseDynamicAttachment(h_b2, 0, &err));
    EXPECT_FALSE(world->ReleaseDynamicAttachment(h_rebound, 0, &err));
    const auto& restored_slot = world->GetSceneState().dynamic_attachments[0];
    EXPECT_TRUE(restored_slot.active);
    EXPECT_EQ(restored_slot.attachment_id, "slot_reuse_a");
    EXPECT_GT(restored_slot.handle.generation, h_b2.generation);
    ASSERT_TRUE(world->ReleaseDynamicAttachment(restored_slot.handle));

    // Reset invalidates handle; Build (scene reload) invalidates handle.
    const auto h_pre_reset = world->CreateDynamicAttachment(spec_a);
    ASSERT_TRUE(h_pre_reset.IsValid());
    world->Reset();
    EXPECT_FALSE(world->ReleaseDynamicAttachment(h_pre_reset, 0, &err));

    const auto h_pre_reload = world->CreateDynamicAttachment(spec_a);
    ASSERT_TRUE(h_pre_reload.IsValid());
    ASSERT_TRUE(world->Build(MakeTwoBoxGantryScene()));
    EXPECT_FALSE(world->ReleaseDynamicAttachment(h_pre_reload, 0, &err));
}

TEST(TestDynamicAttachments, S31b_MultiEnvConcurrentIsolationDifferential) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.002;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(2, 1);
    const auto snapshot = MakeTwoBoxGantryScene();

    auto batch = BuildMuJoCoWorld(snapshot, settings);
    ASSERT_TRUE(batch.IsValid());
    ASSERT_TRUE(batch->ConfigureEnvironmentBatch(4));

    std::array<Ref<PhysicsWorld>, 4> refs;
    for (std::size_t e = 0; e < 4; ++e) {
        refs[e] = BuildMuJoCoWorld(snapshot, settings);
        ASSERT_TRUE(refs[e].IsValid());
    }

    DynamicAttachmentSpec weld_a;
    weld_a.attachment_id = "weld_a";
    weld_a.type = DynamicAttachmentType::Weld;
    weld_a.body_a = {"gantry", "tool"};
    weld_a.body_b = {"box_a", "box_a"};

    DynamicAttachmentSpec weld_b;
    weld_b.attachment_id = "weld_b";
    weld_b.type = DynamicAttachmentType::Weld;
    weld_b.body_a = {"gantry", "tool"};
    weld_b.body_b = {"box_b", "box_b"};

    DynamicAttachmentSpec conn_a;
    conn_a.attachment_id = "conn_a";
    conn_a.type = DynamicAttachmentType::Connect;
    conn_a.body_a = {"gantry", "tool"};
    conn_a.body_b = {"box_a", "box_a"};

    // Env 0: weld box_a; Env 1: weld box_b; Env 2: unattached; Env 3: churn attach/release/rebind!
    for (std::size_t e = 0; e < 4; ++e) {
        ASSERT_TRUE(batch->SetEnvironmentJointControl(e, "gantry", "slide_x", PhysicsJointControlMode::Position, 0.0));
        ASSERT_TRUE(batch->SetEnvironmentJointControl(e, "gantry", "slide_z", PhysicsJointControlMode::Position, 0.0));
        ASSERT_TRUE(refs[e]->SetJointControl("gantry", "slide_x", PhysicsJointControlMode::Position, 0.0));
        ASSERT_TRUE(refs[e]->SetJointControl("gantry", "slide_z", PhysicsJointControlMode::Position, 0.0));
    }
    const auto b_h0 = batch->CreateDynamicAttachment(weld_a, 0);
    const auto r_h0 = refs[0]->CreateDynamicAttachment(weld_a, 0);
    ASSERT_TRUE(b_h0.IsValid() && r_h0.IsValid());

    const auto b_h1 = batch->CreateDynamicAttachment(weld_b, 1);
    const auto r_h1 = refs[1]->CreateDynamicAttachment(weld_b, 0);
    ASSERT_TRUE(b_h1.IsValid() && r_h1.IsValid());

    auto b_h3 = batch->CreateDynamicAttachment(weld_a, 3);
    auto r_h3 = refs[3]->CreateDynamicAttachment(weld_a, 0);
    ASSERT_TRUE(b_h3.IsValid() && r_h3.IsValid());

    // Round 1 (4 threads, 25 ticks)
    ASSERT_TRUE(batch->StepEnvironmentBatch(settings.fixed_time_step, 25, 4));
    for (std::size_t e = 0; e < 4; ++e) {
        for (int t = 0; t < 25; ++t) ASSERT_TRUE(refs[e]->Step(settings.fixed_time_step).completed);
    }

    // Env 3 churn: release box_a, attach box_b (Weld) + box_a (Connect)
    ASSERT_TRUE(batch->ReleaseDynamicAttachment(b_h3, 3));
    ASSERT_TRUE(refs[3]->ReleaseDynamicAttachment(r_h3, 0));
    b_h3 = batch->CreateDynamicAttachment(weld_b, 3);
    r_h3 = refs[3]->CreateDynamicAttachment(weld_b, 0);
    const auto b_h3c = batch->CreateDynamicAttachment(conn_a, 3);
    const auto r_h3c = refs[3]->CreateDynamicAttachment(conn_a, 0);
    ASSERT_TRUE(b_h3.IsValid() && r_h3.IsValid() && b_h3c.IsValid() && r_h3c.IsValid());

    // Round 2 (2 threads, 25 ticks)
    ASSERT_TRUE(batch->StepEnvironmentBatch(settings.fixed_time_step, 25, 2));
    for (std::size_t e = 0; e < 4; ++e) {
        for (int t = 0; t < 25; ++t) ASSERT_TRUE(refs[e]->Step(settings.fixed_time_step).completed);
    }

    // Env 3 churn: rebind weld_b -> weld_a with custom compliance, release conn_a
    ASSERT_TRUE(batch->ReleaseDynamicAttachment(b_h3c, 3));
    ASSERT_TRUE(refs[3]->ReleaseDynamicAttachment(r_h3c, 0));
    DynamicAttachmentSpec weld_a_soft = weld_a;
    weld_a_soft.compliance.solref = {0.014, 1.0};
    weld_a_soft.compliance.torquescale = 1.8;
    DynamicAttachmentHandle b_h3_rebound, r_h3_rebound;
    ASSERT_TRUE(batch->RebindDynamicAttachment(b_h3, weld_a_soft, 3, &b_h3_rebound));
    ASSERT_TRUE(refs[3]->RebindDynamicAttachment(r_h3, weld_a_soft, 0, &r_h3_rebound));

    // Round 3 (4 threads, 30 ticks)
    ASSERT_TRUE(batch->StepEnvironmentBatch(settings.fixed_time_step, 30, 4));
    for (std::size_t e = 0; e < 4; ++e) {
        for (int t = 0; t < 30; ++t) ASSERT_TRUE(refs[e]->Step(settings.fixed_time_step).completed);
    }

    // Verify exact differential match across ALL 4 envs!
    for (std::size_t e = 0; e < 4; ++e) {
        const auto* bs = batch->GetEnvironmentState(e);
        const auto* rs = refs[e]->GetEnvironmentState(0);
        ASSERT_NE(bs, nullptr);
        ASSERT_NE(rs, nullptr);
        for (const char* box : {"box_a", "box_b"}) {
            const auto* bl = FindLink(*bs, box, box);
            const auto* rl = FindLink(*rs, box, box);
            ASSERT_NE(bl, nullptr);
            ASSERT_NE(rl, nullptr);
            EXPECT_NEAR((bl->global_transform.translation() - rl->global_transform.translation()).norm(),
                        0.0, 1e-6) << "env=" << e << " box=" << box;
        }
        ASSERT_EQ(bs->dynamic_attachments.size(), rs->dynamic_attachments.size());
        for (std::size_t s = 0; s < bs->dynamic_attachments.size(); ++s) {
            const auto& ba = bs->dynamic_attachments[s];
            const auto& ra = rs->dynamic_attachments[s];
            EXPECT_EQ(ba.active, ra.active) << "env=" << e << " slot=" << s;
            EXPECT_EQ(ba.wrench_validity, ra.wrench_validity) << "env=" << e << " slot=" << s;
            if (ba.active) {
                EXPECT_NEAR((ba.force_world - ra.force_world).norm(), 0.0, 1e-10) << "env=" << e;
                EXPECT_NEAR((ba.torque_world - ra.torque_world).norm(), 0.0, 1e-10) << "env=" << e;
                EXPECT_NEAR((ba.anchor_a_world - ra.anchor_a_world).norm(), 0.0, 1e-10) << "env=" << e;
                EXPECT_DOUBLE_EQ(ba.measured_time_s, ra.measured_time_s);
            }
        }
    }

    // Confirm distinct physics outcomes across envs (Env 0 held box_a, Env 2 dropped box_a, Env 1 held box_b).
    const double env0_a_z = FindLink(*batch->GetEnvironmentState(0), "box_a", "box_a")->global_transform.translation().z();
    const double env2_a_z = FindLink(*batch->GetEnvironmentState(2), "box_a", "box_a")->global_transform.translation().z();
    const double env1_b_z = FindLink(*batch->GetEnvironmentState(1), "box_b", "box_b")->global_transform.translation().z();
    const double env0_b_z = FindLink(*batch->GetEnvironmentState(0), "box_b", "box_b")->global_transform.translation().z();
    EXPECT_GT(env0_a_z, env2_a_z + 0.08);
    EXPECT_GT(env1_b_z, env0_b_z + 0.08);
}

TEST(TestDynamicAttachments, S31b_MultiEnvMaskedCheckpointAndResetIsolation) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.002;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(2, 0);
    auto world = BuildMuJoCoWorld(MakeTwoBoxGantryScene(), settings);
    ASSERT_TRUE(world.IsValid());
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(3));

    DynamicAttachmentSpec weld_a;
    weld_a.attachment_id = "wa";
    weld_a.body_a = {"gantry", "tool"};
    weld_a.body_b = {"box_a", "box_a"};

    DynamicAttachmentSpec weld_b;
    weld_b.attachment_id = "wb";
    weld_b.body_a = {"gantry", "tool"};
    weld_b.body_b = {"box_b", "box_b"};

    const auto h0 = world->CreateDynamicAttachment(weld_a, 0);
    const auto h1 = world->CreateDynamicAttachment(weld_b, 1);
    ASSERT_TRUE(h0.IsValid() && h1.IsValid());
    ASSERT_TRUE(world->StepEnvironmentBatch(settings.fixed_time_step, 20, 3));

    const auto ckpt = world->CaptureCheckpoint();
    ASSERT_TRUE(ckpt.IsValid());

    // Capture expected env 1 trajectory after 15 more ticks.
    ASSERT_TRUE(world->StepEnvironmentBatch(settings.fixed_time_step, 15, 3));
    const Vector3 expected_env1_box_b_pos =
            FindLink(*world->GetEnvironmentState(1), "box_b", "box_b")->global_transform.translation();
    const Vector3d expected_env1_force =
            world->GetDynamicAttachmentState(h1, 1)->force_world;

    // Now diverge all 3 envs: release env 0, release env 1 & attach box_a, attach box_b on env 2.
    ASSERT_TRUE(world->RestoreCheckpoint(ckpt));
    const auto h0_post = world->GetEnvironmentState(0)->dynamic_attachments[0].handle;
    const auto h1_post = world->GetEnvironmentState(1)->dynamic_attachments[0].handle;
    ASSERT_TRUE(world->ReleaseDynamicAttachment(h0_post, 0));
    ASSERT_TRUE(world->ReleaseDynamicAttachment(h1_post, 1));
    const auto h1_mut = world->CreateDynamicAttachment(weld_a, 1);
    const auto h2_mut = world->CreateDynamicAttachment(weld_b, 2);
    ASSERT_TRUE(h1_mut.IsValid() && h2_mut.IsValid());
    ASSERT_TRUE(world->StepEnvironmentBatch(settings.fixed_time_step, 10, 3));

    // Masked restore ONLY env 1 -> env 0 and env 2 stay untouched, env 1 replays exact checkpoint!
    ASSERT_TRUE(world->RestoreCheckpoint(ckpt, {1}));
    EXPECT_FALSE(world->GetEnvironmentState(0)->dynamic_attachments[0].active);
    ASSERT_NE(world->GetDynamicAttachmentState(h2_mut, 2), nullptr);
    EXPECT_TRUE(world->GetDynamicAttachmentState(h2_mut, 2)->active);
    EXPECT_FALSE(world->ReleaseDynamicAttachment(h1_mut, 1));
    EXPECT_FALSE(world->ReleaseDynamicAttachment(h1_post, 1));

    for (int t = 0; t < 15; ++t) {
        ASSERT_TRUE(world->StepEnvironment(1, settings.fixed_time_step));
    }
    const Vector3 replayed_pos =
            FindLink(*world->GetEnvironmentState(1), "box_b", "box_b")->global_transform.translation();
    const auto& replayed_att = world->GetEnvironmentState(1)->dynamic_attachments[0];
    EXPECT_NEAR((replayed_pos - expected_env1_box_b_pos).norm(), 0.0, 1e-6);
    EXPECT_NEAR((replayed_att.force_world - expected_env1_force).norm(), 0.0, 1e-10);

    // ResetEnvironment(1) must not disturb env 2's live handle!
    ASSERT_TRUE(world->ResetEnvironment(1));
    EXPECT_FALSE(world->GetEnvironmentState(1)->dynamic_attachments[0].active);
    ASSERT_NE(world->GetDynamicAttachmentState(h2_mut, 2), nullptr);
    EXPECT_TRUE(world->GetDynamicAttachmentState(h2_mut, 2)->active);

    // ResetEnvironmentRobotStates on env 2 must clear env 2's dynamic attachment, invalidate
    // h2_mut, and leave env 1's newly created dynamic attachment untouched!
    const auto h1_new = world->CreateDynamicAttachment(weld_a, 1);
    ASSERT_TRUE(h1_new.IsValid());
    PhysicsEnvironmentRobotResetState env2_reset;
    env2_reset.environment_index = 2;
    env2_reset.robot_name = "box_b";
    env2_reset.base_link_name = "box_b";
    env2_reset.base_position = Vector3(0.0, 0.35, 0.62);
    ASSERT_TRUE(world->ResetEnvironmentRobotStates({env2_reset}));
    ASSERT_EQ(world->GetEnvironmentState(2)->dynamic_attachments.size(), 2u);
    EXPECT_FALSE(world->GetEnvironmentState(2)->dynamic_attachments[0].active);
    EXPECT_EQ(world->GetDynamicAttachmentState(h2_mut, 2), nullptr);
    EXPECT_FALSE(world->ReleaseDynamicAttachment(h2_mut, 2));
    ASSERT_NE(world->GetDynamicAttachmentState(h1_new, 1), nullptr);
    EXPECT_TRUE(world->GetDynamicAttachmentState(h1_new, 1)->active);
}

TEST(TestDynamicAttachments, S31c_IndependentPhysicsWrenchVerification) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    const double g = 9.81;
    const double dt = 0.002;

    // (a) Known-mass static hanging -> normal load == m*g, zero torque.
    {
        PhysicsSceneSnapshot snap;
        snap.scene_name = "static_hang";
        const double mass = 1.75;
        snap.robots.push_back(MakeFreeBoxSnapshot("payload", Vector3(0.0, 0.0, 1.0), mass));
        PhysicsWorldSettings settings;
        settings.fixed_time_step = dt;
        settings.gravity = Vector3(0.0, 0.0, -g);
        settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(1, 0);
        auto world = BuildMuJoCoWorld(snap, settings);
        ASSERT_TRUE(world.IsValid());

        DynamicAttachmentSpec spec;
        spec.body_a = DynamicAttachmentBodyRef::World();
        spec.body_b = {"payload", "payload"};
        spec.capture_current_relative_pose = false;
        spec.anchor_a_local = Vector3d(0.0, 0.0, 1.0);
        spec.anchor_b_local = Vector3d::Zero();
        spec.compliance.solref = {0.004, 1.0};
        const auto h = world->CreateDynamicAttachment(spec);
        ASSERT_TRUE(h.IsValid());

        for (int i = 0; i < 400; ++i) ASSERT_TRUE(world->Step(dt).completed);
        const auto* st = world->GetDynamicAttachmentState(h);
        ASSERT_NE(st, nullptr);
        EXPECT_EQ(st->wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_NEAR(st->force_world.x(), 0.0, 1e-3);
        EXPECT_NEAR(st->force_world.y(), 0.0, 1e-3);
        EXPECT_NEAR(st->force_world.z(), -mass * g, 2e-3);
        EXPECT_NEAR(st->torque_world.norm(), 0.0, 1e-3);
    }

    // (b) Eccentric hanging -> torque == (p_com - p_anchor) x (0, 0, -m*g) across non-unit torquescales!
    for (const double torquescale : {0.25, 1.0, 3.5}) {
        PhysicsSceneSnapshot snap;
        snap.scene_name = "eccentric_hang";
        const double mass = 1.50;
        const Vector3d com_offset(0.18, -0.07, 0.05);
        snap.robots.push_back(MakeFreeBoxSnapshot(
                "payload", Vector3(0.0, 0.0, 1.0), mass, Vector3(0.2, 0.2, 0.2),
                Vector3(com_offset.x(), com_offset.y(), com_offset.z())));
        PhysicsWorldSettings settings;
        settings.fixed_time_step = dt;
        settings.gravity = Vector3(0.0, 0.0, -g);
        settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(1, 0);
        auto world = BuildMuJoCoWorld(snap, settings);
        ASSERT_TRUE(world.IsValid());

        DynamicAttachmentSpec spec;
        spec.body_a = DynamicAttachmentBodyRef::World();
        spec.body_b = {"payload", "payload"};
        spec.capture_current_relative_pose = false;
        spec.anchor_a_local = Vector3d(0.0, 0.0, 1.0);
        spec.anchor_b_local = Vector3d::Zero();
        spec.compliance.solref = {0.004, 1.0};
        spec.compliance.torquescale = torquescale;
        const auto h = world->CreateDynamicAttachment(spec);
        ASSERT_TRUE(h.IsValid());

        for (int i = 0; i < 600; ++i) ASSERT_TRUE(world->Step(dt).completed);
        const auto* st = world->GetDynamicAttachmentState(h);
        ASSERT_NE(st, nullptr);
        EXPECT_EQ(st->wrench_validity, AttachmentWrenchValidity::Valid);
        const auto* link = FindLink(world->GetSceneState(), "payload", "payload");
        ASSERT_NE(link, nullptr);
        const Eigen::Matrix3d rot = link->global_transform.linear().cast<double>();
        const Vector3d p_com = link->global_transform.translation().cast<double>() + rot * com_offset;
        const Vector3d F_gravity(0.0, 0.0, -mass * g);
        const Vector3d expected_torque = (p_com - st->anchor_b_world).cross(F_gravity);
        EXPECT_NEAR((st->force_world - F_gravity).norm(), 0.0, 5e-3) << "torquescale=" << torquescale;
        EXPECT_NEAR((st->torque_world - expected_torque).norm(), 0.0, 5e-3) << "torquescale=" << torquescale;
    }

    // (c) Pure torsional load on a tilted 3D pad normal -> twist cleanly separated from peel!
    {
        const Eigen::Quaterniond tilt =
                Eigen::AngleAxisd(0.55, Vector3d::UnitX()) *
                Eigen::AngleAxisd(-0.40, Vector3d::UnitY());
        const Vector3d pad_normal = (tilt * Vector3d::UnitZ()).normalized();
        const Vector3d e1 = (tilt * Vector3d::UnitX()).normalized();
        const Vector3d e2 = (tilt * Vector3d::UnitY()).normalized();
        const double arm_span = 0.25;
        const double force_mag = 4.8; // Pure twist couple magnitude = 2 * 0.25 * 4.8 = 2.4 N*m

        PhysicsSceneSnapshot snap;
        snap.scene_name = "pure_torsion";
        snap.robots.push_back(MakeFloatingCoupledPayload(
                "spinner", Vector3(0.0, 0.0, 1.0), 1.0,
                Quaternion(tilt.cast<RealType>()), static_cast<RealType>(arm_span)));
        PhysicsWorldSettings settings;
        settings.fixed_time_step = dt;
        settings.gravity = Vector3::Zero();
        settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(1, 0);
        auto world = BuildMuJoCoWorld(snap, settings);
        ASSERT_TRUE(world.IsValid());

        DynamicAttachmentSpec spec;
        spec.body_a = DynamicAttachmentBodyRef::World();
        spec.body_b = {"spinner", "core"};
        spec.capture_current_relative_pose = true;
        spec.anchor_a_local = Vector3d(0.0, 0.0, 1.0);
        spec.compliance.solref = {0.004, 1.0};
        spec.compliance.torquescale = 2.2;
        const auto h = world->CreateDynamicAttachment(spec);
        ASSERT_TRUE(h.IsValid());

        // Apply pure zero-force twist couple about pad_normal via opposite forces on arm_pos / arm_neg.
        const Vector3d p_pos = Vector3d(0.0, 0.0, 1.0) + arm_span * e1;
        const Vector3d p_neg = Vector3d(0.0, 0.0, 1.0) - arm_span * e1;
        const Vector3d f_pos = force_mag * e2;
        const Vector3d f_neg = -force_mag * e2;
        ASSERT_TRUE(world->SetLinkExternalForce("spinner", "arm_pos", p_pos.cast<RealType>(), f_pos.cast<RealType>()));
        ASSERT_TRUE(world->SetLinkExternalForce("spinner", "arm_neg", p_neg.cast<RealType>(), f_neg.cast<RealType>()));
        for (int i = 0; i < 400; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* st = world->GetDynamicAttachmentState(h);
        ASSERT_NE(st, nullptr);
        EXPECT_EQ(st->wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_NEAR(st->force_world.norm(), 0.0, 2e-3);
        const double twist = std::abs(st->torque_world.dot(pad_normal));
        const double peel = (st->torque_world - st->torque_world.dot(pad_normal) * pad_normal).norm();
        EXPECT_NEAR(twist, 2.0 * arm_span * force_mag, 5e-3);
        EXPECT_NEAR(peel, 0.0, 5e-3);

        // Now switch to pure peel couple (forces along ±pad_normal on arm_pos / arm_neg -> torque along -e2).
        world->ClearExternalForces();
        ASSERT_TRUE(world->SetLinkExternalForce(
                "spinner", "arm_pos", p_pos.cast<RealType>(), (force_mag * pad_normal).cast<RealType>()));
        ASSERT_TRUE(world->SetLinkExternalForce(
                "spinner", "arm_neg", p_neg.cast<RealType>(), (-force_mag * pad_normal).cast<RealType>()));
        for (int i = 0; i < 400; ++i) ASSERT_TRUE(world->Step(dt).completed);
        const auto* st_peel = world->GetDynamicAttachmentState(h);
        ASSERT_NE(st_peel, nullptr);
        EXPECT_NEAR(st_peel->force_world.norm(), 0.0, 2e-3);
        const double twist2 = std::abs(st_peel->torque_world.dot(pad_normal));
        const double peel2 = (st_peel->torque_world - st_peel->torque_world.dot(pad_normal) * pad_normal).norm();
        EXPECT_NEAR(twist2, 0.0, 5e-3);
        EXPECT_NEAR(peel2, 2.0 * arm_span * force_mag, 5e-3);
    }

    // (f) Dual-pad shared load with asymmetric COM -> net force & net torque satisfy global static equilibrium!
    {
        PhysicsSceneSnapshot snap;
        snap.scene_name = "dual_pad_equilibrium";
        const double mass = 2.40;
        const Vector3d com_offset(0.04, -0.02, 0.0);
        snap.robots.push_back(MakeFreeBoxSnapshot(
                "beam", Vector3(0.0, 0.0, 1.0), mass, Vector3(0.4, 0.2, 0.1),
                Vector3(com_offset.x(), com_offset.y(), com_offset.z())));
        PhysicsWorldSettings settings;
        settings.fixed_time_step = dt;
        settings.gravity = Vector3(0.0, 0.0, -g);
        settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(2, 0);
        auto world = BuildMuJoCoWorld(snap, settings);
        ASSERT_TRUE(world.IsValid());

        DynamicAttachmentSpec left_pad;
        left_pad.attachment_id = "pad_left";
        left_pad.body_a = DynamicAttachmentBodyRef::World();
        left_pad.body_b = {"beam", "beam"};
        left_pad.capture_current_relative_pose = false;
        left_pad.anchor_a_local = Vector3d(-0.15, 0.0, 1.05);
        left_pad.anchor_b_local = Vector3d(-0.15, 0.0, 0.05);
        left_pad.compliance.solref = {0.004, 1.0};

        DynamicAttachmentSpec right_pad = left_pad;
        right_pad.attachment_id = "pad_right";
        right_pad.anchor_a_local = Vector3d(0.15, 0.0, 1.05);
        right_pad.anchor_b_local = Vector3d(0.15, 0.0, 0.05);

        const auto h_l = world->CreateDynamicAttachment(left_pad);
        const auto h_r = world->CreateDynamicAttachment(right_pad);
        ASSERT_TRUE(h_l.IsValid() && h_r.IsValid());

        for (int i = 0; i < 600; ++i) ASSERT_TRUE(world->Step(dt).completed);
        const auto* st_l = world->GetDynamicAttachmentState(h_l);
        const auto* st_r = world->GetDynamicAttachmentState(h_r);
        ASSERT_NE(st_l, nullptr);
        ASSERT_NE(st_r, nullptr);
        EXPECT_EQ(st_l->wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_EQ(st_r->wrench_validity, AttachmentWrenchValidity::Valid);

        const auto* beam = FindLink(world->GetSceneState(), "beam", "beam");
        ASSERT_NE(beam, nullptr);
        const Eigen::Matrix3d rot = beam->global_transform.linear().cast<double>();
        const Vector3d p_com = beam->global_transform.translation().cast<double>() + rot * com_offset;

        const Vector3d net_force = st_l->force_world + st_r->force_world;
        const Vector3d expected_force(0.0, 0.0, -mass * g);
        EXPECT_NEAR((net_force - expected_force).norm(), 0.0, 5e-3);

        // Sum of moments exerted by beam on both pads about beam COM must vanish in static equilibrium.
        const Vector3d net_moment_about_com =
                st_l->torque_world + (st_l->anchor_b_world - p_com).cross(st_l->force_world) +
                st_r->torque_world + (st_r->anchor_b_world - p_com).cross(st_r->force_world);
        EXPECT_NEAR(net_moment_about_com.norm(), 0.0, 8e-3);

        // Asymmetric COM (+0.04 toward right pad) -> right pad bears strictly larger vertical load.
        EXPECT_GT(std::abs(st_r->force_world.z()), std::abs(st_l->force_world.z()) + 1.0);
    }
}

TEST(TestDynamicAttachments, S31_QueuedPhysicsWorldAsyncCommandParityAndZeroAllocF64) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    // P2 compile-time f64 precision guarantees independent of GOB_REAL_T_IS_DOUBLE.
    static_assert(std::is_same_v<decltype(DynamicAttachmentState::force_world)::Scalar, double>);
    static_assert(std::is_same_v<decltype(DynamicAttachmentState::torque_world)::Scalar, double>);
    static_assert(std::is_same_v<decltype(DynamicAttachmentState::anchor_a_world)::Scalar, double>);
    static_assert(std::is_same_v<decltype(DynamicAttachmentState::measured_time_s), double>);
    static_assert(std::is_same_v<decltype(DynamicAttachmentCompliance::torquescale), double>);

    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.002;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(2, 1);
    auto real_world = BuildMuJoCoWorld(MakeTwoBoxGantryScene(), settings);
    ASSERT_TRUE(real_world.IsValid());

    auto initial_frame = std::make_shared<SimulationStateFrame>();
    initial_frame->state = real_world->GetSceneState();
    QueuedPhysicsWorld queued(PhysicsBackendType::MuJoCoCpu, *real_world.Get(), initial_frame);
    EXPECT_EQ(queued.GetDynamicAttachmentPoolCapacity(), (DynamicAttachmentPoolCapacity{2, 1}));

    ASSERT_TRUE(queued.SetJointControl("gantry", "slide_x", PhysicsJointControlMode::Position, 0.0));
    ASSERT_TRUE(queued.SetJointControl("gantry", "slide_z", PhysicsJointControlMode::Position, 0.0));

    DynamicAttachmentSpec spec;
    spec.attachment_id = "async_carry";
    spec.body_a = {"gantry", "tool"};
    spec.body_b = {"box_a", "box_a"};
    const auto h = queued.CreateDynamicAttachment(spec);
    ASSERT_TRUE(h.IsValid());

    DynamicAttachmentCompliance updated;
    updated.solref = {0.012, 1.0};
    updated.torquescale = 1.6;
    ASSERT_TRUE(queued.UpdateDynamicAttachmentCompliance(h, updated));

    PhysicsCommands cmds;
    ASSERT_TRUE(queued.TakeCommands(&cmds));
    std::string err;
    ASSERT_TRUE(ApplyPhysicsCommands(*real_world.Get(), cmds, &err)) << err;

    // Pre-allocated storage address must remain stable across 200 consecutive steps (zero realloc).
    const DynamicAttachmentState* ptr_before = real_world->GetSceneState().dynamic_attachments.data();
    const std::size_t cap_before = real_world->GetSceneState().dynamic_attachments.capacity();
    for (int i = 0; i < 300; ++i) {
        ASSERT_TRUE(real_world->Step(settings.fixed_time_step).completed);
        EXPECT_EQ(real_world->GetSceneState().dynamic_attachments.data(), ptr_before);
        EXPECT_EQ(real_world->GetSceneState().dynamic_attachments.capacity(), cap_before);
    }

    auto published_frame = std::make_shared<SimulationStateFrame>();
    published_frame->state = real_world->GetSceneState();
    queued.Publish(published_frame);
    const auto* st = queued.GetDynamicAttachmentState(h);
    ASSERT_NE(st, nullptr);
    EXPECT_TRUE(st->active);
    EXPECT_EQ(st->wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_NEAR(st->force_world.z(), -1.2 * 9.81, 0.25);

    // Async release + stale handle rejection.
    ASSERT_TRUE(queued.ReleaseDynamicAttachment(h));
    EXPECT_FALSE(queued.ReleaseDynamicAttachment(h));
    ASSERT_TRUE(queued.TakeCommands(&cmds));
    ASSERT_TRUE(ApplyPhysicsCommands(*real_world.Get(), cmds, &err)) << err;
    EXPECT_EQ(real_world->GetDynamicAttachmentState(h), nullptr);
}

TEST(TestDynamicAttachments, S31_StaleGenerationReplayAndLateCommandInvalidation) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.002;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(2, 1);
    auto real_world = BuildMuJoCoWorld(MakeTwoBoxGantryScene(), settings);
    ASSERT_TRUE(real_world.IsValid());

    auto make_synced_queued = [&]() {
        auto frame = std::make_shared<SimulationStateFrame>();
        frame->state = real_world->GetSceneState();
        return QueuedPhysicsWorld(PhysicsBackendType::MuJoCoCpu, *real_world.Get(), frame);
    };

    DynamicAttachmentSpec spec_a;
    spec_a.attachment_id = "slot0_alpha";
    spec_a.body_a = {"gantry", "tool"};
    spec_a.body_b = {"box_a", "box_a"};

    DynamicAttachmentSpec spec_b;
    spec_b.attachment_id = "slot0_beta";
    spec_b.body_a = {"gantry", "tool"};
    spec_b.body_b = {"box_b", "box_b"};

    std::string err;

    // -------------------------------------------------------------------------
    // Group 1: Old Create replay (direct after Release, and after Release -> Create(B) -> Release(B))
    // -------------------------------------------------------------------------
    {
        QueuedPhysicsWorld queued = make_synced_queued();
        const auto h_a = queued.CreateDynamicAttachment(spec_a);
        ASSERT_TRUE(h_a.IsValid());
        EXPECT_EQ(h_a.slot, 0u);
        PhysicsCommands create_a_cmds;
        ASSERT_TRUE(queued.TakeCommands(&create_a_cmds));
        ASSERT_TRUE(ApplyPhysicsCommands(*real_world.Get(), create_a_cmds, &err)) << err;
        ASSERT_NE(real_world->GetDynamicAttachmentState(h_a), nullptr);

        ASSERT_TRUE(real_world->ReleaseDynamicAttachment(h_a, 0, &err)) << err;
        EXPECT_EQ(real_world->GetDynamicAttachmentState(h_a), nullptr);

        // Immediate replay of consumed Create(A) on now-free slot 0 MUST fail.
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), create_a_cmds, &err));
        EXPECT_FALSE(err.empty());
        EXPECT_EQ(real_world->GetDynamicAttachmentState(h_a), nullptr);
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[0].active);

        // Create(B) -> Release(B) on slot 0 -> replay Create(A) and Create(B) MUST both fail.
        QueuedPhysicsWorld queued2 = make_synced_queued();
        const auto h_b = queued2.CreateDynamicAttachment(spec_b);
        ASSERT_TRUE(h_b.IsValid());
        EXPECT_EQ(h_b.slot, 0u);
        EXPECT_GT(h_b.generation, h_a.generation);
        PhysicsCommands create_b_cmds;
        ASSERT_TRUE(queued2.TakeCommands(&create_b_cmds));
        ASSERT_TRUE(ApplyPhysicsCommands(*real_world.Get(), create_b_cmds, &err)) << err;
        ASSERT_NE(real_world->GetDynamicAttachmentState(h_b), nullptr);
        ASSERT_TRUE(real_world->ReleaseDynamicAttachment(h_b, 0, &err)) << err;

        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), create_a_cmds, &err));
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[0].active);
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), create_b_cmds, &err));
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[0].active);

        // Same-batch QueuedPhysicsWorld Create(C) -> Clear() -> Create(D) must succeed cleanly,
        // while a stale pre-Clear Create command arriving after Clear() must be rejected.
        QueuedPhysicsWorld queued_late = make_synced_queued();
        const auto h_late_pre_clear = queued_late.CreateDynamicAttachment(spec_a);
        ASSERT_TRUE(h_late_pre_clear.IsValid());
        PhysicsCommands late_pre_clear_cmds;
        ASSERT_TRUE(queued_late.TakeCommands(&late_pre_clear_cmds));

        QueuedPhysicsWorld queued_batch = make_synced_queued();
        const auto h_c = queued_batch.CreateDynamicAttachment(spec_a);
        ASSERT_TRUE(h_c.IsValid());
        queued_batch.ClearDynamicAttachments(0);
        const auto h_d = queued_batch.CreateDynamicAttachment(spec_b);
        ASSERT_TRUE(h_d.IsValid());
        EXPECT_GT(h_d.generation, h_c.generation);
        PhysicsCommands batch_cmds;
        ASSERT_TRUE(queued_batch.TakeCommands(&batch_cmds));
        ASSERT_TRUE(ApplyPhysicsCommands(*real_world.Get(), batch_cmds, &err)) << err;
        EXPECT_EQ(real_world->GetDynamicAttachmentState(h_c), nullptr);
        ASSERT_NE(real_world->GetDynamicAttachmentState(h_d), nullptr);
        EXPECT_EQ(real_world->GetDynamicAttachmentState(h_d)->attachment_id, "slot0_beta");

        ASSERT_TRUE(real_world->ReleaseDynamicAttachment(h_d, 0, &err)) << err;
        // Pre-Clear unconsumed Create must be rejected even though slot 0 is free!
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), late_pre_clear_cmds, &err));
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[0].active);
    }

    // -------------------------------------------------------------------------
    // Group 2: Old Rebind replay & non-monotonic replacement generation rejection
    // -------------------------------------------------------------------------
    {
        QueuedPhysicsWorld queued = make_synced_queued();
        const auto h1 = queued.CreateDynamicAttachment(spec_a);
        ASSERT_TRUE(h1.IsValid());
        PhysicsCommands create1_cmds;
        ASSERT_TRUE(queued.TakeCommands(&create1_cmds));
        ASSERT_TRUE(ApplyPhysicsCommands(*real_world.Get(), create1_cmds, &err)) << err;

        DynamicAttachmentHandle h2;
        ASSERT_TRUE(queued.RebindDynamicAttachment(h1, spec_b, 0, &h2, &err)) << err;
        ASSERT_TRUE(h2.IsValid());
        EXPECT_EQ(h2.slot, h1.slot);
        EXPECT_GT(h2.generation, h1.generation);
        PhysicsCommands rebind_1_to_2_cmds;
        ASSERT_TRUE(queued.TakeCommands(&rebind_1_to_2_cmds));
        ASSERT_TRUE(ApplyPhysicsCommands(*real_world.Get(), rebind_1_to_2_cmds, &err)) << err;
        ASSERT_NE(real_world->GetDynamicAttachmentState(h2), nullptr);

        // Replaying old Rebind(h1 -> h2) MUST fail.
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), rebind_1_to_2_cmds, &err));
        ASSERT_NE(real_world->GetDynamicAttachmentState(h2), nullptr);

        // Forging Rebind(h2 -> h1) with an older consumed generation MUST fail.
        PhysicsRebindDynamicAttachmentCommand forged_backwards =
                std::get<PhysicsRebindDynamicAttachmentCommand>(rebind_1_to_2_cmds.front());
        forged_backwards.old_handle = h2;
        forged_backwards.new_handle = h1;
        EXPECT_FALSE(ValidatePhysicsCommands(real_world->GetSceneSnapshot(), {forged_backwards}, &err));
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), {forged_backwards}, &err));
        ASSERT_NE(real_world->GetDynamicAttachmentState(h2), nullptr);

        // Forging Rebind(h2 -> h2) with identical generation MUST fail.
        PhysicsRebindDynamicAttachmentCommand forged_same = forged_backwards;
        forged_same.old_handle = h2;
        forged_same.new_handle = h2;
        EXPECT_FALSE(ValidatePhysicsCommands(real_world->GetSceneSnapshot(), {forged_same}, &err));
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), {forged_same}, &err));

        // Clean release before next group.
        ASSERT_TRUE(real_world->ReleaseDynamicAttachment(h2, 0, &err)) << err;
    }

    // -------------------------------------------------------------------------
    // Group 3: Late Create / Rebind after Reset, RestoreCompatibleState,
    //          ResetEnvironment, and ResetEnvironmentRobotStates
    // -------------------------------------------------------------------------
    {
        // (3a) World Reset() invalidates previously queued unconsumed Create.
        QueuedPhysicsWorld queued = make_synced_queued();
        const auto h_pre_reset = queued.CreateDynamicAttachment(spec_a);
        ASSERT_TRUE(h_pre_reset.IsValid());
        PhysicsCommands late_create_reset;
        ASSERT_TRUE(queued.TakeCommands(&late_create_reset));

        real_world->Reset();
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), late_create_reset, &err));
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[0].active);

        // Fresh Create after Reset() succeeds.
        QueuedPhysicsWorld queued_after = make_synced_queued();
        const auto h_post_reset = queued_after.CreateDynamicAttachment(spec_a);
        ASSERT_TRUE(h_post_reset.IsValid());
        EXPECT_GT(h_post_reset.generation, h_pre_reset.generation);
        PhysicsCommands post_reset_cmds;
        ASSERT_TRUE(queued_after.TakeCommands(&post_reset_cmds));
        ASSERT_TRUE(ApplyPhysicsCommands(*real_world.Get(), post_reset_cmds, &err)) << err;
        ASSERT_NE(real_world->GetDynamicAttachmentState(h_post_reset), nullptr);

        // (3b) RestoreCompatibleState() invalidates queued unconsumed Create & Rebind.
        const PhysicsSceneState saved_state = real_world->GetSceneState();
        QueuedPhysicsWorld queued_rcs = make_synced_queued();
        DynamicAttachmentHandle h_late_rebind;
        ASSERT_TRUE(queued_rcs.RebindDynamicAttachment(h_post_reset, spec_b, 0, &h_late_rebind, &err)) << err;
        const auto h_late_slot1 = queued_rcs.CreateDynamicAttachment(spec_a);
        ASSERT_TRUE(h_late_slot1.IsValid());
        PhysicsCommands late_rcs_cmds;
        ASSERT_TRUE(queued_rcs.TakeCommands(&late_rcs_cmds));

        ASSERT_TRUE(real_world->RestoreCompatibleState(saved_state));
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), {late_rcs_cmds[0]}, &err));
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), {late_rcs_cmds[1]}, &err));
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[0].active);
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[1].active);

        // (3c) Multi-env isolation: ResetEnvironment(1) must NOT invalidate env 0's pending command,
        // while ResetEnvironment(0) and ResetEnvironmentRobotStates({0}) MUST invalidate env 0's.
        ASSERT_TRUE(real_world->ConfigureEnvironmentBatch(2));

        QueuedPhysicsWorld queued_env0_ok = make_synced_queued();
        const auto h_env0_ok = queued_env0_ok.CreateDynamicAttachment(spec_a);
        ASSERT_TRUE(h_env0_ok.IsValid());
        PhysicsCommands env0_ok_cmds;
        ASSERT_TRUE(queued_env0_ok.TakeCommands(&env0_ok_cmds));
        ASSERT_TRUE(real_world->ResetEnvironment(1));
        ASSERT_TRUE(ApplyPhysicsCommands(*real_world.Get(), env0_ok_cmds, &err)) << err;
        ASSERT_NE(real_world->GetDynamicAttachmentState(h_env0_ok, 0), nullptr);
        ASSERT_TRUE(real_world->ReleaseDynamicAttachment(h_env0_ok, 0, &err)) << err;

        QueuedPhysicsWorld queued_env0_reset = make_synced_queued();
        const auto h_env0_late_reset = queued_env0_reset.CreateDynamicAttachment(spec_a);
        ASSERT_TRUE(h_env0_late_reset.IsValid());
        PhysicsCommands env0_late_reset_cmds;
        ASSERT_TRUE(queued_env0_reset.TakeCommands(&env0_late_reset_cmds));
        ASSERT_TRUE(real_world->ResetEnvironment(0));
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), env0_late_reset_cmds, &err));
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[0].active);

        QueuedPhysicsWorld queued_env0_robot_reset = make_synced_queued();
        const auto h_env0_late_robot = queued_env0_robot_reset.CreateDynamicAttachment(spec_a);
        ASSERT_TRUE(h_env0_late_robot.IsValid());
        PhysicsCommands env0_late_robot_cmds;
        ASSERT_TRUE(queued_env0_robot_reset.TakeCommands(&env0_late_robot_cmds));
        PhysicsEnvironmentRobotResetState robot_reset;
        robot_reset.environment_index = 0;
        robot_reset.robot_name = "box_a";
        robot_reset.base_link_name = "box_a";
        robot_reset.base_position = Vector3(0.0, 0.0, 0.5);
        ASSERT_TRUE(real_world->ResetEnvironmentRobotStates({robot_reset}));
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), env0_late_robot_cmds, &err));
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[0].active);
    }

    // -------------------------------------------------------------------------
    // Group 4: Late Create / Rebind / Release / Compliance commands after RestoreCheckpoint
    // -------------------------------------------------------------------------
    {
        ASSERT_TRUE(real_world->ConfigureEnvironmentBatch(1));
        const auto h0_ckpt = real_world->CreateDynamicAttachment(spec_a, 0, &err);
        ASSERT_TRUE(h0_ckpt.IsValid()) << err;
        for (int i = 0; i < 10; ++i) ASSERT_TRUE(real_world->Step(settings.fixed_time_step).completed);
        const auto checkpoint = real_world->CaptureCheckpoint();
        ASSERT_TRUE(checkpoint.IsValid());

        // Mint unconsumed late commands against the checkpoint-era state BEFORE rollback:
        //   - late Create targeting currently-inactive slot 1
        //   - late Rebind targeting active slot 0 (h0_ckpt)
        //   - late Release targeting active slot 0 (h0_ckpt)
        //   - late UpdateCompliance targeting active slot 0 (h0_ckpt)
        QueuedPhysicsWorld q_create = make_synced_queued();
        const auto h1_late_create = q_create.CreateDynamicAttachment(spec_b);
        ASSERT_TRUE(h1_late_create.IsValid());
        EXPECT_EQ(h1_late_create.slot, 1u);
        PhysicsCommands late_create_slot1_cmds;
        ASSERT_TRUE(q_create.TakeCommands(&late_create_slot1_cmds));

        QueuedPhysicsWorld q_rebind = make_synced_queued();
        DynamicAttachmentHandle h0_late_rebind;
        ASSERT_TRUE(q_rebind.RebindDynamicAttachment(h0_ckpt, spec_b, 0, &h0_late_rebind, &err)) << err;
        PhysicsCommands late_rebind_slot0_cmds;
        ASSERT_TRUE(q_rebind.TakeCommands(&late_rebind_slot0_cmds));

        QueuedPhysicsWorld q_release = make_synced_queued();
        ASSERT_TRUE(q_release.ReleaseDynamicAttachment(h0_ckpt, 0, &err)) << err;
        PhysicsCommands late_release_slot0_cmds;
        ASSERT_TRUE(q_release.TakeCommands(&late_release_slot0_cmds));

        QueuedPhysicsWorld q_comp = make_synced_queued();
        DynamicAttachmentCompliance comp_override;
        comp_override.solref = {0.015, 1.0};
        ASSERT_TRUE(q_comp.UpdateDynamicAttachmentCompliance(h0_ckpt, comp_override, 0, &err)) << err;
        PhysicsCommands late_comp_slot0_cmds;
        ASSERT_TRUE(q_comp.TakeCommands(&late_comp_slot0_cmds));

        // Diverge on the discarded branch (mutating both slot 0 and slot 1).
        const auto h1_branch = real_world->CreateDynamicAttachment(spec_b, 0, &err);
        ASSERT_TRUE(h1_branch.IsValid()) << err;
        DynamicAttachmentHandle h0_branch;
        DynamicAttachmentSpec spec_a_rebound = spec_a;
        spec_a_rebound.attachment_id = "slot0_branch";
        ASSERT_TRUE(real_world->RebindDynamicAttachment(h0_ckpt, spec_a_rebound, 0, &h0_branch, &err)) << err;
        for (int i = 0; i < 10; ++i) ASSERT_TRUE(real_world->Step(settings.fixed_time_step).completed);

        // Roll back to checkpoint.
        ASSERT_TRUE(real_world->RestoreCheckpoint(checkpoint, {0}));
        ASSERT_EQ(real_world->GetSceneState().dynamic_attachments.size(), 3u);
        ASSERT_TRUE(real_world->GetSceneState().dynamic_attachments[0].active);
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[1].active);
        const DynamicAttachmentHandle h0_restored =
                real_world->GetSceneState().dynamic_attachments[0].handle;
        ASSERT_TRUE(h0_restored.IsValid());
        EXPECT_GT(h0_restored.generation, h0_branch.generation);
        EXPECT_GT(h0_restored.generation, h1_branch.generation);
        EXPECT_GT(h0_restored.generation, h1_late_create.generation);

        // Every pre-rollback / discarded-branch late command MUST be rejected.
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), late_create_slot1_cmds, &err));
        EXPECT_FALSE(real_world->GetSceneState().dynamic_attachments[1].active);
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), late_rebind_slot0_cmds, &err));
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), late_release_slot0_cmds, &err));
        EXPECT_FALSE(ApplyPhysicsCommands(*real_world.Get(), late_comp_slot0_cmds, &err));
        EXPECT_FALSE(real_world->ReleaseDynamicAttachment(h0_ckpt, 0, &err));
        EXPECT_FALSE(real_world->ReleaseDynamicAttachment(h0_branch, 0, &err));
        EXPECT_FALSE(real_world->ReleaseDynamicAttachment(h1_branch, 0, &err));
        ASSERT_NE(real_world->GetDynamicAttachmentState(h0_restored), nullptr);

        // Second restore of the same checkpoint must keep advancing watermarks monotonically.
        ASSERT_TRUE(real_world->RestoreCheckpoint(checkpoint, {0}));
        const DynamicAttachmentHandle h0_restored_2 =
                real_world->GetSceneState().dynamic_attachments[0].handle;
        ASSERT_TRUE(h0_restored_2.IsValid());
        EXPECT_GT(h0_restored_2.generation, h0_restored.generation);
        EXPECT_FALSE(real_world->ReleaseDynamicAttachment(h0_restored, 0, &err));

        // Fresh post-rollback commands on both slots succeed cleanly.
        QueuedPhysicsWorld q_post = make_synced_queued();
        const auto h1_fresh = q_post.CreateDynamicAttachment(spec_b);
        ASSERT_TRUE(h1_fresh.IsValid());
        EXPECT_EQ(h1_fresh.slot, 1u);
        DynamicAttachmentHandle h0_fresh;
        DynamicAttachmentSpec spec_a_fresh = spec_a;
        spec_a_fresh.attachment_id = "slot0_fresh";
        ASSERT_TRUE(q_post.RebindDynamicAttachment(h0_restored_2, spec_a_fresh, 0, &h0_fresh, &err)) << err;
        PhysicsCommands fresh_cmds;
        ASSERT_TRUE(q_post.TakeCommands(&fresh_cmds));
        ASSERT_TRUE(ApplyPhysicsCommands(*real_world.Get(), fresh_cmds, &err)) << err;
        ASSERT_NE(real_world->GetDynamicAttachmentState(h0_fresh), nullptr);
        ASSERT_NE(real_world->GetDynamicAttachmentState(h1_fresh), nullptr);
    }
}

TEST(TestDynamicAttachments, S31_UnsupportedBackendFallbackAndValidationContract) {
    // Runs on ALL build variants including GOB_BUILD_MUJOCO=OFF.
    auto null_world = PhysicsServer::CreateWorld(PhysicsBackendType::Null);
    ASSERT_TRUE(null_world.IsValid());
    EXPECT_FALSE(null_world->GetCapabilities().dynamic_attachments);
    EXPECT_EQ(null_world->GetDynamicAttachmentPoolCapacity(), (DynamicAttachmentPoolCapacity{0, 0}));

    DynamicAttachmentSpec spec;
    spec.attachment_id = "unsupported_test";
    spec.body_a = DynamicAttachmentBodyRef::World();
    spec.body_b = {"payload", "body"};
    std::string err;
    const auto h = null_world->CreateDynamicAttachment(spec, 0, &err);
    EXPECT_FALSE(h.IsValid());
    EXPECT_FALSE(err.empty());
    EXPECT_FALSE(null_world->ReleaseDynamicAttachment({0, 1}, 0, &err));
    EXPECT_FALSE(null_world->UpdateDynamicAttachmentCompliance({0, 1}, {}, 0, &err));
    EXPECT_EQ(null_world->GetDynamicAttachmentState({0, 1}, 0), nullptr);

    PhysicsSceneSnapshot snap;
    snap.required_dynamic_weld_slots = 3;
    snap.required_dynamic_connect_slots = 1;
    DynamicAttachmentPoolCapacity cap;
    EXPECT_TRUE(ResolveDynamicAttachmentPoolCapacity(
            snap, PhysicsWorldSettings{}, &cap, &err));
    EXPECT_EQ(cap, (DynamicAttachmentPoolCapacity{3, 1}));

    PhysicsWorldSettings disabled_settings;
    disabled_settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Disabled();
    EXPECT_FALSE(ResolveDynamicAttachmentPoolCapacity(snap, disabled_settings, &cap, &err));
    EXPECT_FALSE(err.empty());
}

} // namespace
