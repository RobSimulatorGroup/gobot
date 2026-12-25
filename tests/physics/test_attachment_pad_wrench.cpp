/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "gobot/physics/backends/mujoco_physics_world.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/physics/physics_types.hpp"

namespace {

using namespace gobot;

constexpr double kPi = 3.14159265358979323846;

PhysicsShapeSnapshot MakeBoxShape(const std::string& name,
                                  const std::string& path,
                                  const Vector3& size,
                                  const Affine3& global_transform) {
    PhysicsShapeSnapshot shape;
    shape.name = name;
    shape.scene_path = path;
    shape.type = PhysicsShapeType::Box;
    shape.box_size = size;
    shape.global_transform = global_transform;
    return shape;
}

PhysicsRobotSnapshot MakeDynamicBox(const std::string& name,
                                    const Vector3& pos,
                                    const Vector3& size = Vector3(0.20, 0.20, 0.12),
                                    RealType mass = 1.0,
                                    const Vector3& com_offset = Vector3::Zero(),
                                    const Quaternion& orientation = Quaternion::Identity()) {
    PhysicsRobotSnapshot robot;
    robot.name = name;
    robot.scene_path = "/" + name;
    robot.standalone_rigid_body = true;
    robot.global_transform = Affine3::Identity();
    robot.global_transform.linear() = orientation.normalized().toRotationMatrix();
    robot.global_transform.translation() = pos;

    PhysicsLinkSnapshot link;
    link.name = name;
    link.scene_path = "/" + name;
    link.role = PhysicsLinkRole::Physical;
    link.has_inertial = true;
    link.global_transform = robot.global_transform;
    link.mass = mass;
    link.center_of_mass = com_offset;
    link.inertia_diagonal = Vector3(0.015, 0.015, 0.015);
    link.collision_shapes.push_back(MakeBoxShape(
            name + "_geom",
            "/" + name + "/shape",
            size,
            robot.global_transform));
    robot.links.push_back(std::move(link));
    return robot;
}

PhysicsRobotSnapshot MakeCoupledPayloadForPad(
        const std::string& name,
        const Vector3& pos,
        const Quaternion& orientation,
        const Vector3& core_size,
        RealType mass,
        RealType arm_half_span) {
    PhysicsRobotSnapshot robot;
    robot.name = name;
    robot.scene_path = "/" + name;
    robot.standalone_rigid_body = false;

    Affine3 root_tf = Affine3::Identity();
    root_tf.linear() = orientation.normalized().toRotationMatrix();
    root_tf.translation() = pos;
    robot.global_transform = root_tf;

    PhysicsLinkSnapshot world_root;
    world_root.name = "world_root";
    world_root.scene_path = "/" + name + "/world_root";
    world_root.role = PhysicsLinkRole::VirtualRoot;
    world_root.global_transform = root_tf;
    robot.links.push_back(world_root);

    PhysicsLinkSnapshot core;
    core.name = "core";
    core.scene_path = "/" + name + "/core";
    core.role = PhysicsLinkRole::Physical;
    core.has_inertial = true;
    core.mass = mass;
    core.inertia_diagonal = Vector3(0.02, 0.02, 0.02);
    core.global_transform = root_tf;
    core.collision_shapes.push_back(MakeBoxShape(
            name + "_core_geom",
            "/" + name + "/core/shape",
            core_size,
            root_tf));
    robot.links.push_back(std::move(core));

    const auto make_arm = [&](const std::string& arm_name, const Vector3& local_offset) {
        PhysicsLinkSnapshot arm;
        arm.name = arm_name;
        arm.scene_path = "/" + name + "/" + arm_name;
        arm.role = PhysicsLinkRole::Physical;
        arm.has_inertial = true;
        arm.mass = static_cast<RealType>(1.0e-4);
        arm.inertia_diagonal = Vector3(1.0e-6, 1.0e-6, 1.0e-6);
        arm.global_transform = root_tf;
        arm.global_transform.translation() = root_tf * local_offset;
        return arm;
    };
    robot.links.push_back(make_arm("arm_pos", Vector3(arm_half_span, 0.0, 0.0)));
    robot.links.push_back(make_arm("arm_neg", Vector3(-arm_half_span, 0.0, 0.0)));

    PhysicsJointSnapshot free_j;
    free_j.name = "root_free";
    free_j.scene_path = "/" + name + "/root_free";
    free_j.joint_type = static_cast<int>(JointType::Floating);
    free_j.parent_link = "world_root";
    free_j.child_link = "core";
    free_j.global_transform = root_tf;
    robot.joints.push_back(free_j);

    const auto make_fixed = [&](const std::string& jname, const std::string& child) {
        PhysicsJointSnapshot j;
        j.name = jname;
        j.scene_path = "/" + name + "/" + jname;
        j.joint_type = static_cast<int>(JointType::Fixed);
        j.parent_link = "core";
        j.child_link = child;
        j.global_transform = root_tf;
        return j;
    };
    robot.joints.push_back(make_fixed("fix_pos", "arm_pos"));
    robot.joints.push_back(make_fixed("fix_neg", "arm_neg"));
    return robot;
}

PhysicsAttachmentPadSnapshot MakePadSnapshot(
        const std::string& robot_name,
        const std::string& link_name,
        const std::string& pad_name,
        const Affine3& local_transform,
        const Vector3d& pad_normal_local,
        DynamicAttachmentType constraint_type = DynamicAttachmentType::Weld,
        double torquescale = 1.0) {
    PhysicsAttachmentPadSnapshot pad;
    pad.name = pad_name;
    pad.scene_path = "/" + robot_name + "/" + link_name + "/" + pad_name;
    pad.robot_name = robot_name;
    pad.link_name = link_name;
    pad.local_transform = local_transform;
    pad.enabled = true;
    pad.mechanism = AttachmentPadMechanism::Vacuum;
    pad.constraint_type = constraint_type;
    pad.pad_normal = pad_normal_local.normalized();
    pad.pad_radius = 0.04;
    pad.contact_point_offsets = {Vector3d::Zero()};
    pad.engagement_distance = 0.015;
    pad.max_alignment_angle_deg = 25.0;
    pad.min_engaged_points = 1;
    pad.compliance.solref = {0.004, 1.0};
    pad.compliance.solimp = {0.95, 0.99, 0.001, 0.5, 2.0};
    pad.compliance.torquescale = torquescale;
    return pad;
}

PhysicsRobotSnapshot MakeFixedToolRobot(
        const std::string& robot_name,
        const Vector3& tool_pos,
        const Quaternion& tool_rot,
        std::vector<PhysicsAttachmentPadSnapshot> pads,
        const Vector3& tool_geom_local_offset = Vector3(0.0, 0.0, 0.08)) {
    PhysicsRobotSnapshot robot;
    robot.name = robot_name;
    robot.scene_path = "/" + robot_name;
    robot.standalone_rigid_body = false;
    robot.global_transform = Affine3::Identity();
    robot.global_transform.linear() = tool_rot.normalized().toRotationMatrix();
    robot.global_transform.translation() = tool_pos;

    PhysicsLinkSnapshot link;
    link.name = "tool_link";
    link.scene_path = "/" + robot_name + "/tool_link";
    link.role = PhysicsLinkRole::Physical;
    link.has_inertial = true;
    link.mass = 2.0;
    link.inertia_diagonal = Vector3(0.02, 0.02, 0.02);
    link.global_transform = robot.global_transform;

    Affine3 shape_tf = robot.global_transform;
    shape_tf.translation() = robot.global_transform * tool_geom_local_offset;
    link.collision_shapes.push_back(MakeBoxShape(
            robot_name + "_tool_geom",
            "/" + robot_name + "/tool_link/shape",
            Vector3(0.06, 0.06, 0.04),
            shape_tf));
    robot.links.push_back(std::move(link));
    for (auto& pad : pads) {
        pad.global_transform = robot.global_transform * pad.local_transform;
    }
    robot.attachment_pads = std::move(pads);
    return robot;
}

const PhysicsLinkState* FindLink(const PhysicsSceneState& state,
                                 const std::string& robot_name,
                                 const std::string& link_name) {
    for (const auto& r : state.robots) {
        if (r.name != robot_name) continue;
        for (const auto& l : r.links) {
            if (l.link_name == link_name) return &l;
        }
    }
    return nullptr;
}

Ref<PhysicsWorld> BuildWorld(const PhysicsSceneSnapshot& snapshot,
                             const Vector3& gravity = Vector3(0.0, 0.0, -9.81),
                             double dt = 0.002) {
    PhysicsWorldSettings settings;
    settings.gravity = gravity;
    settings.fixed_time_step = static_cast<RealType>(dt);
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    auto world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    if (!world.IsValid() || !world->IsAvailable()) return {};
    if (!world->Build(snapshot)) return {};
    return world;
}

TEST(TestAttachmentPadWrench, S32c_AnalyticalDecompositionSignFrameRotationShiftConnectAndFailClosed) {
    // Compile-time f64 precision guarantees independent of GOB_REAL_T_IS_DOUBLE.
    static_assert(std::is_same_v<decltype(AttachmentPadWrench::normal_force_signed_n), double>);
    static_assert(std::is_same_v<decltype(AttachmentPadWrench::normal_tension_n), double>);
    static_assert(std::is_same_v<decltype(AttachmentPadWrench::tangential_shear_n), double>);
    static_assert(std::is_same_v<decltype(AttachmentPadWrench::twist_moment_signed_nm), double>);
    static_assert(std::is_same_v<decltype(AttachmentPadWrench::twist_moment_nm), double>);
    static_assert(std::is_same_v<decltype(AttachmentPadWrench::peel_moment_nm), double>);
    static_assert(std::is_same_v<decltype(AttachmentPadWrench::force_pad)::Scalar, double>);
    static_assert(std::is_same_v<decltype(AttachmentPadWrench::torque_pad)::Scalar, double>);

    const Vector3d pad_origin(0.2, -0.3, 1.1);
    const Eigen::Matrix3d pad_rot = Eigen::Matrix3d::Identity();
    const Vector3d n_local(0.0, 0.0, 1.0);

    // 1. Pure tension, pure compression, pure shear, combined 6D Weld at pad center.
    {
        const auto tension = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.5,
                pad_origin,
                pad_rot,
                n_local,
                pad_origin,
                Vector3d(0.0, 0.0, 18.5),
                Vector3d::Zero());
        EXPECT_EQ(tension.wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_TRUE(tension.linear_forces_observable);
        EXPECT_TRUE(tension.rotational_moments_observable);
        EXPECT_NEAR(tension.normal_force_signed_n, 18.5, 1e-12);
        EXPECT_NEAR(tension.normal_tension_n, 18.5, 1e-12);
        EXPECT_NEAR(tension.tangential_shear_n, 0.0, 1e-12);
        EXPECT_NEAR(tension.peel_moment_nm, 0.0, 1e-12);
        EXPECT_NEAR(tension.twist_moment_nm, 0.0, 1e-12);

        const auto compression = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.5,
                pad_origin,
                pad_rot,
                n_local,
                pad_origin,
                Vector3d(3.0, -4.0, -12.0),
                Vector3d(0.6, -0.8, -1.75));
        EXPECT_EQ(compression.wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_NEAR(compression.normal_force_signed_n, -12.0, 1e-12);
        EXPECT_DOUBLE_EQ(compression.normal_tension_n, 0.0);
        EXPECT_NEAR(compression.tangential_shear_n, 5.0, 1e-12);
        EXPECT_NEAR(compression.twist_moment_signed_nm, -1.75, 1e-12);
        EXPECT_NEAR(compression.twist_moment_nm, 1.75, 1e-12);
        EXPECT_NEAR(compression.peel_moment_nm, 1.0, 1e-12);
    }

    // 2. Arbitrary SO(3) rotation invariance & non-Z custom pad_normal_local.
    {
        const Eigen::Matrix3d q_world =
                (Eigen::AngleAxisd(0.73, Vector3d::UnitZ()) *
                 Eigen::AngleAxisd(-0.51, Vector3d::UnitY()) *
                 Eigen::AngleAxisd(1.12, Vector3d::UnitX()))
                        .toRotationMatrix();
        const Vector3d custom_n_local = Vector3d(1.0, -2.0, 0.5).normalized();
        const Vector3d f_local(7.2, -3.4, 11.6);
        const Vector3d t_local(-1.3, 2.5, -0.9);
        const Vector3d anchor_local(0.03, -0.02, 0.01);
        const Vector3d ref_local(-0.05, 0.04, -0.02);

        const auto base = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                1.25,
                Vector3d::Zero(),
                Eigen::Matrix3d::Identity(),
                custom_n_local,
                anchor_local,
                f_local,
                t_local,
                ref_local);

        const auto rotated = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                1.25,
                pad_origin,
                q_world,
                custom_n_local,
                pad_origin + q_world * anchor_local,
                q_world * f_local,
                q_world * t_local,
                pad_origin + q_world * ref_local);

        EXPECT_EQ(rotated.wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_NEAR((rotated.force_pad - base.force_pad).norm(), 0.0, 1e-12);
        EXPECT_NEAR((rotated.torque_pad - base.torque_pad).norm(), 0.0, 1e-12);
        EXPECT_NEAR(rotated.normal_force_signed_n, base.normal_force_signed_n, 1e-12);
        EXPECT_NEAR(rotated.normal_tension_n, base.normal_tension_n, 1e-12);
        EXPECT_NEAR(rotated.tangential_shear_n, base.tangential_shear_n, 1e-12);
        EXPECT_NEAR(rotated.twist_moment_signed_nm, base.twist_moment_signed_nm, 1e-12);
        EXPECT_NEAR(rotated.twist_moment_nm, base.twist_moment_nm, 1e-12);
        EXPECT_NEAR(rotated.peel_moment_nm, base.peel_moment_nm, 1e-12);

        // Reference-point shift identity: total_torque_at_ref = direct + (anchor - ref) x force.
        const Vector3d expected_lever = (rotated.anchor_a_world - rotated.reference_point_world)
                                                .cross(rotated.force_world);
        EXPECT_NEAR((rotated.lever_arm_torque_world - expected_lever).norm(), 0.0, 1e-12);
        EXPECT_NEAR((rotated.total_torque_at_ref_world -
                     (rotated.direct_constraint_torque_world + expected_lever))
                            .norm(),
                    0.0,
                    1e-12);
    }

    // 3. Connect observability contract: NEVER reports observable peel/twist moments!
    {
        const Vector3d anchor(0.1, 0.2, 0.3);
        const Vector3d ref(0.0, 0.0, 0.0);
        const Vector3d force(5.0, -2.0, 10.0);
        // Even if a non-zero torque vector were passed defensively, Connect must mark rotational
        // moments unobservable and keep all rotational moment fields strictly zero.
        const auto conn = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Connect,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.8,
                anchor,
                Eigen::Matrix3d::Identity(),
                Vector3d(0.0, 0.0, 1.0),
                anchor,
                force,
                Vector3d(1.0, 2.0, 3.0),
                ref);
        EXPECT_EQ(conn.wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_TRUE(conn.linear_forces_observable);
        EXPECT_FALSE(conn.rotational_moments_observable);
        EXPECT_NEAR(conn.normal_tension_n, 10.0, 1e-12);
        EXPECT_NEAR(conn.tangential_shear_n, std::hypot(5.0, -2.0), 1e-12);
        EXPECT_NEAR((conn.lever_arm_torque_world - (anchor - ref).cross(force)).norm(), 0.0, 1e-12);
        EXPECT_DOUBLE_EQ(conn.direct_constraint_torque_world.norm(), 0.0);
        EXPECT_DOUBLE_EQ(conn.total_torque_at_ref_world.norm(), 0.0);
        EXPECT_DOUBLE_EQ(conn.torque_pad.norm(), 0.0);
        EXPECT_DOUBLE_EQ(conn.twist_moment_signed_nm, 0.0);
        EXPECT_DOUBLE_EQ(conn.twist_moment_nm, 0.0);
        EXPECT_DOUBLE_EQ(conn.peel_moment_nm, 0.0);
    }

    // 4. Fail-closed on NaN / Inf / degenerate or reflected rotation matrices.
    {
        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        const double kInf = std::numeric_limits<double>::infinity();

        const auto bad_force = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.5,
                pad_origin,
                pad_rot,
                n_local,
                pad_origin,
                Vector3d(kNaN, 0.0, 10.0),
                Vector3d(1.0, 2.0, 3.0));
        EXPECT_EQ(bad_force.wrench_validity, AttachmentWrenchValidity::Invalid);
        EXPECT_EQ(bad_force.invalid_reason, AttachmentWrenchInvalidReason::NonFiniteForce);
        EXPECT_FALSE(bad_force.linear_forces_observable);
        EXPECT_FALSE(bad_force.rotational_moments_observable);
        EXPECT_DOUBLE_EQ(bad_force.normal_tension_n, 0.0);
        EXPECT_DOUBLE_EQ(bad_force.peel_moment_nm, 0.0);

        const auto inf_torque = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.5,
                pad_origin,
                pad_rot,
                n_local,
                pad_origin,
                Vector3d(0.0, 0.0, 10.0),
                Vector3d(0.0, kInf, 0.0));
        EXPECT_EQ(inf_torque.wrench_validity, AttachmentWrenchValidity::Invalid);
        EXPECT_EQ(inf_torque.invalid_reason, AttachmentWrenchInvalidReason::NonFiniteForce);
        EXPECT_FALSE(inf_torque.linear_forces_observable);
        EXPECT_FALSE(inf_torque.rotational_moments_observable);

        const auto bad_ref = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.5,
                pad_origin,
                pad_rot,
                n_local,
                pad_origin,
                Vector3d(0.0, 0.0, 10.0),
                Vector3d::Zero(),
                Vector3d(0.0, kNaN, 0.0));
        EXPECT_EQ(bad_ref.wrench_validity, AttachmentWrenchValidity::Invalid);
        EXPECT_EQ(bad_ref.invalid_reason, AttachmentWrenchInvalidReason::InvalidBodyFrame);

        Eigen::Matrix3d reflected = Eigen::Matrix3d::Identity();
        reflected(0, 0) = -1.0; // det = -1 (improper rotation)
        const auto bad_rot = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.5,
                pad_origin,
                reflected,
                n_local,
                pad_origin,
                Vector3d(0.0, 0.0, 10.0),
                Vector3d::Zero());
        EXPECT_EQ(bad_rot.wrench_validity, AttachmentWrenchValidity::Invalid);
        EXPECT_EQ(bad_rot.invalid_reason, AttachmentWrenchInvalidReason::InvalidBodyFrame);
    }
}

TEST(TestAttachmentPadWrench, S32c_MuJoCoPureTensionCompressionShearAndRotatedPadFrame) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double g = 9.81;
    constexpr double dt = 0.002;
    constexpr double mass = 1.60;

    // (a) Overhead pad: pure tension, then compression via upward external push.
    {
        PhysicsSceneSnapshot snap;
        snap.scene_name = "s32c_tension_compression";
        auto pad = MakePadSnapshot(
                "gantry", "tool_link", "pad_down",
                Affine3::Identity(), Vector3d(0.0, 0.0, -1.0));
        snap.robots.push_back(MakeFixedToolRobot(
                "gantry", Vector3(0.0, 0.0, 1.0), Quaternion::Identity(), {pad}));
        snap.robots.push_back(MakeDynamicBox(
                "payload", Vector3(0.0, 0.0, 0.935), Vector3(0.20, 0.20, 0.12), mass));

        auto world = BuildWorld(snap, Vector3(0.0, 0.0, -g), dt);
        ASSERT_TRUE(world.IsValid());

        const AttachmentPadRef pad_ref{"gantry", "pad_down"};
        const auto* pre = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(pre, nullptr);
        EXPECT_EQ(pre->wrench.wrench_validity, AttachmentWrenchValidity::Unattached);
        EXPECT_FALSE(pre->wrench.linear_forces_observable);
        EXPECT_FALSE(pre->wrench.rotational_moments_observable);

        std::string err;
        const auto handle = world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err);
        ASSERT_TRUE(handle.IsValid()) << err;
        EXPECT_EQ(world->GetAttachmentPadState(pad_ref)->wrench.wrench_validity,
                  AttachmentWrenchValidity::PendingFirstStep);

        for (int i = 0; i < 400; ++i) ASSERT_TRUE(world->Step(dt).completed);
        const auto* st = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(st, nullptr);
        EXPECT_EQ(st->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_TRUE(st->wrench.linear_forces_observable);
        EXPECT_TRUE(st->wrench.rotational_moments_observable);
        EXPECT_NEAR(st->wrench.normal_force_signed_n, mass * g, 0.02);
        EXPECT_NEAR(st->wrench.normal_tension_n, mass * g, 0.02);
        EXPECT_NEAR(st->wrench.tangential_shear_n, 0.0, 0.02);
        EXPECT_NEAR(st->wrench.peel_moment_nm, 0.0, 0.02);
        EXPECT_NEAR(st->wrench.twist_moment_nm, 0.0, 0.02);

        // Default QueryAttachmentPadWrench matches cached AttachmentPadState::wrench bit-for-bit.
        const AttachmentPadWrench q = world->QueryAttachmentPadWrench(pad_ref);
        EXPECT_DOUBLE_EQ(q.normal_tension_n, st->wrench.normal_tension_n);
        EXPECT_DOUBLE_EQ(q.tangential_shear_n, st->wrench.tangential_shear_n);
        EXPECT_DOUBLE_EQ(q.peel_moment_nm, st->wrench.peel_moment_nm);
        EXPECT_DOUBLE_EQ(q.twist_moment_nm, st->wrench.twist_moment_nm);

        // Push payload upward into downward-facing pad -> compression (signed < 0, tension == 0).
        const auto* payload_link = FindLink(world->GetSceneState(), "payload", "payload");
        ASSERT_NE(payload_link, nullptr);
        const double push_n = 25.0;
        ASSERT_TRUE(world->SetLinkExternalForce(
                "payload",
                "payload",
                payload_link->global_transform.translation(),
                Vector3(0.0, 0.0, static_cast<RealType>(push_n))));
        for (int i = 0; i < 400; ++i) ASSERT_TRUE(world->Step(dt).completed);
        const auto* st_comp = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(st_comp, nullptr);
        EXPECT_EQ(st_comp->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_NEAR(st_comp->wrench.normal_force_signed_n, -(push_n - mass * g), 0.05);
        EXPECT_DOUBLE_EQ(st_comp->wrench.normal_tension_n, 0.0);
        EXPECT_NEAR(st_comp->wrench.tangential_shear_n, 0.0, 0.05);
    }

    // (b) Side-mounted rotated pad (+90 deg about Y => local +Z points along world +X):
    //     gravity becomes pure tangential shear + cantilever peel moment!
    {
        PhysicsSceneSnapshot snap;
        snap.scene_name = "s32c_side_rotated_shear";
        Affine3 pad_local = Affine3::Identity();
        pad_local.linear() = AngleAxis(static_cast<RealType>(0.5 * kPi), Vector3::UnitY()).toRotationMatrix();
        auto pad = MakePadSnapshot(
                "wall_tool", "tool_link", "side_pad",
                pad_local, Vector3d(0.0, 0.0, 1.0));
        snap.robots.push_back(MakeFixedToolRobot(
                "wall_tool",
                Vector3(0.0, 0.0, 1.0),
                Quaternion::Identity(),
                {pad},
                Vector3(-0.08, 0.0, 0.0)));
        // Box size X=0.12 -> left face at x = 0.065 - 0.06 = 0.005 (5 mm gap along +X).
        snap.robots.push_back(MakeDynamicBox(
                "payload", Vector3(0.065, 0.0, 1.0), Vector3(0.12, 0.20, 0.20), mass));

        auto world = BuildWorld(snap, Vector3(0.0, 0.0, -g), dt);
        ASSERT_TRUE(world.IsValid());

        const AttachmentPadRef pad_ref{"wall_tool", "side_pad"};
        std::string err;
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;
        for (int i = 0; i < 500; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* st = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(st, nullptr);
        EXPECT_EQ(st->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_NEAR((st->wrench.pad_normal_world - Vector3d(1.0, 0.0, 0.0)).norm(), 0.0, 1e-6);
        EXPECT_NEAR(st->wrench.normal_force_signed_n, 0.0, 0.03);
        EXPECT_NEAR(st->wrench.normal_tension_n, 0.0, 0.03);
        EXPECT_NEAR(st->wrench.tangential_shear_n, mass * g, 0.03);

        const auto* payload_link = FindLink(world->GetSceneState(), "payload", "payload");
        ASSERT_NE(payload_link, nullptr);
        const double lever_x =
                static_cast<double>(payload_link->global_transform.translation().x()) -
                st->wrench.pad_origin_world.x();
        EXPECT_NEAR(st->wrench.peel_moment_nm, mass * g * lever_x, 0.03);
        EXPECT_NEAR(st->wrench.twist_moment_nm, 0.0, 0.03);
    }

    // (c) Arbitrarily rotated 3D tool frame (tilted in X & Y): verify exact pad-local projection.
    {
        const Eigen::Quaterniond tilt =
                Eigen::AngleAxisd(0.55, Vector3d::UnitX()) *
                Eigen::AngleAxisd(-0.42, Vector3d::UnitY());
        const Vector3d n_world = (tilt * Vector3d(0.0, 0.0, -1.0)).normalized();
        const Vector3d tool_pos(0.2, -0.1, 1.2);
        const Vector3d box_pos = tool_pos + n_world * 0.065;

        PhysicsSceneSnapshot snap;
        snap.scene_name = "s32c_tilted_3d_pad";
        auto pad = MakePadSnapshot(
                "tilted_tool", "tool_link", "tilted_pad",
                Affine3::Identity(), Vector3d(0.0, 0.0, -1.0));
        snap.robots.push_back(MakeFixedToolRobot(
                "tilted_tool",
                tool_pos.cast<RealType>(),
                Quaternion(tilt.cast<RealType>()),
                {pad}));
        snap.robots.push_back(MakeDynamicBox(
                "payload",
                box_pos.cast<RealType>(),
                Vector3(0.20, 0.20, 0.12),
                mass,
                Vector3::Zero(),
                Quaternion(tilt.cast<RealType>())));

        auto world = BuildWorld(snap, Vector3(0.0, 0.0, -g), dt);
        ASSERT_TRUE(world.IsValid());

        const AttachmentPadRef pad_ref{"tilted_tool", "tilted_pad"};
        std::string err;
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;
        for (int i = 0; i < 500; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* st = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(st, nullptr);
        EXPECT_EQ(st->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
        const Vector3d fg(0.0, 0.0, -mass * g);
        const double expected_normal = fg.dot(n_world);
        const double expected_shear = (fg - expected_normal * n_world).norm();
        EXPECT_NEAR(st->wrench.normal_force_signed_n, expected_normal, 0.03);
        EXPECT_NEAR(st->wrench.normal_tension_n, std::max(0.0, expected_normal), 0.03);
        EXPECT_NEAR(st->wrench.tangential_shear_n, expected_shear, 0.03);
        EXPECT_NEAR((tilt.toRotationMatrix() * st->wrench.force_pad - st->wrench.force_world).norm(),
                    0.0, 1e-6);
        EXPECT_NEAR((tilt.toRotationMatrix() * st->wrench.torque_pad -
                     st->wrench.total_torque_at_ref_world)
                            .norm(),
                    0.0, 1e-6);
    }
}

TEST(TestAttachmentPadWrench, S32c_MuJoCoEccentricGraspPureTwistAndPurePeelCouples) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double g = 9.81;
    constexpr double dt = 0.002;

    // (a) Eccentric grasp: CoM laterally displaced by (0.14, -0.06) -> peel == m*g*hypot(0.14,-0.06).
    {
        const double mass = 1.50;
        const Vector3d com_offset(0.14, -0.06, 0.0);
        PhysicsSceneSnapshot snap;
        snap.scene_name = "s32c_eccentric_grasp";
        auto pad = MakePadSnapshot(
                "gantry", "tool_link", "pad_ecc",
                Affine3::Identity(), Vector3d(0.0, 0.0, -1.0),
                DynamicAttachmentType::Weld, 2.5);
        snap.robots.push_back(MakeFixedToolRobot(
                "gantry", Vector3(0.0, 0.0, 1.0), Quaternion::Identity(), {pad}));
        snap.robots.push_back(MakeDynamicBox(
                "payload",
                Vector3(0.0, 0.0, 0.935),
                Vector3(0.20, 0.20, 0.12),
                mass,
                com_offset.cast<RealType>()));

        auto world = BuildWorld(snap, Vector3(0.0, 0.0, -g), dt);
        ASSERT_TRUE(world.IsValid());

        const AttachmentPadRef pad_ref{"gantry", "pad_ecc"};
        std::string err;
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;
        for (int i = 0; i < 600; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* st = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(st, nullptr);
        EXPECT_EQ(st->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
        const auto* link = FindLink(world->GetSceneState(), "payload", "payload");
        ASSERT_NE(link, nullptr);
        const Vector3d p_com = link->global_transform.translation().cast<double>() +
                               link->global_transform.linear().cast<double>() * com_offset;
        const Vector3d r_xy(p_com.x() - st->wrench.pad_origin_world.x(),
                            p_com.y() - st->wrench.pad_origin_world.y(),
                            0.0);
        EXPECT_NEAR(st->wrench.normal_tension_n, mass * g, 0.03);
        EXPECT_NEAR(st->wrench.tangential_shear_n, 0.0, 0.03);
        EXPECT_NEAR(st->wrench.peel_moment_nm, mass * g * r_xy.norm(), 0.03);
        EXPECT_NEAR(st->wrench.twist_moment_nm, 0.0, 0.03);

        // Shifting torque reference point to payload CoM cancels static gravity peel moment!
        const AttachmentPadWrench w_at_com = world->QueryAttachmentPadWrench(pad_ref, p_com);
        EXPECT_EQ(w_at_com.wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_NEAR(w_at_com.total_torque_at_ref_world.norm(), 0.0, 0.03);
        EXPECT_NEAR(w_at_com.peel_moment_nm, 0.0, 0.03);
    }

    // (b) Zero-gravity pure torque couples on a tilted 3D pad: pure twist (±) and pure peel!
    {
        const Eigen::Quaterniond tilt =
                Eigen::AngleAxisd(0.48, Vector3d::UnitX()) *
                Eigen::AngleAxisd(-0.36, Vector3d::UnitY());
        const Vector3d pad_normal_world = (tilt * Vector3d(0.0, 0.0, -1.0)).normalized();
        const Vector3d e1 = (tilt * Vector3d::UnitX()).normalized();
        const Vector3d e2 = (tilt * Vector3d::UnitY()).normalized();
        const Vector3d tool_pos(0.0, 0.0, 1.0);
        const Vector3d core_pos = tool_pos + pad_normal_world * 0.065;
        const double arm_span = 0.25;
        const double force_mag = 5.2; // Pure couple = 2 * 0.25 * 5.2 = 2.6 N*m.

        PhysicsSceneSnapshot snap;
        snap.scene_name = "s32c_pure_couples";
        auto pad = MakePadSnapshot(
                "gantry", "tool_link", "tilted_pad",
                Affine3::Identity(), Vector3d(0.0, 0.0, -1.0),
                DynamicAttachmentType::Weld, 1.8);
        snap.robots.push_back(MakeFixedToolRobot(
                "gantry",
                tool_pos.cast<RealType>(),
                Quaternion(tilt.cast<RealType>()),
                {pad}));
        snap.robots.push_back(MakeCoupledPayloadForPad(
                "spinner",
                core_pos.cast<RealType>(),
                Quaternion(tilt.cast<RealType>()),
                Vector3(0.20, 0.20, 0.12),
                1.0,
                static_cast<RealType>(arm_span)));

        auto world = BuildWorld(snap, Vector3::Zero(), dt);
        ASSERT_TRUE(world.IsValid());

        const AttachmentPadRef pad_ref{"gantry", "tilted_pad"};
        std::string err;
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;

        const Vector3d p_pos = core_pos + arm_span * e1;
        const Vector3d p_neg = core_pos - arm_span * e1;

        // Pure positive twist couple about +pad_normal_world (e1 x (-e2) = -UnitZ = +pad_normal_local).
        ASSERT_TRUE(world->SetLinkExternalForce(
                "spinner", "arm_pos", p_pos.cast<RealType>(), (-force_mag * e2).cast<RealType>()));
        ASSERT_TRUE(world->SetLinkExternalForce(
                "spinner", "arm_neg", p_neg.cast<RealType>(), (force_mag * e2).cast<RealType>()));
        for (int i = 0; i < 400; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* st_twist_pos = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(st_twist_pos, nullptr);
        EXPECT_EQ(st_twist_pos->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_NEAR(st_twist_pos->wrench.normal_tension_n, 0.0, 0.01);
        EXPECT_NEAR(st_twist_pos->wrench.tangential_shear_n, 0.0, 0.01);
        EXPECT_NEAR(st_twist_pos->wrench.twist_moment_signed_nm, 2.0 * arm_span * force_mag, 0.02);
        EXPECT_NEAR(st_twist_pos->wrench.twist_moment_nm, 2.0 * arm_span * force_mag, 0.02);
        EXPECT_NEAR(st_twist_pos->wrench.peel_moment_nm, 0.0, 0.02);

        // Flip couple direction -> twist_moment_signed_nm negates while twist_moment_nm stays positive.
        world->ClearExternalForces();
        ASSERT_TRUE(world->SetLinkExternalForce(
                "spinner", "arm_pos", p_pos.cast<RealType>(), (force_mag * e2).cast<RealType>()));
        ASSERT_TRUE(world->SetLinkExternalForce(
                "spinner", "arm_neg", p_neg.cast<RealType>(), (-force_mag * e2).cast<RealType>()));
        for (int i = 0; i < 400; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* st_twist_neg = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(st_twist_neg, nullptr);
        EXPECT_NEAR(st_twist_neg->wrench.twist_moment_signed_nm, -2.0 * arm_span * force_mag, 0.02);
        EXPECT_NEAR(st_twist_neg->wrench.twist_moment_nm, 2.0 * arm_span * force_mag, 0.02);
        EXPECT_NEAR(st_twist_neg->wrench.peel_moment_nm, 0.0, 0.02);

        // Switch to pure peel couple (forces along ±pad_normal_world on ±e1 arms).
        world->ClearExternalForces();
        ASSERT_TRUE(world->SetLinkExternalForce(
                "spinner", "arm_pos", p_pos.cast<RealType>(), (force_mag * pad_normal_world).cast<RealType>()));
        ASSERT_TRUE(world->SetLinkExternalForce(
                "spinner", "arm_neg", p_neg.cast<RealType>(), (-force_mag * pad_normal_world).cast<RealType>()));
        for (int i = 0; i < 400; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* st_peel = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(st_peel, nullptr);
        EXPECT_NEAR(st_peel->wrench.normal_tension_n, 0.0, 0.01);
        EXPECT_NEAR(st_peel->wrench.tangential_shear_n, 0.0, 0.01);
        EXPECT_NEAR(st_peel->wrench.twist_moment_nm, 0.0, 0.02);
        EXPECT_NEAR(st_peel->wrench.peel_moment_nm, 2.0 * arm_span * force_mag, 0.02);
    }
}

TEST(TestAttachmentPadWrench, S32c_MuJoCoDualPadLoadSharingAndReferencePointShiftEquilibrium) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double g = 9.81;
    constexpr double dt = 0.002;
    constexpr double mass = 2.40;
    const Vector3d com_offset(0.04, -0.02, 0.0);

    Affine3 left_local = Affine3::Identity();
    left_local.translation() = Vector3(-0.15, 0.0, 0.0);
    Affine3 right_local = Affine3::Identity();
    right_local.translation() = Vector3(0.15, 0.0, 0.0);

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32c_dual_pad_sharing";
    auto pad_l = MakePadSnapshot("gantry", "tool_link", "pad_left", left_local, Vector3d(0.0, 0.0, -1.0));
    auto pad_r = MakePadSnapshot("gantry", "tool_link", "pad_right", right_local, Vector3d(0.0, 0.0, -1.0));
    snap.robots.push_back(MakeFixedToolRobot(
            "gantry", Vector3(0.0, 0.0, 1.0), Quaternion::Identity(), {pad_l, pad_r}));
    snap.robots.push_back(MakeDynamicBox(
            "beam",
            Vector3(0.0, 0.0, 0.945),
            Vector3(0.40, 0.20, 0.10),
            mass,
            com_offset.cast<RealType>()));

    auto world = BuildWorld(snap, Vector3(0.0, 0.0, -g), dt);
    ASSERT_TRUE(world.IsValid());

    const AttachmentPadRef ref_l{"gantry", "pad_left"};
    const AttachmentPadRef ref_r{"gantry", "pad_right"};
    std::string err;
    ASSERT_TRUE(world->AttachAttachmentPad(ref_l, {}, 0, nullptr, &err).IsValid()) << err;
    ASSERT_TRUE(world->AttachAttachmentPad(ref_r, {}, 0, nullptr, &err).IsValid()) << err;

    for (int i = 0; i < 600; ++i) ASSERT_TRUE(world->Step(dt).completed);

    const auto* st_l = world->GetAttachmentPadState(ref_l);
    const auto* st_r = world->GetAttachmentPadState(ref_r);
    ASSERT_NE(st_l, nullptr);
    ASSERT_NE(st_r, nullptr);
    EXPECT_EQ(st_l->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_EQ(st_r->wrench.wrench_validity, AttachmentWrenchValidity::Valid);

    // Sum of vertical tensions equals total payload weight; right pad bears strictly larger share.
    EXPECT_NEAR(st_l->wrench.normal_tension_n + st_r->wrench.normal_tension_n, mass * g, 0.03);
    EXPECT_GT(st_r->wrench.normal_tension_n, st_l->wrench.normal_tension_n + 1.0);
    EXPECT_NEAR((st_l->wrench.force_world + st_r->wrench.force_world - Vector3d(0.0, 0.0, -mass * g)).norm(),
                0.0, 0.03);

    // Shift both pad wrenches to payload CoM and verify exact global rotational equilibrium:
    //   tau_O = sum_i (tau_i + (p_i - p_O) x F_i) == 0.
    const auto* beam = FindLink(world->GetSceneState(), "beam", "beam");
    ASSERT_NE(beam, nullptr);
    const Vector3d p_com = beam->global_transform.translation().cast<double>() +
                           beam->global_transform.linear().cast<double>() * com_offset;

    const AttachmentPadWrench wl_com = world->QueryAttachmentPadWrench(ref_l, p_com);
    const AttachmentPadWrench wr_com = world->QueryAttachmentPadWrench(ref_r, p_com);
    EXPECT_EQ(wl_com.wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_EQ(wr_com.wrench_validity, AttachmentWrenchValidity::Valid);

    const Vector3d expected_l_total =
            st_l->wrench.direct_constraint_torque_world +
            (st_l->wrench.anchor_a_world - p_com).cross(st_l->wrench.force_world);
    const Vector3d expected_r_total =
            st_r->wrench.direct_constraint_torque_world +
            (st_r->wrench.anchor_a_world - p_com).cross(st_r->wrench.force_world);
    EXPECT_NEAR((wl_com.total_torque_at_ref_world - expected_l_total).norm(), 0.0, 1e-12);
    EXPECT_NEAR((wr_com.total_torque_at_ref_world - expected_r_total).norm(), 0.0, 1e-12);

    const Vector3d net_moment_at_com =
            wl_com.total_torque_at_ref_world + wr_com.total_torque_at_ref_world;
    EXPECT_NEAR(net_moment_at_com.norm(), 0.0, 0.03);
}

TEST(TestAttachmentPadWrench, S32c_MuJoCoConnectVsWeldObservabilityMultiEnvAndCheckpoint) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double g = 9.81;
    constexpr double dt = 0.002;
    constexpr double mass = 1.50;
    const Vector3d com_offset(0.12, 0.0, 0.0);

    Affine3 left_local = Affine3::Identity();
    left_local.translation() = Vector3(-0.5, 0.0, 0.0);
    Affine3 right_local = Affine3::Identity();
    right_local.translation() = Vector3(0.5, 0.0, 0.0);

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32c_connect_vs_weld";
    auto weld_pad = MakePadSnapshot(
            "gantry", "tool_link", "weld_pad",
            left_local, Vector3d(0.0, 0.0, -1.0), DynamicAttachmentType::Weld);
    auto connect_pad = MakePadSnapshot(
            "gantry", "tool_link", "connect_pad",
            right_local, Vector3d(0.0, 0.0, -1.0), DynamicAttachmentType::Connect);
    snap.robots.push_back(MakeFixedToolRobot(
            "gantry", Vector3(0.0, 0.0, 1.0), Quaternion::Identity(), {weld_pad, connect_pad}));
    snap.robots.push_back(MakeDynamicBox(
            "box_weld", Vector3(-0.5, 0.0, 0.935), Vector3(0.20, 0.20, 0.12), mass, com_offset.cast<RealType>()));
    snap.robots.push_back(MakeDynamicBox(
            "box_conn", Vector3(0.5, 0.0, 0.935), Vector3(0.20, 0.20, 0.12), mass, com_offset.cast<RealType>()));

    auto world = BuildWorld(snap, Vector3(0.0, 0.0, -g), dt);
    ASSERT_TRUE(world.IsValid());
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(2));

    const AttachmentPadRef ref_weld{"gantry", "weld_pad"};
    const AttachmentPadRef ref_conn{"gantry", "connect_pad"};
    std::string err;
    // Attach both pads in env 0; leave env 1 unattached to verify multi-env isolation.
    ASSERT_TRUE(world->AttachAttachmentPad(ref_weld, {}, 0, nullptr, &err).IsValid()) << err;
    ASSERT_TRUE(world->AttachAttachmentPad(ref_conn, {}, 0, nullptr, &err).IsValid()) << err;

    ASSERT_TRUE(world->StepEnvironmentBatch(dt, 400, 2));

    const auto* st_weld = world->GetAttachmentPadState(ref_weld, 0);
    const auto* st_conn = world->GetAttachmentPadState(ref_conn, 0);
    ASSERT_NE(st_weld, nullptr);
    ASSERT_NE(st_conn, nullptr);

    // Weld reports full 6D observable wrench with significant peel moment.
    EXPECT_EQ(st_weld->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_TRUE(st_weld->wrench.linear_forces_observable);
    EXPECT_TRUE(st_weld->wrench.rotational_moments_observable);
    EXPECT_NEAR(st_weld->wrench.normal_tension_n, mass * g, 0.03);
    EXPECT_GT(st_weld->wrench.peel_moment_nm, 1.5);

    // Connect reports observable linear tension/shear only; rotational moments are strictly unobservable!
    EXPECT_EQ(st_conn->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_TRUE(st_conn->wrench.linear_forces_observable);
    EXPECT_FALSE(st_conn->wrench.rotational_moments_observable);
    EXPECT_GT(st_conn->wrench.normal_tension_n, 1.0);
    EXPECT_DOUBLE_EQ(st_conn->wrench.direct_constraint_torque_world.norm(), 0.0);
    EXPECT_DOUBLE_EQ(st_conn->wrench.total_torque_at_ref_world.norm(), 0.0);
    EXPECT_DOUBLE_EQ(st_conn->wrench.torque_pad.norm(), 0.0);
    EXPECT_DOUBLE_EQ(st_conn->wrench.twist_moment_signed_nm, 0.0);
    EXPECT_DOUBLE_EQ(st_conn->wrench.twist_moment_nm, 0.0);
    EXPECT_DOUBLE_EQ(st_conn->wrench.peel_moment_nm, 0.0);

    // Shifted reference point on Connect computes explicit lever_arm_torque_world while keeping
    // rotational_moments_observable == false and peel/twist == 0.
    const Vector3d custom_ref(0.0, 0.25, 0.85);
    const AttachmentPadWrench conn_shifted = world->QueryAttachmentPadWrench(ref_conn, custom_ref, 0);
    EXPECT_EQ(conn_shifted.wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_TRUE(conn_shifted.linear_forces_observable);
    EXPECT_FALSE(conn_shifted.rotational_moments_observable);
    EXPECT_GT(conn_shifted.lever_arm_torque_world.norm(), 0.5);
    EXPECT_NEAR((conn_shifted.lever_arm_torque_world -
                 (conn_shifted.anchor_a_world - custom_ref).cross(conn_shifted.force_world))
                        .norm(),
                0.0, 1e-12);
    EXPECT_DOUBLE_EQ(conn_shifted.total_torque_at_ref_world.norm(), 0.0);
    EXPECT_DOUBLE_EQ(conn_shifted.peel_moment_nm, 0.0);
    EXPECT_DOUBLE_EQ(conn_shifted.twist_moment_nm, 0.0);

    // Env 1 remained cleanly unattached.
    const auto* env1_weld = world->GetAttachmentPadState(ref_weld, 1);
    ASSERT_NE(env1_weld, nullptr);
    EXPECT_FALSE(env1_weld->attached);
    EXPECT_EQ(env1_weld->wrench.wrench_validity, AttachmentWrenchValidity::Unattached);
    EXPECT_FALSE(env1_weld->wrench.linear_forces_observable);

    // Checkpoint capture -> release -> step -> restore -> pre-step shifted query reproduces exact wrench!
    const AttachmentPadWrench weld_shifted_pre = world->QueryAttachmentPadWrench(ref_weld, custom_ref, 0);
    const auto ckpt = world->CaptureCheckpoint();
    ASSERT_TRUE(ckpt.IsValid());

    ASSERT_TRUE(world->ReleaseAttachmentPad(ref_weld, 0));
    ASSERT_TRUE(world->StepEnvironmentBatch(dt, 20, 2));
    EXPECT_EQ(world->GetAttachmentPadState(ref_weld, 0)->wrench.wrench_validity,
              AttachmentWrenchValidity::Unattached);

    ASSERT_TRUE(world->RestoreCheckpoint(ckpt));
    const AttachmentPadWrench weld_shifted_restored =
            world->QueryAttachmentPadWrench(ref_weld, custom_ref, 0);
    EXPECT_EQ(weld_shifted_restored.wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_DOUBLE_EQ(weld_shifted_restored.normal_tension_n, weld_shifted_pre.normal_tension_n);
    EXPECT_DOUBLE_EQ(weld_shifted_restored.peel_moment_nm, weld_shifted_pre.peel_moment_nm);
    EXPECT_NEAR((weld_shifted_restored.total_torque_at_ref_world -
                 weld_shifted_pre.total_torque_at_ref_world)
                        .norm(),
                0.0, 1e-12);
}

TEST(TestAttachmentPadWrench, S43b_DirectContactAndCombinedWrenchSemanticsAndTransport) {
    // 1. Pure analytical & fail-closed checks for ApplyAttachmentPadDirectContactWrench.
    {
        static_assert(std::is_same_v<decltype(AttachmentPadWrench::direct_contact_force_world)::Scalar, double>);
        static_assert(std::is_same_v<decltype(AttachmentPadWrench::combined_torque_pad)::Scalar, double>);

        const Vector3d pad_origin(0.1, -0.2, 1.0);
        const Vector3d custom_ref(0.25, 0.05, 0.90);
        const Eigen::Matrix3d pad_rot =
                Eigen::AngleAxisd(0.4, Vector3d::UnitZ()).toRotationMatrix();
        const Vector3d n_local(0.0, 0.0, -1.0);
        const Vector3d f_weld(1.5, -2.0, -8.0);
        const Vector3d t_weld(0.3, -0.4, 0.2);
        const Vector3d f_direct(-0.5, 1.2, 15.0);
        const Vector3d t_direct_pad_origin(0.1, 0.25, -0.15);

        AttachmentPadWrench w = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.5,
                pad_origin,
                pad_rot,
                n_local,
                pad_origin,
                f_weld,
                t_weld,
                custom_ref);
        ApplyAttachmentPadDirectContactWrench(
                w, pad_rot, 2u, f_direct, t_direct_pad_origin, true);
        EXPECT_EQ(w.wrench_validity, AttachmentWrenchValidity::Valid);
        EXPECT_TRUE(w.direct_contact_observable);
        EXPECT_EQ(w.direct_contact_count, 2u);
        EXPECT_TRUE(w.combined_force_observable);
        EXPECT_TRUE(w.combined_torque_observable);
        const Vector3d expected_t_direct_ref =
                t_direct_pad_origin + (pad_origin - custom_ref).cross(f_direct);
        EXPECT_NEAR((w.direct_contact_torque_at_ref_world - expected_t_direct_ref).norm(), 0.0, 1e-12);
        EXPECT_NEAR((w.direct_contact_force_pad - pad_rot.transpose() * f_direct).norm(), 0.0, 1e-12);
        EXPECT_NEAR((w.direct_contact_torque_pad - pad_rot.transpose() * expected_t_direct_ref).norm(), 0.0, 1e-12);
        EXPECT_NEAR((w.combined_force_world - (w.force_world + f_direct)).norm(), 0.0, 1e-12);
        EXPECT_NEAR((w.combined_torque_at_ref_world -
                     (w.total_torque_at_ref_world + expected_t_direct_ref))
                            .norm(),
                    0.0, 1e-12);

        // Non-finite direct contact input must fail closed to Invalid (never NaN).
        AttachmentPadWrench bad = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.5,
                pad_origin,
                pad_rot,
                n_local,
                pad_origin,
                f_weld,
                t_weld);
        ApplyAttachmentPadDirectContactWrench(
                bad,
                pad_rot,
                1u,
                Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0),
                Vector3d::Zero(),
                true);
        EXPECT_EQ(bad.wrench_validity, AttachmentWrenchValidity::Invalid);
        EXPECT_EQ(bad.invalid_reason, AttachmentWrenchInvalidReason::NonFiniteForce);
        EXPECT_FALSE(bad.direct_contact_observable);
        EXPECT_FALSE(bad.combined_force_observable);
        EXPECT_FALSE(bad.combined_torque_observable);
        EXPECT_DOUBLE_EQ(bad.combined_force_world.norm(), 0.0);
        EXPECT_DOUBLE_EQ(bad.direct_contact_force_world.norm(), 0.0);
    }

    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    // 2. Live MuJoCo press onto rigid table with 2-link host subtree (palm + child finger) + bystander:
    //    - Press palm + child finger downward against attached payload resting on static table.
    //    - Verify direct_contact_force_world (+Z upward on palm, PayloadOnPad) > 5 N,
    //      combined == constraint + direct_contact to 1e-12, custom reference-point transport exact,
    //      unattached bystander contact excluded, and unilateral press does NOT trigger overload break!
    constexpr double g = 9.81;
    constexpr double dt = 0.002;
    PhysicsSceneSnapshot snap;
    snap.scene_name = "s43b_direct_contact_press";

    // Static rigid table top at z = 0.80 m.
    snap.loose_collision_shapes.push_back(MakeBoxShape(
            "table_col",
            "/table_col",
            Vector3(1.0, 1.0, 0.10),
            Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, 0.75))));

    // Prismatic vertical gantry robot: base -> z_joint -> palm_link -> fixed -> child_finger_link.
    PhysicsRobotSnapshot bot;
    bot.name = "press_bot";
    bot.scene_path = "/press_bot";
    bot.global_transform = Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, 1.50));

    PhysicsLinkSnapshot base;
    base.name = "base_link";
    base.scene_path = "/press_bot/base_link";
    base.role = PhysicsLinkRole::Physical;
    base.has_inertial = true;
    base.mass = 20.0;
    base.inertia_diagonal = Vector3(0.2, 0.2, 0.2);
    base.global_transform = bot.global_transform;
    bot.links.push_back(base);

    // Payload box: size 0.20x0.20x0.12 resting on table (center z = 0.86, top face z = 0.92).
    // Palm starts at z = 0.940 (flush on payload top z = 0.920); child finger sits laterally at x = +0.06,
    // also flush at z = 0.920 so lifting in free air opens a clean clearance (0 contacts) while pressing
    // downward onto the rigid table creates strong unilateral contacts on both palm and child finger.
    const Affine3 palm_tf(Eigen::Translation<RealType, 3>(0.0, 0.0, 0.940));
    PhysicsLinkSnapshot palm;
    palm.name = "palm_link";
    palm.scene_path = "/press_bot/palm_link";
    palm.role = PhysicsLinkRole::Physical;
    palm.has_inertial = true;
    palm.mass = 1.0;
    palm.inertia_diagonal = Vector3(0.01, 0.01, 0.01);
    palm.global_transform = palm_tf;
    palm.collision_shapes.push_back(MakeBoxShape(
            "palm_bumper",
            "/press_bot/palm_link/bumper",
            Vector3(0.06, 0.06, 0.04),
            palm_tf)); // bottom face at z = 0.920
    bot.links.push_back(std::move(palm));

    const Affine3 finger_tf(Eigen::Translation<RealType, 3>(0.06, 0.0, 0.940));
    PhysicsLinkSnapshot finger;
    finger.name = "child_finger_link";
    finger.scene_path = "/press_bot/child_finger_link";
    finger.role = PhysicsLinkRole::Physical;
    finger.has_inertial = true;
    finger.mass = 0.2;
    finger.inertia_diagonal = Vector3(0.002, 0.002, 0.002);
    finger.global_transform = finger_tf;
    finger.collision_shapes.push_back(MakeBoxShape(
            "finger_bumper",
            "/press_bot/child_finger_link/bumper",
            Vector3(0.03, 0.06, 0.04),
            finger_tf)); // bottom face at z = 0.920
    bot.links.push_back(std::move(finger));

    PhysicsJointSnapshot jz;
    jz.name = "z_slide";
    jz.scene_path = "/press_bot/z_slide";
    jz.joint_type = static_cast<int>(JointType::Prismatic);
    jz.parent_link = "base_link";
    jz.child_link = "palm_link";
    jz.axis = Vector3(0.0, 0.0, 1.0);
    jz.lower_limit = -0.3;
    jz.upper_limit = 0.3;
    jz.armature = 0.2;
    jz.damping = 10.0;
    jz.drive_mode = static_cast<int>(JointDriveMode::Position);
    jz.drive_stiffness = 5000.0;
    jz.drive_damping = 200.0;
    jz.global_transform = palm_tf;
    bot.joints.push_back(jz);

    PhysicsJointSnapshot j_finger;
    j_finger.name = "finger_fixed";
    j_finger.scene_path = "/press_bot/finger_fixed";
    j_finger.joint_type = static_cast<int>(JointType::Fixed);
    j_finger.parent_link = "palm_link";
    j_finger.child_link = "child_finger_link";
    j_finger.global_transform = finger_tf;
    bot.joints.push_back(j_finger);

    Affine3 pad_local = Affine3::Identity();
    pad_local.translation() = Vector3(0.0, 0.0, -0.020); // pad origin at z = 0.925 (5 mm above payload top 0.920)
    auto pad = MakePadSnapshot(
            "press_bot", "palm_link", "main_pad",
            pad_local, Vector3d(0.0, 0.0, -1.0), DynamicAttachmentType::Weld);
    pad.compliance.solref = {0.015, 1.0};
    pad.max_normal_tension_n = 25.0; // Tight tension limit — pushing down MUST NOT trigger tension overload!
    pad.max_tangential_shear_n = 60.0;
    pad.max_peel_moment_nm = 25.0;
    pad.max_twist_moment_nm = 25.0;
    pad.overload_break_time_s = 0.05;
    pad.global_transform = palm_tf * pad_local;
    bot.attachment_pads.push_back(pad);
    snap.robots.push_back(std::move(bot));

    snap.robots.push_back(MakeDynamicBox("payload", Vector3(0.0, 0.0, 0.86), Vector3(0.20, 0.20, 0.12), 1.0));
    // Bystander box sitting off to the side on the table (unattached)
    snap.robots.push_back(MakeDynamicBox("bystander", Vector3(0.35, 0.0, 0.86), Vector3(0.12, 0.12, 0.12), 1.0));

    auto world = BuildWorld(snap, Vector3(0.0, 0.0, -g), dt);
    ASSERT_TRUE(world.IsValid());
    const AttachmentPadRef pad_ref{"press_bot", "main_pad"};
    std::string err;
    ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;

    // (a) Free-air lift (+0.05 m): zero palm<->payload unilateral contact; combined == constraint!
    ASSERT_TRUE(world->SetJointControl("press_bot", "z_slide", PhysicsJointControlMode::Position, static_cast<RealType>(0.05)));
    for (int i = 0; i < 200; ++i) ASSERT_TRUE(world->Step(dt).completed);
    const auto* st_air = world->GetAttachmentPadState(pad_ref);
    ASSERT_NE(st_air, nullptr);
    EXPECT_TRUE(st_air->attached);
    EXPECT_EQ(st_air->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_TRUE(st_air->wrench.direct_contact_observable);
    EXPECT_EQ(st_air->wrench.direct_contact_count, 0u);
    EXPECT_DOUBLE_EQ(st_air->wrench.direct_contact_force_world.norm(), 0.0);
    EXPECT_TRUE(st_air->wrench.combined_force_observable);
    EXPECT_TRUE(st_air->wrench.combined_torque_observable);
    EXPECT_NEAR((st_air->wrench.combined_force_world - st_air->wrench.force_world).norm(), 0.0, 1e-12);
    EXPECT_NEAR((st_air->wrench.combined_torque_at_ref_world - st_air->wrench.total_torque_at_ref_world).norm(),
                0.0, 1e-12);

    // (b) Press downward smoothly (-0.010 m) onto rigid table: child_finger_link & palm_link make unilateral
    //     contact with payload! Verify PayloadOnPad sign (+Z upward force on pad), non-zero torque from
    //     offset child_finger_link, exact combined == constraint + direct, exact custom-ref transport,
    //     and NO false overload break despite pushing force >> 25 N tension limit!
    for (int s = 1; s <= 10; ++s) {
        const RealType z_cmd = static_cast<RealType>(0.05 + (-0.010 - 0.05) * static_cast<double>(s) / 10.0);
        ASSERT_TRUE(world->SetJointControl("press_bot", "z_slide", PhysicsJointControlMode::Position, z_cmd));
        for (int i = 0; i < 15; ++i) ASSERT_TRUE(world->Step(dt).completed);
    }
    for (int i = 0; i < 150; ++i) ASSERT_TRUE(world->Step(dt).completed);
    const auto* st_press = world->GetAttachmentPadState(pad_ref);
    ASSERT_NE(st_press, nullptr);
    ASSERT_TRUE(st_press->attached) << "Unilateral pushing press must NOT cause vacuum tension overload!";
    EXPECT_EQ(st_press->overload.overload_break_count, 0u);
    EXPECT_EQ(st_press->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_TRUE(st_press->wrench.direct_contact_observable);
    EXPECT_GT(st_press->wrench.direct_contact_count, 0u);
    // Payload pushes UPWARD (+Z) on downward-pressing palm/finger!
    EXPECT_GT(st_press->wrench.direct_contact_force_world.z(), 5.0);
    // In pad frame (pad_normal = -Z, identity rotation), +Z world is +Z pad (opposite to tension normal -Z).
    EXPECT_NEAR(st_press->wrench.direct_contact_force_pad.z(),
                st_press->wrench.direct_contact_force_world.z(), 1e-12);
    // Offset child_finger_link at +X creates a measurable Y-axis contact torque about pad origin!
    EXPECT_GT(st_press->wrench.direct_contact_torque_at_ref_world.norm(), 0.05);
    EXPECT_NEAR((st_press->wrench.combined_force_world -
                 (st_press->wrench.force_world + st_press->wrench.direct_contact_force_world))
                        .norm(),
                0.0, 1e-12);
    EXPECT_NEAR((st_press->wrench.combined_torque_at_ref_world -
                 (st_press->wrench.total_torque_at_ref_world +
                  st_press->wrench.direct_contact_torque_at_ref_world))
                        .norm(),
                0.0, 1e-12);

    // Custom reference-point transport + Checkpoint round-trip preserve exact direct & combined wrench!
    const Vector3d custom_ref(0.08, -0.05, 0.98);
    const AttachmentPadWrench q_shifted = world->QueryAttachmentPadWrench(pad_ref, custom_ref);
    EXPECT_TRUE(q_shifted.direct_contact_observable);
    EXPECT_EQ(q_shifted.direct_contact_count, st_press->wrench.direct_contact_count);
    const Vector3d expected_direct_tau_ref =
            st_press->wrench.direct_contact_torque_at_ref_world +
            (st_press->wrench.pad_origin_world - custom_ref)
                    .cross(st_press->wrench.direct_contact_force_world);
    EXPECT_NEAR((q_shifted.direct_contact_torque_at_ref_world - expected_direct_tau_ref).norm(), 0.0, 1e-12);
    EXPECT_NEAR((q_shifted.combined_torque_at_ref_world -
                 (q_shifted.total_torque_at_ref_world + q_shifted.direct_contact_torque_at_ref_world))
                        .norm(),
                0.0, 1e-12);

    const auto ckpt = world->CaptureCheckpoint();
    ASSERT_TRUE(ckpt.IsValid());
    ASSERT_TRUE(world->ReleaseAttachmentPad(pad_ref, 0));
    ASSERT_TRUE(world->Step(dt).completed);
    EXPECT_FALSE(world->GetAttachmentPadState(pad_ref)->wrench.direct_contact_observable);
    ASSERT_TRUE(world->RestoreCheckpoint(ckpt));
    const AttachmentPadWrench q_restored = world->QueryAttachmentPadWrench(pad_ref, custom_ref);
    EXPECT_TRUE(q_restored.direct_contact_observable);
    EXPECT_EQ(q_restored.direct_contact_count, q_shifted.direct_contact_count);
    EXPECT_NEAR((q_restored.direct_contact_force_world - q_shifted.direct_contact_force_world).norm(), 0.0, 1e-12);
    EXPECT_NEAR((q_restored.direct_contact_torque_at_ref_world -
                 q_shifted.direct_contact_torque_at_ref_world)
                        .norm(),
                0.0, 1e-12);
    EXPECT_NEAR((q_restored.combined_torque_at_ref_world - q_shifted.combined_torque_at_ref_world).norm(),
                0.0, 1e-12);
}

TEST(TestAttachmentPadWrench, S43b_MultiPadNoDoubleCountingCoHostedAndNestedSubtrees) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double g = 9.81;
    constexpr double dt = 0.002;

    // (a) Co-hosted dual-pad array on ONE shared palm_link pressed onto ONE payload box on a table:
    //     Sum of direct_contact_force across both pads MUST equal exact total palm<->payload unilateral
    //     contact force (ZERO double-counting!).
    {
        PhysicsSceneSnapshot snap;
        snap.scene_name = "s43b_cohosted_dual_pads";
        snap.loose_collision_shapes.push_back(MakeBoxShape(
                "table_col", "/table_col", Vector3(1.0, 1.0, 0.10),
                Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, 0.75))));

        PhysicsRobotSnapshot bot;
        bot.name = "array_bot";
        bot.scene_path = "/array_bot";
        bot.global_transform = Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, 1.50));

        PhysicsLinkSnapshot base;
        base.name = "base_link";
        base.scene_path = "/array_bot/base_link";
        base.role = PhysicsLinkRole::Physical;
        base.has_inertial = true;
        base.mass = 20.0;
        base.inertia_diagonal = Vector3(0.2, 0.2, 0.2);
        base.global_transform = bot.global_transform;
        bot.links.push_back(base);

        const Affine3 palm_tf(Eigen::Translation<RealType, 3>(0.0, 0.0, 0.940));
        PhysicsLinkSnapshot palm;
        palm.name = "palm_link";
        palm.scene_path = "/array_bot/palm_link";
        palm.role = PhysicsLinkRole::Physical;
        palm.has_inertial = true;
        palm.mass = 1.0;
        palm.inertia_diagonal = Vector3(0.01, 0.01, 0.01);
        palm.global_transform = palm_tf;
        palm.collision_shapes.push_back(MakeBoxShape(
                "palm_plate", "/array_bot/palm_link/plate", Vector3(0.16, 0.10, 0.04), palm_tf));
        bot.links.push_back(std::move(palm));

        PhysicsJointSnapshot jz;
        jz.name = "z_slide";
        jz.scene_path = "/array_bot/z_slide";
        jz.joint_type = static_cast<int>(JointType::Prismatic);
        jz.parent_link = "base_link";
        jz.child_link = "palm_link";
        jz.axis = Vector3(0.0, 0.0, 1.0);
        jz.lower_limit = -0.2;
        jz.upper_limit = 0.2;
        jz.armature = 0.2;
        jz.damping = 10.0;
        jz.drive_mode = static_cast<int>(JointDriveMode::Position);
        jz.drive_stiffness = 5000.0;
        jz.drive_damping = 200.0;
        jz.global_transform = palm_tf;
        bot.joints.push_back(jz);

        Affine3 pad_a_local = Affine3(Eigen::Translation<RealType, 3>(-0.05, 0.0, -0.020));
        Affine3 pad_b_local = Affine3(Eigen::Translation<RealType, 3>(0.05, 0.0, -0.020));
        auto pad_a = MakePadSnapshot("array_bot", "palm_link", "pad_left", pad_a_local, Vector3d(0.0, 0.0, -1.0));
        auto pad_b = MakePadSnapshot("array_bot", "palm_link", "pad_right", pad_b_local, Vector3d(0.0, 0.0, -1.0));
        pad_a.compliance.solref = {0.015, 1.0};
        pad_b.compliance.solref = {0.015, 1.0};
        pad_a.global_transform = palm_tf * pad_a_local;
        pad_b.global_transform = palm_tf * pad_b_local;
        bot.attachment_pads = {pad_a, pad_b};
        snap.robots.push_back(std::move(bot));

        snap.robots.push_back(MakeDynamicBox("payload", Vector3(0.0, 0.0, 0.86), Vector3(0.24, 0.20, 0.12), 1.0));

        auto world = BuildWorld(snap, Vector3(0.0, 0.0, -g), dt);
        ASSERT_TRUE(world.IsValid());
        const AttachmentPadRef ref_a{"array_bot", "pad_left"};
        const AttachmentPadRef ref_b{"array_bot", "pad_right"};
        std::string err;
        ASSERT_TRUE(world->AttachAttachmentPad(ref_a, {}, 0, nullptr, &err).IsValid()) << err;
        ASSERT_TRUE(world->AttachAttachmentPad(ref_b, {}, 0, nullptr, &err).IsValid()) << err;

        ASSERT_TRUE(world->SetJointControl("array_bot", "z_slide", PhysicsJointControlMode::Position, static_cast<RealType>(-0.012)));
        for (int i = 0; i < 200; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* st_a = world->GetAttachmentPadState(ref_a);
        const auto* st_b = world->GetAttachmentPadState(ref_b);
        ASSERT_NE(st_a, nullptr);
        ASSERT_NE(st_b, nullptr);
        EXPECT_TRUE(st_a->wrench.direct_contact_observable);
        EXPECT_TRUE(st_b->wrench.direct_contact_observable);

        // Compute ground-truth total unilateral contact count & force on palm_link <-> payload from scene contacts.
        std::uint32_t expected_contacts = 0;
        Vector3d expected_force_on_palm = Vector3d::Zero();
        for (const auto& c : world->GetSceneState().contacts) {
            if (c.robot_name == "array_bot" && c.link_name == "palm_link" &&
                c.other_robot_name == "payload") {
                ++expected_contacts;
                expected_force_on_palm += c.force.cast<double>();
            }
        }
        ASSERT_GT(expected_contacts, 0u);
        ASSERT_GT(expected_force_on_palm.z(), 5.0);
        EXPECT_EQ(st_a->wrench.direct_contact_count + st_b->wrench.direct_contact_count, expected_contacts);
        const Vector3d sum_pad_direct =
                st_a->wrench.direct_contact_force_world + st_b->wrench.direct_contact_force_world;
        EXPECT_NEAR((sum_pad_direct - expected_force_on_palm).norm(), 0.0, 1e-4);
    }

    // (b) Nested parent/child pads (wrist_link -> palm_link): contacts on palm_link belong EXCLUSIVELY
    //     to child_pad on palm_link; parent_pad on wrist_link MUST report 0 contacts (no double-counting!).
    {
        PhysicsSceneSnapshot snap;
        snap.scene_name = "s43b_nested_parent_child_pads";
        snap.loose_collision_shapes.push_back(MakeBoxShape(
                "table_col", "/table_col", Vector3(1.0, 1.0, 0.10),
                Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, 0.75))));

        PhysicsRobotSnapshot bot;
        bot.name = "nested_bot";
        bot.scene_path = "/nested_bot";
        bot.global_transform = Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, 1.50));

        PhysicsLinkSnapshot base;
        base.name = "base_link";
        base.scene_path = "/nested_bot/base_link";
        base.role = PhysicsLinkRole::Physical;
        base.has_inertial = true;
        base.mass = 20.0;
        base.inertia_diagonal = Vector3(0.2, 0.2, 0.2);
        base.global_transform = bot.global_transform;
        bot.links.push_back(base);

        const Affine3 wrist_tf(Eigen::Translation<RealType, 3>(0.0, 0.0, 0.985));
        PhysicsLinkSnapshot wrist;
        wrist.name = "wrist_link";
        wrist.scene_path = "/nested_bot/wrist_link";
        wrist.role = PhysicsLinkRole::Physical;
        wrist.has_inertial = true;
        wrist.mass = 0.5;
        wrist.inertia_diagonal = Vector3(0.01, 0.01, 0.01);
        wrist.global_transform = wrist_tf;
        bot.links.push_back(wrist);

        const Affine3 palm_tf(Eigen::Translation<RealType, 3>(0.0, 0.0, 0.940));
        PhysicsLinkSnapshot palm;
        palm.name = "palm_link";
        palm.scene_path = "/nested_bot/palm_link";
        palm.role = PhysicsLinkRole::Physical;
        palm.has_inertial = true;
        palm.mass = 0.5;
        palm.inertia_diagonal = Vector3(0.01, 0.01, 0.01);
        palm.global_transform = palm_tf;
        palm.collision_shapes.push_back(MakeBoxShape(
                "palm_plate", "/nested_bot/palm_link/plate", Vector3(0.08, 0.08, 0.04), palm_tf));
        bot.links.push_back(std::move(palm));

        PhysicsJointSnapshot jz;
        jz.name = "z_slide";
        jz.scene_path = "/nested_bot/z_slide";
        jz.joint_type = static_cast<int>(JointType::Prismatic);
        jz.parent_link = "base_link";
        jz.child_link = "wrist_link";
        jz.axis = Vector3(0.0, 0.0, 1.0);
        jz.lower_limit = -0.2;
        jz.upper_limit = 0.2;
        jz.armature = 0.2;
        jz.damping = 10.0;
        jz.drive_mode = static_cast<int>(JointDriveMode::Position);
        jz.drive_stiffness = 5000.0;
        jz.drive_damping = 200.0;
        jz.global_transform = wrist_tf;
        bot.joints.push_back(jz);

        PhysicsJointSnapshot j_wp;
        j_wp.name = "wrist_to_palm";
        j_wp.scene_path = "/nested_bot/wrist_to_palm";
        j_wp.joint_type = static_cast<int>(JointType::Fixed);
        j_wp.parent_link = "wrist_link";
        j_wp.child_link = "palm_link";
        j_wp.global_transform = palm_tf;
        bot.joints.push_back(j_wp);

        // Mount parent_pad on wrist_link with pad face also at z=0.925 (closer or equal!),
        // and child_pad on palm_link (deeper host link in tree -> MUST own all palm_link contacts!).
        Affine3 parent_local = Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, -0.065));
        Affine3 child_local = Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, -0.020));
        auto parent_pad = MakePadSnapshot(
                "nested_bot", "wrist_link", "parent_pad", parent_local, Vector3d(0.0, 0.0, -1.0));
        auto child_pad = MakePadSnapshot(
                "nested_bot", "palm_link", "child_pad", child_local, Vector3d(0.0, 0.0, -1.0));
        parent_pad.compliance.solref = {0.015, 1.0};
        child_pad.compliance.solref = {0.015, 1.0};
        parent_pad.global_transform = wrist_tf * parent_local;
        child_pad.global_transform = palm_tf * child_local;
        bot.attachment_pads = {parent_pad, child_pad};
        snap.robots.push_back(std::move(bot));

        snap.robots.push_back(MakeDynamicBox("payload", Vector3(0.0, 0.0, 0.86), Vector3(0.20, 0.20, 0.12), 1.0));

        auto world = BuildWorld(snap, Vector3(0.0, 0.0, -g), dt);
        ASSERT_TRUE(world.IsValid());
        const AttachmentPadRef ref_parent{"nested_bot", "parent_pad"};
        const AttachmentPadRef ref_child{"nested_bot", "child_pad"};
        std::string err;
        ASSERT_TRUE(world->AttachAttachmentPad(ref_parent, {}, 0, nullptr, &err).IsValid()) << err;
        ASSERT_TRUE(world->AttachAttachmentPad(ref_child, {}, 0, nullptr, &err).IsValid()) << err;

        ASSERT_TRUE(world->SetJointControl("nested_bot", "z_slide", PhysicsJointControlMode::Position, static_cast<RealType>(-0.012)));
        for (int i = 0; i < 200; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* st_parent = world->GetAttachmentPadState(ref_parent);
        const auto* st_child = world->GetAttachmentPadState(ref_child);
        ASSERT_NE(st_parent, nullptr);
        ASSERT_NE(st_child, nullptr);
        EXPECT_EQ(st_parent->wrench.direct_contact_count, 0u);
        EXPECT_DOUBLE_EQ(st_parent->wrench.direct_contact_force_world.norm(), 0.0);
        EXPECT_GT(st_child->wrench.direct_contact_count, 0u);
        EXPECT_GT(st_child->wrench.direct_contact_force_world.z(), 5.0);
    }
}

TEST(TestAttachmentPadWrench, S43b_ConnectDirectContactDoesNotFabricateCombinedTorque) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double g = 9.81;
    constexpr double dt = 0.002;
    PhysicsSceneSnapshot snap;
    snap.scene_name = "s43b_connect_direct_contact";
    snap.loose_collision_shapes.push_back(MakeBoxShape(
            "table_col", "/table_col", Vector3(1.0, 1.0, 0.10),
            Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, 0.75))));

    PhysicsRobotSnapshot bot;
    bot.name = "conn_bot";
    bot.scene_path = "/conn_bot";
    bot.global_transform = Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, 1.50));

    PhysicsLinkSnapshot base;
    base.name = "base_link";
    base.scene_path = "/conn_bot/base_link";
    base.role = PhysicsLinkRole::Physical;
    base.has_inertial = true;
    base.mass = 20.0;
    base.inertia_diagonal = Vector3(0.2, 0.2, 0.2);
    base.global_transform = bot.global_transform;
    bot.links.push_back(base);

    const Affine3 palm_tf(Eigen::Translation<RealType, 3>(0.0, 0.0, 0.940));
    PhysicsLinkSnapshot palm;
    palm.name = "palm_link";
    palm.scene_path = "/conn_bot/palm_link";
    palm.role = PhysicsLinkRole::Physical;
    palm.has_inertial = true;
    palm.mass = 1.0;
    palm.inertia_diagonal = Vector3(0.01, 0.01, 0.01);
    palm.global_transform = palm_tf;
    palm.collision_shapes.push_back(MakeBoxShape(
            "palm_plate", "/conn_bot/palm_link/plate", Vector3(0.08, 0.08, 0.04), palm_tf));
    bot.links.push_back(std::move(palm));

    PhysicsJointSnapshot jz;
    jz.name = "z_slide";
    jz.scene_path = "/conn_bot/z_slide";
    jz.joint_type = static_cast<int>(JointType::Prismatic);
    jz.parent_link = "base_link";
    jz.child_link = "palm_link";
    jz.axis = Vector3(0.0, 0.0, 1.0);
    jz.lower_limit = -0.2;
    jz.upper_limit = 0.2;
    jz.armature = 0.2;
    jz.damping = 10.0;
    jz.drive_mode = static_cast<int>(JointDriveMode::Position);
    jz.drive_stiffness = 5000.0;
    jz.drive_damping = 200.0;
    jz.global_transform = palm_tf;
    bot.joints.push_back(jz);

    Affine3 pad_local = Affine3(Eigen::Translation<RealType, 3>(0.0, 0.0, -0.020));
    auto pad = MakePadSnapshot(
            "conn_bot", "palm_link", "conn_pad", pad_local, Vector3d(0.0, 0.0, -1.0),
            DynamicAttachmentType::Connect);
    pad.compliance.solref = {0.015, 1.0};
    pad.global_transform = palm_tf * pad_local;
    bot.attachment_pads = {pad};
    snap.robots.push_back(std::move(bot));

    snap.robots.push_back(MakeDynamicBox("payload", Vector3(0.0, 0.0, 0.86), Vector3(0.20, 0.20, 0.12), 1.0));

    auto world = BuildWorld(snap, Vector3(0.0, 0.0, -g), dt);
    ASSERT_TRUE(world.IsValid());
    const AttachmentPadRef pad_ref{"conn_bot", "conn_pad"};
    std::string err;
    ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;

    ASSERT_TRUE(world->SetJointControl("conn_bot", "z_slide", PhysicsJointControlMode::Position, static_cast<RealType>(-0.012)));
    for (int i = 0; i < 200; ++i) ASSERT_TRUE(world->Step(dt).completed);

    const auto* st = world->GetAttachmentPadState(pad_ref);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_TRUE(st->wrench.linear_forces_observable);
    EXPECT_FALSE(st->wrench.rotational_moments_observable);
    EXPECT_TRUE(st->wrench.direct_contact_observable);
    EXPECT_GT(st->wrench.direct_contact_count, 0u);
    EXPECT_GT(st->wrench.direct_contact_force_world.z(), 5.0);
    EXPECT_TRUE(st->wrench.combined_force_observable);
    EXPECT_NEAR((st->wrench.combined_force_world -
                 (st->wrench.force_world + st->wrench.direct_contact_force_world))
                        .norm(),
                0.0, 1e-12);
    // Connect MUST NEVER fabricate combined rotational moments!
    EXPECT_FALSE(st->wrench.combined_torque_observable);
    EXPECT_DOUBLE_EQ(st->wrench.combined_torque_at_ref_world.norm(), 0.0);
    EXPECT_DOUBLE_EQ(st->wrench.combined_torque_pad.norm(), 0.0);
}

} // namespace
