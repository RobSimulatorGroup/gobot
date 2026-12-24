/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cmath>
#include <string>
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
                                    RealType mass = 1.0) {
    PhysicsRobotSnapshot robot;
    robot.name = name;
    robot.scene_path = "/" + name;
    robot.standalone_rigid_body = true;
    robot.global_transform = Affine3::Identity();
    robot.global_transform.translation() = pos;

    PhysicsLinkSnapshot link;
    link.name = name;
    link.scene_path = "/" + name;
    link.role = PhysicsLinkRole::Physical;
    link.has_inertial = true;
    link.global_transform = robot.global_transform;
    link.mass = mass;
    link.inertia_diagonal = Vector3(0.01, 0.01, 0.01);
    link.collision_shapes.push_back(MakeBoxShape(
            name + "_geom",
            "/" + name + "/shape",
            size,
            robot.global_transform));
    robot.links.push_back(std::move(link));
    return robot;
}

PhysicsAttachmentPadSnapshot MakePadSnapshot(
        const std::string& robot_name,
        const std::string& link_name,
        const std::string& pad_name,
        const Vector3& local_in_link_pos,
        const Vector3d& pad_normal,
        const std::vector<Vector3d>& contact_offsets,
        double engagement_distance = 0.015,
        double max_alignment_angle_deg = 25.0,
        std::uint32_t min_engaged_points = 1,
        AttachmentPadMechanism mechanism = AttachmentPadMechanism::Vacuum,
        DynamicAttachmentType constraint_type = DynamicAttachmentType::Weld,
        bool enabled = true) {
    PhysicsAttachmentPadSnapshot pad;
    pad.name = pad_name;
    pad.scene_path = "/" + robot_name + "/" + link_name + "/" + pad_name;
    pad.robot_name = robot_name;
    pad.link_name = link_name;
    pad.local_transform = Affine3::Identity();
    pad.local_transform.translation() = local_in_link_pos;
    pad.enabled = enabled;
    pad.mechanism = mechanism;
    pad.constraint_type = constraint_type;
    pad.pad_normal = pad_normal.normalized();
    pad.pad_radius = 0.04;
    pad.contact_point_offsets = contact_offsets;
    pad.engagement_distance = engagement_distance;
    pad.max_alignment_angle_deg = max_alignment_angle_deg;
    pad.min_engaged_points = min_engaged_points;
    pad.compliance.solref = {0.006, 1.0};
    pad.compliance.solimp = {0.95, 0.99, 0.001, 0.5, 2.0};
    pad.compliance.torquescale = 1.0;
    return pad;
}

PhysicsRobotSnapshot MakeGantryToolRobot(
        const std::string& robot_name,
        const Vector3& tool_pos,
        std::vector<PhysicsAttachmentPadSnapshot> pads) {
    PhysicsRobotSnapshot robot;
    robot.name = robot_name;
    robot.scene_path = "/" + robot_name;
    robot.standalone_rigid_body = false;
    robot.global_transform = Affine3::Identity();
    robot.global_transform.translation() = tool_pos;

    PhysicsLinkSnapshot link;
    link.name = "tool_link";
    link.scene_path = "/" + robot_name + "/tool_link";
    link.role = PhysicsLinkRole::Physical;
    link.has_inertial = true;
    link.mass = 2.0;
    link.inertia_diagonal = Vector3(0.02, 0.02, 0.02);
    link.global_transform = robot.global_transform;

    Affine3 shape_local = Affine3::Identity();
    shape_local.translation() = Vector3(0.0, 0.0, 0.03);
    Affine3 shape_global = link.global_transform * shape_local;
    link.collision_shapes.push_back(MakeBoxShape(
            "tool_housing",
            "/" + robot_name + "/tool_link/housing",
            Vector3(0.06, 0.06, 0.04),
            shape_global));

    robot.links.push_back(std::move(link));
    for (auto& pad : pads) {
        pad.global_transform = robot.global_transform * pad.local_transform;
        robot.attachment_pads.push_back(std::move(pad));
    }
    return robot;
}

TEST(TestAttachmentPadEngagement, S32b_MultiPointEngagementBoundaryPenetrationAndAttachRelease) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    const std::vector<Vector3d> four_corners = {
            Vector3d(-0.03, -0.03, 0.0),
            Vector3d(0.03, -0.03, 0.0),
            Vector3d(0.03, 0.03, 0.0),
            Vector3d(-0.03, 0.03, 0.0),
    };

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32b_engagement_boundary";
    snap.robots.push_back(MakeGantryToolRobot(
            "gantry",
            Vector3(0.0, 0.0, 1.0),
            {MakePadSnapshot("gantry",
                             "tool_link",
                             "main_pad",
                             Vector3(0.0, 0.0, 0.0),
                             Vector3d(0.0, 0.0, -1.0),
                             four_corners,
                             0.015,
                             25.0,
                             3)}));
    // Box height 0.12 (half=0.06). Start at z=0.915 -> top face at z=0.975 (gap=0.025 > 0.015).
    snap.robots.push_back(MakeDynamicBox("payload_box", Vector3(0.0, 0.0, 0.915)));

    Ref<PhysicsWorld> world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(world.IsValid());
    PhysicsWorldSettings settings;
    settings.gravity = Vector3(0.0, 0.0, -9.81);
    settings.fixed_time_step = 0.002;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    world->SetSettings(settings);
    ASSERT_TRUE(world->Build(snap)) << world->GetLastError();

    // Auto mode allocates exactly 1 Weld slot for the single declared Weld pad.
    EXPECT_EQ(world->GetDynamicAttachmentPoolCapacity(), (DynamicAttachmentPoolCapacity{1, 0}));

    const AttachmentPadRef pad_ref{"gantry", "main_pad"};

    // 1. Out of range (25 mm > 15 mm): rejected cleanly.
    const auto out_of_range = world->QueryAttachmentPadEngagement(pad_ref);
    EXPECT_FALSE(out_of_range.eligible);
    EXPECT_EQ(out_of_range.reject_reason, AttachmentPadRejectReason::NoEligibleCandidate);
    EXPECT_EQ(out_of_range.total_engaged_points, 0u);
    ASSERT_EQ(out_of_range.samples.size(), 4u);
    for (const auto& s : out_of_range.samples) {
        EXPECT_FALSE(s.hit);
        EXPECT_FALSE(s.engaged);
        EXPECT_EQ(s.reject_reason, AttachmentPadPointRejectReason::NoHit);
    }
    std::string err;
    AttachmentPadEngagementResult fail_eng;
    EXPECT_FALSE(world->AttachAttachmentPad(pad_ref, {}, 0, &fail_eng, &err).IsValid());
    EXPECT_EQ(fail_eng.reject_reason, AttachmentPadRejectReason::NoEligibleCandidate);
    EXPECT_FALSE(err.empty());

    // 2. Move payload into range: z=0.935 -> top face at z=0.995 (gap = +0.005 m).
    ASSERT_TRUE(world->ResetLinkState(
            "payload_box", "payload_box",
            Vector3(0.0, 0.0, 0.935), Quaternion::Identity(),
            Vector3::Zero(), Vector3::Zero()));
    const auto in_range = world->QueryAttachmentPadEngagement(pad_ref);
    EXPECT_TRUE(in_range.eligible) << in_range.message;
    EXPECT_EQ(in_range.reject_reason, AttachmentPadRejectReason::None);
    EXPECT_EQ(in_range.candidate_engaged_points, 4u);
    EXPECT_EQ(in_range.total_engaged_points, 4u);
    EXPECT_EQ(in_range.distinct_eligible_bodies, 1u);
    EXPECT_TRUE(in_range.has_candidate);
    EXPECT_EQ(in_range.candidate_body, (DynamicAttachmentBodyRef{"payload_box", "payload_box"}));
    EXPECT_NEAR(in_range.mean_candidate_distance_m, 0.005, 1.0e-5);
    EXPECT_NEAR(in_range.max_candidate_alignment_angle_deg, 0.0, 1.0e-5);

    // 3. Establish attachment via pad API and verify payload stays suspended under gravity.
    AttachmentPadEngagementResult attach_eng;
    const DynamicAttachmentHandle handle =
            world->AttachAttachmentPad(pad_ref, {}, 0, &attach_eng, &err);
    ASSERT_TRUE(handle.IsValid()) << err;
    EXPECT_TRUE(attach_eng.eligible);
    EXPECT_EQ(attach_eng.active_handle, handle);

    const AttachmentPadState* pad_state = world->GetAttachmentPadState(pad_ref);
    ASSERT_NE(pad_state, nullptr);
    EXPECT_TRUE(pad_state->attached);
    EXPECT_EQ(pad_state->active_handle, handle);
    EXPECT_EQ(pad_state->attached_body, (DynamicAttachmentBodyRef{"payload_box", "payload_box"}));

    // Double-attach on same pad must be rejected as AlreadyAttached.
    AttachmentPadEngagementResult double_eng;
    EXPECT_FALSE(world->AttachAttachmentPad(pad_ref, {}, 0, &double_eng, &err).IsValid());
    EXPECT_EQ(double_eng.reject_reason, AttachmentPadRejectReason::AlreadyAttached);
    EXPECT_TRUE(double_eng.already_attached);
    EXPECT_EQ(double_eng.active_handle, handle);

    for (int i = 0; i < 80; ++i) {
        ASSERT_TRUE(world->Step(0.002).completed);
    }
    const DynamicAttachmentState* dyn_state = world->GetDynamicAttachmentState(handle);
    ASSERT_NE(dyn_state, nullptr);
    EXPECT_EQ(dyn_state->wrench_validity, AttachmentWrenchValidity::Valid);
    // Payload weight pulls downward (-Z) on host tool link -> force_world.z() ~= -m*g = -9.81 N.
    EXPECT_NEAR(dyn_state->force_world.z(), -9.81, 0.35);
    // Anchor on body_a is at pad origin (0, 0, 1.0).
    EXPECT_NEAR(dyn_state->anchor_a_world.z(), 1.0, 1.0e-5);

    const RealType z_held = world->GetSceneState().robots[1].links[0].global_transform.translation().z();
    EXPECT_NEAR(z_held, 0.935, 0.008);

    // 4. Release pad -> payload falls freely under gravity.
    ASSERT_TRUE(world->ReleaseAttachmentPad(pad_ref, 0, &err)) << err;
    pad_state = world->GetAttachmentPadState(pad_ref);
    ASSERT_NE(pad_state, nullptr);
    EXPECT_FALSE(pad_state->attached);
    EXPECT_FALSE(pad_state->active_handle.IsValid());
    // Releasing an unattached pad must fail cleanly.
    EXPECT_FALSE(world->ReleaseAttachmentPad(pad_ref, 0, &err));

    for (int i = 0; i < 80; ++i) {
        ASSERT_TRUE(world->Step(0.002).completed);
    }
    const RealType z_dropped = world->GetSceneState().robots[1].links[0].global_transform.translation().z();
    EXPECT_LT(z_dropped, z_held - 0.08);

    // 5. Compliant contact penetration (2 mm into pad face: top face at z=1.002 -> gap = -0.002 m).
    ASSERT_TRUE(world->ResetLinkState(
            "payload_box", "payload_box",
            Vector3(0.0, 0.0, 0.942), Quaternion::Identity(),
            Vector3::Zero(), Vector3::Zero()));
    const auto penetrating = world->QueryAttachmentPadEngagement(pad_ref);
    EXPECT_TRUE(penetrating.eligible) << penetrating.message;
    EXPECT_EQ(penetrating.candidate_engaged_points, 4u);
    EXPECT_NEAR(penetrating.mean_candidate_distance_m, -0.002, 1.0e-5);
    EXPECT_NEAR(penetrating.max_candidate_alignment_angle_deg, 0.0, 1.0e-5);
}

TEST(TestAttachmentPadEngagement, S32b_AlignmentAngleThresholdOnRotatedSurface) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32b_alignment_angle";
    snap.robots.push_back(MakeGantryToolRobot(
            "gantry",
            Vector3(0.0, 0.0, 1.0),
            {MakePadSnapshot("gantry",
                             "tool_link",
                             "center_pad",
                             Vector3(0.0, 0.0, 0.0),
                             Vector3d(0.0, 0.0, -1.0),
                             {Vector3d::Zero()},
                             0.020,
                             25.0,
                             1)}));
    snap.robots.push_back(MakeDynamicBox("tilted_box", Vector3(0.0, 0.0, 0.92)));

    Ref<PhysicsWorld> world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(world.IsValid());
    PhysicsWorldSettings settings;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    world->SetSettings(settings);
    ASSERT_TRUE(world->Build(snap)) << world->GetLastError();

    const AttachmentPadRef pad_ref{"gantry", "center_pad"};

    // Tilt 20 deg around Y (within 25 deg limit). Distance from box center to top face along Z:
    // half_z / cos(20 deg) = 0.06 / 0.93969 = 0.06385 m -> put center at z = 1.0 - 0.06385 - 0.005 = 0.93115.
    const Quaternion q_20(Eigen::AngleAxis<RealType>(static_cast<RealType>(20.0 * kPi / 180.0),
                                                     Vector3::UnitY()));
    ASSERT_TRUE(world->ResetLinkState(
            "tilted_box", "tilted_box",
            Vector3(0.0, 0.0, 0.931), q_20, Vector3::Zero(), Vector3::Zero()));
    const auto ok_tilt = world->QueryAttachmentPadEngagement(pad_ref);
    EXPECT_TRUE(ok_tilt.eligible) << ok_tilt.message;
    EXPECT_NEAR(ok_tilt.max_candidate_alignment_angle_deg, 20.0, 0.05);

    // Tilt 35 deg around Y (> 25 deg limit). half_z / cos(35 deg) = 0.07325 -> center at z = 0.92175.
    const Quaternion q_35(Eigen::AngleAxis<RealType>(static_cast<RealType>(35.0 * kPi / 180.0),
                                                     Vector3::UnitY()));
    ASSERT_TRUE(world->ResetLinkState(
            "tilted_box", "tilted_box",
            Vector3(0.0, 0.0, 0.921), q_35, Vector3::Zero(), Vector3::Zero()));
    const auto bad_tilt = world->QueryAttachmentPadEngagement(pad_ref);
    EXPECT_FALSE(bad_tilt.eligible);
    EXPECT_EQ(bad_tilt.reject_reason, AttachmentPadRejectReason::NoEligibleCandidate);
    ASSERT_EQ(bad_tilt.samples.size(), 1u);
    EXPECT_TRUE(bad_tilt.samples[0].hit);
    EXPECT_FALSE(bad_tilt.samples[0].engaged);
    EXPECT_EQ(bad_tilt.samples[0].reject_reason, AttachmentPadPointRejectReason::MisalignedNormal);
    EXPECT_NEAR(bad_tilt.samples[0].alignment_angle_deg, 35.0, 0.05);
}

TEST(TestAttachmentPadEngagement, S32b_PerBodyMinEngagedPointsStraddleAndTargetFilterNoXray) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    const std::vector<Vector3d> line_points = {
            Vector3d(-0.045, 0.0, 0.0),
            Vector3d(-0.015, 0.0, 0.0),
            Vector3d(0.015, 0.0, 0.0),
            Vector3d(0.045, 0.0, 0.0),
    };

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32b_straddle_and_filter";
    snap.robots.push_back(MakeGantryToolRobot(
            "gantry",
            Vector3(0.0, 0.0, 1.0),
            {MakePadSnapshot("gantry",
                             "tool_link",
                             "line_pad",
                             Vector3(0.0, 0.0, 0.0),
                             Vector3d(0.0, 0.0, -1.0),
                             line_points,
                             0.015,
                             25.0,
                             3)}));
    // box_left covers x in [-0.205, -0.005], top face z = 0.995 (gap = 0.005).
    snap.robots.push_back(MakeDynamicBox("box_left", Vector3(-0.105, 0.0, 0.935)));
    // box_right covers x in [+0.005, +0.205], top face z = 0.995 (gap = 0.005).
    snap.robots.push_back(MakeDynamicBox("box_right", Vector3(0.105, 0.0, 0.935)));

    Ref<PhysicsWorld> world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(world.IsValid());
    PhysicsWorldSettings settings;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    world->SetSettings(settings);
    ASSERT_TRUE(world->Build(snap)) << world->GetLastError();

    const AttachmentPadRef pad_ref{"gantry", "line_pad"};

    // 1. Straddle 2 + 2 across two boxes with min_engaged_points=3 -> MUST be rejected!
    const auto straddle = world->QueryAttachmentPadEngagement(pad_ref);
    EXPECT_FALSE(straddle.eligible);
    EXPECT_EQ(straddle.reject_reason, AttachmentPadRejectReason::InsufficientEngagedPoints);
    EXPECT_EQ(straddle.total_engaged_points, 4u);
    EXPECT_EQ(straddle.distinct_eligible_bodies, 2u);
    EXPECT_EQ(straddle.candidate_engaged_points, 2u);

    // 2. Shift box_left so it covers x in [-0.175, +0.025] (hits 3 points: -0.045, -0.015, +0.015)
    //    and box_right covers x in [+0.030, +0.230] (hits 1 point: +0.045).
    ASSERT_TRUE(world->ResetLinkState(
            "box_left", "box_left",
            Vector3(-0.075, 0.0, 0.935), Quaternion::Identity(),
            Vector3::Zero(), Vector3::Zero()));
    ASSERT_TRUE(world->ResetLinkState(
            "box_right", "box_right",
            Vector3(0.130, 0.0, 0.935), Quaternion::Identity(),
            Vector3::Zero(), Vector3::Zero()));
    const auto majority = world->QueryAttachmentPadEngagement(pad_ref);
    EXPECT_TRUE(majority.eligible) << majority.message;
    EXPECT_EQ(majority.candidate_body, (DynamicAttachmentBodyRef{"box_left", "box_left"}));
    EXPECT_EQ(majority.candidate_engaged_points, 3u);
    EXPECT_EQ(majority.total_engaged_points, 4u);
    EXPECT_EQ(majority.distinct_eligible_bodies, 2u);

    // 3. Target filter for box_right only engages 1 point (< 3) -> InsufficientEngagedPoints.
    AttachmentPadContactOptions filter_right;
    filter_right.target_filter = DynamicAttachmentBodyRef{"box_right", "box_right"};
    const auto filtered_partial = world->QueryAttachmentPadEngagement(pad_ref, filter_right);
    EXPECT_FALSE(filtered_partial.eligible);
    EXPECT_EQ(filtered_partial.reject_reason, AttachmentPadRejectReason::InsufficientEngagedPoints);
    EXPECT_EQ(filtered_partial.candidate_engaged_points, 1u);

    // 4. Occlusion / no x-ray test: place box_left directly above box_right under the pad.
    //    box_left top z=0.996 (gap=0.004, bottom z=0.992), box_right top z=0.990 (gap=0.010).
    //    With target_filter=box_right, nearest hit is box_left -> TargetFilterMismatch (never shoots through!).
    ASSERT_TRUE(world->ResetLinkState(
            "box_left", "box_left",
            Vector3(0.0, 0.0, 0.936), Quaternion::Identity(),
            Vector3::Zero(), Vector3::Zero()));
    ASSERT_TRUE(world->ResetLinkState(
            "box_right", "box_right",
            Vector3(0.0, 0.0, 0.930), Quaternion::Identity(),
            Vector3::Zero(), Vector3::Zero()));
    const auto occluded = world->QueryAttachmentPadEngagement(pad_ref, filter_right);
    EXPECT_FALSE(occluded.eligible);
    EXPECT_EQ(occluded.reject_reason, AttachmentPadRejectReason::TargetFilterMismatch);
    EXPECT_EQ(occluded.total_engaged_points, 0u);
    for (const auto& s : occluded.samples) {
        EXPECT_TRUE(s.hit);
        EXPECT_EQ(s.hit_body, (DynamicAttachmentBodyRef{"box_left", "box_left"}));
        EXPECT_EQ(s.reject_reason, AttachmentPadPointRejectReason::TargetFilterMismatch);
    }
}

TEST(TestAttachmentPadEngagement, S32b_MechanismDisabledStaticSelfRobotAndExternalReleaseSync) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32b_eligibility_guards";

    // Robot with:
    //   - tool_link: hosts vacuum_pad, disabled_pad, magnetic_pad, and occluded_pad
    //   - guard_finger: sibling link of same robot positioned directly below occluded_pad
    PhysicsRobotSnapshot robot = MakeGantryToolRobot(
            "gantry",
            Vector3(0.0, 0.0, 1.0),
            {
                    MakePadSnapshot("gantry", "tool_link", "vacuum_pad",
                                    Vector3(0.0, 0.0, 0.0), Vector3d(0.0, 0.0, -1.0),
                                    {Vector3d::Zero()}, 0.015, 25.0, 1,
                                    AttachmentPadMechanism::Vacuum, DynamicAttachmentType::Weld, true),
                    MakePadSnapshot("gantry", "tool_link", "disabled_pad",
                                    Vector3(0.0, 0.0, 0.0), Vector3d(0.0, 0.0, -1.0),
                                    {Vector3d::Zero()}, 0.015, 25.0, 1,
                                    AttachmentPadMechanism::Vacuum, DynamicAttachmentType::Weld, false),
                    MakePadSnapshot("gantry", "tool_link", "magnetic_pad",
                                    Vector3(0.0, 0.0, 0.0), Vector3d(0.0, 0.0, -1.0),
                                    {Vector3d::Zero()}, 0.015, 25.0, 1,
                                    AttachmentPadMechanism::Magnetic, DynamicAttachmentType::Weld, true),
                    MakePadSnapshot("gantry", "tool_link", "occluded_pad",
                                    Vector3(0.30, 0.0, 0.0), Vector3d(0.0, 0.0, -1.0),
                                    {Vector3d::Zero()}, 0.015, 25.0, 1,
                                    AttachmentPadMechanism::Vacuum, DynamicAttachmentType::Weld, true),
            });

    PhysicsLinkSnapshot finger;
    finger.name = "guard_finger";
    finger.scene_path = "/gantry/guard_finger";
    finger.role = PhysicsLinkRole::Physical;
    finger.has_inertial = true;
    finger.mass = 0.2;
    finger.inertia_diagonal = Vector3(0.001, 0.001, 0.001);
    finger.global_transform = Affine3::Identity();
    finger.global_transform.translation() = Vector3(0.30, 0.0, 0.990);
    finger.collision_shapes.push_back(MakeBoxShape(
            "finger_geom", "/gantry/guard_finger/shape",
            Vector3(0.05, 0.05, 0.01), finger.global_transform));
    robot.links.push_back(std::move(finger));

    PhysicsJointSnapshot finger_joint;
    finger_joint.name = "finger_joint";
    finger_joint.scene_path = "/gantry/finger_joint";
    finger_joint.parent_link = "tool_link";
    finger_joint.child_link = "guard_finger";
    finger_joint.joint_type = static_cast<int>(JointType::Revolute);
    finger_joint.axis = Vector3::UnitY();
    finger_joint.global_transform = Affine3::Identity();
    finger_joint.global_transform.translation() = Vector3(0.30, 0.0, 0.990);
    robot.joints.push_back(std::move(finger_joint));
    snap.robots.push_back(std::move(robot));

    // Static fixture box welded to world directly below vacuum_pad at z=0.935 (top z=0.995).
    Affine3 static_table_tf = Affine3::Identity();
    static_table_tf.translation() = Vector3(0.0, 0.0, 0.935);
    PhysicsShapeSnapshot static_table = MakeBoxShape(
            "static_table", "/static_table",
            Vector3(0.25, 0.25, 0.12), static_table_tf);
    snap.loose_collision_shapes.push_back(std::move(static_table));

    // Dynamic box right behind guard_finger (at x=0.30, top z=0.988, gap=0.012 <= 0.015).
    snap.robots.push_back(MakeDynamicBox("behind_finger_box", Vector3(0.30, 0.0, 0.928)));

    Ref<PhysicsWorld> world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(world.IsValid());
    PhysicsWorldSettings settings;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    world->SetSettings(settings);
    ASSERT_TRUE(world->Build(snap)) << world->GetLastError();

    // 1. Missing pad -> PadNotFound.
    EXPECT_EQ(world->QueryAttachmentPadEngagement({"gantry", "nonexistent"}).reject_reason,
              AttachmentPadRejectReason::PadNotFound);

    // 2. Disabled pad -> PadDisabled.
    const auto disabled_q = world->QueryAttachmentPadEngagement({"gantry", "disabled_pad"});
    EXPECT_FALSE(disabled_q.eligible);
    EXPECT_EQ(disabled_q.reject_reason, AttachmentPadRejectReason::PadDisabled);

    // 3. Magnetic mechanism -> explicitly rejected as UnsupportedMechanism.
    const auto mag_q = world->QueryAttachmentPadEngagement({"gantry", "magnetic_pad"});
    EXPECT_FALSE(mag_q.eligible);
    EXPECT_EQ(mag_q.reject_reason, AttachmentPadRejectReason::UnsupportedMechanism);
    EXPECT_NE(mag_q.message.find("Magnetic"), std::string::npos);
    std::string err;
    EXPECT_FALSE(world->AttachAttachmentPad({"gantry", "magnetic_pad"}, {}, 0, nullptr, &err).IsValid());
    EXPECT_NE(err.find("Magnetic"), std::string::npos);

    // 4. Static world geom rejected by default, allowed only when allow_static_targets=true.
    const auto static_default = world->QueryAttachmentPadEngagement({"gantry", "vacuum_pad"});
    EXPECT_FALSE(static_default.eligible);
    EXPECT_EQ(static_default.reject_reason, AttachmentPadRejectReason::NoEligibleCandidate);
    ASSERT_EQ(static_default.samples.size(), 1u);
    EXPECT_EQ(static_default.samples[0].reject_reason,
              AttachmentPadPointRejectReason::IneligibleStaticBody);

    AttachmentPadContactOptions allow_static;
    allow_static.allow_static_targets = true;
    const auto static_allowed = world->QueryAttachmentPadEngagement({"gantry", "vacuum_pad"}, allow_static);
    EXPECT_TRUE(static_allowed.eligible) << static_allowed.message;
    EXPECT_TRUE(static_allowed.candidate_body.IsWorld());

    // 5. Sibling link of same robot occludes behind_finger_box -> IneligibleSelfRobot (no x-ray!).
    const auto self_occluded = world->QueryAttachmentPadEngagement({"gantry", "occluded_pad"});
    EXPECT_FALSE(self_occluded.eligible);
    ASSERT_EQ(self_occluded.samples.size(), 1u);
    EXPECT_EQ(self_occluded.samples[0].reject_reason,
              AttachmentPadPointRejectReason::IneligibleSelfRobot);
    EXPECT_EQ(self_occluded.samples[0].hit_body, (DynamicAttachmentBodyRef{"gantry", "guard_finger"}));

    // When allow_self_robot_attachment=true, sibling link becomes eligible.
    AttachmentPadContactOptions allow_self;
    allow_self.allow_self_robot_attachment = true;
    const auto self_allowed = world->QueryAttachmentPadEngagement({"gantry", "occluded_pad"}, allow_self);
    EXPECT_TRUE(self_allowed.eligible) << self_allowed.message;
    EXPECT_EQ(self_allowed.candidate_body, (DynamicAttachmentBodyRef{"gantry", "guard_finger"}));

    // 6. External ReleaseDynamicAttachment immediately syncs pad state back to unattached.
    const DynamicAttachmentHandle h =
            world->AttachAttachmentPad({"gantry", "vacuum_pad"}, allow_static, 0, nullptr, &err);
    ASSERT_TRUE(h.IsValid()) << err;
    ASSERT_TRUE(world->GetAttachmentPadState({"gantry", "vacuum_pad"})->attached);
    ASSERT_TRUE(world->ReleaseDynamicAttachment(h, 0, &err)) << err;
    EXPECT_FALSE(world->GetAttachmentPadState({"gantry", "vacuum_pad"})->attached);
    EXPECT_FALSE(world->GetAttachmentPadState({"gantry", "vacuum_pad"})->active_handle.IsValid());
}

TEST(TestAttachmentPadEngagement, S32b_DualPadSharedPayloadMultiEnvAndCheckpointRestore) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32b_dual_pad_multienv_checkpoint";
    snap.robots.push_back(MakeGantryToolRobot(
            "dual_tool",
            Vector3(0.0, 0.0, 1.0),
            {
                    MakePadSnapshot("dual_tool", "tool_link", "left_tool/MainPad",
                                    Vector3(-0.08, 0.0, 0.0), Vector3d(0.0, 0.0, -1.0),
                                    {Vector3d::Zero()}, 0.015, 25.0, 1),
                    MakePadSnapshot("dual_tool", "tool_link", "right_tool/MainPad",
                                    Vector3(0.08, 0.0, 0.0), Vector3d(0.0, 0.0, -1.0),
                                    {Vector3d::Zero()}, 0.015, 25.0, 1),
            }));
    // Wide shared payload box (0.30 x 0.20 x 0.12) under both pads (gap = 0.005 m).
    snap.robots.push_back(MakeDynamicBox("shared_box", Vector3(0.0, 0.0, 0.935), Vector3(0.30, 0.20, 0.12), 2.0));

    Ref<PhysicsWorld> world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(world.IsValid());
    PhysicsWorldSettings settings;
    settings.gravity = Vector3(0.0, 0.0, -9.81);
    settings.fixed_time_step = 0.002;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    world->SetSettings(settings);
    ASSERT_TRUE(world->Build(snap)) << world->GetLastError();
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(2)) << world->GetLastError();

    EXPECT_EQ(world->GetDynamicAttachmentPoolCapacity(), (DynamicAttachmentPoolCapacity{2, 0}));

    const AttachmentPadRef left_pad{"dual_tool", "left_tool/MainPad"};
    const AttachmentPadRef right_pad{"dual_tool", "right_tool/MainPad"};

    // Move Env 1 payload far away so Env 0 engages and Env 1 rejects.
    ASSERT_TRUE(world->ResetEnvironmentLinkState(
            1, "shared_box", "shared_box",
            Vector3(0.0, 0.0, 0.60), Quaternion::Identity(),
            Vector3::Zero(), Vector3::Zero()));

    std::string err;
    const DynamicAttachmentHandle h_left = world->AttachAttachmentPad(left_pad, {}, 0, nullptr, &err);
    ASSERT_TRUE(h_left.IsValid()) << err;
    const DynamicAttachmentHandle h_right = world->AttachAttachmentPad(right_pad, {}, 0, nullptr, &err);
    ASSERT_TRUE(h_right.IsValid()) << err;
    EXPECT_NE(h_left.slot, h_right.slot);

    // Env 1 must remain completely isolated and reject engagement.
    EXPECT_FALSE(world->QueryAttachmentPadEngagement(left_pad, {}, 1).eligible);
    EXPECT_FALSE(world->GetAttachmentPadState(left_pad, 1)->attached);

    ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 50, 2));
    const RealType z_env0 = world->GetEnvironmentState(0)->robots[1].links[0].global_transform.translation().z();
    const RealType z_env1 = world->GetEnvironmentState(1)->robots[1].links[0].global_transform.translation().z();
    EXPECT_NEAR(z_env0, 0.935, 0.01);
    EXPECT_LT(z_env1, 0.56);

    // Capture checkpoint while both Env 0 pads are attached.
    Ref<PhysicsRuntimeCheckpoint> ckpt = world->CaptureCheckpoint();
    ASSERT_TRUE(ckpt.IsValid());

    // Release both pads in Env 0 and let payload fall.
    ASSERT_TRUE(world->ReleaseAttachmentPad(left_pad, 0, &err)) << err;
    ASSERT_TRUE(world->ReleaseAttachmentPad(right_pad, 0, &err)) << err;
    EXPECT_FALSE(world->GetAttachmentPadState(left_pad, 0)->attached);
    ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 60, 2));
    EXPECT_LT(world->GetEnvironmentState(0)->robots[1].links[0].global_transform.translation().z(), 0.88);

    // Restore checkpoint -> both pads re-attached with strictly newer monotonic generations!
    ASSERT_TRUE(world->RestoreCheckpoint(ckpt, {0})) << world->GetLastError();
    const AttachmentPadState* restored_left = world->GetAttachmentPadState(left_pad, 0);
    const AttachmentPadState* restored_right = world->GetAttachmentPadState(right_pad, 0);
    ASSERT_NE(restored_left, nullptr);
    ASSERT_NE(restored_right, nullptr);
    EXPECT_TRUE(restored_left->attached);
    EXPECT_TRUE(restored_right->attached);
    EXPECT_EQ(restored_left->active_handle.slot, h_left.slot);
    EXPECT_GT(restored_left->active_handle.generation, h_left.generation);
    EXPECT_EQ(restored_right->active_handle.slot, h_right.slot);
    EXPECT_GT(restored_right->active_handle.generation, h_right.generation);
    // Pre-rollback handle must be rejected on release.
    EXPECT_FALSE(world->ReleaseDynamicAttachment(h_left, 0, &err));
    // Releasing via pad API cleanly releases the freshly minted post-restore handle.
    ASSERT_TRUE(world->ReleaseAttachmentPad(left_pad, 0, &err)) << err;
    ASSERT_TRUE(world->ReleaseAttachmentPad(right_pad, 0, &err)) << err;
    EXPECT_FALSE(world->GetAttachmentPadState(left_pad, 0)->attached);
    EXPECT_FALSE(world->GetAttachmentPadState(right_pad, 0)->attached);
}

TEST(TestAttachmentPadEngagement, S32b_NullBackendCleanRejection) {
    Ref<PhysicsWorld> null_world = PhysicsServer::CreateWorld(PhysicsBackendType::Null);
    ASSERT_TRUE(null_world.IsValid());
    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32b_null_world";
    ASSERT_TRUE(null_world->Build(snap));

    const auto q = null_world->QueryAttachmentPadEngagement({"r", "p"});
    EXPECT_FALSE(q.eligible);
    EXPECT_EQ(q.reject_reason, AttachmentPadRejectReason::UnsupportedBackend);
    std::string err;
    EXPECT_FALSE(null_world->AttachAttachmentPad({"r", "p"}, {}, 0, nullptr, &err).IsValid());
    EXPECT_FALSE(err.empty());
    EXPECT_FALSE(null_world->ReleaseAttachmentPad({"r", "p"}, 0, &err));
}

} // namespace
