/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "gobot/physics/backends/mujoco_physics_world.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/physics/physics_types.hpp"

namespace {

using namespace gobot;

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
                                    const Vector3& com_offset = Vector3::Zero()) {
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

PhysicsAttachmentPadSnapshot MakePadSnapshot(
        const std::string& robot_name,
        const std::string& link_name,
        const std::string& pad_name,
        const Vector3& local_pos,
        const AttachmentPadOverloadLimits& limits,
        DynamicAttachmentType constraint_type = DynamicAttachmentType::Weld) {
    PhysicsAttachmentPadSnapshot pad;
    pad.name = pad_name;
    pad.scene_path = "/" + robot_name + "/" + link_name + "/" + pad_name;
    pad.robot_name = robot_name;
    pad.link_name = link_name;
    pad.local_transform = Affine3::Identity();
    pad.local_transform.translation() = local_pos;
    pad.enabled = true;
    pad.mechanism = AttachmentPadMechanism::Vacuum;
    pad.constraint_type = constraint_type;
    pad.pad_normal = Vector3d(0.0, 0.0, -1.0);
    pad.pad_radius = 0.04;
    pad.contact_point_offsets = {Vector3d::Zero()};
    pad.engagement_distance = 0.02;
    pad.max_alignment_angle_deg = 25.0;
    pad.min_engaged_points = 1;
    pad.max_normal_tension_n = limits.max_normal_tension_n;
    pad.max_tangential_shear_n = limits.max_tangential_shear_n;
    pad.max_total_force_n = limits.max_total_force_n;
    pad.max_peel_moment_nm = limits.max_peel_moment_nm;
    pad.max_twist_moment_nm = limits.max_twist_moment_nm;
    pad.max_total_torque_nm = limits.max_total_torque_nm;
    pad.overload_break_time_s = limits.overload_break_time_s;
    pad.compliance.solref = {0.004, 1.0};
    pad.compliance.solimp = {0.95, 0.99, 0.001, 0.5, 2.0};
    pad.compliance.torquescale = 1.0;
    return pad;
}

PhysicsRobotSnapshot MakeFixedGantry(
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

    Affine3 shape_tf = robot.global_transform;
    shape_tf.translation() = robot.global_transform * Vector3(0.0, 0.0, 0.08);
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
                             double dt = 0.002) {
    PhysicsWorldSettings settings;
    settings.gravity = Vector3(0.0, 0.0, -9.81);
    settings.fixed_time_step = static_cast<RealType>(dt);
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    auto world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    if (!world.IsValid() || !world->IsAvailable()) return {};
    if (!world->Build(snapshot)) return {};
    return world;
}

TEST(TestAttachmentPadOverload, S32d_PureEvaluatorFailClosedPauseVariableDtAndConnectContract) {
    static_assert(std::is_same_v<decltype(AttachmentPadOverloadState::overload_elapsed_s), double>);
    static_assert(std::is_same_v<decltype(AttachmentPadOverloadState::overload_break_time_s), double>);
    static_assert(std::is_same_v<decltype(AttachmentPadOverloadState::last_overload_break_time_s), double>);

    AttachmentPadOverloadLimits limits;
    limits.max_normal_tension_n = 20.0;
    limits.max_tangential_shear_n = 15.0;
    limits.max_peel_moment_nm = 2.0;
    limits.max_twist_moment_nm = 1.5;
    limits.overload_break_time_s = 0.050;

    auto make_valid_weld = [](double tension, double shear, double peel, double twist) {
        AttachmentPadWrench w;
        w.constraint_type = DynamicAttachmentType::Weld;
        w.wrench_validity = AttachmentWrenchValidity::Valid;
        w.linear_forces_observable = true;
        w.rotational_moments_observable = true;
        w.normal_tension_n = tension;
        w.tangential_shear_n = shear;
        w.peel_moment_nm = peel;
        w.twist_moment_nm = twist;
        return w;
    };

    // 1. Pause (sim_dt_s == 0.0) never advances timer or breaks even under severe overload.
    {
        AttachmentPadOverloadState st;
        const auto heavy = make_valid_weld(50.0, 0.0, 0.0, 0.0);
        for (int i = 0; i < 100; ++i) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, heavy, limits, 0.0, 1.0, st));
            EXPECT_EQ(st.status, AttachmentPadLoadStatus::OverloadedPendingBreak);
            EXPECT_DOUBLE_EQ(st.overload_elapsed_s, 0.0);
            EXPECT_EQ(st.overload_break_count, 0u);
        }
    }

    // 2. Variable dt accumulates exact simulation time and breaks at exactly 0.050 s.
    {
        AttachmentPadOverloadState st;
        const auto heavy = make_valid_weld(0.0, 0.0, 3.0, 0.0);
        double sim_t = 0.0;
        const std::vector<double> dts = {0.003, 0.007, 0.015, 0.020}; // Sum = 0.045 < 0.050
        for (double dt : dts) {
            sim_t += dt;
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, heavy, limits, dt, sim_t, st));
            EXPECT_EQ(st.status, AttachmentPadLoadStatus::OverloadedPendingBreak);
            EXPECT_TRUE(st.peel_moment_exceeded);
            EXPECT_FALSE(st.normal_tension_exceeded);
        }
        EXPECT_NEAR(st.overload_elapsed_s, 0.045, 1e-12);
        sim_t += 0.005;
        EXPECT_TRUE(EvaluateAttachmentPadOverloadStep(true, heavy, limits, 0.005, sim_t, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::BrokenOverload);
        EXPECT_EQ(st.overload_break_count, 1u);
        EXPECT_NEAR(st.overload_elapsed_s, 0.050, 1e-12);
        EXPECT_NEAR(st.last_overload_break_time_s, 0.050, 1e-12);
    }

    // 3. Exact 25 x 0.002 s floating-point sum breaks on tick 25 (no 1-tick IEEE-754 slip).
    {
        AttachmentPadOverloadState st;
        const auto heavy = make_valid_weld(0.0, 0.0, 0.0, 2.5);
        for (int tick = 1; tick <= 24; ++tick) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, heavy, limits, 0.002, tick * 0.002, st));
            EXPECT_EQ(st.status, AttachmentPadLoadStatus::OverloadedPendingBreak);
            EXPECT_TRUE(st.twist_moment_exceeded);
        }
        EXPECT_TRUE(EvaluateAttachmentPadOverloadStep(true, heavy, limits, 0.002, 25 * 0.002, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::BrokenOverload);
    }

    // 4. Transient spike below break time resets cleanly when load returns to normal.
    {
        AttachmentPadOverloadState st;
        const auto heavy = make_valid_weld(25.0, 0.0, 0.0, 0.0);
        const auto normal = make_valid_weld(10.0, 0.0, 0.0, 0.0);
        for (int i = 0; i < 20; ++i) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, heavy, limits, 0.002, i * 0.002, st));
        }
        EXPECT_NEAR(st.overload_elapsed_s, 0.040, 1e-12);
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, normal, limits, 0.002, 0.042, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::Normal);
        EXPECT_DOUBLE_EQ(st.overload_elapsed_s, 0.0);
        EXPECT_FALSE(st.normal_tension_exceeded);
        EXPECT_EQ(st.overload_break_count, 0u);
    }

    // 5. Fail-closed on Invalid wrench, NaN/Inf wrench, NaN/negative dt, or invalid limits:
    //    NEVER returns true (NEVER auto-releases existing constraint).
    {
        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        const double kInf = std::numeric_limits<double>::infinity();

        AttachmentPadOverloadState st;
        st.overload_elapsed_s = 0.049;

        AttachmentPadWrench inv;
        inv.wrench_validity = AttachmentWrenchValidity::Invalid;
        inv.invalid_reason = AttachmentWrenchInvalidReason::MissingEqualityRows;
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, inv, limits, 0.010, 1.0, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::InvalidObservation);
        EXPECT_DOUBLE_EQ(st.overload_elapsed_s, 0.0);
        EXPECT_EQ(st.overload_break_count, 0u);

        auto nan_w = make_valid_weld(kNaN, 0.0, 0.0, 0.0);
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, nan_w, limits, 0.100, 1.1, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::InvalidObservation);
        EXPECT_EQ(st.overload_break_count, 0u);

        auto inf_w = make_valid_weld(10.0, kInf, 0.0, 0.0);
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, inf_w, limits, 0.100, 1.2, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::InvalidObservation);
        EXPECT_EQ(st.overload_break_count, 0u);

        auto heavy = make_valid_weld(100.0, 0.0, 0.0, 0.0);
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, heavy, limits, kNaN, 1.3, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::InvalidObservation);
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, heavy, limits, -0.01, 1.4, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::InvalidObservation);
        EXPECT_EQ(st.overload_break_count, 0u);
    }

    // 6. Connect constraint (rotational_moments_observable == false) never evaluates moments.
    {
        AttachmentPadOverloadState st;
        AttachmentPadWrench conn;
        conn.constraint_type = DynamicAttachmentType::Connect;
        conn.wrench_validity = AttachmentWrenchValidity::Valid;
        conn.linear_forces_observable = true;
        conn.rotational_moments_observable = false;
        conn.normal_tension_n = 10.0;
        conn.tangential_shear_n = 5.0;
        conn.peel_moment_nm = 999.0;  // Must be ignored because rotational_moments_observable == false.
        conn.twist_moment_nm = 999.0;
        for (int i = 0; i < 50; ++i) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, conn, limits, 0.005, i * 0.005, st));
            EXPECT_EQ(st.status, AttachmentPadLoadStatus::Normal);
            EXPECT_FALSE(st.peel_moment_exceeded);
            EXPECT_FALSE(st.twist_moment_exceeded);
        }
    }
}

TEST(TestAttachmentPadOverload, S32d_MuJoCoEccentricPeelThresholdBelowVsAboveControlExperiment) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double dt = 0.002;
    AttachmentPadOverloadLimits limits;
    limits.max_normal_tension_n = 80.0;
    limits.max_tangential_shear_n = 40.0;
    limits.max_peel_moment_nm = 2.0;
    limits.max_twist_moment_nm = 4.0;
    limits.overload_break_time_s = 0.050;

    auto run_case = [&](double com_offset_x) {
        PhysicsSceneSnapshot snap;
        snap.scene_name = "s32d_eccentric_peel";
        auto pad = MakePadSnapshot("gantry", "tool_link", "pad", Vector3::Zero(), limits);
        snap.robots.push_back(MakeFixedGantry("gantry", Vector3(0.0, 0.0, 1.0), {pad}));
        snap.robots.push_back(MakeDynamicBox(
                "payload",
                Vector3(0.0, 0.0, 0.935),
                Vector3(0.20, 0.20, 0.12),
                1.5,
                Vector3(static_cast<RealType>(com_offset_x), 0.0, 0.0)));
        return BuildWorld(snap, dt);
    };

    const AttachmentPadRef pad_ref{"gantry", "pad"};

    // Control (below threshold): peel ~ 1.5 * 9.81 * 0.10 = 1.47 N*m < 2.0 N*m -> stays held!
    {
        auto world = run_case(0.10);
        ASSERT_TRUE(world.IsValid());
        std::string err;
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;
        for (int i = 0; i < 300; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* ps = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(ps, nullptr);
        EXPECT_TRUE(ps->attached);
        EXPECT_EQ(ps->overload.status, AttachmentPadLoadStatus::Normal);
        EXPECT_DOUBLE_EQ(ps->overload.overload_elapsed_s, 0.0);
        EXPECT_FALSE(ps->overload.peel_moment_exceeded);
        EXPECT_EQ(ps->overload.overload_break_count, 0u);
        EXPECT_NEAR(ps->wrench.peel_moment_nm, 1.4715, 0.05);
        const auto* link = FindLink(world->GetSceneState(), "payload", "payload");
        ASSERT_NE(link, nullptr);
        EXPECT_NEAR(link->global_transform.translation().z(), 0.935, 0.015);
    }

    // Experiment (above threshold): peel ~ 1.5 * 9.81 * 0.20 = 2.94 N*m > 2.0 N*m -> breaks at 0.050 s!
    {
        auto world = run_case(0.20);
        ASSERT_TRUE(world.IsValid());
        std::string err;
        const auto handle = world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err);
        ASSERT_TRUE(handle.IsValid()) << err;

        bool saw_pending_break = false;
        int break_tick = -1;
        for (int tick = 1; tick <= 80; ++tick) {
            ASSERT_TRUE(world->Step(dt).completed);
            const auto* ps = world->GetAttachmentPadState(pad_ref);
            ASSERT_NE(ps, nullptr);
            if (ps->overload.status == AttachmentPadLoadStatus::OverloadedPendingBreak) {
                saw_pending_break = true;
                EXPECT_TRUE(ps->attached);
                EXPECT_TRUE(ps->overload.peel_moment_exceeded);
            }
            if (ps->overload.status == AttachmentPadLoadStatus::BrokenOverload) {
                break_tick = tick;
                EXPECT_FALSE(ps->attached);
                EXPECT_FALSE(ps->active_handle.IsValid());
                EXPECT_TRUE(ps->overload.peel_moment_exceeded);
                EXPECT_EQ(ps->overload.overload_break_count, 1u);
                EXPECT_GE(ps->overload.overload_elapsed_s + 1e-12, limits.overload_break_time_s);
                EXPECT_GT(ps->overload.last_overload_break_time_s, 0.0);
                break;
            }
        }
        EXPECT_TRUE(saw_pending_break);
        EXPECT_GE(break_tick, 25);
        EXPECT_LE(break_tick, 35);

        // Stale pre-break dynamic attachment handle is deterministically rejected.
        EXPECT_FALSE(world->ReleaseDynamicAttachment(handle, 0, &err));

        // Step further: payload physically falls under gravity and BrokenOverload stays latched.
        for (int i = 0; i < 60; ++i) ASSERT_TRUE(world->Step(dt).completed);
        const auto* ps_after = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(ps_after, nullptr);
        EXPECT_FALSE(ps_after->attached);
        EXPECT_EQ(ps_after->overload.status, AttachmentPadLoadStatus::BrokenOverload);
        EXPECT_EQ(ps_after->overload.overload_break_count, 1u);
        const auto* link = FindLink(world->GetSceneState(), "payload", "payload");
        ASSERT_NE(link, nullptr);
        EXPECT_LT(link->global_transform.translation().z(), 0.88);
    }
}

TEST(TestAttachmentPadOverload, S32d_MuJoCoTransientSpikeNoBreakAndExplicitReleaseVsOverload) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double dt = 0.002;
    AttachmentPadOverloadLimits limits;
    limits.max_normal_tension_n = 25.0;
    limits.max_tangential_shear_n = 40.0;
    limits.max_peel_moment_nm = 4.0;
    limits.max_twist_moment_nm = 4.0;
    limits.overload_break_time_s = 0.060;

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32d_transient_spike";
    auto pad = MakePadSnapshot("gantry", "tool_link", "pad", Vector3::Zero(), limits);
    snap.robots.push_back(MakeFixedGantry("gantry", Vector3(0.0, 0.0, 1.0), {pad}));
    snap.robots.push_back(MakeDynamicBox("payload", Vector3(0.0, 0.0, 0.935), Vector3(0.20, 0.20, 0.12), 1.0));

    auto world = BuildWorld(snap, dt);
    ASSERT_TRUE(world.IsValid());

    const AttachmentPadRef pad_ref{"gantry", "pad"};
    std::string err;
    ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;
    for (int i = 0; i < 60; ++i) ASSERT_TRUE(world->Step(dt).completed);
    EXPECT_EQ(world->GetAttachmentPadState(pad_ref)->overload.status, AttachmentPadLoadStatus::Normal);

    // Apply 2 consecutive transient spikes (each 0.036 s < 0.060 s) separated by normal recovery:
    // total spike time is 0.072 s > 0.060 s, proving the timer resets cleanly on recovery!
    for (int spike = 0; spike < 2; ++spike) {
        const auto* link = FindLink(world->GetSceneState(), "payload", "payload");
        ASSERT_NE(link, nullptr);
        ASSERT_TRUE(world->SetLinkExternalForce(
                "payload", "payload", link->global_transform.translation(), Vector3(0.0, 0.0, -30.0)));
        for (int i = 0; i < 18; ++i) ASSERT_TRUE(world->Step(dt).completed); // 0.036 s
        const auto* during = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(during, nullptr);
        EXPECT_TRUE(during->attached) << "spike=" << spike;
        EXPECT_EQ(during->overload.status, AttachmentPadLoadStatus::OverloadedPendingBreak);
        EXPECT_TRUE(during->overload.normal_tension_exceeded);
        EXPECT_GT(during->overload.overload_elapsed_s, 0.025);
        EXPECT_LT(during->overload.overload_elapsed_s, limits.overload_break_time_s);

        world->ClearExternalForces();
        for (int i = 0; i < 20; ++i) ASSERT_TRUE(world->Step(dt).completed);
        const auto* recovered = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(recovered, nullptr);
        EXPECT_TRUE(recovered->attached) << "spike=" << spike;
        EXPECT_EQ(recovered->overload.status, AttachmentPadLoadStatus::Normal);
        EXPECT_DOUBLE_EQ(recovered->overload.overload_elapsed_s, 0.0);
        EXPECT_FALSE(recovered->overload.normal_tension_exceeded);
        EXPECT_EQ(recovered->overload.overload_break_count, 0u);
    }

    // Explicit release transitions cleanly to Unattached (never misreported as BrokenOverload).
    ASSERT_TRUE(world->ReleaseAttachmentPad(pad_ref, 0, &err)) << err;
    const auto* released = world->GetAttachmentPadState(pad_ref);
    ASSERT_NE(released, nullptr);
    EXPECT_FALSE(released->attached);
    EXPECT_EQ(released->overload.status, AttachmentPadLoadStatus::Unattached);
    EXPECT_EQ(released->overload.overload_break_count, 0u);
}

TEST(TestAttachmentPadOverload, S32d_MuJoCoSimTimePauseVariableDtCheckpointAndMultiEnvIsolation) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    AttachmentPadOverloadLimits limits;
    limits.max_normal_tension_n = 12.0; // 2.0 kg => ~19.62 N > 12.0 N on every step.
    limits.max_tangential_shear_n = 40.0;
    limits.max_peel_moment_nm = 4.0;
    limits.max_twist_moment_nm = 4.0;
    limits.overload_break_time_s = 0.050;

    auto make_heavy_scene = [&]() {
        PhysicsSceneSnapshot snap;
        snap.scene_name = "s32d_sim_time_overload";
        auto pad = MakePadSnapshot("gantry", "tool_link", "pad", Vector3::Zero(), limits);
        snap.robots.push_back(MakeFixedGantry("gantry", Vector3(0.0, 0.0, 1.0), {pad}));
        snap.robots.push_back(MakeDynamicBox("payload", Vector3(0.0, 0.0, 0.935), Vector3(0.20, 0.20, 0.12), 2.0));
        return snap;
    };

    const AttachmentPadRef pad_ref{"gantry", "pad"};

    // (a) Pause immunity (wall-clock wait without physics stepping) + variable timestep equivalence.
    {
        auto world_fixed = BuildWorld(make_heavy_scene(), 0.002);
        auto world_var = BuildWorld(make_heavy_scene(), 0.002);
        ASSERT_TRUE(world_fixed.IsValid() && world_var.IsValid());

        ASSERT_TRUE(world_fixed->AttachAttachmentPad(pad_ref).IsValid());
        ASSERT_TRUE(world_var->AttachAttachmentPad(pad_ref).IsValid());

        // Fixed dt = 0.002 s: step 20 ticks (0.040 s), then pause 65 ms of real wall-clock time!
        for (int i = 0; i < 20; ++i) ASSERT_TRUE(world_fixed->Step(0.002).completed);
        const double elapsed_before_pause =
                world_fixed->GetAttachmentPadState(pad_ref)->overload.overload_elapsed_s;
        EXPECT_TRUE(world_fixed->GetAttachmentPadState(pad_ref)->attached);
        EXPECT_NEAR(elapsed_before_pause, 0.040, 1e-6);

        std::this_thread::sleep_for(std::chrono::milliseconds(65));
        // Wall-clock time exceeded 0.050 s while paused -> simulation timer MUST NOT move!
        EXPECT_TRUE(world_fixed->GetAttachmentPadState(pad_ref)->attached);
        EXPECT_DOUBLE_EQ(world_fixed->GetAttachmentPadState(pad_ref)->overload.overload_elapsed_s,
                         elapsed_before_pause);

        // Resume: 4 ticks -> 0.048 s (still attached), 5th tick -> 0.050 s (breaks!).
        for (int i = 0; i < 4; ++i) ASSERT_TRUE(world_fixed->Step(0.002).completed);
        EXPECT_TRUE(world_fixed->GetAttachmentPadState(pad_ref)->attached);
        ASSERT_TRUE(world_fixed->Step(0.002).completed);
        EXPECT_FALSE(world_fixed->GetAttachmentPadState(pad_ref)->attached);
        EXPECT_EQ(world_fixed->GetAttachmentPadState(pad_ref)->overload.status,
                  AttachmentPadLoadStatus::BrokenOverload);

        // Variable dt: 0.005 x 8 (= 0.040 s), + 0.004 (= 0.044 s), + 0.006 (= 0.050 s -> breaks!).
        for (int i = 0; i < 8; ++i) ASSERT_TRUE(world_var->Step(0.005).completed);
        EXPECT_TRUE(world_var->GetAttachmentPadState(pad_ref)->attached);
        EXPECT_NEAR(world_var->GetAttachmentPadState(pad_ref)->overload.overload_elapsed_s, 0.040, 1e-6);

        ASSERT_TRUE(world_var->Step(0.004).completed);
        EXPECT_TRUE(world_var->GetAttachmentPadState(pad_ref)->attached);
        EXPECT_NEAR(world_var->GetAttachmentPadState(pad_ref)->overload.overload_elapsed_s, 0.044, 1e-6);

        ASSERT_TRUE(world_var->Step(0.006).completed);
        EXPECT_FALSE(world_var->GetAttachmentPadState(pad_ref)->attached);
        EXPECT_EQ(world_var->GetAttachmentPadState(pad_ref)->overload.status,
                  AttachmentPadLoadStatus::BrokenOverload);
        EXPECT_NEAR(world_var->GetAttachmentPadState(pad_ref)->overload.overload_elapsed_s, 0.050, 1e-6);
    }

    // (b) Multi-env isolation + mid-batch overload break + masked Checkpoint restore.
    {
        auto world = BuildWorld(make_heavy_scene(), 0.002);
        ASSERT_TRUE(world.IsValid());
        ASSERT_TRUE(world->ConfigureEnvironmentBatch(3));

        // Attach Env 0 and Env 1 at t=0; leave Env 2 unattached initially so it lags behind.
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0).IsValid());
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 1).IsValid());

        // Step 15 ticks (0.030 s): Env 0 & Env 1 reach 0.030 s OverloadedPendingBreak.
        ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 15, 3));
        EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 0)->overload.status,
                  AttachmentPadLoadStatus::OverloadedPendingBreak);
        EXPECT_NEAR(world->GetAttachmentPadState(pad_ref, 0)->overload.overload_elapsed_s, 0.030, 1e-6);
        EXPECT_NEAR(world->GetAttachmentPadState(pad_ref, 1)->overload.overload_elapsed_s, 0.030, 1e-6);

        // Reset Env 2 payload back to pad face and attach Env 2 at t=0.030 s (0.0 s elapsed).
        ASSERT_TRUE(world->ResetEnvironment(2));
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 2).IsValid());

        const auto ckpt = world->CaptureCheckpoint();
        ASSERT_TRUE(ckpt.IsValid());

        // Advance ALL 3 envs by 20 ticks (+0.040 s) in one multi-threaded batch call:
        // Env 0 & 1 break mid-batch at tick 10 (0.050 s) and fall for ticks 11..20!
        // Env 2 reaches only 0.040 s < 0.050 s and stays attached!
        ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 20, 3));
        EXPECT_FALSE(world->GetAttachmentPadState(pad_ref, 0)->attached);
        EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 0)->overload.status,
                  AttachmentPadLoadStatus::BrokenOverload);
        EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 0)->overload.overload_break_count, 1u);

        EXPECT_FALSE(world->GetAttachmentPadState(pad_ref, 1)->attached);
        EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 1)->overload.status,
                  AttachmentPadLoadStatus::BrokenOverload);

        EXPECT_TRUE(world->GetAttachmentPadState(pad_ref, 2)->attached);
        EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 2)->overload.status,
                  AttachmentPadLoadStatus::OverloadedPendingBreak);
        EXPECT_NEAR(world->GetAttachmentPadState(pad_ref, 2)->overload.overload_elapsed_s, 0.040, 1e-6);

        // Masked restore ONLY Env 1 -> Env 0 stays BrokenOverload, Env 2 stays at 0.040 s,
        // Env 1 resumes cleanly from 0.030 s OverloadedPendingBreak and breaks after 10 more ticks!
        ASSERT_TRUE(world->RestoreCheckpoint(ckpt, {1}));
        EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 0)->overload.status,
                  AttachmentPadLoadStatus::BrokenOverload);
        EXPECT_TRUE(world->GetAttachmentPadState(pad_ref, 2)->attached);
        EXPECT_NEAR(world->GetAttachmentPadState(pad_ref, 2)->overload.overload_elapsed_s, 0.040, 1e-6);

        const auto* env1_restored = world->GetAttachmentPadState(pad_ref, 1);
        ASSERT_NE(env1_restored, nullptr);
        EXPECT_TRUE(env1_restored->attached);
        EXPECT_EQ(env1_restored->overload.status, AttachmentPadLoadStatus::OverloadedPendingBreak);
        EXPECT_NEAR(env1_restored->overload.overload_elapsed_s, 0.030, 1e-6);
        EXPECT_EQ(env1_restored->overload.overload_break_count, 0u);

        for (int i = 0; i < 9; ++i) ASSERT_TRUE(world->StepEnvironment(1, 0.002));
        EXPECT_TRUE(world->GetAttachmentPadState(pad_ref, 1)->attached);
        ASSERT_TRUE(world->StepEnvironment(1, 0.002));
        EXPECT_FALSE(world->GetAttachmentPadState(pad_ref, 1)->attached);
        EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 1)->overload.status,
                  AttachmentPadLoadStatus::BrokenOverload);
        EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 1)->overload.overload_break_count, 1u);
    }
}

TEST(TestAttachmentPadOverload, S32d_MuJoCoInvalidObservationFailClosedBlocksAttachPreservesPayload) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double dt = 0.002;
    AttachmentPadOverloadLimits limits;
    limits.max_normal_tension_n = 12.0; // 2.0 kg => ~19.62 N > 12.0 N if observation were valid!
    limits.max_tangential_shear_n = 40.0;
    limits.max_peel_moment_nm = 4.0;
    limits.max_twist_moment_nm = 4.0;
    limits.overload_break_time_s = 0.040;

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32d_invalid_obs";
    auto pad = MakePadSnapshot("gantry", "tool_link", "pad", Vector3::Zero(), limits);
    snap.robots.push_back(MakeFixedGantry("gantry", Vector3(0.0, 0.0, 1.0), {pad}));
    snap.robots.push_back(MakeDynamicBox("payload", Vector3(0.0, 0.0, 0.935), Vector3(0.20, 0.20, 0.12), 2.0));

    auto world = BuildWorld(snap, dt);
    ASSERT_TRUE(world.IsValid());
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(2));

    const AttachmentPadRef pad_ref{"gantry", "pad"};
    std::string err;

    // 1. Faulted unattached pad in Env 0 MUST block new engagement with InvalidObservation,
    //    while Env 1 remains unaffected and attaches cleanly!
    ASSERT_TRUE(world->SetAttachmentPadObservationFault(
            pad_ref, true, AttachmentWrenchInvalidReason::NonFiniteForce, 0, &err))
            << err;
    {
        const auto* ps0 = world->GetAttachmentPadState(pad_ref, 0);
        ASSERT_NE(ps0, nullptr);
        EXPECT_FALSE(ps0->attached);
        EXPECT_EQ(ps0->overload.status, AttachmentPadLoadStatus::InvalidObservation);
        EXPECT_TRUE(ps0->overload.observation_fault_active);
        EXPECT_EQ(ps0->wrench.wrench_validity, AttachmentWrenchValidity::Invalid);

        AttachmentPadEngagementResult q0 = world->QueryAttachmentPadEngagement(pad_ref, {}, 0);
        EXPECT_FALSE(q0.eligible);
        EXPECT_EQ(q0.reject_reason, AttachmentPadRejectReason::InvalidObservation);

        AttachmentPadEngagementResult attach_eng;
        EXPECT_FALSE(world->AttachAttachmentPad(pad_ref, {}, 0, &attach_eng, &err).IsValid());
        EXPECT_EQ(attach_eng.reject_reason, AttachmentPadRejectReason::InvalidObservation);

        // Env 1 is isolated and attaches cleanly.
        EXPECT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 1, nullptr, &err).IsValid()) << err;
    }

    // 2. Clear fault in Env 0 -> new attachment succeeds; accumulate 0.020 s overload -> inject fault:
    //    MUST preserve existing constraint and NEVER auto-release even after 10x break_time!
    ASSERT_TRUE(world->SetAttachmentPadObservationFault(
            pad_ref, false, AttachmentWrenchInvalidReason::None, 0, &err))
            << err;
    EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 0)->overload.status,
              AttachmentPadLoadStatus::Unattached);
    ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;

    for (int i = 0; i < 10; ++i) ASSERT_TRUE(world->StepEnvironment(0, dt)); // 0.020 s
    EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 0)->overload.status,
              AttachmentPadLoadStatus::OverloadedPendingBreak);
    EXPECT_NEAR(world->GetAttachmentPadState(pad_ref, 0)->overload.overload_elapsed_s, 0.020, 1e-6);

    ASSERT_TRUE(world->SetAttachmentPadObservationFault(
            pad_ref, true, AttachmentWrenchInvalidReason::MissingEqualityRows, 0, &err))
            << err;

    // Step 200 ticks (0.400 s = 10x overload_break_time_s) while faulted!
    for (int i = 0; i < 200; ++i) ASSERT_TRUE(world->StepEnvironment(0, dt));

    const auto* faulted = world->GetAttachmentPadState(pad_ref, 0);
    ASSERT_NE(faulted, nullptr);
    EXPECT_TRUE(faulted->attached);
    EXPECT_TRUE(faulted->active_handle.IsValid());
    EXPECT_EQ(faulted->overload.status, AttachmentPadLoadStatus::InvalidObservation);
    EXPECT_DOUBLE_EQ(faulted->overload.overload_elapsed_s, 0.0);
    EXPECT_EQ(faulted->overload.overload_break_count, 0u);
    EXPECT_EQ(faulted->wrench.wrench_validity, AttachmentWrenchValidity::Invalid);
    EXPECT_EQ(faulted->wrench.invalid_reason, AttachmentWrenchInvalidReason::MissingEqualityRows);
    EXPECT_FALSE(faulted->wrench.linear_forces_observable);
    EXPECT_FALSE(faulted->wrench.rotational_moments_observable);
    EXPECT_DOUBLE_EQ(faulted->wrench.normal_tension_n, 0.0);

    const AttachmentPadWrench qw = world->QueryAttachmentPadWrench(pad_ref, Vector3d(0.1, 0.0, 1.0), 0);
    EXPECT_EQ(qw.wrench_validity, AttachmentWrenchValidity::Invalid);
    EXPECT_FALSE(qw.linear_forces_observable);

    // Suspended payload stayed safely held (did NOT fall!).
    const auto* payload0 = FindLink(*world->GetEnvironmentState(0), "payload", "payload");
    ASSERT_NE(payload0, nullptr);
    EXPECT_NEAR(payload0->global_transform.translation().z(), 0.935, 0.015);

    // Checkpoint capture & restore preserves faulted attached state!
    const auto ckpt = world->CaptureCheckpoint();
    ASSERT_TRUE(ckpt.IsValid());
    ASSERT_TRUE(world->SetAttachmentPadObservationFault(
            pad_ref, false, AttachmentWrenchInvalidReason::None, 0, &err))
            << err;
    for (int i = 0; i < 25; ++i) ASSERT_TRUE(world->StepEnvironment(0, dt)); // Breaks once valid!
    EXPECT_FALSE(world->GetAttachmentPadState(pad_ref, 0)->attached);
    EXPECT_EQ(world->GetAttachmentPadState(pad_ref, 0)->overload.status,
              AttachmentPadLoadStatus::BrokenOverload);

    ASSERT_TRUE(world->RestoreCheckpoint(ckpt, {0}));
    const auto* restored_fault = world->GetAttachmentPadState(pad_ref, 0);
    ASSERT_NE(restored_fault, nullptr);
    EXPECT_TRUE(restored_fault->attached);
    EXPECT_EQ(restored_fault->overload.status, AttachmentPadLoadStatus::InvalidObservation);
    EXPECT_TRUE(restored_fault->overload.observation_fault_active);
    EXPECT_EQ(restored_fault->overload.overload_break_count, 0u);
}

TEST(TestAttachmentPadOverload, S32d_MuJoCoConnectPadIgnoresUnobservableMomentsButEnforcesLinearTension) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double dt = 0.002;
    AttachmentPadOverloadLimits limits;
    limits.max_normal_tension_n = 30.0;
    limits.max_tangential_shear_n = 30.0;
    limits.max_peel_moment_nm = 0.05;  // Intentionally tiny: must NOT break Connect!
    limits.max_twist_moment_nm = 0.05; // Intentionally tiny: must NOT break Connect!
    limits.overload_break_time_s = 0.040;

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32d_connect_limits";
    auto pad = MakePadSnapshot(
            "gantry", "tool_link", "conn_pad", Vector3::Zero(), limits, DynamicAttachmentType::Connect);
    snap.robots.push_back(MakeFixedGantry("gantry", Vector3(0.0, 0.0, 1.0), {pad}));
    snap.robots.push_back(MakeDynamicBox(
            "payload", Vector3(0.0, 0.0, 0.935), Vector3(0.20, 0.20, 0.12), 1.5, Vector3(0.10, 0.0, 0.0)));

    auto world = BuildWorld(snap, dt);
    ASSERT_TRUE(world.IsValid());

    const AttachmentPadRef pad_ref{"gantry", "conn_pad"};
    std::string err;
    ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;

    // 100 ticks (0.200 s = 5x break_time): Connect stays attached because moments are unobservable
    // and linear tension (~14.7 N) < 30.0 N!
    for (int i = 0; i < 100; ++i) ASSERT_TRUE(world->Step(dt).completed);
    const auto* st = world->GetAttachmentPadState(pad_ref);
    ASSERT_NE(st, nullptr);
    EXPECT_TRUE(st->attached);
    EXPECT_FALSE(st->wrench.rotational_moments_observable);
    EXPECT_EQ(st->overload.status, AttachmentPadLoadStatus::Normal);
    EXPECT_FALSE(st->overload.peel_moment_exceeded);
    EXPECT_FALSE(st->overload.twist_moment_exceeded);
    EXPECT_EQ(st->overload.overload_break_count, 0u);

    // Apply downward linear tension exceeding 30.0 N -> Connect breaks cleanly on linear overload!
    const auto* link = FindLink(world->GetSceneState(), "payload", "payload");
    ASSERT_NE(link, nullptr);
    ASSERT_TRUE(world->SetLinkExternalForce(
            "payload", "payload", link->global_transform.translation(), Vector3(0.0, 0.0, -30.0)));
    for (int i = 0; i < 40; ++i) ASSERT_TRUE(world->Step(dt).completed);
    const auto* broken = world->GetAttachmentPadState(pad_ref);
    ASSERT_NE(broken, nullptr);
    EXPECT_FALSE(broken->attached);
    EXPECT_EQ(broken->overload.status, AttachmentPadLoadStatus::BrokenOverload);
    EXPECT_TRUE(broken->overload.normal_tension_exceeded);
    EXPECT_FALSE(broken->overload.peel_moment_exceeded);
    EXPECT_FALSE(broken->overload.twist_moment_exceeded);
    EXPECT_FALSE(broken->overload.total_torque_exceeded);
    EXPECT_EQ(broken->overload.overload_break_count, 1u);
}

TEST(TestAttachmentPadOverload, S45h_TotalForceAndTorqueSixFlagSharedTimerAndCompressionSemantics) {
    AttachmentPadOverloadLimits limits;
    limits.max_normal_tension_n = 80.0;
    limits.max_tangential_shear_n = 80.0;
    limits.max_total_force_n = 0.0; // Default disabled
    limits.max_peel_moment_nm = 4.0;
    limits.max_twist_moment_nm = 4.0;
    limits.max_total_torque_nm = 0.0; // Default disabled
    limits.overload_break_time_s = 0.050;

    const auto make_decomposed_weld = [](const Vector3d& f_world, const Vector3d& tau_world) {
        return DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.002,
                Vector3d::Zero(),
                Eigen::Matrix3d::Identity(),
                Vector3d(0.0, 0.0, -1.0),
                Vector3d::Zero(),
                f_world,
                tau_world);
    };

    // 1. Default disabled (0.0) preserves backward-compatible 4-component behavior:
    //    peel = 3.2 N*m < 4.0, twist = 3.2 N*m < 4.0, total_torque = 4.525 N*m,
    //    plus pure compression F*n = -90 N (normal_tension = 0, total_force = 90 N) -> Normal!
    {
        const auto w = make_decomposed_weld(Vector3d(0.0, 0.0, 90.0), Vector3d(3.2, 0.0, 3.2));
        EXPECT_NEAR(w.normal_force_signed_n, -90.0, 1e-12);
        EXPECT_DOUBLE_EQ(w.normal_tension_n, 0.0);
        EXPECT_DOUBLE_EQ(w.tangential_shear_n, 0.0);
        EXPECT_NEAR(w.total_force_n, 90.0, 1e-12);
        EXPECT_NEAR(w.peel_moment_nm, 3.2, 1e-12);
        EXPECT_NEAR(w.twist_moment_nm, 3.2, 1e-12);
        EXPECT_NEAR(w.total_torque_nm, std::hypot(3.2, 3.2), 1e-12);

        AttachmentPadOverloadState st;
        for (int tick = 1; tick <= 40; ++tick) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w, limits, 0.002, tick * 0.002, st));
            EXPECT_EQ(st.status, AttachmentPadLoadStatus::Normal);
            EXPECT_FALSE(st.normal_tension_exceeded);
            EXPECT_FALSE(st.tangential_shear_exceeded);
            EXPECT_FALSE(st.total_force_exceeded);
            EXPECT_FALSE(st.peel_moment_exceeded);
            EXPECT_FALSE(st.twist_moment_exceeded);
            EXPECT_FALSE(st.total_torque_exceeded);
            EXPECT_DOUBLE_EQ(st.overload_elapsed_s, 0.0);
        }
    }

    // Enable both combined limits (6-flag semantics).
    limits.max_total_force_n = 80.0;
    limits.max_total_torque_nm = 4.0;

    // 2. Combined torque only (peel=3.2, twist=3.2 -> total_torque=4.525 > 4.0):
    //    only total_torque_exceeded is true; breaks at exactly tick 25 (0.050 s).
    {
        const auto w = make_decomposed_weld(Vector3d::Zero(), Vector3d(3.2, 0.0, 3.2));
        AttachmentPadOverloadState st;
        for (int tick = 1; tick <= 24; ++tick) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w, limits, 0.002, tick * 0.002, st));
            EXPECT_EQ(st.status, AttachmentPadLoadStatus::OverloadedPendingBreak);
            EXPECT_FALSE(st.peel_moment_exceeded);
            EXPECT_FALSE(st.twist_moment_exceeded);
            EXPECT_TRUE(st.total_torque_exceeded);
            EXPECT_FALSE(st.total_force_exceeded);
        }
        EXPECT_TRUE(EvaluateAttachmentPadOverloadStep(true, w, limits, 0.002, 25 * 0.002, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::BrokenOverload);
        EXPECT_TRUE(st.total_torque_exceeded);
        EXPECT_FALSE(st.peel_moment_exceeded);
        EXPECT_FALSE(st.twist_moment_exceeded);
        EXPECT_EQ(st.overload_break_count, 1u);
    }

    // 3. Combined tension + shear AND pure compression both trigger total_force_exceeded!
    {
        const auto w_tens_shear = make_decomposed_weld(Vector3d(60.0, 0.0, -60.0), Vector3d::Zero());
        EXPECT_NEAR(w_tens_shear.normal_tension_n, 60.0, 1e-12);
        EXPECT_NEAR(w_tens_shear.tangential_shear_n, 60.0, 1e-12);
        EXPECT_NEAR(w_tens_shear.total_force_n, std::hypot(60.0, 60.0), 1e-12);

        AttachmentPadOverloadState st1;
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w_tens_shear, limits, 0.002, 0.002, st1));
        EXPECT_FALSE(st1.normal_tension_exceeded);
        EXPECT_FALSE(st1.tangential_shear_exceeded);
        EXPECT_TRUE(st1.total_force_exceeded);

        // Pure compression (F*n = -90 N): normal_tension_n == 0, total_force_n == 90 N > 80 N.
        const auto w_comp = make_decomposed_weld(Vector3d(0.0, 0.0, 90.0), Vector3d::Zero());
        AttachmentPadOverloadState st2;
        for (int tick = 1; tick <= 24; ++tick) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w_comp, limits, 0.002, tick * 0.002, st2));
            EXPECT_FALSE(st2.normal_tension_exceeded);
            EXPECT_FALSE(st2.tangential_shear_exceeded);
            EXPECT_TRUE(st2.total_force_exceeded);
        }
        EXPECT_TRUE(EvaluateAttachmentPadOverloadStep(true, w_comp, limits, 0.002, 25 * 0.002, st2));
        EXPECT_EQ(st2.status, AttachmentPadLoadStatus::BrokenOverload);
        EXPECT_TRUE(st2.total_force_exceeded);
        EXPECT_FALSE(st2.normal_tension_exceeded);
    }

    // 4. Alternating across all 6 distinct exceeded flags shares ONE continuous overload timer!
    {
        // Use separate component limits slightly below total limits where needed so we can trigger
        // each of the 6 flags individually on consecutive slices.
        AttachmentPadOverloadLimits alt_limits = limits;
        alt_limits.max_normal_tension_n = 70.0;
        alt_limits.max_tangential_shear_n = 70.0;
        alt_limits.max_total_force_n = 80.0;
        alt_limits.max_peel_moment_nm = 3.5;
        alt_limits.max_twist_moment_nm = 3.5;
        alt_limits.max_total_torque_nm = 4.0;

        const auto w_pull_only = make_decomposed_weld(Vector3d(0.0, 0.0, -75.0), Vector3d::Zero());
        const auto w_shear_only = make_decomposed_weld(Vector3d(75.0, 0.0, 0.0), Vector3d::Zero());
        const auto w_totf_only = make_decomposed_weld(Vector3d(0.0, 0.0, 85.0), Vector3d::Zero());
        const auto w_peel_only = make_decomposed_weld(Vector3d::Zero(), Vector3d(3.8, 0.0, 0.0));
        const auto w_twist_only = make_decomposed_weld(Vector3d::Zero(), Vector3d(0.0, 0.0, 3.8));
        const auto w_tott_only = make_decomposed_weld(Vector3d::Zero(), Vector3d(3.0, 0.0, 3.0)); // 4.24 > 4.0

        AttachmentPadOverloadState st;
        for (int tick = 1; tick <= 25; ++tick) {
            const AttachmentPadWrench* w = nullptr;
            if (tick <= 4) w = &w_pull_only;
            else if (tick <= 8) w = &w_shear_only;
            else if (tick <= 12) w = &w_totf_only;
            else if (tick <= 16) w = &w_peel_only;
            else if (tick <= 20) w = &w_twist_only;
            else w = &w_tott_only;

            const bool broke = EvaluateAttachmentPadOverloadStep(true, *w, alt_limits, 0.002, tick * 0.002, st);
            if (tick < 25) {
                EXPECT_FALSE(broke) << "tick=" << tick;
                EXPECT_EQ(st.status, AttachmentPadLoadStatus::OverloadedPendingBreak);
                EXPECT_NEAR(st.overload_elapsed_s, tick * 0.002, 1e-12);
            } else {
                EXPECT_TRUE(broke);
                EXPECT_EQ(st.status, AttachmentPadLoadStatus::BrokenOverload);
                EXPECT_NEAR(st.overload_elapsed_s, 0.050, 1e-12);
                EXPECT_TRUE(st.total_torque_exceeded);
                EXPECT_FALSE(st.peel_moment_exceeded);
                EXPECT_FALSE(st.twist_moment_exceeded);
                EXPECT_FALSE(st.total_force_exceeded);
                EXPECT_FALSE(st.normal_tension_exceeded);
                EXPECT_FALSE(st.tangential_shear_exceeded);
            }
        }
    }

    // 5. Single normal tick at exact threshold boundary (==) resets the shared timer completely!
    {
        const auto w_over_t = make_decomposed_weld(Vector3d::Zero(), Vector3d(3.2, 0.0, 3.2));
        const auto w_exact_boundary = make_decomposed_weld(Vector3d(0.0, 0.0, 80.0), Vector3d(4.0, 0.0, 0.0));
        const auto w_over_f = make_decomposed_weld(Vector3d(0.0, 0.0, 85.0), Vector3d::Zero());

        AttachmentPadOverloadState st;
        for (int tick = 1; tick <= 24; ++tick) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w_over_t, limits, 0.002, tick * 0.002, st));
        }
        EXPECT_NEAR(st.overload_elapsed_s, 0.048, 1e-12);

        // Single tick at exact == boundary must NOT exceed (strict >) and must reset timer to 0!
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w_exact_boundary, limits, 0.002, 0.050, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::Normal);
        EXPECT_DOUBLE_EQ(st.overload_elapsed_s, 0.0);
        EXPECT_FALSE(st.total_force_exceeded);
        EXPECT_FALSE(st.total_torque_exceeded);

        // Next 24 ticks of total_force overload stay attached; 25th tick breaks.
        for (int tick = 1; tick <= 24; ++tick) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w_over_f, limits, 0.002, 0.050 + tick * 0.002, st));
        }
        EXPECT_TRUE(EvaluateAttachmentPadOverloadStep(true, w_over_f, limits, 0.002, 0.100, st));
        EXPECT_EQ(st.status, AttachmentPadLoadStatus::BrokenOverload);
    }

    // 6. Connect constraint ignores max_total_torque_nm while still enforcing max_total_force_n,
    //    and negative/NaN total limits or negative/NaN total magnitudes fail closed.
    {
        const auto w_conn = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Connect,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.002,
                Vector3d::Zero(),
                Eigen::Matrix3d::Identity(),
                Vector3d(0.0, 0.0, -1.0),
                Vector3d::Zero(),
                Vector3d(0.0, 0.0, 50.0),
                Vector3d(100.0, 100.0, 100.0));
        EXPECT_FALSE(w_conn.rotational_moments_observable);
        EXPECT_DOUBLE_EQ(w_conn.total_torque_nm, 0.0);
        EXPECT_NEAR(w_conn.total_force_n, 50.0, 1e-12);

        AttachmentPadOverloadState st_conn;
        AttachmentPadOverloadLimits conn_limits = limits;
        conn_limits.max_total_torque_nm = 0.01;
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w_conn, conn_limits, 0.100, 0.100, st_conn));
        EXPECT_EQ(st_conn.status, AttachmentPadLoadStatus::Normal);
        EXPECT_FALSE(st_conn.total_torque_exceeded);

        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        AttachmentPadOverloadLimits bad_f = limits;
        bad_f.max_total_force_n = -1.0;
        AttachmentPadOverloadState st_bad;
        st_bad.overload_elapsed_s = 0.048;
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w_conn, bad_f, 0.010, 0.2, st_bad));
        EXPECT_EQ(st_bad.status, AttachmentPadLoadStatus::InvalidObservation);
        EXPECT_DOUBLE_EQ(st_bad.overload_elapsed_s, 0.0);

        AttachmentPadOverloadLimits bad_t = limits;
        bad_t.max_total_torque_nm = kNaN;
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w_conn, bad_t, 0.010, 0.3, st_bad));
        EXPECT_EQ(st_bad.status, AttachmentPadLoadStatus::InvalidObservation);

        auto bad_w = make_decomposed_weld(Vector3d::Zero(), Vector3d(3.2, 0.0, 3.2));
        bad_w.total_torque_nm = -0.5;
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, bad_w, limits, 0.100, 0.4, st_bad));
        EXPECT_EQ(st_bad.status, AttachmentPadLoadStatus::InvalidObservation);
        EXPECT_EQ(st_bad.overload_break_count, 0u);
    }
}

TEST(TestAttachmentPadOverload, S45h_MuJoCoCombinedTorqueAndCompressionTotalLoadOverload) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    constexpr double dt = 0.002;
    const AttachmentPadRef pad_ref{"gantry", "pad"};

    // (a) Combined Peel + Twist below individual 4.0 N*m limits, total_torque > 4.0 N*m.
    //     1.5 kg box with com_offset_x = 0.215 m -> gravity peel ~ 3.16 N*m < 4.0 N*m;
    //     plus horizontal external force F = (0, 8.0, 0) N applied at (0.4, 0, 0.935) ->
    //     twist ~ 3.20 N*m < 4.0 N*m, total peel ~ 3.21 N*m < 4.0 N*m,
    //     total_torque ~ sqrt(3.21^2 + 3.20^2) ~ 4.53 N*m > 4.0 N*m (total_force ~ 16.8 N << 80 N)!
    auto build_combined_torque_world = [&](double max_total_torque_nm) {
        AttachmentPadOverloadLimits limits;
        limits.max_normal_tension_n = 80.0;
        limits.max_tangential_shear_n = 80.0;
        limits.max_total_force_n = 80.0;
        limits.max_peel_moment_nm = 4.0;
        limits.max_twist_moment_nm = 4.0;
        limits.max_total_torque_nm = max_total_torque_nm;
        limits.overload_break_time_s = 0.050;

        PhysicsSceneSnapshot snap;
        snap.scene_name = "s45h_combined_torque";
        auto pad = MakePadSnapshot("gantry", "tool_link", "pad", Vector3::Zero(), limits);
        snap.robots.push_back(MakeFixedGantry("gantry", Vector3(0.0, 0.0, 1.0), {pad}));
        snap.robots.push_back(MakeDynamicBox(
                "payload",
                Vector3(0.0, 0.0, 0.935),
                Vector3(0.20, 0.20, 0.12),
                1.5,
                Vector3(static_cast<RealType>(0.215), 0.0, 0.0)));
        return BuildWorld(snap, dt);
    };

    // Control: max_total_torque_nm == 0.0 (disabled) -> stays attached under combined peel+twist!
    {
        auto world = build_combined_torque_world(0.0);
        ASSERT_TRUE(world.IsValid());
        std::string err;
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;
        for (int i = 0; i < 40; ++i) ASSERT_TRUE(world->Step(dt).completed); // settle
        ASSERT_TRUE(world->SetLinkExternalForce(
                "payload", "payload", Vector3(0.4, 0.0, 0.935), Vector3(0.0, 8.0, 0.0)));
        for (int i = 0; i < 120; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* ps = world->GetAttachmentPadState(pad_ref);
        ASSERT_NE(ps, nullptr);
        EXPECT_TRUE(ps->attached);
        EXPECT_EQ(ps->overload.status, AttachmentPadLoadStatus::Normal);
        EXPECT_FALSE(ps->overload.peel_moment_exceeded);
        EXPECT_FALSE(ps->overload.twist_moment_exceeded);
        EXPECT_FALSE(ps->overload.total_torque_exceeded);
        EXPECT_LT(ps->wrench.peel_moment_nm, 4.0);
        EXPECT_LT(ps->wrench.twist_moment_nm, 4.0);
        EXPECT_GT(ps->wrench.total_torque_nm, 4.3);
        EXPECT_NEAR(ps->wrench.total_torque_nm,
                    std::hypot(ps->wrench.peel_moment_nm, ps->wrench.twist_moment_nm),
                    1e-9);
    }

    // Experiment: max_total_torque_nm == 4.0 (enabled) -> breaks on total_torque_exceeded alone!
    {
        auto world = build_combined_torque_world(4.0);
        ASSERT_TRUE(world.IsValid());
        std::string err;
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;
        for (int i = 0; i < 40; ++i) ASSERT_TRUE(world->Step(dt).completed); // settle under peel only (~3.16 < 4.0)
        EXPECT_EQ(world->GetAttachmentPadState(pad_ref)->overload.status, AttachmentPadLoadStatus::Normal);

        ASSERT_TRUE(world->SetLinkExternalForce(
                "payload", "payload", Vector3(0.4, 0.0, 0.935), Vector3(0.0, 8.0, 0.0)));
        bool saw_total_torque_pending = false;
        int break_tick = -1;
        for (int tick = 1; tick <= 80; ++tick) {
            ASSERT_TRUE(world->Step(dt).completed);
            const auto* ps = world->GetAttachmentPadState(pad_ref);
            ASSERT_NE(ps, nullptr);
            if (ps->overload.status == AttachmentPadLoadStatus::OverloadedPendingBreak &&
                ps->overload.total_torque_exceeded &&
                !ps->overload.peel_moment_exceeded &&
                !ps->overload.twist_moment_exceeded) {
                saw_total_torque_pending = true;
            }
            if (ps->overload.status == AttachmentPadLoadStatus::BrokenOverload) {
                break_tick = tick;
                EXPECT_FALSE(ps->attached);
                EXPECT_TRUE(ps->overload.total_torque_exceeded);
                EXPECT_FALSE(ps->overload.peel_moment_exceeded);
                EXPECT_FALSE(ps->overload.twist_moment_exceeded);
                EXPECT_EQ(ps->overload.overload_break_count, 1u);
                break;
            }
        }
        EXPECT_TRUE(saw_total_torque_pending);
        EXPECT_GE(break_tick, 25);
        EXPECT_LE(break_tick, 40);
    }

    // (b) Pure compression pushed into pad (normal_force_signed_n < -20 N, normal_tension_n == 0):
    //     disabled (0.0) stays Normal; enabled (20.0 N) breaks via total_force_exceeded!
    auto build_compression_world = [&](double max_total_force_n) {
        AttachmentPadOverloadLimits limits;
        limits.max_normal_tension_n = 80.0;
        limits.max_tangential_shear_n = 80.0;
        limits.max_total_force_n = max_total_force_n;
        limits.max_peel_moment_nm = 4.0;
        limits.max_twist_moment_nm = 4.0;
        limits.max_total_torque_nm = 4.0;
        limits.overload_break_time_s = 0.050;

        PhysicsSceneSnapshot snap;
        snap.scene_name = "s45h_compression_total_force";
        auto pad = MakePadSnapshot("gantry", "tool_link", "pad", Vector3::Zero(), limits);
        snap.robots.push_back(MakeFixedGantry("gantry", Vector3(0.0, 0.0, 1.0), {pad}));
        snap.robots.push_back(MakeDynamicBox(
                "payload", Vector3(0.0, 0.0, 0.935), Vector3(0.20, 0.20, 0.12), 1.0));
        return BuildWorld(snap, dt);
    };

    for (bool enable_total_force : {false, true}) {
        auto world = build_compression_world(enable_total_force ? 20.0 : 0.0);
        ASSERT_TRUE(world.IsValid());
        std::string err;
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, 0, nullptr, &err).IsValid()) << err;
        for (int i = 0; i < 40; ++i) ASSERT_TRUE(world->Step(dt).completed);

        const auto* link = FindLink(world->GetSceneState(), "payload", "payload");
        ASSERT_NE(link, nullptr);
        ASSERT_TRUE(world->SetLinkExternalForce(
                "payload", "payload", link->global_transform.translation(), Vector3(0.0, 0.0, 35.0)));

        bool broke = false;
        for (int tick = 1; tick <= 80; ++tick) {
            ASSERT_TRUE(world->Step(dt).completed);
            const auto* ps = world->GetAttachmentPadState(pad_ref);
            ASSERT_NE(ps, nullptr);
            if (ps->overload.status == AttachmentPadLoadStatus::BrokenOverload) {
                broke = true;
                EXPECT_TRUE(ps->overload.total_force_exceeded);
                EXPECT_FALSE(ps->overload.normal_tension_exceeded);
                EXPECT_FALSE(ps->overload.tangential_shear_exceeded);
                break;
            }
        }
        if (enable_total_force) {
            EXPECT_TRUE(broke);
        } else {
            EXPECT_FALSE(broke);
            const auto* ps = world->GetAttachmentPadState(pad_ref);
            ASSERT_NE(ps, nullptr);
            EXPECT_TRUE(ps->attached);
            EXPECT_LT(ps->wrench.normal_force_signed_n, -20.0);
            EXPECT_DOUBLE_EQ(ps->wrench.normal_tension_n, 0.0);
            EXPECT_GT(ps->wrench.total_force_n, 20.0);
            EXPECT_EQ(ps->overload.status, AttachmentPadLoadStatus::Normal);
            EXPECT_FALSE(ps->overload.total_force_exceeded);
        }
    }
}

TEST(TestAttachmentPadOverload, S45h_LegacyAggregateInitCompatibilityAndTimerTolerance) {
    // 1. Legacy 5-argument positional aggregate init of AttachmentPadOverloadLimits MUST keep
    //    every legacy parameter in its exact slot and default optional total limits to 0.0 (disabled).
    {
        const AttachmentPadOverloadLimits legacy_limits{80.0, 40.0, 4.0, 4.0, 0.05};
        EXPECT_DOUBLE_EQ(legacy_limits.max_normal_tension_n, 80.0);
        EXPECT_DOUBLE_EQ(legacy_limits.max_tangential_shear_n, 40.0);
        EXPECT_DOUBLE_EQ(legacy_limits.max_peel_moment_nm, 4.0);
        EXPECT_DOUBLE_EQ(legacy_limits.max_twist_moment_nm, 4.0);
        EXPECT_DOUBLE_EQ(legacy_limits.overload_break_time_s, 0.05);
        EXPECT_DOUBLE_EQ(legacy_limits.max_total_force_n, 0.0);
        EXPECT_DOUBLE_EQ(legacy_limits.max_total_torque_nm, 0.0);

        // Behavioral regression: combined peel=3.2 + twist=3.2 (total_torque=4.525) and compressive
        // force=-25 N (total_force=25 N) MUST stay Normal under legacy 5-arg init (never silently
        // misbind max_total_force_n=4.0 or max_twist_moment_nm=0.05!).
        const AttachmentPadWrench w = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.01,
                Vector3d::Zero(),
                Eigen::Matrix3d::Identity(),
                Vector3d(0.0, 0.0, 1.0),
                Vector3d::Zero(),
                Vector3d(0.0, 0.0, -25.0),
                Vector3d(3.2, 0.0, 3.2));
        AttachmentPadOverloadState st;
        for (int i = 0; i < 40; ++i) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(true, w, legacy_limits, 0.002, i * 0.002, st));
            EXPECT_EQ(st.status, AttachmentPadLoadStatus::Normal);
            EXPECT_FALSE(st.total_force_exceeded);
            EXPECT_FALSE(st.total_torque_exceeded);
            EXPECT_FALSE(st.twist_moment_exceeded);
        }

        // Full 7-argument positional init explicitly enables optional total limits at tail.
        const AttachmentPadOverloadLimits full_limits{80.0, 40.0, 4.0, 4.0, 0.05, 80.0, 4.0};
        EXPECT_DOUBLE_EQ(full_limits.max_total_force_n, 80.0);
        EXPECT_DOUBLE_EQ(full_limits.max_total_torque_nm, 4.0);
    }

    // 2. Legacy 11-argument positional aggregate init of AttachmentPadOverloadState preserves all
    //    existing fields and defaults appended total_* flags to false.
    {
        const AttachmentPadOverloadState legacy_state{
                AttachmentPadLoadStatus::OverloadedPendingBreak,
                0.024,
                0.050,
                true,
                false,
                true,
                false,
                3u,
                1.75,
                false,
                AttachmentWrenchInvalidReason::None,
        };
        EXPECT_EQ(legacy_state.status, AttachmentPadLoadStatus::OverloadedPendingBreak);
        EXPECT_DOUBLE_EQ(legacy_state.overload_elapsed_s, 0.024);
        EXPECT_DOUBLE_EQ(legacy_state.overload_break_time_s, 0.050);
        EXPECT_TRUE(legacy_state.normal_tension_exceeded);
        EXPECT_FALSE(legacy_state.tangential_shear_exceeded);
        EXPECT_TRUE(legacy_state.peel_moment_exceeded);
        EXPECT_FALSE(legacy_state.twist_moment_exceeded);
        EXPECT_EQ(legacy_state.overload_break_count, 3u);
        EXPECT_DOUBLE_EQ(legacy_state.last_overload_break_time_s, 1.75);
        EXPECT_FALSE(legacy_state.observation_fault_active);
        EXPECT_EQ(legacy_state.observation_fault_reason, AttachmentWrenchInvalidReason::None);
        EXPECT_FALSE(legacy_state.total_force_exceeded);
        EXPECT_FALSE(legacy_state.total_torque_exceeded);
    }

    // 3. Legacy positional aggregate init of AttachmentPadWrench preserves exact prefix layout
    //    through peel_moment_nm and combined_torque_pad, defaulting appended totals to 0.0.
    {
        const AttachmentPadWrench legacy_wrench{
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                DynamicAttachmentType::Weld,
                1.25,
                true,
                true,
                Vector3d(1.0, 2.0, 3.0),
                Vector3d(0.0, 0.0, -1.0),
                Vector3d(1.0, 2.0, 3.0),
                Vector3d(1.0, 2.0, 3.0),
                Vector3d::Zero(),
                Vector3d(0.0, 3.0, -4.0),
                Vector3d(0.0, 3.0, 4.0),
                Vector3d::Zero(),
                Vector3d(1.0, 2.0, 0.5),
                Vector3d(1.0, 2.0, 0.5),
                Vector3d(1.0, 2.0, -0.5),
                4.0,
                4.0,
                3.0,
                -0.5,
                0.5,
                2.236,
                true,
                2u,
                Vector3d(0.0, 0.0, 1.0),
                Vector3d(0.0, 0.0, -1.0),
                Vector3d::Zero(),
                Vector3d::Zero(),
                true,
                true,
                Vector3d(0.0, 3.0, -3.0),
                Vector3d(0.0, 3.0, 3.0),
                Vector3d(1.0, 2.0, 0.5),
                Vector3d(1.0, 2.0, -0.5),
        };
        EXPECT_DOUBLE_EQ(legacy_wrench.normal_force_signed_n, 4.0);
        EXPECT_DOUBLE_EQ(legacy_wrench.normal_tension_n, 4.0);
        EXPECT_DOUBLE_EQ(legacy_wrench.tangential_shear_n, 3.0);
        EXPECT_DOUBLE_EQ(legacy_wrench.twist_moment_signed_nm, -0.5);
        EXPECT_DOUBLE_EQ(legacy_wrench.twist_moment_nm, 0.5);
        EXPECT_DOUBLE_EQ(legacy_wrench.peel_moment_nm, 2.236);
        EXPECT_TRUE(legacy_wrench.direct_contact_observable);
        EXPECT_EQ(legacy_wrench.direct_contact_count, 2u);
        EXPECT_TRUE(legacy_wrench.combined_force_observable);
        EXPECT_TRUE(legacy_wrench.combined_torque_observable);
        EXPECT_DOUBLE_EQ(legacy_wrench.total_force_n, 0.0);
        EXPECT_DOUBLE_EQ(legacy_wrench.total_torque_nm, 0.0);
    }

    // 4. Legacy positional aggregate init of PhysicsAttachmentPadSnapshot preserves exact prefix
    //    layout through visualize_debug and defaults appended total limits to 0.0.
    {
        const DynamicAttachmentCompliance custom_comp{
                {0.008, 1.0}, {0.9, 0.95, 0.001, 0.5, 2.0}, 1.25};
        const PhysicsAttachmentPadSnapshot legacy_snap{
                "pad",
                "/bot/tool/pad",
                42u,
                "bot",
                "tool",
                Affine3::Identity(),
                Affine3::Identity(),
                true,
                AttachmentPadMechanism::Vacuum,
                DynamicAttachmentType::Weld,
                Vector3d(0.0, 0.0, -1.0),
                0.03,
                {Vector3d::Zero()},
                0.015,
                20.0,
                2u,
                80.0,
                40.0,
                4.0,
                3.5,
                0.05,
                custom_comp,
                false,
        };
        EXPECT_DOUBLE_EQ(legacy_snap.max_normal_tension_n, 80.0);
        EXPECT_DOUBLE_EQ(legacy_snap.max_tangential_shear_n, 40.0);
        EXPECT_DOUBLE_EQ(legacy_snap.max_peel_moment_nm, 4.0);
        EXPECT_DOUBLE_EQ(legacy_snap.max_twist_moment_nm, 3.5);
        EXPECT_DOUBLE_EQ(legacy_snap.overload_break_time_s, 0.05);
        EXPECT_DOUBLE_EQ(legacy_snap.compliance.torquescale, 1.25);
        EXPECT_FALSE(legacy_snap.visualize_debug);
        EXPECT_DOUBLE_EQ(legacy_snap.max_total_force_n, 0.0);
        EXPECT_DOUBLE_EQ(legacy_snap.max_total_torque_nm, 0.0);
    }

    // 5. Explicit overload timer tolerance semantics:
    //    sim_time_eps = max(1e-12, 1e-6 * break_time) = 50 ns at 50 ms.
    {
        const AttachmentPadOverloadLimits limits{80.0, 80.0, 4.0, 4.0, 0.050, 80.0, 4.0};
        const AttachmentPadWrench overloaded = DecomposeAttachmentPadWrench(
                DynamicAttachmentType::Weld,
                AttachmentWrenchValidity::Valid,
                AttachmentWrenchInvalidReason::None,
                0.01,
                Vector3d::Zero(),
                Eigen::Matrix3d::Identity(),
                Vector3d(0.0, 0.0, 1.0),
                Vector3d::Zero(),
                Vector3d(0.0, 0.0, 90.0),
                Vector3d::Zero());

        // 100 ns below break_time -> outside 50 ns tolerance -> stays pending.
        AttachmentPadOverloadState st_outside;
        EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(
                true, overloaded, limits, 0.050 - 1.0e-7, 0.050, st_outside));
        EXPECT_EQ(st_outside.status, AttachmentPadLoadStatus::OverloadedPendingBreak);

        // 25 ns below break_time -> inside 50 ns relative tolerance -> breaks.
        AttachmentPadOverloadState st_inside;
        EXPECT_TRUE(EvaluateAttachmentPadOverloadStep(
                true, overloaded, limits, 0.050 - 2.5e-8, 0.050, st_inside));
        EXPECT_EQ(st_inside.status, AttachmentPadLoadStatus::BrokenOverload);

        // f32 dt quantization: 10 x double(float(0.005)) = 0.0499999988824... (1.12 ns short of 0.050 s)
        // MUST break cleanly on step 10 without slipping to step 11.
        const double f32_dt = static_cast<double>(static_cast<float>(0.005));
        ASSERT_LT(10.0 * f32_dt, 0.050 - 1.0e-9);
        AttachmentPadOverloadState st_f32;
        for (int tick = 1; tick <= 9; ++tick) {
            EXPECT_FALSE(EvaluateAttachmentPadOverloadStep(
                    true, overloaded, limits, f32_dt, tick * f32_dt, st_f32));
            EXPECT_EQ(st_f32.status, AttachmentPadLoadStatus::OverloadedPendingBreak);
        }
        EXPECT_TRUE(EvaluateAttachmentPadOverloadStep(
                true, overloaded, limits, f32_dt, 10.0 * f32_dt, st_f32));
        EXPECT_EQ(st_f32.status, AttachmentPadLoadStatus::BrokenOverload);
    }
}

} // namespace
