/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#include "gobot/physics/backends/mujoco_physics_world.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/physics/physics_types.hpp"

namespace {

std::atomic<bool> g_count_allocs{false};
std::atomic<std::uint64_t> g_alloc_count{0};
std::atomic<std::uint64_t> g_alloc_bytes{0};
void* volatile g_escape_sink = nullptr;

inline void RecordAlloc(std::size_t size) noexcept {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
        g_alloc_bytes.fetch_add(static_cast<std::uint64_t>(size), std::memory_order_relaxed);
    }
}

void* AllocUnaligned(std::size_t size) noexcept {
    RecordAlloc(size);
    return std::malloc(size == 0 ? 1 : size);
}

void* AllocAligned(std::size_t size, std::size_t alignment) noexcept {
    RecordAlloc(size);
    const std::size_t effective_align = alignment < sizeof(void*) ? sizeof(void*) : alignment;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, effective_align, size == 0 ? 1 : size) != 0) {
        return nullptr;
    }
    return ptr;
}

struct ScopedAllocCounter {
    ScopedAllocCounter() {
        g_alloc_count.store(0, std::memory_order_seq_cst);
        g_alloc_bytes.store(0, std::memory_order_seq_cst);
        g_count_allocs.store(true, std::memory_order_seq_cst);
    }
    ~ScopedAllocCounter() {
        g_count_allocs.store(false, std::memory_order_seq_cst);
    }
    std::uint64_t Count() const { return g_alloc_count.load(std::memory_order_seq_cst); }
    std::uint64_t Bytes() const { return g_alloc_bytes.load(std::memory_order_seq_cst); }
};

} // namespace

// Global C++ operator new/delete interposition so heap allocations from BOTH this test binary
// and libgobot / libstdc++ across all MuJoCoBatch worker threads are counted.
void* operator new(std::size_t size) {
    if (void* ptr = AllocUnaligned(size)) return ptr;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
    if (void* ptr = AllocUnaligned(size)) return ptr;
    throw std::bad_alloc();
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    return AllocUnaligned(size);
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    return AllocUnaligned(size);
}
void* operator new(std::size_t size, std::align_val_t align) {
    if (void* ptr = AllocAligned(size, static_cast<std::size_t>(align))) return ptr;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t align) {
    if (void* ptr = AllocAligned(size, static_cast<std::size_t>(align))) return ptr;
    throw std::bad_alloc();
}
void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return AllocAligned(size, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return AllocAligned(size, static_cast<std::size_t>(align));
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }
void operator delete[](void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t, const std::nothrow_t&) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t, const std::nothrow_t&) noexcept { std::free(ptr); }

namespace {

using namespace gobot;

PhysicsRobotSnapshot MakeSuspendedPayload(const std::string& name,
                                          const Vector3& pos,
                                          RealType mass) {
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

    PhysicsShapeSnapshot shape;
    shape.name = name + "_collision_geometry_shape";
    shape.scene_path = "/" + name + "/shape";
    shape.type = PhysicsShapeType::Box;
    shape.box_size = Vector3(0.16, 0.16, 0.16);
    shape.global_transform = link.global_transform;
    link.collision_shapes.push_back(std::move(shape));
    robot.links.push_back(std::move(link));
    return robot;
}

PhysicsSceneSnapshot MakeSuspendedMultiPayloadScene() {
    // Use long names (> 32 chars, guaranteed beyond SSO) so any unintended string copy
    // inside the stepping hot path immediately triggers global ::operator new.
    PhysicsSceneSnapshot snap;
    snap.scene_name = "dynamic_attachment_zero_alloc_scene";
    snap.robots.push_back(MakeSuspendedPayload(
            "suspended_payload_alpha_long_identifier_01", Vector3(-0.6, 0.0, 1.5), 1.25));
    snap.robots.push_back(MakeSuspendedPayload(
            "suspended_payload_beta_long_identifier_02", Vector3(0.0, 0.0, 1.5), 1.50));
    snap.robots.push_back(MakeSuspendedPayload(
            "suspended_payload_gamma_long_identifier_03", Vector3(0.6, 0.0, 1.5), 0.90));
    return snap;
}

TEST(TestDynamicAttachmentsZeroAlloc, S31_SteppingHotPathZeroAllocDistinguishedFromCommandPhase) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    // 1. Self-check: verify global ::operator new hook intercepts direct allocations
    //    (cannot be optimized away due to volatile escape sink).
    {
        ScopedAllocCounter counter;
        void* p = ::operator new(256);
        g_escape_sink = p;
        ::operator delete(p);
        EXPECT_GE(counter.Count(), 1u);
        EXPECT_GE(counter.Bytes(), 256u);
    }

    constexpr double dt = 0.002;
    PhysicsWorldSettings settings;
    settings.fixed_time_step = dt;
    settings.gravity = Vector3(0.0, 0.0, -9.81);
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Explicit(2, 1);

    auto world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(world.IsValid());
    ASSERT_TRUE(world->Build(MakeSuspendedMultiPayloadScene()));
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(4));

    // 2. Verify ELF interposition also intercepts allocations occurring INSIDE libgobot
    //    during non-realtime command / checkpoint submission phase.
    {
        ScopedAllocCounter counter;
        const auto ckpt = world->CaptureCheckpoint();
        ASSERT_TRUE(ckpt.IsValid());
        EXPECT_GT(counter.Count(), 0u)
                << "Global ::operator new hook must intercept allocations inside libgobot.";
    }

    auto make_spec = [](DynamicAttachmentType type,
                        const std::string& id,
                        const std::string& payload_name,
                        double x_anchor) {
        DynamicAttachmentSpec spec;
        spec.attachment_id = id;
        spec.type = type;
        spec.body_a = DynamicAttachmentBodyRef::World();
        spec.body_b = {payload_name, payload_name};
        spec.capture_current_relative_pose = false;
        spec.anchor_a_local = Vector3d(x_anchor, 0.0, 1.5);
        spec.anchor_b_local = Vector3d::Zero();
        spec.compliance.solref = {0.005, 1.0};
        return spec;
    };

    const std::string kAlpha = "suspended_payload_alpha_long_identifier_01";
    const std::string kBeta = "suspended_payload_beta_long_identifier_02";
    const std::string kGamma = "suspended_payload_gamma_long_identifier_03";

    // 3. Command submission phase: explicitly separate from stepping phase.
    //    Long attachment_id (> 32 chars) and body lookup key may allocate here.
    std::string err;
    std::uint64_t command_phase_allocs = 0;
    DynamicAttachmentHandle h_env0_weld;
    DynamicAttachmentHandle h_env0_conn;
    DynamicAttachmentHandle h_env1_weld0;
    DynamicAttachmentHandle h_env1_weld1;
    DynamicAttachmentHandle h_env2_conn;
    {
        ScopedAllocCounter counter;
        h_env0_weld = world->CreateDynamicAttachment(
                make_spec(DynamicAttachmentType::Weld,
                          "env0_long_weld_attachment_identifier_beyond_sso", kAlpha, -0.6),
                0, &err);
        ASSERT_TRUE(h_env0_weld.IsValid()) << err;
        h_env0_conn = world->CreateDynamicAttachment(
                make_spec(DynamicAttachmentType::Connect,
                          "env0_long_connect_attachment_identifier_beyond_sso", kGamma, 0.6),
                0, &err);
        ASSERT_TRUE(h_env0_conn.IsValid()) << err;

        h_env1_weld0 = world->CreateDynamicAttachment(
                make_spec(DynamicAttachmentType::Weld,
                          "env1_long_weld_attachment_identifier_slot0_sso", kAlpha, -0.6),
                1, &err);
        ASSERT_TRUE(h_env1_weld0.IsValid()) << err;
        h_env1_weld1 = world->CreateDynamicAttachment(
                make_spec(DynamicAttachmentType::Weld,
                          "env1_long_weld_attachment_identifier_slot1_sso", kBeta, 0.0),
                1, &err);
        ASSERT_TRUE(h_env1_weld1.IsValid()) << err;

        h_env2_conn = world->CreateDynamicAttachment(
                make_spec(DynamicAttachmentType::Connect,
                          "env2_long_connect_attachment_identifier_beyond_sso", kGamma, 0.6),
                2, &err);
        ASSERT_TRUE(h_env2_conn.IsValid()) << err;
        // Environment 3 stays deliberately unattached (idle pool).
        command_phase_allocs = counter.Count();
    }
    EXPECT_GT(command_phase_allocs, 0u)
            << "Command submission with long IDs should visibly register in the allocation hook.";

    // 4. Warm up single-env Step(dt) and multi-env parallel StepEnvironmentBatch(dt, ticks, 2)
    //    so worker threads and steady-state capacities are initialized before measuring hot loop.
    for (int i = 0; i < 5; ++i) {
        ASSERT_TRUE(world->Step(dt).completed);
    }
    ASSERT_TRUE(world->StepEnvironmentBatch(dt, 4, 2));

    // 5. Hot-path single-environment Step(dt): MUST perform ZERO heap allocations.
    {
        ScopedAllocCounter counter;
        for (int i = 0; i < 150; ++i) {
            const PhysicsStepResult step_res = world->Step(dt);
            ASSERT_TRUE(step_res.completed);
            const auto* st_w = world->GetDynamicAttachmentState(h_env0_weld, 0);
            const auto* st_c = world->GetDynamicAttachmentState(h_env0_conn, 0);
            ASSERT_NE(st_w, nullptr);
            ASSERT_NE(st_c, nullptr);
            ASSERT_EQ(st_w->wrench_validity, AttachmentWrenchValidity::Valid);
            ASSERT_EQ(st_c->wrench_validity, AttachmentWrenchValidity::Valid);
            ASSERT_TRUE(st_w->force_world.allFinite());
            ASSERT_TRUE(st_w->torque_world.allFinite());
            ASSERT_TRUE(st_c->force_world.allFinite());
        }
        EXPECT_EQ(counter.Count(), 0u)
                << "Single-env Step() with active Weld+Connect attachments allocated "
                << counter.Count() << " time(s) (" << counter.Bytes() << " bytes).";
    }

    // 6. Hot-path multi-environment parallel StepEnvironmentBatch(dt, ticks, workers=2):
    //    4 environments (mixed Weld, Connect, dual-Weld, idle) across 2 threads -> ZERO allocs!
    {
        ScopedAllocCounter counter;
        for (int iter = 0; iter < 40; ++iter) {
            ASSERT_TRUE(world->StepEnvironmentBatch(dt, 4, 2));
            const auto* s0w = world->GetDynamicAttachmentState(h_env0_weld, 0);
            const auto* s0c = world->GetDynamicAttachmentState(h_env0_conn, 0);
            const auto* s1w0 = world->GetDynamicAttachmentState(h_env1_weld0, 1);
            const auto* s1w1 = world->GetDynamicAttachmentState(h_env1_weld1, 1);
            const auto* s2c = world->GetDynamicAttachmentState(h_env2_conn, 2);
            ASSERT_NE(s0w, nullptr);
            ASSERT_NE(s0c, nullptr);
            ASSERT_NE(s1w0, nullptr);
            ASSERT_NE(s1w1, nullptr);
            ASSERT_NE(s2c, nullptr);
            ASSERT_EQ(s0w->wrench_validity, AttachmentWrenchValidity::Valid);
            ASSERT_EQ(s0c->wrench_validity, AttachmentWrenchValidity::Valid);
            ASSERT_EQ(s1w0->wrench_validity, AttachmentWrenchValidity::Valid);
            ASSERT_EQ(s1w1->wrench_validity, AttachmentWrenchValidity::Valid);
            ASSERT_EQ(s2c->wrench_validity, AttachmentWrenchValidity::Valid);
            ASSERT_LT(s0w->force_world.z(), -5.0);
            ASSERT_LT(s1w1->force_world.z(), -5.0);
            ASSERT_LT(s2c->force_world.z(), -4.0);
            ASSERT_EQ(s2c->torque_world.norm(), 0.0);
        }
        EXPECT_EQ(counter.Count(), 0u)
                << "Parallel multi-env StepEnvironmentBatch() allocated "
                << counter.Count() << " time(s) (" << counter.Bytes() << " bytes).";
    }

    // 7. Slot reuse cycle (command phase Release + Create + Rebind), then hot-path stepping again -> ZERO allocs!
    ASSERT_TRUE(world->ReleaseDynamicAttachment(h_env0_weld, 0, &err)) << err;
    const auto h_env0_reused = world->CreateDynamicAttachment(
            make_spec(DynamicAttachmentType::Weld,
                      "env0_reused_slot_long_attachment_identifier_02", kBeta, 0.0),
            0, &err);
    ASSERT_TRUE(h_env0_reused.IsValid()) << err;
    EXPECT_EQ(h_env0_reused.slot, h_env0_weld.slot);
    EXPECT_GT(h_env0_reused.generation, h_env0_weld.generation);

    DynamicAttachmentHandle h_env1_rebound;
    ASSERT_TRUE(world->RebindDynamicAttachment(
            h_env1_weld0,
            make_spec(DynamicAttachmentType::Weld,
                      "env1_rebound_slot0_long_attachment_identifier", kGamma, 0.6),
            1, &h_env1_rebound, &err)) << err;
    ASSERT_TRUE(world->StepEnvironmentBatch(dt, 2, 2));

    {
        ScopedAllocCounter counter;
        for (int iter = 0; iter < 40; ++iter) {
            ASSERT_TRUE(world->StepEnvironmentBatch(dt, 2, 2));
            const auto* s0_reused = world->GetDynamicAttachmentState(h_env0_reused, 0);
            const auto* s1_rebound = world->GetDynamicAttachmentState(h_env1_rebound, 1);
            ASSERT_NE(s0_reused, nullptr);
            ASSERT_NE(s1_rebound, nullptr);
            ASSERT_EQ(s0_reused->wrench_validity, AttachmentWrenchValidity::Valid);
            ASSERT_EQ(s1_rebound->wrench_validity, AttachmentWrenchValidity::Valid);
        }
        EXPECT_EQ(counter.Count(), 0u)
                << "Parallel stepping after slot reuse/rebind allocated "
                << counter.Count() << " time(s) (" << counter.Bytes() << " bytes).";
    }
}

TEST(TestDynamicAttachmentsZeroAlloc, S32b_AttachmentPadSteppingHotPathZeroAlloc) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsSceneSnapshot snap;
    snap.scene_name = "s32b_pad_zero_alloc_scene";

    PhysicsRobotSnapshot tool;
    tool.name = "gantry_tool_robot_long_identifier_name_01";
    tool.scene_path = "/" + tool.name;
    tool.standalone_rigid_body = false;
    tool.global_transform = Affine3::Identity();
    tool.global_transform.translation() = Vector3(0.0, 0.0, 1.0);

    PhysicsLinkSnapshot tool_link;
    tool_link.name = "tool_end_effector_link_long_identifier_01";
    tool_link.scene_path = tool.scene_path + "/" + tool_link.name;
    tool_link.role = PhysicsLinkRole::Physical;
    tool_link.has_inertial = true;
    tool_link.mass = 2.0;
    tool_link.inertia_diagonal = Vector3(0.02, 0.02, 0.02);
    tool_link.global_transform = tool.global_transform;
    tool.links.push_back(std::move(tool_link));

    PhysicsAttachmentPadSnapshot pad;
    pad.name = "left_end_effector_vacuum_pad_long_identifier_01";
    pad.scene_path = tool.scene_path + "/" + pad.name;
    pad.robot_name = tool.name;
    pad.link_name = "tool_end_effector_link_long_identifier_01";
    pad.local_transform = Affine3::Identity();
    pad.global_transform = tool.global_transform;
    pad.enabled = true;
    pad.mechanism = AttachmentPadMechanism::Vacuum;
    pad.constraint_type = DynamicAttachmentType::Weld;
    pad.pad_normal = Vector3d(0.0, 0.0, -1.0);
    pad.contact_point_offsets = {Vector3d::Zero()};
    pad.engagement_distance = 0.02;
    pad.max_alignment_angle_deg = 25.0;
    pad.min_engaged_points = 1;
    tool.attachment_pads.push_back(std::move(pad));
    snap.robots.push_back(std::move(tool));

    snap.robots.push_back(MakeSuspendedPayload(
            "pad_target_payload_long_identifier_name_01", Vector3(0.0, 0.0, 0.915), 1.25));

    Ref<PhysicsWorld> world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(world.IsValid());
    PhysicsWorldSettings settings;
    settings.gravity = Vector3(0.0, 0.0, -9.81);
    settings.fixed_time_step = 0.002;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    world->SetSettings(settings);
    ASSERT_TRUE(world->Build(snap)) << world->GetLastError();
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(4)) << world->GetLastError();

    const AttachmentPadRef pad_ref{
            "gantry_tool_robot_long_identifier_name_01",
            "left_end_effector_vacuum_pad_long_identifier_01"};
    std::string err;
    for (std::size_t env = 0; env < 4; ++env) {
        const auto h = world->AttachAttachmentPad(pad_ref, {}, env, nullptr, &err);
        ASSERT_TRUE(h.IsValid()) << err;
    }

    // Warm-up ticks to settle caches before measurement.
    ASSERT_TRUE(world->Step(0.002).completed);
    ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 2, 2));

    const Vector3d custom_ref(0.05, -0.04, 0.90);
    {
        ScopedAllocCounter counter;
        for (int i = 0; i < 100; ++i) {
            ASSERT_TRUE(world->Step(0.002).completed);
            const auto* ps = world->GetAttachmentPadState(pad_ref, 0);
            ASSERT_NE(ps, nullptr);
            ASSERT_TRUE(ps->attached);
            ASSERT_EQ(ps->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
            ASSERT_TRUE(ps->wrench.linear_forces_observable);
            ASSERT_TRUE(ps->wrench.rotational_moments_observable);
            ASSERT_GT(ps->wrench.normal_tension_n, 5.0);
            const AttachmentPadWrench shifted = world->QueryAttachmentPadWrench(pad_ref, custom_ref, 0);
            ASSERT_EQ(shifted.wrench_validity, AttachmentWrenchValidity::Valid);
        }
        EXPECT_EQ(counter.Count(), 0u)
                << "Single-env Step() with attached AttachmentPad3D + wrench query allocated "
                << counter.Count() << " time(s) (" << counter.Bytes() << " bytes).";
    }
    {
        ScopedAllocCounter counter;
        for (int i = 0; i < 40; ++i) {
            ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 4, 2));
            for (std::size_t env = 0; env < 4; ++env) {
                const auto* ps = world->GetAttachmentPadState(pad_ref, env);
                ASSERT_NE(ps, nullptr);
                ASSERT_TRUE(ps->attached);
                ASSERT_EQ(ps->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
                ASSERT_GT(ps->wrench.normal_tension_n, 5.0);
            }
        }
        EXPECT_EQ(counter.Count(), 0u)
                << "Multi-env StepEnvironmentBatch() with attached AttachmentPad3D allocated "
                << counter.Count() << " time(s) (" << counter.Bytes() << " bytes).";
    }
}

TEST(TestDynamicAttachmentsZeroAlloc, S32d_OverloadBreakInSteppingHotPathZeroAlloc) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsSceneSnapshot snap;
    snap.scene_name = "attachment_pad_overload_zero_alloc_scene";

    PhysicsRobotSnapshot tool;
    tool.name = "gantry_overload_robot_long_identifier_name_01";
    tool.scene_path = "/" + tool.name;
    tool.standalone_rigid_body = false;
    tool.global_transform = Affine3::Identity();
    tool.global_transform.translation() = Vector3(0.0, 0.0, 1.0);

    PhysicsLinkSnapshot tool_link;
    tool_link.name = "tool_overload_link_long_identifier_name_01";
    tool_link.scene_path = tool.scene_path + "/" + tool_link.name;
    tool_link.role = PhysicsLinkRole::Physical;
    tool_link.has_inertial = true;
    tool_link.mass = 2.0;
    tool_link.inertia_diagonal = Vector3(0.02, 0.02, 0.02);
    tool_link.global_transform = tool.global_transform;
    tool.links.push_back(std::move(tool_link));

    PhysicsAttachmentPadSnapshot pad;
    pad.name = "overload_vacuum_pad_long_identifier_name_01";
    pad.scene_path = tool.scene_path + "/" + pad.name;
    pad.robot_name = tool.name;
    pad.link_name = "tool_overload_link_long_identifier_name_01";
    pad.local_transform = Affine3::Identity();
    pad.global_transform = tool.global_transform;
    pad.enabled = true;
    pad.mechanism = AttachmentPadMechanism::Vacuum;
    pad.constraint_type = DynamicAttachmentType::Weld;
    pad.pad_normal = Vector3d(0.0, 0.0, -1.0);
    pad.contact_point_offsets = {Vector3d::Zero()};
    pad.engagement_distance = 0.02;
    pad.max_alignment_angle_deg = 25.0;
    pad.min_engaged_points = 1;
    pad.max_normal_tension_n = 10.0; // 2.0 kg => ~19.62 N > 10.0 N!
    pad.overload_break_time_s = 0.020;
    tool.attachment_pads.push_back(std::move(pad));
    snap.robots.push_back(std::move(tool));

    snap.robots.push_back(MakeSuspendedPayload(
            "overload_target_payload_long_identifier_name_01", Vector3(0.0, 0.0, 0.915), 2.0));

    Ref<PhysicsWorld> world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(world.IsValid());
    PhysicsWorldSettings settings;
    settings.gravity = Vector3(0.0, 0.0, -9.81);
    settings.fixed_time_step = 0.002;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    world->SetSettings(settings);
    ASSERT_TRUE(world->Build(snap)) << world->GetLastError();
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(4)) << world->GetLastError();

    const AttachmentPadRef pad_ref{
            "gantry_overload_robot_long_identifier_name_01",
            "overload_vacuum_pad_long_identifier_name_01"};
    std::string err;
    for (std::size_t env = 0; env < 4; ++env) {
        ASSERT_TRUE(world->AttachAttachmentPad(pad_ref, {}, env, nullptr, &err).IsValid()) << err;
    }

    // Warm up single-env & batch caches (1 tick = 0.002 s << 0.020 s break time).
    ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 1, 2));

    // Measure zero heap allocations across the exact ticks that trigger BrokenOverload and
    // release the MuJoCo equality constraint in-place across all 4 environments!
    {
        ScopedAllocCounter counter;
        ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 15, 2));
        for (std::size_t env = 0; env < 4; ++env) {
            const auto* ps = world->GetAttachmentPadState(pad_ref, env);
            ASSERT_NE(ps, nullptr);
            ASSERT_FALSE(ps->attached);
            ASSERT_EQ(ps->overload.status, AttachmentPadLoadStatus::BrokenOverload);
            ASSERT_EQ(ps->overload.overload_break_count, 1u);
        }
        EXPECT_EQ(counter.Count(), 0u)
                << "Multi-env overload break during StepEnvironmentBatch allocated "
                << counter.Count() << " time(s) (" << counter.Bytes() << " bytes).";
    }
}

TEST(TestDynamicAttachmentsZeroAlloc, S43b_DirectContactWrenchAttributionZeroAlloc) {
    if (!MuJoCoPhysicsWorld::IsBackendAvailable()) GTEST_SKIP();

    PhysicsSceneSnapshot snap;
    snap.scene_name = "attachment_pad_direct_contact_zero_alloc_scene";

    // Fixed upward-facing tool palm (0 driven joints so joint controller scratch vectors are excluded,
    // isolating contact sync + direct contact attribution + overload evaluation on the stepping hot path).
    // A 2 kg payload rests directly atop the palm plate under gravity while attached by two co-hosted pads,
    // producing steady unilateral palm<->payload contacts on every step across all 4 environments.
    PhysicsRobotSnapshot tool;
    tool.name = "gantry_contact_press_robot_long_identifier_01";
    tool.scene_path = "/" + tool.name;
    tool.standalone_rigid_body = false;
    const Affine3 palm_tf(Eigen::Translation<RealType, 3>(0.0, 0.0, 0.80));
    tool.global_transform = palm_tf;

    PhysicsLinkSnapshot palm;
    palm.name = "palm_link_long_identifier_01";
    palm.scene_path = tool.scene_path + "/" + palm.name;
    palm.role = PhysicsLinkRole::Physical;
    palm.has_inertial = true;
    palm.mass = 20.0;
    palm.inertia_diagonal = Vector3(0.2, 0.2, 0.2);
    palm.global_transform = palm_tf;
    PhysicsShapeSnapshot palm_col;
    palm_col.name = "palm_collision_plate_long_identifier_01";
    palm_col.scene_path = palm.scene_path + "/plate";
    palm_col.type = PhysicsShapeType::Box;
    palm_col.box_size = Vector3(0.24, 0.24, 0.04); // top face at z = 0.82
    palm_col.global_transform = palm_tf;
    palm.collision_shapes.push_back(std::move(palm_col));
    tool.links.push_back(std::move(palm));

    auto make_pad = [&](const std::string& name, RealType x_off) {
        PhysicsAttachmentPadSnapshot pad;
        pad.name = name;
        pad.scene_path = tool.scene_path + "/" + name;
        pad.robot_name = tool.name;
        pad.link_name = "palm_link_long_identifier_01";
        pad.local_transform = Affine3(Eigen::Translation<RealType, 3>(x_off, 0.0, 0.02));
        pad.global_transform = palm_tf * pad.local_transform;
        pad.enabled = true;
        pad.mechanism = AttachmentPadMechanism::Vacuum;
        pad.constraint_type = DynamicAttachmentType::Weld;
        pad.pad_normal = Vector3d(0.0, 0.0, 1.0);
        pad.contact_point_offsets = {Vector3d::Zero()};
        pad.engagement_distance = 0.02;
        pad.max_alignment_angle_deg = 25.0;
        pad.min_engaged_points = 1;
        pad.max_normal_tension_n = 200.0;
        pad.max_tangential_shear_n = 200.0;
        pad.max_peel_moment_nm = 50.0;
        pad.max_twist_moment_nm = 50.0;
        pad.overload_break_time_s = 0.05;
        return pad;
    };
    tool.attachment_pads.push_back(make_pad("cohosted_vacuum_pad_alpha_long_identifier_01", -0.04f));
    tool.attachment_pads.push_back(make_pad("cohosted_vacuum_pad_beta_long_identifier_02", 0.04f));
    snap.robots.push_back(std::move(tool));

    // MakeSuspendedPayload builds a 0.16 m tall box -> center z = 0.90 puts bottom flush on z = 0.82!
    snap.robots.push_back(MakeSuspendedPayload(
            "resting_payload_contact_target_long_identifier_01", Vector3(0.0, 0.0, 0.90), 2.0));

    Ref<PhysicsWorld> world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(world.IsValid());
    PhysicsWorldSettings settings;
    settings.gravity = Vector3(0.0, 0.0, -9.81);
    settings.fixed_time_step = 0.002;
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    world->SetSettings(settings);
    ASSERT_TRUE(world->Build(snap)) << world->GetLastError();
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(4)) << world->GetLastError();

    const AttachmentPadRef pad_a{
            "gantry_contact_press_robot_long_identifier_01",
            "cohosted_vacuum_pad_alpha_long_identifier_01"};
    const AttachmentPadRef pad_b{
            "gantry_contact_press_robot_long_identifier_01",
            "cohosted_vacuum_pad_beta_long_identifier_02"};
    std::string err;
    for (std::size_t env = 0; env < 4; ++env) {
        ASSERT_TRUE(world->AttachAttachmentPad(pad_a, {}, env, nullptr, &err).IsValid()) << err;
        ASSERT_TRUE(world->AttachAttachmentPad(pad_b, {}, env, nullptr, &err).IsValid()) << err;
    }

    // Warm up until unilateral palm<->payload contacts are settled across all 4 environments.
    ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 120, 2));
    ASSERT_TRUE(world->Step(0.002).completed);
    for (std::size_t env = 0; env < 4; ++env) {
        const auto* sa = world->GetAttachmentPadState(pad_a, env);
        const auto* sb = world->GetAttachmentPadState(pad_b, env);
        ASSERT_NE(sa, nullptr);
        ASSERT_NE(sb, nullptr);
        ASSERT_GT(sa->wrench.direct_contact_count + sb->wrench.direct_contact_count, 0u);
        ASSERT_LT(sa->wrench.direct_contact_force_world.z() + sb->wrench.direct_contact_force_world.z(), -1.0);
    }

    const Vector3d custom_ref(0.03, -0.02, 0.94);
    {
        ScopedAllocCounter counter;
        for (int i = 0; i < 60; ++i) {
            ASSERT_TRUE(world->Step(0.002).completed);
            const auto* sa = world->GetAttachmentPadState(pad_a, 0);
            const auto* sb = world->GetAttachmentPadState(pad_b, 0);
            ASSERT_NE(sa, nullptr);
            ASSERT_NE(sb, nullptr);
            ASSERT_TRUE(sa->wrench.direct_contact_observable);
            ASSERT_GT(sa->wrench.direct_contact_count + sb->wrench.direct_contact_count, 0u);
            const auto shifted = world->QueryAttachmentPadWrench(pad_a, custom_ref, 0);
            ASSERT_TRUE(shifted.direct_contact_observable);
        }
        EXPECT_EQ(counter.Count(), 0u)
                << "Single-env Step() with active direct contact wrench attribution allocated "
                << counter.Count() << " time(s).";
    }
    {
        ScopedAllocCounter counter;
        for (int i = 0; i < 30; ++i) {
            ASSERT_TRUE(world->StepEnvironmentBatch(0.002, 4, 2));
            for (std::size_t env = 0; env < 4; ++env) {
                const auto* sa = world->GetAttachmentPadState(pad_a, env);
                const auto* sb = world->GetAttachmentPadState(pad_b, env);
                ASSERT_NE(sa, nullptr);
                ASSERT_NE(sb, nullptr);
                ASSERT_GT(sa->wrench.direct_contact_count + sb->wrench.direct_contact_count, 0u);
            }
        }
        EXPECT_EQ(counter.Count(), 0u)
                << "Multi-env StepEnvironmentBatch() with active direct contact wrench attribution allocated "
                << counter.Count() << " time(s).";
    }
}

} // namespace
