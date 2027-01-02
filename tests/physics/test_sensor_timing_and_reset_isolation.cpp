/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#ifdef GOBOT_HAS_MUJOCO
#include <mujoco/mujoco.h>
#endif

#include "gobot/core/object.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/physics_settings.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/joint_actuator_config.hpp"
#include "gobot/scene/resources/sensor_noise_model.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_descriptor.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/scene/sensor_3d.hpp"
#include "gobot/scene/terrain_3d.hpp"
#include "gobot/simulation/scene_bundle_runtime.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace {

using namespace gobot;

struct SceneInitGuard {
    SceneInitGuard() { SceneInitializer::Init(); }
    ~SceneInitGuard() { SceneInitializer::Destroy(); }
};

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        std::string suffix = tag;
#ifndef _WIN32
        suffix += "_" + std::to_string(static_cast<long>(::getpid()));
#endif
        dir = std::filesystem::temp_directory_path() / ("gobot_s47c1a_" + suffix);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

bool BuildWorldFromScene(const Ref<PhysicsWorld>& world,
                         const Node* root,
                         bool zero_default_gains = false) {
    CompiledPhysicsScene compiled;
    std::string error;
    if (!PhysicsSceneCompiler::Compile(root, &compiled, &error)) {
        ADD_FAILURE() << "PhysicsSceneCompiler::Compile failed: " << error;
        return false;
    }
    if (compiled.snapshot.authored_world_settings.has_value()) {
        PhysicsWorldSettings settings = *compiled.snapshot.authored_world_settings;
        if (zero_default_gains) {
            settings.default_joint_gains = {0.0, 0.0, 0.0, 0.0};
        }
        world->SetSettings(settings);
    }
    return world->Build(std::move(compiled.snapshot));
}

bool ExportSceneBundle(Node3D* root, const std::filesystem::path& bundle_dir, std::string* out_error = nullptr) {
    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = true;
    opts.include_compiled_mujoco_artifact = true;
    opts.require_authored_stable_ids = true;
    opts.check_initial_self_contacts = false;
    ReadOnlySceneExportResult exported =
            ReadOnlySceneExtractor::Extract(root, "res://s47c1a_fixture.jscn", opts);
    if (!exported.ok) {
        if (out_error) *out_error = exported.error;
        return false;
    }
    ReadOnlySceneBundleWriteOptions wopts;
    wopts.overwrite_existing = true;
    return ReadOnlySceneExtractor::WriteBundle(exported, bundle_dir.string(), out_error, wopts);
}

Node3D* CreateTwoJointCtrlFixture() {
    auto* root = Object::New<Node3D>();
    root->SetName("CtrlFixture");
    root->SetStableId("ctrl_fixture");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(0.002);
    ps->SetGravity(Vector3::Zero());
    root->AddChild(ps);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("ctrl_bot");
    robot->SetStableId("ctrl_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base");
    base->SetStableId("base");
    base->SetHasInertial(true);
    base->SetMass(5.0);
    base->SetInertiaDiagonal({0.1, 0.1, 0.1});
    robot->AddChild(base);

    // Joint A: Position drive at q0=0.6, v0=0.0 => equilibrium effort == 0.0 N*m
    auto* arm_a = Object::New<Link3D>();
    arm_a->SetName("arm_a");
    arm_a->SetStableId("arm_a");
    arm_a->SetPosition({0.4, 0.0, 0.0});
    arm_a->SetHasInertial(true);
    arm_a->SetMass(1.5);
    arm_a->SetInertiaDiagonal({0.05, 0.05, 0.05});
    base->AddChild(arm_a);

    auto* joint_a = Object::New<Joint3D>();
    joint_a->SetName("joint_a");
    joint_a->SetStableId("joint_a");
    joint_a->SetJointType(JointType::Revolute);
    joint_a->SetParentLink("base");
    joint_a->SetChildLink("arm_a");
    joint_a->SetAxis({0.0, 1.0, 0.0});
    joint_a->SetLowerLimit(-3.14);
    joint_a->SetUpperLimit(3.14);
    joint_a->SetDriveMode(JointDriveMode::Position);
    joint_a->SetDriveStiffness(200.0);
    joint_a->SetDriveDamping(15.0);
    joint_a->SetEffortLimit(50.0);
    joint_a->SetJointReferencePosition(0.0);
    joint_a->SetInitialPosition(0.6);
    joint_a->SetInitialVelocity(0.0);
    arm_a->AddChild(joint_a);

    // Joint B: Position drive at q0=0.4, v0=2.0, kv=15 => legitimate non-zero damping effort == -30.0 N*m
    auto* arm_b = Object::New<Link3D>();
    arm_b->SetName("arm_b");
    arm_b->SetStableId("arm_b");
    arm_b->SetPosition({-0.4, 0.0, 0.0});
    arm_b->SetHasInertial(true);
    arm_b->SetMass(1.5);
    arm_b->SetInertiaDiagonal({0.05, 0.05, 0.05});
    base->AddChild(arm_b);

    auto* joint_b = Object::New<Joint3D>();
    joint_b->SetName("joint_b");
    joint_b->SetStableId("joint_b");
    joint_b->SetJointType(JointType::Revolute);
    joint_b->SetParentLink("base");
    joint_b->SetChildLink("arm_b");
    joint_b->SetAxis({0.0, 1.0, 0.0});
    joint_b->SetLowerLimit(-3.14);
    joint_b->SetUpperLimit(3.14);
    joint_b->SetDriveMode(JointDriveMode::Position);
    joint_b->SetDriveStiffness(200.0);
    joint_b->SetDriveDamping(15.0);
    joint_b->SetEffortLimit(50.0);
    joint_b->SetJointReferencePosition(0.0);
    joint_b->SetInitialPosition(0.4);
    joint_b->SetInitialVelocity(2.0);
    arm_b->AddChild(joint_b);

    auto* imu_a = Object::New<IMUSensor3D>();
    imu_a->SetName("imu_a");
    imu_a->SetStableId("imu_a");
    arm_a->AddChild(imu_a);

    return root;
}

Node3D* CreateMultiSensorNoisyFixture() {
    auto* root = Object::New<Node3D>();
    root->SetName("NoisySensorFixture");
    root->SetStableId("noisy_sensor_fixture");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(0.01);
    ps->SetGravity({0.0, 0.0, -9.81});
    root->AddChild(ps);

    auto* terrain = Object::New<Terrain3D>();
    terrain->SetName("ground");
    terrain->SetStableId("ground");
    terrain->AddBox({0.0, 0.0, -0.1}, {4.0, 4.0, 0.2});
    root->AddChild(terrain);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("sensor_bot");
    robot->SetStableId("sensor_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base");
    base->SetStableId("base");
    base->SetPosition({0.0, 0.0, 1.0});
    base->SetHasInertial(true);
    base->SetMass(2.0);
    base->SetInertiaDiagonal({0.05, 0.05, 0.05});
    robot->AddChild(base);

    auto* free_joint = Object::New<Joint3D>();
    free_joint->SetName("root_free");
    free_joint->SetStableId("root_free");
    free_joint->SetJointType(JointType::Floating);
    free_joint->SetChildLink("base");
    base->AddChild(free_joint);

    auto make_noise = [](int seed) {
        auto noise = MakeRef<SensorNoiseModel>();
        noise->SetWhiteNoiseStddev(0.01);
        noise->SetBiasMean(0.02);
        noise->SetBiasStddev(0.005);
        noise->SetRandomWalkStddev(0.08);
        noise->SetSeedOffset(seed);
        return noise;
    };

    auto* imu = Object::New<IMUSensor3D>();
    imu->SetName("imu");
    imu->SetStableId("imu");
    imu->SetNoiseModel(make_noise(11));
    base->AddChild(imu);

    auto* angmom = Object::New<AngularMomentumSensor3D>();
    angmom->SetName("angmom");
    angmom->SetStableId("angmom");
    angmom->SetNoiseModel(make_noise(13));
    base->AddChild(angmom);

    auto* contact = Object::New<ContactSensor3D>();
    contact->SetName("contact");
    contact->SetStableId("contact");
    contact->SetRadius(0.05);
    contact->SetMinThreshold(0.5);
    contact->SetMaxThreshold(100.0);
    base->AddChild(contact);

    auto* height = Object::New<TerrainHeightSensor3D>();
    height->SetName("height");
    height->SetStableId("height");
    height->SetSampleOffsets({{0.0, 0.0, 0.0}});
    height->SetMaxDistance(3.0);
    height->SetNoiseModel(make_noise(17));
    base->AddChild(height);

    auto* loose_ray = Object::New<RayCastSensor3D>();
    loose_ray->SetName("loose_ray");
    loose_ray->SetStableId("loose_ray");
    loose_ray->SetPosition({0.5, 0.0, 1.0});
    loose_ray->SetSampleOffsets({{0.0, 0.0, 0.0}});
    loose_ray->SetRayDirection({0.0, 0.0, -1.0});
    loose_ray->SetMaxDistance(3.0);
    loose_ray->SetNoiseModel(make_noise(23));
    root->AddChild(loose_ray);

    return root;
}

Node3D* CreateSpringAccelerometerFixture(double dt = 0.01, double decimated_period = 0.02) {
    auto* root = Object::New<Node3D>();
    root->SetName("SpringAccelFixture");
    root->SetStableId("spring_accel_fixture");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(dt);
    ps->SetGravity(Vector3::Zero());
    ps->SetIntegrator(PhysicsIntegratorType::Euler);
    root->AddChild(ps);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("spring_bot");
    robot->SetStableId("spring_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base");
    base->SetStableId("base");
    base->SetHasInertial(true);
    base->SetMass(10.0);
    base->SetInertiaDiagonal({1.0, 1.0, 1.0});
    robot->AddChild(base);

    auto* mass_link = Object::New<Link3D>();
    mass_link->SetName("mass");
    mass_link->SetStableId("mass");
    mass_link->SetHasInertial(true);
    mass_link->SetMass(1.0);
    mass_link->SetInertiaDiagonal({1.0, 1.0, 1.0});
    base->AddChild(mass_link);

    auto* slide = Object::New<Joint3D>();
    slide->SetName("slide_x");
    slide->SetStableId("slide_x");
    slide->SetJointType(JointType::Prismatic);
    slide->SetParentLink("base");
    slide->SetChildLink("mass");
    slide->SetAxis({1.0, 0.0, 0.0});
    slide->SetLowerLimit(-5.0);
    slide->SetUpperLimit(5.0);
    slide->SetDriveMode(JointDriveMode::Position);
    slide->SetDriveStiffness(100.0);
    slide->SetDriveDamping(0.0);
    slide->SetEffortLimit(1000.0);
    slide->SetJointReferencePosition(0.0);
    slide->SetInitialPosition(1.0);
    slide->SetInitialVelocity(0.0);
    mass_link->AddChild(slide);

    auto* imu = Object::New<IMUSensor3D>();
    imu->SetName("mass_imu");
    imu->SetStableId("mass_imu");
    mass_link->AddChild(imu);

    auto* imu_decimated = Object::New<IMUSensor3D>();
    imu_decimated->SetName("mass_imu_decimated");
    imu_decimated->SetStableId("mass_imu_decimated");
    imu_decimated->SetSensorPeriod(decimated_period);
    mass_link->AddChild(imu_decimated);

    return root;
}

Node3D* CreateFloatingBoxFixture() {
    auto* root = Object::New<Node3D>();
    root->SetName("FloatingBoxFixture");
    root->SetStableId("floating_box_fixture");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(0.01);
    ps->SetGravity(Vector3::Zero());
    ps->SetIntegrator(PhysicsIntegratorType::Euler);
    root->AddChild(ps);

    auto* box = Object::New<RigidBody3D>();
    box->SetName("box");
    box->SetStableId("box");
    box->SetPosition({0.0, 0.0, 1.0});
    box->SetMass(1.0);
    box->SetInertiaDiagonal({0.1, 0.1, 0.1});
    auto* col = Object::New<CollisionShape3D>();
    col->SetName("col");
    col->SetStableId("col");
    auto shape = MakeRef<BoxShape3D>();
    shape->SetSize({0.2, 0.2, 0.2});
    col->SetShape(shape);
    box->AddChild(col);
    root->AddChild(box);

    return root;
}

Node3D* CreateContactThresholdFixture() {
    auto* root = Object::New<Node3D>();
    root->SetName("ContactThresholdFixture");
    root->SetStableId("contact_threshold_fixture");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(0.002);
    ps->SetGravity({0.0, 0.0, -9.81});
    root->AddChild(ps);

    auto* floor = Object::New<CollisionShape3D>();
    floor->SetName("floor");
    floor->SetStableId("floor");
    floor->SetPosition({0.0, 0.0, -0.05});
    auto floor_box = MakeRef<BoxShape3D>();
    floor_box->SetSize({4.0, 4.0, 0.1});
    floor->SetShape(floor_box);
    root->AddChild(floor);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("block_bot");
    robot->SetStableId("block_bot");
    root->AddChild(robot);

    auto* block = Object::New<Link3D>();
    block->SetName("block");
    block->SetStableId("block");
    block->SetPosition({0.0, 0.0, 0.10});
    block->SetHasInertial(true);
    block->SetMass(1.0);
    block->SetInertiaDiagonal({0.02, 0.02, 0.02});
    auto* block_col = Object::New<CollisionShape3D>();
    block_col->SetName("block_col");
    block_col->SetStableId("block_col");
    auto block_box = MakeRef<BoxShape3D>();
    block_box->SetSize({0.2, 0.2, 0.2});
    block_col->SetShape(block_box);
    block->AddChild(block_col);

    auto* free_joint = Object::New<Joint3D>();
    free_joint->SetName("block_free");
    free_joint->SetStableId("block_free");
    free_joint->SetJointType(JointType::Floating);
    free_joint->SetChildLink("block");
    block->AddChild(free_joint);

    // Weight is ~9.81 N: low_thresh (2 N) passes, high_thresh (20 N) must clamp to 0.0 N.
    auto* low_thresh = Object::New<ContactSensor3D>();
    low_thresh->SetName("contact_low_thresh");
    low_thresh->SetStableId("contact_low_thresh");
    low_thresh->SetPosition({0.0, 0.0, -0.10});
    low_thresh->SetRadius(0.15);
    low_thresh->SetMinThreshold(2.0);
    low_thresh->SetMaxThreshold(100.0);
    block->AddChild(low_thresh);

    auto* high_thresh = Object::New<ContactSensor3D>();
    high_thresh->SetName("contact_high_thresh");
    high_thresh->SetStableId("contact_high_thresh");
    high_thresh->SetPosition({0.0, 0.0, -0.10});
    high_thresh->SetRadius(0.15);
    high_thresh->SetMinThreshold(20.0);
    high_thresh->SetMaxThreshold(100.0);
    block->AddChild(high_thresh);

    robot->AddChild(block);
    return root;
}

} // namespace

TEST(TestSensorTimingAndResetIsolation, live_vs_bundle_initial_ctrl_and_dynamics_reference_parity) {
#ifdef GOBOT_HAS_MUJOCO
    SceneInitGuard init_guard;
    TempDirGuard tmp("ctrl_parity");
    Node3D* root = CreateTwoJointCtrlFixture();

    std::string export_error;
    ASSERT_TRUE(ExportSceneBundle(root, tmp.dir, &export_error)) << export_error;

    PhysicsServer physics_server;
    Ref<PhysicsWorld> live_world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(live_world, root)) << live_world->GetLastError();
    ASSERT_TRUE(live_world->ConfigureEnvironmentBatch(2)) << live_world->GetLastError();

    SceneBundleRuntime bundle_rt;
    SceneBundleRuntimeLoadOptions opts;
    opts.allow_f32_preview = false;
    const auto load_res = bundle_rt.Load(tmp.dir.string(), opts);
    ASSERT_TRUE(load_res.ok) << load_res.error;

    auto verify_t0 = [&](const PhysicsSceneState& st,
                         const PhysicsGeneralizedState& gen,
                         const PhysicsGeneralizedState& ref_bundle_gen,
                         const BundleRuntimeObservation& ref_bundle_obs,
                         const std::string& label) {
        SCOPED_TRACE(label);
        EXPECT_EQ(st.physics_tick, 0u);
        EXPECT_DOUBLE_EQ(st.simulation_time_s, 0.0);
        EXPECT_FALSE(st.has_step_interval);
        EXPECT_DOUBLE_EQ(st.dynamics_interval_start_time_s, 0.0);
        EXPECT_DOUBLE_EQ(st.dynamics_interval_end_time_s, 0.0);

        ASSERT_EQ(gen.ctrl.size(), ref_bundle_gen.ctrl.size());
        for (std::size_t i = 0; i < gen.ctrl.size(); ++i) {
            EXPECT_DOUBLE_EQ(gen.ctrl[i], ref_bundle_gen.ctrl[i]) << "ctrl[" << i << "]";
        }
        ASSERT_EQ(st.robots[0].joints.size(), 2u);
        ASSERT_EQ(ref_bundle_obs.robots[0].joints.size(), 2u);

        // Joint A: q0=0.6, v0=0.0, ctrl=0.6 -> exact analytical effort = 0.0 N*m
        EXPECT_NEAR(st.robots[0].joints[0].effort, 0.0, 1e-12);
        EXPECT_NEAR(ref_bundle_obs.robots[0].joints[0].effort, 0.0, 1e-12);

        // Joint B: q0=0.4, v0=2.0, ctrl=0.4, kv=15 -> legitimate non-zero damping effort = -30.0 N*m
        EXPECT_NEAR(st.robots[0].joints[1].effort, -30.0, 1e-9);
        EXPECT_NEAR(ref_bundle_obs.robots[0].joints[1].effort, -30.0, 1e-9);
        EXPECT_NEAR(st.robots[0].joints[1].effort, ref_bundle_obs.robots[0].joints[1].effort, 1e-12);

        ASSERT_EQ(gen.qacc.size(), ref_bundle_gen.qacc.size());
        for (std::size_t i = 0; i < gen.qacc.size(); ++i) {
            EXPECT_NEAR(gen.qacc[i], ref_bundle_gen.qacc[i], 1e-12) << "qacc[" << i << "]";
        }
    };

    PhysicsGeneralizedState live_gen0;
    PhysicsGeneralizedState bundle_gen;
    ASSERT_TRUE(live_world->QueryGeneralizedState(&live_gen0, 0));
    ASSERT_TRUE(bundle_rt.QueryGeneralizedState(&bundle_gen));
    const BundleRuntimeObservation bundle_obs = bundle_rt.GetObservation();

    verify_t0(live_world->GetSceneState(), live_gen0, bundle_gen, bundle_obs, "Build env 0");

    // Step and then verify Reset() and ResetEnvironment(1) restore identical t=0 ctrl/effort/qacc.
    ASSERT_TRUE(live_world->SetEnvironmentJointControl(0, "ctrl_bot", "joint_a", PhysicsJointControlMode::Position, -0.5));
    ASSERT_TRUE(live_world->SetEnvironmentJointControl(1, "ctrl_bot", "joint_a", PhysicsJointControlMode::Position, 1.1));
    ASSERT_TRUE(live_world->StepEnvironmentBatch(0.002, 5, 2));

    live_world->Reset();
    ASSERT_TRUE(live_world->ResetEnvironment(1));
    PhysicsGeneralizedState reset_gen0;
    PhysicsGeneralizedState reset_gen1;
    ASSERT_TRUE(live_world->QueryGeneralizedState(&reset_gen0, 0));
    ASSERT_TRUE(live_world->QueryGeneralizedState(&reset_gen1, 1));
    verify_t0(live_world->GetSceneState(), reset_gen0, bundle_gen, bundle_obs, "Reset env 0");
    verify_t0(*live_world->GetEnvironmentState(1), reset_gen1, bundle_gen, bundle_obs, "ResetEnvironment(1)");

    Object::Delete(root);
#else
    GTEST_SKIP() << "MuJoCo backend unavailable";
#endif
}

TEST(TestSensorTimingAndResetIsolation, initial_single_sample_zero_elapsed_random_walk_and_reset_determinism) {
#ifdef GOBOT_HAS_MUJOCO
    SceneInitGuard init_guard;
    Node3D* root = CreateMultiSensorNoisyFixture();

    PhysicsServer physics_server;
    Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, root, /*zero_default_gains=*/true)) << world->GetLastError();

    auto check_initial_t0 = [](const PhysicsSceneState& st, const std::string& label) {
        SCOPED_TRACE(label);
        EXPECT_EQ(st.physics_tick, 0u);
        EXPECT_DOUBLE_EQ(st.simulation_time_s, 0.0);
        EXPECT_FALSE(st.has_step_interval);
        ASSERT_EQ(st.robots.size(), 1u);
        ASSERT_EQ(st.robots[0].sensors.size(), 4u);
        for (const PhysicsSensorState& s : st.robots[0].sensors) {
            EXPECT_EQ(s.sample_count, 1u) << "sensor=" << s.sensor_name;
            EXPECT_EQ(s.sample_tick, 0u) << "sensor=" << s.sensor_name;
            EXPECT_DOUBLE_EQ(s.timestamp, 0.0) << "sensor=" << s.sensor_name;
            EXPECT_DOUBLE_EQ(s.sample_time_s, 0.0) << "sensor=" << s.sensor_name;
            EXPECT_TRUE(s.valid) << "sensor=" << s.sensor_name;
            EXPECT_DOUBLE_EQ(s.state_time_s, 0.0) << "sensor=" << s.sensor_name;
            EXPECT_DOUBLE_EQ(s.dynamics_interval_start_time_s, 0.0) << "sensor=" << s.sensor_name;
            EXPECT_DOUBLE_EQ(s.dynamics_interval_end_time_s, 0.0) << "sensor=" << s.sensor_name;
            for (std::size_t c = 0; c < s.noise_random_walk.size(); ++c) {
                EXPECT_DOUBLE_EQ(s.noise_random_walk[c], 0.0)
                        << "sensor=" << s.sensor_name << " ch=" << c;
            }
        }
        ASSERT_EQ(st.loose_sensors.size(), 1u);
        const PhysicsSensorState& loose = st.loose_sensors[0];
        EXPECT_EQ(loose.sample_count, 1u);
        EXPECT_EQ(loose.sample_tick, 0u);
        EXPECT_DOUBLE_EQ(loose.timestamp, 0.0);
        EXPECT_DOUBLE_EQ(loose.sample_time_s, 0.0);
        EXPECT_TRUE(loose.valid);
        for (double w : loose.noise_random_walk) {
            EXPECT_DOUBLE_EQ(w, 0.0);
        }
    };

    const PhysicsSceneState build_t0 = world->GetSceneState();
    check_initial_t0(build_t0, "after Build()");

    // Verify explicit ResetLinkState teleport resamples (1 -> 2) with zero random-walk drift at dt=0.
    const Ref<PhysicsRuntimeCheckpoint> t0_ckpt = world->CaptureCheckpoint();
    ASSERT_TRUE(t0_ckpt.IsValid());
    ASSERT_TRUE(world->ResetLinkState("sensor_bot", "base", {0.0, 0.0, 1.4}));
    {
        const PhysicsSceneState& teleported = world->GetSceneState();
        EXPECT_EQ(teleported.robots[0].sensors[0].sample_count, 2u);
        EXPECT_EQ(teleported.robots[0].sensors[3].sample_count, 2u);
        EXPECT_NE(teleported.robots[0].sensors[3].values[0], build_t0.robots[0].sensors[3].values[0]);
        for (double w : teleported.robots[0].sensors[0].noise_random_walk) {
            EXPECT_DOUBLE_EQ(w, 0.0);
        }
        for (double w : teleported.robots[0].sensors[3].noise_random_walk) {
            EXPECT_DOUBLE_EQ(w, 0.0);
        }
    }
    ASSERT_TRUE(world->RestoreCheckpoint(t0_ckpt));
    check_initial_t0(world->GetSceneState(), "after RestoreCheckpoint(t0)");

    // Run 3 consecutive episodes across Reset() and verify bit-exact sensor trajectories.
    std::vector<std::vector<double>> ep0_imu;
    std::vector<std::vector<double>> ep0_angmom;
    std::vector<std::vector<double>> ep0_height;
    std::vector<std::vector<double>> ep0_loose;
    for (int step = 0; step < 5; ++step) {
        ASSERT_TRUE(world->Step(0.01).completed);
        const PhysicsSceneState& st = world->GetSceneState();
        EXPECT_EQ(st.physics_tick, static_cast<std::uint64_t>(step + 1));
        EXPECT_EQ(st.robots[0].sensors[0].sample_count, static_cast<std::uint64_t>(step + 2));
        EXPECT_EQ(st.robots[0].sensors[0].sample_tick, static_cast<std::uint64_t>(step + 1));
        ep0_imu.push_back(st.robots[0].sensors[0].values);
        ep0_angmom.push_back(st.robots[0].sensors[1].values);
        ep0_height.push_back(st.robots[0].sensors[3].values);
        ep0_loose.push_back(st.loose_sensors[0].values);
    }

    for (int episode = 1; episode <= 2; ++episode) {
        world->Reset();
        const PhysicsSceneState reset_t0 = world->GetSceneState();
        check_initial_t0(reset_t0, "after Reset() episode " + std::to_string(episode));
        EXPECT_EQ(reset_t0.robots[0].sensors[0].values, build_t0.robots[0].sensors[0].values);
        EXPECT_EQ(reset_t0.robots[0].sensors[1].values, build_t0.robots[0].sensors[1].values);
        EXPECT_EQ(reset_t0.robots[0].sensors[3].values, build_t0.robots[0].sensors[3].values);
        EXPECT_EQ(reset_t0.loose_sensors[0].values, build_t0.loose_sensors[0].values);

        for (int step = 0; step < 5; ++step) {
            ASSERT_TRUE(world->Step(0.01).completed);
            const PhysicsSceneState& st = world->GetSceneState();
            EXPECT_EQ(st.robots[0].sensors[0].values, ep0_imu[step]) << "ep=" << episode << " step=" << step;
            EXPECT_EQ(st.robots[0].sensors[1].values, ep0_angmom[step]) << "ep=" << episode << " step=" << step;
            EXPECT_EQ(st.robots[0].sensors[3].values, ep0_height[step]) << "ep=" << episode << " step=" << step;
            EXPECT_EQ(st.loose_sensors[0].values, ep0_loose[step]) << "ep=" << episode << " step=" << step;
        }
    }

    // Also verify ConfigureEnvironmentBatch(2) + ResetEnvironment(1) yields single initial sample.
    ASSERT_TRUE(world->ConfigureEnvironmentBatch(2));
    check_initial_t0(*world->GetEnvironmentState(0), "batch env 0");
    check_initial_t0(*world->GetEnvironmentState(1), "batch env 1");
    ASSERT_TRUE(world->StepEnvironmentBatch(0.01, 3, 2));
    ASSERT_TRUE(world->ResetEnvironment(1));
    check_initial_t0(*world->GetEnvironmentState(1), "after ResetEnvironment(1)");
    EXPECT_EQ(world->GetEnvironmentState(0)->physics_tick, 3u);

    Object::Delete(root);
#else
    GTEST_SKIP() << "MuJoCo backend unavailable";
#endif
}

TEST(TestSensorTimingAndResetIsolation, spring_accelerometer_state_vs_interval_timing_contract) {
#ifdef GOBOT_HAS_MUJOCO
    SceneInitGuard init_guard;
    Node3D* root = CreateSpringAccelerometerFixture(0.01, 0.02);

    PhysicsServer physics_server;
    Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, root, /*zero_default_gains=*/true)) << world->GetLastError();

    // At t=0.00 (Build): authoritative ctrl == 1.0 -> equilibrium acceleration == 0.0, instantaneous forward [0, 0].
    {
        const PhysicsSceneState& s0 = world->GetSceneState();
        EXPECT_EQ(s0.physics_tick, 0u);
        EXPECT_DOUBLE_EQ(s0.simulation_time_s, 0.0);
        EXPECT_FALSE(s0.has_step_interval);
        const PhysicsSensorState& imu0 = s0.robots[0].sensors[0];
        const PhysicsSensorState& dec0 = s0.robots[0].sensors[1];
        EXPECT_EQ(imu0.timing_domain, PhysicsSensorTimingDomain::MixedStateAndStepDynamics);
        EXPECT_EQ(imu0.sample_count, 1u);
        EXPECT_EQ(imu0.sample_tick, 0u);
        EXPECT_DOUBLE_EQ(imu0.sample_time_s, 0.0);
        EXPECT_DOUBLE_EQ(imu0.state_time_s, 0.0);
        EXPECT_DOUBLE_EQ(imu0.dynamics_interval_start_time_s, 0.0);
        EXPECT_DOUBLE_EQ(imu0.dynamics_interval_end_time_s, 0.0);
        EXPECT_NEAR(imu0.values[10], 0.0, 1e-12);
        EXPECT_EQ(dec0.sample_count, 1u);
        EXPECT_EQ(dec0.sample_tick, 0u);
    }

    // Command spring equilibrium target to 0.0 so F = -100 * x on m = 1 kg.
    ASSERT_TRUE(world->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Position, 0.0));

    // Step 1: [0.00, 0.01] under Euler integration.
    ASSERT_TRUE(world->Step(0.01).completed);
    const PhysicsSceneState& s1 = world->GetSceneState();
    const double x1 = s1.robots[0].joints[0].position;
    const double v1 = s1.robots[0].joints[0].velocity;
    const PhysicsSensorState& imu1 = s1.robots[0].sensors[0];
    const PhysicsSensorState& dec1 = s1.robots[0].sensors[1];

    // Scene clock & dynamics interval contract:
    EXPECT_EQ(s1.physics_tick, 1u);
    EXPECT_NEAR(s1.simulation_time_s, 0.01, 1e-12);
    EXPECT_TRUE(s1.has_step_interval);
    EXPECT_NEAR(s1.dynamics_interval_start_time_s, 0.0, 1e-12);
    EXPECT_NEAR(s1.dynamics_interval_end_time_s, 0.01, 1e-12);

    // State at t=0.01: x1 = 0.99 m, v1 = -1.0 m/s, velocimeter = -1.0 m/s.
    EXPECT_NEAR(x1, 0.99, 1e-12);
    EXPECT_NEAR(v1, -1.0, 1e-12);
    EXPECT_EQ(imu1.timing_domain, PhysicsSensorTimingDomain::MixedStateAndStepDynamics);
    EXPECT_EQ(imu1.sample_count, 2u);
    EXPECT_EQ(imu1.sample_tick, 1u);
    EXPECT_NEAR(imu1.sample_time_s, 0.01, 1e-12);
    EXPECT_NEAR(imu1.timestamp, 0.01, 1e-12);
    EXPECT_NEAR(imu1.state_time_s, 0.01, 1e-12);
    EXPECT_NEAR(imu1.dynamics_interval_start_time_s, 0.0, 1e-12);
    EXPECT_NEAR(imu1.dynamics_interval_end_time_s, 0.01, 1e-12);
    EXPECT_NEAR(imu1.values[7], -1.0, 1e-12);
    // Completed-step interval [0.00, 0.01] acceleration = (v1 - v0)/dt = -100.0 m/s^2,
    // NOT instantaneous mj_forward at x1=0.99 (-99.0 m/s^2).
    EXPECT_NEAR(imu1.values[10], -100.0, 1e-12);

    // Decimated IMU (period=0.02 s) MUST hold its t=0 sample completely unchanged on tick 1 (t=0.01)!
    EXPECT_EQ(dec1.sample_count, 1u);
    EXPECT_EQ(dec1.sample_tick, 0u);
    EXPECT_DOUBLE_EQ(dec1.sample_time_s, 0.0);
    EXPECT_DOUBLE_EQ(dec1.state_time_s, 0.0);
    EXPECT_DOUBLE_EQ(dec1.dynamics_interval_start_time_s, 0.0);
    EXPECT_DOUBLE_EQ(dec1.dynamics_interval_end_time_s, 0.0);
    EXPECT_NEAR(dec1.values[7], 0.0, 1e-12);
    EXPECT_NEAR(dec1.values[10], 0.0, 1e-12);

    // Independent MuJoCo reference at (x1=0.99, v1=-1.0, ctrl=0.0) confirms instantaneous mj_forward = -99.0 m/s^2.
    const char* ref_xml = R"(
<mujoco>
  <option timestep="0.01" gravity="0 0 0" integrator="Euler"/>
  <worldbody>
    <body name="mass">
      <joint name="slide_x" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <site name="imu_site" pos="0 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="slide_x_position" joint="slide_x" kp="100"/>
  </actuator>
  <sensor>
    <accelerometer name="acc" site="imu_site"/>
  </sensor>
</mujoco>)";
    char err[256] = {};
    mjSpec* spec = mj_parseXMLString(ref_xml, nullptr, err, sizeof(err));
    ASSERT_NE(spec, nullptr) << err;
    mjModel* m = mj_compile(spec, nullptr);
    ASSERT_NE(m, nullptr);
    mjData* d = mj_makeData(m);
    ASSERT_NE(d, nullptr);
    d->qpos[0] = x1;
    d->qvel[0] = v1;
    d->ctrl[0] = 0.0;
    mj_forward(m, d);
    EXPECT_NEAR(d->sensordata[0], -99.0, 1e-12);
    EXPECT_GT(std::abs(imu1.values[10] - d->sensordata[0]), 0.99);
    mj_deleteData(d);
    mj_deleteModel(m);
    mj_deleteSpec(spec);

    // Step 2: [0.01, 0.02] -> decimated IMU now fires at tick 2 (t=0.02), reading v2=-1.99 and a([0.01,0.02])=-99.0!
    ASSERT_TRUE(world->Step(0.01).completed);
    const PhysicsSceneState& s2 = world->GetSceneState();
    const PhysicsSensorState& imu2 = s2.robots[0].sensors[0];
    const PhysicsSensorState& dec2 = s2.robots[0].sensors[1];
    EXPECT_EQ(s2.physics_tick, 2u);
    EXPECT_NEAR(s2.robots[0].joints[0].position, 0.9701, 1e-12);
    EXPECT_NEAR(s2.robots[0].joints[0].velocity, -1.99, 1e-12);
    EXPECT_NEAR(imu2.values[7], -1.99, 1e-12);
    EXPECT_NEAR(imu2.values[10], -99.0, 1e-12);
    EXPECT_NEAR(imu2.dynamics_interval_start_time_s, 0.01, 1e-12);
    EXPECT_NEAR(imu2.dynamics_interval_end_time_s, 0.02, 1e-12);

    EXPECT_EQ(dec2.sample_count, 2u);
    EXPECT_EQ(dec2.sample_tick, 2u);
    EXPECT_NEAR(dec2.sample_time_s, 0.02, 1e-12);
    EXPECT_NEAR(dec2.state_time_s, 0.02, 1e-12);
    EXPECT_NEAR(dec2.dynamics_interval_start_time_s, 0.01, 1e-12);
    EXPECT_NEAR(dec2.dynamics_interval_end_time_s, 0.02, 1e-12);
    EXPECT_NEAR(dec2.values[7], -1.99, 1e-12);
    EXPECT_NEAR(dec2.values[10], -99.0, 1e-12);

    Object::Delete(root);

    // High-frequency sensor_period tolerance check (old CMP_EPSILON=1e-5 triggered early at 0.000495 s!).
    Node3D* hf_root = CreateSpringAccelerometerFixture(0.000495, 0.0005);
    Ref<PhysicsWorld> hf_world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(hf_world, hf_root)) << hf_world->GetLastError();
    ASSERT_TRUE(hf_world->Step(0.000495).completed);
    // t = 0.000495 < 0.0005: decimated sensor MUST NOT fire prematurely!
    EXPECT_EQ(hf_world->GetSceneState().robots[0].sensors[1].sample_count, 1u);
    ASSERT_TRUE(hf_world->Step(0.000005).completed);
    // t = 0.000500 == 0.0005: decimated sensor fires on exact boundary!
    EXPECT_EQ(hf_world->GetSceneState().robots[0].sensors[1].sample_count, 2u);
    Object::Delete(hf_root);
#else
    GTEST_SKIP() << "MuJoCo backend unavailable";
#endif
}

TEST(TestSensorTimingAndResetIsolation, contact_sensor_min_threshold_and_interval_workspace_preserved) {
#ifdef GOBOT_HAS_MUJOCO
    SceneInitGuard init_guard;
    Node3D* root = CreateContactThresholdFixture();

    PhysicsServer physics_server;
    Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(world, root, /*zero_default_gains=*/true)) << world->GetLastError();

    for (int i = 0; i < 40; ++i) {
        ASSERT_TRUE(world->Step(0.002).completed);
    }

    const PhysicsSceneState& st = world->GetSceneState();
    EXPECT_EQ(st.physics_tick, 40u);
    EXPECT_TRUE(st.has_step_interval);
    EXPECT_NEAR(st.dynamics_interval_start_time_s, 39 * 0.002, 1e-12);
    EXPECT_NEAR(st.dynamics_interval_end_time_s, 40 * 0.002, 1e-12);
    ASSERT_FALSE(st.contacts.empty());

    ASSERT_EQ(st.robots[0].sensors.size(), 2u);
    const PhysicsSensorState& low_thresh = st.robots[0].sensors[0];
    const PhysicsSensorState& high_thresh = st.robots[0].sensors[1];

    EXPECT_EQ(low_thresh.timing_domain, PhysicsSensorTimingDomain::CompletedStepInterval);
    EXPECT_NEAR(low_thresh.dynamics_interval_start_time_s, 39 * 0.002, 1e-12);
    EXPECT_NEAR(low_thresh.dynamics_interval_end_time_s, 40 * 0.002, 1e-12);
    EXPECT_NEAR(low_thresh.values[0], 9.81, 0.5);

    // 9.81 N < min_threshold (20 N) => MUST be clamped to 0.0 N!
    EXPECT_EQ(high_thresh.timing_domain, PhysicsSensorTimingDomain::CompletedStepInterval);
    EXPECT_DOUBLE_EQ(high_thresh.values[0], 0.0);

    Object::Delete(root);
#else
    GTEST_SKIP() << "MuJoCo backend unavailable";
#endif
}

TEST(TestSensorTimingAndResetIsolation, multi_env_reset_environment_isolates_external_forces) {
#ifdef GOBOT_HAS_MUJOCO
    SceneInitGuard init_guard;
    Node3D* root = CreateFloatingBoxFixture();

    PhysicsServer physics_server;

    // Part A: Broadcast SetLinkExternalForce followed by ResetEnvironment(3) must clear ONLY env 3,
    // leaving envs 0, 1, 2 bit-exact with an untouched control world.
    {
        Ref<PhysicsWorld> test_world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        Ref<PhysicsWorld> ctrl_world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        ASSERT_TRUE(BuildWorldFromScene(test_world, root)) << test_world->GetLastError();
        ASSERT_TRUE(BuildWorldFromScene(ctrl_world, root)) << ctrl_world->GetLastError();
        ASSERT_TRUE(test_world->ConfigureEnvironmentBatch(4)) << test_world->GetLastError();
        ASSERT_TRUE(ctrl_world->ConfigureEnvironmentBatch(4)) << ctrl_world->GetLastError();

        ASSERT_TRUE(test_world->SetLinkExternalForce("box", "box", {0.0, 0.0, 1.0}, {10.0, 0.0, 0.0}));
        ASSERT_TRUE(ctrl_world->SetLinkExternalForce("box", "box", {0.0, 0.0, 1.0}, {10.0, 0.0, 0.0}));

        ASSERT_TRUE(test_world->StepEnvironmentBatch(0.01, 5, 2));
        ASSERT_TRUE(ctrl_world->StepEnvironmentBatch(0.01, 5, 2));

        // Reset ONLY environment 3 in test_world.
        ASSERT_TRUE(test_world->ResetEnvironment(3));

        // Step 5 more ticks on both worlds.
        ASSERT_TRUE(test_world->StepEnvironmentBatch(0.01, 5, 2));
        ASSERT_TRUE(ctrl_world->StepEnvironmentBatch(0.01, 5, 2));

        // Env 3 must remain stationary (its pre-reset external force must NOT be re-applied).
        const PhysicsSceneState* env3 = test_world->GetEnvironmentState(3);
        ASSERT_NE(env3, nullptr);
        EXPECT_NEAR(env3->robots[0].links[0].global_transform.translation().x(), 0.0, 1e-12);
        EXPECT_NEAR(env3->robots[0].links[0].linear_velocity.x(), 0.0, 1e-12);
        EXPECT_EQ(env3->physics_tick, 5u);

        // Envs 0, 1, 2 must be completely untouched and match ctrl_world bit-for-bit!
        for (std::size_t env = 0; env < 3; ++env) {
            const PhysicsSceneState* test_st = test_world->GetEnvironmentState(env);
            const PhysicsSceneState* ctrl_st = ctrl_world->GetEnvironmentState(env);
            ASSERT_NE(test_st, nullptr);
            ASSERT_NE(ctrl_st, nullptr);
            EXPECT_EQ(test_st->physics_tick, 10u) << "env=" << env;
            EXPECT_DOUBLE_EQ(test_st->robots[0].links[0].global_transform.translation().x(),
                             ctrl_st->robots[0].links[0].global_transform.translation().x())
                    << "env=" << env;
            EXPECT_DOUBLE_EQ(test_st->robots[0].links[0].linear_velocity.x(),
                             ctrl_st->robots[0].links[0].linear_velocity.x())
                    << "env=" << env;
            EXPECT_GT(test_st->robots[0].links[0].linear_velocity.x(), 0.5) << "env=" << env;
        }
    }

    // Part B: Per-environment SetEnvironmentLinkExternalForce / ClearEnvironmentExternalForces /
    // Reset() (env 0 only) / partial RestoreCheckpoint({2}) isolation!
    {
        Ref<PhysicsWorld> world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        ASSERT_TRUE(BuildWorldFromScene(world, root)) << world->GetLastError();
        ASSERT_TRUE(world->ConfigureEnvironmentBatch(4)) << world->GetLastError();

        const double forces_x[4] = {10.0, 20.0, -15.0, 30.0};
        for (std::size_t env = 0; env < 4; ++env) {
            ASSERT_TRUE(world->SetEnvironmentLinkExternalForce(
                    env, "box", "box", {0.0, 0.0, 1.0}, {forces_x[env], 0.0, 0.0}));
        }
        // Out-of-range environment index must fail cleanly.
        EXPECT_FALSE(world->SetEnvironmentLinkExternalForce(4, "box", "box", {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}));
        EXPECT_FALSE(world->ClearEnvironmentExternalForces(4));

        ASSERT_TRUE(world->StepEnvironmentBatch(0.01, 5, 2));
        for (std::size_t env = 0; env < 4; ++env) {
            EXPECT_NEAR(world->GetEnvironmentState(env)->robots[0].links[0].linear_velocity.x(),
                        forces_x[env] * 0.05,
                        1e-12)
                    << "env=" << env;
        }

        const Ref<PhysicsRuntimeCheckpoint> ckpt = world->CaptureCheckpoint();
        ASSERT_TRUE(ckpt.IsValid());

        // Clear env 1's force only; ResetEnvironment(0) resets env 0 only; step 5 more ticks.
        ASSERT_TRUE(world->ClearEnvironmentExternalForces(1));
        ASSERT_TRUE(world->ResetEnvironment(0)); // Resets env 0 only, must NOT touch env 1, 2, 3!
        ASSERT_TRUE(world->StepEnvironmentBatch(0.01, 5, 2));

        // Env 0: reset & zero force -> stays at vx == 0.0
        EXPECT_NEAR(world->GetEnvironmentState(0)->robots[0].links[0].linear_velocity.x(), 0.0, 1e-12);
        // Env 1: force cleared at tick 5 -> coasts at vx == 20 * 0.05 == 1.0
        EXPECT_NEAR(world->GetEnvironmentState(1)->robots[0].links[0].linear_velocity.x(), 1.0, 1e-12);
        // Env 2: untouched -> vx == -15 * 0.10 == -1.5
        EXPECT_NEAR(world->GetEnvironmentState(2)->robots[0].links[0].linear_velocity.x(), -1.5, 1e-12);
        // Env 3: untouched -> vx == 30 * 0.10 == 3.0
        EXPECT_NEAR(world->GetEnvironmentState(3)->robots[0].links[0].linear_velocity.x(), 3.0, 1e-12);

        // Now clear env 2's force, then partially restore ONLY env 2 from ckpt:
        // env 2 must recover BOTH its tick-5 state AND its -15 N force, while envs 0, 1, 3 stay untouched!
        ASSERT_TRUE(world->ClearEnvironmentExternalForces(2));
        ASSERT_TRUE(world->RestoreCheckpoint(ckpt, {2}));
        EXPECT_NEAR(world->GetEnvironmentState(0)->robots[0].links[0].linear_velocity.x(), 0.0, 1e-12);
        EXPECT_NEAR(world->GetEnvironmentState(1)->robots[0].links[0].linear_velocity.x(), 1.0, 1e-12);
        EXPECT_NEAR(world->GetEnvironmentState(2)->robots[0].links[0].linear_velocity.x(), -0.75, 1e-12);
        EXPECT_NEAR(world->GetEnvironmentState(3)->robots[0].links[0].linear_velocity.x(), 3.0, 1e-12);

        ASSERT_TRUE(world->StepEnvironment(2, 0.01));
        EXPECT_NEAR(world->GetEnvironmentState(2)->robots[0].links[0].linear_velocity.x(), -0.90, 1e-12);
        // Envs 0, 1, 3 unchanged by env 2 restore & step.
        EXPECT_NEAR(world->GetEnvironmentState(3)->robots[0].links[0].linear_velocity.x(), 3.0, 1e-12);

        // World-level Reset() resets ALL environments and clears external forces on every environment.
        world->Reset();
        for (std::size_t env = 0; env < 4; ++env) {
            EXPECT_EQ(world->GetEnvironmentState(env)->physics_tick, 0u) << "env=" << env;
            EXPECT_NEAR(world->GetEnvironmentState(env)->robots[0].links[0].linear_velocity.x(), 0.0, 1e-12)
                    << "env=" << env;
        }
        ASSERT_TRUE(world->StepEnvironmentBatch(0.01, 5, 2));
        for (std::size_t env = 0; env < 4; ++env) {
            EXPECT_EQ(world->GetEnvironmentState(env)->physics_tick, 5u) << "env=" << env;
            EXPECT_NEAR(world->GetEnvironmentState(env)->robots[0].links[0].linear_velocity.x(), 0.0, 1e-12)
                    << "env=" << env;
        }
    }

    Object::Delete(root);
#else
    GTEST_SKIP() << "MuJoCo backend unavailable";
#endif
}

TEST(TestSensorTimingAndResetIsolation, null_backend_advances_timestamp_and_simulation_server_clocks) {
    SceneInitGuard init_guard;
    Node3D* root = CreateMultiSensorNoisyFixture();

    // Part A: NullPhysicsWorld advances simulation_time_s, physics_tick, and sensor timestamps.
    {
        PhysicsServer physics_server;
        Ref<PhysicsWorld> null_world = physics_server.CreateWorld(PhysicsBackendType::Null);
        ASSERT_TRUE(BuildWorldFromScene(null_world, root)) << null_world->GetLastError();

        const PhysicsSceneState& s0 = null_world->GetSceneState();
        EXPECT_EQ(s0.physics_tick, 0u);
        EXPECT_DOUBLE_EQ(s0.simulation_time_s, 0.0);
        EXPECT_EQ(s0.robots[0].sensors[3].sample_count, 1u);
        EXPECT_EQ(s0.robots[0].sensors[3].sample_tick, 0u);

        // Zero-dt step must NOT advance tick or spuriously resample.
        ASSERT_TRUE(null_world->Step(0.0).completed);
        EXPECT_EQ(null_world->GetSceneState().physics_tick, 0u);
        EXPECT_EQ(null_world->GetSceneState().robots[0].sensors[3].sample_count, 1u);

        // Positive-dt step advances tick, timestamp, and resamples with real elapsed dt.
        ASSERT_TRUE(null_world->Step(0.01).completed);
        const PhysicsSceneState& s1 = null_world->GetSceneState();
        EXPECT_EQ(s1.physics_tick, 1u);
        EXPECT_NEAR(s1.simulation_time_s, 0.01, 1e-12);
        EXPECT_EQ(s1.robots[0].sensors[3].sample_count, 2u);
        EXPECT_EQ(s1.robots[0].sensors[3].sample_tick, 1u);
        EXPECT_NEAR(s1.robots[0].sensors[3].sample_time_s, 0.01, 1e-12);
        EXPECT_NEAR(s1.robots[0].sensors[3].timestamp, 0.01, 1e-12);
    }

    // Part B: SimulationServer sync + async episode_id, physics_tick, control_tick tracking.
    {
        SimulationServer sim(PhysicsBackendType::Null, false);
        sim.SetPaused(false);
        ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();
        auto f0 = sim.CaptureStateFrame();
        ASSERT_NE(f0, nullptr);
        EXPECT_EQ(f0->episode_id, 0u);
        EXPECT_EQ(f0->physics_tick, 0u);
        EXPECT_EQ(f0->control_tick, 0u);
        EXPECT_EQ(sim.GetEpisodeId(0), 0u);

        ASSERT_TRUE(sim.StepOnce());
        ASSERT_TRUE(sim.StepOnce());
        auto f2 = sim.CaptureStateFrame();
        ASSERT_NE(f2, nullptr);
        EXPECT_EQ(f2->episode_id, 0u);
        EXPECT_EQ(f2->physics_tick, 2u);
        EXPECT_EQ(f2->control_tick, 2u);
        EXPECT_EQ(f2->tick, 2u);

        ASSERT_TRUE(sim.Reset());
        auto f_reset = sim.CaptureStateFrame();
        ASSERT_NE(f_reset, nullptr);
        EXPECT_EQ(f_reset->episode_id, 1u);
        EXPECT_EQ(f_reset->physics_tick, 0u);
        EXPECT_EQ(f_reset->control_tick, 0u);
        EXPECT_EQ(sim.GetEpisodeId(0), 1u);
    }

#ifdef GOBOT_HAS_MUJOCO
    {
        SimulationServer async_sim(PhysicsBackendType::MuJoCoCpu, false);
        ASSERT_TRUE(async_sim.SetAsyncSteppingEnabled(true));
        async_sim.SetPaused(false);
        ASSERT_TRUE(async_sim.BuildWorldFromScene(root)) << async_sim.GetLastError();
        const auto wait_idle = [&](int max_iters = 400) {
            for (int i = 0; i < max_iters && async_sim.IsAsyncOperationPending(); ++i) {
                async_sim.AdvanceRealtime(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            async_sim.AdvanceRealtime(0.0);
        };
        wait_idle();
        ASSERT_TRUE(async_sim.IsWorldReady());
        auto af0 = async_sim.CaptureStateFrame();
        ASSERT_NE(af0, nullptr);
        EXPECT_EQ(af0->episode_id, 0u);
        EXPECT_EQ(af0->physics_tick, 0u);
        EXPECT_EQ(af0->control_tick, 0u);

        ASSERT_TRUE(async_sim.RequestStep());
        wait_idle();
        auto af1 = async_sim.CaptureStateFrame();
        ASSERT_NE(af1, nullptr);
        EXPECT_EQ(af1->episode_id, 0u);
        EXPECT_EQ(af1->physics_tick, 1u);
        EXPECT_EQ(af1->control_tick, 1u);

        ASSERT_TRUE(async_sim.Reset());
        wait_idle();
        auto af_reset = async_sim.CaptureStateFrame();
        ASSERT_NE(af_reset, nullptr);
        EXPECT_EQ(af_reset->episode_id, 1u);
        EXPECT_EQ(af_reset->physics_tick, 0u);
        EXPECT_EQ(af_reset->control_tick, 0u);
    }
#endif

    Object::Delete(root);
}

TEST(TestSensorTimingAndResetIsolation, batch_step_matches_single_step_and_segmented_sensors_noise_and_checkpoint) {
#ifdef GOBOT_HAS_MUJOCO
    SceneInitGuard init_guard;
    PhysicsServer physics_server;

    auto expect_sensor_exact = [](const PhysicsSensorState& actual,
                                  const PhysicsSensorState& expected,
                                  const std::string& label) {
        SCOPED_TRACE(label + " sensor=" + expected.sensor_name);
        EXPECT_EQ(actual.valid, expected.valid);
        EXPECT_EQ(actual.sample_count, expected.sample_count);
        EXPECT_EQ(actual.sample_tick, expected.sample_tick);
        EXPECT_DOUBLE_EQ(actual.timestamp, expected.timestamp);
        EXPECT_DOUBLE_EQ(actual.sample_time_s, expected.sample_time_s);
        EXPECT_EQ(actual.timing_domain, expected.timing_domain);
        EXPECT_DOUBLE_EQ(actual.state_time_s, expected.state_time_s);
        EXPECT_DOUBLE_EQ(actual.dynamics_interval_start_time_s, expected.dynamics_interval_start_time_s);
        EXPECT_DOUBLE_EQ(actual.dynamics_interval_end_time_s, expected.dynamics_interval_end_time_s);
        ASSERT_EQ(actual.values.size(), expected.values.size());
        for (std::size_t i = 0; i < expected.values.size(); ++i) {
            EXPECT_DOUBLE_EQ(actual.values[i], expected.values[i]) << "ch=" << i;
        }
        EXPECT_EQ(actual.noise_bias, expected.noise_bias);
        EXPECT_EQ(actual.noise_random_walk, expected.noise_random_walk);
        ASSERT_EQ(actual.hits.size(), expected.hits.size());
        for (std::size_t h = 0; h < expected.hits.size(); ++h) {
            EXPECT_EQ(actual.hits[h].hit, expected.hits[h].hit) << "hit=" << h;
            EXPECT_DOUBLE_EQ(actual.hits[h].distance, expected.hits[h].distance) << "hit=" << h;
        }
    };

    auto expect_scene_sensors_exact = [&](const PhysicsSceneState& actual,
                                          const PhysicsSceneState& expected,
                                          const std::string& label) {
        SCOPED_TRACE(label);
        EXPECT_EQ(actual.physics_tick, expected.physics_tick);
        EXPECT_DOUBLE_EQ(actual.simulation_time_s, expected.simulation_time_s);
        EXPECT_EQ(actual.has_step_interval, expected.has_step_interval);
        EXPECT_DOUBLE_EQ(actual.dynamics_interval_start_time_s, expected.dynamics_interval_start_time_s);
        EXPECT_DOUBLE_EQ(actual.dynamics_interval_end_time_s, expected.dynamics_interval_end_time_s);
        ASSERT_EQ(actual.robots.size(), expected.robots.size());
        for (std::size_t r = 0; r < expected.robots.size(); ++r) {
            ASSERT_EQ(actual.robots[r].sensors.size(), expected.robots[r].sensors.size());
            for (std::size_t s = 0; s < expected.robots[r].sensors.size(); ++s) {
                expect_sensor_exact(actual.robots[r].sensors[s], expected.robots[r].sensors[s], label);
            }
        }
        ASSERT_EQ(actual.loose_sensors.size(), expected.loose_sensors.size());
        for (std::size_t s = 0; s < expected.loose_sensors.size(); ++s) {
            expect_sensor_exact(actual.loose_sensors[s], expected.loose_sensors[s], label);
        }
    };

    // Part A: Spring accelerometer fixture (100 Hz + 50 Hz IMU) — 5x1 vs 1x5 vs 2+3 exact parity.
    {
        Node3D* root = CreateSpringAccelerometerFixture(0.01, 0.02);
        Ref<PhysicsWorld> w_5x1 = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        Ref<PhysicsWorld> w_1x5 = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        Ref<PhysicsWorld> w_2p3 = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        for (const auto& w : {w_5x1, w_1x5, w_2p3}) {
            ASSERT_TRUE(BuildWorldFromScene(w, root, /*zero_default_gains=*/true)) << w->GetLastError();
            ASSERT_TRUE(w->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Position, 0.0));
        }

        for (int i = 0; i < 5; ++i) {
            ASSERT_TRUE(w_5x1->Step(0.01).completed);
        }
        ASSERT_TRUE(w_1x5->StepEnvironmentBatch(0.01, 5, 1));
        ASSERT_TRUE(w_2p3->StepEnvironmentBatch(0.01, 2, 1));
        ASSERT_TRUE(w_2p3->StepEnvironmentBatch(0.01, 3, 1));

        const PhysicsSceneState& ref = w_5x1->GetSceneState();
        EXPECT_EQ(ref.physics_tick, 5u);
        EXPECT_EQ(ref.robots[0].sensors[0].sample_count, 6u);
        EXPECT_EQ(ref.robots[0].sensors[0].sample_tick, 5u);
        EXPECT_EQ(ref.robots[0].sensors[1].sample_count, 3u);
        EXPECT_EQ(ref.robots[0].sensors[1].sample_tick, 4u);
        EXPECT_NEAR(ref.robots[0].sensors[1].sample_time_s, 0.04, 1e-12);
        EXPECT_NEAR(ref.robots[0].sensors[1].dynamics_interval_start_time_s, 0.03, 1e-12);
        EXPECT_NEAR(ref.robots[0].sensors[1].dynamics_interval_end_time_s, 0.04, 1e-12);
        EXPECT_NE(ref.robots[0].sensors[1].values[7], ref.robots[0].sensors[0].values[7]);

        expect_scene_sensors_exact(w_1x5->GetSceneState(), ref, "spring 1x5 vs 5x1");
        expect_scene_sensors_exact(w_2p3->GetSceneState(), ref, "spring 2+3 vs 5x1");
        Object::Delete(root);
    }

    // Part B: Multi-env (4 envs, worker_count=4) noisy IMU + AngMom + Contact + decimated IMU +
    // TerrainHeight + decimated TerrainHeight + loose RayCast — 5x1 vs 1x5 vs 2+3 vs Checkpoint restore!
    {
        Node3D* root = CreateMultiSensorNoisyFixture();
        // Add a decimated 50 Hz IMU and decimated 50 Hz TerrainHeight with random walk noise.
        auto* bot = Object::PointerCastTo<Robot3D>(root->GetChild(2));
        ASSERT_NE(bot, nullptr);
        auto* base = Object::PointerCastTo<Link3D>(bot->GetChild(0));
        ASSERT_NE(base, nullptr);
        auto make_decimated_noise = [](int seed) {
            auto noise = MakeRef<SensorNoiseModel>();
            noise->SetWhiteNoiseStddev(0.015);
            noise->SetBiasMean(-0.01);
            noise->SetBiasStddev(0.004);
            noise->SetRandomWalkStddev(0.06);
            noise->SetSeedOffset(seed);
            return noise;
        };
        auto* imu_50hz = Object::New<IMUSensor3D>();
        imu_50hz->SetName("imu_50hz");
        imu_50hz->SetStableId("imu_50hz");
        imu_50hz->SetSensorPeriod(0.02);
        imu_50hz->SetNoiseModel(make_decimated_noise(31));
        base->AddChild(imu_50hz);

        auto* height_50hz = Object::New<TerrainHeightSensor3D>();
        height_50hz->SetName("height_50hz");
        height_50hz->SetStableId("height_50hz");
        height_50hz->SetSensorPeriod(0.02);
        height_50hz->SetSampleOffsets({{0.0, 0.0, 0.0}});
        height_50hz->SetMaxDistance(3.0);
        height_50hz->SetNoiseModel(make_decimated_noise(37));
        base->AddChild(height_50hz);

        constexpr std::size_t kEnvs = 4;
        Ref<PhysicsWorld> w_5x1 = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        Ref<PhysicsWorld> w_1x5 = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        Ref<PhysicsWorld> w_2p3 = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        for (const auto& w : {w_5x1, w_1x5, w_2p3}) {
            ASSERT_TRUE(BuildWorldFromScene(w, root, /*zero_default_gains=*/true)) << w->GetLastError();
            ASSERT_TRUE(w->ConfigureEnvironmentBatch(kEnvs)) << w->GetLastError();
            for (std::size_t env = 0; env < kEnvs; ++env) {
                ASSERT_TRUE(w->SetEnvironmentLinkExternalForce(
                        env, "sensor_bot", "base", {0.0, 0.0, 1.0}, {static_cast<RealType>(env) * 2.5, 0.0, 0.0}));
            }
        }

        for (int step = 0; step < 5; ++step) {
            for (std::size_t env = 0; env < kEnvs; ++env) {
                ASSERT_TRUE(w_5x1->StepEnvironment(env, 0.01));
            }
        }
        ASSERT_TRUE(w_1x5->StepEnvironmentBatch(0.01, 5, 4));
        ASSERT_TRUE(w_2p3->StepEnvironmentBatch(0.01, 2, 2));
        const Ref<PhysicsRuntimeCheckpoint> ckpt_tick2 = w_2p3->CaptureCheckpoint();
        ASSERT_TRUE(ckpt_tick2.IsValid());
        ASSERT_TRUE(w_2p3->StepEnvironmentBatch(0.01, 3, 4));

        for (std::size_t env = 0; env < kEnvs; ++env) {
            const PhysicsSceneState& ref_env = *w_5x1->GetEnvironmentState(env);
            expect_scene_sensors_exact(*w_1x5->GetEnvironmentState(env), ref_env,
                                       "multi-env 1x5 vs 5x1 env=" + std::to_string(env));
            expect_scene_sensors_exact(*w_2p3->GetEnvironmentState(env), ref_env,
                                       "multi-env 2+3 vs 5x1 env=" + std::to_string(env));
        }
        // Verify distinct environments received distinct random-walk noise streams & trajectories.
        EXPECT_NE(w_1x5->GetEnvironmentState(0)->robots[0].sensors[0].values,
                  w_1x5->GetEnvironmentState(1)->robots[0].sensors[0].values);
        EXPECT_NE(w_1x5->GetEnvironmentState(0)->robots[0].sensors[5].values,
                  w_1x5->GetEnvironmentState(2)->robots[0].sensors[5].values);

        // Restore tick-2 checkpoint and advance 3 ticks via BOTH 1x3 batch and 3x1 single steps.
        ASSERT_TRUE(w_2p3->RestoreCheckpoint(ckpt_tick2));
        ASSERT_TRUE(w_2p3->StepEnvironmentBatch(0.01, 3, 4));
        for (std::size_t env = 0; env < kEnvs; ++env) {
            expect_scene_sensors_exact(*w_2p3->GetEnvironmentState(env), *w_5x1->GetEnvironmentState(env),
                                       "ckpt->1x3 vs 5x1 env=" + std::to_string(env));
        }
        ASSERT_TRUE(w_2p3->RestoreCheckpoint(ckpt_tick2));
        for (int step = 0; step < 3; ++step) {
            for (std::size_t env = 0; env < kEnvs; ++env) {
                ASSERT_TRUE(w_2p3->StepEnvironment(env, 0.01));
            }
        }
        for (std::size_t env = 0; env < kEnvs; ++env) {
            expect_scene_sensors_exact(*w_2p3->GetEnvironmentState(env), *w_5x1->GetEnvironmentState(env),
                                       "ckpt->3x1 vs 5x1 env=" + std::to_string(env));
        }

        Object::Delete(root);
    }
#else
    GTEST_SKIP() << "MuJoCo backend unavailable";
#endif
}

TEST(TestSensorTimingAndResetIsolation, multi_env_reset_unifies_physics_state_server_clocks_episodes_and_checkpoint) {
#ifdef GOBOT_HAS_MUJOCO
    SceneInitGuard init_guard;
    Node3D* root = CreateFloatingBoxFixture();

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();
    ASSERT_TRUE(sim.ConfigureEnvironmentBatch(2)) << sim.GetLastError();

    ASSERT_TRUE(sim.GetWorld()->SetEnvironmentLinkExternalForce(0, "box", "box", {0.0, 0.0, 1.0}, {10.0, 0.0, 0.0}));
    ASSERT_TRUE(sim.GetWorld()->SetEnvironmentLinkExternalForce(1, "box", "box", {0.0, 0.0, 1.0}, {-15.0, 0.0, 0.0}));

    ASSERT_TRUE(sim.StepEnvironmentBatch(5, 1)) << sim.GetLastError();
    for (std::size_t env = 0; env < 2; ++env) {
        EXPECT_EQ(sim.GetEnvironmentState(env)->physics_tick, 5u);
        EXPECT_EQ(sim.GetEpisodeId(env), 0u);
    }

    // World-level sim.Reset() MUST reset ALL environments and increment EVERY environment's episode_id,
    // so physics state, clocks, episodes, and checkpoints never diverge!
    ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
    ASSERT_TRUE(sim.RequestCheckpoint()) << sim.GetLastError();
    const SimulationCheckpoint ckpt_after_reset = sim.GetCompletedCheckpoint();
    ASSERT_TRUE(ckpt_after_reset.physics.IsValid());
    ASSERT_EQ(ckpt_after_reset.environment_ticks.size(), 2u);
    ASSERT_EQ(ckpt_after_reset.environment_times.size(), 2u);
    ASSERT_EQ(ckpt_after_reset.environment_episodes.size(), 2u);
    for (std::size_t env = 0; env < 2; ++env) {
        EXPECT_EQ(sim.GetEnvironmentState(env)->physics_tick, 0u) << "env=" << env;
        EXPECT_DOUBLE_EQ(sim.GetEnvironmentState(env)->simulation_time_s, 0.0) << "env=" << env;
        EXPECT_EQ(ckpt_after_reset.environment_ticks[env], 0u) << "env=" << env;
        EXPECT_DOUBLE_EQ(ckpt_after_reset.environment_times[env], 0.0) << "env=" << env;
        EXPECT_EQ(sim.GetEpisodeId(env), 1u) << "env=" << env;
        EXPECT_EQ(ckpt_after_reset.environment_episodes[env], 1u) << "env=" << env;
        EXPECT_NEAR(sim.GetEnvironmentState(env)->robots[0].links[0].linear_velocity.x(), 0.0, 1e-12);
    }
    // External forces on BOTH envs must have been cleared by Reset().
    ASSERT_TRUE(sim.StepEnvironmentBatch(3, 1)) << sim.GetLastError();
    for (std::size_t env = 0; env < 2; ++env) {
        EXPECT_EQ(sim.GetEnvironmentState(env)->physics_tick, 3u) << "env=" << env;
        EXPECT_NEAR(sim.GetEnvironmentState(env)->robots[0].links[0].linear_velocity.x(), 0.0, 1e-12);
    }

    // ResetEnvironment(1) MUST reset ONLY env 1 (leaving env 0 at tick=3, ep=1) and checkpoint cleanly.
    ASSERT_TRUE(sim.GetWorld()->SetEnvironmentLinkExternalForce(0, "box", "box", {0.0, 0.0, 1.0}, {8.0, 0.0, 0.0}));
    ASSERT_TRUE(sim.GetWorld()->SetEnvironmentLinkExternalForce(1, "box", "box", {0.0, 0.0, 1.0}, {12.0, 0.0, 0.0}));
    ASSERT_TRUE(sim.StepEnvironmentBatch(2, 1)) << sim.GetLastError(); // env0=5, env1=5
    ASSERT_TRUE(sim.ResetEnvironment(1)) << sim.GetLastError();        // env0=5 ep=1, env1=0 ep=2
    ASSERT_TRUE(sim.RequestCheckpoint()) << sim.GetLastError();
    const SimulationCheckpoint ckpt_mixed = sim.GetCompletedCheckpoint();
    ASSERT_TRUE(ckpt_mixed.physics.IsValid());
    EXPECT_EQ(sim.GetEnvironmentState(0)->physics_tick, 5u);
    EXPECT_EQ(ckpt_mixed.environment_ticks[0], 5u);
    EXPECT_EQ(sim.GetEpisodeId(0), 1u);
    EXPECT_EQ(ckpt_mixed.environment_episodes[0], 1u);
    EXPECT_EQ(sim.GetEnvironmentState(1)->physics_tick, 0u);
    EXPECT_EQ(ckpt_mixed.environment_ticks[1], 0u);
    EXPECT_EQ(sim.GetEpisodeId(1), 2u);
    EXPECT_EQ(ckpt_mixed.environment_episodes[1], 2u);

    const double env0_vx_at_ckpt = sim.GetEnvironmentState(0)->robots[0].links[0].linear_velocity.x();
    EXPECT_GT(env0_vx_at_ckpt, 0.1);

    // Advance & Reset() everything, then RestoreCheckpoint(ckpt_mixed) and verify exact restoration!
    ASSERT_TRUE(sim.StepEnvironmentBatch(4, 1)) << sim.GetLastError();
    ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
    EXPECT_EQ(sim.GetEpisodeId(0), 2u);
    EXPECT_EQ(sim.GetEpisodeId(1), 3u);

    ASSERT_TRUE(sim.RequestRestoreCheckpoint(ckpt_mixed)) << sim.GetLastError();
    EXPECT_EQ(sim.GetEnvironmentState(0)->physics_tick, 5u);
    EXPECT_EQ(sim.GetEnvironmentState(1)->physics_tick, 0u);
    EXPECT_EQ(sim.GetEpisodeId(0), 1u);
    EXPECT_EQ(sim.GetEpisodeId(1), 2u);
    EXPECT_DOUBLE_EQ(sim.GetEnvironmentState(0)->robots[0].links[0].linear_velocity.x(), env0_vx_at_ckpt);
    EXPECT_DOUBLE_EQ(sim.GetEnvironmentState(1)->robots[0].links[0].linear_velocity.x(), 0.0);

    ASSERT_TRUE(sim.RequestCheckpoint()) << sim.GetLastError();
    const SimulationCheckpoint ckpt_reverified = sim.GetCompletedCheckpoint();
    EXPECT_EQ(ckpt_reverified.environment_ticks[0], 5u);
    EXPECT_EQ(ckpt_reverified.environment_ticks[1], 0u);
    EXPECT_EQ(ckpt_reverified.environment_episodes[0], 1u);
    EXPECT_EQ(ckpt_reverified.environment_episodes[1], 2u);

    Object::Delete(root);
#else
    GTEST_SKIP() << "MuJoCo backend unavailable";
#endif
}

TEST(TestSensorTimingAndResetIsolation, sensor_validity_contract_for_unsampled_disabled_missing_binding_and_downsampling) {
    SceneInitGuard init_guard;
    PhysicsServer physics_server;

    // Default-constructed PhysicsSensorState MUST have valid == false.
    {
        PhysicsSensorState default_state;
        EXPECT_FALSE(default_state.valid);
        EXPECT_EQ(default_state.sample_count, 0u);
    }

    // Build fixture with enabled IMU, disabled IMU, decimated IMU, enabled TerrainHeight,
    // disabled TerrainHeight, and empty-offset RayCast.
    Node3D* root = CreateSpringAccelerometerFixture(0.01, 0.02);
    auto* bot = Object::PointerCastTo<Robot3D>(root->GetChild(1));
    ASSERT_NE(bot, nullptr);
    auto* base = Object::PointerCastTo<Link3D>(bot->GetChild(0));
    ASSERT_NE(base, nullptr);
    auto* mass_link = Object::PointerCastTo<Link3D>(base->GetChild(0));
    ASSERT_NE(mass_link, nullptr);

    auto* disabled_imu = Object::New<IMUSensor3D>();
    disabled_imu->SetName("disabled_imu");
    disabled_imu->SetStableId("disabled_imu");
    disabled_imu->SetEnabled(false);
    mass_link->AddChild(disabled_imu);

    auto* enabled_height = Object::New<TerrainHeightSensor3D>();
    enabled_height->SetName("enabled_height");
    enabled_height->SetStableId("enabled_height");
    enabled_height->SetSampleOffsets({{0.0, 0.0, 0.0}});
    enabled_height->SetMaxDistance(3.0);
    mass_link->AddChild(enabled_height);

    auto* disabled_height = Object::New<TerrainHeightSensor3D>();
    disabled_height->SetName("disabled_height");
    disabled_height->SetStableId("disabled_height");
    disabled_height->SetSampleOffsets({{0.0, 0.0, 0.0}});
    disabled_height->SetEnabled(false);
    mass_link->AddChild(disabled_height);

    auto* empty_ray = Object::New<RayCastSensor3D>();
    empty_ray->SetName("empty_ray");
    empty_ray->SetStableId("empty_ray");
    empty_ray->SetSampleOffsets({});
    mass_link->AddChild(empty_ray);

    // 1. Null backend: IMUs are NEVER sampled -> valid == false even when enabled!
    //    Enabled raycast with valid offsets -> valid == true; disabled or empty-offset -> valid == false.
    {
        Ref<PhysicsWorld> null_world = physics_server.CreateWorld(PhysicsBackendType::Null);
        ASSERT_TRUE(BuildWorldFromScene(null_world, root)) << null_world->GetLastError();
        auto check_null = [&](const PhysicsSceneState& st, std::uint64_t expected_height_samples) {
            ASSERT_EQ(st.robots[0].sensors.size(), 6u);
            // mass_imu (enabled, unsampled by Null)
            EXPECT_EQ(st.robots[0].sensors[0].sample_count, 0u);
            EXPECT_FALSE(st.robots[0].sensors[0].valid);
            // mass_imu_decimated (enabled, unsampled by Null)
            EXPECT_EQ(st.robots[0].sensors[1].sample_count, 0u);
            EXPECT_FALSE(st.robots[0].sensors[1].valid);
            // disabled_imu
            EXPECT_EQ(st.robots[0].sensors[2].sample_count, 0u);
            EXPECT_FALSE(st.robots[0].sensors[2].valid);
            // enabled_height
            EXPECT_EQ(st.robots[0].sensors[3].sample_count, expected_height_samples);
            EXPECT_TRUE(st.robots[0].sensors[3].valid);
            // disabled_height
            EXPECT_EQ(st.robots[0].sensors[4].sample_count, 0u);
            EXPECT_FALSE(st.robots[0].sensors[4].valid);
            // empty_ray (no valid channels / offsets)
            EXPECT_EQ(st.robots[0].sensors[5].sample_count, 0u);
            EXPECT_FALSE(st.robots[0].sensors[5].valid);
        };
        check_null(null_world->GetSceneState(), 1u);
        ASSERT_TRUE(null_world->Step(0.01).completed);
        check_null(null_world->GetSceneState(), 2u);
    }

#ifdef GOBOT_HAS_MUJOCO
    // 2. MuJoCo backend: enabled IMU/height valid==true; disabled/empty-offset valid==false;
    //    decimated IMU retains valid==true + original sample_tick=0 during downsampled tick 1.
    {
        Ref<PhysicsWorld> mj_world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        ASSERT_TRUE(BuildWorldFromScene(mj_world, root, /*zero_default_gains=*/true)) << mj_world->GetLastError();
        ASSERT_TRUE(mj_world->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Position, 0.0));
        {
            const auto& sensors = mj_world->GetSceneState().robots[0].sensors;
            ASSERT_EQ(sensors.size(), 6u);
            EXPECT_EQ(sensors[0].sample_count, 1u);
            EXPECT_TRUE(sensors[0].valid);
            EXPECT_EQ(sensors[1].sample_count, 1u);
            EXPECT_TRUE(sensors[1].valid);
            EXPECT_EQ(sensors[2].sample_count, 0u);
            EXPECT_FALSE(sensors[2].valid);
            EXPECT_EQ(sensors[3].sample_count, 1u);
            EXPECT_TRUE(sensors[3].valid);
            EXPECT_EQ(sensors[4].sample_count, 0u);
            EXPECT_FALSE(sensors[4].valid);
            EXPECT_EQ(sensors[5].sample_count, 0u);
            EXPECT_FALSE(sensors[5].valid);
        }
        ASSERT_TRUE(mj_world->Step(0.01).completed);
        {
            const auto& sensors = mj_world->GetSceneState().robots[0].sensors;
            // mass_imu sampled at tick 1
            EXPECT_EQ(sensors[0].sample_count, 2u);
            EXPECT_EQ(sensors[0].sample_tick, 1u);
            EXPECT_TRUE(sensors[0].valid);
            // mass_imu_decimated held its t=0 valid observation on tick 1
            EXPECT_EQ(sensors[1].sample_count, 1u);
            EXPECT_EQ(sensors[1].sample_tick, 0u);
            EXPECT_DOUBLE_EQ(sensors[1].sample_time_s, 0.0);
            EXPECT_TRUE(sensors[1].valid);
            // disabled_imu, disabled_height, empty_ray remain valid == false
            EXPECT_EQ(sensors[2].sample_count, 0u);
            EXPECT_FALSE(sensors[2].valid);
            EXPECT_EQ(sensors[4].sample_count, 0u);
            EXPECT_FALSE(sensors[4].valid);
            EXPECT_EQ(sensors[5].sample_count, 0u);
            EXPECT_FALSE(sensors[5].valid);
        }

        // 3. Snapshot with empty channel_names or Unknown/missing MuJoCo binding stays valid == false.
        CompiledPhysicsScene compiled;
        std::string err;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(root, &compiled, &err)) << err;
        ASSERT_GE(compiled.snapshot.robots[0].sensors.size(), 2u);
        compiled.snapshot.robots[0].sensors[0].channel_names.clear(); // empty channels
        compiled.snapshot.robots[0].sensors[1].type = PhysicsSensorType::Unknown; // missing binding
        Ref<PhysicsWorld> invalid_sensor_world = physics_server.CreateWorld(PhysicsBackendType::MuJoCoCpu);
        ASSERT_TRUE(invalid_sensor_world->Build(std::move(compiled.snapshot)))
                << invalid_sensor_world->GetLastError();
        ASSERT_TRUE(invalid_sensor_world->Step(0.01).completed);
        const auto& invalid_sensors = invalid_sensor_world->GetSceneState().robots[0].sensors;
        EXPECT_EQ(invalid_sensors[0].sample_count, 0u);
        EXPECT_FALSE(invalid_sensors[0].valid);
        EXPECT_EQ(invalid_sensors[1].sample_count, 0u);
        EXPECT_FALSE(invalid_sensors[1].valid);
    }
#endif

    Object::Delete(root);
}

TEST(TestSensorTimingAndResetIsolation,
     rebuild_world_restarts_sensor_timeline_and_preserves_mechanical_state_vs_checkpoint) {
    SceneInitGuard init_guard;
    constexpr RealType kEps = 1.0e-12;

    auto assert_causal_invariants = [](const PhysicsSceneState& st, const char* stage) {
        auto check_sensor = [&](const PhysicsSensorState& s) {
            EXPECT_LE(s.sample_tick, st.physics_tick)
                    << stage << " sensor=" << s.sensor_name;
            EXPECT_LE(s.sample_time_s, st.simulation_time_s + kEps)
                    << stage << " sensor=" << s.sensor_name;
            EXPECT_LE(s.timestamp, st.simulation_time_s + kEps)
                    << stage << " sensor=" << s.sensor_name;
            if (!s.enabled) {
                EXPECT_FALSE(s.valid) << stage << " disabled sensor=" << s.sensor_name;
                EXPECT_EQ(s.sample_count, 0u) << stage << " disabled sensor=" << s.sensor_name;
            }
        };
        for (const auto& robot : st.robots) {
            for (const auto& s : robot.sensors) {
                check_sensor(s);
            }
        }
        for (const auto& s : st.loose_sensors) {
            check_sensor(s);
        }
    };

#ifdef GOBOT_HAS_MUJOCO
    // Part A: MuJoCo RebuildWorldFromScene(..., true) preserves mechanical state & joint control
    //         targets, restarts the sensor sampling timeline at t=0 (fresh t=0 sample from the
    //         restored pose/velocity), and rejects stale future observations or disabled/unbound
    //         validity inheritance.
    {
        Node3D* root = CreateSpringAccelerometerFixture(/*dt=*/0.01, /*decimated_period=*/0.02);
        auto* terrain = Object::New<Terrain3D>();
        terrain->SetName("floor");
        terrain->SetStableId("floor");
        terrain->AddBox({0.0, 0.0, -1.1}, {20.0, 20.0, 0.2});
        root->AddChild(terrain);

        auto* robot = Object::PointerCastTo<Robot3D>(root->GetChild(1));
        ASSERT_NE(robot, nullptr);
        auto* base = Object::PointerCastTo<Link3D>(robot->GetChild(0));
        ASSERT_NE(base, nullptr);
        auto* mass_link = Object::PointerCastTo<Link3D>(base->GetChild(0));
        ASSERT_NE(mass_link, nullptr);

        auto* height_100 = Object::New<TerrainHeightSensor3D>();
        height_100->SetName("height_100hz");
        height_100->SetStableId("height_100hz");
        height_100->SetSampleOffsets({{0.0, 0.0, 0.0}});
        height_100->SetMaxDistance(5.0);
        mass_link->AddChild(height_100);

        auto* height_50 = Object::New<TerrainHeightSensor3D>();
        height_50->SetName("height_50hz");
        height_50->SetStableId("height_50hz");
        height_50->SetSensorPeriod(0.02);
        height_50->SetSampleOffsets({{0.0, 0.0, 0.0}});
        height_50->SetMaxDistance(5.0);
        mass_link->AddChild(height_50);

        auto* initially_disabled = Object::New<IMUSensor3D>();
        initially_disabled->SetName("toggle_imu");
        initially_disabled->SetStableId("toggle_imu");
        initially_disabled->SetEnabled(false);
        mass_link->AddChild(initially_disabled);

        SimulationServer sim(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
        PhysicsWorldSettings ws = sim.GetPhysicsWorldSettings();
        ws.default_joint_gains = {0.0, 0.0, 0.0, 0.0};
        sim.SetPhysicsWorldSettings(ws);
        ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();
        ASSERT_TRUE(sim.GetWorld()->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Position, 0.0));
        assert_causal_invariants(*sim.GetEnvironmentState(0), "mj_initial");

        ASSERT_TRUE(sim.StepEnvironmentBatch(5, 1)) << sim.GetLastError();
        const PhysicsSceneState pre_rebuild = *sim.GetEnvironmentState(0);
        assert_causal_invariants(pre_rebuild, "mj_pre_rebuild");
        ASSERT_EQ(pre_rebuild.physics_tick, 5u);
        ASSERT_NEAR(pre_rebuild.simulation_time_s, 0.05, 1.0e-9);
        const RealType q5 = pre_rebuild.robots[0].joints[0].position;
        const RealType qd5 = pre_rebuild.robots[0].joints[0].velocity;
        EXPECT_NE(q5, 1.0);
        EXPECT_LT(qd5, -1.0);
        EXPECT_EQ(pre_rebuild.robots[0].sensors[0].sample_tick, 5u);
        EXPECT_EQ(pre_rebuild.robots[0].sensors[0].sample_count, 6u);
        EXPECT_EQ(pre_rebuild.robots[0].sensors[1].sample_tick, 4u);
        EXPECT_EQ(pre_rebuild.robots[0].sensors[1].sample_count, 3u);
        EXPECT_FALSE(pre_rebuild.robots[0].sensors[4].valid);

        // Rebuild preserving mechanical state: clock restarts to t=0, sensors sample fresh t=0.
        ASSERT_TRUE(sim.RebuildWorldFromScene(root, /*preserve_state=*/true)) << sim.GetLastError();
        {
            const PhysicsSceneState& st = *sim.GetEnvironmentState(0);
            assert_causal_invariants(st, "mj_post_rebuild");
            EXPECT_EQ(sim.GetFrameCount(), 0u);
            EXPECT_EQ(st.physics_tick, 0u);
            EXPECT_DOUBLE_EQ(st.simulation_time_s, 0.0);
            EXPECT_FALSE(st.has_step_interval);
            // Mechanical state & control target preserved.
            EXPECT_NEAR(st.robots[0].joints[0].position, q5, 1.0e-12);
            EXPECT_NEAR(st.robots[0].joints[0].velocity, qd5, 1.0e-12);
            EXPECT_EQ(st.robots[0].joints[0].control_mode, PhysicsJointControlMode::Position);
            EXPECT_DOUBLE_EQ(st.robots[0].joints[0].target_position, 0.0);

            // 100 Hz IMU, 50 Hz IMU, 100 Hz height, 50 Hz height all have fresh t=0 sample_count=1.
            for (std::size_t idx : {0u, 1u, 2u, 3u}) {
                const auto& s = st.robots[0].sensors[idx];
                EXPECT_TRUE(s.valid) << "sensor idx=" << idx;
                EXPECT_EQ(s.sample_count, 1u) << "sensor idx=" << idx;
                EXPECT_EQ(s.sample_tick, 0u) << "sensor idx=" << idx;
                EXPECT_DOUBLE_EQ(s.sample_time_s, 0.0) << "sensor idx=" << idx;
                EXPECT_DOUBLE_EQ(s.timestamp, 0.0) << "sensor idx=" << idx;
            }
            // Fresh t=0 IMU reading matches restored mechanical state (velocity == qd5, accel == -100*q5).
            EXPECT_NEAR(st.robots[0].sensors[0].values[7], qd5, 1.0e-9);
            EXPECT_NEAR(st.robots[0].sensors[0].values[10], -100.0 * q5, 1.0e-6);
            // Disabled IMU remains invalid.
            EXPECT_FALSE(st.robots[0].sensors[4].valid);
            EXPECT_EQ(st.robots[0].sensors[4].sample_count, 0u);
        }

        // Step 1 tick after rebuild: 100 Hz sensors advance immediately (NOT stuck on future t=0.05);
        // 50 Hz sensors hold t=0 until tick 2.
        ASSERT_TRUE(sim.StepEnvironmentBatch(1, 1)) << sim.GetLastError();
        {
            const PhysicsSceneState& st = *sim.GetEnvironmentState(0);
            assert_causal_invariants(st, "mj_post_rebuild_step1");
            EXPECT_EQ(st.physics_tick, 1u);
            EXPECT_NEAR(st.simulation_time_s, 0.01, 1.0e-9);
            // 100 Hz IMU & height sampled at tick 1.
            EXPECT_EQ(st.robots[0].sensors[0].sample_tick, 1u);
            EXPECT_NEAR(st.robots[0].sensors[0].sample_time_s, 0.01, 1.0e-9);
            EXPECT_EQ(st.robots[0].sensors[0].sample_count, 2u);
            EXPECT_TRUE(st.robots[0].sensors[0].valid);
            EXPECT_EQ(st.robots[0].sensors[2].sample_tick, 1u);
            EXPECT_EQ(st.robots[0].sensors[2].sample_count, 2u);
            // 50 Hz IMU & height held t=0 sample.
            EXPECT_EQ(st.robots[0].sensors[1].sample_tick, 0u);
            EXPECT_DOUBLE_EQ(st.robots[0].sensors[1].sample_time_s, 0.0);
            EXPECT_EQ(st.robots[0].sensors[1].sample_count, 1u);
            EXPECT_EQ(st.robots[0].sensors[3].sample_tick, 0u);
            EXPECT_EQ(st.robots[0].sensors[3].sample_count, 1u);
        }

        ASSERT_TRUE(sim.StepEnvironmentBatch(1, 1)) << sim.GetLastError();
        {
            const PhysicsSceneState& st = *sim.GetEnvironmentState(0);
            assert_causal_invariants(st, "mj_post_rebuild_step2");
            EXPECT_EQ(st.physics_tick, 2u);
            EXPECT_EQ(st.robots[0].sensors[1].sample_tick, 2u);
            EXPECT_NEAR(st.robots[0].sensors[1].sample_time_s, 0.02, 1.0e-9);
            EXPECT_EQ(st.robots[0].sensors[1].sample_count, 2u);
            EXPECT_EQ(st.robots[0].sensors[3].sample_tick, 2u);
            EXPECT_EQ(st.robots[0].sensors[3].sample_count, 2u);
        }

        // Enabling a previously disabled sensor and disabling/corrupting previously valid ones
        // across RestoreCompatibleState() must never inherit stale validity or counts.
        {
            const PhysicsSceneState prev = sim.GetWorld()->GetSceneState();
            PhysicsSceneSnapshot snap = sim.GetWorld()->GetSceneSnapshot();
            snap.robots[0].sensors[0].enabled = false;                // enabled -> disabled
            snap.robots[0].sensors[1].channel_names.clear();          // incompatible empty channels
            snap.robots[0].sensors[2].sample_offsets.clear();         // empty raycast offsets
            snap.robots[0].sensors[3].type = PhysicsSensorType::Unknown; // missing binding
            snap.robots[0].sensors[4].enabled = true;                 // disabled -> enabled

            PhysicsServer ps;
            Ref<PhysicsWorld> rebuilt = ps.CreateWorld(PhysicsBackendType::MuJoCoCpu);
            rebuilt->SetSettings(ws);
            ASSERT_TRUE(rebuilt->Build(std::move(snap))) << rebuilt->GetLastError();
            ASSERT_TRUE(rebuilt->RestoreCompatibleState(prev)) << rebuilt->GetLastError();
            const PhysicsSceneState& st = rebuilt->GetSceneState();
            assert_causal_invariants(st, "mj_restore_toggled");
            EXPECT_EQ(st.physics_tick, 0u);
            EXPECT_DOUBLE_EQ(st.simulation_time_s, 0.0);
            EXPECT_FALSE(st.robots[0].sensors[0].enabled);
            EXPECT_FALSE(st.robots[0].sensors[0].valid);
            EXPECT_EQ(st.robots[0].sensors[0].sample_count, 0u);
            EXPECT_FALSE(st.robots[0].sensors[1].valid);
            EXPECT_EQ(st.robots[0].sensors[1].sample_count, 0u);
            EXPECT_FALSE(st.robots[0].sensors[2].valid);
            EXPECT_EQ(st.robots[0].sensors[2].sample_count, 0u);
            EXPECT_FALSE(st.robots[0].sensors[3].valid);
            EXPECT_EQ(st.robots[0].sensors[3].sample_count, 0u);
            EXPECT_TRUE(st.robots[0].sensors[4].enabled);
            EXPECT_TRUE(st.robots[0].sensors[4].valid);
            EXPECT_EQ(st.robots[0].sensors[4].sample_count, 1u);
            EXPECT_EQ(st.robots[0].sensors[4].sample_tick, 0u);
            EXPECT_DOUBLE_EQ(st.robots[0].sensors[4].sample_time_s, 0.0);
        }

        // Direct self-aliasing RestoreCompatibleState(world->GetSceneState()) on an already-stepped
        // world must preserve mechanical state while restarting clocks and sensor timelines.
        {
            const RealType q_before = sim.GetWorld()->GetSceneState().robots[0].joints[0].position;
            const RealType qd_before = sim.GetWorld()->GetSceneState().robots[0].joints[0].velocity;
            ASSERT_TRUE(sim.GetWorld()->RestoreCompatibleState(sim.GetWorld()->GetSceneState()));
            const PhysicsSceneState& st = sim.GetWorld()->GetSceneState();
            assert_causal_invariants(st, "mj_self_alias_restore");
            EXPECT_EQ(st.physics_tick, 0u);
            EXPECT_DOUBLE_EQ(st.simulation_time_s, 0.0);
            EXPECT_NEAR(st.robots[0].joints[0].position, q_before, 1.0e-12);
            EXPECT_NEAR(st.robots[0].joints[0].velocity, qd_before, 1.0e-12);
            EXPECT_EQ(st.robots[0].sensors[0].sample_count, 1u);
            EXPECT_EQ(st.robots[0].sensors[0].sample_tick, 0u);
            EXPECT_TRUE(st.robots[0].sensors[0].valid);
        }

        sim.ClearWorld();
        Object::Delete(root);
    }
#endif

    // Part B: Null backend RebuildWorldFromScene(..., true) + RestoreCompatibleState()
    //         enforces identical causal invariants across robot/loose raycast sensors and
    //         non-simulated MuJoCo sensors (IMU/AngMom/Contact remain valid==false).
    {
        Node3D* root = CreateMultiSensorNoisyFixture();
        auto* robot = Object::PointerCastTo<Robot3D>(root->GetChild(2));
        ASSERT_NE(robot, nullptr);
        auto* base = Object::PointerCastTo<Link3D>(robot->GetChild(0));
        ASSERT_NE(base, nullptr);

        auto* height_50 = Object::New<TerrainHeightSensor3D>();
        height_50->SetName("height_50hz");
        height_50->SetStableId("height_50hz");
        height_50->SetSensorPeriod(0.02);
        height_50->SetSampleOffsets({{0.0, 0.0, 0.0}});
        height_50->SetMaxDistance(5.0);
        base->AddChild(height_50);

        auto* height_disabled = Object::New<TerrainHeightSensor3D>();
        height_disabled->SetName("height_disabled");
        height_disabled->SetStableId("height_disabled");
        height_disabled->SetEnabled(false);
        height_disabled->SetSampleOffsets({{0.0, 0.0, 0.0}});
        height_disabled->SetMaxDistance(5.0);
        base->AddChild(height_disabled);

        SimulationServer sim(PhysicsBackendType::Null, /*enable_async_stepping=*/false);
        ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();

        // Move base link height to z = 1.75 so we prove mechanical state survives rebuild and
        // fresh t=0 raycast reflects restored height.
        PhysicsSceneState moved = sim.GetWorld()->GetSceneState();
        moved.robots[0].links[0].global_transform.translation() = Vector3(0.0, 0.0, 1.75);
        ASSERT_TRUE(sim.GetWorld()->RestoreCompatibleState(moved));
        assert_causal_invariants(sim.GetWorld()->GetSceneState(), "null_after_move");

        for (int i = 0; i < 5; ++i) {
            ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        }
        {
            const PhysicsSceneState& st = sim.GetWorld()->GetSceneState();
            assert_causal_invariants(st, "null_pre_rebuild");
            EXPECT_EQ(st.physics_tick, 5u);
            EXPECT_NEAR(st.simulation_time_s, 0.05, 1.0e-9);
            // IMU(0), AngMom(1), Contact(2) remain invalid on Null.
            for (std::size_t idx : {0u, 1u, 2u}) {
                EXPECT_FALSE(st.robots[0].sensors[idx].valid);
                EXPECT_EQ(st.robots[0].sensors[idx].sample_count, 0u);
            }
            // height(3) 100Hz & loose_ray(0) 100Hz sampled at tick 5; height_50hz(4) at tick 4.
            EXPECT_EQ(st.robots[0].sensors[3].sample_tick, 5u);
            EXPECT_EQ(st.robots[0].sensors[3].sample_count, 6u);
            EXPECT_EQ(st.robots[0].sensors[4].sample_tick, 4u);
            EXPECT_EQ(st.robots[0].sensors[4].sample_count, 3u);
            EXPECT_EQ(st.loose_sensors[0].sample_tick, 5u);
            EXPECT_EQ(st.loose_sensors[0].sample_count, 6u);
        }

        ASSERT_TRUE(sim.RebuildWorldFromScene(root, /*preserve_state=*/true)) << sim.GetLastError();
        {
            const PhysicsSceneState& st = sim.GetWorld()->GetSceneState();
            assert_causal_invariants(st, "null_post_rebuild");
            EXPECT_EQ(sim.GetFrameCount(), 0u);
            EXPECT_EQ(st.physics_tick, 0u);
            EXPECT_DOUBLE_EQ(st.simulation_time_s, 0.0);
            EXPECT_NEAR(st.robots[0].links[0].global_transform.translation().z(), 1.75, 1.0e-12);
            for (std::size_t idx : {0u, 1u, 2u}) {
                EXPECT_FALSE(st.robots[0].sensors[idx].valid);
                EXPECT_EQ(st.robots[0].sensors[idx].sample_count, 0u);
            }
            for (std::size_t idx : {3u, 4u}) {
                const auto& s = st.robots[0].sensors[idx];
                EXPECT_TRUE(s.valid);
                EXPECT_EQ(s.sample_count, 1u);
                EXPECT_EQ(s.sample_tick, 0u);
                EXPECT_DOUBLE_EQ(s.sample_time_s, 0.0);
            }
            // Un-noised height_50hz reflects restored link z=1.75 above terrain top z=0.0.
            EXPECT_NEAR(st.robots[0].sensors[4].values[0], 1.75, 1.0e-9);
            EXPECT_FALSE(st.robots[0].sensors[5].valid);
            EXPECT_EQ(st.robots[0].sensors[5].sample_count, 0u);
            EXPECT_TRUE(st.loose_sensors[0].valid);
            EXPECT_EQ(st.loose_sensors[0].sample_count, 1u);
            EXPECT_EQ(st.loose_sensors[0].sample_tick, 0u);
        }

        // Step 1 & 2 ticks on Null after rebuild: 100Hz advances at tick 1, 50Hz advances at tick 2.
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        {
            const PhysicsSceneState& st = sim.GetWorld()->GetSceneState();
            assert_causal_invariants(st, "null_post_rebuild_step1");
            EXPECT_EQ(st.physics_tick, 1u);
            EXPECT_EQ(st.robots[0].sensors[3].sample_tick, 1u);
            EXPECT_EQ(st.robots[0].sensors[3].sample_count, 2u);
            EXPECT_EQ(st.robots[0].sensors[4].sample_tick, 0u);
            EXPECT_EQ(st.robots[0].sensors[4].sample_count, 1u);
            EXPECT_EQ(st.loose_sensors[0].sample_tick, 1u);
            EXPECT_EQ(st.loose_sensors[0].sample_count, 2u);
        }
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        {
            const PhysicsSceneState& st = sim.GetWorld()->GetSceneState();
            assert_causal_invariants(st, "null_post_rebuild_step2");
            EXPECT_EQ(st.physics_tick, 2u);
            EXPECT_EQ(st.robots[0].sensors[4].sample_tick, 2u);
            EXPECT_EQ(st.robots[0].sensors[4].sample_count, 2u);
        }

        // Disabling previously valid raycast sensors across RestoreCompatibleState() on Null
        // must never inherit valid==true or non-zero sample_count.
        {
            const PhysicsSceneState prev = sim.GetWorld()->GetSceneState();
            PhysicsSceneSnapshot snap = sim.GetWorld()->GetSceneSnapshot();
            snap.robots[0].sensors[3].enabled = false;
            snap.loose_sensors[0].enabled = false;
            PhysicsServer ps;
            Ref<PhysicsWorld> rebuilt = ps.CreateWorld(PhysicsBackendType::Null);
            ASSERT_TRUE(rebuilt->Build(std::move(snap))) << rebuilt->GetLastError();
            ASSERT_TRUE(rebuilt->RestoreCompatibleState(prev)) << rebuilt->GetLastError();
            const PhysicsSceneState& st = rebuilt->GetSceneState();
            assert_causal_invariants(st, "null_restore_disabled");
            EXPECT_FALSE(st.robots[0].sensors[3].valid);
            EXPECT_EQ(st.robots[0].sensors[3].sample_count, 0u);
            EXPECT_FALSE(st.loose_sensors[0].valid);
            EXPECT_EQ(st.loose_sensors[0].sample_count, 0u);
        }

        sim.ClearWorld();
        Object::Delete(root);
    }

#ifdef GOBOT_HAS_MUJOCO
    // Part C: Contrast with RestoreCheckpoint() — checkpoint MUST preserve exact physics time,
    //         sensor observations, noise state, sample counts, sample ticks, and episode_id.
    {
        Node3D* root = CreateMultiSensorNoisyFixture();
        auto* robot = Object::PointerCastTo<Robot3D>(root->GetChild(2));
        ASSERT_NE(robot, nullptr);
        auto* base = Object::PointerCastTo<Link3D>(robot->GetChild(0));
        ASSERT_NE(base, nullptr);

        auto* decimated_imu = Object::New<IMUSensor3D>();
        decimated_imu->SetName("imu_50hz");
        decimated_imu->SetStableId("imu_50hz");
        decimated_imu->SetSensorPeriod(0.02);
        auto noise = MakeRef<SensorNoiseModel>();
        noise->SetWhiteNoiseStddev(0.02);
        noise->SetBiasMean(0.01);
        noise->SetBiasStddev(0.005);
        noise->SetRandomWalkStddev(0.05);
        noise->SetSeedOffset(41);
        decimated_imu->SetNoiseModel(noise);
        base->AddChild(decimated_imu);

        SimulationServer sim(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
        ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();
        ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
        ASSERT_EQ(sim.GetEpisodeId(0), 1u);

        ASSERT_TRUE(sim.StepEnvironmentBatch(5, 1)) << sim.GetLastError();
        const PhysicsSceneState tick5_ref = *sim.GetEnvironmentState(0);
        ASSERT_EQ(tick5_ref.physics_tick, 5u);
        ASSERT_NEAR(tick5_ref.simulation_time_s, 0.05, 1.0e-9);

        ASSERT_TRUE(sim.RequestCheckpoint()) << sim.GetLastError();
        const SimulationCheckpoint cp = sim.GetCompletedCheckpoint();
        ASSERT_TRUE(cp.physics.IsValid());
        EXPECT_EQ(cp.episode_id, 1u);

        ASSERT_TRUE(sim.StepEnvironmentBatch(4, 1)) << sim.GetLastError();
        const PhysicsSceneState tick9_ref = *sim.GetEnvironmentState(0);
        ASSERT_EQ(tick9_ref.physics_tick, 9u);

        ASSERT_TRUE(sim.RequestRestoreCheckpoint(cp)) << sim.GetLastError();
        EXPECT_EQ(sim.GetEpisodeId(0), 1u);
        const PhysicsSceneState& restored_tick5 = *sim.GetEnvironmentState(0);
        EXPECT_EQ(restored_tick5.physics_tick, 5u);
        EXPECT_DOUBLE_EQ(restored_tick5.simulation_time_s, tick5_ref.simulation_time_s);
        ASSERT_EQ(restored_tick5.robots[0].sensors.size(), tick5_ref.robots[0].sensors.size());
        for (std::size_t i = 0; i < tick5_ref.robots[0].sensors.size(); ++i) {
            const auto& got = restored_tick5.robots[0].sensors[i];
            const auto& exp = tick5_ref.robots[0].sensors[i];
            EXPECT_EQ(got.valid, exp.valid) << "sensor " << exp.sensor_name;
            EXPECT_EQ(got.sample_count, exp.sample_count) << "sensor " << exp.sensor_name;
            EXPECT_EQ(got.sample_tick, exp.sample_tick) << "sensor " << exp.sensor_name;
            EXPECT_DOUBLE_EQ(got.sample_time_s, exp.sample_time_s) << "sensor " << exp.sensor_name;
            EXPECT_EQ(got.values, exp.values) << "sensor " << exp.sensor_name;
            EXPECT_EQ(got.noise_bias, exp.noise_bias) << "sensor " << exp.sensor_name;
            EXPECT_EQ(got.noise_random_walk, exp.noise_random_walk) << "sensor " << exp.sensor_name;
        }

        // Stepping 4 more ticks from restored checkpoint reproduces tick 9 bit-exact.
        ASSERT_TRUE(sim.StepEnvironmentBatch(4, 1)) << sim.GetLastError();
        const PhysicsSceneState& replayed_tick9 = *sim.GetEnvironmentState(0);
        EXPECT_EQ(replayed_tick9.physics_tick, 9u);
        for (std::size_t i = 0; i < tick9_ref.robots[0].sensors.size(); ++i) {
            const auto& got = replayed_tick9.robots[0].sensors[i];
            const auto& exp = tick9_ref.robots[0].sensors[i];
            EXPECT_EQ(got.sample_count, exp.sample_count) << "sensor " << exp.sensor_name;
            EXPECT_EQ(got.sample_tick, exp.sample_tick) << "sensor " << exp.sensor_name;
            EXPECT_EQ(got.values, exp.values) << "sensor " << exp.sensor_name;
            EXPECT_EQ(got.noise_random_walk, exp.noise_random_walk) << "sensor " << exp.sensor_name;
        }

        sim.ClearWorld();
        Object::Delete(root);
    }
#endif
}

#ifdef GOBOT_HAS_MUJOCO
TEST(TestSensorTimingAndResetIsolation, rebuild_world_control_mode_parity_and_stateless_init) {
    SceneInitGuard guard;

    auto find_spring_joint = [](Node3D* root) -> Joint3D* {
        auto* robot = Object::PointerCastTo<Robot3D>(root->GetChild(1));
        if (!robot) return nullptr;
        auto* base = Object::PointerCastTo<Link3D>(robot->GetChild(0));
        if (!base) return nullptr;
        auto* mass = Object::PointerCastTo<Link3D>(base->GetChild(0));
        if (!mass) return nullptr;
        return Object::PointerCastTo<Joint3D>(mass->GetChild(0));
    };

    // Part A: Analytic delay-free, filter-free, integral-free fixtures — t=0 IMU acceleration
    // after RebuildWorldFromScene(..., true) must match the first integration interval [0, dt]
    // across default Position, Effort, Position with gain override, Velocity (fallback & gain
    // override & native velocity drive), Passive, and bias compensation.
    {
        struct ModeCase {
            const char* name;
            JointControllerGains default_gains;
            PhysicsJointControlMode mode;
            RealType target;
            std::optional<JointControllerGains> gains_override;
            RealType expected_accel;
        };
        const std::vector<ModeCase> cases = {
                {"default_position", {0.0, 0.0, 0.0, 0.0}, PhysicsJointControlMode::Position, 0.0, std::nullopt, -100.0},
                {"effort_mutes_position", {0.0, 0.0, 0.0, 0.0}, PhysicsJointControlMode::Effort, 7.0, std::nullopt, 7.0},
                {"position_gain_override", {0.0, 0.0, 0.0, 0.0}, PhysicsJointControlMode::Position, 0.0,
                 JointControllerGains{20.0, 0.0, 0.0, 0.0}, -20.0},
                {"velocity_fallback_default_gains", {0.0, 5.0, 0.0, 0.0}, PhysicsJointControlMode::Velocity, 2.0,
                 std::nullopt, 10.0},
                {"velocity_gain_override", {0.0, 0.0, 0.0, 0.0}, PhysicsJointControlMode::Velocity, 2.0,
                 JointControllerGains{0.0, 8.0, 0.0, 0.0}, 16.0},
                {"passive_restores_native_position", {0.0, 0.0, 0.0, 0.0}, PhysicsJointControlMode::Passive, 0.0,
                 std::nullopt, -100.0},
        };

        for (const ModeCase& tc : cases) {
            SCOPED_TRACE(tc.name);
            Node3D* root = CreateSpringAccelerometerFixture();
            SimulationServer sim(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
            PhysicsWorldSettings ws = sim.GetPhysicsWorldSettings();
            ws.default_joint_gains = tc.default_gains;
            sim.SetPhysicsWorldSettings(ws);
            ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();

            // Exercise transition from Effort -> Passive in the passive case to confirm
            // previously muted native actuators are restored cleanly across rebuild.
            if (tc.mode == PhysicsJointControlMode::Passive) {
                ASSERT_TRUE(sim.GetWorld()->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Effort, 5.0));
                ASSERT_TRUE(sim.StepEnvironmentBatch(1, 1)) << sim.GetLastError();
                ASSERT_TRUE(sim.GetWorld()->ResetJointState("spring_bot", "slide_x", 1.0, 0.0));
            }
            ASSERT_TRUE(sim.GetWorld()->SetJointControl("spring_bot", "slide_x", tc.mode, tc.target));
            if (tc.gains_override.has_value()) {
                ASSERT_TRUE(sim.GetWorld()->SetJointGains("spring_bot", "slide_x", *tc.gains_override));
            }

            ASSERT_TRUE(sim.RebuildWorldFromScene(root, /*preserve_state=*/true)) << sim.GetLastError();
            const PhysicsSceneState s0 = *sim.GetEnvironmentState(0);
            EXPECT_EQ(s0.physics_tick, 0u);
            EXPECT_DOUBLE_EQ(s0.simulation_time_s, 0.0);
            EXPECT_FALSE(s0.has_step_interval);
            EXPECT_TRUE(s0.robots[0].sensors[0].valid);
            EXPECT_EQ(s0.robots[0].sensors[0].sample_count, 1u);
            EXPECT_EQ(s0.robots[0].sensors[0].sample_tick, 0u);
            const RealType a0 = s0.robots[0].sensors[0].values[10];
            EXPECT_NEAR(a0, tc.expected_accel, 1.0e-8);

            ASSERT_TRUE(sim.StepEnvironmentBatch(1, 1)) << sim.GetLastError();
            const PhysicsSceneState s1 = *sim.GetEnvironmentState(0);
            EXPECT_EQ(s1.physics_tick, 1u);
            EXPECT_EQ(s1.robots[0].sensors[0].sample_count, 2u);
            const RealType a1 = s1.robots[0].sensors[0].values[10];
            EXPECT_NEAR(a1, tc.expected_accel, 1.0e-8);
            EXPECT_NEAR(a0, a1, 1.0e-8);

            sim.ClearWorld();
            Object::Delete(root);
        }
    }

    // Part B: Native Velocity actuator with non-zero restored velocity (v = 0.5, target = 2.0, kv = 12)
    // and bias compensation under gravity along slide axis (g_x = -9.81 -> proper accel = +9.81).
    {
        Node3D* root = CreateSpringAccelerometerFixture();
        Joint3D* slide = find_spring_joint(root);
        ASSERT_NE(slide, nullptr);
        slide->SetDriveMode(JointDriveMode::Velocity);
        slide->SetDriveStiffness(0.0);
        slide->SetDriveDamping(12.0);
        slide->SetInitialPosition(1.0);
        slide->SetInitialVelocity(0.5);

        SimulationServer sim(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
        PhysicsWorldSettings ws = sim.GetPhysicsWorldSettings();
        ws.default_joint_gains = {0.0, 0.0, 0.0, 0.0};
        sim.SetPhysicsWorldSettings(ws);
        ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();
        ASSERT_TRUE(sim.GetWorld()->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Velocity, 2.0));
        ASSERT_TRUE(sim.RebuildWorldFromScene(root, /*preserve_state=*/true)) << sim.GetLastError();

        const RealType a0 = sim.GetEnvironmentState(0)->robots[0].sensors[0].values[10];
        EXPECT_NEAR(a0, 18.0, 1.0e-8);
        ASSERT_TRUE(sim.StepEnvironmentBatch(1, 1)) << sim.GetLastError();
        const RealType a1 = sim.GetEnvironmentState(0)->robots[0].sensors[0].values[10];
        EXPECT_NEAR(a1, 18.0, 1.0e-8);
        EXPECT_NEAR(a0, a1, 1.0e-8);

        sim.ClearWorld();
        Object::Delete(root);
    }
    {
        Node3D* root = CreateSpringAccelerometerFixture();
        auto* ps = Object::PointerCastTo<PhysicsSettings>(root->GetChild(0));
        ASSERT_NE(ps, nullptr);
        ps->SetGravity({-9.81, 0.0, 0.0});

        SimulationServer sim(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
        PhysicsWorldSettings ws = sim.GetPhysicsWorldSettings();
        ws.default_joint_gains = {0.0, 0.0, 0.0, 0.0};
        sim.SetPhysicsWorldSettings(ws);
        ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();

        JointControllerCommand cmd;
        cmd.mode = PhysicsJointControlMode::Position;
        cmd.target_position = 1.0;
        cmd.compensate_bias = true;
        ASSERT_TRUE(sim.GetWorld()->SetJointGains("spring_bot", "slide_x", {0.0, 0.0, 0.0, 0.0}));
        ASSERT_TRUE(sim.GetWorld()->SetJointCommand("spring_bot", "slide_x", cmd));
        ASSERT_TRUE(sim.RebuildWorldFromScene(root, /*preserve_state=*/true)) << sim.GetLastError();

        const PhysicsSceneState s0 = *sim.GetEnvironmentState(0);
        EXPECT_NEAR(s0.robots[0].joints[0].effort, 9.81, 1.0e-8);
        // Proper acceleration along x = qacc_x (0) - g_x (-9.81) = +9.81.
        const RealType a0 = s0.robots[0].sensors[0].values[10];
        EXPECT_NEAR(a0, 9.81, 1.0e-8);

        ASSERT_TRUE(sim.StepEnvironmentBatch(1, 1)) << sim.GetLastError();
        const PhysicsSceneState s1 = *sim.GetEnvironmentState(0);
        const RealType a1 = s1.robots[0].sensors[0].values[10];
        EXPECT_NEAR(s1.robots[0].joints[0].position, 1.0, 1.0e-12);
        EXPECT_NEAR(s1.robots[0].joints[0].velocity, 0.0, 1.0e-12);
        EXPECT_NEAR(a1, 9.81, 1.0e-8);
        EXPECT_NEAR(a0, a1, 1.0e-8);

        sim.ClearWorld();
        Object::Delete(root);
    }

    // Part C: Stateful controller invariance across RebuildWorldFromScene(..., true).
    // C1: Command delay queue (command_delay_steps = 2) must NOT be pre-consumed at t=0.
    {
        auto make_delayed_scene = [&]() -> Node3D* {
            Node3D* root = CreateSpringAccelerometerFixture();
            Joint3D* slide = find_spring_joint(root);
            auto cfg = MakeRef<JointActuatorConfig>();
            cfg->SetCommandDelaySteps(2);
            slide->SetActuatorConfig(cfg);
            return root;
        };

        Node3D* root_rebuilt = make_delayed_scene();
        Node3D* root_fresh = make_delayed_scene();
        SimulationServer sim_rebuilt(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
        SimulationServer sim_fresh(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
        PhysicsWorldSettings ws = sim_rebuilt.GetPhysicsWorldSettings();
        ws.default_joint_gains = {0.0, 0.0, 0.0, 0.0};
        sim_rebuilt.SetPhysicsWorldSettings(ws);
        sim_fresh.SetPhysicsWorldSettings(ws);
        ASSERT_TRUE(sim_rebuilt.BuildWorldFromScene(root_rebuilt)) << sim_rebuilt.GetLastError();
        ASSERT_TRUE(sim_fresh.BuildWorldFromScene(root_fresh)) << sim_fresh.GetLastError();

        ASSERT_TRUE(sim_rebuilt.GetWorld()->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Effort, 7.0));
        ASSERT_TRUE(sim_fresh.GetWorld()->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Effort, 7.0));
        ASSERT_TRUE(sim_rebuilt.RebuildWorldFromScene(root_rebuilt, /*preserve_state=*/true)) << sim_rebuilt.GetLastError();

        {
            const PhysicsSceneState& s0 = *sim_rebuilt.GetEnvironmentState(0);
            EXPECT_EQ(s0.physics_tick, 0u);
            EXPECT_DOUBLE_EQ(s0.simulation_time_s, 0.0);
            EXPECT_EQ(s0.robots[0].sensors[0].sample_count, 1u);
            EXPECT_FALSE(s0.robots[0].joints[0].command_delayed);
            EXPECT_NEAR(s0.robots[0].sensors[0].values[10], 0.0, 1.0e-8);
        }

        // Steps 1 and 2 must remain in delay warm-up (a == 0); step 3 must release Effort(7.0).
        const std::array<RealType, 3> expected_accels = {0.0, 0.0, 7.0};
        for (std::size_t step = 0; step < expected_accels.size(); ++step) {
            ASSERT_TRUE(sim_rebuilt.StepEnvironmentBatch(1, 1)) << sim_rebuilt.GetLastError();
            ASSERT_TRUE(sim_fresh.StepEnvironmentBatch(1, 1)) << sim_fresh.GetLastError();
            const PhysicsSceneState& sr = *sim_rebuilt.GetEnvironmentState(0);
            const PhysicsSceneState& sf = *sim_fresh.GetEnvironmentState(0);
            EXPECT_EQ(sr.physics_tick, step + 1);
            EXPECT_EQ(sr.robots[0].sensors[0].sample_count, step + 2);
            EXPECT_TRUE(sr.robots[0].joints[0].command_delayed);
            EXPECT_NEAR(sr.robots[0].sensors[0].values[10], expected_accels[step], 1.0e-8);
            EXPECT_DOUBLE_EQ(sr.robots[0].joints[0].position, sf.robots[0].joints[0].position);
            EXPECT_DOUBLE_EQ(sr.robots[0].joints[0].velocity, sf.robots[0].joints[0].velocity);
            EXPECT_DOUBLE_EQ(sr.robots[0].sensors[0].values[10], sf.robots[0].sensors[0].values[10]);
        }

        sim_rebuilt.ClearWorld();
        sim_fresh.ClearWorld();
        Object::Delete(root_rebuilt);
        Object::Delete(root_fresh);
    }

    // C2: Slew-rate filter (command_slew_rate = 10.0) must NOT advance previous_target_ at t=0.
    {
        auto make_slewed_scene = [&]() -> Node3D* {
            Node3D* root = CreateSpringAccelerometerFixture();
            Joint3D* slide = find_spring_joint(root);
            auto cfg = MakeRef<JointActuatorConfig>();
            cfg->SetCommandSlewRate(10.0);
            slide->SetActuatorConfig(cfg);
            return root;
        };

        Node3D* root_rebuilt = make_slewed_scene();
        Node3D* root_fresh = make_slewed_scene();
        SimulationServer sim_rebuilt(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
        SimulationServer sim_fresh(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
        PhysicsWorldSettings ws = sim_rebuilt.GetPhysicsWorldSettings();
        ws.default_joint_gains = {0.0, 0.0, 0.0, 0.0};
        sim_rebuilt.SetPhysicsWorldSettings(ws);
        sim_fresh.SetPhysicsWorldSettings(ws);
        ASSERT_TRUE(sim_rebuilt.BuildWorldFromScene(root_rebuilt)) << sim_rebuilt.GetLastError();
        ASSERT_TRUE(sim_fresh.BuildWorldFromScene(root_fresh)) << sim_fresh.GetLastError();

        ASSERT_TRUE(sim_rebuilt.GetWorld()->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Position, 0.0));
        ASSERT_TRUE(sim_fresh.GetWorld()->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Position, 0.0));
        ASSERT_TRUE(sim_rebuilt.RebuildWorldFromScene(root_rebuilt, /*preserve_state=*/true)) << sim_rebuilt.GetLastError();

        {
            const PhysicsSceneState& s0 = *sim_rebuilt.GetEnvironmentState(0);
            EXPECT_EQ(s0.physics_tick, 0u);
            EXPECT_EQ(s0.robots[0].sensors[0].sample_count, 1u);
            EXPECT_FALSE(s0.robots[0].joints[0].command_rate_limited);
            // At dt=0, slew-rate limiter holds baseline target q=1.0 -> zero un-slewed jump.
            EXPECT_NEAR(s0.robots[0].sensors[0].values[10], 0.0, 1.0e-8);
        }

        // Step 1 must slew from q=1.0 to 0.9 (a=-10.0), matching fresh world bit-for-bit across 3 steps.
        for (int step = 0; step < 3; ++step) {
            ASSERT_TRUE(sim_rebuilt.StepEnvironmentBatch(1, 1)) << sim_rebuilt.GetLastError();
            ASSERT_TRUE(sim_fresh.StepEnvironmentBatch(1, 1)) << sim_fresh.GetLastError();
            const PhysicsSceneState& sr = *sim_rebuilt.GetEnvironmentState(0);
            const PhysicsSceneState& sf = *sim_fresh.GetEnvironmentState(0);
            EXPECT_TRUE(sr.robots[0].joints[0].command_rate_limited);
            if (step == 0) {
                EXPECT_NEAR(sr.robots[0].joints[0].applied_target, 0.9, 1.0e-12);
                EXPECT_NEAR(sr.robots[0].sensors[0].values[10], -10.0, 1.0e-8);
            }
            EXPECT_DOUBLE_EQ(sr.robots[0].joints[0].applied_target, sf.robots[0].joints[0].applied_target);
            EXPECT_DOUBLE_EQ(sr.robots[0].joints[0].position, sf.robots[0].joints[0].position);
            EXPECT_DOUBLE_EQ(sr.robots[0].joints[0].velocity, sf.robots[0].joints[0].velocity);
            EXPECT_DOUBLE_EQ(sr.robots[0].sensors[0].values[10], sf.robots[0].sensors[0].values[10]);
        }

        sim_rebuilt.ClearWorld();
        sim_fresh.ClearWorld();
        Object::Delete(root_rebuilt);
        Object::Delete(root_fresh);
    }

    // C3: Integral controller (integral_gain = 50.0) must NOT pre-accumulate integral_error_ at t=0.
    {
        Node3D* root_rebuilt = CreateSpringAccelerometerFixture();
        Node3D* root_fresh = CreateSpringAccelerometerFixture();
        SimulationServer sim_rebuilt(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
        SimulationServer sim_fresh(PhysicsBackendType::MuJoCoCpu, /*enable_async_stepping=*/false);
        PhysicsWorldSettings ws = sim_rebuilt.GetPhysicsWorldSettings();
        ws.default_joint_gains = {0.0, 0.0, 0.0, 0.0};
        sim_rebuilt.SetPhysicsWorldSettings(ws);
        sim_fresh.SetPhysicsWorldSettings(ws);
        ASSERT_TRUE(sim_rebuilt.BuildWorldFromScene(root_rebuilt)) << sim_rebuilt.GetLastError();
        ASSERT_TRUE(sim_fresh.BuildWorldFromScene(root_fresh)) << sim_fresh.GetLastError();

        const JointControllerGains pid_gains{20.0, 0.0, 50.0, 10.0};
        ASSERT_TRUE(sim_rebuilt.GetWorld()->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Position, 0.0));
        ASSERT_TRUE(sim_rebuilt.GetWorld()->SetJointGains("spring_bot", "slide_x", pid_gains));
        ASSERT_TRUE(sim_fresh.GetWorld()->SetJointControl("spring_bot", "slide_x", PhysicsJointControlMode::Position, 0.0));
        ASSERT_TRUE(sim_fresh.GetWorld()->SetJointGains("spring_bot", "slide_x", pid_gains));

        ASSERT_TRUE(sim_rebuilt.RebuildWorldFromScene(root_rebuilt, /*preserve_state=*/true)) << sim_rebuilt.GetLastError();

        {
            const PhysicsSceneState& s0 = *sim_rebuilt.GetEnvironmentState(0);
            EXPECT_EQ(s0.physics_tick, 0u);
            EXPECT_EQ(s0.robots[0].sensors[0].sample_count, 1u);
            // At t=0, integral_error_ == 0 -> pure P term: 20 * (0 - 1) = -20.0.
            EXPECT_NEAR(s0.robots[0].sensors[0].values[10], -20.0, 1.0e-8);
        }

        // Step 1 (dt=0.01): integral_error_ accumulates ONCE (-0.01) -> -20.0 + 50*(-0.01) = -20.5.
        for (int step = 0; step < 3; ++step) {
            ASSERT_TRUE(sim_rebuilt.StepEnvironmentBatch(1, 1)) << sim_rebuilt.GetLastError();
            ASSERT_TRUE(sim_fresh.StepEnvironmentBatch(1, 1)) << sim_fresh.GetLastError();
            const PhysicsSceneState& sr = *sim_rebuilt.GetEnvironmentState(0);
            const PhysicsSceneState& sf = *sim_fresh.GetEnvironmentState(0);
            if (step == 0) {
                EXPECT_NEAR(sr.robots[0].sensors[0].values[10], -20.5, 1.0e-8);
            }
            EXPECT_DOUBLE_EQ(sr.robots[0].joints[0].position, sf.robots[0].joints[0].position);
            EXPECT_DOUBLE_EQ(sr.robots[0].joints[0].velocity, sf.robots[0].joints[0].velocity);
            EXPECT_DOUBLE_EQ(sr.robots[0].joints[0].effort, sf.robots[0].joints[0].effort);
            EXPECT_DOUBLE_EQ(sr.robots[0].sensors[0].values[10], sf.robots[0].sensors[0].values[10]);
        }

        sim_rebuilt.ClearWorld();
        sim_fresh.ClearWorld();
        Object::Delete(root_rebuilt);
        Object::Delete(root_fresh);
    }
}

TEST(TestSensorTimingAndResetIsolation, unified_mj_ray_terrain_filtering_normals_and_multienv_parity) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend not compiled in.";
    }
    SceneInitGuard init_guard;

    auto build_raycast_scene = []() -> Node3D* {
        auto* root = Object::New<Node3D>();
        root->SetName("MjRayMultiTerrainScene");
        root->SetStableId("mj_ray_scene");

        auto* ps = Object::New<PhysicsSettings>();
        ps->SetName("PhysicsSettings");
        ps->SetFixedTimeStep(0.01);
        ps->SetGravity(Vector3(0.0, 0.0, 0.0)); // Zero gravity so floating envs stay at authored XY/Z
        root->AddChild(ps);

        // Terrain 0: flat box at x=0, top z=0.0
        auto* t_flat = Object::New<Terrain3D>();
        t_flat->SetName("terrain_flat");
        t_flat->SetStableId("terrain_flat");
        TerrainBox b0;
        b0.center = Vector3(0.0, 0.0, -0.5);
        b0.size = Vector3(3.0, 3.0, 1.0);
        t_flat->SetBoxes({b0});
        root->AddChild(t_flat);

        // Terrain 1: elevated box at x=5, top z=0.75
        auto* t_high = Object::New<Terrain3D>();
        t_high->SetName("terrain_high");
        t_high->SetStableId("terrain_high");
        TerrainBox b1;
        b1.center = Vector3(5.0, 0.0, 0.25);
        b1.size = Vector3(3.0, 3.0, 1.0);
        t_high->SetBoxes({b1});
        root->AddChild(t_high);

        // Terrain 2: sloped 3x3 heightfield at x=10, dz/dx = 0.2 (z goes 0.0..0.4 across x=9..11)
        auto* t_hf = Object::New<Terrain3D>();
        t_hf->SetName("terrain_slope_hf");
        t_hf->SetStableId("terrain_slope_hf");
        TerrainHeightField hf;
        hf.center = Vector3(10.0, 0.0, 0.0);
        hf.size = Vector2(2.0, 2.0);
        hf.rows = 3;
        hf.cols = 3;
        hf.heights = {
                0.0, 0.2, 0.4,
                0.0, 0.2, 0.4,
                0.0, 0.2, 0.4,
        };
        hf.base_thickness = 0.2;
        t_hf->SetHeightFields({hf});
        root->AddChild(t_hf);

        // Terrain 3: sloped mesh patch at x=15, dz/dx = 0.25 (z goes 0.0..0.4 across x=14.2..15.8)
        auto* t_mesh = Object::New<Terrain3D>();
        t_mesh->SetName("terrain_ramp_mesh");
        t_mesh->SetStableId("terrain_ramp_mesh");
        TerrainMeshPatch mp;
        mp.center = Vector3(15.0, 0.0, 0.0);
        mp.vertices = {
                Vector3(-0.8, -0.8, 0.0),
                Vector3(0.8, -0.8, 0.4),
                Vector3(0.8, 0.8, 0.4),
                Vector3(-0.8, 0.8, 0.0),
                Vector3(-0.8, -0.8, -0.2),
                Vector3(0.8, -0.8, -0.2),
                Vector3(0.8, 0.8, -0.2),
                Vector3(-0.8, 0.8, -0.2),
        };
        mp.indices = {
                0, 1, 2, 0, 2, 3,
                4, 6, 5, 4, 7, 6,
                0, 4, 5, 0, 5, 1,
                1, 5, 6, 1, 6, 2,
                2, 6, 7, 2, 7, 3,
                3, 7, 4, 3, 4, 0,
        };
        t_mesh->SetMeshPatches({mp});
        root->AddChild(t_mesh);

        // Non-terrain obstacles placed directly between rays and terrains (and over open sky at x=25)
        auto make_box_shape = [](double sx, double sy, double sz) {
            auto b = MakeRef<BoxShape3D>();
            b->SetSize(Vector3(sx, sy, sz));
            return b;
        };

        auto* roof_blocker = Object::New<CollisionShape3D>();
        roof_blocker->SetName("non_terrain_roof");
        roof_blocker->SetStableId("non_terrain_roof");
        roof_blocker->SetPosition(Vector3(0.0, 0.0, 0.6));
        roof_blocker->SetShape(make_box_shape(2.0, 2.0, 0.1));
        root->AddChild(roof_blocker);

        auto* sky_obstacle = Object::New<CollisionShape3D>();
        sky_obstacle->SetName("sky_obstacle");
        sky_obstacle->SetStableId("sky_obstacle");
        sky_obstacle->SetPosition(Vector3(25.0, 0.0, 0.5));
        sky_obstacle->SetShape(make_box_shape(2.0, 2.0, 0.2));
        root->AddChild(sky_obstacle);

        // Intervening non-terrain robot link hovering at (5, 0, 1.3) between scout_bot and terrain_high
        auto* blocker_bot = Object::New<Robot3D>();
        blocker_bot->SetName("blocker_bot");
        blocker_bot->SetStableId("blocker_bot");
        auto* blocker_link = Object::New<Link3D>();
        blocker_link->SetName("blocker_plate");
        blocker_link->SetStableId("blocker_plate");
        blocker_link->SetPosition(Vector3(5.0, 0.0, 1.3));
        blocker_link->SetHasInertial(true);
        blocker_link->SetMass(1.0);
        blocker_link->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
        auto* blocker_col = Object::New<CollisionShape3D>();
        blocker_col->SetName("blocker_col");
        blocker_col->SetStableId("blocker_col");
        blocker_col->SetShape(make_box_shape(2.0, 2.0, 0.1));
        blocker_link->AddChild(blocker_col);
        blocker_bot->AddChild(blocker_link);
        root->AddChild(blocker_bot);

        // Floating scout robot with downward RayCastSensor3D
        auto* scout = Object::New<Robot3D>();
        scout->SetName("scout_bot");
        scout->SetStableId("scout_bot");
        auto* chassis = Object::New<Link3D>();
        chassis->SetName("chassis");
        chassis->SetStableId("scout_chassis");
        chassis->SetPosition(Vector3(0.0, 0.0, 2.0));
        chassis->SetHasInertial(true);
        chassis->SetMass(1.0);
        chassis->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
        auto* chassis_col = Object::New<CollisionShape3D>();
        chassis_col->SetName("chassis_col");
        chassis_col->SetStableId("scout_chassis_col");
        chassis_col->SetShape(make_box_shape(0.15, 0.15, 0.15));
        chassis->AddChild(chassis_col);
        auto* free_joint = Object::New<Joint3D>();
        free_joint->SetName("root_free");
        free_joint->SetStableId("scout_root_free");
        free_joint->SetChildLink("chassis");
        free_joint->SetJointType(JointType::Floating);
        chassis->AddChild(free_joint);

        auto* down_ray = Object::New<RayCastSensor3D>();
        down_ray->SetName("down_ray");
        down_ray->SetStableId("scout_down_ray");
        down_ray->SetSampleOffsets({Vector3(0.0, 0.0, 0.0)});
        down_ray->SetRayDirection(Vector3(0.0, 0.0, -1.0));
        down_ray->SetRayDirectionWorldSpace(true);
        down_ray->SetRayAlignment(RayAlignmentMode::World);
        down_ray->SetMaxDistance(4.0);
        chassis->AddChild(down_ray);

        scout->AddChild(chassis);
        root->AddChild(scout);
        return root;
    };

    Node3D* root = build_raycast_scene();

    // 1. Multi-env batch world (4 envs placed over distinct terrains / open sky obstacle)
    Ref<PhysicsWorld> batch_world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(batch_world, root));
    ASSERT_TRUE(batch_world->ConfigureEnvironmentBatch(4));

    // Place Env 0=(0,0,2) [terrain_flat + roof_blocker], Env 1=(5,0,2) [terrain_high + blocker_bot],
    // Env 2=(10,0,2) [terrain_slope_hf], Env 3=(25,0,2) [sky_obstacle only -> miss].
    const std::array<Vector3, 4> env_positions = {
            Vector3(0.0, 0.0, 2.0),
            Vector3(5.0, 0.0, 2.0),
            Vector3(10.0, 0.0, 2.0),
            Vector3(25.0, 0.0, 2.0),
    };
    auto make_reset_state = [&](std::size_t env_idx, const Vector3& pos) {
        PhysicsEnvironmentRobotResetState rs;
        rs.environment_index = env_idx;
        rs.robot_name = "scout_bot";
        rs.base_link_name = "chassis";
        rs.base_position = pos;
        rs.base_orientation = Quaternion::Identity();
        rs.base_linear_velocity = Vector3::Zero();
        rs.base_angular_velocity = Vector3::Zero();
        return rs;
    };
    std::vector<PhysicsEnvironmentRobotResetState> reset_states;
    for (std::size_t env = 0; env < 4; ++env) {
        reset_states.push_back(make_reset_state(env, env_positions[env]));
    }
    ASSERT_TRUE(batch_world->ResetEnvironmentRobotStates(reset_states)) << batch_world->GetLastError();
    ASSERT_TRUE(batch_world->StepEnvironmentBatch(0.01, 5, /*worker_threads=*/4));

    // Verify Env 0: ignores roof_blocker at z=0.6, hits terrain_flat at z=0.0
    {
        const auto* st = batch_world->GetEnvironmentState(0);
        ASSERT_NE(st, nullptr);
        const auto& s = st->robots[1].sensors[0];
        ASSERT_TRUE(s.valid);
        ASSERT_EQ(s.hits.size(), 1u);
        EXPECT_TRUE(s.hits[0].hit);
        EXPECT_EQ(s.hits[0].terrain_name, "terrain_flat");
        EXPECT_NEAR(s.hits[0].distance, 2.0, 1.0e-9);
        EXPECT_NEAR(s.hits[0].point.z(), 0.0, 1.0e-9);
        EXPECT_NEAR(s.hits[0].normal.x(), 0.0, 1.0e-9);
        EXPECT_NEAR(s.hits[0].normal.y(), 0.0, 1.0e-9);
        EXPECT_NEAR(s.hits[0].normal.z(), 1.0, 1.0e-9);
    }

    // Verify Env 1: ignores blocker_bot link at z=1.3, hits terrain_high at z=0.75
    {
        const auto* st = batch_world->GetEnvironmentState(1);
        ASSERT_NE(st, nullptr);
        const auto& s = st->robots[1].sensors[0];
        ASSERT_TRUE(s.valid);
        ASSERT_EQ(s.hits.size(), 1u);
        EXPECT_TRUE(s.hits[0].hit);
        EXPECT_EQ(s.hits[0].terrain_name, "terrain_high");
        EXPECT_NEAR(s.hits[0].distance, 1.25, 1.0e-9);
        EXPECT_NEAR(s.hits[0].point.z(), 0.75, 1.0e-9);
        EXPECT_NEAR(s.hits[0].normal.z(), 1.0, 1.0e-9);
    }

    // Verify Env 2: hits sloped heightfield terrain_slope_hf at z=0.2 with sloped normal (-0.2, 0, 1).normalized()
    {
        const auto* st = batch_world->GetEnvironmentState(2);
        ASSERT_NE(st, nullptr);
        const auto& s = st->robots[1].sensors[0];
        ASSERT_TRUE(s.valid);
        ASSERT_EQ(s.hits.size(), 1u);
        EXPECT_TRUE(s.hits[0].hit);
        EXPECT_EQ(s.hits[0].terrain_name, "terrain_slope_hf");
        EXPECT_NEAR(s.hits[0].distance, 1.8, 1.0e-5);
        EXPECT_NEAR(s.hits[0].point.z(), 0.2, 1.0e-5);
        const Vector3 expected_n = Vector3(-0.2, 0.0, 1.0).normalized();
        EXPECT_NEAR(s.hits[0].normal.x(), expected_n.x(), 1.0e-4);
        EXPECT_NEAR(s.hits[0].normal.y(), expected_n.y(), 1.0e-4);
        EXPECT_NEAR(s.hits[0].normal.z(), expected_n.z(), 1.0e-4);
    }

    // Verify Env 3: ignores sky_obstacle at (25, 0, 0.5) and returns clean miss
    {
        const auto* st = batch_world->GetEnvironmentState(3);
        ASSERT_NE(st, nullptr);
        const auto& s = st->robots[1].sensors[0];
        ASSERT_TRUE(s.valid);
        ASSERT_EQ(s.hits.size(), 1u);
        EXPECT_FALSE(s.hits[0].hit);
        EXPECT_TRUE(s.hits[0].terrain_name.empty());
        EXPECT_NEAR(s.hits[0].distance, 4.0, 1.0e-12);
    }

    // Direct RaycastEnvironmentTerrain over mesh patch terrain_ramp_mesh (dz/dx = 0.25) and out-of-range env miss
    {
        const PhysicsRaycastHit mesh_hit = batch_world->RaycastEnvironmentTerrain(
                {Vector3(15.0, 0.0, 2.0), Vector3(0.0, 0.0, -1.0), 4.0}, 0);
        EXPECT_TRUE(mesh_hit.hit);
        EXPECT_EQ(mesh_hit.terrain_name, "terrain_ramp_mesh");
        EXPECT_NEAR(mesh_hit.distance, 1.8, 1.0e-6);
        EXPECT_NEAR(mesh_hit.point.z(), 0.2, 1.0e-6);
        const Vector3 expected_n = Vector3(-0.25, 0.0, 1.0).normalized();
        EXPECT_NEAR(mesh_hit.normal.x(), expected_n.x(), 1.0e-5);
        EXPECT_NEAR(mesh_hit.normal.y(), expected_n.y(), 1.0e-5);
        EXPECT_NEAR(mesh_hit.normal.z(), expected_n.z(), 1.0e-5);

        const PhysicsRaycastHit oob_env = batch_world->RaycastEnvironmentTerrain(
                {Vector3(0.0, 0.0, 2.0), Vector3(0.0, 0.0, -1.0), 4.0}, 999);
        EXPECT_FALSE(oob_env.hit);
        EXPECT_TRUE(oob_env.terrain_name.empty());
        EXPECT_NEAR(oob_env.distance, 4.0, 1.0e-12);
    }

    // 2. Parity across Step(), StepEnvironmentBatch(), and StepRobotBatch() at Env 2 pose (heightfield)
    Ref<PhysicsWorld> single_world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(single_world, root));
    ASSERT_TRUE(single_world->ResetEnvironmentRobotStates({make_reset_state(0, env_positions[2])}))
            << single_world->GetLastError();
    for (int i = 0; i < 5; ++i) {
        single_world->Step(0.01);
    }

    Ref<PhysicsWorld> robot_batch_world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu);
    ASSERT_TRUE(BuildWorldFromScene(robot_batch_world, root));
    ASSERT_TRUE(robot_batch_world->ConfigureEnvironmentBatch(2));
    ASSERT_TRUE(robot_batch_world->ResetEnvironmentRobotStates({
            make_reset_state(0, env_positions[2]),
            make_reset_state(1, env_positions[1]),
    })) << robot_batch_world->GetLastError();
    PhysicsRobotBatchStepRequest req;
    req.robot_name = "scout_bot";
    req.base_link = "chassis";
    req.sensor_names = {"down_ray"};
    req.ticks = 5;
    req.worker_count = 2;
    req.kinematic_readback = true;
    PhysicsRobotBatchStepResult res;
    ASSERT_TRUE(robot_batch_world->StepRobotBatch(req, res)) << robot_batch_world->GetLastError();

    const auto& s_single = single_world->GetSceneState().robots[1].sensors[0];
    const auto& s_env_batch = batch_world->GetEnvironmentState(2)->robots[1].sensors[0];
    const auto& s_robot_batch = robot_batch_world->GetEnvironmentState(0)->robots[1].sensors[0];
    EXPECT_DOUBLE_EQ(s_single.values[0], s_env_batch.values[0]);
    EXPECT_DOUBLE_EQ(s_single.values[0], s_robot_batch.values[0]);
    EXPECT_EQ(s_single.hits[0].terrain_name, s_env_batch.hits[0].terrain_name);
    EXPECT_EQ(s_single.hits[0].terrain_name, s_robot_batch.hits[0].terrain_name);
    ASSERT_EQ(res.sensor_values.size(), 2u);
    EXPECT_DOUBLE_EQ(res.sensor_values[0], s_single.values[0]);
    EXPECT_DOUBLE_EQ(res.sensor_values[1], batch_world->GetEnvironmentState(1)->robots[1].sensors[0].values[0]);
    ASSERT_EQ(res.sensor_hit.size(), 2u);
    EXPECT_EQ(res.sensor_hit[0], 1);
    EXPECT_EQ(res.sensor_hit[1], 1);

    Object::Delete(root);
}
#endif
