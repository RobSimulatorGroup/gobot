/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/editor/scene_play_session.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/physics/backends/mujoco_physics_world.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/physics_settings.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace {

using namespace gobot;

struct TempProjectGuard {
    std::filesystem::path dir;
    ProjectSettings settings;
    Ref<ResourceFormatLoaderScene> loader;
    Ref<ResourceFormatSaverScene> saver;

    explicit TempProjectGuard(const std::string& tag) {
        dir = std::filesystem::temp_directory_path() / ("gobot_s41_" + tag);
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        EXPECT_TRUE(settings.SetProjectPath(dir.string()));
        loader = MakeRef<ResourceFormatLoaderScene>();
        saver = MakeRef<ResourceFormatSaverScene>();
        ResourceLoader::AddResourceFormatLoader(loader, true);
        ResourceSaver::AddResourceFormatSaver(saver, true);
    }

    ~TempProjectGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

Robot3D* CreateSimplePendulumRobot(const std::string& name = "pendulum") {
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
    joint->SetAxis(Vector3::UnitY());
    joint->SetLowerLimit(static_cast<RealType>(-3.14));
    joint->SetUpperLimit(static_cast<RealType>(3.14));
    joint->SetDriveMode(JointDriveMode::Position);
    joint->SetDriveStiffness(static_cast<RealType>(120.0));
    joint->SetDriveDamping(static_cast<RealType>(10.0));
    joint->SetEffortLimit(static_cast<RealType>(50.0));
    base->AddChild(joint);

    auto* arm = Object::New<Link3D>();
    arm->SetName("arm");
    arm->SetPosition(Vector3{static_cast<RealType>(0.4), static_cast<RealType>(0.0), static_cast<RealType>(0.0)});
    arm->SetHasInertial(true);
    arm->SetMass(static_cast<RealType>(1.0));
    arm->SetInertiaDiagonal(Vector3{static_cast<RealType>(0.05), static_cast<RealType>(0.05), static_cast<RealType>(0.05)});
    joint->AddChild(arm);

    auto* shape = Object::New<CollisionShape3D>();
    shape->SetName("arm_col");
    auto box = MakeRef<BoxShape3D>();
    box->SetSize(Vector3{static_cast<RealType>(0.2), static_cast<RealType>(0.08), static_cast<RealType>(0.08)});
    shape->SetShape(box);
    arm->AddChild(shape);

    return robot;
}

TEST(TestPhysicsSettingsAndInitialState, physics_settings_node_roundtrip_and_validation) {
    TempProjectGuard project("roundtrip");

    auto* root = Object::New<Node3D>();
    root->SetName("world");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    EXPECT_TRUE(ps->IsEnabled());
    EXPECT_TRUE(ps->GetEnableMultiCcd());
    EXPECT_FALSE(ps->GetDisableNativeCcd());
    EXPECT_FALSE(ps->GetEnableSleep());
    EXPECT_FALSE(ps->GetEnableContactOverride());
    EXPECT_EQ(ps->GetMemorySizeMb(), 0);

    // Invalid property mutations must be rejected without corrupting existing values.
    ps->SetFixedTimeStep(static_cast<RealType>(0.0));
    ps->SetFixedTimeStep(static_cast<RealType>(-0.001));
    EXPECT_NEAR(ps->GetFixedTimeStep(), 0.002, 1e-7);
    ps->SetIterations(-5);
    EXPECT_EQ(ps->GetIterations(), 100);
    ps->SetImpedanceRatio(static_cast<RealType>(0.0));
    EXPECT_NEAR(ps->GetImpedanceRatio(), 1.0, 1e-7);
    ps->SetMemorySizeMb(-16);
    EXPECT_EQ(ps->GetMemorySizeMb(), 0);
    ps->SetOverrideSolref({static_cast<RealType>(0.01)});
    EXPECT_EQ(ps->GetOverrideSolref().size(), 2u);
    ps->SetOverrideFriction({static_cast<RealType>(-1.0), static_cast<RealType>(1.0),
                             static_cast<RealType>(0.01), static_cast<RealType>(0.001),
                             static_cast<RealType>(0.001)});
    EXPECT_NEAR(ps->GetOverrideFriction()[0], 1.0, 1e-6);

    // Author full custom configuration.
    ps->SetGravity(Vector3{static_cast<RealType>(0.0), static_cast<RealType>(0.0), static_cast<RealType>(-1.62)});
    ps->SetFixedTimeStep(static_cast<RealType>(0.001));
    ps->SetSolver(PhysicsSolverType::ConjugateGradient);
    ps->SetIntegrator(PhysicsIntegratorType::ImplicitFast);
    ps->SetCone(PhysicsFrictionConeType::Elliptic);
    ps->SetJacobian(PhysicsJacobianType::Dense);
    ps->SetIterations(80);
    ps->SetLineSearchIterations(40);
    ps->SetNoSlipIterations(4);
    ps->SetConvexCollisionIterations(45);
    ps->SetTolerance(static_cast<RealType>(1.0e-7));
    ps->SetLineSearchTolerance(static_cast<RealType>(0.02));
    ps->SetNoSlipTolerance(static_cast<RealType>(2.0e-6));
    ps->SetConvexCollisionTolerance(static_cast<RealType>(3.0e-6));
    ps->SetImpedanceRatio(static_cast<RealType>(10.0));
    ps->SetEnableMultiCcd(false);
    ps->SetDisableNativeCcd(true);
    ps->SetEnableSleep(true);
    ps->SetEnableContactOverride(true);
    ps->SetOverrideMargin(static_cast<RealType>(0.002));
    ps->SetOverrideSolref({static_cast<RealType>(0.01), static_cast<RealType>(0.9)});
    ps->SetOverrideSolimp({static_cast<RealType>(0.85), static_cast<RealType>(0.95),
                           static_cast<RealType>(0.002), static_cast<RealType>(0.5),
                           static_cast<RealType>(2.0)});
    ps->SetOverrideFriction({static_cast<RealType>(0.8), static_cast<RealType>(0.7),
                             static_cast<RealType>(0.01), static_cast<RealType>(0.002),
                             static_cast<RealType>(0.003)});
    ps->SetMemorySizeMb(32);
    ps->SetDynamicAttachmentPoolMode(DynamicAttachmentPoolMode::Explicit);
    ps->SetWeldSlotCapacity(4);
    ps->SetConnectSlotCapacity(2);
    root->AddChild(ps);

    auto packed = MakeRef<PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    ASSERT_TRUE(ResourceSaver::Save(packed, "res://physics_settings.jscn"));
    Object::Delete(root);

    auto reloaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://physics_settings.jscn",
                                 "PackedScene",
                                 ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded.IsValid());
    Node* inst = reloaded->Instantiate();
    ASSERT_NE(inst, nullptr);

    auto* rps = Object::PointerCastTo<PhysicsSettings>(inst->GetNodeOrNull(NodePath("PhysicsSettings")));
    ASSERT_NE(rps, nullptr);
    EXPECT_TRUE(rps->IsEnabled());
    EXPECT_NEAR(rps->GetGravity().z(), -1.62, 1e-5);
    EXPECT_NEAR(rps->GetFixedTimeStep(), 0.001, 1e-7);
    EXPECT_EQ(rps->GetSolver(), PhysicsSolverType::ConjugateGradient);
    EXPECT_EQ(rps->GetIntegrator(), PhysicsIntegratorType::ImplicitFast);
    EXPECT_EQ(rps->GetCone(), PhysicsFrictionConeType::Elliptic);
    EXPECT_EQ(rps->GetJacobian(), PhysicsJacobianType::Dense);
    EXPECT_EQ(rps->GetIterations(), 80);
    EXPECT_EQ(rps->GetLineSearchIterations(), 40);
    EXPECT_EQ(rps->GetNoSlipIterations(), 4);
    EXPECT_EQ(rps->GetConvexCollisionIterations(), 45);
    EXPECT_NEAR(rps->GetTolerance(), 1.0e-7, 1e-10);
    EXPECT_NEAR(rps->GetLineSearchTolerance(), 0.02, 1e-6);
    EXPECT_NEAR(rps->GetNoSlipTolerance(), 2.0e-6, 1e-9);
    EXPECT_NEAR(rps->GetConvexCollisionTolerance(), 3.0e-6, 1e-9);
    EXPECT_NEAR(rps->GetImpedanceRatio(), 10.0, 1e-5);
    EXPECT_FALSE(rps->GetEnableMultiCcd());
    EXPECT_TRUE(rps->GetDisableNativeCcd());
    EXPECT_TRUE(rps->GetEnableSleep());
    EXPECT_TRUE(rps->GetEnableContactOverride());
    EXPECT_NEAR(rps->GetOverrideMargin(), 0.002, 1e-6);
    ASSERT_EQ(rps->GetOverrideSolref().size(), 2u);
    EXPECT_NEAR(rps->GetOverrideSolref()[0], 0.01, 1e-6);
    EXPECT_NEAR(rps->GetOverrideSolref()[1], 0.9, 1e-6);
    ASSERT_EQ(rps->GetOverrideSolimp().size(), 5u);
    EXPECT_NEAR(rps->GetOverrideSolimp()[0], 0.85, 1e-6);
    ASSERT_EQ(rps->GetOverrideFriction().size(), 5u);
    EXPECT_NEAR(rps->GetOverrideFriction()[0], 0.8, 1e-6);
    EXPECT_EQ(rps->GetMemorySizeMb(), 32);
    EXPECT_EQ(rps->GetDynamicAttachmentPoolMode(), DynamicAttachmentPoolMode::Explicit);
    EXPECT_EQ(rps->GetWeldSlotCapacity(), 4);
    EXPECT_EQ(rps->GetConnectSlotCapacity(), 2);

    Object::Delete(inst);
}

TEST(TestPhysicsSettingsAndInitialState, multiple_enabled_physics_settings_fail_closed) {
    auto* root = Object::New<Node3D>();
    root->SetName("world");
    root->AddChild(CreateSimplePendulumRobot());

    auto* ps1 = Object::New<PhysicsSettings>();
    ps1->SetName("PrimarySettings");
    ps1->SetIntegrator(PhysicsIntegratorType::ImplicitFast);
    root->AddChild(ps1);

    auto* ps2 = Object::New<PhysicsSettings>();
    ps2->SetName("DuplicateSettings");
    ps2->SetIntegrator(PhysicsIntegratorType::RungeKutta4);
    root->AddChild(ps2);

    CompiledPhysicsScene compiled;
    std::string error;
    EXPECT_FALSE(PhysicsSceneCompiler::Compile(root, &compiled, &error));
    EXPECT_NE(error.find("/world/PrimarySettings"), std::string::npos) << error;
    EXPECT_NE(error.find("/world/DuplicateSettings"), std::string::npos) << error;

    SimulationServer sim(PhysicsBackendType::Null, false);
    EXPECT_FALSE(sim.BuildWorldFromScene(root));
    EXPECT_FALSE(sim.HasWorld());
    EXPECT_FALSE(sim.HasSceneAuthoredPhysicsSettings());

    // Disabling the second PhysicsSettings node allows compilation with the single enabled node.
    ps2->SetEnabled(false);
    compiled = {};
    error.clear();
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(root, &compiled, &error)) << error;
    ASSERT_TRUE(compiled.snapshot.authored_world_settings.has_value());
    EXPECT_EQ(compiled.snapshot.authored_world_settings->mujoco_solver.integrator,
              PhysicsIntegratorType::ImplicitFast);
    EXPECT_EQ(compiled.snapshot.authored_world_settings_path, "/world/PrimarySettings");

    ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();
    EXPECT_TRUE(sim.HasSceneAuthoredPhysicsSettings());
    EXPECT_EQ(sim.GetSceneAuthoredPhysicsSettingsPath(), "/world/PrimarySettings");
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.integrator,
              PhysicsIntegratorType::ImplicitFast);

    sim.ClearWorld();
    Object::Delete(root);
}

TEST(TestPhysicsSettingsAndInitialState, physics_settings_precedence_mujoco_batch_and_isolation) {
#ifdef GOBOT_HAS_MUJOCO
    auto* world_a = Object::New<Node3D>();
    world_a->SetName("world_a");
    world_a->AddChild(CreateSimplePendulumRobot("pendulum_a"));

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetGravity(Vector3{static_cast<RealType>(0.0), static_cast<RealType>(0.0), static_cast<RealType>(-3.71)});
    ps->SetFixedTimeStep(static_cast<RealType>(0.001));
    ps->SetIntegrator(PhysicsIntegratorType::ImplicitFast);
    ps->SetCone(PhysicsFrictionConeType::Elliptic);
    ps->SetImpedanceRatio(static_cast<RealType>(10.0));
    ps->SetEnableMultiCcd(false);
    ps->SetDisableNativeCcd(true);
    ps->SetEnableSleep(false);
    ps->SetEnableContactOverride(true);
    ps->SetOverrideMargin(static_cast<RealType>(0.003));
    ps->SetMemorySizeMb(16);
    ps->SetDynamicAttachmentPoolMode(DynamicAttachmentPoolMode::Explicit);
    ps->SetWeldSlotCapacity(2);
    ps->SetConnectSlotCapacity(1);
    world_a->AddChild(ps);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    sim.SetPaused(false);
    ASSERT_TRUE(sim.BuildWorldFromScene(world_a)) << sim.GetLastError();

    // 1. Read-only effective settings query matches scene-authored PhysicsSettings.
    const PhysicsWorldSettings& eff = sim.GetEffectivePhysicsSettings();
    EXPECT_TRUE(sim.HasSceneAuthoredPhysicsSettings());
    EXPECT_EQ(sim.GetSceneAuthoredPhysicsSettingsPath(), "/world_a/PhysicsSettings");
    EXPECT_FALSE(sim.GetPhysicsSettingsOverrideMask().HasAny());
    EXPECT_NEAR(eff.gravity.z(), -3.71, 1e-5);
    EXPECT_NEAR(eff.fixed_time_step, 0.001, 1e-7);
    EXPECT_EQ(eff.mujoco_solver.integrator, PhysicsIntegratorType::ImplicitFast);
    EXPECT_EQ(eff.mujoco_solver.cone, PhysicsFrictionConeType::Elliptic);
    EXPECT_NEAR(eff.mujoco_solver.impedance_ratio, 10.0, 1e-5);
    EXPECT_FALSE(eff.mujoco_solver.enable_multiccd);
    EXPECT_TRUE(eff.mujoco_solver.disable_nativeccd);
    EXPECT_FALSE(eff.mujoco_solver.enable_sleep);
    EXPECT_TRUE(eff.mujoco_solver.enable_contact_override);
    EXPECT_NEAR(eff.mujoco_solver.override_margin, 0.003, 1e-6);
    EXPECT_EQ(eff.mujoco_solver.memory_size_mb, 16);

    // 2. Compiled MuJoCo mjModel reflects every authored option, flag, memory budget, and pool.
    auto mj_world = dynamic_pointer_cast<MuJoCoPhysicsWorld>(sim.GetWorld());
    ASSERT_TRUE(mj_world.IsValid());
    const MuJoCoPhysicsWorld::Diagnostics diag = mj_world->GetDiagnostics();
    EXPECT_NEAR(diag.timestep, 0.001, 1e-7);
    EXPECT_NEAR(diag.gravity.z(), -3.71, 1e-5);
    EXPECT_EQ(diag.integrator, PhysicsIntegratorType::ImplicitFast);
    EXPECT_EQ(diag.cone, PhysicsFrictionConeType::Elliptic);
    EXPECT_NEAR(diag.impedance_ratio, 10.0, 1e-5);
    EXPECT_FALSE(diag.enable_multiccd);
    EXPECT_TRUE(diag.disable_nativeccd);
    EXPECT_FALSE(diag.enable_sleep);
    EXPECT_TRUE(diag.enable_contact_override);
    EXPECT_NEAR(diag.override_margin, 0.003, 1e-6);
    EXPECT_GE(diag.arena_memory_bytes, 16ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(mj_world->GetDynamicAttachmentPoolCapacity().weld_slots, 2u);
    EXPECT_EQ(mj_world->GetDynamicAttachmentPoolCapacity().connect_slots, 1u);

    // 3. Batch environments inherit effective settings and step at authored timestep 0.001.
    ASSERT_TRUE(sim.ConfigureEnvironmentBatch(3)) << sim.GetLastError();
    ASSERT_TRUE(sim.StepEnvironmentBatch(2)) << sim.GetLastError();
    EXPECT_NEAR(sim.GetSimulationTime(), 0.002, 1e-6);

    // 4. Imperative override takes precedence only on overridden fields; Clear restores scene value.
    sim.SetGravity(Vector3{static_cast<RealType>(0.0), static_cast<RealType>(0.0), static_cast<RealType>(-5.5)});
    EXPECT_NEAR(sim.GetEffectivePhysicsSettings().gravity.z(), -5.5, 1e-5);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.integrator,
              PhysicsIntegratorType::ImplicitFast);
    EXPECT_NEAR(mj_world->GetDiagnostics().gravity.z(), -5.5, 1e-5);

    sim.ClearPhysicsWorldSettingsOverrides();
    EXPECT_NEAR(sim.GetEffectivePhysicsSettings().gravity.z(), -3.71, 1e-5);
    EXPECT_NEAR(mj_world->GetDiagnostics().gravity.z(), -3.71, 1e-5);

    // 4b. Scene-authored enable_sleep=true compiles to MJCF artifact, fails closed in MuJoCoBatch,
    //     and can be explicitly overridden back to false via imperative solver mask.
    ps->SetEnableSleep(true);
    {
        CompiledPhysicsScene sleep_compiled;
        std::string sleep_err;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(world_a, &sleep_compiled, &sleep_err)) << sleep_err;
        PhysicsSceneArtifact sleep_artifact;
        ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
                PhysicsBackendType::MuJoCoCpu,
                sleep_compiled.snapshot,
                *sleep_compiled.snapshot.authored_world_settings,
                &sleep_artifact,
                &sleep_err))
                << sleep_err;
        EXPECT_NE(sleep_artifact.content.find("sleep=\"enable\""), std::string::npos);

        EXPECT_FALSE(sim.BuildWorldFromScene(world_a));
        EXPECT_NE(sim.GetLastError().find("sleep"), std::string::npos) << sim.GetLastError();

        MuJoCoSolverSettings sleep_override;
        sleep_override.enable_sleep = false;
        PhysicsWorldSettingsOverrideMask sleep_mask;
        sleep_mask.enable_sleep = true;
        sim.SetMuJoCoSolverSettingsMasked(sleep_override, sleep_mask);
        ASSERT_TRUE(sim.BuildWorldFromScene(world_a)) << sim.GetLastError();
        EXPECT_FALSE(sim.GetEffectivePhysicsSettings().mujoco_solver.enable_sleep);
        EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.integrator,
                  PhysicsIntegratorType::ImplicitFast);
        sim.ClearPhysicsWorldSettingsOverrides();
        ps->SetEnableSleep(false);
    }

    // 5. Clearing world and building a second scene WITHOUT PhysicsSettings does not leak settings.
    sim.ClearWorld();
    auto* world_b = CreateSimplePendulumRobot("pendulum_b");
    ASSERT_TRUE(sim.BuildWorldFromScene(world_b)) << sim.GetLastError();
    EXPECT_FALSE(sim.HasSceneAuthoredPhysicsSettings());
    const PhysicsWorldSettings& eff_b = sim.GetEffectivePhysicsSettings();
    EXPECT_NEAR(eff_b.gravity.z(), -9.81, 1e-5);
    EXPECT_NEAR(eff_b.fixed_time_step, 0.002, 1e-7);
    EXPECT_EQ(eff_b.mujoco_solver.integrator, PhysicsIntegratorType::Euler);
    EXPECT_EQ(eff_b.mujoco_solver.cone, PhysicsFrictionConeType::Pyramidal);
    EXPECT_TRUE(eff_b.mujoco_solver.enable_multiccd);
    EXPECT_FALSE(eff_b.mujoco_solver.disable_nativeccd);
    EXPECT_FALSE(eff_b.mujoco_solver.enable_sleep);

    sim.ClearWorld();
    Object::Delete(world_a);
    Object::Delete(world_b);
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

TEST(TestPhysicsSettingsAndInitialState, scene_play_session_restores_imperative_overrides_on_stop) {
    ProjectSettings project_settings;
    SimulationServer sim(PhysicsBackendType::Null, false);
    EngineContext context(&project_settings, &sim);

    sim.SetGravity(Vector3{static_cast<RealType>(0.0), static_cast<RealType>(0.0), static_cast<RealType>(-9.81)});
    sim.ClearPhysicsWorldSettingsOverrides();
    EXPECT_FALSE(sim.GetPhysicsSettingsOverrideMask().HasAny());

    auto* edited_root = Object::New<Node3D>();
    edited_root->SetName("edited_world");
    edited_root->AddChild(CreateSimplePendulumRobot());
    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetIntegrator(PhysicsIntegratorType::ImplicitFast);
    ps->SetGravity(Vector3{static_cast<RealType>(0.0), static_cast<RealType>(0.0), static_cast<RealType>(-1.62)});
    edited_root->AddChild(ps);

    ScenePlaySession session;
    ScenePlayStartOptions opts;
    opts.run_node_scripts = false;
    ASSERT_TRUE(session.Start(edited_root, &context, opts)) << session.GetLastError();

    ASSERT_TRUE(sim.BuildWorldFromScene(session.GetRuntimeRoot())) << sim.GetLastError();
    EXPECT_NEAR(sim.GetEffectivePhysicsSettings().gravity.z(), -1.62, 1e-5);
    // Simulate a script overriding imperative settings during Play.
    sim.SetGravity(Vector3{static_cast<RealType>(0.0), static_cast<RealType>(0.0), static_cast<RealType>(-20.0)});
    sim.SetFixedTimeStep(static_cast<RealType>(0.005));
    EXPECT_TRUE(sim.GetPhysicsSettingsOverrideMask().gravity);
    EXPECT_TRUE(sim.GetPhysicsSettingsOverrideMask().fixed_time_step);

    session.Stop();

    // After Stop(), both the scene's PhysicsSettings AND the Play-time imperative overrides are reverted.
    EXPECT_FALSE(sim.HasWorld());
    EXPECT_FALSE(sim.HasSceneAuthoredPhysicsSettings());
    EXPECT_FALSE(sim.GetPhysicsSettingsOverrideMask().HasAny());
    EXPECT_NEAR(sim.GetEffectivePhysicsSettings().gravity.z(), -9.81, 1e-5);
    EXPECT_NEAR(sim.GetEffectivePhysicsSettings().fixed_time_step, 0.002, 1e-7);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.integrator, PhysicsIntegratorType::Euler);

    Object::Delete(edited_root);
}

} // namespace
