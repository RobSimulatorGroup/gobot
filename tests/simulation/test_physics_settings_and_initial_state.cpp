/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef GOBOT_HAS_MUJOCO
#include <mujoco/mujoco.h>
#endif

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_format_mjcf.hpp"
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
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/scene_tree.hpp"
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

#ifdef GOBOT_HAS_MUJOCO
struct MjModelDeleter {
    void operator()(mjModel* model) const {
        if (model != nullptr) {
            mj_deleteModel(model);
        }
    }
};
using UniqueMjModel = std::unique_ptr<mjModel, MjModelDeleter>;

UniqueMjModel CompileMuJoCoXml(const std::string& xml, std::string* out_error) {
    char error[1024] = {};
    std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)> spec(
            mj_parseXMLString(xml.c_str(), nullptr, error, sizeof(error)), mj_deleteSpec);
    if (!spec) {
        if (out_error != nullptr) {
            *out_error = error;
        }
        return nullptr;
    }
    UniqueMjModel model(mj_compile(spec.get(), nullptr));
    if (!model && out_error != nullptr) {
        const char* compile_err = mjs_getError(spec.get());
        *out_error = compile_err != nullptr ? compile_err : "mj_compile failed";
    }
    return model;
}
#endif

Node* FindNodeRecursive(Node* root, const std::string& name) {
    if (root == nullptr) {
        return nullptr;
    }
    if (root->GetName() == name) {
        return root;
    }
    for (std::size_t i = 0; i < root->GetChildCount(); ++i) {
        if (Node* found = FindNodeRecursive(root->GetChild(static_cast<int>(i)), name)) {
            return found;
        }
    }
    return nullptr;
}

Robot3D* CreateTwoLinkArmRobot(const std::string& name = "two_link_arm") {
    auto* robot = Object::New<Robot3D>();
    robot->SetName(name);

    auto* base = Object::New<Link3D>();
    base->SetName("base");
    robot->AddChild(base);

    auto* j1 = Object::New<Joint3D>();
    j1->SetName("j1");
    j1->SetJointType(JointType::Revolute);
    j1->SetParentLink("base");
    j1->SetChildLink("arm1");
    j1->SetAxis(Vector3::UnitY());
    j1->SetLowerLimit(static_cast<RealType>(-3.14));
    j1->SetUpperLimit(static_cast<RealType>(3.14));
    j1->SetDriveMode(JointDriveMode::Position);
    j1->SetDriveStiffness(static_cast<RealType>(200.0));
    j1->SetDriveDamping(static_cast<RealType>(15.0));
    j1->SetEffortLimit(static_cast<RealType>(50.0));
    base->AddChild(j1);

    auto* arm1 = Object::New<Link3D>();
    arm1->SetName("arm1");
    arm1->SetPosition(Vector3{static_cast<RealType>(0.4), static_cast<RealType>(0.0), static_cast<RealType>(0.0)});
    arm1->SetHasInertial(true);
    arm1->SetMass(static_cast<RealType>(1.2));
    arm1->SetInertiaDiagonal(
            Vector3{static_cast<RealType>(0.04), static_cast<RealType>(0.04), static_cast<RealType>(0.04)});
    auto* arm1_col = Object::New<CollisionShape3D>();
    arm1_col->SetName("arm1_col");
    auto arm1_box = MakeRef<BoxShape3D>();
    arm1_box->SetSize(Vector3{static_cast<RealType>(0.3), static_cast<RealType>(0.08), static_cast<RealType>(0.08)});
    arm1_col->SetShape(arm1_box);
    arm1->AddChild(arm1_col);
    j1->AddChild(arm1);

    auto* j2 = Object::New<Joint3D>();
    j2->SetName("j2");
    j2->SetJointType(JointType::Revolute);
    j2->SetParentLink("arm1");
    j2->SetChildLink("arm2");
    j2->SetPosition(Vector3{static_cast<RealType>(0.4), static_cast<RealType>(0.0), static_cast<RealType>(0.0)});
    j2->SetAxis(Vector3::UnitZ());
    j2->SetLowerLimit(static_cast<RealType>(-3.14));
    j2->SetUpperLimit(static_cast<RealType>(3.14));
    j2->SetDriveMode(JointDriveMode::Position);
    j2->SetDriveStiffness(static_cast<RealType>(150.0));
    j2->SetDriveDamping(static_cast<RealType>(12.0));
    j2->SetEffortLimit(static_cast<RealType>(40.0));
    arm1->AddChild(j2);

    auto* arm2 = Object::New<Link3D>();
    arm2->SetName("arm2");
    arm2->SetPosition(Vector3{static_cast<RealType>(0.3), static_cast<RealType>(0.0), static_cast<RealType>(0.0)});
    arm2->SetHasInertial(true);
    arm2->SetMass(static_cast<RealType>(0.8));
    arm2->SetInertiaDiagonal(
            Vector3{static_cast<RealType>(0.02), static_cast<RealType>(0.02), static_cast<RealType>(0.02)});
    auto* arm2_col = Object::New<CollisionShape3D>();
    arm2_col->SetName("arm2_col");
    auto arm2_box = MakeRef<BoxShape3D>();
    arm2_box->SetSize(Vector3{static_cast<RealType>(0.2), static_cast<RealType>(0.06), static_cast<RealType>(0.06)});
    arm2_col->SetShape(arm2_box);
    arm2->AddChild(arm2_col);
    j2->AddChild(arm2);

    return robot;
}

TEST(TestPhysicsSettingsAndInitialState, explicit_zero_initial_position_override_survives_roundtrip_and_expand_instances) {
    TempProjectGuard project("explicit_zero_override");
    ProjectSettings::Scope scope(&project.settings);

    const PhysicsBackendType backend =
#ifdef GOBOT_HAS_MUJOCO
            PhysicsBackendType::MuJoCoCpu;
#else
            PhysicsBackendType::Null;
#endif

    // Variant A: source robot has joint_position=0.0, initial_position=0.5 (authored);
    // instance overrides initial_position=0.0 -> must stay 0.0 across PreserveInstances AND ExpandInstances.
    {
        auto* source_robot = CreateSimplePendulumRobot("pendulum_a");
        auto* source_joint = Object::PointerCastTo<Joint3D>(FindNodeRecursive(source_robot, "hinge"));
        ASSERT_NE(source_joint, nullptr);
        source_joint->SetInitialPosition(static_cast<RealType>(0.5));
        EXPECT_TRUE(source_joint->HasAuthoredInitialPosition());

        Ref<PackedScene> source_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(source_packed->Pack(source_robot));
        ASSERT_TRUE(ResourceSaver::Save(source_packed, "res://robot_authored_05.jscn", ResourceSaverFlags::None));
        Object::Delete(source_robot);

        Ref<PackedScene> loaded_source = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://robot_authored_05.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(loaded_source.IsValid());

        auto* world = Object::New<Node3D>();
        world->SetName("world_a");
        Node* instance = loaded_source->Instantiate();
        ASSERT_NE(instance, nullptr);
        instance->SetSceneInstance(loaded_source);
        world->AddChild(instance);

        ASSERT_TRUE(instance->SetPropertyOverride(
                NodePath("base/hinge"), "initial_position", Variant(static_cast<RealType>(0.0))));
        auto* inst_joint = Object::PointerCastTo<Joint3D>(FindNodeRecursive(instance, "hinge"));
        ASSERT_NE(inst_joint, nullptr);
        EXPECT_NEAR(inst_joint->GetInitialPosition(), 0.0, 1e-6);
        EXPECT_TRUE(inst_joint->HasAuthoredInitialPosition());

        // Save with PreserveInstances, reload, instantiate, verify start qpos == 0.0.
        Ref<PackedScene> ws_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(ws_packed->Pack(world));
        ASSERT_TRUE(ResourceSaver::Save(ws_packed, "res://ws_preserve_a.jscn", ResourceSaverFlags::None));

        Ref<PackedScene> ws_reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://ws_preserve_a.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(ws_reloaded.IsValid());
        Node* ws_node = ws_reloaded->Instantiate();
        ASSERT_NE(ws_node, nullptr);
        auto* reloaded_joint = Object::PointerCastTo<Joint3D>(FindNodeRecursive(ws_node, "hinge"));
        ASSERT_NE(reloaded_joint, nullptr);
        EXPECT_NEAR(reloaded_joint->GetInitialPosition(), 0.0, 1e-6);
        EXPECT_TRUE(reloaded_joint->HasAuthoredInitialPosition());

        SimulationServer sim(backend, false);
        ASSERT_TRUE(sim.BuildWorldFromScene(ws_node)) << sim.GetLastError();
        EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, 0.0, 1e-6);
        sim.ClearWorld();

        // Pack with ExpandInstances (as ScenePlaySession does on Play!), reload, verify start qpos == 0.0.
        Ref<PackedScene> expanded_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(expanded_packed->Pack(ws_node, PackedScene::PackMode::ExpandInstances));
        ASSERT_TRUE(ResourceSaver::Save(expanded_packed, "res://ws_expanded_a.jscn", ResourceSaverFlags::None));
        Ref<PackedScene> expanded_reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://ws_expanded_a.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(expanded_reloaded.IsValid());
        Node* expanded_node = expanded_reloaded->Instantiate();
        ASSERT_NE(expanded_node, nullptr);
        auto* expanded_joint = Object::PointerCastTo<Joint3D>(FindNodeRecursive(expanded_node, "hinge"));
        ASSERT_NE(expanded_joint, nullptr);
        EXPECT_NEAR(expanded_joint->GetInitialPosition(), 0.0, 1e-6);
        EXPECT_TRUE(expanded_joint->HasAuthoredInitialPosition());
        ASSERT_TRUE(sim.BuildWorldFromScene(expanded_node)) << sim.GetLastError();
        EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, 0.0, 1e-6);
        sim.ClearWorld();

        Object::Delete(expanded_node);
        Object::Delete(ws_node);
        Object::Delete(world);
    }

    // Variant B: source robot has legacy joint_position=0.5 with UNAUTHORED initial_position;
    // plain instance starts at 0.5, overridden instance starts at 0.0 (even after ExpandInstances),
    // and ClearPropertyOverride restores legacy 0.5 fallback.
    {
        auto* legacy_robot = CreateSimplePendulumRobot("pendulum_legacy");
        auto* legacy_joint = Object::PointerCastTo<Joint3D>(FindNodeRecursive(legacy_robot, "hinge"));
        ASSERT_NE(legacy_joint, nullptr);
        legacy_joint->SetJointPosition(static_cast<RealType>(0.5));
        EXPECT_FALSE(legacy_joint->HasAuthoredInitialPosition());

        Ref<PackedScene> legacy_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(legacy_packed->Pack(legacy_robot));
        ASSERT_TRUE(ResourceSaver::Save(legacy_packed, "res://robot_legacy_05.jscn", ResourceSaverFlags::None));
        Object::Delete(legacy_robot);

        Ref<PackedScene> loaded_legacy = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://robot_legacy_05.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(loaded_legacy.IsValid());

        // Plain legacy load starts at 0.5.
        Node* plain_inst = loaded_legacy->Instantiate();
        ASSERT_NE(plain_inst, nullptr);
        auto* plain_joint = Object::PointerCastTo<Joint3D>(FindNodeRecursive(plain_inst, "hinge"));
        ASSERT_NE(plain_joint, nullptr);
        EXPECT_FALSE(plain_joint->HasAuthoredInitialPosition());
        SimulationServer sim(backend, false);
        ASSERT_TRUE(sim.BuildWorldFromScene(plain_inst)) << sim.GetLastError();
        EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, 0.5, 1e-6);
        sim.ClearWorld();
        Object::Delete(plain_inst);

        // Instance overriding initial_position=0.0 starts at 0.0 across PreserveInstances AND ExpandInstances.
        auto* world = Object::New<Node3D>();
        world->SetName("world_b");
        Node* instance = loaded_legacy->Instantiate();
        ASSERT_NE(instance, nullptr);
        instance->SetSceneInstance(loaded_legacy);
        world->AddChild(instance);

        ASSERT_TRUE(instance->SetPropertyOverride(
                NodePath("base/hinge"), "initial_position", Variant(static_cast<RealType>(0.0))));

        Ref<PackedScene> ws_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(ws_packed->Pack(world));
        ASSERT_TRUE(ResourceSaver::Save(ws_packed, "res://ws_preserve_b.jscn", ResourceSaverFlags::None));
        Ref<PackedScene> ws_reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://ws_preserve_b.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(ws_reloaded.IsValid());
        Node* ws_node = ws_reloaded->Instantiate();
        ASSERT_NE(ws_node, nullptr);

        ASSERT_TRUE(sim.BuildWorldFromScene(ws_node)) << sim.GetLastError();
        EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, 0.0, 1e-6);
        sim.ClearWorld();

        Ref<PackedScene> expanded_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(expanded_packed->Pack(ws_node, PackedScene::PackMode::ExpandInstances));
        Node* expanded_node = expanded_packed->Instantiate();
        ASSERT_NE(expanded_node, nullptr);
        ASSERT_TRUE(sim.BuildWorldFromScene(expanded_node)) << sim.GetLastError();
        EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, 0.0, 1e-6);
        sim.ClearWorld();
        Object::Delete(expanded_node);

        // Clearing the instance override reverts to unauthored initial_position -> legacy 0.5 fallback!
        Node* ws_inst = ws_node->GetChild(0);
        ASSERT_NE(ws_inst, nullptr);
        ASSERT_TRUE(ws_inst->ClearPropertyOverride(NodePath("base/hinge"), "initial_position"));
        auto* cleared_joint = Object::PointerCastTo<Joint3D>(FindNodeRecursive(ws_inst, "hinge"));
        ASSERT_NE(cleared_joint, nullptr);
        EXPECT_FALSE(cleared_joint->HasAuthoredInitialPosition());
        ASSERT_TRUE(sim.BuildWorldFromScene(ws_node)) << sim.GetLastError();
        EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, 0.5, 1e-6);
        sim.ClearWorld();

        Object::Delete(ws_node);
        Object::Delete(world);
    }

    // Variant C & D: Standalone Joint3D with joint_position=0.5, SetNodePropertyCommand initial_position=0.0,
    // verify roundtrip == 0.0 and Undo restores unauthored fallback to 0.5.
    {
        auto* robot = CreateSimplePendulumRobot("pendulum_undo");
        auto* joint = Object::PointerCastTo<Joint3D>(FindNodeRecursive(robot, "hinge"));
        ASSERT_NE(joint, nullptr);
        joint->SetJointPosition(static_cast<RealType>(0.5));
        EXPECT_FALSE(joint->HasAuthoredInitialPosition());

        SceneCommandStack stack;
        ASSERT_TRUE(stack.Execute(std::make_unique<SetNodePropertyCommand>(
                joint->GetInstanceId(), "initial_position", Variant(static_cast<RealType>(0.0)), false)));
        EXPECT_TRUE(joint->HasAuthoredInitialPosition());
        EXPECT_NEAR(joint->GetInitialPosition(), 0.0, 1e-6);

        Ref<PackedScene> packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, "res://standalone_zero.jscn", ResourceSaverFlags::None));
        Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://standalone_zero.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        Node* reloaded_robot = reloaded->Instantiate();
        ASSERT_NE(reloaded_robot, nullptr);

        SimulationServer sim(backend, false);
        ASSERT_TRUE(sim.BuildWorldFromScene(reloaded_robot)) << sim.GetLastError();
        EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, 0.0, 1e-6);
        sim.ClearWorld();
        Object::Delete(reloaded_robot);

        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(joint->HasAuthoredInitialPosition());
        ASSERT_TRUE(sim.BuildWorldFromScene(robot)) << sim.GetLastError();
        EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, 0.5, 1e-6);
        sim.ClearWorld();

        Object::Delete(robot);
    }
}

TEST(TestPhysicsSettingsAndInitialState, pose_separation_qpos0_invweight0_and_motion_mode_no_double_displacement) {
#ifdef GOBOT_HAS_MUJOCO
    TempProjectGuard project("pose_separation");
    ProjectSettings::Scope scope(&project.settings);

    // 1. Save clean source robot at joint_reference_position=0.0 and capture baseline mjModel qpos0/body_invweight0.
    auto* source_robot = CreateTwoLinkArmRobot("arm_bot");
    Ref<PackedScene> source_packed = MakeRef<PackedScene>();
    ASSERT_TRUE(source_packed->Pack(source_robot));
    ASSERT_TRUE(ResourceSaver::Save(source_packed, "res://arm_bot.jscn", ResourceSaverFlags::None));

    CompiledPhysicsScene base_compiled;
    std::string err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(source_robot, &base_compiled, &err)) << err;
    PhysicsWorldSettings zero_g;
    zero_g.gravity = Vector3::Zero();
    zero_g.fixed_time_step = static_cast<RealType>(0.002);
    PhysicsSceneArtifact base_artifact;
    ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
            PhysicsBackendType::MuJoCoCpu, base_compiled.snapshot, zero_g, &base_artifact, &err))
            << err;
    UniqueMjModel base_model = CompileMuJoCoXml(base_artifact.content, &err);
    ASSERT_NE(base_model, nullptr) << err;
    Object::Delete(source_robot);

    // 2. Build a workstation INSIDE a real SceneTree (IsInsideTree() == true), override initial_position/velocity,
    //    switch RobotMode::Motion, and actively displace joint_position for editor preview!
    Ref<PackedScene> loaded_source = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://arm_bot.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded_source.IsValid());

    SceneTree tree;
    tree.Initialize();
    auto* world = Object::New<Node3D>();
    world->SetName("workstation");
    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetGravity(Vector3::Zero());
    world->AddChild(ps);

    Node* robot_inst = loaded_source->Instantiate();
    ASSERT_NE(robot_inst, nullptr);
    robot_inst->SetSceneInstance(loaded_source);
    world->AddChild(robot_inst);
    tree.GetRoot()->AddChild(world);
    ASSERT_TRUE(robot_inst->IsInsideTree());

    ASSERT_TRUE(robot_inst->SetPropertyOverride(
            NodePath("base/j1"), "initial_position", Variant(static_cast<RealType>(0.6))));
    ASSERT_TRUE(robot_inst->SetPropertyOverride(
            NodePath("base/j1"), "initial_velocity", Variant(static_cast<RealType>(-0.3))));
    ASSERT_TRUE(robot_inst->SetPropertyOverride(
            NodePath("base/j1/arm1/j2"), "initial_position", Variant(static_cast<RealType>(-0.45))));
    ASSERT_TRUE(robot_inst->SetPropertyOverride(
            NodePath("base/j1/arm1/j2"), "initial_velocity", Variant(static_cast<RealType>(0.25))));

    auto* robot_node = Object::PointerCastTo<Robot3D>(robot_inst);
    auto* j1 = Object::PointerCastTo<Joint3D>(FindNodeRecursive(robot_inst, "j1"));
    auto* j2 = Object::PointerCastTo<Joint3D>(FindNodeRecursive(robot_inst, "j2"));
    auto* arm1 = Object::PointerCastTo<Link3D>(FindNodeRecursive(robot_inst, "arm1"));
    ASSERT_NE(robot_node, nullptr);
    ASSERT_NE(j1, nullptr);
    ASSERT_NE(j2, nullptr);
    ASSERT_NE(arm1, nullptr);

    // Enable Motion mode and displace preview poses aggressively so live Node3D transforms diverge from assembly pose.
    robot_node->SetMode(RobotMode::Motion);
    j1->SetJointPosition(static_cast<RealType>(-0.9));
    j2->SetJointPosition(static_cast<RealType>(0.8));
    // Confirm live Node3D transform really moved in the tree (precondition for testing the IsInsideTree fix!).
    EXPECT_GT(std::abs(arm1->GetGlobalTransform().translation().z()), 0.2);

    // 3. Compile from live Motion-mode SceneTree -> qpos0 & body_invweight0 must match unposed source robot bit-for-bit!
    CompiledPhysicsScene posed_compiled;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(world, &posed_compiled, &err)) << err;
    PhysicsSceneArtifact posed_artifact;
    ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
            PhysicsBackendType::MuJoCoCpu, posed_compiled.snapshot, zero_g, &posed_artifact, &err))
            << err;
    UniqueMjModel posed_model = CompileMuJoCoXml(posed_artifact.content, &err);
    ASSERT_NE(posed_model, nullptr) << err;

    ASSERT_EQ(posed_model->nq, base_model->nq);
    ASSERT_EQ(posed_model->nbody, base_model->nbody);
    for (int i = 0; i < posed_model->nq; ++i) {
        EXPECT_NEAR(posed_model->qpos0[i], 0.0, 1e-12) << "qpos0[" << i << "]";
        EXPECT_NEAR(posed_model->qpos0[i], base_model->qpos0[i], 1e-12) << "qpos0[" << i << "]";
    }
    for (int b = 0; b < posed_model->nbody; ++b) {
        EXPECT_NEAR(posed_model->body_invweight0[2 * b + 0],
                    base_model->body_invweight0[2 * b + 0], 1e-12) << "body " << b << " trans";
        EXPECT_NEAR(posed_model->body_invweight0[2 * b + 1],
                    base_model->body_invweight0[2 * b + 1], 1e-12) << "body " << b << " rot";
    }

    // 4. Build, Reset, and ResetEnvironment must start at initial_position / initial_velocity (never joint_position)
    //    and FK must match single-applied initial_position (no double displacement!).
    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    ASSERT_TRUE(sim.BuildWorldFromScene(world)) << sim.GetLastError();
    ASSERT_TRUE(sim.ConfigureEnvironmentBatch(2)) << sim.GetLastError();

    const Vector3 expected_arm1_pos(
            static_cast<RealType>(0.4 * std::cos(0.6)),
            static_cast<RealType>(0.0),
            static_cast<RealType>(-0.4 * std::sin(0.6)));

    auto verify_state = [&](const PhysicsSceneState& st, const char* stage) {
        ASSERT_EQ(st.robots.size(), 1u) << stage;
        EXPECT_NEAR(st.robots[0].joints[0].position, 0.6, 1e-5) << stage;
        EXPECT_NEAR(st.robots[0].joints[0].velocity, -0.3, 1e-5) << stage;
        EXPECT_NEAR(st.robots[0].joints[1].position, -0.45, 1e-5) << stage;
        EXPECT_NEAR(st.robots[0].joints[1].velocity, 0.25, 1e-5) << stage;
        const Vector3 actual_arm1 = st.robots[0].links[1].global_transform.translation();
        EXPECT_NEAR(actual_arm1.x(), expected_arm1_pos.x(), 1e-4) << stage;
        EXPECT_NEAR(actual_arm1.y(), expected_arm1_pos.y(), 1e-4) << stage;
        EXPECT_NEAR(actual_arm1.z(), expected_arm1_pos.z(), 1e-4) << stage;
    };

    verify_state(*sim.GetWorld()->GetEnvironmentState(0), "after Build env0");
    verify_state(*sim.GetWorld()->GetEnvironmentState(1), "after Build env1");

    ASSERT_TRUE(sim.StepEnvironmentBatch(5)) << sim.GetLastError();
    sim.Reset();
    verify_state(*sim.GetWorld()->GetEnvironmentState(0), "after Reset");
    ASSERT_TRUE(sim.ResetEnvironment(1)) << sim.GetLastError();
    verify_state(*sim.GetWorld()->GetEnvironmentState(1), "after ResetEnvironment(1)");

    // 5. Verify non-zero joint_reference_position stays completely independent of initial_position & joint_position.
    sim.ClearWorld();
    auto* ref_robot = CreateSimplePendulumRobot("ref_bot");
    auto* ref_joint = Object::PointerCastTo<Joint3D>(FindNodeRecursive(ref_robot, "hinge"));
    ASSERT_NE(ref_joint, nullptr);
    ref_joint->SetJointReferencePosition(static_cast<RealType>(0.25));
    ref_joint->SetInitialPosition(static_cast<RealType>(0.6));
    ref_joint->SetJointPosition(static_cast<RealType>(-0.3));

    CompiledPhysicsScene ref_compiled;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(ref_robot, &ref_compiled, &err)) << err;
    PhysicsSceneArtifact ref_artifact;
    ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
            PhysicsBackendType::MuJoCoCpu, ref_compiled.snapshot, zero_g, &ref_artifact, &err))
            << err;
    UniqueMjModel ref_model = CompileMuJoCoXml(ref_artifact.content, &err);
    ASSERT_NE(ref_model, nullptr) << err;
    EXPECT_NEAR(ref_model->qpos0[0], 0.25, 1e-6);

    ASSERT_TRUE(sim.BuildWorldFromScene(ref_robot)) << sim.GetLastError();
    EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, 0.6, 1e-5);

    sim.ClearWorld();
    Object::Delete(ref_robot);
    tree.Finalize();
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

TEST(TestPhysicsSettingsAndInitialState, pre_step1_ctrl_semantics_and_reset_command_hygiene) {
#ifdef GOBOT_HAS_MUJOCO
    auto* world = Object::New<Node3D>();
    world->SetName("ctrl_world");
    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetGravity(Vector3::Zero());
    ps->SetFixedTimeStep(static_cast<RealType>(0.002));
    world->AddChild(ps);

    auto* robot = CreateSimplePendulumRobot("ctrl_bot");
    auto* joint = Object::PointerCastTo<Joint3D>(FindNodeRecursive(robot, "hinge"));
    ASSERT_NE(joint, nullptr);
    joint->SetJointReferencePosition(static_cast<RealType>(0.0));
    joint->SetInitialPosition(static_cast<RealType>(0.6));
    joint->SetDriveMode(JointDriveMode::Position);
    joint->SetDriveStiffness(static_cast<RealType>(200.0));
    joint->SetDriveDamping(static_cast<RealType>(15.0));
    joint->SetEffortLimit(static_cast<RealType>(50.0));
    world->AddChild(robot);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    sim.SetPaused(false);
    ASSERT_TRUE(sim.BuildWorldFromScene(world)) << sim.GetLastError();
    ASSERT_TRUE(sim.ConfigureEnvironmentBatch(2)) << sim.GetLastError();

    // (a) Initial state & pre-step-1 effort observation contract (d->ctrl syncs on step 1, matching test_physics_server).
    const PhysicsJointState& pre_step_env0 = sim.GetWorld()->GetEnvironmentState(0)->robots[0].joints[0];
    EXPECT_NEAR(pre_step_env0.position, 0.6, 1e-6);
    EXPECT_NEAR(pre_step_env0.velocity, 0.0, 1e-6);
    EXPECT_NEAR(pre_step_env0.target_position, 0.6, 1e-6);
    EXPECT_NEAR(pre_step_env0.effort, -50.0, 1e-3);

    // (b) Step 1 syncs d->ctrl to target_position=0.6 -> zero springback!
    ASSERT_TRUE(sim.StepEnvironmentBatch(1)) << sim.GetLastError();
    const PhysicsJointState& post_step1 = sim.GetWorld()->GetEnvironmentState(0)->robots[0].joints[0];
    EXPECT_NEAR(post_step1.position, 0.6, 1e-4);
    EXPECT_NEAR(post_step1.velocity, 0.0, 1e-3);
    EXPECT_NEAR(post_step1.effort, 0.0, 1e-3);

    // (c) Issue aggressive command on both envs, step, then verify Reset & ResetEnvironment clear stale command state.
    JointControllerCommand cmd;
    cmd.mode = PhysicsJointControlMode::Position;
    cmd.target_position = static_cast<RealType>(-1.2);
    cmd.target_effort = static_cast<RealType>(15.0);
    cmd.compensate_bias = true;
    ASSERT_TRUE(sim.GetWorld()->SetEnvironmentJointCommand(0, "ctrl_bot", "hinge", cmd));
    ASSERT_TRUE(sim.GetWorld()->SetEnvironmentJointCommand(1, "ctrl_bot", "hinge", cmd));
    ASSERT_TRUE(sim.StepEnvironmentBatch(3)) << sim.GetLastError();
    EXPECT_GT(std::abs(sim.GetWorld()->GetEnvironmentState(0)->robots[0].joints[0].position - 0.6), 1e-3);
    EXPECT_GT(std::abs(sim.GetWorld()->GetEnvironmentState(1)->robots[0].joints[0].position - 0.6), 1e-3);

    sim.Reset();
    ASSERT_TRUE(sim.ResetEnvironment(1)) << sim.GetLastError();

    for (std::size_t env = 0; env < 2; ++env) {
        const PhysicsJointState& j = sim.GetWorld()->GetEnvironmentState(env)->robots[0].joints[0];
        EXPECT_NEAR(j.position, 0.6, 1e-6) << "env " << env;
        EXPECT_NEAR(j.velocity, 0.0, 1e-6) << "env " << env;
        EXPECT_NEAR(j.target_position, 0.6, 1e-6) << "env " << env;
        EXPECT_NEAR(j.target_effort, 0.0, 1e-6) << "env " << env;
        EXPECT_FALSE(j.compensate_bias) << "env " << env;
    }

    // Subsequent step holds 0.6 with no lingering kick from stale command.
    ASSERT_TRUE(sim.StepEnvironmentBatch(2)) << sim.GetLastError();
    for (std::size_t env = 0; env < 2; ++env) {
        const PhysicsJointState& j = sim.GetWorld()->GetEnvironmentState(env)->robots[0].joints[0];
        EXPECT_NEAR(j.position, 0.6, 1e-4) << "env " << env;
        EXPECT_NEAR(j.effort, 0.0, 1e-3) << "env " << env;
    }

    sim.ClearWorld();
    Object::Delete(world);
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

TEST(TestPhysicsSettingsAndInitialState, link_and_rigid_body_initial_velocities_roundtrip_and_reset) {
    TempProjectGuard project("link_initial_vel");
    ProjectSettings::Scope scope(&project.settings);

    auto* world = Object::New<Node3D>();
    world->SetName("vel_world");
    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetGravity(Vector3::Zero());
    ps->SetFixedTimeStep(static_cast<RealType>(0.002));
    world->AddChild(ps);

    // Standalone RigidBody3D with non-zero initial linear & angular velocity.
    auto* body = Object::New<RigidBody3D>();
    body->SetName("free_box");
    body->SetPosition(Vector3{static_cast<RealType>(0.0), static_cast<RealType>(0.0), static_cast<RealType>(1.0)});
    body->SetHasInertial(true);
    body->SetMass(static_cast<RealType>(1.5));
    body->SetInertiaDiagonal(
            Vector3{static_cast<RealType>(0.05), static_cast<RealType>(0.05), static_cast<RealType>(0.05)});
    body->SetInitialLinearVelocity(
            Vector3{static_cast<RealType>(1.5), static_cast<RealType>(-0.5), static_cast<RealType>(0.25)});
    body->SetInitialAngularVelocity(
            Vector3{static_cast<RealType>(0.0), static_cast<RealType>(0.0), static_cast<RealType>(2.0)});
    auto* box_col = Object::New<CollisionShape3D>();
    box_col->SetName("box_col");
    auto box_shape = MakeRef<BoxShape3D>();
    box_shape->SetSize(Vector3{static_cast<RealType>(0.2), static_cast<RealType>(0.2), static_cast<RealType>(0.2)});
    box_col->SetShape(box_shape);
    body->AddChild(box_col);
    world->AddChild(body);

    // Floating-base Robot3D with initial velocity on base link, and a zero-velocity link to verify default omission.
    auto* floating_robot = Object::New<Robot3D>();
    floating_robot->SetName("floater");
    auto* free_joint = Object::New<Joint3D>();
    free_joint->SetName("root_free");
    free_joint->SetJointType(JointType::Floating);
    free_joint->SetChildLink("trunk");
    free_joint->SetPosition(Vector3{static_cast<RealType>(2.0), static_cast<RealType>(0.0), static_cast<RealType>(1.0)});
    floating_robot->AddChild(free_joint);

    auto* trunk = Object::New<Link3D>();
    trunk->SetName("trunk");
    trunk->SetHasInertial(true);
    trunk->SetMass(static_cast<RealType>(2.0));
    trunk->SetInertiaDiagonal(
            Vector3{static_cast<RealType>(0.08), static_cast<RealType>(0.08), static_cast<RealType>(0.08)});
    trunk->SetInitialLinearVelocity(
            Vector3{static_cast<RealType>(-0.4), static_cast<RealType>(0.8), static_cast<RealType>(0.0)});
    trunk->SetInitialAngularVelocity(
            Vector3{static_cast<RealType>(0.5), static_cast<RealType>(0.0), static_cast<RealType>(-1.0)});
    auto* trunk_col = Object::New<CollisionShape3D>();
    trunk_col->SetName("trunk_col");
    trunk_col->SetShape(box_shape);
    trunk->AddChild(trunk_col);
    free_joint->AddChild(trunk);
    world->AddChild(floating_robot);

    // Zero-velocity standalone body should omit initial velocity keys from .jscn.
    auto* still_body = Object::New<RigidBody3D>();
    still_body->SetName("still_box");
    still_body->SetPosition(Vector3{static_cast<RealType>(-2.0), static_cast<RealType>(0.0), static_cast<RealType>(1.0)});
    still_body->SetHasInertial(true);
    still_body->SetMass(static_cast<RealType>(1.0));
    still_body->SetInertiaDiagonal(
            Vector3{static_cast<RealType>(0.05), static_cast<RealType>(0.05), static_cast<RealType>(0.05)});
    auto* still_col = Object::New<CollisionShape3D>();
    still_col->SetName("still_col");
    still_col->SetShape(box_shape);
    still_body->AddChild(still_col);
    world->AddChild(still_body);

    Ref<PackedScene> packed = MakeRef<PackedScene>();
    ASSERT_TRUE(packed->Pack(world));
    ASSERT_TRUE(ResourceSaver::Save(packed, "res://vel_world.jscn", ResourceSaverFlags::None));
    Object::Delete(world);

    // Check serialized JSON omits initial velocity keys on still_box.
    std::ifstream ifs(project.dir / "vel_world.jscn");
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string jscn_text = ss.str();
    const std::size_t still_pos = jscn_text.find("\"still_box\"");
    ASSERT_NE(still_pos, std::string::npos);
    EXPECT_EQ(jscn_text.find("initial_linear_velocity", still_pos), std::string::npos);
    EXPECT_EQ(jscn_text.find("initial_angular_velocity", still_pos), std::string::npos);

    Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://vel_world.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded.IsValid());
    Node* reloaded_world = reloaded->Instantiate();
    ASSERT_NE(reloaded_world, nullptr);

    auto* reloaded_box = Object::PointerCastTo<RigidBody3D>(FindNodeRecursive(reloaded_world, "free_box"));
    ASSERT_NE(reloaded_box, nullptr);
    EXPECT_TRUE(reloaded_box->GetInitialLinearVelocity().isApprox(
            Vector3{static_cast<RealType>(1.5), static_cast<RealType>(-0.5), static_cast<RealType>(0.25)}, 1e-5));
    EXPECT_TRUE(reloaded_box->GetInitialAngularVelocity().isApprox(
            Vector3{static_cast<RealType>(0.0), static_cast<RealType>(0.0), static_cast<RealType>(2.0)}, 1e-5));

#ifdef GOBOT_HAS_MUJOCO
    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    sim.SetPaused(false);
    ASSERT_TRUE(sim.BuildWorldFromScene(reloaded_world)) << sim.GetLastError();
    ASSERT_TRUE(sim.ConfigureEnvironmentBatch(2)) << sim.GetLastError();

    auto find_link = [](const PhysicsSceneState& st, const std::string& robot_name, const std::string& link_name)
            -> const PhysicsLinkState* {
        for (const auto& r : st.robots) {
            if (r.name == robot_name) {
                for (const auto& l : r.links) {
                    if (l.link_name == link_name) {
                        return &l;
                    }
                }
            }
        }
        return nullptr;
    };

    const auto check_initial_vels = [&](std::size_t env, const char* stage) {
        const PhysicsSceneState* st = sim.GetWorld()->GetEnvironmentState(env);
        ASSERT_NE(st, nullptr) << stage;
        const PhysicsLinkState* box_l = find_link(*st, "free_box", "free_box");
        ASSERT_NE(box_l, nullptr) << stage;
        EXPECT_NEAR(box_l->linear_velocity.x(), 1.5, 1e-5) << stage;
        EXPECT_NEAR(box_l->linear_velocity.y(), -0.5, 1e-5) << stage;
        EXPECT_NEAR(box_l->linear_velocity.z(), 0.25, 1e-5) << stage;
        EXPECT_NEAR(box_l->angular_velocity.z(), 2.0, 1e-5) << stage;

        const PhysicsLinkState* trunk_l = find_link(*st, "floater", "trunk");
        ASSERT_NE(trunk_l, nullptr) << stage;
        EXPECT_NEAR(trunk_l->linear_velocity.x(), -0.4, 1e-5) << stage;
        EXPECT_NEAR(trunk_l->linear_velocity.y(), 0.8, 1e-5) << stage;
        EXPECT_NEAR(trunk_l->angular_velocity.x(), 0.5, 1e-5) << stage;
        EXPECT_NEAR(trunk_l->angular_velocity.z(), -1.0, 1e-5) << stage;
    };

    check_initial_vels(0, "after Build env0");
    check_initial_vels(1, "after Build env1");

    // Step 5 * 0.002s = 0.01s in zero gravity -> free_box translates by v * 0.01s!
    ASSERT_TRUE(sim.StepEnvironmentBatch(5)) << sim.GetLastError();
    const PhysicsLinkState* stepped_box = find_link(*sim.GetWorld()->GetEnvironmentState(0), "free_box", "free_box");
    ASSERT_NE(stepped_box, nullptr);
    EXPECT_NEAR(stepped_box->global_transform.translation().x(), 0.015, 1e-4);
    EXPECT_NEAR(stepped_box->global_transform.translation().y(), -0.005, 1e-4);
    EXPECT_NEAR(stepped_box->global_transform.translation().z(), 1.0025, 1e-4);

    // Reset & ResetEnvironment restore initial position and initial velocity identically.
    sim.Reset();
    ASSERT_TRUE(sim.ResetEnvironment(1)) << sim.GetLastError();
    check_initial_vels(0, "after Reset");
    check_initial_vels(1, "after ResetEnvironment(1)");
    EXPECT_NEAR(find_link(*sim.GetWorld()->GetEnvironmentState(0), "free_box", "free_box")
                        ->global_transform.translation()
                        .x(),
                0.0, 1e-5);
    sim.ClearWorld();
#endif

    Object::Delete(reloaded_world);
}

TEST(TestPhysicsSettingsAndInitialState, mjcf_import_physics_settings_opt_in_and_qpos0_fidelity) {
#ifdef GOBOT_HAS_MUJOCO
    TempProjectGuard project("mjcf_import_s41");
    ProjectSettings::Scope scope(&project.settings);

    const std::filesystem::path xml_path = project.dir / "world_opts.xml";
    const std::string orig_xml = R"(<mujoco model="opts_bot">
  <compiler angle="radian"/>
  <option timestep="0.004" integrator="implicitfast" cone="elliptic" impratio="8" gravity="0 0 -3.71">
    <flag multiccd="disable" override="enable"/>
  </option>
  <size memory="32M"/>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <body name="link1" pos="0.3 0 0">
        <joint name="j1" type="hinge" axis="0 1 0" ref="0" limited="true" range="-2 2"/>
        <geom name="g1" type="box" size="0.1 0.04 0.04" mass="1.0"/>
        <body name="link2" pos="0.3 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" ref="0.2" limited="true" range="-2 2"/>
          <geom name="g2" type="box" size="0.1 0.04 0.04" mass="0.8"/>
        </body>
      </body>
    </body>
  </worldbody>
  <keyframe>
    <key name="stand" qpos="0.6 -0.4"/>
  </keyframe>
</mujoco>
)";
    {
        std::ofstream ofs(xml_path);
        ofs << orig_xml;
    }

    // 1. Default loader (import_physics_settings == false): NO PhysicsSettings node, qpos0 preserved cleanly.
    Ref<ResourceFormatLoaderMJCF> default_loader = MakeRef<ResourceFormatLoaderMJCF>();
    EXPECT_FALSE(default_loader->GetImportPhysicsSettings());
    Ref<PackedScene> default_scene = dynamic_pointer_cast<PackedScene>(
            default_loader->Load(xml_path.string(), xml_path.string(), ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(default_scene.IsValid()) << default_loader->GetLastError();
    Node* default_root = default_scene->Instantiate();
    ASSERT_NE(default_root, nullptr);

    EXPECT_EQ(FindNodeRecursive(default_root, "PhysicsSettings"), nullptr);
    auto* j1 = Object::PointerCastTo<Joint3D>(FindNodeRecursive(default_root, "j1"));
    auto* j2 = Object::PointerCastTo<Joint3D>(FindNodeRecursive(default_root, "j2"));
    ASSERT_NE(j1, nullptr);
    ASSERT_NE(j2, nullptr);
    EXPECT_NEAR(j1->GetJointReferencePosition(), 0.0, 1e-6);
    EXPECT_NEAR(j1->GetMotionReferencePosition(), 0.0, 1e-6);
    EXPECT_NEAR(j1->GetInitialPosition(), 0.6, 1e-6);
    EXPECT_NEAR(j1->GetJointPosition(), 0.6, 1e-6);
    EXPECT_NEAR(j2->GetJointReferencePosition(), 0.2, 1e-6);
    EXPECT_NEAR(j2->GetMotionReferencePosition(), 0.2, 1e-6);
    EXPECT_NEAR(j2->GetInitialPosition(), -0.4, 1e-6);
    EXPECT_NEAR(j2->GetJointPosition(), -0.4, 1e-6);

    // Recompiled mjModel must match original MJCF qpos0 (0.0 and 0.2), while runtime starts at stand (0.6, -0.4)!
    CompiledPhysicsScene compiled;
    std::string err;
    ASSERT_TRUE(PhysicsSceneCompiler::Compile(default_root, &compiled, &err)) << err;
    PhysicsSceneArtifact artifact;
    ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
            PhysicsBackendType::MuJoCoCpu, compiled.snapshot, PhysicsWorldSettings{}, &artifact, &err))
            << err;
    UniqueMjModel orig_model = CompileMuJoCoXml(orig_xml, &err);
    ASSERT_NE(orig_model, nullptr) << err;
    UniqueMjModel recomp_model = CompileMuJoCoXml(artifact.content, &err);
    ASSERT_NE(recomp_model, nullptr) << err;
    EXPECT_NEAR(recomp_model->qpos0[0], orig_model->qpos0[0], 1e-6);
    EXPECT_NEAR(recomp_model->qpos0[1], orig_model->qpos0[1], 1e-6);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    ASSERT_TRUE(sim.BuildWorldFromScene(default_root)) << sim.GetLastError();
    EXPECT_FALSE(sim.HasSceneAuthoredPhysicsSettings());
    EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, 0.6, 1e-5);
    EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[1].position, -0.4, 1e-5);
    sim.ClearWorld();
    Object::Delete(default_root);

    // 2. Explicit import_physics_settings == true: emits PhysicsSettings matching <option> and <size memory>.
    Ref<ResourceFormatLoaderMJCF> opt_loader = MakeRef<ResourceFormatLoaderMJCF>();
    opt_loader->SetImportPhysicsSettings(true);
    EXPECT_TRUE(opt_loader->GetImportPhysicsSettings());
    Ref<PackedScene> opt_scene = dynamic_pointer_cast<PackedScene>(
            opt_loader->Load(xml_path.string(), xml_path.string(), ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(opt_scene.IsValid()) << opt_loader->GetLastError();
    Node* opt_root = opt_scene->Instantiate();
    ASSERT_NE(opt_root, nullptr);

    auto* ps_node = Object::PointerCastTo<PhysicsSettings>(FindNodeRecursive(opt_root, "PhysicsSettings"));
    ASSERT_NE(ps_node, nullptr);
    EXPECT_NEAR(ps_node->GetFixedTimeStep(), 0.004, 1e-7);
    EXPECT_EQ(ps_node->GetIntegrator(), PhysicsIntegratorType::ImplicitFast);
    EXPECT_EQ(ps_node->GetCone(), PhysicsFrictionConeType::Elliptic);
    EXPECT_NEAR(ps_node->GetImpedanceRatio(), 8.0, 1e-5);
    EXPECT_NEAR(ps_node->GetGravity().z(), -3.71, 1e-5);
    EXPECT_FALSE(ps_node->GetEnableMultiCcd());
    EXPECT_TRUE(ps_node->GetEnableContactOverride());
    EXPECT_EQ(ps_node->GetMemorySizeMb(), 32);

    ASSERT_TRUE(sim.BuildWorldFromScene(opt_root)) << sim.GetLastError();
    EXPECT_TRUE(sim.HasSceneAuthoredPhysicsSettings());
    EXPECT_NEAR(sim.GetEffectivePhysicsSettings().fixed_time_step, 0.004, 1e-7);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.integrator, PhysicsIntegratorType::ImplicitFast);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.memory_size_mb, 32);
    sim.ClearWorld();
    Object::Delete(opt_root);
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

TEST(TestPhysicsSettingsAndInitialState, mjcf_disable_gravity_zero_iterations_and_unsupported_flag_diagnostics) {
#ifdef GOBOT_HAS_MUJOCO
    TempProjectGuard project("mjcf_p1_p21_flags");
    ProjectSettings::Scope scope(&project.settings);

    const std::filesystem::path xml_path = project.dir / "zero_g_zero_iter.xml";
    const std::string orig_xml = R"(<mujoco model="zero_g_bot">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" iterations="0" ls_iterations="0" noslip_iterations="0" ccd_iterations="0">
    <flag gravity="disable"/>
  </option>
  <worldbody>
    <body name="slider" pos="0 0 1">
      <joint name="slide_z" type="slide" axis="0 0 1"/>
      <geom name="box" type="box" size="0.1 0.1 0.1" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>
)";
    {
        std::ofstream ofs(xml_path);
        ofs << orig_xml;
    }

    // 1. Default loader (import_physics_settings == false) emits explicit warning about skipped disable_gravity.
    Ref<ResourceFormatLoaderMJCF> default_loader = MakeRef<ResourceFormatLoaderMJCF>();
    Ref<PackedScene> skipped_scene = dynamic_pointer_cast<PackedScene>(
            default_loader->Load(xml_path.string(), xml_path.string(), ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(skipped_scene.IsValid());
    bool saw_gravity_skip_warning = false;
    for (const std::string& w : default_loader->GetLastWarnings()) {
        if (w.find("gravity=\"disable\"") != std::string::npos) {
            saw_gravity_skip_warning = true;
        }
    }
    EXPECT_TRUE(saw_gravity_skip_warning);

    // 2. Opt-in import_physics_settings == true preserves disable_gravity=true AND iterations=0 across .jscn roundtrip.
    Ref<ResourceFormatLoaderMJCF> loader = MakeRef<ResourceFormatLoaderMJCF>();
    loader->SetImportPhysicsSettings(true);
    Ref<PackedScene> imported = dynamic_pointer_cast<PackedScene>(
            loader->Load(xml_path.string(), xml_path.string(), ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(imported.IsValid()) << loader->GetLastError();
    Node* imported_root = imported->Instantiate();
    ASSERT_NE(imported_root, nullptr);

    Ref<PackedScene> saved = MakeRef<PackedScene>();
    ASSERT_TRUE(saved->Pack(imported_root));
    ASSERT_TRUE(ResourceSaver::Save(saved, "res://zero_g_zero_iter.jscn", ResourceSaverFlags::None));
    Object::Delete(imported_root);

    Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://zero_g_zero_iter.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded.IsValid());
    Node* root = reloaded->Instantiate();
    ASSERT_NE(root, nullptr);

    auto* ps = Object::PointerCastTo<PhysicsSettings>(FindNodeRecursive(root, "PhysicsSettings"));
    ASSERT_NE(ps, nullptr);
    EXPECT_TRUE(ps->GetDisableGravity());
    EXPECT_NEAR(ps->GetGravity().z(), -9.81, 1e-5);
    EXPECT_EQ(ps->GetIterations(), 0);
    EXPECT_EQ(ps->GetLineSearchIterations(), 0);
    EXPECT_EQ(ps->GetNoSlipIterations(), 0);
    EXPECT_EQ(ps->GetConvexCollisionIterations(), 0);

    // Compare 50 steps (0.1 s) against native MuJoCo 3.17 -> both must stay at exact 0 mm displacement!
    std::string err;
    UniqueMjModel orig_model = CompileMuJoCoXml(orig_xml, &err);
    ASSERT_NE(orig_model, nullptr) << err;
    std::unique_ptr<mjData, decltype(&mj_deleteData)> orig_data(mj_makeData(orig_model.get()), mj_deleteData);
    for (int i = 0; i < 50; ++i) {
        mj_step(orig_model.get(), orig_data.get());
    }
    EXPECT_NEAR(orig_data->qpos[0], 0.0, 1e-12);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    sim.SetPaused(false);
    ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();
    EXPECT_TRUE(sim.GetEffectivePhysicsSettings().mujoco_solver.disable_gravity);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.iterations, 0);

    auto mj_world = dynamic_pointer_cast<MuJoCoPhysicsWorld>(sim.GetWorld());
    ASSERT_TRUE(mj_world.IsValid());
    const MuJoCoPhysicsWorld::Diagnostics diag = mj_world->GetDiagnostics();
    EXPECT_TRUE(diag.disable_gravity);
    EXPECT_EQ(diag.iterations, 0);

    for (int i = 0; i < 50; ++i) {
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
    }
    EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, orig_data->qpos[0], 1e-7);

    // Re-enabling gravity at runtime immediately restores downward acceleration.
    MuJoCoSolverSettings enable_g = sim.GetEffectivePhysicsSettings().mujoco_solver;
    enable_g.disable_gravity = false;
    PhysicsWorldSettingsOverrideMask g_mask;
    g_mask.disable_gravity = true;
    sim.SetMuJoCoSolverSettingsMasked(enable_g, g_mask);
    EXPECT_FALSE(mj_world->GetDiagnostics().disable_gravity);
    for (int i = 0; i < 50; ++i) {
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
    }
    EXPECT_LT(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, -0.04);

    sim.ClearWorld();
    Object::Delete(root);

    // 3. Unsupported dynamics-affecting flags emit explicit import warnings (no silent loss).
    const std::filesystem::path warn_xml_path = project.dir / "unsupported_flags.xml";
    {
        std::ofstream ofs(warn_xml_path);
        ofs << R"(<mujoco model="flag_warn_bot">
  <option>
    <flag contact="disable" warmstart="disable" energy="enable"/>
  </option>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <geom name="g" type="box" size="0.1 0.1 0.1" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>
)";
    }
    Ref<ResourceFormatLoaderMJCF> warn_loader = MakeRef<ResourceFormatLoaderMJCF>();
    warn_loader->SetImportPhysicsSettings(true);
    Ref<PackedScene> warn_scene = dynamic_pointer_cast<PackedScene>(
            warn_loader->Load(warn_xml_path.string(), warn_xml_path.string(), ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(warn_scene.IsValid());
    std::string combined_warnings;
    for (const std::string& w : warn_loader->GetLastWarnings()) {
        combined_warnings += w + "\n";
    }
    EXPECT_NE(combined_warnings.find("contact=\"disable\""), std::string::npos) << combined_warnings;
    EXPECT_NE(combined_warnings.find("warmstart=\"disable\""), std::string::npos) << combined_warnings;
    EXPECT_NE(combined_warnings.find("energy=\"enable\""), std::string::npos) << combined_warnings;
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

TEST(TestPhysicsSettingsAndInitialState, mjcf_stand_keyframe_qvel_articulated_and_rotated_floating_base) {
#ifdef GOBOT_HAS_MUJOCO
    TempProjectGuard project("mjcf_p22_qvel");
    ProjectSettings::Scope scope(&project.settings);

    // Part A: Articulated slide joint with stand keyframe qpos=0.2, qvel=0.6 under gravity=-9.81.
    const std::filesystem::path slide_xml_path = project.dir / "slide_qvel.xml";
    const std::string slide_xml = R"(<mujoco model="slide_qvel_bot">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="slider" pos="0 0 1">
      <joint name="slide_z" type="slide" axis="0 0 1"/>
      <geom name="box" type="box" size="0.1 0.1 0.1" mass="1.0"/>
    </body>
  </worldbody>
  <keyframe>
    <key name="stand" qpos="0.2" qvel="0.6"/>
  </keyframe>
</mujoco>
)";
    {
        std::ofstream ofs(slide_xml_path);
        ofs << slide_xml;
    }

    std::string err;
    UniqueMjModel orig_slide = CompileMuJoCoXml(slide_xml, &err);
    ASSERT_NE(orig_slide, nullptr) << err;
    std::unique_ptr<mjData, decltype(&mj_deleteData)> orig_slide_data(mj_makeData(orig_slide.get()), mj_deleteData);
    mj_resetDataKeyframe(orig_slide.get(), orig_slide_data.get(), 0);
    for (int i = 0; i < 50; ++i) {
        mj_step(orig_slide.get(), orig_slide_data.get());
    }

    Ref<ResourceFormatLoaderMJCF> loader = MakeRef<ResourceFormatLoaderMJCF>();
    loader->SetImportPhysicsSettings(true);
    Ref<PackedScene> slide_scene = dynamic_pointer_cast<PackedScene>(
            loader->Load(slide_xml_path.string(), slide_xml_path.string(), ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(slide_scene.IsValid());
    Node* slide_root = slide_scene->Instantiate();
    ASSERT_NE(slide_root, nullptr);

    auto* slide_j = Object::PointerCastTo<Joint3D>(FindNodeRecursive(slide_root, "slide_z"));
    ASSERT_NE(slide_j, nullptr);
    EXPECT_NEAR(slide_j->GetInitialPosition(), 0.2, 1e-6);
    EXPECT_NEAR(slide_j->GetInitialVelocity(), 0.6, 1e-6);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    sim.SetPaused(false);
    ASSERT_TRUE(sim.BuildWorldFromScene(slide_root)) << sim.GetLastError();
    EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].velocity, 0.6, 1e-6);
    for (int i = 0; i < 50; ++i) {
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
    }
    EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].position, orig_slide_data->qpos[0], 1e-5);
    EXPECT_NEAR(sim.GetWorld()->GetSceneState().robots[0].joints[0].velocity, orig_slide_data->qvel[0], 1e-5);
    sim.ClearWorld();
    Object::Delete(slide_root);

    // Part B: Rotated floating base (90 deg yaw) with body-frame angular qvel & world-frame linear qvel.
    // Verifies MuJoCo mjJNT_FREE qvel (linear=world, angular=body) <-> Gobot Link3D (both=world) conversion!
    const std::filesystem::path free_xml_path = project.dir / "free_qvel.xml";
    const std::string free_xml = R"(<mujoco model="free_qvel_bot">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="trunk" pos="0 0 1">
      <freejoint name="root_free"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.1 0.1 0.1"/>
      <geom name="trunk_box" type="box" size="0.2 0.1 0.1"/>
    </body>
  </worldbody>
  <keyframe>
    <key name="stand" qpos="0 0 1 0.7071067811865476 0 0 0.7071067811865476" qvel="1.2 -0.4 0.5 0.3 0.0 0.8"/>
  </keyframe>
</mujoco>
)";
    {
        std::ofstream ofs(free_xml_path);
        ofs << free_xml;
    }

    UniqueMjModel orig_free = CompileMuJoCoXml(free_xml, &err);
    ASSERT_NE(orig_free, nullptr) << err;
    std::unique_ptr<mjData, decltype(&mj_deleteData)> orig_free_data(mj_makeData(orig_free.get()), mj_deleteData);
    mj_resetDataKeyframe(orig_free.get(), orig_free_data.get(), 0);
    for (int i = 0; i < 50; ++i) {
        mj_step(orig_free.get(), orig_free_data.get());
    }

    Ref<PackedScene> free_scene = dynamic_pointer_cast<PackedScene>(
            loader->Load(free_xml_path.string(), free_xml_path.string(), ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(free_scene.IsValid());
    Node* free_root = free_scene->Instantiate();
    ASSERT_NE(free_root, nullptr);

    auto* trunk = Object::PointerCastTo<Link3D>(FindNodeRecursive(free_root, "trunk"));
    ASSERT_NE(trunk, nullptr);
    // Linear velocity stays world frame: (1.2, -0.4, 0.5).
    EXPECT_TRUE(trunk->GetInitialLinearVelocity().isApprox(
            Vector3{static_cast<RealType>(1.2), static_cast<RealType>(-0.4), static_cast<RealType>(0.5)}, 1e-5));
    // Body-local angular velocity (0.3, 0, 0.8) rotated +90 deg around Z -> world frame (0.0, 0.3, 0.8)!
    EXPECT_TRUE(trunk->GetInitialAngularVelocity().isApprox(
            Vector3{static_cast<RealType>(0.0), static_cast<RealType>(0.3), static_cast<RealType>(0.8)}, 1e-5));

    ASSERT_TRUE(sim.BuildWorldFromScene(free_root)) << sim.GetLastError();
    for (int i = 0; i < 50; ++i) {
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
    }
    const PhysicsLinkState& final_trunk = sim.GetWorld()->GetSceneState().robots[0].links[0];
    EXPECT_NEAR(final_trunk.global_transform.translation().x(), orig_free_data->qpos[0], 1e-4);
    EXPECT_NEAR(final_trunk.global_transform.translation().y(), orig_free_data->qpos[1], 1e-4);
    EXPECT_NEAR(final_trunk.global_transform.translation().z(), orig_free_data->qpos[2], 1e-4);
    const Quaternion gobot_q(final_trunk.global_transform.linear());
    const Quaternion orig_q(
            static_cast<RealType>(orig_free_data->qpos[3]),
            static_cast<RealType>(orig_free_data->qpos[4]),
            static_cast<RealType>(orig_free_data->qpos[5]),
            static_cast<RealType>(orig_free_data->qpos[6]));
    EXPECT_NEAR(std::abs(gobot_q.normalized().dot(orig_q.normalized())), 1.0, 1e-5);

    sim.ClearWorld();
    Object::Delete(free_root);
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

TEST(TestPhysicsSettingsAndInitialState, build_time_settings_require_rebuild_and_effective_query_honesty) {
#ifdef GOBOT_HAS_MUJOCO
    auto* world = Object::New<Node3D>();
    world->SetName("rebuild_world");
    world->AddChild(CreateSimplePendulumRobot("pendulum_rb"));

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetMemorySizeMb(8);
    ps->SetDynamicAttachmentPoolMode(DynamicAttachmentPoolMode::Explicit);
    ps->SetWeldSlotCapacity(2);
    ps->SetConnectSlotCapacity(1);
    world->AddChild(ps);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    ASSERT_TRUE(sim.BuildWorldFromScene(world)) << sim.GetLastError();
    auto mj_world = dynamic_pointer_cast<MuJoCoPhysicsWorld>(sim.GetWorld());
    ASSERT_TRUE(mj_world.IsValid());

    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.memory_size_mb, 8);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().dynamic_attachment_pool.weld_slot_capacity, 2u);
    EXPECT_FALSE(sim.HasPendingBuildTimePhysicsSettings());
    EXPECT_TRUE(sim.GetPendingBuildTimePhysicsSettingNames().empty());
    const std::uint64_t initial_arena = mj_world->GetDiagnostics().arena_memory_bytes;
    EXPECT_GE(initial_arena, 8ULL * 1024ULL * 1024ULL);

    // Modify build-time settings AFTER world is built -> live effective settings MUST stay honest
    // (still reporting built 8 MiB and 2/1 slots), while pending rebuild flags report staged 32 MiB and 4/2 slots!
    MuJoCoSolverSettings mem_override = sim.GetConfiguredPhysicsSettings().mujoco_solver;
    mem_override.memory_size_mb = 32;
    PhysicsWorldSettingsOverrideMask mem_mask;
    mem_mask.memory_size_mb = true;
    sim.SetMuJoCoSolverSettingsMasked(mem_override, mem_mask);
    sim.SetDynamicAttachmentPoolSettings(DynamicAttachmentPoolSettings::Explicit(4, 2));

    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.memory_size_mb, 8);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().dynamic_attachment_pool.weld_slot_capacity, 2u);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().dynamic_attachment_pool.connect_slot_capacity, 1u);
    EXPECT_EQ(mj_world->GetSettings().mujoco_solver.memory_size_mb, 8);
    EXPECT_TRUE(sim.HasPendingBuildTimePhysicsSettings());
    EXPECT_EQ(sim.GetConfiguredPhysicsSettings().mujoco_solver.memory_size_mb, 32);
    EXPECT_EQ(sim.GetConfiguredPhysicsSettings().dynamic_attachment_pool.weld_slot_capacity, 4u);
    const auto& pending = sim.GetPendingBuildTimePhysicsSettingNames();
    EXPECT_NE(std::find(pending.begin(), pending.end(), "mujoco_solver.memory_size_mb"), pending.end());
    EXPECT_NE(std::find(pending.begin(), pending.end(), "dynamic_attachment_pool"), pending.end());

    // Meanwhile, runtime-mutable settings (e.g. iterations=42) apply immediately without losing pending rebuild state.
    MuJoCoSolverSettings iter_override = sim.GetConfiguredPhysicsSettings().mujoco_solver;
    iter_override.iterations = 42;
    PhysicsWorldSettingsOverrideMask iter_mask;
    iter_mask.iterations = true;
    sim.SetMuJoCoSolverSettingsMasked(iter_override, iter_mask);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.iterations, 42);
    EXPECT_EQ(mj_world->GetDiagnostics().iterations, 42);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.memory_size_mb, 8);
    EXPECT_TRUE(sim.HasPendingBuildTimePhysicsSettings());

    // Rebuilding applies both staged build-time settings and clears requires_rebuild.
    ASSERT_TRUE(sim.BuildWorldFromScene(world)) << sim.GetLastError();
    mj_world = dynamic_pointer_cast<MuJoCoPhysicsWorld>(sim.GetWorld());
    ASSERT_TRUE(mj_world.IsValid());
    EXPECT_FALSE(sim.HasPendingBuildTimePhysicsSettings());
    EXPECT_TRUE(sim.GetPendingBuildTimePhysicsSettingNames().empty());
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.memory_size_mb, 32);
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.iterations, 42);
    EXPECT_GE(mj_world->GetDiagnostics().arena_memory_bytes, 32ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(mj_world->GetDynamicAttachmentPoolCapacity().weld_slots, 4u);
    EXPECT_EQ(mj_world->GetDynamicAttachmentPoolCapacity().connect_slots, 2u);

    sim.ClearWorld();
    Object::Delete(world);
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

TEST(TestPhysicsSettingsAndInitialState, debug_visualization_updates_preserve_pending_build_time_settings) {
#ifdef GOBOT_HAS_MUJOCO
    auto* world = Object::New<Node3D>();
    world->SetName("debug_preserve_world");
    world->AddChild(CreateSimplePendulumRobot("pendulum_dbg"));

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetMemorySizeMb(8);
    ps->SetIterations(77);
    ps->SetDynamicAttachmentPoolMode(DynamicAttachmentPoolMode::Explicit);
    ps->SetWeldSlotCapacity(2);
    ps->SetConnectSlotCapacity(1);
    world->AddChild(ps);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    ASSERT_TRUE(sim.BuildWorldFromScene(world)) << sim.GetLastError();

    // Stage build-time settings: memory 32 MiB, weld=4, connect=2.
    MuJoCoSolverSettings mem_override = sim.GetConfiguredPhysicsSettings().mujoco_solver;
    mem_override.memory_size_mb = 32;
    PhysicsWorldSettingsOverrideMask mem_mask;
    mem_mask.memory_size_mb = true;
    sim.SetMuJoCoSolverSettingsMasked(mem_override, mem_mask);
    sim.SetDynamicAttachmentPoolSettings(DynamicAttachmentPoolSettings::Explicit(4, 2));

    ASSERT_TRUE(sim.HasPendingBuildTimePhysicsSettings());
    ASSERT_EQ(sim.GetConfiguredPhysicsSettings().mujoco_solver.memory_size_mb, 32);
    ASSERT_EQ(sim.GetConfiguredPhysicsSettings().dynamic_attachment_pool.weld_slot_capacity, 4u);
    ASSERT_EQ(sim.GetConfiguredPhysicsSettings().dynamic_attachment_pool.connect_slot_capacity, 2u);

    // Path A: dedicated SetDebugVisualizationSettings preserves staged build-time settings and scene overrides.
    sim.SetDebugVisualizationSettings(true, true, static_cast<RealType>(0.025), static_cast<RealType>(0.75));
    EXPECT_TRUE(sim.GetLastError().empty());
    EXPECT_TRUE(sim.GetEffectivePhysicsSettings().debug_draw_contacts);
    EXPECT_TRUE(sim.GetEffectivePhysicsSettings().debug_draw_contact_forces);
    EXPECT_NEAR(sim.GetEffectivePhysicsSettings().debug_contact_force_scale, 0.025, 1e-6);
    EXPECT_NEAR(sim.GetEffectivePhysicsSettings().debug_contact_force_max_length, 0.75, 1e-6);
    EXPECT_TRUE(sim.HasPendingBuildTimePhysicsSettings());
    EXPECT_EQ(sim.GetConfiguredPhysicsSettings().mujoco_solver.memory_size_mb, 32);
    EXPECT_EQ(sim.GetConfiguredPhysicsSettings().dynamic_attachment_pool.weld_slot_capacity, 4u);
    EXPECT_EQ(sim.GetConfiguredPhysicsSettings().dynamic_attachment_pool.connect_slot_capacity, 2u);
    EXPECT_FALSE(sim.GetPhysicsSettingsOverrideMask().iterations);

    // Invalid debug visualization values are rejected without mutating staged or live settings.
    sim.SetDebugVisualizationSettings(false, false, static_cast<RealType>(-1.0), static_cast<RealType>(0.5));
    EXPECT_FALSE(sim.GetLastError().empty());
    EXPECT_TRUE(sim.GetEffectivePhysicsSettings().debug_draw_contacts);

    // Path B: callers using GetConfiguredPhysicsSettings() + SetPhysicsWorldSettings() also preserve staged values.
    PhysicsWorldSettings configured = sim.GetConfiguredPhysicsSettings();
    configured.debug_draw_contacts = false;
    sim.SetPhysicsWorldSettings(configured);
    EXPECT_TRUE(sim.GetLastError().empty());
    EXPECT_FALSE(sim.GetEffectivePhysicsSettings().debug_draw_contacts);
    EXPECT_TRUE(sim.GetEffectivePhysicsSettings().debug_draw_contact_forces);
    EXPECT_TRUE(sim.HasPendingBuildTimePhysicsSettings());
    EXPECT_EQ(sim.GetConfiguredPhysicsSettings().mujoco_solver.memory_size_mb, 32);
    EXPECT_EQ(sim.GetConfiguredPhysicsSettings().dynamic_attachment_pool.weld_slot_capacity, 4u);
    EXPECT_EQ(sim.GetConfiguredPhysicsSettings().dynamic_attachment_pool.connect_slot_capacity, 2u);
    EXPECT_FALSE(sim.GetPhysicsSettingsOverrideMask().iterations);

    // Rebuilding the physics world applies the staged 32 MiB arena and 4/2 attachment pool slots.
    ASSERT_TRUE(sim.BuildWorldFromScene(world)) << sim.GetLastError();
    auto mj_world = dynamic_pointer_cast<MuJoCoPhysicsWorld>(sim.GetWorld());
    ASSERT_TRUE(mj_world.IsValid());
    EXPECT_FALSE(sim.HasPendingBuildTimePhysicsSettings());
    EXPECT_EQ(sim.GetEffectivePhysicsSettings().mujoco_solver.memory_size_mb, 32);
    EXPECT_GE(mj_world->GetDiagnostics().arena_memory_bytes, 32ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(mj_world->GetDynamicAttachmentPoolCapacity().weld_slots, 4u);
    EXPECT_EQ(mj_world->GetDynamicAttachmentPoolCapacity().connect_slots, 2u);

    sim.ClearWorld();
    Object::Delete(world);
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

} // namespace
