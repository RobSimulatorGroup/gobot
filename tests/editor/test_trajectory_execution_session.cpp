/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/object.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/core/types.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/imgui/motion_planning_panel.hpp"
#include "gobot/editor/imgui/physics_panel.hpp"
#include "gobot/editor/imgui/scene_view_3d_panel.hpp"
#include "gobot/editor/motion_planning_session.hpp"
#include "gobot/editor/planning_scene_bridge.hpp"
#include "gobot/editor/trajectory_execution_session.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/physics/backends/null_physics_world.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/rendering/renderer_debug_draw.hpp"
#include "gobot/rendering/scene_render_items.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "gobot/simulation/simulation_scene.hpp"
#include "gobot/simulation/simulation_server.hpp"
#include "imgui.h"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace gobot {
namespace {

class TrajectoryPhysicsProcessProbeNode : public Node {
    GOBCLASS(TrajectoryPhysicsProcessProbeNode, Node)
public:
    int physics_calls{0};
    std::function<void()> on_physics_process;

    void NotificationCallBack(NotificationType notification) {
        if (notification == NotificationType::PhysicsProcess) {
            ++physics_calls;
            if (on_physics_process) {
                on_physics_process();
            }
        }
    }
};

void EnsureSceneInitialized() {
    static const bool initialized = [] {
        SceneInitializer::Init();
        return true;
    }();
    (void)initialized;
}

Robot3D* FindFirstRobot(Node* node) {
    if (node == nullptr) return nullptr;
    if (auto* robot = Object::PointerCastTo<Robot3D>(node)) return robot;
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* found = FindFirstRobot(node->GetChild(static_cast<int>(i)))) return found;
    }
    return nullptr;
}

Joint3D* FindJointByName(Node* node, const std::string& name) {
    if (node == nullptr) return nullptr;
    if (auto* joint = Object::PointerCastTo<Joint3D>(node); joint != nullptr && joint->GetName() == name) {
        return joint;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* found = FindJointByName(node->GetChild(static_cast<int>(i)), name)) return found;
    }
    return nullptr;
}

void WaitForWorkerRetire(SimulationServer& simulation) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (simulation.IsWorkerRetiring() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

struct HeadlessEditorHarness {
    ProjectSettings settings;
    Input input;
    RenderServer render_server;
    SimulationServer simulation;
    SceneTree* tree{nullptr};
    Editor* editor{nullptr};

    explicit HeadlessEditorHarness(bool async_stepping = false)
        : simulation(PhysicsBackendType::Null, true) {
        EnsureSceneInitialized();
        setenv("PYTHONNOUSERSITE", "1", 1);
        setenv("HOME", "/tmp/gobot-test-home", 1);
        simulation.SetFixedTimeStep(1.0 / 60.0);
        simulation.SetMaxSubSteps(8);
        if (async_stepping) {
            EXPECT_TRUE(simulation.SetAsyncSteppingEnabled(true));
        }
        tree = Object::New<SceneTree>();
        tree->Initialize();
        editor = Object::New<Editor>();
        ImGui::GetIO().IniFilename = nullptr;
        tree->GetRoot()->AddChild(editor);
    }

    ~HeadlessEditorHarness() {
        if (editor != nullptr) {
            editor->StopScene();
        }
        WaitForWorkerRetire(simulation);
        if (tree != nullptr) {
            tree->Finalize();
            Object::Delete(tree);
            tree = nullptr;
            editor = nullptr;
        }
    }

    bool LoadProjectScene(const std::filesystem::path& project_dir, const std::string& scene_res_path) {
        if (!settings.SetProjectPath(project_dir.string())) {
            return false;
        }
        if (!editor->OpenSceneFromPath(scene_res_path)) {
            return false;
        }
        editor->ClearSceneDirty();
        return editor->GetEditedSceneRoot() != nullptr;
    }
};

Robot3D* BuildTwoDofArm(const std::string& name, JointDriveMode drive_mode, RealType effort_limit = 50.0) {
    auto* robot = Object::New<Robot3D>();
    robot->SetName(name);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    auto* base_col = Object::New<CollisionShape3D>();
    base_col->SetName("base_col");
    auto base_box = MakeRef<BoxShape3D>();
    base_box->SetSize({0.14, 0.14, 0.08});
    base_col->SetShape(base_box);
    base->AddChild(base_col);
    robot->AddChild(base);

    auto* j1 = Object::New<Joint3D>();
    j1->SetName("joint1");
    j1->SetJointType(JointType::Revolute);
    j1->SetParentLink("base_link");
    j1->SetChildLink("link1");
    j1->SetPosition({0.0, 0.0, 0.10});
    j1->SetAxis({0.0, 1.0, 0.0});
    j1->SetLowerLimit(-2.5);
    j1->SetUpperLimit(2.5);
    j1->SetVelocityLimit(3.0);
    j1->SetEffortLimit(effort_limit);
    j1->SetDriveMode(drive_mode);
    if (drive_mode == JointDriveMode::Position) {
        j1->SetDriveStiffness(200.0);
        j1->SetDriveDamping(15.0);
    }
    base->AddChild(j1);

    auto* link1 = Object::New<Link3D>();
    link1->SetName("link1");
    link1->SetHasInertial(true);
    link1->SetMass(1.5);
    link1->SetCenterOfMass({0.20, 0.0, 0.0});
    link1->SetInertiaDiagonal({0.02, 0.05, 0.05});
    auto* l1_col = Object::New<CollisionShape3D>();
    l1_col->SetName("link1_col");
    l1_col->SetPosition({0.20, 0.0, 0.0});
    auto l1_box = MakeRef<BoxShape3D>();
    l1_box->SetSize({0.36, 0.06, 0.06});
    l1_col->SetShape(l1_box);
    link1->AddChild(l1_col);
    j1->AddChild(link1);

    auto* j2 = Object::New<Joint3D>();
    j2->SetName("joint2");
    j2->SetJointType(JointType::Revolute);
    j2->SetParentLink("link1");
    j2->SetChildLink("link2");
    j2->SetPosition({0.40, 0.0, 0.0});
    j2->SetAxis({0.0, 1.0, 0.0});
    j2->SetLowerLimit(-2.5);
    j2->SetUpperLimit(2.5);
    j2->SetVelocityLimit(3.0);
    j2->SetEffortLimit(effort_limit);
    j2->SetDriveMode(drive_mode);
    if (drive_mode == JointDriveMode::Position) {
        j2->SetDriveStiffness(200.0);
        j2->SetDriveDamping(15.0);
    }
    link1->AddChild(j2);

    auto* link2 = Object::New<Link3D>();
    link2->SetName("link2");
    link2->SetHasInertial(true);
    link2->SetMass(1.0);
    link2->SetCenterOfMass({0.18, 0.0, 0.0});
    link2->SetInertiaDiagonal({0.015, 0.035, 0.035});
    auto* l2_col = Object::New<CollisionShape3D>();
    l2_col->SetName("link2_col");
    l2_col->SetPosition({0.18, 0.0, 0.0});
    auto l2_box = MakeRef<BoxShape3D>();
    l2_box->SetSize({0.32, 0.05, 0.05});
    l2_col->SetShape(l2_box);
    link2->AddChild(l2_col);
    j2->AddChild(link2);

    return robot;
}

bool PlanSynchronously(Editor* editor,
                       MotionPlanningSession* planning,
                       const Eigen::VectorXd& q_start,
                       const Eigen::VectorXd& q_goal,
                       const MotionPlanningConfig& cfg) {
    planning->SetConfig(cfg);
    editor->UpdatePlanningSessions(0.0);
    planning->SetStartJointPositions(q_start);
    planning->SetGoalJointPositions(q_goal);
    if (!planning->StartPlan()) {
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (planning->GetStatus() == MotionPlanningStatus::Planning &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        editor->UpdatePlanningSessions(0.0);
    }
    return planning->GetStatus() == MotionPlanningStatus::Ready && planning->IsTrajectoryExecutable();
}

} // namespace

TEST(TestTrajectoryExecutionSession, ReportsAvailabilityMatchingBuildConfig) {
#if defined(GOBOT_HAS_PLANNING)
    EXPECT_TRUE(TrajectoryExecutionSession::IsAvailable());
#else
    EXPECT_FALSE(TrajectoryExecutionSession::IsAvailable());
    TrajectoryExecutionSession session;
    EXPECT_FALSE(session.Start(nullptr, nullptr));
    EXPECT_EQ(session.GetState(), TrajectoryExecutionState::Idle);
    EXPECT_FALSE(session.GetLastError().empty());

    // Headless UI & 3D overlay graceful degradation when built with GOB_BUILD_COAL=OFF.
    HeadlessEditorHarness h(/*async_stepping=*/false);
    auto& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1024.0f, 768.0f);
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    auto* panel = Object::New<MotionPlanningPanel>();
    ImGui::NewFrame();
    ImGui::Begin("MotionPlanningUnavailableTest");
    panel->OnImGuiContent();
    ImGui::End();
    ImGui::EndFrame();

    const MotionPlanningPanelExecutionUiState& ui = panel->GetExecutionUiState();
    EXPECT_FALSE(ui.available);
    EXPECT_FALSE(ui.can_execute);
    EXPECT_FALSE(ui.can_stop);
    EXPECT_FALSE(ui.showing_active_execution);
    EXPECT_FALSE(ui.disabled_execute_reason.empty());

    std::vector<VisualMeshRenderItem> meshes;
    DebugPrimitivesData prims;
    SceneView3DPanel::CollectPlanningAndExecutionOverlays(h.editor, &meshes, &prims);
    EXPECT_TRUE(meshes.empty());
    EXPECT_TRUE(prims.Empty());

    std::string hud_text;
    ImU32 hud_col = 0;
    EXPECT_FALSE(SceneView3DPanel::BuildTrajectoryExecutionHudBadge(
            h.editor->GetTrajectoryExecutionSession(), &hud_text, &hud_col));

    Object::Delete(panel);
#endif
}

#if defined(GOBOT_HAS_PLANNING)

TEST(TestTrajectoryExecutionSession, PreExecutionGatesRejectStaleMovingStartMisalignedAndUnsupportedActuator) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    HeadlessEditorHarness h(/*async_stepping=*/false);
    const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / "gobot_b3b_pre_exec_gates";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    ASSERT_TRUE(h.settings.SetProjectPath(tmp_dir.string()));

    Node3D* edited_root = h.editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    Robot3D* arm = BuildTwoDofArm("GateArm", JointDriveMode::Position);
    edited_root->AddChild(arm);

    auto* obstacle = Object::New<Node3D>();
    obstacle->SetName("MovableBox");
    obstacle->SetPosition({2.0, 0.0, 0.5});
    auto* obs_col = Object::New<CollisionShape3D>();
    obs_col->SetName("ObsShape");
    auto obs_box = MakeRef<BoxShape3D>();
    obs_box->SetSize({0.15, 0.15, 0.15});
    obs_col->SetShape(obs_box);
    obstacle->AddChild(obs_col);
    edited_root->AddChild(obstacle);
    h.editor->ClearSceneDirty();

    MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
    TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
    ASSERT_NE(planning, nullptr);
    ASSERT_NE(exec, nullptr);

    MotionPlanningConfig plan_cfg = planning->GetConfig();
    plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                               ? MotionPlanningRetimer::Toppra
                               : MotionPlanningRetimer::Builtin;
    plan_cfg.spline_order = 5;
    plan_cfg.use_default_jerk_limit = true;
    plan_cfg.default_jerk_limit = 60.0;
    plan_cfg.waypoints = 10;

    Eigen::VectorXd q_start(2);
    q_start << 0.4, -0.3;
    Eigen::VectorXd q_goal(2);
    q_goal << -0.4, 0.3;
    ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
            << planning->GetDiagnostics().status_message;

    // 1. reset_robot_to_start=false with misaligned robot (at 0,0 vs start 0.4,-0.3) -> rejected.
    TrajectoryExecutionConfig cfg;
    cfg.reset_robot_to_start = false;
    cfg.start_alignment_tolerance_rad = 0.05;
    exec->SetConfig(cfg);
    EXPECT_FALSE(exec->Start(h.editor, planning));
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    EXPECT_FALSE(h.editor->IsPlayActiveOrResetPending());
    EXPECT_NE(exec->GetLastError().find("deviates from trajectory start"), std::string::npos);

    // 2. Stale trajectory after out-of-band obstacle movement -> rejected before entering Play.
    cfg.reset_robot_to_start = true;
    exec->SetConfig(cfg);
    obstacle->SetPosition({1.8, 0.2, 0.5});
    EXPECT_FALSE(exec->Start(h.editor, planning));
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    EXPECT_EQ(planning->GetStatus(), MotionPlanningStatus::Stale);
    EXPECT_FALSE(h.editor->IsPlayActiveOrResetPending());
    EXPECT_EQ(h.simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);

    // Re-plan cleanly on updated obstacle pose.
    ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg));

    // 3. Moving-start imported trajectory (v(0) != 0) -> rejected cleanly.
    const std::filesystem::path moving_path = tmp_dir / "moving_start.gtraj.json";
    {
        std::ofstream out(moving_path);
        ASSERT_TRUE(out.good());
        out << R"JSON({
          "schema_version": 1,
          "format": "gobot.trajectory",
          "robot_name": "GateArm",
          "joint_names": ["joint1", "joint2"],
          "spline_order": 3,
          "dt": null,
          "times": [0.0, 0.5, 1.0],
          "positions": [[0.4, -0.3], [0.0, 0.0], [-0.4, 0.3]],
          "velocities": [[0.5, 0.0], [-0.8, 0.6], [0.0, 0.0]],
          "accelerations": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
          "metadata": {}
        })JSON";
    }
    std::string import_err;
    ASSERT_TRUE(planning->ImportTrajectoryFromJsonFile(moving_path.string(), &import_err)) << import_err;
    EXPECT_FALSE(planning->IsTrajectoryExecutable());
    EXPECT_FALSE(exec->Start(h.editor, planning));
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    EXPECT_FALSE(h.editor->IsPlayActiveOrResetPending());

    // 4. Unsupported actuator topologies (non-unit gear & affine actuator) -> rejected with clean rollback.
    ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg));
    Joint3D* j1 = FindJointByName(arm, "joint1");
    ASSERT_NE(j1, nullptr);

    j1->SetGear({2.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    EXPECT_FALSE(exec->Start(h.editor, planning));
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    EXPECT_FALSE(h.editor->IsPlayActiveOrResetPending());
    EXPECT_FALSE(exec->HasRegisteredCompletedCallback());
    EXPECT_EQ(h.simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);
    EXPECT_NE(exec->GetLastError().find("non-unit gear"), std::string::npos);
    j1->SetGear({1.0, 0.0, 0.0, 0.0, 0.0, 0.0});

    j1->SetAffineActuatorEnabled(true);
    EXPECT_FALSE(exec->Start(h.editor, planning));
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    EXPECT_FALSE(h.editor->IsPlayActiveOrResetPending());
    EXPECT_FALSE(exec->HasRegisteredCompletedCallback());
    EXPECT_EQ(h.simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);
    EXPECT_NE(exec->GetLastError().find("affine actuator"), std::string::npos);

    std::filesystem::remove_all(tmp_dir);
}

TEST(TestTrajectoryExecutionSession, ZeroShockNonZeroStartOnPositionActuatorAndInactiveJointLock) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    HeadlessEditorHarness h(/*async_stepping=*/false);
    Node3D* edited_root = h.editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    Robot3D* arm = BuildTwoDofArm("PosLockArm", JointDriveMode::Position);
    edited_root->AddChild(arm);

    // Move joint2 in the edited scene to a non-zero locked pose (-0.45 rad) while joint1 stays at 0.0.
    arm->SetMode(RobotMode::Motion);
    Joint3D* j1_edited = FindJointByName(arm, "joint1");
    Joint3D* j2_edited = FindJointByName(arm, "joint2");
    ASSERT_NE(j1_edited, nullptr);
    ASSERT_NE(j2_edited, nullptr);
    j2_edited->SetJointPosition(-0.45);
    const RealType j2_edited_before = j2_edited->GetJointPosition();
    h.editor->ClearSceneDirty();
    const std::uint64_t undo_ver_before = h.editor->GetSceneChangeVersion();

    MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
    TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();

    // Plan ONLY joint1 active; joint2 must stay locked at -0.45 rad under gravity!
    MotionPlanningConfig plan_cfg = planning->GetConfig();
    plan_cfg.use_all_joints = false;
    plan_cfg.selected_joint_names = {"joint1"};
    plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                               ? MotionPlanningRetimer::Toppra
                               : MotionPlanningRetimer::Builtin;
    plan_cfg.spline_order = 5;
    plan_cfg.use_default_jerk_limit = true;
    plan_cfg.default_jerk_limit = 50.0;
    plan_cfg.velocity_scale = 0.6;
    plan_cfg.acceleration_scale = 0.5;
    plan_cfg.waypoints = 12;

    Eigen::VectorXd q_start(2);
    q_start << 0.60, -0.45;
    Eigen::VectorXd q_goal(2);
    q_goal << -0.50, -0.45;
    ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
            << planning->GetDiagnostics().status_message;

    TrajectoryExecutionConfig exec_cfg;
    exec_cfg.fixed_time_step = 0.002;
    exec_cfg.reset_robot_to_start = true;
    exec_cfg.compensate_bias = true;
    exec_cfg.settling_window_s = 0.2;
    exec->SetConfig(exec_cfg);

    ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
    EXPECT_LT(exec->GetStats().start_position_error_rad, 1e-4);
    EXPECT_TRUE(exec->HasRegisteredCompletedCallback());

    // Step through full trajectory + 0.25 s goal hold.
    const double total_sim_s = planning->GetTrajectoryDuration() + 0.25;
    const int frames = static_cast<int>(std::ceil(total_sim_s / 0.016)) + 5;
    for (int f = 0; f < frames; ++f) {
        h.editor->AdvancePlayPhysics(0.016);
        ASSERT_NE(exec->GetState(), TrajectoryExecutionState::Aborted) << exec->GetStatusMessage();
        ASSERT_NE(exec->GetState(), TrajectoryExecutionState::Faulted) << exec->GetStatusMessage();
    }

    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::HoldingGoal);
    const TrajectoryExecutionStats& stats = exec->GetStats();
    EXPECT_TRUE(stats.goal_reached);
    EXPECT_TRUE(stats.settling_window_completed);
    EXPECT_LT(stats.start_position_error_rad, 1e-4);
    EXPECT_LT(stats.peak_joint_error_rad, 0.03);
    EXPECT_LT(stats.rms_joint_error_rad, 0.01);
    EXPECT_LT(stats.settling_joint_error_rad, 0.01);
    // Locked inactive joint2 stayed pinned near -0.45 rad with zero gravity droop.
    ASSERT_EQ(stats.per_joint_peak_error_rad.size(), 2u);
    EXPECT_LT(stats.per_joint_peak_error_rad[1], 0.015);
    EXPECT_EQ(stats.unexpected_contact_count, 0u);

    const ObjectID rt_tree_id = h.editor->GetRuntimeSceneTree()->GetInstanceId();
    const ObjectID rt_root_id = h.editor->GetActiveSceneRoot()->GetInstanceId();
    ASSERT_TRUE(exec->Stop());
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    EXPECT_FALSE(exec->HasRegisteredCompletedCallback());
    EXPECT_EQ(ObjectDB::GetInstance(rt_tree_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_root_id), nullptr);
    EXPECT_EQ(h.simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);
    // Edited scene completely untouched (joint1 still 0.0, joint2 unchanged bit-for-bit, Dirty=false).
    EXPECT_DOUBLE_EQ(j1_edited->GetJointPosition(), 0.0);
    EXPECT_DOUBLE_EQ(j2_edited->GetJointPosition(), j2_edited_before);
    EXPECT_FALSE(h.editor->IsSceneDirty());
    EXPECT_EQ(h.editor->GetSceneChangeVersion(), undo_ver_before);
}

TEST(TestTrajectoryExecutionSession, Panda7DofSyncAndAsyncClosedLoopTrackingOrder3AndOrder5) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }
    const std::filesystem::path panda_dir =
            std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "panda_trajopt";
    if (!std::filesystem::exists(panda_dir / "world.jscn")) {
        GTEST_SKIP() << "Panda example scene missing";
    }

    struct CaseSpec {
        int spline_order;
        bool async_mode;
    };
    const std::vector<CaseSpec> cases = {
            {3, false},
            {3, true},
            {5, false},
            {5, true},
    };

    for (const CaseSpec& tc : cases) {
        SCOPED_TRACE(fmt::format("order={}, async={}", tc.spline_order, tc.async_mode));
        HeadlessEditorHarness h(tc.async_mode);
        ASSERT_TRUE(h.LoadProjectScene(panda_dir, "res://world.jscn"));

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
        ASSERT_NE(planning, nullptr);
        ASSERT_NE(exec, nullptr);

        h.editor->UpdatePlanningSessions(0.0);
        ASSERT_TRUE(planning->GetBridge().IsReady());

        Eigen::VectorXd q_start(7);
        q_start << 0.0, -0.5, 0.0, -1.8, 0.0, 1.5, 0.785;
        Eigen::VectorXd q_goal(7);
        q_goal << 0.65, -0.35, -0.25, -1.6, 0.2, 1.75, 0.35;

        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = tc.spline_order;
        plan_cfg.use_default_jerk_limit = (tc.spline_order == 5);
        plan_cfg.default_jerk_limit = 80.0;
        plan_cfg.velocity_scale = 0.7;
        plan_cfg.acceleration_scale = 0.6;
        plan_cfg.waypoints = 14;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
                << planning->GetDiagnostics().status_message;

        const std::uint64_t scene_ver_before = h.editor->GetSceneChangeVersion();

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.compensate_bias = true;
        exec_cfg.settling_window_s = 0.2;
        exec->SetConfig(exec_cfg);

        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
        // NodeScript res://scripts/play.py must be isolated!
        EXPECT_EQ(h.editor->GetActiveSceneScriptCount(), 0u);
        EXPECT_TRUE(planning->IsSuspendedForPlayMode());
        EXPECT_TRUE(exec->HasRegisteredCompletedCallback());

        const ObjectID rt_tree_id = h.editor->GetRuntimeSceneTree()->GetInstanceId();
        const ObjectID rt_root_id = h.editor->GetActiveSceneRoot()->GetInstanceId();

        if (tc.async_mode) {
            // While Initializing, toolbar blocks Play/Step and clock must not advance prematurely.
            if (exec->IsInitializing()) {
                EXPECT_EQ(exec->GetStats().executed_steps, 0u);
                EXPECT_DOUBLE_EQ(exec->GetStats().commanded_time_s, 0.0);
                const Editor::PlayToolbarState tb = h.editor->GetPlayToolbarState();
                EXPECT_FALSE(tb.can_play);
                EXPECT_FALSE(tb.can_step);
                EXPECT_TRUE(tb.can_stop);
            }
            const auto init_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (exec->IsInitializing() && std::chrono::steady_clock::now() < init_deadline) {
                h.editor->AdvancePlayPhysics(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing) << exec->GetStatusMessage();
        } else {
            EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
        }

        const double target_sim_s = planning->GetTrajectoryDuration() + 0.24;
        if (tc.async_mode) {
            const auto run_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (exec->GetStats().current_time_s < target_sim_s &&
                   std::chrono::steady_clock::now() < run_deadline) {
                h.editor->AdvancePlayPhysics(0.002);
                ASSERT_NE(exec->GetState(), TrajectoryExecutionState::Aborted) << exec->GetStatusMessage();
                ASSERT_NE(exec->GetState(), TrajectoryExecutionState::Faulted) << exec->GetStatusMessage();
                if (h.simulation.IsAsyncOperationPending()) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
            }
        } else {
            const int frames = static_cast<int>(std::ceil(target_sim_s / 0.016)) + 5;
            for (int f = 0; f < frames; ++f) {
                h.editor->AdvancePlayPhysics(0.016);
                ASSERT_NE(exec->GetState(), TrajectoryExecutionState::Aborted) << exec->GetStatusMessage();
                ASSERT_NE(exec->GetState(), TrajectoryExecutionState::Faulted) << exec->GetStatusMessage();
            }
        }

        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::HoldingGoal);
        const TrajectoryExecutionStats& stats = exec->GetStats();
        EXPECT_TRUE(stats.goal_reached);
        EXPECT_TRUE(stats.settling_window_completed);
        EXPECT_LT(stats.start_position_error_rad, 1e-4);
        EXPECT_LT(stats.peak_joint_error_rad, 0.03);
        EXPECT_LT(stats.rms_joint_error_rad, 0.01);
        EXPECT_LT(stats.peak_ee_error_m, 0.015);
        EXPECT_LT(stats.settling_ee_error_m, 0.005);
        EXPECT_EQ(stats.unexpected_contact_count, 0u);
        EXPECT_FALSE(exec->GetTelemetrySamples().empty());
        EXPECT_GT(exec->GetActualEndEffectorPathPoints().size(), 2u);
        EXPECT_FALSE(exec->BuildReferenceGhostOverlayMeshes(planning).empty());

        ASSERT_TRUE(exec->Stop());
        WaitForWorkerRetire(h.simulation);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
        EXPECT_FALSE(exec->HasRegisteredCompletedCallback());
        EXPECT_EQ(ObjectDB::GetInstance(rt_tree_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(rt_root_id), nullptr);
        EXPECT_EQ(h.simulation.GetBackendType(), PhysicsBackendType::Null);
        EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);
        EXPECT_FALSE(h.editor->IsSceneDirty());
        EXPECT_EQ(h.editor->GetSceneChangeVersion(), scene_ver_before);

        // MotionPlanningSession restores cleanly to Ready with cached trajectory preserved.
        h.editor->UpdatePlanningSessions(0.0);
        EXPECT_FALSE(planning->IsSuspendedForPlayMode());
        EXPECT_EQ(planning->GetStatus(), MotionPlanningStatus::Ready);
        EXPECT_TRUE(planning->HasTrajectory());
    }
}

TEST(TestTrajectoryExecutionSession, M10iA6DofClosedLoopTracking) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }
    const std::filesystem::path m10ia_dir =
            std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "container_unloading";
    if (!std::filesystem::exists(m10ia_dir / "world.jscn")) {
        GTEST_SKIP() << "M10iA container_unloading scene missing";
    }

    HeadlessEditorHarness h(/*async_stepping=*/false);
    ASSERT_TRUE(h.LoadProjectScene(m10ia_dir, "res://world.jscn"));

    MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
    TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
    ASSERT_NE(planning, nullptr);
    ASSERT_NE(exec, nullptr);

    h.editor->UpdatePlanningSessions(0.0);
    ASSERT_TRUE(planning->GetBridge().IsReady());

    // Real container-unloading transfer poses for M10iA carrying Parcel to the conveyor Drop pose.
    Eigen::VectorXd q_start(6);
    q_start << 0.130074, -1.002434, -0.881597, 0.009504, 0.222687, -0.03727;
    Eigen::VectorXd q_goal(6);
    q_goal << 1.381995, 0.129141, -0.722912, 0.248618, 0.867475, -0.16274;

    MotionPlanningConfig plan_cfg = planning->GetConfig();
    plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                               ? MotionPlanningRetimer::Toppra
                               : MotionPlanningRetimer::Builtin;
    plan_cfg.spline_order = 5;
    plan_cfg.use_default_jerk_limit = true;
    plan_cfg.default_jerk_limit = 60.0;
    plan_cfg.velocity_scale = 0.5;
    plan_cfg.acceleration_scale = 0.45;
    plan_cfg.margin = 0.001;
    plan_cfg.world_margin = 0.014;
    plan_cfg.waypoints = 14;
    plan_cfg.num_seeds = 1;
    ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
            << planning->GetDiagnostics().status_message;

    TrajectoryExecutionConfig exec_cfg;
    exec_cfg.fixed_time_step = 0.002;
    exec_cfg.reset_robot_to_start = true;
    exec_cfg.compensate_bias = true;
    exec_cfg.settling_window_s = 0.2;
    exec->SetConfig(exec_cfg);

    ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
    EXPECT_EQ(h.editor->GetActiveSceneScriptCount(), 0u);

    const double target_sim_s = planning->GetTrajectoryDuration() + 0.25;
    const int frames = static_cast<int>(std::ceil(target_sim_s / 0.016)) + 5;
    for (int f = 0; f < frames; ++f) {
        h.editor->AdvancePlayPhysics(0.016);
        ASSERT_NE(exec->GetState(), TrajectoryExecutionState::Aborted) << exec->GetStatusMessage();
        ASSERT_NE(exec->GetState(), TrajectoryExecutionState::Faulted) << exec->GetStatusMessage();
    }

    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::HoldingGoal);
    const TrajectoryExecutionStats& stats = exec->GetStats();
    EXPECT_TRUE(stats.goal_reached);
    EXPECT_TRUE(stats.settling_window_completed);
    EXPECT_LT(stats.start_position_error_rad, 1e-4);
    EXPECT_LT(stats.peak_joint_error_rad, 0.03);
    EXPECT_LT(stats.rms_joint_error_rad, 0.01);
    EXPECT_LT(stats.peak_ee_error_m, 0.02);
    EXPECT_LT(stats.settling_ee_error_m, 0.005);
    EXPECT_EQ(stats.unexpected_contact_count, 0u);

    ASSERT_TRUE(exec->Stop());
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    EXPECT_FALSE(h.editor->IsSceneDirty());
}

TEST(TestTrajectoryExecutionSession, SafetyAbortMidSubstepOnUnexpectedContactAndTrackingError) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    // Part A: Unexpected movable-link contact mid-substep immediately aborts and halts remaining substeps.
    {
        HeadlessEditorHarness h(/*async_stepping=*/false);
        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("ContactArm", JointDriveMode::Passive);
        edited_root->AddChild(arm);

        // Add a floor slab below the arm; plan a downward swing in free space (starting above floor),
        // then start execution with the floor right under the downward sweep in the runtime world.
        auto* blocker = Object::New<Node3D>();
        blocker->SetName("Blocker");
        // Place blocker well clear during planning at z=-2.0, then we'll add a runtime-only disturbance
        // or place blocker right beneath the arm's swing BEFORE Start? Wait: planning rejects collision,
        // so instead we place a small box inside the runtime scene? No — cleaner: place blocker in the
        // edited scene with margin=0.002 so planning clears it by ~2mm, OR lower effort/gains so sag hits it,
        // OR better: build a scene with a dynamic obstacle right in front of link2 AFTER planning? No,
        // Start() re-validates edited scene! Instead, we disable collision on blocker during planning? No!
        // Simplest 100% realistic test: plan a clean trajectory above a bench at z=-0.05 (so link0 rests
        // legally on bench at z=-0.04, 0 unexpected contacts!), then apply a downward external wrench on
        // link2 during execution so link2 hits the bench -> unexpected movable-link contact > 1.0 N!
        blocker->SetPosition({0.55, 0.0, -0.055});
        auto* bcol = Object::New<CollisionShape3D>();
        bcol->SetName("BenchShape");
        auto bbox = MakeRef<BoxShape3D>();
        bbox->SetSize({0.50, 0.60, 0.06});
        bcol->SetShape(bbox);
        blocker->AddChild(bcol);
        edited_root->AddChild(blocker);
        h.editor->ClearSceneDirty();

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();

        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 3;
        plan_cfg.waypoints = 10;

        Eigen::VectorXd q_start(2);
        q_start << 0.0, 0.0;  // Horizontal at z=0.10, well above bench top at z=-0.04.
        Eigen::VectorXd q_goal(2);
        q_goal << -0.3, 0.0;  // Sweeps upward (z > 0.10).
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
                << planning->GetDiagnostics().status_message;

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.gain_preset = TrajectoryGainPreset::Soft;
        exec_cfg.compensate_bias = true;
        exec_cfg.abort_on_unexpected_contact = true;
        exec_cfg.unexpected_contact_force_threshold_n = 1.0;
        exec_cfg.max_joint_error_abort_rad = 0.0;  // Isolate contact abort exclusively.
        exec->SetConfig(exec_cfg);

        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();

        // First verify base_link resting on bench does NOT trigger false unexpected contact.
        EXPECT_EQ(h.editor->AdvancePlayPhysics(0.004), 2);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
        EXPECT_EQ(exec->GetStats().unexpected_contact_count, 0u);

        // Apply strong downward force on link2 so it is driven into the bench mid-frame (dt=0.016 = 8 substeps).
        SimulationScene* rt_scene = h.simulation.GetRuntimeScene();
        ASSERT_NE(rt_scene, nullptr);
        ASSERT_TRUE(rt_scene->SetLinkExternalForce("ContactArm", "link2", {0.55, 0.0, 0.05}, {0.0, 0.0, -350.0}));

        int abort_frame_steps = 0;
        for (int f = 0; f < 40 && exec->GetState() == TrajectoryExecutionState::Executing; ++f) {
            abort_frame_steps = h.editor->AdvancePlayPhysics(0.016);
        }
        ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Aborted);
        EXPECT_EQ(exec->GetAbortReason(), TrajectoryExecutionAbortReason::UnexpectedContact);
        EXPECT_GT(exec->GetStats().unexpected_contact_count, 0u);
        EXPECT_GT(exec->GetStats().peak_unexpected_contact_force_n, 1.0);
        EXPECT_TRUE(h.simulation.IsPaused());
        EXPECT_NEAR(h.simulation.GetAccumulator(), 0.0, 1e-12);
        // Once aborted, further AdvancePlayPhysics (even after external SetPaused(false)) and
        // PlayScene/StepScene are strictly blocked until Stop.
        const std::uint64_t steps_at_abort = exec->GetStats().executed_steps;
        EXPECT_FALSE(exec->HasRegisteredCompletedCallback());
        h.simulation.SetPaused(false);
        EXPECT_EQ(h.editor->AdvancePlayPhysics(0.016), 0);
        EXPECT_TRUE(h.simulation.IsPaused());
        EXPECT_EQ(exec->GetStats().executed_steps, steps_at_abort);
        EXPECT_FALSE(h.editor->PlayScene());
        EXPECT_FALSE(h.editor->StepScene());
        const Editor::PlayToolbarState tb = h.editor->GetPlayToolbarState();
        EXPECT_FALSE(tb.can_play);
        EXPECT_FALSE(tb.can_step);
        EXPECT_TRUE(tb.can_stop);
        EXPECT_GE(abort_frame_steps, 1);
        EXPECT_LT(abort_frame_steps, 8);  // Halted remaining substeps within the 8-substep frame!

        ASSERT_TRUE(exec->Stop());
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
        EXPECT_FALSE(exec->HasRegisteredCompletedCallback());
    }

    // Part B: Tracking error abort + effort saturation telemetry under tight effort limit & disturbance.
    {
        HeadlessEditorHarness h(/*async_stepping=*/false);
        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("ErrorAbortArm", JointDriveMode::Passive, /*effort_limit=*/2.0);
        edited_root->AddChild(arm);
        h.editor->ClearSceneDirty();

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();

        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 3;
        plan_cfg.waypoints = 10;

        Eigen::VectorXd q_start(2);
        q_start << 0.0, 0.0;
        Eigen::VectorXd q_goal(2);
        q_goal << 0.8, 0.5;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
                << planning->GetDiagnostics().status_message;

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.compensate_bias = false;  // Low effort_limit=2 Nm + gravity -> guaranteed saturation & lag.
        exec_cfg.abort_on_unexpected_contact = false;
        exec_cfg.max_joint_error_abort_rad = 0.045;
        exec->SetConfig(exec_cfg);

        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();

        int abort_steps = 0;
        for (int f = 0; f < 40 && exec->GetState() == TrajectoryExecutionState::Executing; ++f) {
            abort_steps = h.editor->AdvancePlayPhysics(0.016);
        }
        ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Aborted);
        EXPECT_EQ(exec->GetAbortReason(), TrajectoryExecutionAbortReason::JointTrackingErrorExceeded);
        EXPECT_GT(exec->GetStats().peak_joint_error_rad, 0.045);
        EXPECT_GT(exec->GetStats().effort_saturation_steps, 0u);
        EXPECT_TRUE(h.simulation.IsPaused());
        EXPECT_LT(abort_steps, 8);  // Halted mid-substep inside the 8-substep frame!
        const std::uint64_t steps_at_abort = exec->GetStats().executed_steps;
        EXPECT_EQ(h.editor->AdvancePlayPhysics(0.016), 0);
        EXPECT_EQ(exec->GetStats().executed_steps, steps_at_abort);

        ASSERT_TRUE(exec->Stop());
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
        EXPECT_FALSE(exec->HasRegisteredCompletedCallback());
    }
}

TEST(TestTrajectoryExecutionSession, LifecycleStopDuringInitializingExternalResetAndNoResidualCallback) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    HeadlessEditorHarness h(/*async_stepping=*/true);
    Node3D* edited_root = h.editor->GetEditedSceneRoot();
    Robot3D* arm = BuildTwoDofArm("LifecycleArm", JointDriveMode::Passive);
    edited_root->AddChild(arm);
    h.editor->ClearSceneDirty();

    MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
    TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();

    MotionPlanningConfig plan_cfg = planning->GetConfig();
    plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                               ? MotionPlanningRetimer::Toppra
                               : MotionPlanningRetimer::Builtin;
    plan_cfg.spline_order = 3;
    plan_cfg.waypoints = 8;

    Eigen::VectorXd q_start(2);
    q_start << 0.2, -0.2;
    Eigen::VectorXd q_goal(2);
    q_goal << -0.3, 0.3;
    ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg));

    // 1. Stop immediately after Start (during async Initializing) -> clean Idle & restored settings.
    TrajectoryExecutionConfig exec_cfg;
    exec_cfg.fixed_time_step = 0.002;
    exec->SetConfig(exec_cfg);
    ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
    ASSERT_TRUE(exec->Stop());
    WaitForWorkerRetire(h.simulation);
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    EXPECT_FALSE(exec->HasRegisteredCompletedCallback());
    EXPECT_EQ(h.simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);

    // 2. External Play Reset while Executing cleanly detaches TrajectoryExecutionSession.
    ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
    const auto init_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (exec->IsInitializing() && std::chrono::steady_clock::now() < init_deadline) {
        h.editor->AdvancePlayPhysics(0.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
    const std::uint64_t steps_before_reset = exec->GetStats().executed_steps;

    const ScenePlayResetResult reset_res = h.editor->ResetScenePlaySessionWithStatus();
    EXPECT_NE(reset_res, ScenePlayResetResult::Failed);
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    EXPECT_FALSE(exec->HasRegisteredCompletedCallback());

    // Wait for async reset to complete and step normal Play: old execution session must receive 0 steps!
    const auto reset_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (h.editor->HasPendingDeferredPlayReset() && std::chrono::steady_clock::now() < reset_deadline) {
        h.editor->AdvancePlayPhysics(0.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto ready_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while ((!h.simulation.IsWorldReady() || h.simulation.IsAsyncOperationPending()) &&
           std::chrono::steady_clock::now() < ready_deadline) {
        h.editor->AdvancePlayPhysics(0.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (int i = 0; i < 10; ++i) {
        h.editor->AdvancePlayPhysics(0.016);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    EXPECT_EQ(exec->GetStats().executed_steps, steps_before_reset);

    ASSERT_TRUE(h.editor->StopScene());
    WaitForWorkerRetire(h.simulation);
    EXPECT_EQ(h.simulation.GetBackendType(), PhysicsBackendType::Null);
    EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);
    EXPECT_FALSE(h.editor->IsSceneDirty());
}

TEST(TestTrajectoryExecutionSession, CallbackOwnershipLossFaultsWithZeroUncontrolledSteps) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    for (const bool async_mode : {false, true}) {
        for (const bool clear_instead_of_replace : {false, true}) {
            SCOPED_TRACE(fmt::format("async={}, clear={}", async_mode, clear_instead_of_replace));
            HeadlessEditorHarness h(async_mode);
            Node3D* edited_root = h.editor->GetEditedSceneRoot();
            Robot3D* arm = BuildTwoDofArm("CallbackGuardArm", JointDriveMode::Passive);
            edited_root->AddChild(arm);
            h.editor->ClearSceneDirty();

            MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
            TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();

            MotionPlanningConfig plan_cfg = planning->GetConfig();
            plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                       ? MotionPlanningRetimer::Toppra
                                       : MotionPlanningRetimer::Builtin;
            plan_cfg.spline_order = 3;
            plan_cfg.waypoints = 8;

            Eigen::VectorXd q_start(2);
            q_start << 0.15, -0.25;
            Eigen::VectorXd q_goal(2);
            q_goal << -0.35, 0.45;
            ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
                    << planning->GetDiagnostics().status_message;

            TrajectoryExecutionConfig exec_cfg;
            exec_cfg.fixed_time_step = 0.002;
            exec_cfg.reset_robot_to_start = true;
            exec_cfg.compensate_bias = true;
            exec->SetConfig(exec_cfg);

            ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
            if (async_mode) {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (exec->IsInitializing() && std::chrono::steady_clock::now() < deadline) {
                    h.editor->AdvancePlayPhysics(0.0);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing) << exec->GetStatusMessage();
                // Wait for worker idle before injecting callback overwrite so exact zero-step check is deterministic.
                while (h.simulation.IsAsyncOperationPending() && std::chrono::steady_clock::now() < deadline) {
                    h.editor->AdvancePlayPhysics(0.0);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            } else {
                ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
            }
            EXPECT_TRUE(exec->HasRegisteredCompletedCallback());

            // Inject external callback theft or clearing (mirrors reviewer probe).
            int external_cb_calls = 0;
            if (clear_instead_of_replace) {
                h.simulation.ClearFixedStepCompletedCallback();
            } else {
                h.simulation.SetFixedStepCompletedCallback(
                        [&](const std::shared_ptr<const SimulationStateFrame>&) { ++external_cb_calls; });
            }
            EXPECT_FALSE(exec->HasRegisteredCompletedCallback());

            const std::uint64_t frames_before = h.simulation.GetFrameCount();
            const std::uint64_t steps_before = exec->GetStats().executed_steps;

            // AdvancePlayPhysics, StepScene, and PlayScene must all reject with 0 additional physics steps.
            for (int f = 0; f < 10; ++f) {
                EXPECT_EQ(h.editor->AdvancePlayPhysics(0.016), 0);
            }
            EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Faulted);
            EXPECT_EQ(exec->GetAbortReason(), TrajectoryExecutionAbortReason::ExternalSessionInterrupted);
            EXPECT_TRUE(h.simulation.IsPaused());
            EXPECT_FALSE(exec->HasRegisteredCompletedCallback());
            EXPECT_FALSE(h.editor->StepScene());
            EXPECT_FALSE(h.editor->PlayScene());
            EXPECT_EQ(h.simulation.GetFrameCount(), frames_before);
            EXPECT_EQ(exec->GetStats().executed_steps, steps_before);
            EXPECT_EQ(external_cb_calls, 0);

            ASSERT_TRUE(exec->Stop());
            WaitForWorkerRetire(h.simulation);
            EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
            EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);
        }
    }

    // Async Initializing: replacing the safety callback before Install finishes faults cleanly with 0 steps.
    {
        HeadlessEditorHarness h(/*async_stepping=*/true);
        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("InitCallbackArm", JointDriveMode::Passive);
        edited_root->AddChild(arm);
        h.editor->ClearSceneDirty();

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 3;
        plan_cfg.waypoints = 8;
        Eigen::VectorXd q_start(2);
        q_start << 0.1, -0.1;
        Eigen::VectorXd q_goal(2);
        q_goal << -0.2, 0.2;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg));

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec->SetConfig(exec_cfg);
        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();

        h.simulation.SetFixedStepCompletedCallback([](const std::shared_ptr<const SimulationStateFrame>&) {});
        EXPECT_FALSE(exec->HasRegisteredCompletedCallback());

        EXPECT_EQ(h.editor->AdvancePlayPhysics(0.016), 0);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Faulted);
        EXPECT_EQ(exec->GetAbortReason(), TrajectoryExecutionAbortReason::ExternalSessionInterrupted);
        EXPECT_TRUE(h.simulation.IsPaused());
        EXPECT_EQ(h.simulation.GetFrameCount(), 0u);
        EXPECT_EQ(exec->GetStats().executed_steps, 0u);

        ASSERT_TRUE(exec->Stop());
        WaitForWorkerRetire(h.simulation);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    }
}

TEST(TestTrajectoryExecutionSession, ExternalResetAndFixedTimeStepChangeFaultBeforeNextStep) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    // Part A: Direct SimulationServer::Reset() during Executing must fault with strictly 0 steps after Reset.
    for (const bool async_mode : {false, true}) {
        SCOPED_TRACE(fmt::format("external_reset async={}", async_mode));
        HeadlessEditorHarness h(async_mode);
        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("ExternalResetArm", JointDriveMode::Passive);
        edited_root->AddChild(arm);
        h.editor->ClearSceneDirty();

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 3;
        plan_cfg.waypoints = 8;
        Eigen::VectorXd q_start(2);
        q_start << 0.15, -0.25;
        Eigen::VectorXd q_goal(2);
        q_goal << -0.35, 0.45;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg));

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec->SetConfig(exec_cfg);
        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();

        if (async_mode) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (exec->IsInitializing() && std::chrono::steady_clock::now() < deadline) {
                h.editor->AdvancePlayPhysics(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
            while (exec->GetStats().executed_steps < 2u && std::chrono::steady_clock::now() < deadline) {
                h.editor->AdvancePlayPhysics(0.002);
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            while (h.simulation.IsAsyncOperationPending() && std::chrono::steady_clock::now() < deadline) {
                h.editor->AdvancePlayPhysics(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        } else {
            EXPECT_GT(h.editor->AdvancePlayPhysics(0.016), 0);
        }
        ASSERT_GT(exec->GetStats().executed_steps, 0u);
        const std::uint64_t exec_steps_before_reset = exec->GetStats().executed_steps;

        ASSERT_TRUE(h.simulation.Reset());
        EXPECT_EQ(h.simulation.GetFrameCount(), 0u);

        // Zero uncontrolled steps allowed after external Reset.
        EXPECT_EQ(h.editor->AdvancePlayPhysics(0.016), 0);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Faulted);
        EXPECT_EQ(exec->GetAbortReason(), TrajectoryExecutionAbortReason::ExternalSessionInterrupted);
        EXPECT_TRUE(h.simulation.IsPaused());
        EXPECT_FALSE(h.editor->StepScene());
        EXPECT_FALSE(h.editor->PlayScene());
        EXPECT_EQ(h.simulation.GetFrameCount(), 0u);
        EXPECT_EQ(exec->GetStats().executed_steps, exec_steps_before_reset);

        ASSERT_TRUE(exec->Stop());
        WaitForWorkerRetire(h.simulation);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
        EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);
    }

    // Part B: PhysicsPanel locks fixed dt during trajectory execution, and external SetFixedTimeStep()
    // faults immediately before submitting the next physics step (0 unstable steps).
    {
        HeadlessEditorHarness h(/*async_stepping=*/false);
        auto& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(800.0f, 600.0f);
        unsigned char* pixels = nullptr;
        int width = 0;
        int height = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("FixedDtLockArm", JointDriveMode::Position);
        edited_root->AddChild(arm);
        h.editor->ClearSceneDirty();

        auto* physics_panel = Object::New<PhysicsPanel>();
        auto draw_physics_panel = [&]() {
            ImGui::NewFrame();
            ImGui::Begin("PhysicsPanelFixedDtLockTest");
            physics_panel->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        draw_physics_panel();
        EXPECT_FALSE(physics_panel->IsFixedTimeStepLocked());

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 5;
        plan_cfg.use_default_jerk_limit = true;
        plan_cfg.default_jerk_limit = 60.0;
        plan_cfg.waypoints = 10;

        Eigen::VectorXd q_start(2);
        q_start << 0.65, -0.45;
        Eigen::VectorXd q_goal(2);
        q_goal << -0.55, -0.45;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg));

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.compensate_bias = true;
        exec->SetConfig(exec_cfg);
        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();

        draw_physics_panel();
        EXPECT_TRUE(physics_panel->IsFixedTimeStepLocked());

        EXPECT_EQ(h.editor->AdvancePlayPhysics(0.004), 2);
        const std::uint64_t frames_before = h.simulation.GetFrameCount();
        const std::uint64_t steps_before = exec->GetStats().executed_steps;

        // Externally mutate fixed dt 10x (0.002 -> 0.020): must fault with 0 extra steps.
        h.simulation.SetFixedTimeStep(0.020);
        EXPECT_EQ(h.editor->AdvancePlayPhysics(0.040), 0);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Faulted);
        EXPECT_EQ(exec->GetAbortReason(), TrajectoryExecutionAbortReason::ExternalSessionInterrupted);
        EXPECT_TRUE(h.simulation.IsPaused());
        EXPECT_FALSE(h.editor->StepScene());
        EXPECT_FALSE(h.editor->PlayScene());
        EXPECT_EQ(h.simulation.GetFrameCount(), frames_before);
        EXPECT_EQ(exec->GetStats().executed_steps, steps_before);
        EXPECT_LT(exec->GetStats().peak_joint_error_rad, 0.05);

        ASSERT_TRUE(exec->Stop());
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
        EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);

        draw_physics_panel();
        EXPECT_FALSE(physics_panel->IsFixedTimeStepLocked());

        Object::Delete(physics_panel);
    }
}

TEST(TestTrajectoryExecutionSession, RuntimePhysicsProcessMutationsCancelCurrentStepWithZeroLeak) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    enum class ProbeMutation {
        ClearCallback,
        ReplaceCallback,
        ChangeFixedDt,
        ClearCancelAndRecursiveStep,
    };
    struct ProbeCase {
        ProbeMutation mutation;
        bool async_mode;
        bool single_step;
        const char* label;
    };

    const std::vector<ProbeCase> cases = {
            {ProbeMutation::ClearCallback, false, false, "clear_cb_sync_realtime"},
            {ProbeMutation::ClearCallback, true, false, "clear_cb_async_realtime"},
            {ProbeMutation::ClearCallback, false, true, "clear_cb_sync_single_step"},
            {ProbeMutation::ClearCallback, true, true, "clear_cb_async_single_step"},
            {ProbeMutation::ReplaceCallback, false, true, "replace_cb_sync_single_step"},
            {ProbeMutation::ReplaceCallback, true, true, "replace_cb_async_single_step"},
            {ProbeMutation::ChangeFixedDt, false, false, "change_dt_sync_realtime"},
            {ProbeMutation::ChangeFixedDt, true, false, "change_dt_async_realtime"},
            {ProbeMutation::ChangeFixedDt, false, true, "change_dt_sync_single_step"},
            {ProbeMutation::ChangeFixedDt, true, true, "change_dt_async_single_step"},
            {ProbeMutation::ClearCancelAndRecursiveStep, false, false, "recursive_step_sync_realtime"},
            {ProbeMutation::ClearCancelAndRecursiveStep, true, false, "recursive_step_async_realtime"},
            {ProbeMutation::ClearCancelAndRecursiveStep, false, true, "recursive_step_sync_single_step"},
            {ProbeMutation::ClearCancelAndRecursiveStep, true, true, "recursive_step_async_single_step"},
    };

    for (const ProbeCase& tc : cases) {
        SCOPED_TRACE(tc.label);
        HeadlessEditorHarness h(tc.async_mode);
        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("ProbeArm", JointDriveMode::Passive);
        edited_root->AddChild(arm);
        h.editor->ClearSceneDirty();

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();

        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 3;
        plan_cfg.waypoints = 8;

        Eigen::VectorXd q_start(2);
        q_start << 0.15, -0.25;
        Eigen::VectorXd q_goal(2);
        q_goal << -0.35, 0.45;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
                << planning->GetDiagnostics().status_message;

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.start_paused = tc.single_step;
        exec_cfg.compensate_bias = true;
        exec->SetConfig(exec_cfg);

        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
        if (tc.async_mode) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (exec->IsInitializing() && std::chrono::steady_clock::now() < deadline) {
                h.editor->AdvancePlayPhysics(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing) << exec->GetStatusMessage();
            while (h.simulation.IsAsyncOperationPending() && std::chrono::steady_clock::now() < deadline) {
                h.editor->AdvancePlayPhysics(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        } else {
            ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
        }

        Node* runtime_root = h.editor->GetActiveSceneRoot();
        ASSERT_NE(runtime_root, nullptr);
        auto* probe = Object::New<TrajectoryPhysicsProcessProbeNode>();
        probe->SetName("RuntimeMutationProbe");
        probe->SetPhysicsProcess(true);
        int external_cb_calls = 0;
        bool recursive_step_accepted = false;
        int recursive_advance_steps = 0;
        probe->on_physics_process = [&]() {
            if (auto* rt_scene = h.simulation.GetRuntimeScene(); rt_scene != nullptr && rt_scene->IsValid()) {
                // Queue a rogue command before mutating to ensure async DiscardCommands drops it cleanly.
                (void)rt_scene->SetJointPositionTarget("ProbeArm", "joint1", 1.23);
            }
            switch (tc.mutation) {
                case ProbeMutation::ClearCallback:
                    h.simulation.ClearFixedStepCompletedCallback();
                    break;
                case ProbeMutation::ReplaceCallback:
                    h.simulation.SetFixedStepCompletedCallback(
                            [&](const std::shared_ptr<const SimulationStateFrame>&) { ++external_cb_calls; });
                    break;
                case ProbeMutation::ChangeFixedDt:
                    h.simulation.SetFixedTimeStep(0.020);
                    break;
                case ProbeMutation::ClearCancelAndRecursiveStep:
                    h.simulation.ClearFixedStepCompletedCallback();
                    h.simulation.CancelCurrentFixedStep();
                    recursive_step_accepted = h.simulation.RequestStep([](RealType) {});
                    recursive_advance_steps = h.simulation.AdvanceRealtime(0.016, [](RealType) {});
                    break;
            }
        };
        runtime_root->AddChild(probe);

        const std::uint64_t frames_before = h.simulation.GetFrameCount();
        const std::uint64_t exec_steps_before = exec->GetStats().executed_steps;

        if (tc.single_step) {
            EXPECT_FALSE(h.editor->StepScene());
        } else {
            EXPECT_EQ(h.editor->AdvancePlayPhysics(0.016), 0);
        }
        // Drain any accidental background work in async mode to prove 0 steps were submitted.
        if (tc.async_mode) {
            for (int i = 0; i < 10; ++i) {
                EXPECT_EQ(h.editor->AdvancePlayPhysics(0.0), 0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            EXPECT_FALSE(h.simulation.IsAsyncOperationPending());
        }

        EXPECT_EQ(probe->physics_calls, 1);
        EXPECT_FALSE(recursive_step_accepted);
        EXPECT_EQ(recursive_advance_steps, 0);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Faulted);
        EXPECT_EQ(exec->GetAbortReason(), TrajectoryExecutionAbortReason::ExternalSessionInterrupted);
        EXPECT_TRUE(h.simulation.IsPaused());
        EXPECT_FALSE(h.simulation.IsFaulted());
        EXPECT_EQ(h.simulation.GetFrameCount(), frames_before);
        EXPECT_EQ(exec->GetStats().executed_steps, exec_steps_before);
        EXPECT_DOUBLE_EQ(exec->GetStats().commanded_time_s, 0.0);
        EXPECT_EQ(external_cb_calls, 0);

        ASSERT_TRUE(exec->Stop());
        WaitForWorkerRetire(h.simulation);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
        EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);
    }

    // Verify normal paused single-step with a benign runtime PhysicsProcess node still advances 1 step.
    for (const bool async_mode : {false, true}) {
        SCOPED_TRACE(fmt::format("benign_paused_single_step async={}", async_mode));
        HeadlessEditorHarness h(async_mode);
        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("BenignStepArm", JointDriveMode::Passive);
        edited_root->AddChild(arm);
        h.editor->ClearSceneDirty();

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();

        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 3;
        plan_cfg.waypoints = 8;

        Eigen::VectorXd q_start(2);
        q_start << 0.15, -0.25;
        Eigen::VectorXd q_goal(2);
        q_goal << -0.35, 0.45;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg));

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.start_paused = true;
        exec_cfg.compensate_bias = true;
        exec->SetConfig(exec_cfg);

        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
        if (async_mode) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (exec->IsInitializing() && std::chrono::steady_clock::now() < deadline) {
                h.editor->AdvancePlayPhysics(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
        }

        Node* runtime_root = h.editor->GetActiveSceneRoot();
        ASSERT_NE(runtime_root, nullptr);
        auto* probe = Object::New<TrajectoryPhysicsProcessProbeNode>();
        probe->SetName("BenignProbe");
        probe->SetPhysicsProcess(true);
        runtime_root->AddChild(probe);

        EXPECT_TRUE(h.simulation.IsPaused());
        EXPECT_TRUE(h.editor->StepScene());
        if (async_mode) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while ((h.simulation.IsAsyncOperationPending() || exec->GetStats().executed_steps < 1u) &&
                   std::chrono::steady_clock::now() < deadline) {
                h.editor->AdvancePlayPhysics(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        EXPECT_EQ(probe->physics_calls, 1);
        EXPECT_EQ(h.simulation.GetFrameCount(), 1u);
        EXPECT_EQ(exec->GetStats().executed_steps, 1u);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
        EXPECT_TRUE(h.simulation.IsPaused());

        ASSERT_TRUE(exec->Stop());
        WaitForWorkerRetire(h.simulation);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
    }
}

TEST(TestTrajectoryExecutionSession, PanelUiStatesTelemetryPlotsAnd3DOverlaysAcrossLifecycle) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }
    const std::filesystem::path panda_dir =
            std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "panda_trajopt";
    if (!std::filesystem::exists(panda_dir / "world.jscn")) {
        GTEST_SKIP() << "Panda example scene missing";
    }

    // 1. Panda full lifecycle: Idle -> Ready + Edit Preview -> Stale -> Executing -> HoldingGoal -> Idle.
    {
        HeadlessEditorHarness h(/*async_stepping=*/false);
        ASSERT_TRUE(h.LoadProjectScene(panda_dir, "res://world.jscn"));

        auto& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(1024.0f, 768.0f);
        unsigned char* pixels = nullptr;
        int width = 0;
        int height = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

        auto* panel = Object::New<MotionPlanningPanel>();
        auto draw_panel = [&]() {
            ImGui::NewFrame();
            ImGui::SetNextWindowSize(ImVec2(420.0f, 700.0f), ImGuiCond_Always);
            ImGui::Begin("MotionPlanningExecUiTest");
            panel->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
        ASSERT_NE(planning, nullptr);
        ASSERT_NE(exec, nullptr);

        h.editor->UpdatePlanningSessions(0.0);
        ASSERT_TRUE(planning->GetBridge().IsReady());

        // Phase A: Idle without a trajectory -> Execute button disabled with clear reason.
        draw_panel();
        EXPECT_TRUE(panel->GetExecutionUiState().available);
        EXPECT_FALSE(panel->GetExecutionUiState().can_execute);
        EXPECT_FALSE(panel->GetExecutionUiState().can_stop);
        EXPECT_FALSE(panel->GetExecutionUiState().showing_active_execution);
        EXPECT_FALSE(panel->GetExecutionUiState().disabled_execute_reason.empty());

        std::string hud_text;
        ImU32 hud_col = 0;
        EXPECT_FALSE(SceneView3DPanel::BuildTrajectoryExecutionHudBadge(exec, &hud_text, &hud_col));

        // Phase B: Plan Panda order=5 trajectory & enable edit-mode timeline preview.
        Eigen::VectorXd q_start(7);
        q_start << 0.0, -0.5, 0.0, -1.8, 0.0, 1.5, 0.785;
        Eigen::VectorXd q_goal(7);
        q_goal << 0.65, -0.35, -0.25, -1.6, 0.2, 1.75, 0.35;

        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 5;
        plan_cfg.use_default_jerk_limit = true;
        plan_cfg.default_jerk_limit = 80.0;
        plan_cfg.waypoints = 14;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
                << planning->GetDiagnostics().status_message;

        planning->StartPreview();
        planning->SeekPreviewTime(0.15);
        draw_panel();
        EXPECT_TRUE(panel->GetExecutionUiState().can_execute);
        EXPECT_TRUE(panel->GetExecutionUiState().disabled_execute_reason.empty());
        EXPECT_EQ(panel->GetExecutionUiState().observed_state, TrajectoryExecutionState::Idle);

        // Edit-mode overlay assembly emits timeline preview ghost and planned EE path.
        std::vector<VisualMeshRenderItem> edit_meshes;
        DebugPrimitivesData edit_prims;
        SceneView3DPanel::CollectPlanningAndExecutionOverlays(h.editor, &edit_meshes, &edit_prims);
        EXPECT_FALSE(edit_meshes.empty());
        EXPECT_FALSE(edit_prims.lines.empty());

        // Phase C: Stale trajectory disables Execute button with stale reason.
        MotionPlanningConfig stale_cfg = plan_cfg;
        stale_cfg.velocity_scale = 0.45;
        planning->SetConfig(stale_cfg);
        h.editor->UpdatePlanningSessions(0.0);
        ASSERT_EQ(planning->GetStatus(), MotionPlanningStatus::Stale);
        draw_panel();
        EXPECT_FALSE(panel->GetExecutionUiState().can_execute);
        EXPECT_NE(panel->GetExecutionUiState().disabled_execute_reason.find("stale"), std::string::npos);

        // Re-plan cleanly back to Ready.
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg));
        const std::uint64_t scene_ver_before = h.editor->GetSceneChangeVersion();

        // Phase D: Start MuJoCo closed-loop execution; verify active config freeze & live visual toggles.
        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.compensate_bias = true;
        exec_cfg.abort_on_unexpected_contact = true;
        exec_cfg.show_reference_ee_path = true;
        exec_cfg.show_actual_ee_trail = true;
        exec_cfg.show_reference_ghost = true;
        exec->SetConfig(exec_cfg);
        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();

        // Mutating non-visual fields via SetConfig() while active must NOT alter active_config_.
        TrajectoryExecutionConfig tampered = exec_cfg;
        tampered.fixed_time_step = 0.05;
        tampered.abort_on_unexpected_contact = false;
        tampered.compensate_bias = false;
        tampered.show_reference_ghost = false;
        exec->SetConfig(tampered);
        EXPECT_DOUBLE_EQ(exec->GetActiveConfig().fixed_time_step, 0.002);
        EXPECT_TRUE(exec->GetActiveConfig().abort_on_unexpected_contact);
        EXPECT_TRUE(exec->GetActiveConfig().compensate_bias);
        EXPECT_FALSE(exec->GetActiveConfig().show_reference_ghost);
        // Restore clean config & visual options.
        exec->SetConfig(exec_cfg);
        EXPECT_TRUE(exec->GetActiveConfig().show_reference_ghost);

        // Step mid-trajectory (Executing).
        for (int f = 0; f < 10; ++f) {
            h.editor->AdvancePlayPhysics(0.016);
        }
        ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
        EXPECT_TRUE(planning->IsSuspendedForPlayMode());
        // Timeline preview state stays cached for post-Play restore, yet SceneView3DPanel
        // suppresses edit-mode preview Ghost while execution is active (verified below).

        // Render MotionPlanningPanel across all 4 telemetry channels in Executing state.
        for (int ch = 0; ch < 4; ++ch) {
            panel->SetExecutionTelemetryChannel(ch);
            panel->SetExecutionTelemetryJointIndex(std::min(ch, 6));
            draw_panel();
            const auto& ui = panel->GetExecutionUiState();
            EXPECT_TRUE(ui.showing_active_execution);
            EXPECT_TRUE(ui.can_stop);
            EXPECT_TRUE(ui.can_restart);
            EXPECT_FALSE(ui.can_execute);
            EXPECT_TRUE(ui.showing_telemetry_plot);
            EXPECT_EQ(ui.observed_state, TrajectoryExecutionState::Executing);
        }

        // Verify 3D overlays during Executing: translucent cyan Reference Ghost + dual distinct EE lines.
        std::vector<VisualMeshRenderItem> exec_meshes;
        DebugPrimitivesData exec_prims;
        SceneView3DPanel::CollectPlanningAndExecutionOverlays(h.editor, &exec_meshes, &exec_prims);
        ASSERT_FALSE(exec_meshes.empty());
        for (const VisualMeshRenderItem& item : exec_meshes) {
            EXPECT_EQ(item.material.alpha_mode, AlphaMode::Blend);
            EXPECT_FALSE(item.cast_shadow);
            EXPECT_EQ(item.instance_id, 0u);
            EXPECT_GT(item.material.albedo.blue(), item.material.albedo.red());
        }
        bool saw_cyan_ref = false;
        bool saw_green_actual = false;
        for (const DebugLineSegment& seg : exec_prims.lines) {
            if (seg.color.blue() > 0.8f && seg.color.red() < 0.3f) {
                saw_cyan_ref = true;
            }
            if (seg.color.green() > 0.9f && seg.color.blue() < 0.6f && seg.color.red() < 0.4f) {
                saw_green_actual = true;
            }
        }
        EXPECT_TRUE(saw_cyan_ref);
        EXPECT_TRUE(saw_green_actual);

        // Live visual toggles suppress overlays cleanly without disturbing execution.
        exec->SetVisualOverlayOptions(false, false, false);
        SceneView3DPanel::CollectPlanningAndExecutionOverlays(h.editor, &exec_meshes, &exec_prims);
        EXPECT_TRUE(exec_meshes.empty());
        EXPECT_TRUE(exec_prims.Empty());
        exec->SetVisualOverlayOptions(true, true, true);

        ASSERT_TRUE(SceneView3DPanel::BuildTrajectoryExecutionHudBadge(exec, &hud_text, &hud_col));
        EXPECT_NE(hud_text.find("Executing"), std::string::npos);
        EXPECT_EQ(hud_text.find("###"), std::string::npos);

        // Phase E: Advance through completion + 0.2 s settling window (HoldingGoal).
        const double target_sim_s = planning->GetTrajectoryDuration() + 0.24;
        const int max_frames = static_cast<int>(std::ceil(target_sim_s / 0.016)) + 5;
        for (int f = 0; f < max_frames && !exec->GetStats().settling_window_completed; ++f) {
            h.editor->AdvancePlayPhysics(0.016);
        }
        ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::HoldingGoal);
        ASSERT_TRUE(exec->GetStats().settling_window_completed);

        draw_panel();
        EXPECT_TRUE(panel->GetExecutionUiState().showing_active_execution);
        EXPECT_TRUE(panel->GetExecutionUiState().showing_telemetry_plot);
        EXPECT_EQ(panel->GetExecutionUiState().observed_state, TrajectoryExecutionState::HoldingGoal);

        ASSERT_TRUE(SceneView3DPanel::BuildTrajectoryExecutionHudBadge(exec, &hud_text, &hud_col));
        EXPECT_NE(hud_text.find("Goal Settled"), std::string::npos);
        EXPECT_EQ(hud_text.find("###"), std::string::npos);

        // Stop restores clean Edit Mode without dirtying edited scene.
        ASSERT_TRUE(exec->Stop());
        h.editor->UpdatePlanningSessions(0.0);
        draw_panel();
        EXPECT_FALSE(panel->GetExecutionUiState().showing_active_execution);
        EXPECT_TRUE(panel->GetExecutionUiState().can_execute);
        EXPECT_EQ(panel->GetExecutionUiState().observed_state, TrajectoryExecutionState::Idle);
        EXPECT_FALSE(h.editor->IsSceneDirty());
        EXPECT_EQ(h.editor->GetSceneChangeVersion(), scene_ver_before);

        Object::Delete(panel);
    }

    // 2. Aborted and Faulted states render cleanly in MotionPlanningPanel + amber/red HUD & overlays.
    {
        HeadlessEditorHarness h(/*async_stepping=*/false);
        auto& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(1024.0f, 768.0f);
        unsigned char* pixels = nullptr;
        int width = 0;
        int height = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("UiAbortArm", JointDriveMode::Passive, /*effort_limit=*/2.0);
        edited_root->AddChild(arm);
        h.editor->ClearSceneDirty();

        auto* panel = Object::New<MotionPlanningPanel>();
        auto draw_panel = [&]() {
            ImGui::NewFrame();
            ImGui::SetNextWindowSize(ImVec2(420.0f, 700.0f), ImGuiCond_Always);
            ImGui::Begin("MotionPlanningAbortUiTest");
            panel->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 3;
        plan_cfg.waypoints = 10;
        Eigen::VectorXd q_start(2);
        q_start << 0.0, 0.0;
        Eigen::VectorXd q_goal(2);
        q_goal << 0.8, 0.5;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg));

        // Aborted state via tight tracking error limit.
        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.compensate_bias = false;
        exec_cfg.abort_on_unexpected_contact = false;
        exec_cfg.max_joint_error_abort_rad = 0.045;
        exec->SetConfig(exec_cfg);
        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();

        for (int f = 0; f < 40 && exec->GetState() == TrajectoryExecutionState::Executing; ++f) {
            h.editor->AdvancePlayPhysics(0.016);
        }
        ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Aborted);

        for (int ch = 0; ch < 4; ++ch) {
            panel->SetExecutionTelemetryChannel(ch);
            draw_panel();
            EXPECT_TRUE(panel->GetExecutionUiState().showing_active_execution);
            EXPECT_TRUE(panel->GetExecutionUiState().can_stop);
            EXPECT_EQ(panel->GetExecutionUiState().observed_state, TrajectoryExecutionState::Aborted);
        }

        std::vector<VisualMeshRenderItem> abort_meshes;
        DebugPrimitivesData abort_prims;
        SceneView3DPanel::CollectPlanningAndExecutionOverlays(h.editor, &abort_meshes, &abort_prims);
        bool saw_red_actual = false;
        for (const DebugLineSegment& seg : abort_prims.lines) {
            if (seg.color.red() > 0.9f && seg.color.green() < 0.5f) {
                saw_red_actual = true;
            }
        }
        EXPECT_TRUE(saw_red_actual);

        std::string hud_text;
        ImU32 hud_col = 0;
        ASSERT_TRUE(SceneView3DPanel::BuildTrajectoryExecutionHudBadge(exec, &hud_text, &hud_col));
        EXPECT_NE(hud_text.find("ABORTED"), std::string::npos);
        EXPECT_EQ(hud_text.find("###"), std::string::npos);

        ASSERT_TRUE(exec->Stop());

        // Faulted state via external callback clear.
        exec_cfg.compensate_bias = true;
        exec_cfg.max_joint_error_abort_rad = 0.25;
        exec->SetConfig(exec_cfg);
        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
        h.simulation.ClearFixedStepCompletedCallback();
        EXPECT_EQ(h.editor->AdvancePlayPhysics(0.016), 0);
        ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Faulted);

        draw_panel();
        EXPECT_TRUE(panel->GetExecutionUiState().showing_active_execution);
        EXPECT_TRUE(panel->GetExecutionUiState().can_stop);
        EXPECT_EQ(panel->GetExecutionUiState().observed_state, TrajectoryExecutionState::Faulted);

        ASSERT_TRUE(SceneView3DPanel::BuildTrajectoryExecutionHudBadge(exec, &hud_text, &hud_col));
        EXPECT_NE(hud_text.find("FAULTED"), std::string::npos);
        EXPECT_EQ(hud_text.find("###"), std::string::npos);

        ASSERT_TRUE(exec->Stop());
        Object::Delete(panel);
    }
}

TEST(TestTrajectoryExecutionSession, AsyncRestartHandlesWorkerRetirementAcrossStatesAndStopCancellation) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto init_imgui_fonts = []() {
        auto& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(1024.0f, 768.0f);
        unsigned char* pixels = nullptr;
        int width = 0;
        int height = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    };

    // Part A: Deterministic gated worker-retirement wait, continuous edit lock,
    // UI/HUD state, completion into real async MuJoCo execution, and Stop cancellation.
    {
        struct RetireGate {
            std::mutex mutex;
            std::condition_variable cv;
            bool hold_retire{false};
            int entered_retire_count{0};
            int exited_retire_count{0};
        };

        class ControlledRetireWorld final : public NullPhysicsWorld {
        public:
            explicit ControlledRetireWorld(std::shared_ptr<RetireGate> gate) : gate_(std::move(gate)) {}
            ~ControlledRetireWorld() override {
                if (!gate_) return;
                std::unique_lock<std::mutex> lock(gate_->mutex);
                if (!gate_->hold_retire) return;
                ++gate_->entered_retire_count;
                gate_->cv.notify_all();
                gate_->cv.wait(lock, [&]() { return !gate_->hold_retire; });
                ++gate_->exited_retire_count;
                gate_->cv.notify_all();
            }

        private:
            std::shared_ptr<RetireGate> gate_;
        };

        auto gate = std::make_shared<RetireGate>();
        const PhysicsBackendInfo original_null_info = PhysicsServer::GetBackendInfo(PhysicsBackendType::Null);
        struct BackendRestoreGuard {
            PhysicsBackendInfo info;
            std::shared_ptr<RetireGate> gate;
            ~BackendRestoreGuard() {
                if (gate) {
                    std::lock_guard<std::mutex> lock(gate->mutex);
                    gate->hold_retire = false;
                    gate->cv.notify_all();
                }
                PhysicsServer::RegisterBackend(info, []() -> Ref<PhysicsWorld> {
                    return MakeRef<NullPhysicsWorld>();
                });
            }
        } backend_guard{original_null_info, gate};

        PhysicsServer::RegisterBackend(original_null_info, [gate]() -> Ref<PhysicsWorld> {
            return MakeRef<ControlledRetireWorld>(gate);
        });

        HeadlessEditorHarness h(/*async_stepping=*/true);
        init_imgui_fonts();
        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("GatedRestartArm", JointDriveMode::Passive);
        edited_root->AddChild(arm);
        auto* tag_node = Object::New<Node3D>();
        tag_node->SetName("EditLockProbe");
        edited_root->AddChild(tag_node);
        const ObjectID tag_node_id = tag_node->GetInstanceId();
        h.editor->ClearSceneDirty();

        auto* mp_panel = Object::New<MotionPlanningPanel>();
        auto* phys_panel = Object::New<PhysicsPanel>();
        auto draw_panels = [&]() {
            ImGui::NewFrame();
            ImGui::SetNextWindowSize(ImVec2(420.0f, 700.0f), ImGuiCond_Always);
            ImGui::Begin("GatedRestartMP");
            mp_panel->OnImGuiContent();
            ImGui::End();
            ImGui::Begin("GatedRestartPhys");
            phys_panel->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
        ASSERT_NE(planning, nullptr);
        ASSERT_NE(exec, nullptr);

        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 3;
        plan_cfg.waypoints = 8;
        Eigen::VectorXd q_start(2);
        q_start << 0.1, -0.2;
        Eigen::VectorXd q_goal(2);
        q_goal << -0.3, 0.35;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
                << planning->GetDiagnostics().status_message;

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.compensate_bias = true;
        exec->SetConfig(exec_cfg);

        auto trigger_gated_retirement = [&](int expected_retire_entry) {
            ScenePlayStartOptions null_opts;
            null_opts.run_node_scripts = false;
            null_opts.override_backend = PhysicsBackendType::Null;
            h.simulation.SetBackendType(PhysicsBackendType::Null);
            ASSERT_TRUE(h.editor->PlayScene(null_opts));
            const auto ready_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while ((!h.simulation.IsWorldReady() || h.simulation.IsAsyncOperationPending()) &&
                   std::chrono::steady_clock::now() < ready_deadline) {
                h.editor->AdvancePlayPhysics(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_TRUE(h.simulation.IsWorldReady());
            {
                std::lock_guard<std::mutex> lock(gate->mutex);
                gate->hold_retire = true;
            }
            ASSERT_TRUE(exec->Restart(h.editor, planning)) << exec->GetLastError();
            {
                std::unique_lock<std::mutex> lock(gate->mutex);
                ASSERT_TRUE(gate->cv.wait_for(lock, std::chrono::seconds(5), [&]() {
                    return gate->entered_retire_count >= expected_retire_entry;
                }));
            }
        };

        // Sub-case A1: Gated Restart holds edit lock & UI/HUD, then auto-starts real MuJoCo execution.
        trigger_gated_retirement(/*expected_retire_entry=*/1);
        EXPECT_TRUE(h.simulation.IsWorkerRetiring());
        EXPECT_TRUE(exec->IsActive());
        EXPECT_TRUE(exec->IsInitializing());
        EXPECT_TRUE(exec->IsRestartPending());
        EXPECT_TRUE(exec->GetDiagnostics().restart_pending);
        EXPECT_TRUE(exec->GetLastError().empty());
        EXPECT_TRUE(h.editor->IsPlayActiveOrResetPending());
        EXPECT_TRUE(h.editor->IsTrajectoryExecutionRestartPending());
        EXPECT_TRUE(h.editor->GetEngineContext()->IsScenePlayActive());
        // Scene mutations must remain locked throughout worker retirement wait.
        EXPECT_FALSE(h.editor->GetEngineContext()->ExecuteSceneCommand(
                std::make_unique<RenameNodeCommand>(tag_node_id, "MutatedDuringRestartWait")));
        EXPECT_EQ(tag_node->GetName(), "EditLockProbe");
        // Non-blocking ticks return 0 while worker is retiring.
        EXPECT_EQ(h.editor->AdvancePlayPhysics(0.016), 0);
        EXPECT_FALSE(h.editor->PlayScene());
        EXPECT_FALSE(h.editor->StepScene());
        EXPECT_TRUE(exec->IsRestartPending());

        const Editor::PlayToolbarState tb_wait = h.editor->GetPlayToolbarState();
        EXPECT_FALSE(tb_wait.can_play);
        EXPECT_FALSE(tb_wait.can_pause);
        EXPECT_FALSE(tb_wait.can_step);
        EXPECT_TRUE(tb_wait.can_stop);

        draw_panels();
        EXPECT_TRUE(mp_panel->GetExecutionUiState().showing_active_execution);
        EXPECT_TRUE(mp_panel->GetExecutionUiState().restart_pending);
        EXPECT_TRUE(mp_panel->GetExecutionUiState().can_stop);
        EXPECT_FALSE(mp_panel->GetExecutionUiState().can_restart);
        EXPECT_FALSE(mp_panel->GetExecutionUiState().can_execute);
        EXPECT_TRUE(phys_panel->IsFixedTimeStepLocked());

        std::string hud_text;
        ImU32 hud_col = 0;
        ASSERT_TRUE(SceneView3DPanel::BuildTrajectoryExecutionHudBadge(exec, &hud_text, &hud_col));
        EXPECT_NE(hud_text.find("Restarting"), std::string::npos);
        EXPECT_EQ(hud_text.find("###"), std::string::npos);
        std::vector<VisualMeshRenderItem> wait_meshes;
        DebugPrimitivesData wait_prims;
        SceneView3DPanel::CollectPlanningAndExecutionOverlays(h.editor, &wait_meshes, &wait_prims);
        EXPECT_TRUE(wait_meshes.empty());
        EXPECT_TRUE(wait_prims.Empty());

        // Release retirement gate: AdvancePlayPhysics completes re-certification and starts MuJoCo!
        {
            std::lock_guard<std::mutex> lock(gate->mutex);
            gate->hold_retire = false;
            gate->cv.notify_all();
        }
        const auto start_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while ((exec->IsRestartPending() || exec->IsInitializing()) &&
               std::chrono::steady_clock::now() < start_deadline) {
            h.editor->AdvancePlayPhysics(0.0);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_FALSE(exec->IsRestartPending());
        ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing) << exec->GetLastError();
        EXPECT_EQ(h.simulation.GetBackendType(), PhysicsBackendType::MuJoCoCpu);
        for (int f = 0; f < 8; ++f) {
            h.editor->AdvancePlayPhysics(0.016);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_GT(exec->GetStats().executed_steps, 0u);
        ASSERT_TRUE(exec->Stop());
        WaitForWorkerRetire(h.simulation);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
        EXPECT_FALSE(h.editor->IsPlayActiveOrResetPending());

        // Sub-case A2: Stop cancellation during retirement wait (via both exec->Stop() and editor->StopScene()).
        for (int cancel_mode = 0; cancel_mode < 2; ++cancel_mode) {
            SCOPED_TRACE(cancel_mode == 0 ? "cancel_via_exec_stop" : "cancel_via_editor_stop");
            trigger_gated_retirement(/*expected_retire_entry=*/2 + cancel_mode);
            ASSERT_TRUE(exec->IsRestartPending());
            ASSERT_TRUE(h.editor->IsPlayActiveOrResetPending());

            if (cancel_mode == 0) {
                ASSERT_TRUE(exec->Stop());
            } else {
                ASSERT_TRUE(h.editor->StopScene());
            }
            EXPECT_FALSE(exec->IsRestartPending());
            EXPECT_FALSE(exec->IsActive());
            EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
            EXPECT_FALSE(h.editor->IsPlayActiveOrResetPending());
            EXPECT_FALSE(h.editor->GetEngineContext()->IsScenePlayActive());

            // Release gate and pump: cancelled restart MUST NOT resurrect.
            {
                std::lock_guard<std::mutex> lock(gate->mutex);
                gate->hold_retire = false;
                gate->cv.notify_all();
            }
            WaitForWorkerRetire(h.simulation);
            for (int i = 0; i < 8; ++i) {
                EXPECT_EQ(h.editor->AdvancePlayPhysics(0.016), 0);
            }
            EXPECT_FALSE(exec->IsRestartPending());
            EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
            EXPECT_FALSE(h.simulation.HasWorld());
        }

        // Verify edit lock is cleanly released after cancellation.
        EXPECT_TRUE(h.editor->GetEngineContext()->ExecuteSceneCommand(
                std::make_unique<RenameNodeCommand>(tag_node_id, "UnlockedAfterCancel")));
        EXPECT_EQ(tag_node->GetName(), "UnlockedAfterCancel");
        EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);

        Object::Delete(mp_panel);
        Object::Delete(phys_panel);
    }

    // Part B: Real Panda 7-DOF asynchronous Restart across Initializing, Executing, and HoldingGoal.
    const std::filesystem::path panda_dir =
            std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "panda_trajopt";
    if (!std::filesystem::exists(panda_dir / "world.jscn")) {
        GTEST_SKIP() << "Panda example scene missing";
    }
    {
        HeadlessEditorHarness h(/*async_stepping=*/true);
        ASSERT_TRUE(h.LoadProjectScene(panda_dir, "res://world.jscn"));

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
        ASSERT_NE(planning, nullptr);
        ASSERT_NE(exec, nullptr);

        h.editor->UpdatePlanningSessions(0.0);
        ASSERT_TRUE(planning->GetBridge().IsReady());

        Eigen::VectorXd q_start(7);
        q_start << 0.0, -0.5, 0.0, -1.8, 0.0, 1.5, 0.785;
        Eigen::VectorXd q_goal(7);
        q_goal << 0.55, -0.35, -0.20, -1.65, 0.15, 1.70, 0.45;

        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 5;
        plan_cfg.use_default_jerk_limit = true;
        plan_cfg.default_jerk_limit = 80.0;
        plan_cfg.waypoints = 14;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
                << planning->GetDiagnostics().status_message;

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.compensate_bias = true;
        exec_cfg.abort_on_unexpected_contact = true;
        exec->SetConfig(exec_cfg);

        auto pump_until_executing = [&]() {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while ((exec->IsRestartPending() || exec->IsInitializing()) &&
                   std::chrono::steady_clock::now() < deadline) {
                h.editor->AdvancePlayPhysics(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing)
                    << "status=" << exec->GetStatusMessage() << " err=" << exec->GetLastError();
            ASSERT_FALSE(exec->IsRestartPending());
        };

        auto pump_to_holding_goal = [&]() {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (exec->GetState() == TrajectoryExecutionState::Executing &&
                   std::chrono::steady_clock::now() < deadline) {
                h.editor->AdvancePlayPhysics(0.016);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::HoldingGoal)
                    << "status=" << exec->GetStatusMessage() << " err=" << exec->GetLastError();
        };

        // 1. Restart immediately during async Initializing (reproduces exact Panda async probe).
        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
        ASSERT_TRUE(exec->Restart(h.editor, planning)) << exec->GetLastError();
        EXPECT_TRUE(exec->IsActive());
        EXPECT_TRUE(exec->GetLastError().empty());
        pump_until_executing();
        const std::uint64_t epoch_after_init_restart = exec->GetDiagnostics().bound_session_epoch;
        EXPECT_GT(epoch_after_init_restart, 0u);

        // 2. Restart mid-trajectory during async Executing.
        const auto exec_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (exec->GetStats().executed_steps < 20u &&
               std::chrono::steady_clock::now() < exec_deadline) {
            h.editor->AdvancePlayPhysics(0.016);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_GE(exec->GetStats().executed_steps, 20u);
        ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);
        ASSERT_TRUE(exec->Restart(h.editor, planning)) << exec->GetLastError();
        EXPECT_TRUE(exec->IsActive());
        EXPECT_TRUE(exec->GetLastError().empty());
        pump_until_executing();
        const std::uint64_t epoch_after_exec_restart = exec->GetDiagnostics().bound_session_epoch;
        EXPECT_NE(epoch_after_exec_restart, epoch_after_init_restart);
        EXPECT_EQ(exec->GetStats().executed_steps, 0u);

        // 3. Advance to HoldingGoal, then Restart during async HoldingGoal.
        pump_to_holding_goal();
        ASSERT_TRUE(exec->GetStats().goal_reached);
        ASSERT_TRUE(exec->Restart(h.editor, planning)) << exec->GetLastError();
        EXPECT_TRUE(exec->IsActive());
        EXPECT_TRUE(exec->GetLastError().empty());
        pump_until_executing();
        const std::uint64_t epoch_after_hold_restart = exec->GetDiagnostics().bound_session_epoch;
        EXPECT_NE(epoch_after_hold_restart, epoch_after_exec_restart);
        EXPECT_FALSE(exec->GetStats().goal_reached);

        // Confirm the restarted run completes cleanly to HoldingGoal again.
        pump_to_holding_goal();
        EXPECT_TRUE(exec->GetStats().goal_reached);
        EXPECT_LT(exec->GetStats().peak_ee_error_m, 0.03);

        ASSERT_TRUE(exec->Stop());
        WaitForWorkerRetire(h.simulation);
        EXPECT_EQ(exec->GetState(), TrajectoryExecutionState::Idle);
        EXPECT_FALSE(h.editor->IsSceneDirty());
        EXPECT_NEAR(h.simulation.GetFixedTimeStep(), 1.0 / 60.0, 1e-9);
    }
}

TEST(TestTrajectoryExecutionSession, TelemetryCapturesSingleStepEventsAndRendersMarkersUnderLongRingBuffer) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto init_imgui_fonts = []() {
        auto& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(1024.0f, 768.0f);
        unsigned char* pixels = nullptr;
        int width = 0;
        int height = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    };

    // Part A: Single-physics-step saturation & brief unexpected contact (abort_on_unexpected_contact=false)
    // captured immediately inside a wide 50 ms telemetry_sample_interval_s window.
    {
        HeadlessEditorHarness h(/*async_stepping=*/false);
        init_imgui_fonts();
        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("SingleStepEventArm", JointDriveMode::Passive, /*effort_limit=*/18.0);
        edited_root->AddChild(arm);

        auto* blocker = Object::New<Node3D>();
        blocker->SetName("Bench");
        blocker->SetPosition({0.55, 0.0, -0.055});
        auto* bcol = Object::New<CollisionShape3D>();
        bcol->SetName("BenchShape");
        auto bbox = MakeRef<BoxShape3D>();
        bbox->SetSize({0.50, 0.60, 0.06});
        bcol->SetShape(bbox);
        blocker->AddChild(bcol);
        edited_root->AddChild(blocker);
        h.editor->ClearSceneDirty();

        auto* panel = Object::New<MotionPlanningPanel>();
        auto draw_panel = [&](float win_w) {
            ImGui::NewFrame();
            ImGui::SetNextWindowSize(ImVec2(win_w, 700.0f), ImGuiCond_Always);
            ImGui::Begin("SingleStepTelemetryTest");
            panel->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();

        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 3;
        plan_cfg.waypoints = 10;
        Eigen::VectorXd q_start(2);
        q_start << 0.0, 0.0;
        Eigen::VectorXd q_goal(2);
        q_goal << -0.25, 0.0;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
                << planning->GetDiagnostics().status_message;

        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.gain_preset = TrajectoryGainPreset::Soft;
        exec_cfg.compensate_bias = true;
        exec_cfg.abort_on_unexpected_contact = false;  // Brief contact must be recorded, not abort.
        exec_cfg.unexpected_contact_force_threshold_n = 1.0;
        exec_cfg.max_joint_error_abort_rad = 0.0;
        exec_cfg.telemetry_sample_interval_s = 0.05;   // 25 physics ticks per periodic sample!
        exec_cfg.max_telemetry_samples = 2000;
        exec->SetConfig(exec_cfg);

        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();

        // Advance past peak startup error so subsequent ticks are clean and off the 50 ms periodic grid.
        for (int s = 0; s < 10; ++s) {
            ASSERT_EQ(h.editor->AdvancePlayPhysics(0.002), 1);
        }
        ASSERT_EQ(exec->GetStats().effort_saturation_steps, 0u);
        ASSERT_EQ(exec->GetStats().unexpected_contact_steps, 0u);

        // Apply downward wrench on link2 and step one 2 ms physics tick at a time.
        SimulationScene* rt_scene = h.simulation.GetRuntimeScene();
        ASSERT_NE(rt_scene, nullptr);
        ASSERT_TRUE(rt_scene->SetLinkExternalForce(
                "SingleStepEventArm", "link2", {0.55, 0.0, 0.05}, {0.0, 0.0, -350.0}));

        bool saw_immediate_sat = false;
        bool saw_immediate_contact = false;
        for (int s = 0; s < 150 && !(saw_immediate_sat && saw_immediate_contact); ++s) {
            const std::uint64_t prev_sat = exec->GetStats().effort_saturation_steps;
            const std::uint64_t prev_contact = exec->GetStats().unexpected_contact_steps;
            ASSERT_EQ(h.editor->AdvancePlayPhysics(0.002), 1);
            ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::Executing);

            if (!saw_immediate_sat && exec->GetStats().effort_saturation_steps > prev_sat) {
                ASSERT_FALSE(exec->GetTelemetrySamples().empty());
                EXPECT_TRUE(exec->GetTelemetrySamples().back().any_effort_saturated);
                EXPECT_NEAR(exec->GetTelemetrySamples().back().time_s,
                            exec->GetStats().current_time_s,
                            1e-9);
                saw_immediate_sat = true;
            }
            if (!saw_immediate_contact && exec->GetStats().unexpected_contact_steps > prev_contact) {
                ASSERT_FALSE(exec->GetTelemetrySamples().empty());
                EXPECT_TRUE(exec->GetTelemetrySamples().back().unexpected_contact);
                EXPECT_NEAR(exec->GetTelemetrySamples().back().time_s,
                            exec->GetStats().current_time_s,
                            1e-9);
                saw_immediate_contact = true;
                // Immediately remove external disturbance so the contact episode is strictly brief.
                ASSERT_TRUE(rt_scene->SetLinkExternalForce(
                        "SingleStepEventArm", "link2", {0.55, 0.0, 0.05}, {0.0, 0.0, 0.0}));
            }
        }
        EXPECT_TRUE(saw_immediate_sat);
        EXPECT_TRUE(saw_immediate_contact);

        panel->SetExecutionTelemetryChannel(3);
        panel->SetExecutionTelemetryJointIndex(0);
        draw_panel(420.0f);
        EXPECT_TRUE(panel->GetExecutionUiState().showing_telemetry_plot);
        EXPECT_GE(panel->GetExecutionUiState().telemetry_saturation_sample_count, 1u);
        EXPECT_GE(panel->GetExecutionUiState().telemetry_contact_sample_count, 1u);
        EXPECT_GE(panel->GetExecutionUiState().telemetry_drawn_saturation_markers, 1u);
        EXPECT_GE(panel->GetExecutionUiState().telemetry_drawn_contact_markers, 1u);

        ASSERT_TRUE(exec->Stop());
        Object::Delete(panel);
    }

    // Part B: Long ring-buffer run (S == max_telemetry_samples, plot_stride > 1) where single-burst
    // saturation & contact events sit at non-stride-aligned indices and MUST still be drawn on all plots.
    {
        HeadlessEditorHarness h(/*async_stepping=*/false);
        init_imgui_fonts();
        Node3D* edited_root = h.editor->GetEditedSceneRoot();
        Robot3D* arm = BuildTwoDofArm("RingBufEventArm", JointDriveMode::Passive, /*effort_limit=*/55.0);
        edited_root->AddChild(arm);

        auto* blocker = Object::New<Node3D>();
        blocker->SetName("Bench");
        blocker->SetPosition({0.55, 0.0, -0.055});
        auto* bcol = Object::New<CollisionShape3D>();
        bcol->SetName("BenchShape");
        auto bbox = MakeRef<BoxShape3D>();
        bbox->SetSize({0.50, 0.60, 0.06});
        bcol->SetShape(bbox);
        blocker->AddChild(bcol);
        edited_root->AddChild(blocker);
        h.editor->ClearSceneDirty();

        auto* panel = Object::New<MotionPlanningPanel>();
        auto draw_panel = [&](float win_w) {
            ImGui::NewFrame();
            ImGui::SetNextWindowSize(ImVec2(win_w, 700.0f), ImGuiCond_Always);
            ImGui::Begin("RingBufTelemetryTest");
            panel->OnImGuiContent();
            ImGui::End();
            ImGui::EndFrame();
        };

        MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
        TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();

        MotionPlanningConfig plan_cfg = planning->GetConfig();
        plan_cfg.retimer = MotionPlanningSession::IsToppraAvailable()
                                   ? MotionPlanningRetimer::Toppra
                                   : MotionPlanningRetimer::Builtin;
        plan_cfg.spline_order = 3;
        plan_cfg.waypoints = 8;
        Eigen::VectorXd q_start(2);
        q_start << 0.0, 0.0;
        Eigen::VectorXd q_goal(2);
        q_goal << -0.20, 0.0;
        ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg))
                << planning->GetDiagnostics().status_message;

        constexpr std::size_t kRingCap = 2000;
        TrajectoryExecutionConfig exec_cfg;
        exec_cfg.fixed_time_step = 0.002;
        exec_cfg.reset_robot_to_start = true;
        exec_cfg.gain_preset = TrajectoryGainPreset::Stiff;
        exec_cfg.compensate_bias = true;
        exec_cfg.abort_on_unexpected_contact = false;
        exec_cfg.unexpected_contact_force_threshold_n = 1.0;
        exec_cfg.max_joint_error_abort_rad = 0.0;
        exec_cfg.telemetry_sample_interval_s = 0.01;  // Default 10 ms (5 physics steps/sample)
        exec_cfg.max_telemetry_samples = kRingCap;
        exec->SetConfig(exec_cfg);

        ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();

        // Advance well past kRingCap * 5 steps so the 2000-sample 10 ms ring buffer wraps in HoldingGoal.
        for (int f = 0; f < 1300; ++f) {
            ASSERT_EQ(h.editor->AdvancePlayPhysics(0.016), 8);
        }
        ASSERT_EQ(exec->GetState(), TrajectoryExecutionState::HoldingGoal);
        ASSERT_EQ(exec->GetTelemetrySamples().size(), kRingCap);
        ASSERT_EQ(exec->GetStats().effort_saturation_steps, 0u);
        ASSERT_EQ(exec->GetStats().unexpected_contact_steps, 0u);

        // Inject a controlled downward tap until both saturation and a brief contact occur,
        // then immediately clear external forces so the stiff controller rebounds cleanly in ~1-2 samples.
        SimulationScene* rt_scene = h.simulation.GetRuntimeScene();
        ASSERT_NE(rt_scene, nullptr);
        ASSERT_TRUE(rt_scene->SetLinkExternalForce(
                "RingBufEventArm", "link2", {0.55, 0.0, 0.05}, {0.0, 0.0, -220.0}));
        bool got_sat = false;
        bool got_contact = false;
        for (int s = 0; s < 300 && !(got_sat && got_contact); ++s) {
            ASSERT_EQ(h.editor->AdvancePlayPhysics(0.002), 1);
            got_sat = got_sat || (exec->GetStats().effort_saturation_steps > 0u);
            got_contact = got_contact || (exec->GetStats().unexpected_contact_steps > 0u);
        }
        ASSERT_TRUE(got_sat);
        ASSERT_TRUE(got_contact);
        rt_scene->ClearExternalForces();

        // Advance clean recovery steps so the event burst shifts inside the full ring buffer and
        // the arm settles back cleanly without further events.
        for (int s = 0; s < 350; ++s) {
            ASSERT_EQ(h.editor->AdvancePlayPhysics(0.002), 1);
        }
        ASSERT_EQ(exec->GetTelemetrySamples().size(), kRingCap);

        // Draw on a narrow 160 px panel so plot_stride = 1200 / ~140 >= 8.
        panel->SetExecutionTelemetryChannel(3);
        panel->SetExecutionTelemetryJointIndex(0);
        draw_panel(160.0f);
        const std::size_t stride = panel->GetExecutionUiState().telemetry_plot_stride;
        ASSERT_GE(stride, 6u);

        // Shift ring buffer by 0..(stride-1) clean periodic samples (5 ticks each) so that EVERY
        // contact sample in the brief burst lands strictly off-stride (on_stride_contact == 0),
        // proving the old `i += stride` marker loop would draw 0 markers while full-scan draws >= 1.
        auto count_event_alignment = [&](std::size_t* out_sat_off,
                                         std::size_t* out_contact_on,
                                         std::size_t* out_contact_off) {
            const auto& samps = exec->GetTelemetrySamples();
            *out_sat_off = 0;
            *out_contact_on = 0;
            *out_contact_off = 0;
            for (std::size_t i = 0; i < samps.size(); ++i) {
                const bool on_stride = (i % stride) == 0;
                if (samps[i].any_effort_saturated && !on_stride) {
                    ++(*out_sat_off);
                }
                if (samps[i].unexpected_contact) {
                    if (on_stride) {
                        ++(*out_contact_on);
                    } else {
                        ++(*out_contact_off);
                    }
                }
            }
        };
        std::size_t sat_off = 0;
        std::size_t contact_on = 0;
        std::size_t contact_off = 0;
        count_event_alignment(&sat_off, &contact_on, &contact_off);
        for (std::size_t shift = 0; shift < stride && !(contact_on == 0u && contact_off > 0u && sat_off > 0u); ++shift) {
            const double prev_back_t = exec->GetTelemetrySamples().back().time_s;
            for (int t = 0; t < 10 && exec->GetTelemetrySamples().back().time_s == prev_back_t; ++t) {
                ASSERT_EQ(h.editor->AdvancePlayPhysics(0.002), 1);
            }
            count_event_alignment(&sat_off, &contact_on, &contact_off);
        }
        EXPECT_GT(sat_off, 0u);
        EXPECT_EQ(contact_on, 0u);
        EXPECT_GT(contact_off, 0u);

        // Verify Effort channel renders both saturation & contact markers even with stride >= 6
        // and ZERO on-stride contact samples!
        panel->SetExecutionTelemetryChannel(3);
        draw_panel(160.0f);
        EXPECT_EQ(panel->GetExecutionUiState().telemetry_sample_count, kRingCap);
        EXPECT_GE(panel->GetExecutionUiState().telemetry_plot_stride, 6u);
        EXPECT_GE(panel->GetExecutionUiState().telemetry_saturation_sample_count, 1u);
        EXPECT_GE(panel->GetExecutionUiState().telemetry_contact_sample_count, 1u);
        EXPECT_GE(panel->GetExecutionUiState().telemetry_drawn_saturation_markers, 1u);
        EXPECT_GE(panel->GetExecutionUiState().telemetry_drawn_contact_markers, 1u);

        // Verify unexpected contact markers also render across Joint Err, EE Err, and Joint Track channels.
        for (int ch = 0; ch < 3; ++ch) {
            panel->SetExecutionTelemetryChannel(ch);
            draw_panel(160.0f);
            EXPECT_EQ(panel->GetExecutionUiState().telemetry_sample_count, kRingCap);
            EXPECT_GE(panel->GetExecutionUiState().telemetry_plot_stride, 6u);
            EXPECT_GE(panel->GetExecutionUiState().telemetry_drawn_contact_markers, 1u);
        }

        ASSERT_TRUE(exec->Stop());
        Object::Delete(panel);
    }
}

TEST(TrajectoryExecutionSession, RejectsUnknownPerJointGainsAfterMountRename) {
    HeadlessEditorHarness h(/*async_stepping=*/false);
    Node3D* edited_root = h.editor->GetEditedSceneRoot();
    Robot3D* arm = BuildTwoDofArm("MountedGainCheckArm", JointDriveMode::Position, /*effort_limit=*/80.0);
    edited_root->AddChild(arm);

    auto* tip_link = Object::PointerCastTo<Link3D>(arm->GetNodeOrNull(NodePath("base_link/joint1/link1/joint2/link2")));
    ASSERT_NE(tip_link, nullptr);
    auto* mount = Object::New<Joint3D>();
    mount->SetName("tool_mount");
    mount->SetJointType(JointType::Fixed);
    tip_link->AddChild(mount);

    auto* tool = Object::New<Robot3D>();
    tool->SetName("mini_tool");
    auto* palm = Object::New<Link3D>();
    palm->SetName("palm");
    palm->SetHasInertial(true);
    palm->SetMass(RealType(0.2));
    palm->SetInertiaDiagonal({0.001, 0.001, 0.001});
    tool->AddChild(palm);
    auto* jaw_j = Object::New<Joint3D>();
    jaw_j->SetName("jaw");
    jaw_j->SetJointType(JointType::Prismatic);
    jaw_j->SetParentLink("palm");
    jaw_j->SetChildLink("jaw_link");
    jaw_j->SetAxis({1.0, 0.0, 0.0});
    jaw_j->SetLowerLimit(RealType(-0.05));
    jaw_j->SetUpperLimit(RealType(0.05));
    jaw_j->SetEffortLimit(RealType(40.0));
    jaw_j->SetDriveMode(JointDriveMode::Position);
    jaw_j->SetDriveStiffness(RealType(300.0));
    jaw_j->SetDriveDamping(RealType(15.0));
    palm->AddChild(jaw_j);
    auto* jaw_link = Object::New<Link3D>();
    jaw_link->SetName("jaw_link");
    jaw_link->SetHasInertial(true);
    jaw_link->SetMass(RealType(0.05));
    jaw_link->SetInertiaDiagonal({0.0002, 0.0002, 0.0002});
    jaw_j->AddChild(jaw_link);
    mount->AddChild(tool);
    // Rename mount joint so old scoped name `tool_mount/jaw` becomes stale.
    RenameNodeCommand rename_cmd(mount->GetInstanceId(), "tool_mount_v2");
    ASSERT_TRUE(rename_cmd.Do());
    h.editor->ClearSceneDirty();

    MotionPlanningSession* planning = h.editor->GetMotionPlanningSession();
    planning->GetBridge().InvalidateSyncCache();
    TrajectoryExecutionSession* exec = h.editor->GetTrajectoryExecutionSession();
    MotionPlanningConfig plan_cfg = planning->GetConfig();
    plan_cfg.retimer = MotionPlanningRetimer::Builtin;
    plan_cfg.spline_order = 3;
    plan_cfg.waypoints = 8;
    Eigen::VectorXd q_start(3);
    q_start << 0.0, 0.0, 0.0;
    Eigen::VectorXd q_goal(3);
    q_goal << 0.25, -0.2, 0.02;
    ASSERT_TRUE(PlanSynchronously(h.editor, planning, q_start, q_goal, plan_cfg));

    // Stale `tool_mount/jaw` in per_joint_gains must fail explicitly rather than silently falling back.
    TrajectoryExecutionConfig exec_cfg = exec->GetConfig();
    exec_cfg.per_joint_gains["tool_mount/jaw"] = JointControllerGains{350.0, 18.0, 0.0, 0.0};
    exec->SetConfig(exec_cfg);
    EXPECT_FALSE(exec->Start(h.editor, planning));
    EXPECT_NE(exec->GetLastError().find("tool_mount/jaw"), std::string::npos) << exec->GetLastError();

    // Updating the key to the renamed scope `tool_mount_v2/jaw` starts cleanly!
    exec_cfg.per_joint_gains.clear();
    exec_cfg.per_joint_gains["tool_mount_v2/jaw"] = JointControllerGains{350.0, 18.0, 0.0, 0.0};
    exec->SetConfig(exec_cfg);
    ASSERT_TRUE(exec->Start(h.editor, planning)) << exec->GetLastError();
    ASSERT_TRUE(exec->Stop());
}

#endif // defined(GOBOT_HAS_PLANNING)

} // namespace gobot
