#include <gtest/gtest.h>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/types.hpp"
#include "gobot/editor/drag_transaction_controller.hpp"
#include "gobot/editor/ik_ghost_session.hpp"
#include "gobot/editor/motion_planning_session.hpp"
#include "gobot/editor/planning_scene_bridge.hpp"
#if defined(GOBOT_HAS_PLANNING)
#include "planning_qp.hpp"
#include "planning_shapes.hpp"
#endif
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/sphere_shape_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/scene/terrain_3d.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <sstream>
#include <string>

namespace gobot {
namespace {

std::size_t CountNodesRecursive(const Node* node) {
    if (node == nullptr) return 0;
    std::size_t count = 1;
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        count += CountNodesRecursive(node->GetChild(static_cast<int>(i)));
    }
    return count;
}

Robot3D* FindFirstRobot(Node* node) {
    if (node == nullptr) return nullptr;
    if (auto* robot = Object::PointerCastTo<Robot3D>(node)) return robot;
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* r = FindFirstRobot(node->GetChild(static_cast<int>(i)))) return r;
    }
    return nullptr;
}

Link3D* FindFirstLink(Node* node) {
    if (node == nullptr) return nullptr;
    if (auto* link = Object::PointerCastTo<Link3D>(node)) return link;
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* l = FindFirstLink(node->GetChild(static_cast<int>(i)))) return l;
    }
    return nullptr;
}

void EnsureSceneInitialized() {
    static const bool initialized = [] {
        SceneInitializer::Init();
        return true;
    }();
    (void)initialized;
}

Node* LoadPandaWorld(ProjectSettings* settings) {
    EnsureSceneInitialized();
    const std::filesystem::path proj_dir = std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "panda_trajopt";
    if (!std::filesystem::exists(proj_dir / "world.jscn")) {
        return nullptr;
    }
    if (!settings->SetProjectPath(proj_dir.string())) {
        return nullptr;
    }
    ProjectSettings::Scope scope(settings);
    Ref<Resource> res = ResourceLoader::Load("res://world.jscn", "PackedScene",
                                             ResourceFormatLoader::CacheMode::Ignore);
    Ref<PackedScene> packed = dynamic_pointer_cast<PackedScene>(res);
    if (!packed.IsValid()) {
        return nullptr;
    }
    return packed->Instantiate();
}

Eigen::VectorXd MakeSafePandaStart(const PlanningSceneBridge& bridge) {
    Eigen::VectorXd q = bridge.GetCurrentJointPositions();
    const double ready_vals[] = {0.0, -0.5, 0.0, -1.8, 0.0, 1.5, 0.785};
    for (int i = 0; i < 7 && i < q.size(); ++i) {
        q(i) = ready_vals[i];
    }
    return q;
}

} // namespace

TEST(MotionPlanningSession, ReportsAvailabilityMatchingBuildConfig) {
#if defined(GOBOT_HAS_PLANNING)
    EXPECT_TRUE(MotionPlanningSession::IsAvailable());
#else
    EXPECT_FALSE(MotionPlanningSession::IsAvailable());
    MotionPlanningSession session;
    EXPECT_FALSE(session.StartPlan());
    EXPECT_EQ(session.GetStatus(), MotionPlanningStatus::Unavailable);
#endif
}

#if defined(GOBOT_HAS_PLANNING)

TEST(MotionPlanningSession, SharedBridgeCoalescesSyncAndPlanStaleRePlanLifecycle) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    // Add a movable obstacle box far from the arm initially.
    auto* obstacle = Object::New<Node3D>();
    obstacle->SetName("MovableObstacle");
    obstacle->SetPosition({1.2, 0.0, 0.5});
    auto* col = Object::New<CollisionShape3D>();
    col->SetName("ObstacleShape");
    auto box = MakeRef<BoxShape3D>();
    box->SetSize({0.14, 0.14, 0.14});
    col->SetShape(box);
    obstacle->AddChild(col);
    root->AddChild(obstacle);

    const std::size_t initial_node_count = CountNodesRecursive(root);

    PlanningSceneBridge shared_bridge;
    InteractiveIKGhostSession ghost(&shared_bridge);
    MotionPlanningSession planner(&shared_bridge);
    ghost.SetEnabled(true);

    // Multiple mutations in one frame before Update() must coalesce into a single SyncFromScene().
    SceneCommandStack cmd_stack;
    const Affine3 tf0 = obstacle->GetTransform();
    Affine3 tf1 = tf0;
    tf1.translation() = Vector3(1.22, 0.0, 0.5);
    Affine3 tf2 = tf0;
    tf2.translation() = Vector3(1.25, 0.0, 0.5);
    ASSERT_TRUE(cmd_stack.Execute(std::make_unique<SetNode3DTransformCommand>(obstacle->GetInstanceId(), tf1, false)));
    ASSERT_TRUE(cmd_stack.Execute(std::make_unique<SetNode3DTransformCommand>(obstacle->GetInstanceId(), tf2, false)));

    const std::uint64_t sync_before = shared_bridge.GetSyncCount();
    const std::uint64_t ver1 = cmd_stack.GetVersion();
    planner.Update(root, panda, /*scene_epoch=*/1, ver1, /*is_play_mode=*/false, 0.0);
    ghost.Update(root, panda, /*scene_epoch=*/1, ver1, /*is_play_mode=*/false);
    EXPECT_EQ(shared_bridge.GetSyncCount(), sync_before + 1)
        << "Shared bridge should coalesce multiple Do() calls and multiple consumers into one sync per frame";

    // Configure a collision-free start/goal pair on Panda.
    const Eigen::VectorXd start_q = MakeSafePandaStart(shared_bridge);
    ASSERT_GE(start_q.size(), 7);
    Eigen::VectorXd goal_q = start_q;
    goal_q(0) += 0.35;
    planner.SetStartJointPositions(start_q);
    planner.SetGoalJointPositions(goal_q);

    MotionPlanningConfig cfg = planner.GetConfig();
    cfg.strict_ccd = true;
    cfg.waypoints = 12;
    cfg.timeout_s = 10.0;
    planner.SetConfig(cfg);

    ASSERT_TRUE(planner.StartPlan());
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Planning);
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::seconds(10)));
    planner.Update(root, panda, 1, ver1, false, 0.0);

    const MotionPlanningDiagnostics ready_diag = planner.GetDiagnostics();
    EXPECT_EQ(ready_diag.status, MotionPlanningStatus::Ready) << ready_diag.status_message;
    EXPECT_EQ(ready_diag.strict_ccd_status, StrictCCDStatus::Passed);
    EXPECT_TRUE(planner.HasTrajectory());
    EXPECT_GT(ready_diag.trajectory_duration_s, 0.0);
    EXPECT_FALSE(planner.GetDebugOverlayData().ee_path_points.empty());
    EXPECT_FALSE(planner.GetDebugOverlayData().is_stale);
    EXPECT_TRUE(ready_diag.has_sampled_clearance);
    EXPECT_FALSE(ready_diag.sampled_shape_pair.empty());

    // Read-only preview emits overlay meshes without mutating SceneTree.
    ASSERT_TRUE(planner.StartPreview());
    EXPECT_FALSE(planner.GetPreviewOverlayMeshes().empty());
    planner.Update(root, panda, 1, ver1, false, 0.1);
    EXPECT_EQ(CountNodesRecursive(root), initial_node_count);

    // 1. Move obstacle -> existing trajectory becomes Stale automatically (keeps old EE path for orange display).
    Affine3 tf3 = tf2;
    tf3.translation() = Vector3(1.30, 0.15, 0.5);
    ASSERT_TRUE(cmd_stack.Execute(std::make_unique<SetNode3DTransformCommand>(obstacle->GetInstanceId(), tf3, false)));
    const std::uint64_t ver2 = cmd_stack.GetVersion();
    planner.Update(root, panda, 1, ver2, false, 0.0);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Stale);
    EXPECT_TRUE(planner.HasTrajectory());
    EXPECT_TRUE(planner.GetDebugOverlayData().is_stale);

    // 2. Re-Plan -> recovers to Ready on new snapshot.
    ASSERT_TRUE(planner.RePlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::seconds(10)));
    planner.Update(root, panda, 1, ver2, false, 0.0);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready);
    EXPECT_FALSE(planner.GetDebugOverlayData().is_stale);

    // A retained preview must change color even when a newer request owns the status banner.
    ASSERT_TRUE(planner.StartPlan());
    cfg.world_margin += 0.001;
    planner.SetConfig(cfg);
    EXPECT_TRUE(planner.GetDebugOverlayData().is_stale);
    planner.Stop();
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Cancelled);
    EXPECT_TRUE(planner.StartPreview());
    EXPECT_TRUE(planner.GetDebugOverlayData().is_stale);
    ASSERT_TRUE(planner.RePlan());
    ASSERT_TRUE(planner.WaitForIdle());
    planner.Update(root, panda, 1, ver2, false);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready);

    // 3. Mutate solver parameter (margin) even with unchanged world -> Ready becomes Stale immediately.
    cfg.margin += 0.002;
    planner.SetConfig(cfg);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Stale);
    EXPECT_TRUE(planner.GetDebugOverlayData().is_stale);

    Object::Delete(root);
}

TEST(MotionPlanningSession, SameRobotTopologyRebuildWithIdenticalNumericVersionInvalidatesOldPlan) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);
    Link3D* link = FindFirstLink(panda);
    ASSERT_NE(link, nullptr);

    PlanningSceneBridge shared_bridge;
    MotionPlanningSession planner(&shared_bridge);

    std::uint64_t change_ver = 1;
    planner.Update(root, panda, /*scene_epoch=*/1, change_ver, false, 0.0);
    ASSERT_TRUE(shared_bridge.IsReady());
    const std::uint64_t initial_world_ver = shared_bridge.GetWorldVersion();
    const std::uint64_t initial_world_gen = shared_bridge.GetWorldGeneration();

    const Eigen::VectorXd start_q = MakeSafePandaStart(shared_bridge);
    Eigen::VectorXd goal_q = start_q;
    goal_q(0) += 0.25;
    planner.SetStartJointPositions(start_q);
    planner.SetGoalJointPositions(goal_q);
    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::seconds(10)));
    planner.Update(root, panda, 1, change_ver, false, 0.0);
    ASSERT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready) << planner.GetDiagnostics().status_message;

    // Mutate an existing robot link CollisionShape3D transform on the SAME Robot3D (keeping shape count
    // identical!). PlanningSceneBridge rebuilds a brand-new PlanningWorld whose numeric world_version
    // matches initial_world_ver identically, while world_generation advances. Session MUST NOT remain Ready!
    CollisionShape3D* link_col = nullptr;
    for (std::size_t i = 0; i < link->GetChildCount(); ++i) {
        if (auto* cs = Object::PointerCastTo<CollisionShape3D>(link->GetChild(static_cast<int>(i)))) {
            link_col = cs;
            break;
        }
    }
    ASSERT_NE(link_col, nullptr);
    link_col->SetPosition(link_col->GetPosition() + Vector3(0.0, 0.0, 0.002));

    ++change_ver;
    planner.Update(root, panda, 1, change_ver, false, 0.0);
    EXPECT_GT(shared_bridge.GetWorldGeneration(), initial_world_gen);
    // Confirm the rebuilt PlanningWorld has the EXACT same numeric version as before,
    // proving world_generation / snapshot pointer identity is essential.
    EXPECT_EQ(shared_bridge.GetWorldVersion(), initial_world_ver);
    EXPECT_NE(planner.GetStatus(), MotionPlanningStatus::Ready);
    EXPECT_FALSE(planner.HasTrajectory());
    EXPECT_TRUE(planner.GetPreviewOverlayMeshes().empty());

    Object::Delete(root);
}

TEST(MotionPlanningSession, StopImmediatelyDisqualifiesLateSuccessAndAllowsImmediateSecondPlan) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    PlanningSceneBridge shared_bridge;
    MotionPlanningSession planner(&shared_bridge);

    const std::uint64_t change_ver = 1;
    planner.Update(root, panda, 1, change_ver, false, 0.0);
    const Eigen::VectorXd start_q = MakeSafePandaStart(shared_bridge);
    Eigen::VectorXd goal_q = start_q;
    goal_q(0) += 0.25;
    planner.SetStartJointPositions(start_q);
    planner.SetGoalJointPositions(goal_q);

    // Synchronization barrier holding Request #1 AFTER solve succeeds, before the UI polls its queued result.
    std::mutex hook_mu;
    std::condition_variable hook_cv;
    bool req1_reached_after = false;
    bool release_req1 = false;

    planner.SetTestWorkerHooks(
            {},
            [&](std::uint64_t seq, const std::atomic<bool>&) {
                if (seq == 1) {
                    std::unique_lock<std::mutex> lk(hook_mu);
                    req1_reached_after = true;
                    hook_cv.notify_all();
                    hook_cv.wait(lk, [&] { return release_req1; });
                }
            });

    // Launch Request #1 and wait until it has ALREADY produced an Ok plan inside worker.
    ASSERT_TRUE(planner.StartPlan());
    {
        std::unique_lock<std::mutex> lk(hook_mu);
        ASSERT_TRUE(hook_cv.wait_for(lk, std::chrono::seconds(10), [&] { return req1_reached_after; }));
    }

    // Click Stop on UI thread -> immediate Cancelled status + request #1 disqualified.
    planner.Stop();
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Cancelled);

    // Release Request #1 so the worker can finish the request.
    {
        std::lock_guard<std::mutex> lk(hook_mu);
        release_req1 = true;
    }
    hook_cv.notify_all();
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::seconds(10)));

    // Poll on UI thread -> late Ok result from Request #1 MUST NOT overwrite Cancelled back to Ready!
    planner.Update(root, panda, 1, change_ver, false, 0.0);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Cancelled);
    EXPECT_FALSE(planner.HasTrajectory());

    // Now test Stop() followed IMMEDIATELY by a 2nd Plan while the cancelled request #2 is still holding its Ok result.
    bool req2_reached_after = false;
    bool release_req2 = false;
    planner.SetTestWorkerHooks(
            {},
            [&](std::uint64_t seq, const std::atomic<bool>&) {
                if (seq == 2) {
                    std::unique_lock<std::mutex> lk(hook_mu);
                    req2_reached_after = true;
                    hook_cv.notify_all();
                    hook_cv.wait(lk, [&] { return release_req2; });
                }
            });

    ASSERT_TRUE(planner.StartPlan()); // seq == 2
    {
        std::unique_lock<std::mutex> lk(hook_mu);
        ASSERT_TRUE(hook_cv.wait_for(lk, std::chrono::seconds(10), [&] { return req2_reached_after; }));
    }

    planner.Stop();
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Cancelled);

    // Immediately launch Request #3 (seq == 3) while Request #2 is still blocked in worker.
    goal_q(0) += 0.10;
    planner.SetGoalJointPositions(goal_q);
    ASSERT_TRUE(planner.StartPlan()); // seq == 3
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Planning);

    // Release Request #2 -> its late Ok result lands before Request #3 finishes.
    {
        std::lock_guard<std::mutex> lk(hook_mu);
        release_req2 = true;
    }
    hook_cv.notify_all();
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::seconds(10)));
    planner.Update(root, panda, 1, change_ver, false, 0.0);

    const MotionPlanningDiagnostics diag = planner.GetDiagnostics();
    EXPECT_EQ(diag.status, MotionPlanningStatus::Ready) << diag.status_message;
    EXPECT_EQ(diag.last_completed_request_seq, 3u)
        << "Late Ok result from stopped Request #2 must not be accepted in place of Request #3";

    Object::Delete(root);
}

TEST(MotionPlanningSession, UseIKGhostRequiresExactSolvedSequenceAndMatchingSnapshot) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    PlanningSceneBridge shared_bridge;
    InteractiveIKGhostSession ghost(&shared_bridge);
    MotionPlanningSession planner(&shared_bridge);
    ghost.SetEnabled(true);

    const std::uint64_t change_ver = 1;
    MotionPlanningConfig pcfg = planner.GetConfig();
    pcfg.end_effector_link = "panda_hand";
    planner.SetConfig(pcfg);
    IKGhostPreviewConfig gcfg;
    gcfg.margin = 0.002;
    gcfg.world_margin = 0.010;
    gcfg.pos_tol = 2e-3;
    gcfg.rot_tol = 2e-2;
    ghost.SetPreviewConfig(gcfg);

    planner.Update(root, panda, 1, change_ver, false, 0.0);
    ghost.Update(root, panda, 1, change_ver, false);
    ASSERT_TRUE(ghost.WaitForIdle(std::chrono::seconds(5)));
    ghost.Update(root, panda, 1, change_ver, false);
    ASSERT_TRUE(ghost.SetEndEffectorLink("panda_hand"));
    ASSERT_TRUE(ghost.WaitForIdle(std::chrono::seconds(5)));
    ghost.Update(root, panda, 1, change_ver, false);

    // Submit a brand new reachable free-space pose without polling its completion yet -> displayed_seq < target_seq!
    Matrix3 down_rot = Matrix3::Identity();
    down_rot << -1.0, 0.0, 0.0,
                 0.0, 1.0, 0.0,
                 0.0, 0.0, -1.0;
    Affine3 new_pose = Affine3::Identity();
    new_pose.linear() = down_rot;
    new_pose.translation() = Vector3(0.42, -0.22, 0.56);
    ghost.SetTargetPose(new_pose);

    std::string reject_reason;
    EXPECT_FALSE(planner.CaptureGoalFromIKGhost(ghost, &reject_reason))
        << "Must reject Use IK Ghost while latest target_seq has not yet been displayed";
    EXPECT_FALSE(reject_reason.empty());

    // Wait for IK Ghost to finish & publish the exact target_seq -> now Use IK Ghost succeeds.
    ASSERT_TRUE(ghost.WaitForIdle(std::chrono::seconds(5)));
    ghost.Update(root, panda, 1, change_ver, false);
    ASSERT_EQ(ghost.GetDiagnostics().status, IKGhostStatus::Ok);
    ASSERT_EQ(ghost.GetDiagnostics().displayed_seq, ghost.GetDiagnostics().target_seq);

    EXPECT_TRUE(planner.CaptureGoalFromIKGhost(ghost, &reject_reason)) << reject_reason;
    EXPECT_TRUE(planner.HasGoalJointPositions());

    Object::Delete(root);
}

TEST(MotionPlanningSession, PublishesVerifiedPlanBeforeClearanceAndHonorsQueuedDeadline) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* robot = FindFirstRobot(root);
    PlanningSceneBridge bridge;
    MotionPlanningSession planner(&bridge);
    planner.Update(root, robot, 1, 1, false);
    auto q = MakeSafePandaStart(bridge);
    planner.SetStartJointPositions(q);
    q(0) += 0.2;
    planner.SetGoalJointPositions(q);

    std::promise<void> solved, resume;
    auto release = resume.get_future();
    planner.SetTestWorkerHooks({}, [&](std::uint64_t, const std::atomic<bool>&) {
        solved.set_value();
        release.wait();
    });
    ASSERT_TRUE(planner.StartPlan());
    const auto published = solved.get_future().wait_for(std::chrono::seconds(10));
    planner.Update(root, robot, 1, 1, false);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready);
    EXPECT_FALSE(planner.GetDiagnostics().has_sampled_clearance);
    resume.set_value();
    ASSERT_EQ(published, std::future_status::ready);
    ASSERT_TRUE(planner.WaitForIdle());
    planner.Update(root, robot, 1, 1, false);
    EXPECT_TRUE(planner.GetDiagnostics().has_sampled_clearance);

    auto cfg = planner.GetConfig();
    cfg.timeout_s = 0.1;
    cfg.strict_ccd = true;
    planner.SetConfig(cfg);
    planner.SetTestWorkerHooks([](std::uint64_t, const std::atomic<bool>&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
    }, {});
    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle());
    planner.Update(root, robot, 1, 1, false);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::TimedOut);
    EXPECT_EQ(planner.GetDiagnostics().strict_ccd_status, StrictCCDStatus::NotRun);
    EXPECT_TRUE(planner.GetDebugOverlayData().is_stale);
    Object::Delete(root);
}

TEST(MotionPlanningSession, RejectsEmptyGroupAndReleasesGoalOnSceneSwitch) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* robot = FindFirstRobot(root);
    PlanningSceneBridge bridge;
    MotionPlanningSession session(&bridge);
    session.Update(root, robot, 1, 1, false);
    const auto q = MakeSafePandaStart(bridge);
    session.SetStartJointPositions(q);
    Eigen::VectorXd goal = q;
    goal(0) += 0.35;
    session.SetGoalJointPositions(goal);
    auto cfg = session.GetConfig();
    cfg.use_all_joints = false;
    cfg.strict_ccd = true;
    session.SetConfig(cfg);
    EXPECT_FALSE(session.StartPlan());
    EXPECT_EQ(session.GetDiagnostics().strict_ccd_status, StrictCCDStatus::NotRun);
    cfg.selected_joint_names = {"missing_joint"};
    session.SetConfig(cfg);
    EXPECT_FALSE(session.RePlan());

    cfg.use_all_joints = true;
    session.SetConfig(cfg);
    goal(0) = 100.0;
    session.SetGoalJointPositions(goal);
    ASSERT_TRUE(session.StartPlan());
    ASSERT_TRUE(session.WaitForIdle());
    session.Update(root, robot, 1, 1, false);
    EXPECT_EQ(session.GetStatus(), MotionPlanningStatus::Failed);
    EXPECT_EQ(session.GetDiagnostics().strict_ccd_status, StrictCCDStatus::NotRun);

    session.Update(root, robot, 2, 1, false);
    EXPECT_FALSE(session.HasGoalJointPositions());
    EXPECT_FALSE(session.StartPlan());
    Object::Delete(root);
}

TEST(MotionPlanningSession, ColdGhostGoalSharedFiltersAndNativeSphereCover) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* robot = FindFirstRobot(root);
    PlanningSceneBridge bridge;
    InteractiveIKGhostSession ghost(&bridge);
    MotionPlanningSession planner(&bridge);
    planner.Update(root, robot, 1, 1, false);
    auto q = MakeSafePandaStart(bridge);
    q(0) += 0.35;
    planner.SetGoalJointPositions(q);
    Affine3 goal;
    ASSERT_TRUE(bridge.ComputeLinkWorldTransform(q, bridge.GetDefaultEndEffectorLinkId(), &goal));
    ASSERT_FALSE(ghost.IsEnabled());
    ASSERT_TRUE(planner.PushGoalToIKGhost(&ghost));
    ghost.Update(root, robot, 1, 1, false);
    EXPECT_TRUE(ghost.GetTargetPose().matrix().isApprox(goal.matrix()));

    const auto& names = bridge.GetBodyNames();
    ghost.SetExtraIgnoredPairs({{names.front(), names.back()}});
    const auto previous_count = bridge.GetSyncCount();
    for (int frame = 0; frame < 3; ++frame) {
        planner.Update(root, robot, 1, 1, false);
        ghost.Update(root, robot, 1, 1, false);
    }
    EXPECT_EQ(bridge.GetSyncCount(), previous_count + 1);
    const auto snap = bridge.CaptureSnapshot();
    const auto spheres = bridge.CollectLinkSpheres(q);
    ASSERT_GT(spheres.size(), 0u);
    ASSERT_EQ(spheres.size(), snap->link_spheres.size());
    for (size_t i = 0; i < spheres.size(); ++i) {
        const auto& source = snap->link_spheres[i];
        Affine3 transform;
        ASSERT_TRUE(bridge.ComputeLinkWorldTransform(q, source.body_id, &transform));
        EXPECT_EQ(spheres[i].body_id, source.body_id);
        EXPECT_FLOAT_EQ(spheres[i].radius, static_cast<float>(source.radius));
        EXPECT_TRUE(spheres[i].center.isApprox(transform * source.local_center.cast<RealType>(), 1e-5));
    }
    Object::Delete(root);
}

TEST(MotionPlanningSession, SyncErrorExitsReadyAndClearsOldTrajectory) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    PlanningSceneBridge shared_bridge;
    MotionPlanningSession planner(&shared_bridge);

    std::uint64_t change_ver = 1;
    planner.Update(root, panda, 1, change_ver, false, 0.0);
    const Eigen::VectorXd start_q = MakeSafePandaStart(shared_bridge);
    Eigen::VectorXd goal_q = start_q;
    goal_q(0) += 0.20;
    planner.SetStartJointPositions(start_q);
    planner.SetGoalJointPositions(goal_q);
    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::seconds(10)));
    planner.Update(root, panda, 1, change_ver, false, 0.0);
    ASSERT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready) << planner.GetDiagnostics().status_message;

    // Add a Terrain3D heightfield (unsupported by planning collision) to trigger a clean SyncFromScene error.
    auto* terrain = Object::New<Terrain3D>();
    terrain->SetName("UnsupportedHeightfield");
    TerrainHeightField hf;
    hf.rows = 2;
    hf.cols = 2;
    hf.heights = {0.0, 0.1, 0.2, 0.0};
    terrain->AddHeightField(hf);
    root->AddChild(terrain);

    ++change_ver;
    planner.Update(root, panda, 1, change_ver, false, 0.0);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::SyncError);
    EXPECT_FALSE(planner.HasTrajectory());
    EXPECT_FALSE(planner.GetDiagnostics().status_message.empty());

    Object::Delete(root);
}

TEST(MotionPlanningSession, DragTransactionUndoRedoAndEscWhileMouseHeldKeepsPlanningWorldSynced) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    auto* obstacle = Object::New<Node3D>();
    obstacle->SetName("DragBox");
    obstacle->SetPosition({0.90, 0.10, 0.45});
    auto* col = Object::New<CollisionShape3D>();
    col->SetName("DragBoxShape");
    auto box = MakeRef<BoxShape3D>();
    box->SetSize({0.14, 0.14, 0.14});
    col->SetShape(box);
    obstacle->AddChild(col);
    root->AddChild(obstacle);

    PlanningSceneBridge bridge;
    SceneCommandStack stack;
    EditorDragTransactionController drag_tx;

    auto find_obstacle_pos_in_world = [&]() -> Eigen::Vector3d {
        const auto snap = bridge.CaptureSnapshot();
        EXPECT_NE(snap, nullptr);
        for (const auto& ws : snap->shapes) {
            if (ws.body_id == -1 && ws.name.find("DragBox") != std::string::npos) {
                return ws.local_frame.col(3);
            }
        }
        return Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
    };

    ASSERT_TRUE(bridge.EnsureSynced(root, panda, 1, stack.GetVersion()));
    const Eigen::Vector3d orig_pos(0.90, 0.10, 0.45);
    EXPECT_TRUE(find_obstacle_pos_in_world().isApprox(orig_pos, 1e-5));

    // 1. Multi-frame drag -> Commit -> single Undo restores orig_pos, Redo restores final_pos.
    Affine3 tf_mid = obstacle->GetTransform();
    tf_mid.translation() = Vector3(1.05, 0.10, 0.45);
    Affine3 tf_end = obstacle->GetTransform();
    tf_end.translation() = Vector3(1.20, 0.25, 0.45);

    ASSERT_TRUE(drag_tx.ExecuteMutation(
            &stack, "Transform Node",
            std::make_unique<SetNode3DTransformCommand>(obstacle->GetInstanceId(), tf_mid, false)));
    ASSERT_TRUE(drag_tx.ExecuteMutation(
            &stack, "Transform Node",
            std::make_unique<SetNode3DTransformCommand>(obstacle->GetInstanceId(), tf_end, false)));
    ASSERT_TRUE(drag_tx.CommitAndReset(&stack));

    ASSERT_TRUE(bridge.EnsureSynced(root, panda, 1, stack.GetVersion()));
    EXPECT_TRUE(find_obstacle_pos_in_world().isApprox(Eigen::Vector3d(1.20, 0.25, 0.45), 1e-5));

    // Single Undo reverses the entire multi-frame drag transaction.
    ASSERT_TRUE(stack.Undo());
    EXPECT_TRUE(obstacle->GetPosition().isApprox(Vector3(0.90, 0.10, 0.45), 1e-5));
    ASSERT_TRUE(bridge.EnsureSynced(root, panda, 1, stack.GetVersion()));
    EXPECT_TRUE(find_obstacle_pos_in_world().isApprox(orig_pos, 1e-5));

    // Redo restores the committed final position.
    ASSERT_TRUE(stack.Redo());
    EXPECT_TRUE(obstacle->GetPosition().isApprox(Vector3(1.20, 0.25, 0.45), 1e-5));
    ASSERT_TRUE(bridge.EnsureSynced(root, panda, 1, stack.GetVersion()));
    EXPECT_TRUE(find_obstacle_pos_in_world().isApprox(Eigen::Vector3d(1.20, 0.25, 0.45), 1e-5));

    // 2. Start a second drag, press Esc mid-drag, then keep sending drag frames while mouse remains held!
    Affine3 tf_drag1 = obstacle->GetTransform();
    tf_drag1.translation() = Vector3(1.40, 0.40, 0.45);
    Affine3 tf_drag_after_esc = obstacle->GetTransform();
    tf_drag_after_esc.translation() = Vector3(1.60, 0.60, 0.45);

    ASSERT_TRUE(drag_tx.ExecuteMutation(
            &stack, "Transform Node",
            std::make_unique<SetNode3DTransformCommand>(obstacle->GetInstanceId(), tf_drag1, false)));
    ASSERT_TRUE(bridge.EnsureSynced(root, panda, 1, stack.GetVersion()));
    EXPECT_TRUE(find_obstacle_pos_in_world().isApprox(Eigen::Vector3d(1.40, 0.40, 0.45), 1e-5));

    // Press Esc -> transaction rolls back to (1.20, 0.25, 0.45) and latches gesture_cancelled_.
    ASSERT_TRUE(drag_tx.CancelOnEscape(&stack));
    EXPECT_TRUE(drag_tx.IsGestureCancelled());
    EXPECT_TRUE(obstacle->GetPosition().isApprox(Vector3(1.20, 0.25, 0.45), 1e-5));

    // Next frame: mouse is STILL held down and sends another drag delta -> MUST BE IGNORED!
    EXPECT_FALSE(drag_tx.ExecuteMutation(
            &stack, "Transform Node",
            std::make_unique<SetNode3DTransformCommand>(obstacle->GetInstanceId(), tf_drag_after_esc, false)));
    EXPECT_TRUE(obstacle->GetPosition().isApprox(Vector3(1.20, 0.25, 0.45), 1e-5));
    ASSERT_TRUE(bridge.EnsureSynced(root, panda, 1, stack.GetVersion()));
    EXPECT_TRUE(find_obstacle_pos_in_world().isApprox(Eigen::Vector3d(1.20, 0.25, 0.45), 1e-5));

    // Mouse finally releases -> latch clears cleanly, pose remains restored.
    ASSERT_TRUE(drag_tx.CommitAndReset(&stack));
    EXPECT_FALSE(drag_tx.IsGestureCancelled());
    EXPECT_TRUE(obstacle->GetPosition().isApprox(Vector3(1.20, 0.25, 0.45), 1e-5));

    Object::Delete(root);
}

TEST(MotionPlanningSession, PlanningAbiSingletonAndCrossDsoLifecycle) {
    const auto editor_runtime_abi = MotionPlanningSession::GetEditorRuntimePlanningAbiInfo();
    const auto test_exe_abi = planning::current_tu_planning_abi_info();
    const auto lib_abi = planning::gobot_planning_abi_info();
    EXPECT_EQ(editor_runtime_abi, lib_abi);
    EXPECT_EQ(test_exe_abi, lib_abi);

    const auto editor_esdf_layout = MotionPlanningSession::GetEditorRuntimeVoxelEsdfLayout();
    EXPECT_EQ(editor_esdf_layout.first, planning::gobot_planning_voxel_esdf_size());
    EXPECT_EQ(editor_esdf_layout.second, planning::gobot_planning_voxel_esdf_align());
    EXPECT_EQ(sizeof(planning::VoxelESDF), planning::gobot_planning_voxel_esdf_size());
    EXPECT_EQ(alignof(planning::VoxelESDF), planning::gobot_planning_voxel_esdf_align());

    const auto editor_snap_layout = MotionPlanningSession::GetEditorRuntimeWorldSnapshotLayout();
    EXPECT_EQ(editor_snap_layout.first, planning::gobot_planning_world_snapshot_size());
    EXPECT_EQ(editor_snap_layout.second, planning::gobot_planning_world_snapshot_align());
    EXPECT_EQ(sizeof(planning::WorldSnapshot), planning::gobot_planning_world_snapshot_size());
    EXPECT_EQ(alignof(planning::WorldSnapshot), planning::gobot_planning_world_snapshot_align());

    const auto editor_traj_layout = MotionPlanningSession::GetEditorRuntimeTrajectoryNativeLayout();
    EXPECT_EQ(editor_traj_layout.first, planning::gobot_planning_trajectory_native_size());
    EXPECT_EQ(editor_traj_layout.second, planning::gobot_planning_trajectory_native_align());
    EXPECT_EQ(sizeof(planning::TrajectoryNative), planning::gobot_planning_trajectory_native_size());
    EXPECT_EQ(alignof(planning::TrajectoryNative), planning::gobot_planning_trajectory_native_align());

    const auto editor_qp_layout = MotionPlanningSession::GetEditorRuntimeL1BoxQpResultLayout();
    EXPECT_EQ(editor_qp_layout.first, planning::gobot_planning_l1_box_qp_result_size());
    EXPECT_EQ(editor_qp_layout.second, planning::gobot_planning_l1_box_qp_result_align());
    EXPECT_EQ(sizeof(planning::L1BoxQPResult), planning::gobot_planning_l1_box_qp_result_size());
    EXPECT_EQ(alignof(planning::L1BoxQPResult), planning::gobot_planning_l1_box_qp_result_align());

    const auto editor_sqp_layout = MotionPlanningSession::GetEditorRuntimeSqpJobSpecLayout();
    EXPECT_EQ(editor_sqp_layout.first, planning::gobot_planning_sqp_job_spec_size());
    EXPECT_EQ(editor_sqp_layout.second, planning::gobot_planning_sqp_job_spec_align());
    EXPECT_EQ(sizeof(planning::SQPJobSpecNative), planning::gobot_planning_sqp_job_spec_size());
    EXPECT_EQ(alignof(planning::SQPJobSpecNative), planning::gobot_planning_sqp_job_spec_align());

    const auto editor_manifold_layout = MotionPlanningSession::GetEditorRuntimeManifoldSplineCheckResultLayout();
    EXPECT_EQ(editor_manifold_layout.first, planning::gobot_planning_manifold_spline_check_result_size());
    EXPECT_EQ(editor_manifold_layout.second, planning::gobot_planning_manifold_spline_check_result_align());
    EXPECT_EQ(sizeof(planning::ManifoldSplineCheckResult), planning::gobot_planning_manifold_spline_check_result_size());
    EXPECT_EQ(alignof(planning::ManifoldSplineCheckResult), planning::gobot_planning_manifold_spline_check_result_align());

    const auto editor_plan_layout = MotionPlanningSession::GetEditorRuntimePlanResultLayout();
    EXPECT_EQ(editor_plan_layout.first, planning::gobot_planning_plan_result_size());
    EXPECT_EQ(editor_plan_layout.second, planning::gobot_planning_plan_result_align());
    EXPECT_EQ(sizeof(planning::PlanResultNative), planning::gobot_planning_plan_result_size());
    EXPECT_EQ(alignof(planning::PlanResultNative), planning::gobot_planning_plan_result_align());

    // Editor runtime DSO, test executable, and libgobot_planning.so must share the exact same ThreadPool singleton.
    const auto lib_pool_addr = planning::gobot_planning_thread_pool_address();
    EXPECT_NE(lib_pool_addr, 0u);
    EXPECT_EQ(MotionPlanningSession::GetEditorRuntimeThreadPoolAddress(), lib_pool_addr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(&planning::ThreadPool::instance()), lib_pool_addr);

    // Cross-DSO mesh shape, ESDF, and Eigen dynamic allocation/mutation/destruction from editor TU.
    const std::vector<planning::Vec3> verts = {
        {0.0, 0.0, 0.0}, {0.12, 0.0, 0.0}, {0.0, 0.12, 0.0}, {0.0, 0.0, 0.12}
    };
    const std::vector<uint32_t> idxs = {0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3};
    for (int i = 0; i < 40; ++i) {
        auto mesh = planning::make_mesh_shape("editor_abi_mesh_" + std::to_string(i), verts, idxs);
        ASSERT_NE(mesh->original, nullptr);
        ASSERT_NE(mesh->convex, nullptr);
        const auto cover = planning::esdf_detail::generate_shape_sphere_cover(*mesh, 8);
        EXPECT_FALSE(cover.empty());
    }
    std::vector<uint8_t> occ(6 * 6 * 6, 0);
    occ[2 * 36 + 2 * 6 + 2] = 1;
    auto esdf = planning::VoxelESDF::from_occupancy_grid(occ.data(), 6, 6, 6, planning::Vec3::Zero(), 0.05);
    planning::Vec3 grad = planning::Vec3::Zero();
    EXPECT_TRUE(std::isfinite(esdf->query(planning::Vec3(0.2, 0.2, 0.2), &grad)));
    EXPECT_TRUE(grad.allFinite());
}

TEST(MotionPlanningSession, TimelineStateMachineModesScrubAndLiveWitness) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    PlanningSceneBridge bridge;
    MotionPlanningSession planner(&bridge);
    planner.Update(root, panda, /*scene_epoch=*/1, /*scene_change_version=*/1, /*is_play_mode=*/false, 0.0);
    ASSERT_TRUE(bridge.IsReady());

    const Eigen::VectorXd q_start = MakeSafePandaStart(bridge);
    Eigen::VectorXd q_goal = q_start;
    q_goal(0) += 0.45;
    q_goal(3) += 0.25;
    planner.SetStartJointPositions(q_start);
    planner.SetGoalJointPositions(q_goal);

    MotionPlanningConfig cfg = planner.GetConfig();
    cfg.waypoints = 10;
    cfg.timeout_s = 10.0;
    planner.SetConfig(cfg);

    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::milliseconds(10000)));
    planner.Update(root, panda, 1, 1, false, 0.0);

    ASSERT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready) << planner.GetDiagnostics().status_message;
    ASSERT_TRUE(planner.HasTrajectory());
    const double dur = planner.GetTrajectoryDuration();
    ASSERT_GT(dur, 0.05);

    // Profile cache and async clearance profile must both be populated after WaitForIdle.
    const TrajectoryProfileCache& prof = planner.GetTrajectoryProfile();
    ASSERT_TRUE(prof.valid);
    EXPECT_EQ(static_cast<int>(prof.waypoint_times.size()), planner.GetDiagnostics().num_waypoints);
    EXPECT_GE(prof.sample_times.size(), prof.waypoint_times.size());
    EXPECT_EQ(prof.joints.size(), bridge.GetJointNames().size());
    ASSERT_TRUE(prof.has_clearance_profile);
    EXPECT_EQ(prof.clearance_times.size(), prof.clearance_min_distances.size());
    EXPECT_GT(prof.clearance_times.size(), 1u);

    // Once mode: advances to duration and auto-pauses while keeping Ghost visible.
    planner.SetPreviewLoopMode(TrajectoryLoopMode::Once);
    planner.SetPreviewPlaybackSpeed(2.0);
    ASSERT_TRUE(planner.StartPreview());
    EXPECT_TRUE(planner.IsPreviewActive());
    EXPECT_TRUE(planner.IsPreviewPlaying());
    planner.Update(root, panda, 1, 1, false, dur);  // 2.0x speed -> exceeds duration
    EXPECT_DOUBLE_EQ(planner.GetPreviewTime(), dur);
    EXPECT_TRUE(planner.IsPreviewActive());
    EXPECT_FALSE(planner.IsPreviewPlaying());
    EXPECT_FALSE(planner.GetPreviewOverlayMeshes().empty());

    // Calling StartPreview() while parked at end in Once mode rewinds to 0 and resumes.
    ASSERT_TRUE(planner.StartPreview());
    EXPECT_DOUBLE_EQ(planner.GetPreviewTime(), 0.0);
    EXPECT_TRUE(planner.IsPreviewPlaying());

    // Pause keeps ghost visible and stops advancing.
    planner.Update(root, panda, 1, 1, false, 0.02);
    const double t_before_pause = planner.GetPreviewTime();
    EXPECT_GT(t_before_pause, 0.0);
    planner.PausePreview();
    EXPECT_TRUE(planner.IsPreviewActive());
    EXPECT_FALSE(planner.IsPreviewPlaying());
    planner.Update(root, panda, 1, 1, false, 0.10);
    EXPECT_DOUBLE_EQ(planner.GetPreviewTime(), t_before_pause);

    // PingPong mode reverses cleanly at end and start.
    planner.SetPreviewLoopMode(TrajectoryLoopMode::PingPong);
    planner.SetPreviewPlaybackSpeed(1.0);
    ASSERT_TRUE(planner.SeekPreviewTime(dur * 0.8));
    ASSERT_TRUE(planner.StartPreview());
    planner.Update(root, panda, 1, 1, false, dur * 0.4);  // goes 0.8 -> 1.0 -> 0.8
    EXPECT_NEAR(planner.GetPreviewTime(), dur * 0.8, 1e-6);
    EXPECT_EQ(planner.GetTimelineState().ping_pong_direction, -1);
    planner.Update(root, panda, 1, 1, false, dur * 1.0);  // goes 0.8 -> 0.0 -> 0.2
    EXPECT_NEAR(planner.GetPreviewTime(), dur * 0.2, 1e-6);
    EXPECT_EQ(planner.GetTimelineState().ping_pong_direction, 1);

    // Loop mode wraps cleanly.
    planner.SetPreviewLoopMode(TrajectoryLoopMode::Loop);
    ASSERT_TRUE(planner.SeekPreviewTime(dur * 0.75));
    ASSERT_TRUE(planner.StartPreview());
    planner.Update(root, panda, 1, 1, false, dur * 0.5);
    EXPECT_NEAR(planner.GetPreviewTime(), dur * 0.25, 1e-6);

    // StepPreview and JumpToWaypoint / JumpToWorstClearance + live cursor witness parity.
    planner.SetPreviewStepDt(0.02);
    ASSERT_TRUE(planner.JumpToWaypoint(0));
    EXPECT_DOUBLE_EQ(planner.GetPreviewTime(), 0.0);
    EXPECT_FALSE(planner.IsPreviewPlaying());
    ASSERT_TRUE(planner.StepPreview(2));
    EXPECT_NEAR(planner.GetPreviewTime(), std::min(dur, 0.04), 1e-9);
    ASSERT_TRUE(planner.StepPreview(-1));
    EXPECT_NEAR(planner.GetPreviewTime(), std::min(dur, 0.02), 1e-9);

    ASSERT_TRUE(planner.JumpToWorstClearance());
    const TrajectoryDebugOverlayData& dbg = planner.GetDebugOverlayData();
    const CurrentTimeClearanceData& cur_clr = planner.GetCurrentTimeClearance();
    ASSERT_TRUE(cur_clr.valid);
    EXPECT_NEAR(cur_clr.min_distance, dbg.sampled_min_distance, 1e-6);
    EXPECT_EQ(cur_clr.shape_pair, dbg.sampled_shape_pair);
    EXPECT_EQ(cur_clr.has_witness_points, dbg.has_witness_points);

    // StopPreview clears overlay meshes and cursor clearance.
    planner.StopPreview();
    EXPECT_FALSE(planner.IsPreviewActive());
    EXPECT_TRUE(planner.GetPreviewOverlayMeshes().empty());
    EXPECT_FALSE(planner.GetCurrentTimeClearance().valid);

    Object::Delete(root);
}

TEST(MotionPlanningSession, ProfileCachePreservesAllKnotsAbove512SampleCap) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    PlanningSceneBridge bridge;
    ASSERT_TRUE(bridge.EnsureSynced(root, panda, 1, 1));
    const auto snap = bridge.CaptureSnapshot();
    ASSERT_NE(snap, nullptr);
    const int J = snap->kin.num_joints();

    // 600-knot trajectory (> 512 sample cap) MUST preserve all 600 knots without dropping any.
    constexpr int kDenseKnots = 600;
    planning::TrajectoryNative dense;
    dense.times = Eigen::VectorXd::LinSpaced(kDenseKnots, 0.0, 5.99);
    dense.positions = planning::RowMatrixXd::Zero(kDenseKnots, J);
    dense.velocities = planning::RowMatrixXd::Zero(kDenseKnots, J);
    dense.accelerations = planning::RowMatrixXd::Zero(kDenseKnots, J);
    dense.spline_order = 3;
    for (int k = 0; k < kDenseKnots; ++k) {
        dense.positions(k, 0) = 0.001 * static_cast<double>(k);
    }

    MotionPlanningConfig cfg;
    const TrajectoryProfileCache cache = MotionPlanningSession::BuildProfileCacheForTrajectory(
            dense, *snap, cfg, bridge.GetJointNames());
    ASSERT_TRUE(cache.valid);
    EXPECT_EQ(cache.waypoint_times.size(), static_cast<std::size_t>(kDenseKnots));
    EXPECT_EQ(cache.sample_times.size(), static_cast<std::size_t>(kDenseKnots));
    EXPECT_DOUBLE_EQ(cache.sample_times.front(), 0.0);
    EXPECT_DOUBLE_EQ(cache.sample_times.back(), 5.99);
    EXPECT_NEAR(cache.joints[0].sampled_max_position, 0.599, 1e-9);

    // 16-knot trajectory (< 512 cap) subdivides smoothly (substeps=8 -> 121 samples) preserving every knot.
    constexpr int kCoarseKnots = 16;
    planning::TrajectoryNative coarse;
    coarse.times = Eigen::VectorXd::LinSpaced(kCoarseKnots, 0.0, 1.5);
    coarse.positions = planning::RowMatrixXd::Zero(kCoarseKnots, J);
    coarse.velocities = planning::RowMatrixXd::Zero(kCoarseKnots, J);
    coarse.accelerations = planning::RowMatrixXd::Zero(kCoarseKnots, J);
    coarse.spline_order = 3;
    const TrajectoryProfileCache coarse_cache = MotionPlanningSession::BuildProfileCacheForTrajectory(
            coarse, *snap, cfg, bridge.GetJointNames());
    ASSERT_TRUE(coarse_cache.valid);
    EXPECT_EQ(coarse_cache.sample_times.size(), static_cast<std::size_t>((kCoarseKnots - 1) * 8 + 1));

    Object::Delete(root);
}

TEST(MotionPlanningSession, ToppraRetimerOrder3AndOrder5WithOptInDefaultJerkLimit) {
    if (!MotionPlanningSession::IsToppraAvailable()) {
        GTEST_SKIP() << "Built with GOB_BUILD_TOPPRA=OFF";
    }
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    PlanningSceneBridge bridge;
    MotionPlanningSession planner(&bridge);
    planner.Update(root, panda, 1, 1, false, 0.0);
    ASSERT_TRUE(bridge.IsReady());

    // Default jerk limit MUST stay opt-in (disabled by default -> +inf in snapshot).
    EXPECT_FALSE(planner.GetConfig().use_default_jerk_limit);
    EXPECT_TRUE(std::isinf(bridge.CaptureSnapshot()->kin.jerk_limit()(0)));

    const Eigen::VectorXd q_start = MakeSafePandaStart(bridge);
    Eigen::VectorXd q_goal = q_start;
    q_goal(0) += 0.45;
    q_goal(2) -= 0.20;
    q_goal(3) += 0.25;
    planner.SetStartJointPositions(q_start);
    planner.SetGoalJointPositions(q_goal);

    // 1. TOPP-RA order=3
    MotionPlanningConfig cfg = planner.GetConfig();
    cfg.retimer = MotionPlanningRetimer::Toppra;
    cfg.spline_order = 3;
    cfg.stop_at_endpoints = true;
    cfg.waypoints = 10;
    cfg.timeout_s = 10.0;
    planner.SetConfig(cfg);
    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::milliseconds(10000)));
    planner.Update(root, panda, 1, 1, false, 0.0);
    {
        const MotionPlanningDiagnostics d = planner.GetDiagnostics();
        ASSERT_EQ(d.status, MotionPlanningStatus::Ready) << d.status_message;
        EXPECT_EQ(d.retimer_name, "toppra");
        EXPECT_EQ(d.retimer_solve_path, "standard_order3");
        EXPECT_FALSE(d.retimer_used_fallback);
    }

    // 2. TOPP-RA order=5 with default jerk limit OFF -> standard_order5, no fallback.
    cfg.spline_order = 5;
    cfg.use_default_jerk_limit = false;
    planner.SetConfig(cfg);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Stale);
    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::milliseconds(10000)));
    planner.Update(root, panda, 1, 1, false, 0.0);
    {
        const MotionPlanningDiagnostics d = planner.GetDiagnostics();
        ASSERT_EQ(d.status, MotionPlanningStatus::Ready) << d.status_message;
        EXPECT_EQ(d.retimer_name, "toppra");
        EXPECT_EQ(d.retimer_solve_path, "standard_order5");
        EXPECT_FALSE(d.retimer_used_fallback);
    }

    // 3. TOPP-RA order=5 with default jerk limit ON -> finite jerk limits in snapshot & 3rd-order jerk path.
    cfg.use_default_jerk_limit = true;
    cfg.default_jerk_limit = 80.0;
    planner.SetConfig(cfg);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Stale);
    EXPECT_NEAR(bridge.CaptureSnapshot()->kin.jerk_limit()(0), 80.0, 1e-9);
    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::milliseconds(10000)));
    planner.Update(root, panda, 1, 1, false, 0.0);
    {
        const MotionPlanningDiagnostics d = planner.GetDiagnostics();
        ASSERT_EQ(d.status, MotionPlanningStatus::Ready) << d.status_message;
        EXPECT_EQ(d.retimer_name, "toppra");
        EXPECT_NE(d.retimer_solve_path, "standard_order5");
        EXPECT_TRUE(std::isfinite(planner.GetTrajectoryProfile().joints[0].jerk_limit));
    }

    Object::Delete(root);
}

TEST(MotionPlanningSession, PlayModeSuspendsPlanWithoutDiscardingAndCancelsInFlightPlanning) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    PlanningSceneBridge bridge;
    MotionPlanningSession planner(&bridge);
    planner.Update(root, panda, 1, 1, false, 0.0);
    ASSERT_TRUE(bridge.IsReady());

    const Eigen::VectorXd q_start = MakeSafePandaStart(bridge);
    Eigen::VectorXd q_goal = q_start;
    q_goal(0) += 0.4;
    planner.SetStartJointPositions(q_start);
    planner.SetGoalJointPositions(q_goal);

    MotionPlanningConfig cfg = planner.GetConfig();
    cfg.waypoints = 10;
    cfg.timeout_s = 10.0;
    planner.SetConfig(cfg);

    // 1. Plan to Ready, scrub to mid-trajectory, enter Play Mode, then exit Play Mode.
    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::milliseconds(10000)));
    planner.Update(root, panda, 1, 1, false, 0.0);
    ASSERT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready);

    const double mid_t = planner.GetTrajectoryDuration() * 0.5;
    ASSERT_TRUE(planner.SeekPreviewTime(mid_t));
    EXPECT_FALSE(planner.GetPreviewOverlayMeshes().empty());

    // Enter Play Mode: hides overlay meshes, suspends, preserves start/goal/trajectory.
    planner.Update(root, panda, 1, 1, /*is_play_mode=*/true, 0.016);
    EXPECT_TRUE(planner.IsSuspendedForPlayMode());
    EXPECT_TRUE(planner.HasTrajectory());
    EXPECT_TRUE(planner.HasStartJointPositions());
    EXPECT_TRUE(planner.HasGoalJointPositions());
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready);
    EXPECT_TRUE(planner.GetPreviewOverlayMeshes().empty());
    // Submitting a new plan while suspended for Play Mode must be refused without losing Ready state.
    EXPECT_FALSE(planner.StartPlan());
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready);

    // Exit Play Mode without editing scene -> seamlessly restores Ready and ghost overlay at mid_t.
    planner.Update(root, panda, 1, 1, /*is_play_mode=*/false, 0.0);
    EXPECT_FALSE(planner.IsSuspendedForPlayMode());
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready);
    EXPECT_NEAR(planner.GetPreviewTime(), mid_t, 1e-9);
    EXPECT_FALSE(planner.GetPreviewOverlayMeshes().empty());

    // 2. Entering Play Mode while Planning MUST cancel the in-flight request and NOT leave status stuck in Planning.
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool entered_hook = false;
    bool release_hook = false;
    planner.SetTestWorkerHooks(
            [&](std::uint64_t, const std::atomic<bool>&) {
                std::unique_lock<std::mutex> lock(gate_mu);
                entered_hook = true;
                gate_cv.notify_all();
                gate_cv.wait(lock, [&] { return release_hook; });
            },
            nullptr);

    ASSERT_TRUE(planner.StartPlan());
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Planning);
    {
        std::unique_lock<std::mutex> lock(gate_mu);
        ASSERT_TRUE(gate_cv.wait_for(lock, std::chrono::milliseconds(5000), [&] { return entered_hook; }));
    }

    // Enter Play Mode while worker is blocked -> must leave Planning immediately and restore Ready (cached trajectory).
    planner.Update(root, panda, 1, 1, /*is_play_mode=*/true, 0.016);
    EXPECT_NE(planner.GetStatus(), MotionPlanningStatus::Planning);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready);
    EXPECT_TRUE(planner.HasTrajectory());

    {
        std::lock_guard<std::mutex> lock(gate_mu);
        release_hook = true;
    }
    gate_cv.notify_all();
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::milliseconds(10000)));
    planner.SetTestWorkerHooks(nullptr, nullptr);

    // Exit Play Mode -> remains Ready, never stuck in Planning or overwritten by cancelled worker.
    planner.Update(root, panda, 1, 1, /*is_play_mode=*/false, 0.0);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready);
    EXPECT_FALSE(planner.IsSuspendedForPlayMode());

    // 3. Entering Play Mode while Planning with NO previous trajectory -> transitions to Cancelled (not stuck in Planning).
    MotionPlanningSession fresh_planner(&bridge);
    fresh_planner.Update(root, panda, 1, 1, false, 0.0);
    fresh_planner.SetStartJointPositions(q_start);
    fresh_planner.SetGoalJointPositions(q_goal);
    fresh_planner.SetConfig(cfg);
    entered_hook = false;
    release_hook = false;
    fresh_planner.SetTestWorkerHooks(
            [&](std::uint64_t, const std::atomic<bool>&) {
                std::unique_lock<std::mutex> lock(gate_mu);
                entered_hook = true;
                gate_cv.notify_all();
                gate_cv.wait(lock, [&] { return release_hook; });
            },
            nullptr);
    ASSERT_TRUE(fresh_planner.StartPlan());
    {
        std::unique_lock<std::mutex> lock(gate_mu);
        ASSERT_TRUE(gate_cv.wait_for(lock, std::chrono::milliseconds(5000), [&] { return entered_hook; }));
    }
    fresh_planner.Update(root, panda, 1, 1, /*is_play_mode=*/true, 0.016);
    EXPECT_EQ(fresh_planner.GetStatus(), MotionPlanningStatus::Cancelled);
    {
        std::lock_guard<std::mutex> lock(gate_mu);
        release_hook = true;
    }
    gate_cv.notify_all();
    ASSERT_TRUE(fresh_planner.WaitForIdle(std::chrono::milliseconds(10000)));
    fresh_planner.SetTestWorkerHooks(nullptr, nullptr);
    fresh_planner.Update(root, panda, 1, 1, /*is_play_mode=*/false, 0.0);
    EXPECT_EQ(fresh_planner.GetStatus(), MotionPlanningStatus::Cancelled);

    Object::Delete(root);
}

TEST(MotionPlanningSession, LiveClearanceUsesLatestSnapshotAcrossObstacleMoveUndoRedo) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    // Add a movable box obstacle initially far from the arm.
    auto* obstacle = Object::New<Node3D>();
    obstacle->SetName("LiveClearanceObstacle");
    obstacle->SetPosition({1.35, 0.0, 0.45});
    auto* col = Object::New<CollisionShape3D>();
    col->SetName("ObstacleShape");
    auto box = MakeRef<BoxShape3D>();
    box->SetSize({0.16, 0.16, 0.16});
    col->SetShape(box);
    obstacle->AddChild(col);
    root->AddChild(obstacle);

    PlanningSceneBridge bridge;
    MotionPlanningSession planner(&bridge);
    SceneCommandStack cmd_stack;
    planner.Update(root, panda, /*scene_epoch=*/1, cmd_stack.GetVersion(), /*is_play_mode=*/false, 0.0);
    ASSERT_TRUE(bridge.IsReady());

    const Eigen::VectorXd q_start = MakeSafePandaStart(bridge);
    Eigen::VectorXd q_goal = q_start;
    q_goal(0) += 0.40;
    planner.SetStartJointPositions(q_start);
    planner.SetGoalJointPositions(q_goal);

    MotionPlanningConfig cfg = planner.GetConfig();
    cfg.waypoints = 10;
    cfg.timeout_s = 10.0;
    planner.SetConfig(cfg);

    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::milliseconds(10000)));
    planner.Update(root, panda, 1, cmd_stack.GetVersion(), false, 0.0);
    ASSERT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready) << planner.GetDiagnostics().status_message;

    // Pause cursor at t = 0 and verify initial safe live clearance.
    ASSERT_TRUE(planner.SeekPreviewTime(0.0));
    const CurrentTimeClearanceData init_clr = planner.GetCurrentTimeClearance();
    ASSERT_TRUE(init_clr.valid);
    EXPECT_TRUE(init_clr.uses_live_snapshot);
    EXPECT_FALSE(init_clr.query_failed);
    EXPECT_FALSE(init_clr.mesh_intersection);
    EXPECT_FALSE(init_clr.margin_violation);
    EXPECT_GT(init_clr.min_distance, 0.0);

    const TrajectoryDebugOverlayData orig_dbg = planner.GetDebugOverlayData();
    ASSERT_TRUE(orig_dbg.has_sampled_clearance);
    EXPECT_FALSE(orig_dbg.sampled_mesh_intersection);

    // Move obstacle right into Panda's links at q(0) while preview cursor stays PAUSED at t = 0.
    Affine3 collide_tf = obstacle->GetTransform();
    collide_tf.translation() = Vector3(0.01, 0.0, 0.30);
    ASSERT_TRUE(cmd_stack.Execute(
            std::make_unique<SetNode3DTransformCommand>(obstacle->GetInstanceId(), collide_tf, false)));
    planner.Update(root, panda, 1, cmd_stack.GetVersion(), false, 0.0);

    // Trajectory becomes Stale; historical whole-trajectory profile remains on planned_snapshot_,
    // while paused cursor live clearance MUST automatically reflect the moved obstacle!
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Stale);
    EXPECT_FALSE(planner.GetDebugOverlayData().sampled_mesh_intersection);
    EXPECT_NEAR(planner.GetDebugOverlayData().sampled_min_distance, orig_dbg.sampled_min_distance, 1e-9);

    const auto live_snap_colliding = bridge.CaptureSnapshot();
    ASSERT_NE(live_snap_colliding, nullptr);
    const auto direct_colliding = planning::evaluate_configuration_clearance(
            *live_snap_colliding, q_start, cfg.margin, cfg.world_margin, true);
    ASSERT_TRUE(direct_colliding.valid);
    ASSERT_TRUE(direct_colliding.mesh_intersection || direct_colliding.margin_violation)
            << "Test obstacle at (0.01, 0, 0.30) should collide with Panda at q_start";

    const CurrentTimeClearanceData moved_clr = planner.GetCurrentTimeClearance();
    ASSERT_TRUE(moved_clr.valid);
    EXPECT_TRUE(moved_clr.uses_live_snapshot);
    EXPECT_EQ(moved_clr.mesh_intersection, direct_colliding.mesh_intersection);
    EXPECT_EQ(moved_clr.margin_violation, direct_colliding.margin_violation);
    EXPECT_EQ(moved_clr.is_self, direct_colliding.is_self);
    EXPECT_DOUBLE_EQ(moved_clr.required_margin, direct_colliding.required_margin);
    EXPECT_EQ(moved_clr.shape_pair, direct_colliding.shape_pair);
    EXPECT_TRUE(moved_clr.mesh_intersection || moved_clr.margin_violation);

    // Undo restores the obstacle -> paused cursor live clearance automatically recovers to initial clearance,
    // while trajectory remains Stale (Re-Plan still required).
    ASSERT_TRUE(cmd_stack.Undo());
    planner.Update(root, panda, 1, cmd_stack.GetVersion(), false, 0.0);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Stale);
    const CurrentTimeClearanceData undo_clr = planner.GetCurrentTimeClearance();
    ASSERT_TRUE(undo_clr.valid);
    EXPECT_FALSE(undo_clr.mesh_intersection);
    EXPECT_FALSE(undo_clr.margin_violation);
    EXPECT_NEAR(undo_clr.min_distance, init_clr.min_distance, 1e-6);

    // Redo re-applies the obstacle move -> paused cursor live clearance automatically detects collision again.
    ASSERT_TRUE(cmd_stack.Redo());
    planner.Update(root, panda, 1, cmd_stack.GetVersion(), false, 0.0);
    EXPECT_EQ(planner.GetStatus(), MotionPlanningStatus::Stale);
    const CurrentTimeClearanceData redo_clr = planner.GetCurrentTimeClearance();
    ASSERT_TRUE(redo_clr.valid);
    EXPECT_TRUE(redo_clr.mesh_intersection || redo_clr.margin_violation);
    EXPECT_EQ(redo_clr.mesh_intersection, moved_clr.mesh_intersection);

    // Undo again, then raise margins above current distance -> cache invalidates immediately and flags violation.
    ASSERT_TRUE(cmd_stack.Undo());
    planner.Update(root, panda, 1, cmd_stack.GetVersion(), false, 0.0);
    ASSERT_FALSE(planner.GetCurrentTimeClearance().margin_violation);
    MotionPlanningConfig tight_cfg = planner.GetConfig();
    tight_cfg.margin = undo_clr.min_distance + 0.015;
    tight_cfg.world_margin = undo_clr.min_distance + 0.015;
    planner.SetConfig(tight_cfg);
    EXPECT_TRUE(planner.GetCurrentTimeClearance().valid);
    EXPECT_TRUE(planner.GetCurrentTimeClearance().margin_violation);

    // Toggling show_collision_witnesses off/on immediately clears and restores live clearance cache.
    tight_cfg.show_collision_witnesses = false;
    planner.SetConfig(tight_cfg);
    EXPECT_FALSE(planner.GetCurrentTimeClearance().valid);
    tight_cfg.show_collision_witnesses = true;
    planner.SetConfig(tight_cfg);
    EXPECT_TRUE(planner.GetCurrentTimeClearance().valid);
    EXPECT_TRUE(planner.GetCurrentTimeClearance().margin_violation);

    Object::Delete(root);
}

TEST(MotionPlanningSession, LiveClearanceIsolatesQueryExceptionsAndKeepsTimelineOperable) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    PlanningSceneBridge bridge;
    MotionPlanningSession planner(&bridge);
    planner.Update(root, panda, 1, 1, false, 0.0);
    ASSERT_TRUE(bridge.IsReady());

    const Eigen::VectorXd q_start = MakeSafePandaStart(bridge);
    Eigen::VectorXd q_goal = q_start;
    q_goal(0) += 0.35;
    planner.SetStartJointPositions(q_start);
    planner.SetGoalJointPositions(q_goal);

    MotionPlanningConfig cfg = planner.GetConfig();
    cfg.waypoints = 10;
    cfg.timeout_s = 10.0;
    planner.SetConfig(cfg);

    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::milliseconds(10000)));
    planner.Update(root, panda, 1, 1, false, 0.0);
    ASSERT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready) << planner.GetDiagnostics().status_message;

    ASSERT_TRUE(planner.SeekPreviewTime(0.0));
    ASSERT_TRUE(planner.GetCurrentTimeClearance().valid);

    // 1. std::exception from Coal clearance query is isolated; witnesses cleared; timeline stays operable.
    planner.SetTestClearanceQueryHook([](double) {
        throw std::runtime_error("invalid witnesses or separation normal");
    });
    const double t1 = std::min(0.05, planner.GetTrajectoryDuration() * 0.5);
    ASSERT_NO_THROW(EXPECT_TRUE(planner.SeekPreviewTime(t1)));
    {
        const CurrentTimeClearanceData& clr = planner.GetCurrentTimeClearance();
        EXPECT_FALSE(clr.valid);
        EXPECT_TRUE(clr.query_failed);
        EXPECT_FALSE(clr.has_witness_points);
        EXPECT_NE(clr.error_message.find("invalid witnesses or separation normal"), std::string::npos);
        EXPECT_TRUE(planner.IsPreviewActive());
        EXPECT_NEAR(planner.GetPreviewTime(), t1, 1e-9);
        EXPECT_FALSE(planner.GetPreviewOverlayMeshes().empty());
    }

    // 2. Non-std::exception is also isolated without crashing editor main thread.
    planner.SetTestClearanceQueryHook([](double) {
        throw 42;
    });
    ASSERT_NO_THROW(EXPECT_TRUE(planner.StepPreview(1)));
    {
        const CurrentTimeClearanceData& clr = planner.GetCurrentTimeClearance();
        EXPECT_FALSE(clr.valid);
        EXPECT_TRUE(clr.query_failed);
        EXPECT_FALSE(clr.has_witness_points);
        EXPECT_FALSE(clr.error_message.empty());
        EXPECT_GT(planner.GetPreviewTime(), t1);
    }

    // 3. Clearing the fault allows subsequent cursor movement to recover valid live clearance cleanly.
    planner.SetTestClearanceQueryHook(nullptr);
    ASSERT_NO_THROW(EXPECT_TRUE(planner.StepPreview(1)));
    {
        const CurrentTimeClearanceData& clr = planner.GetCurrentTimeClearance();
        EXPECT_TRUE(clr.valid);
        EXPECT_FALSE(clr.query_failed);
        EXPECT_TRUE(clr.error_message.empty());
    }

    Object::Delete(root);
}

TEST(MotionPlanningSession, TrajectoryJsonRoundTripJointPermutationAndEligibilityGates) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* panda = FindFirstRobot(root);
    ASSERT_NE(panda, nullptr);

    auto* obstacle = Object::New<Node3D>();
    obstacle->SetName("IoEligibilityObstacle");
    obstacle->SetPosition({1.35, 0.0, 0.45});
    auto* col = Object::New<CollisionShape3D>();
    col->SetName("ObstacleShape");
    auto box = MakeRef<BoxShape3D>();
    box->SetSize({0.16, 0.16, 0.16});
    col->SetShape(box);
    obstacle->AddChild(col);
    root->AddChild(obstacle);

    const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / "gobot_b1b_trajectory_io_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    PlanningSceneBridge bridge;
    MotionPlanningSession planner(&bridge);
    SceneCommandStack cmd_stack;
    planner.Update(root, panda, /*scene_epoch=*/1, cmd_stack.GetVersion(), false, 0.0);
    ASSERT_TRUE(bridge.IsReady());

    const Eigen::VectorXd q_start = MakeSafePandaStart(bridge);
    Eigen::VectorXd q_goal = q_start;
    q_goal(0) += 0.35;
    q_goal(3) += 0.20;
    planner.SetStartJointPositions(q_start);
    planner.SetGoalJointPositions(q_goal);

    MotionPlanningConfig cfg = planner.GetConfig();
    cfg.waypoints = 10;
    cfg.spline_order = 5;
    cfg.retimer = MotionPlanningSession::IsToppraAvailable()
            ? MotionPlanningRetimer::Toppra
            : MotionPlanningRetimer::Builtin;
    cfg.stop_at_endpoints = true;
    cfg.use_default_jerk_limit = true;
    cfg.default_jerk_limit = 100.0;
    cfg.strict_ccd = true;
    cfg.timeout_s = 10.0;
    planner.SetConfig(cfg);

    ASSERT_TRUE(planner.StartPlan());
    ASSERT_TRUE(planner.WaitForIdle(std::chrono::milliseconds(10000)));
    planner.Update(root, panda, 1, cmd_stack.GetVersion(), false, 0.0);
    ASSERT_EQ(planner.GetStatus(), MotionPlanningStatus::Ready) << planner.GetDiagnostics().status_message;
    ASSERT_TRUE(planner.IsTrajectoryExecutable()) << planner.GetExecutionEligibility().reason;
    const auto* orig_traj = planner.GetTrajectoryNative();
    ASSERT_NE(orig_traj, nullptr);

    // 1. Export to .gtraj.json Schema v1 and verify JSON fields.
    const std::filesystem::path exported_path = tmp_dir / "panda_order5.gtraj.json";
    std::string io_err;
    ASSERT_TRUE(planner.ExportTrajectoryToJsonFile(exported_path.string(), &io_err)) << io_err;
    std::ifstream ifs(exported_path);
    ASSERT_TRUE(ifs.is_open());
    const Json exported_json = Json::parse(ifs);
    EXPECT_EQ(exported_json.at("schema_version").get<int>(), 1);
    EXPECT_EQ(exported_json.at("format").get<std::string>(), "gobot.trajectory");
    EXPECT_EQ(exported_json.at("robot_name").get<std::string>(), bridge.GetRobotName());
    EXPECT_EQ(exported_json.at("spline_order").get<int>(), 5);
    EXPECT_TRUE(exported_json.at("dt").is_null());
    ASSERT_EQ(exported_json.at("joint_names").size(), static_cast<std::size_t>(orig_traj->num_joints()));
    EXPECT_NE(exported_json.at("joint_names")[0].get<std::string>().find("::"), std::string::npos);

    // 2. Import into a fresh session -> Ready, executable, full profile + clearance + witness, exact numbers.
    MotionPlanningSession importer(&bridge);
    importer.Update(root, panda, 1, cmd_stack.GetVersion(), false, 0.0);
    importer.SetConfig(cfg);
    ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(exported_path.string(), &io_err)) << io_err;
    EXPECT_EQ(importer.GetStatus(), MotionPlanningStatus::Ready);
    EXPECT_TRUE(importer.IsTrajectoryExecutable()) << importer.GetExecutionEligibility().reason;
    const TrajectoryExecutionEligibility e_ok = importer.GetExecutionEligibility();
    EXPECT_TRUE(e_ok.valid);
    EXPECT_TRUE(e_ok.snapshot_matches);
    EXPECT_TRUE(e_ok.joint_mapping_ok);
    EXPECT_TRUE(e_ok.timing_valid);
    EXPECT_TRUE(e_ok.dynamics_and_collision_ok);
    EXPECT_TRUE(e_ok.inactive_joints_locked);
    EXPECT_TRUE(e_ok.stationary_start);
    EXPECT_TRUE(e_ok.stationary_goal);
    EXPECT_EQ(e_ok.strict_ccd_status, StrictCCDStatus::Passed);
    EXPECT_TRUE(importer.GetTrajectoryProfile().valid);
    EXPECT_TRUE(importer.GetTrajectoryProfile().has_clearance_profile);
    EXPECT_TRUE(importer.GetDebugOverlayData().has_sampled_clearance);
    EXPECT_TRUE(importer.GetCurrentTimeClearance().valid);

    const auto* roundtrip_traj = importer.GetTrajectoryNative();
    ASSERT_NE(roundtrip_traj, nullptr);
    EXPECT_TRUE(roundtrip_traj->times.isApprox(orig_traj->times, 1e-12));
    EXPECT_TRUE(roundtrip_traj->positions.isApprox(orig_traj->positions, 1e-12));
    EXPECT_TRUE(roundtrip_traj->velocities.isApprox(orig_traj->velocities, 1e-12));
    EXPECT_TRUE(roundtrip_traj->accelerations.isApprox(orig_traj->accelerations, 1e-12));

    auto write_json_file = [&](const std::string& filename, const Json& j) -> std::filesystem::path {
        const std::filesystem::path p = tmp_dir / filename;
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs << j.dump(2) << "\n";
        return p;
    };

    // 3. Reversed joint permutation using short (unqualified) joint names -> auto-reorders to exact match.
    {
        Json perm = exported_json;
        const std::size_t J = bridge.GetJointNames().size();
        Json rev_names = Json::array();
        for (std::size_t i = 0; i < J; ++i) {
            rev_names.push_back(bridge.GetJointNames()[J - 1 - i]);
        }
        perm["joint_names"] = rev_names;
        for (const char* key : {"positions", "velocities", "accelerations"}) {
            for (auto& row : perm[key]) {
                std::reverse(row.begin(), row.end());
            }
        }
        const auto perm_path = write_json_file("permuted_short.gtraj.json", perm);
        ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(perm_path.string(), &io_err)) << io_err;
        EXPECT_TRUE(importer.IsTrajectoryExecutable()) << importer.GetExecutionEligibility().reason;
        ASSERT_NE(importer.GetTrajectoryNative(), nullptr);
        EXPECT_TRUE(importer.GetTrajectoryNative()->positions.isApprox(orig_traj->positions, 1e-12));
        EXPECT_TRUE(importer.GetTrajectoryNative()->velocities.isApprox(orig_traj->velocities, 1e-12));
        EXPECT_TRUE(importer.GetTrajectoryNative()->accelerations.isApprox(orig_traj->accelerations, 1e-12));
    }

    // 4. Hard rejections must return false and preserve previously loaded trajectory intact.
    const double saved_dur = importer.GetTrajectoryDuration();
    auto expect_hard_reject = [&](const std::string& label, const std::filesystem::path& path) {
        std::string err;
        EXPECT_FALSE(importer.ImportTrajectoryFromJsonFile(path.string(), &err)) << label;
        EXPECT_FALSE(err.empty()) << label;
        EXPECT_TRUE(importer.HasTrajectory()) << label;
        EXPECT_DOUBLE_EQ(importer.GetTrajectoryDuration(), saved_dur) << label;
    };
    {
        const auto bad_syntax = tmp_dir / "corrupt.gtraj.json";
        std::ofstream ofs(bad_syntax);
        ofs << "{ not valid json";
        ofs.close();
        expect_hard_reject("corrupt_json", bad_syntax);
    }
    {
        Json j = exported_json;
        j["schema_version"] = 2;
        expect_hard_reject("bad_schema_version", write_json_file("bad_ver.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["schema_version"] = true;
        expect_hard_reject("bool_schema_version", write_json_file("bool_ver.gtraj.json", j));
    }
    {
        // P2-2: 64-bit integers that wrap to 1 / 3 / 5 under unchecked 32-bit int narrowing MUST be rejected.
        Json j = exported_json;
        j["schema_version"] = static_cast<std::int64_t>(4294967297LL);
        expect_hard_reject("overflow_schema_version_pos", write_json_file("ovf_ver_pos.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["schema_version"] = static_cast<std::int64_t>(-4294967295LL);
        expect_hard_reject("overflow_schema_version_neg", write_json_file("ovf_ver_neg.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["schema_version"] = std::numeric_limits<std::uint64_t>::max();
        expect_hard_reject("overflow_schema_version_u64max", write_json_file("ovf_ver_u64.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["spline_order"] = static_cast<std::int64_t>(4294967301LL);
        expect_hard_reject("overflow_spline_order_5", write_json_file("ovf_order_5.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["spline_order"] = static_cast<std::int64_t>(4294967299LL);
        expect_hard_reject("overflow_spline_order_3", write_json_file("ovf_order_3.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["format"] = "other.format";
        expect_hard_reject("bad_format", write_json_file("bad_fmt.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["spline_order"] = 4;
        expect_hard_reject("bad_order", write_json_file("bad_order.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["dt"] = -0.01;
        expect_hard_reject("bad_dt", write_json_file("bad_dt.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["times"][1] = j["times"][0];
        expect_hard_reject("duplicate_timestamp", write_json_file("dup_time.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["positions"][0][0] = "NaN";
        expect_hard_reject("non_numeric_nan", write_json_file("nan_pos.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["joint_names"][1] = j["joint_names"][0];
        expect_hard_reject("duplicate_joint_name", write_json_file("dup_joint.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["joint_names"][0] = bridge.GetJointNames()[0];
        j["joint_names"][1] = bridge.GetRobotName() + "::" + bridge.GetJointNames()[0];
        expect_hard_reject("alias_duplicate_joint", write_json_file("alias_dup_joint.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["joint_names"][0] = "other_robot::" + bridge.GetJointNames()[0];
        expect_hard_reject("unknown_robot_prefix", write_json_file("wrong_robot.gtraj.json", j));
    }
    {
        Json j = exported_json;
        j["joint_names"].erase(j["joint_names"].end() - 1);
        for (const char* key : {"positions", "velocities", "accelerations"}) {
            for (auto& row : j[key]) row.erase(row.end() - 1);
        }
        expect_hard_reject("missing_joint", write_json_file("missing_joint.gtraj.json", j));
    }

    // Play Mode blocks import cleanly.
    importer.Update(root, panda, 1, cmd_stack.GetVersion(), /*is_play_mode=*/true, 0.016);
    expect_hard_reject("blocked_during_play", exported_path);
    importer.Update(root, panda, 1, cmd_stack.GetVersion(), /*is_play_mode=*/false, 0.0);

    // 5. Soft eligibility gates: inspectable on timeline, strictly blocked from MuJoCo execution.
    // Gate 2: Non-zero time origin (both large 0.25 s and sub-nanosecond-tight 5e-10 s > 1e-12 unified contract).
    for (const double shift_s : {0.25, 5e-10}) {
        Json j = exported_json;
        for (auto& tv : j["times"]) tv = tv.get<double>() + shift_s;
        ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(
                write_json_file("t0_shift_" + std::to_string(shift_s) + ".gtraj.json", j).string(), &io_err))
                << io_err;
        EXPECT_FALSE(importer.IsTrajectoryExecutable()) << "shift=" << shift_s;
        EXPECT_FALSE(importer.GetExecutionEligibility().timing_valid) << "shift=" << shift_s;
        EXPECT_TRUE(importer.GetExecutionEligibility().valid) << "shift=" << shift_s;
    }

    // P2-1: Unified endpoint rest tolerances (|v| <= 1e-6, quintic |a| <= 1e-5) match OnlineTrajectoryExecutor.
    {
        const auto canon_names = planner.GetPlannedSnapshot()->kin.joint_names();
        const int J = static_cast<int>(canon_names.size());
        auto make_rest_traj = [&](int order, double v0, double v1, double a0, double a1) {
            planning::TrajectoryNative tr;
            tr.spline_order = order;
            tr.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
            tr.positions.resize(2, J);
            tr.positions.row(0) = q_start.transpose();
            tr.positions.row(1) = q_start.transpose();
            tr.velocities = planning::RowMatrixXd::Zero(2, J);
            tr.accelerations = planning::RowMatrixXd::Zero(2, J);
            tr.velocities(0, 0) = v0;
            tr.velocities(1, 0) = v1;
            tr.accelerations(0, 0) = a0;
            tr.accelerations(1, 0) = a1;
            return tr;
        };
        // Goal velocity 5e-5 rad/s (> 1e-6, < old 1e-4) must fail stationary_goal on both order 3 and 5.
        for (int order : {3, 5}) {
            const auto p_vg = tmp_dir / ("tol_vgoal_o" + std::to_string(order) + ".gtraj.json");
            ASSERT_TRUE(WriteTrajectoryJsonFile(p_vg.string(), make_rest_traj(order, 0.0, 5e-5, 0.0, 0.0),
                                                bridge.GetRobotName(), canon_names, {}, &io_err)) << io_err;
            ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(p_vg.string(), &io_err)) << io_err;
            EXPECT_TRUE(importer.GetExecutionEligibility().dynamics_and_collision_ok) << "order=" << order;
            EXPECT_FALSE(importer.GetExecutionEligibility().stationary_goal) << "order=" << order;
            EXPECT_FALSE(importer.IsTrajectoryExecutable()) << "order=" << order;

            const auto p_vs = tmp_dir / ("tol_vstart_o" + std::to_string(order) + ".gtraj.json");
            ASSERT_TRUE(WriteTrajectoryJsonFile(p_vs.string(), make_rest_traj(order, 5e-5, 0.0, 0.0, 0.0),
                                                bridge.GetRobotName(), canon_names, {}, &io_err)) << io_err;
            ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(p_vs.string(), &io_err)) << io_err;
            EXPECT_FALSE(importer.GetExecutionEligibility().stationary_start) << "order=" << order;
            EXPECT_FALSE(importer.IsTrajectoryExecutable()) << "order=" << order;
        }
        // Order-5 goal/start acceleration 5e-5 rad/s^2 (> 1e-5, < old 1e-4) must fail stationary_goal/start.
        {
            const auto p_ag = tmp_dir / "tol_agoal_o5.gtraj.json";
            ASSERT_TRUE(WriteTrajectoryJsonFile(p_ag.string(), make_rest_traj(5, 0.0, 0.0, 0.0, 5e-5),
                                                bridge.GetRobotName(), canon_names, {}, &io_err)) << io_err;
            ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(p_ag.string(), &io_err)) << io_err;
            EXPECT_FALSE(importer.GetExecutionEligibility().stationary_goal);
            EXPECT_FALSE(importer.IsTrajectoryExecutable());

            const auto p_as = tmp_dir / "tol_astart_o5.gtraj.json";
            ASSERT_TRUE(WriteTrajectoryJsonFile(p_as.string(), make_rest_traj(5, 0.0, 0.0, 5e-5, 0.0),
                                                bridge.GetRobotName(), canon_names, {}, &io_err)) << io_err;
            ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(p_as.string(), &io_err)) << io_err;
            EXPECT_FALSE(importer.GetExecutionEligibility().stationary_start);
            EXPECT_FALSE(importer.IsTrajectoryExecutable());
        }
    }

    // Gate 5: Dynamically-feasible moving-start trajectory (exact suffix slice at 25% of duration) ->
    // passes Gate 1 (Ready for timeline inspection!) while strictly failing Gate 5 (blocked from MuJoCo).
    {
        const double t_cut = 0.25 * planner.GetTrajectoryDuration();
        const planning::TrajectoryNative moving_suffix = planning::slice_trajectory_suffix(*orig_traj, t_cut);
        const auto canon_names = planner.GetPlannedSnapshot()->kin.joint_names();
        const auto moving_path = tmp_dir / "moving_start_feasible.gtraj.json";
        ASSERT_TRUE(WriteTrajectoryJsonFile(moving_path.string(), moving_suffix, bridge.GetRobotName(),
                                            canon_names, TrajectoryJsonMetadata{}, &io_err)) << io_err;
        ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(moving_path.string(), &io_err)) << io_err;
        EXPECT_EQ(importer.GetStatus(), MotionPlanningStatus::Ready);
        EXPECT_TRUE(importer.GetExecutionEligibility().dynamics_and_collision_ok)
                << importer.GetExecutionEligibility().reason;
        EXPECT_TRUE(importer.GetExecutionEligibility().stationary_goal);
        EXPECT_FALSE(importer.GetExecutionEligibility().stationary_start);
        EXPECT_FALSE(importer.IsTrajectoryExecutable());
        EXPECT_TRUE(importer.SeekPreviewTime(0.05));
    }
    {
        Json j = exported_json;
        j["accelerations"][0][0] = 0.05;  // quintic non-zero start acceleration with zero start velocity
        ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(
                write_json_file("moving_start_acc.gtraj.json", j).string(), &io_err)) << io_err;
        EXPECT_FALSE(importer.GetExecutionEligibility().stationary_start);
        EXPECT_FALSE(importer.IsTrajectoryExecutable());
    }

    // Gate 6: Dynamically-feasible non-stationary goal (exact prefix slice [0, 75%]) ->
    // passes Gate 1 & Gate 5 while failing Gate 6 (HoldingGoal rest check).
    {
        const double t_end = 0.75 * planner.GetTrajectoryDuration();
        const planning::TrajectoryNative open_prefix = planning::slice_trajectory_interval(*orig_traj, 0.0, t_end);
        const auto canon_names = planner.GetPlannedSnapshot()->kin.joint_names();
        const auto prefix_path = tmp_dir / "non_stationary_goal_feasible.gtraj.json";
        ASSERT_TRUE(WriteTrajectoryJsonFile(prefix_path.string(), open_prefix, bridge.GetRobotName(),
                                            canon_names, TrajectoryJsonMetadata{}, &io_err)) << io_err;
        ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(prefix_path.string(), &io_err)) << io_err;
        EXPECT_EQ(importer.GetStatus(), MotionPlanningStatus::Ready);
        EXPECT_TRUE(importer.GetExecutionEligibility().dynamics_and_collision_ok)
                << importer.GetExecutionEligibility().reason;
        EXPECT_TRUE(importer.GetExecutionEligibility().stationary_start);
        EXPECT_FALSE(importer.GetExecutionEligibility().stationary_goal);
        EXPECT_FALSE(importer.IsTrajectoryExecutable());
    }
    {
        Json j = exported_json;
        const std::size_t last = j["accelerations"].size() - 1;
        j["accelerations"][last][0] = 0.05;  // quintic non-zero goal acceleration
        ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(
                write_json_file("non_stationary_goal_acc.gtraj.json", j).string(), &io_err)) << io_err;
        EXPECT_FALSE(importer.GetExecutionEligibility().stationary_goal);
        EXPECT_FALSE(importer.IsTrajectoryExecutable());
    }

    // Gate 4: Inactive/locked joint drift when planning group is a subset.
    {
        MotionPlanningConfig sub_cfg = cfg;
        sub_cfg.use_all_joints = false;
        // Lock joint 0 (which actually moves in exported_json from q_start(0) to q_start(0)+0.35!).
        sub_cfg.selected_joint_names.assign(bridge.GetJointNames().begin() + 1, bridge.GetJointNames().end());
        importer.SetConfig(sub_cfg);
        ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(exported_path.string(), &io_err)) << io_err;
        EXPECT_FALSE(importer.GetExecutionEligibility().inactive_joints_locked);
        EXPECT_FALSE(importer.IsTrajectoryExecutable());

        // P1: Continuous locked-joint drift on long segments even when endpoint derivatives are <= 9e-10!
        // Lock joint 0 (panda_joint1) and inject interior quintic & cubic Hermite excursions.
        {
            const auto canon_names = planner.GetPlannedSnapshot()->kin.joint_names();
            const int J = static_cast<int>(canon_names.size());
            auto make_drift = [&](int order, double dur, double v0, double v1, double a0, double a1) {
                planning::TrajectoryNative tr;
                tr.spline_order = order;
                tr.times = (Eigen::VectorXd(2) << 0.0, dur).finished();
                tr.positions.resize(2, J);
                tr.positions.row(0) = q_start.transpose();
                tr.positions.row(1) = q_start.transpose();
                tr.velocities = planning::RowMatrixXd::Zero(2, J);
                tr.accelerations = planning::RowMatrixXd::Zero(2, J);
                tr.velocities(0, 0) = v0;
                tr.velocities(1, 0) = v1;
                tr.accelerations(0, 0) = a0;
                tr.accelerations(1, 0) = a1;
                return tr;
            };
            const auto p_o5 = tmp_dir / "locked_drift_o5_40000s.gtraj.json";
            ASSERT_TRUE(WriteTrajectoryJsonFile(
                    p_o5.string(), make_drift(5, 40000.0, 0.0, 0.0, 9e-10, 9e-10),
                    bridge.GetRobotName(), canon_names, {}, &io_err)) << io_err;
            ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(p_o5.string(), &io_err)) << io_err;
            EXPECT_FALSE(importer.GetExecutionEligibility().inactive_joints_locked);
            EXPECT_FALSE(importer.IsTrajectoryExecutable());

            const auto p_o3 = tmp_dir / "locked_drift_o3_40000s.gtraj.json";
            ASSERT_TRUE(WriteTrajectoryJsonFile(
                    p_o3.string(), make_drift(3, 40000.0, 9e-10, -9e-10, 0.0, 0.0),
                    bridge.GetRobotName(), canon_names, {}, &io_err)) << io_err;
            ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(p_o3.string(), &io_err)) << io_err;
            EXPECT_FALSE(importer.GetExecutionEligibility().inactive_joints_locked);
            EXPECT_FALSE(importer.IsTrajectoryExecutable());
        }

        // Locking joint 6 (which stays stationary in a straight move? Check via RevalidateExecutionEligibility
        // with mismatched expected_locked_q on a truly constant joint).
        sub_cfg.selected_joint_names.assign(bridge.GetJointNames().begin(), bridge.GetJointNames().end() - 1);
        importer.SetConfig(sub_cfg);
        // Create a JSON where joint 6 is strictly constant, then revalidate against a mismatched expected_locked_q.
        Json const_j6 = exported_json;
        const double j6_val = const_j6["positions"][0][6].get<double>();
        for (std::size_t k = 0; k < const_j6["times"].size(); ++k) {
            const_j6["positions"][k][6] = j6_val;
            const_j6["velocities"][k][6] = 0.0;
            const_j6["accelerations"][k][6] = 0.0;
        }
        ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(
                write_json_file("const_j6.gtraj.json", const_j6).string(), &io_err)) << io_err;
        EXPECT_TRUE(importer.GetExecutionEligibility().inactive_joints_locked);
        EXPECT_TRUE(importer.IsTrajectoryExecutable());
        Eigen::VectorXd mismatched_q = q_start;
        mismatched_q(6) = j6_val + 0.1;
        const auto reval = importer.RevalidateExecutionEligibility(&mismatched_q);
        EXPECT_FALSE(reval.inactive_joints_locked);
        EXPECT_FALSE(reval.executable_in_mujoco);

        // Restore all joints active.
        importer.SetConfig(cfg);
    }

    // Gate 1: Out-of-bounds position -> imports as Stale (inspectable, not executable).
    {
        Json j = exported_json;
        j["positions"][1][0] = 100.0;
        ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(
                write_json_file("oob_pos.gtraj.json", j).string(), &io_err)) << io_err;
        EXPECT_EQ(importer.GetStatus(), MotionPlanningStatus::Stale);
        EXPECT_FALSE(importer.GetExecutionEligibility().dynamics_and_collision_ok);
        EXPECT_FALSE(importer.IsTrajectoryExecutable());
    }

    // Gate 1 + Snapshot staleness: Move obstacle into trajectory path -> previously valid trajectory
    // becomes non-executable on Revalidate AND fails Gate 1 when freshly imported onto colliding scene!
    ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(exported_path.string(), &io_err)) << io_err;
    ASSERT_TRUE(importer.IsTrajectoryExecutable());
    Affine3 collide_tf = obstacle->GetTransform();
    collide_tf.translation() = Vector3(0.01, 0.0, 0.30);
    ASSERT_TRUE(cmd_stack.Execute(
            std::make_unique<SetNode3DTransformCommand>(obstacle->GetInstanceId(), collide_tf, false)));
    importer.Update(root, panda, 1, cmd_stack.GetVersion(), false, 0.0);
    EXPECT_EQ(importer.GetStatus(), MotionPlanningStatus::Stale);
    EXPECT_FALSE(importer.IsTrajectoryExecutable());
    const auto stale_reval = importer.RevalidateExecutionEligibility();
    EXPECT_FALSE(stale_reval.snapshot_matches);
    EXPECT_FALSE(stale_reval.dynamics_and_collision_ok);
    EXPECT_FALSE(stale_reval.executable_in_mujoco);

    ASSERT_TRUE(importer.ImportTrajectoryFromJsonFile(exported_path.string(), &io_err)) << io_err;
    EXPECT_EQ(importer.GetStatus(), MotionPlanningStatus::Stale);
    EXPECT_FALSE(importer.GetExecutionEligibility().dynamics_and_collision_ok);
    EXPECT_FALSE(importer.IsTrajectoryExecutable());

    std::filesystem::remove_all(tmp_dir, ec);
    Object::Delete(root);
}

TEST(MotionPlanningSession, PushAndCaptureIKGhostRejectStaleConfiguredReferencesWithNamedDiagnostics) {
    ProjectSettings settings;
    Node* root = LoadPandaWorld(&settings);
    ASSERT_NE(root, nullptr);
    Robot3D* robot = FindFirstRobot(root);
    ASSERT_NE(robot, nullptr);

    PlanningSceneBridge bridge;
    InteractiveIKGhostSession ghost(&bridge);
    MotionPlanningSession planner(&bridge);
    planner.Update(root, robot, 1, 1, false);
    ASSERT_TRUE(bridge.IsReady()) << bridge.GetLastSyncError();

    const int default_ee_id = bridge.GetDefaultEndEffectorLinkId();
    ASSERT_GE(default_ee_id, 0);
    const std::string valid_ee = bridge.GetLinkNames().at(static_cast<std::size_t>(default_ee_id));
    ASSERT_FALSE(bridge.GetJointNames().empty());
    const std::string valid_joint = bridge.GetJointNames().front();

    const Eigen::VectorXd start_q = MakeSafePandaStart(bridge);
    Eigen::VectorXd goal_q = start_q;
    goal_q(0) += 0.2;
    planner.SetStartJointPositions(start_q);
    planner.SetGoalJointPositions(goal_q);

    // 1. Stale end-effector link must fail with named diagnostic without enabling a cold IK ghost.
    MotionPlanningConfig cfg = planner.GetConfig();
    cfg.end_effector_link = "stale_mount/tool_tip";
    cfg.use_all_joints = true;
    planner.SetConfig(cfg);

    std::string reason;
    EXPECT_FALSE(planner.PushGoalToIKGhost(&ghost, &reason));
    EXPECT_NE(reason.find("stale_mount/tool_tip"), std::string::npos) << reason;
    EXPECT_FALSE(ghost.IsEnabled());

    reason.clear();
    EXPECT_FALSE(planner.CaptureGoalFromIKGhost(ghost, &reason));
    EXPECT_NE(reason.find("stale_mount/tool_tip"), std::string::npos) << reason;

    // 2. Valid EE + partially stale selected_joint_names must fail with the stale joint name.
    cfg.end_effector_link = valid_ee;
    cfg.use_all_joints = false;
    cfg.selected_joint_names = {valid_joint, "stale_mount/jaw_joint"};
    planner.SetConfig(cfg);

    reason.clear();
    EXPECT_FALSE(planner.PushGoalToIKGhost(&ghost, &reason));
    EXPECT_NE(reason.find("stale_mount/jaw_joint"), std::string::npos) << reason;
    EXPECT_FALSE(ghost.IsEnabled());

    reason.clear();
    EXPECT_FALSE(planner.CaptureGoalFromIKGhost(ghost, &reason));
    EXPECT_NE(reason.find("stale_mount/jaw_joint"), std::string::npos) << reason;

    // 3. Empty selected_joint_names with use_all_joints=false must fail explicitly.
    cfg.selected_joint_names.clear();
    planner.SetConfig(cfg);
    reason.clear();
    EXPECT_FALSE(planner.PushGoalToIKGhost(&ghost, &reason));
    EXPECT_NE(reason.find("active joint"), std::string::npos) << reason;

    // 4. Valid EE + valid selected_joint_names succeeds for PushGoalToIKGhost and CaptureGoalFromIKGhost.
    cfg.selected_joint_names = {valid_joint};
    planner.SetConfig(cfg);
    reason.clear();
    ASSERT_TRUE(planner.PushGoalToIKGhost(&ghost, &reason)) << reason;
    EXPECT_TRUE(ghost.IsEnabled());

    ASSERT_TRUE(ghost.WaitForIdle(std::chrono::seconds(5)));
    ghost.Update(root, robot, 1, 1, false);
    if (ghost.GetDiagnostics().status == IKGhostStatus::Ok) {
        reason.clear();
        EXPECT_TRUE(planner.CaptureGoalFromIKGhost(ghost, &reason)) << reason;
    }

    Object::Delete(root);
}

#endif

} // namespace gobot
