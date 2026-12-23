/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/core/camera_types.hpp>
#include <gobot/core/config/project_setting.hpp>
#include <gobot/physics/physics_server.hpp>
#include <gobot/rendering/headless_render_context.hpp>
#include <gobot/rendering/render_product.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/rendering/scene_render_items.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/resources/box_shape_3d.hpp>
#include <gobot/scene/resources/joint_actuator_config.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/simulation/simulation_server.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace gobot {
namespace {

constexpr double kPoseTol = sizeof(RealType) == sizeof(double) ? 1.0e-6 : 1.0e-3;

Link3D* AddBoxLink(Node* parent,
                   const std::string& name,
                   const Vector3& local_pos,
                   const Vector3& half_extents,
                   RealType mass) {
    auto* link = Object::New<Link3D>();
    link->SetName(name);
    link->SetPosition(local_pos);
    link->SetMass(mass);
    link->SetInertiaDiagonal({0.02, 0.02, 0.02});

    auto* col = Object::New<CollisionShape3D>();
    col->SetName(name + "_col");
    auto box_shape = MakeRef<BoxShape3D>();
    box_shape->SetSize(half_extents * static_cast<RealType>(2.0));
    col->SetShape(box_shape);
    link->AddChild(col);

    auto* vis = Object::New<MeshInstance3D>();
    vis->SetName(name + "_vis");
    auto box_mesh = MakeRef<BoxMesh>();
    box_mesh->SetSize(half_extents * static_cast<RealType>(2.0));
    vis->SetMesh(box_mesh);
    link->AddChild(vis);

    parent->AddChild(link);
    return link;
}

Joint3D* AddRevoluteJoint(Node* parent,
                          const std::string& name,
                          const std::string& parent_link,
                          const std::string& child_link,
                          const Vector3& local_pos,
                          const Vector3& axis,
                          RealType kp = 30.0,
                          RealType kd = 2.0) {
    auto* joint = Object::New<Joint3D>();
    joint->SetName(name);
    joint->SetPosition(local_pos);
    joint->SetJointType(JointType::Revolute);
    joint->SetParentLink(parent_link);
    joint->SetChildLink(child_link);
    joint->SetAxis(axis);
    joint->SetLowerLimit(-2.0);
    joint->SetUpperLimit(2.0);
    joint->SetArmature(0.05);
    joint->SetDamping(1.0);
    joint->SetDriveMode(JointDriveMode::Position);
    joint->SetDriveStiffness(kp);
    joint->SetDriveDamping(kd);
    parent->AddChild(joint);
    return joint;
}

// Builds a reusable modular end-effector sub-robot carrying a wrist Camera3D named "wrist_camera".
Robot3D* MakeModularToolWithWristCamera(const std::string& name, Camera3D** out_camera) {
    auto* tool_robot = Object::New<Robot3D>();
    tool_robot->SetName(name);
    tool_robot->SetMode(RobotMode::Motion);

    auto* tool_body = AddBoxLink(tool_robot, "tool_body", {0.0, 0.0, 0.0}, {0.04, 0.04, 0.04}, 0.25);

    auto* wrist_cam = Object::New<Camera3D>();
    wrist_cam->SetName("wrist_camera");
    wrist_cam->SetPosition({0.0, 0.0, 0.06});
    wrist_cam->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    wrist_cam->SetPinholeIntrinsics(320, 240, 260.0, 260.0, 160.0, 120.0);
    wrist_cam->SetNear(0.02);
    wrist_cam->SetFar(20.0);
    tool_body->AddChild(wrist_cam);

    if (out_camera != nullptr) {
        *out_camera = wrist_cam;
    }
    return tool_robot;
}

struct DualArmCameraRig {
    SceneTree* tree{nullptr};
    Node3D* world_root{nullptr};
    Robot3D* robot{nullptr};
    Link3D* head_link{nullptr};
    Link3D* left_arm_link{nullptr};
    Link3D* right_arm_link{nullptr};
    Camera3D* world_overview{nullptr};
    Camera3D* head_stereo{nullptr};
    Camera3D* head_left{nullptr};
    Camera3D* head_right{nullptr};
    Camera3D* left_wrist_cam{nullptr};
    Camera3D* right_wrist_cam{nullptr};

    void Destroy() {
        if (tree != nullptr) {
            tree->Finalize();
            Object::Delete(tree);
            tree = nullptr;
        }
    }
};

DualArmCameraRig BuildDualArmCameraRig() {
    DualArmCameraRig rig;
    rig.tree = Object::New<SceneTree>();
    rig.tree->Initialize();

    rig.world_root = Object::New<Node3D>();
    rig.world_root->SetName("World");
    rig.tree->GetRoot()->AddChild(rig.world_root);

    rig.world_overview = Object::New<Camera3D>();
    rig.world_overview->SetName("world_overview");
    rig.world_overview->SetViewMatrix({2.0, -2.5, 1.5}, {0.0, 0.0, 0.6}, {0.0, 0.0, 1.0});
    rig.world_overview->SetResolution(640, 480);
    rig.world_overview->SetFrameId("world_overview_frame");
    rig.world_root->AddChild(rig.world_overview);

    // Target box in front of the robot.
    auto* target_box = Object::New<MeshInstance3D>();
    target_box->SetName("target_box");
    target_box->SetPosition({0.8, 0.0, 0.9});
    auto target_mesh = MakeRef<BoxMesh>();
    target_mesh->SetSize({0.3, 0.3, 0.3});
    target_box->SetMesh(target_mesh);
    rig.world_root->AddChild(target_box);

    rig.robot = Object::New<Robot3D>();
    rig.robot->SetName("DualRig");
    rig.robot->SetMode(RobotMode::Motion);
    rig.world_root->AddChild(rig.robot);

    auto* base_link = AddBoxLink(rig.robot, "base_link", {0.0, 0.0, 0.5}, {0.15, 0.15, 0.2}, 8.0);

    // Articulated head with single-node stereo camera + dual-node left/right stereo pair.
    auto* head_joint = AddRevoluteJoint(
            base_link, "head_yaw", "base_link", "head_link", {0.0, 0.0, 0.35}, Vector3::UnitZ());
    rig.head_link = AddBoxLink(head_joint, "head_link", {0.0, 0.0, 0.1}, {0.06, 0.06, 0.06}, 0.8);

    rig.head_stereo = Object::New<Camera3D>();
    rig.head_stereo->SetName("head_stereo");
    rig.head_stereo->SetPosition({0.08, 0.0, 0.02});
    rig.head_stereo->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    rig.head_stereo->SetPinholeIntrinsics(320, 240, 280.0, 280.0, 160.0, 120.0);
    rig.head_stereo->SetStereoBaseline(0.063);
    rig.head_stereo->SetFrameId("head_stereo_optical");
    rig.head_link->AddChild(rig.head_stereo);

    rig.head_left = Object::New<Camera3D>();
    rig.head_left->SetName("head_left");
    rig.head_left->SetPosition({0.08 - 0.0315, 0.0, 0.02});
    rig.head_left->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    rig.head_left->SetPinholeIntrinsics(320, 240, 280.0, 280.0, 160.0, 120.0);
    rig.head_left->SetFrameId("head_left_optical");
    rig.head_link->AddChild(rig.head_left);

    rig.head_right = Object::New<Camera3D>();
    rig.head_right->SetName("head_right");
    rig.head_right->SetPosition({0.08 + 0.0315, 0.0, 0.02});
    rig.head_right->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    rig.head_right->SetPinholeIntrinsics(320, 240, 280.0, 280.0, 160.0, 120.0);
    rig.head_right->SetFrameId("head_right_optical");
    rig.head_link->AddChild(rig.head_right);

    // Left arm + mounted modular tool carrying "wrist_camera".
    auto* left_joint = AddRevoluteJoint(
            base_link, "left_shoulder", "base_link", "left_arm_link", {0.0, 0.25, 0.1}, Vector3::UnitY());
    rig.left_arm_link = AddBoxLink(left_joint, "left_arm_link", {0.2, 0.0, 0.0}, {0.15, 0.04, 0.04}, 1.0);
    auto* left_mount = Object::New<Joint3D>();
    left_mount->SetName("left_tool");
    left_mount->SetJointType(JointType::Fixed);
    left_mount->SetParentLink("left_arm_link");
    left_mount->SetPosition({0.2, 0.0, 0.0});
    rig.left_arm_link->AddChild(left_mount);
    left_mount->AddChild(MakeModularToolWithWristCamera("ToolModule", &rig.left_wrist_cam));

    // Right arm + duplicated modular tool ALSO carrying "wrist_camera".
    auto* right_joint = AddRevoluteJoint(
            base_link, "right_shoulder", "base_link", "right_arm_link", {0.0, -0.25, 0.1}, Vector3::UnitY());
    rig.right_arm_link = AddBoxLink(right_joint, "right_arm_link", {0.2, 0.0, 0.0}, {0.15, 0.04, 0.04}, 1.0);
    auto* right_mount = Object::New<Joint3D>();
    right_mount->SetName("right_tool");
    right_mount->SetJointType(JointType::Fixed);
    right_mount->SetParentLink("right_arm_link");
    right_mount->SetPosition({0.2, 0.0, 0.0});
    rig.right_arm_link->AddChild(right_mount);
    right_mount->AddChild(MakeModularToolWithWristCamera("ToolModule", &rig.right_wrist_cam));

    return rig;
}

ObservationSceneSnapshot CaptureObsFromServer(const SimulationServer& server, std::size_t env_id = 0) {
    SimulationPoseSnapshot pose;
    std::string error;
    EXPECT_TRUE(server.CaptureSimulationPoseSnapshot(env_id, &pose, &error)) << error;
    return CaptureObservationSnapshotWithOverrides(
            pose.scene_root,
            pose.world_transform_overrides,
            pose.simulation_time,
            pose.simulation_tick,
            pose.simulation_epoch,
            pose.environment_id,
            pose.has_simulation_state,
            pose.environment_epoch);
}

} // namespace

TEST(TestCameraObservations, WristAndHeadCamerasFollowArticulatedRobotAndModularTools) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto render_server = std::make_unique<RenderServer>();
    DualArmCameraRig rig = BuildDualArmCameraRig();

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.005;
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.BuildWorldFromScene(rig.world_root)) << sim.GetLastError();

    const ObservationSceneSnapshot obs_initial = CaptureObsFromServer(sim, 0);
    ASSERT_EQ(obs_initial.cameras.size(), 6u);

    const CapturedCameraPose* lw0 = obs_initial.FindCameraById(rig.left_wrist_cam->GetInstanceId());
    const CapturedCameraPose* rw0 = obs_initial.FindCameraById(rig.right_wrist_cam->GetInstanceId());
    const CapturedCameraPose* ov0 = obs_initial.FindCameraById(rig.world_overview->GetInstanceId());
    const CapturedCameraPose* hd0 = obs_initial.FindCameraById(rig.head_stereo->GetInstanceId());
    ASSERT_NE(lw0, nullptr);
    ASSERT_NE(rw0, nullptr);
    ASSERT_NE(ov0, nullptr);
    ASSERT_NE(hd0, nullptr);
    // Both modular wrist cameras share node name "wrist_camera" but MUST have distinct canonical paths.
    EXPECT_EQ(lw0->name, "wrist_camera");
    EXPECT_EQ(rw0->name, "wrist_camera");
    EXPECT_NE(lw0->scene_path, rw0->scene_path);
    EXPECT_NE(lw0->frame_id, rw0->frame_id);

    // Command distinct targets for head yaw, left shoulder, and right shoulder.
    Ref<PhysicsWorld> world = sim.GetWorld();
    ASSERT_TRUE(world.IsValid());
    for (int step = 0; step < 60; ++step) {
        ASSERT_TRUE(world->SetJointControl("DualRig", "head_yaw", PhysicsJointControlMode::Position, 0.75));
        ASSERT_TRUE(world->SetJointControl("DualRig", "left_shoulder", PhysicsJointControlMode::Position, 0.65));
        ASSERT_TRUE(world->SetJointControl("DualRig", "right_shoulder", PhysicsJointControlMode::Position, -0.55));
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
    }

    const ObservationSceneSnapshot obs_moved = CaptureObsFromServer(sim, 0);
    EXPECT_TRUE(obs_moved.has_simulation_state);
    EXPECT_EQ(obs_moved.simulation_tick, 60u);
    EXPECT_NEAR(obs_moved.simulation_time, 60.0 * 0.005, 1.0e-5);
    EXPECT_EQ(obs_moved.environment_id, 0u);

    const CapturedCameraPose* lw1 = obs_moved.FindCameraById(rig.left_wrist_cam->GetInstanceId());
    const CapturedCameraPose* rw1 = obs_moved.FindCameraById(rig.right_wrist_cam->GetInstanceId());
    const CapturedCameraPose* ov1 = obs_moved.FindCameraById(rig.world_overview->GetInstanceId());
    const CapturedCameraPose* hd1 = obs_moved.FindCameraById(rig.head_stereo->GetInstanceId());
    ASSERT_NE(lw1, nullptr);
    ASSERT_NE(rw1, nullptr);
    ASSERT_NE(ov1, nullptr);
    ASSERT_NE(hd1, nullptr);

    // Moving robot cameras move significantly; world overview stays strictly stationary.
    EXPECT_GT((lw1->extrinsics.world_position - lw0->extrinsics.world_position).norm(), 0.05);
    EXPECT_GT((rw1->extrinsics.world_position - rw0->extrinsics.world_position).norm(), 0.05);
    EXPECT_GT((hd1->extrinsics.world_position - hd0->extrinsics.world_position).norm(), 0.02);
    EXPECT_TRUE(ov1->extrinsics.world_from_camera_gl.isApprox(ov0->extrinsics.world_from_camera_gl, 1.0e-6));

    // Left and right wrist cameras match the live scene tree synced from MuJoCo.
    EXPECT_TRUE(lw1->extrinsics.world_position.isApprox(
            rig.left_wrist_cam->GetCameraWorldPosition().cast<double>(), kPoseTol));
    EXPECT_TRUE(rw1->extrinsics.world_position.isApprox(
            rig.right_wrist_cam->GetCameraWorldPosition().cast<double>(), kPoseTol));

    // Render both wrist cameras from the SAME ObservationSceneSnapshot and check frame metadata.
    RenderProductDesc desc;
    desc.width = 16;
    desc.height = 12;
    desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth};
    desc.device = RenderDevice::Cpu;
    CameraSensor left_sensor(rig.left_wrist_cam, rig.world_root, desc);
    CameraSensor right_sensor(rig.right_wrist_cam, rig.world_root, desc);

    const auto left_frame = left_sensor.Capture(obs_moved);
    const auto right_frame = right_sensor.Capture(obs_moved);
    ASSERT_NE(left_frame, nullptr);
    ASSERT_NE(right_frame, nullptr);
    EXPECT_DOUBLE_EQ(left_frame->GetSimulationTime(), right_frame->GetSimulationTime());
    EXPECT_EQ(left_frame->GetSimulationTick(), 60u);
    EXPECT_EQ(right_frame->GetSimulationTick(), 60u);
    EXPECT_EQ(left_frame->GetEnvironmentId(), 0u);
    EXPECT_NE(left_frame->GetCameraPath(), right_frame->GetCameraPath());
    EXPECT_TRUE(left_frame->GetExtrinsics().world_position.isApprox(lw1->extrinsics.world_position, 1.0e-9));
    EXPECT_TRUE(right_frame->GetExtrinsics().world_position.isApprox(rw1->extrinsics.world_position, 1.0e-9));

    rig.Destroy();
}

TEST(TestCameraObservations, StereoCameraSynchronizedSingleAndDualNodeFromSingleSnapshot) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto render_server = std::make_unique<RenderServer>();
    DualArmCameraRig rig = BuildDualArmCameraRig();

    RenderProductDesc desc;
    desc.width = 32;
    desc.height = 24;
    desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth};
    desc.device = RenderDevice::Cpu;

    // Negative guards: monocular camera with zero baseline and identical dual pointers are rejected.
    EXPECT_THROW(StereoCameraSensor(rig.world_overview, rig.world_root, desc), std::invalid_argument);
    EXPECT_THROW(StereoCameraSensor(rig.head_left, rig.head_left, rig.world_root, desc), std::invalid_argument);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.005;
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.BuildWorldFromScene(rig.world_root)) << sim.GetLastError();

    for (int i = 0; i < 20; ++i) {
        ASSERT_TRUE(sim.GetWorld()->SetJointControl("DualRig", "head_yaw", PhysicsJointControlMode::Position, 0.45));
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
    }

    const ObservationSceneSnapshot obs = CaptureObsFromServer(sim, 0);

    // 1. Single-node symmetric stereo rig.
    StereoCameraSensor single_stereo(rig.head_stereo, rig.world_root, desc);
    const StereoCameraFrame single_frame = single_stereo.Capture(obs);
    ASSERT_NE(single_frame.left, nullptr);
    ASSERT_NE(single_frame.right, nullptr);
    EXPECT_DOUBLE_EQ(single_frame.left->GetSimulationTime(), single_frame.right->GetSimulationTime());
    EXPECT_EQ(single_frame.left->GetSimulationTick(), single_frame.right->GetSimulationTick());
    EXPECT_EQ(single_frame.left->GetSimulationEpoch(), single_frame.right->GetSimulationEpoch());
    EXPECT_EQ(single_frame.left->GetEnvironmentId(), single_frame.right->GetEnvironmentId());
    EXPECT_EQ(single_frame.left->GetStereoPairId(), single_frame.right->GetStereoPairId());
    EXPECT_EQ(single_frame.left->GetFrameId(), "head_stereo_optical/left");
    EXPECT_EQ(single_frame.right->GetFrameId(), "head_stereo_optical/right");
    EXPECT_NEAR(single_frame.baseline_m, 0.063, 1.0e-6);
    EXPECT_NEAR(single_frame.left_from_right_opencv(0, 3), 0.063, 1.0e-6);
    EXPECT_NEAR(single_frame.left_from_right_opencv(1, 3), 0.0, 1.0e-6);
    EXPECT_NEAR(single_frame.left_from_right_opencv(2, 3), 0.0, 1.0e-6);

    // 2. Dual-node independent stereo rig.
    StereoCameraSensor dual_stereo(rig.head_left, rig.head_right, rig.world_root, desc);
    const StereoCameraFrame dual_frame = dual_stereo.Capture(obs);
    ASSERT_NE(dual_frame.left, nullptr);
    ASSERT_NE(dual_frame.right, nullptr);
    EXPECT_DOUBLE_EQ(dual_frame.left->GetSimulationTime(), dual_frame.right->GetSimulationTime());
    EXPECT_EQ(dual_frame.left->GetSimulationTick(), 20u);
    EXPECT_EQ(dual_frame.left->GetFrameId(), "head_left_optical");
    EXPECT_EQ(dual_frame.right->GetFrameId(), "head_right_optical");
    EXPECT_NEAR(dual_frame.baseline_m, 0.063, 1.0e-5);
    EXPECT_NEAR(dual_frame.left_from_right_opencv(0, 3), 0.063, 1.0e-5);

    // Single-node symmetric eyes and dual-node eyes match the same world poses!
    EXPECT_TRUE(single_frame.left->GetExtrinsics().world_from_camera_gl.isApprox(
            dual_frame.left->GetExtrinsics().world_from_camera_gl, kPoseTol));
    EXPECT_TRUE(single_frame.right->GetExtrinsics().world_from_camera_gl.isApprox(
            dual_frame.right->GetExtrinsics().world_from_camera_gl, kPoseTol));

    rig.Destroy();
}

TEST(TestCameraObservations, MultiEnvironmentIsolationDoesNotMutateEnv0SceneTree) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto render_server = std::make_unique<RenderServer>();
    DualArmCameraRig rig = BuildDualArmCameraRig();

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.005;
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.BuildWorldFromScene(rig.world_root)) << sim.GetLastError();
    ASSERT_TRUE(sim.ConfigureEnvironmentBatch(2)) << sim.GetLastError();

    Ref<PhysicsWorld> world = sim.GetWorld();
    ASSERT_TRUE(world->SetEnvironmentJointControl(0, "DualRig", "left_shoulder", PhysicsJointControlMode::Position, 0.8));
    ASSERT_TRUE(world->SetEnvironmentJointControl(1, "DualRig", "left_shoulder", PhysicsJointControlMode::Position, -0.8));
    ASSERT_TRUE(sim.StepEnvironment(0, 15)) << sim.GetLastError();
    ASSERT_TRUE(sim.StepEnvironment(1, 35)) << sim.GetLastError();
    ASSERT_TRUE(sim.SyncSceneFromWorld()) << sim.GetLastError();

    const Vector3 env0_live_cam_pos_before = rig.left_wrist_cam->GetCameraWorldPosition();

    const ObservationSceneSnapshot obs0 = CaptureObsFromServer(sim, 0);
    const ObservationSceneSnapshot obs1 = CaptureObsFromServer(sim, 1);

    EXPECT_EQ(obs0.environment_id, 0u);
    EXPECT_EQ(obs1.environment_id, 1u);
    EXPECT_EQ(obs0.simulation_tick, 15u);
    EXPECT_EQ(obs1.simulation_tick, 35u);
    EXPECT_NEAR(obs0.simulation_time, 15.0 * 0.005, 1.0e-5);
    EXPECT_NEAR(obs1.simulation_time, 35.0 * 0.005, 1.0e-5);

    const CapturedCameraPose* cam0 = obs0.FindCameraById(rig.left_wrist_cam->GetInstanceId());
    const CapturedCameraPose* cam1 = obs1.FindCameraById(rig.left_wrist_cam->GetInstanceId());
    ASSERT_NE(cam0, nullptr);
    ASSERT_NE(cam1, nullptr);
    EXPECT_GT((cam0->extrinsics.world_position - cam1->extrinsics.world_position).norm(), 0.10);
    EXPECT_NE(obs0.render_scene.fingerprints.transforms, obs1.render_scene.fingerprints.transforms);

    // Capturing environment 1 MUST NOT mutate env 0's live scene tree!
    EXPECT_TRUE(rig.left_wrist_cam->GetCameraWorldPosition().isApprox(
            env0_live_cam_pos_before, static_cast<RealType>(1.0e-6)));

    // Out-of-range environment index fails closed.
    SimulationPoseSnapshot bad_pose;
    std::string err;
    EXPECT_FALSE(sim.CaptureSimulationPoseSnapshot(2, &bad_pose, &err));
    EXPECT_FALSE(err.empty());

    rig.Destroy();
}

TEST(TestCameraObservations, DecoupledSnapshotRenderingNeverBlocksAsyncPhysicsAndPreservesFrozenState) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto render_server = std::make_unique<RenderServer>();
    DualArmCameraRig rig = BuildDualArmCameraRig();

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.005;
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.SetAsyncSteppingEnabled(true)) << sim.GetLastError();
    ASSERT_TRUE(sim.BuildWorldFromScene(rig.world_root)) << sim.GetLastError();
    sim.SetPaused(false);

    auto advance_async_ticks = [&](std::uint64_t target_ticks, RealType shoulder_target) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (sim.GetFrameCount() < target_ticks) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "async physics worker timed out";
            sim.GetWorld()->SetJointControl("DualRig", "left_shoulder", PhysicsJointControlMode::Position, shoulder_target);
            sim.AdvanceRealtime(settings.fixed_time_step);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_TRUE(sim.SyncSceneFromWorld());
    };

    // Reach T0 = 15 ticks and capture immutable ObservationSceneSnapshot.
    advance_async_ticks(15, 0.5);
    const auto obs_t0 = std::make_shared<const ObservationSceneSnapshot>(CaptureObsFromServer(sim, 0));
    ASSERT_GE(obs_t0->simulation_tick, 15u);
    const std::uint64_t t0_tick = obs_t0->simulation_tick;
    const double t0_time = obs_t0->simulation_time;
    const CapturedCameraPose* lw_t0 = obs_t0->FindCameraById(rig.left_wrist_cam->GetInstanceId());
    ASSERT_NE(lw_t0, nullptr);
    const Vector3d lw_pos_t0 = lw_t0->extrinsics.world_position;

    // Simulate a slow render consumer holding obs_t0 behind a gate while async physics continues.
    std::promise<void> render_gate;
    std::shared_future<void> gate_future = render_gate.get_future().share();
    std::atomic<bool> consumer_waiting{false};
    std::future<std::uint64_t> slow_consumer = std::async(std::launch::async, [obs_t0, gate_future, &consumer_waiting]() {
        consumer_waiting.store(true);
        gate_future.wait();
        return obs_t0->simulation_tick;
    });

    while (!consumer_waiting.load()) {
        std::this_thread::yield();
    }

    // Physics continues stepping to T1 >= T0 + 35 with an opposite target WITHOUT waiting for render_gate!
    advance_async_ticks(t0_tick + 35, -0.75);
    const ObservationSceneSnapshot obs_t1 = CaptureObsFromServer(sim, 0);
    ASSERT_GE(obs_t1.simulation_tick, t0_tick + 35);
    const CapturedCameraPose* lw_t1 = obs_t1.FindCameraById(rig.left_wrist_cam->GetInstanceId());
    ASSERT_NE(lw_t1, nullptr);
    EXPECT_GT((lw_t1->extrinsics.world_position - lw_pos_t0).norm(), 0.08);

    // Release consumer and render the frozen T0 snapshot on the render thread after T1 has mutated the scene!
    render_gate.set_value();
    EXPECT_EQ(slow_consumer.get(), t0_tick);

    RenderProductDesc desc;
    desc.width = 16;
    desc.height = 12;
    desc.outputs = {RenderOutputType::Rgb};
    desc.device = RenderDevice::Cpu;
    CameraSensor wrist_sensor(rig.left_wrist_cam, rig.world_root, desc);
    StereoCameraSensor head_stereo(rig.head_stereo, rig.world_root, desc);

    const auto wrist_frame_t0 = wrist_sensor.Capture(*obs_t0);
    const StereoCameraFrame stereo_frame_t0 = head_stereo.Capture(*obs_t0);

    // Rendered T0 frames preserve frozen T0 simulation time, tick, and poses even after live scene is at T1.
    EXPECT_EQ(wrist_frame_t0->GetSimulationTick(), t0_tick);
    EXPECT_DOUBLE_EQ(wrist_frame_t0->GetSimulationTime(), t0_time);
    EXPECT_TRUE(wrist_frame_t0->GetExtrinsics().world_position.isApprox(lw_pos_t0, 1.0e-9));
    EXPECT_EQ(stereo_frame_t0.left->GetSimulationTick(), t0_tick);
    EXPECT_EQ(stereo_frame_t0.right->GetSimulationTick(), t0_tick);
    EXPECT_DOUBLE_EQ(stereo_frame_t0.left->GetSimulationTime(), t0_time);
    EXPECT_DOUBLE_EQ(stereo_frame_t0.right->GetSimulationTime(), t0_time);

    sim.ClearWorld();
    rig.Destroy();
}

TEST(TestCameraObservations, HeadlessEglPixelAccurateOffCenterPinholeStereoDisparityAndMovingWrist) {
    HeadlessRenderContext context;
    if (!context.Initialize()) {
        GTEST_SKIP() << "Headless EGL unavailable: " << context.GetLastError();
    }

    auto compute_foreground_centroid = [](const RenderFrame& frame, double* out_u, double* out_v) -> int {
        const auto inst_buf = frame.Get(RenderOutputType::InstanceId);
        EXPECT_NE(inst_buf, nullptr);
        const int w = inst_buf->GetWidth();
        const int h = inst_buf->GetHeight();
        const auto* ids = static_cast<const std::uint32_t*>(inst_buf->GetData());
        double sum_u = 0.0;
        double sum_v = 0.0;
        int count = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                if (ids[y * w + x] != 0u) {
                    sum_u += static_cast<double>(x) + 0.5;
                    sum_v += static_cast<double>(y) + 0.5;
                    ++count;
                }
            }
        }
        if (count > 0) {
            *out_u = sum_u / static_cast<double>(count);
            *out_v = sum_v / static_cast<double>(count);
        }
        return count;
    };

    // 1. Off-center calibrated pinhole (cx=44, cy=22 on 64x48) + OpenCV optical frame.
    {
        auto* root = Object::New<Node3D>();
        root->SetName("OffCenterScene");
        auto* box = Object::New<MeshInstance3D>();
        box->SetName("box");
        box->SetPosition({0.0, 0.0, 2.0}); // Directly along OpenCV +Z at Z=2.0m (front face at Z=1.8m)
        auto mesh = MakeRef<BoxMesh>();
        mesh->SetSize({0.4, 0.4, 0.4});
        box->SetMesh(mesh);
        root->AddChild(box);

        auto* cam = Object::New<Camera3D>();
        cam->SetName("calibrated_cv");
        cam->SetOpticalFrame(CameraOpticalFrame::OpenCV);
        cam->SetPinholeIntrinsics(64, 48, 50.0, 50.0, 44.0, 22.0);
        cam->SetNear(0.05);
        cam->SetFar(20.0);
        root->AddChild(cam);

        RenderProductDesc desc;
        desc.width = 64;
        desc.height = 48;
        desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::InstanceId};
        desc.device = RenderDevice::Cpu;
        CameraSensor sensor(cam, root, desc);
        const auto frame = sensor.Capture();
        ASSERT_NE(frame, nullptr);

        double u = 0.0;
        double v = 0.0;
        const int fg = compute_foreground_centroid(*frame, &u, &v);
        ASSERT_GT(fg, 20);
        EXPECT_NEAR(u, 44.0, 0.75);
        EXPECT_NEAR(v, 22.0, 0.75);

        const auto depth_buf = frame->Get(RenderOutputType::LinearDepth);
        const auto* depth = static_cast<const float*>(depth_buf->GetData());
        EXPECT_NEAR(depth[22 * 64 + 44], 1.8f, 2.0e-3f);

        Object::Delete(root);
    }

    // 2. Synchronized stereo disparity pixel test: u_L - u_R == fx * baseline / Z_face.
    {
        auto* root = Object::New<Node3D>();
        root->SetName("StereoScene");
        auto* box = Object::New<MeshInstance3D>();
        box->SetName("stereo_target");
        box->SetPosition({0.0, 0.0, 2.0}); // Front face at Z_face = 1.8m
        auto mesh = MakeRef<BoxMesh>();
        mesh->SetSize({0.4, 0.4, 0.4});
        box->SetMesh(mesh);
        root->AddChild(box);

        auto* stereo_cam = Object::New<Camera3D>();
        stereo_cam->SetName("stereo_head");
        stereo_cam->SetOpticalFrame(CameraOpticalFrame::OpenCV);
        stereo_cam->SetPinholeIntrinsics(128, 96, 80.0, 80.0, 64.0, 48.0);
        stereo_cam->SetStereoBaseline(0.20);
        stereo_cam->SetNear(0.05);
        stereo_cam->SetFar(20.0);
        root->AddChild(stereo_cam);

        RenderProductDesc desc;
        desc.width = 128;
        desc.height = 96;
        desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::InstanceId};
        desc.device = RenderDevice::Cpu;
        StereoCameraSensor stereo(stereo_cam, root, desc);
        const ObservationSceneSnapshot snap = CaptureObservationSnapshot(root, 1.25, 250, 1, 0, true);
        const StereoCameraFrame frame = stereo.Capture(snap);
        ASSERT_NE(frame.left, nullptr);
        ASSERT_NE(frame.right, nullptr);
        EXPECT_DOUBLE_EQ(frame.left->GetSimulationTime(), 1.25);
        EXPECT_DOUBLE_EQ(frame.right->GetSimulationTime(), 1.25);

        double u_l = 0.0, v_l = 0.0, u_r = 0.0, v_r = 0.0;
        ASSERT_GT(compute_foreground_centroid(*frame.left, &u_l, &v_l), 50);
        ASSERT_GT(compute_foreground_centroid(*frame.right, &u_r, &v_r), 50);

        const double expected_disparity = 80.0 * 0.20 / 1.8; // 8.889 px
        EXPECT_NEAR(u_l - u_r, expected_disparity, 0.75);
        EXPECT_NEAR(v_l, v_r, 0.5);

        Object::Delete(root);
    }

    // 3. Moving wrist camera mounted on an articulated MuJoCo arm visibly shifts rendered pixels.
    if (PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        auto* tree = Object::New<SceneTree>();
        tree->Initialize();
        auto* root = Object::New<Node3D>();
        root->SetName("WristEglScene");
        tree->GetRoot()->AddChild(root);

        auto* target = Object::New<MeshInstance3D>();
        target->SetName("visual_target");
        target->SetPosition({0.0, 0.0, 2.0});
        auto tmesh = MakeRef<BoxMesh>();
        tmesh->SetSize({0.45, 0.45, 0.45});
        target->SetMesh(tmesh);
        root->AddChild(target);

        auto* robot = Object::New<Robot3D>();
        robot->SetName("PanBot");
        robot->SetMode(RobotMode::Motion);
        root->AddChild(robot);
        auto* base = AddBoxLink(robot, "base", {0.0, 0.0, -0.5}, {0.1, 0.1, 0.1}, 5.0);
        auto* yaw_joint = AddRevoluteJoint(base, "pan_joint", "base", "wrist", {0.0, 0.0, 0.5}, Vector3::UnitY());
        auto* wrist = AddBoxLink(yaw_joint, "wrist", {0.0, 0.0, 0.0}, {0.04, 0.04, 0.04}, 0.5);
        auto* wrist_cam = Object::New<Camera3D>();
        wrist_cam->SetName("wrist_cam");
        wrist_cam->SetPosition({0.0, 0.0, 0.1});
        wrist_cam->SetOpticalFrame(CameraOpticalFrame::OpenCV);
        wrist_cam->SetPinholeIntrinsics(96, 72, 70.0, 70.0, 48.0, 36.0);
        wrist_cam->SetNear(0.05);
        wrist_cam->SetFar(20.0);
        wrist->AddChild(wrist_cam);

        SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
        PhysicsWorldSettings settings;
        settings.fixed_time_step = 0.005;
        sim.SetPhysicsWorldSettings(settings);
        ASSERT_TRUE(sim.BuildWorldFromScene(root)) << sim.GetLastError();

        RenderProductDesc desc;
        desc.width = 96;
        desc.height = 72;
        desc.outputs = {RenderOutputType::Rgb, RenderOutputType::InstanceId};
        desc.device = RenderDevice::Cpu;
        CameraSensor sensor(wrist_cam, root, desc);

        const auto f0 = sensor.Capture(CaptureObsFromServer(sim, 0));
        double u0 = 0.0, v0 = 0.0;
        ASSERT_GT(compute_foreground_centroid(*f0, &u0, &v0), 30);

        for (int i = 0; i < 40; ++i) {
            ASSERT_TRUE(sim.GetWorld()->SetJointControl("PanBot", "pan_joint", PhysicsJointControlMode::Position, 0.25));
            ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        }
        const auto f1 = sensor.Capture(CaptureObsFromServer(sim, 0));
        double u1 = 0.0, v1 = 0.0;
        ASSERT_GT(compute_foreground_centroid(*f1, &u1, &v1), 30);

        // Rotating +Y pans the camera's +Z optical axis toward +X, shifting the static target left (-u).
        EXPECT_LT(u1, u0 - 8.0);
        EXPECT_NEAR(v1, v0, 1.5);

        tree->Finalize();
        Object::Delete(tree);
    }
}

TEST(TestCameraObservations, SnapshotMissingCameraFailsClosedAndFrozenSnapshotIgnoresLiveMutations) {
    auto render_server = std::make_unique<RenderServer>();

    auto* world_root = Object::New<Node3D>();
    world_root->SetName("World");

    auto* in_snapshot_cam = Object::New<Camera3D>();
    in_snapshot_cam->SetName("in_snapshot_cam");
    in_snapshot_cam->SetPosition({0.2, -0.3, 1.1});
    in_snapshot_cam->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    in_snapshot_cam->SetPinholeIntrinsics(64, 48, 80.0, 82.0, 32.0, 24.0);
    in_snapshot_cam->SetStereoBaseline(0.10);
    in_snapshot_cam->SetFrameId("orig_cam_frame");
    world_root->AddChild(in_snapshot_cam);

    auto* stereo_left = Object::New<Camera3D>();
    stereo_left->SetName("stereo_left");
    stereo_left->SetPosition({-0.05, 0.0, 1.0});
    stereo_left->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    stereo_left->SetPinholeIntrinsics(64, 48, 80.0, 80.0, 32.0, 24.0);
    stereo_left->SetFrameId("orig_left");
    world_root->AddChild(stereo_left);

    auto* stereo_right = Object::New<Camera3D>();
    stereo_right->SetName("stereo_right");
    stereo_right->SetPosition({0.05, 0.0, 1.0});
    stereo_right->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    stereo_right->SetPinholeIntrinsics(64, 48, 80.0, 80.0, 32.0, 24.0);
    stereo_right->SetFrameId("orig_right");
    world_root->AddChild(stereo_right);

    // Standalone cameras NOT parented under world_root (absent from snapshot).
    auto* detached_cam = Object::New<Camera3D>();
    detached_cam->SetName("detached_cam");
    detached_cam->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    detached_cam->SetPinholeIntrinsics(64, 48, 80.0, 80.0, 32.0, 24.0);
    detached_cam->SetStereoBaseline(0.12);

    auto* detached_right = Object::New<Camera3D>();
    detached_right->SetName("detached_right");
    detached_right->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    detached_right->SetPinholeIntrinsics(64, 48, 80.0, 80.0, 32.0, 24.0);

    const ObservationSceneSnapshot snap =
            CaptureObservationSnapshot(world_root, 0.5, 42, 3, 1, true, 7);

    RenderProductDesc desc;
    desc.width = 64;
    desc.height = 48;
    desc.outputs = {RenderOutputType::Rgb};
    desc.device = RenderDevice::Cpu;

    // 1. Explicit snapshot MUST fail closed when camera is missing (monocular, single stereo, dual stereo).
    CameraSensor detached_mono(detached_cam, world_root, desc);
    EXPECT_THROW((void)detached_mono.Capture(snap), std::runtime_error);
    // Live zero-arg Capture() still supports detached standalone cameras for legacy callers.
    ASSERT_NE(detached_mono.Capture(), nullptr);

    StereoCameraSensor detached_single_stereo(detached_cam, world_root, desc);
    EXPECT_THROW((void)detached_single_stereo.Capture(snap), std::runtime_error);

    StereoCameraSensor missing_right_stereo(stereo_left, detached_right, world_root, desc);
    EXPECT_THROW((void)missing_right_stereo.Capture(snap), std::runtime_error);

    StereoCameraSensor missing_left_stereo(detached_cam, stereo_right, world_root, desc);
    EXPECT_THROW((void)missing_left_stereo.Capture(snap), std::runtime_error);

    // 2. Repeated renders from the same snapshot ignore subsequent live camera mutations.
    CameraSensor mono_sensor(in_snapshot_cam, world_root, desc);
    StereoCameraSensor single_stereo_sensor(in_snapshot_cam, world_root, desc);
    StereoCameraSensor dual_stereo_sensor(stereo_left, stereo_right, world_root, desc);

    const auto mono_before = mono_sensor.Capture(snap);
    const StereoCameraFrame single_before = single_stereo_sensor.Capture(snap);
    const StereoCameraFrame dual_before = dual_stereo_sensor.Capture(snap);

    // Mutate live pose, intrinsics, stereo baseline, and frame_id AFTER capturing snap.
    in_snapshot_cam->SetPosition({5.0, -3.0, 2.0});
    in_snapshot_cam->SetPinholeIntrinsics(64, 48, 150.0, 160.0, 12.0, 36.0);
    in_snapshot_cam->SetStereoBaseline(0.45);
    in_snapshot_cam->SetFrameId("mutated_cam_frame");
    stereo_left->SetPosition({-2.0, 4.0, 0.0});
    stereo_left->SetPinholeIntrinsics(64, 48, 200.0, 200.0, 10.0, 10.0);
    stereo_right->SetPosition({2.0, 4.0, 0.0});
    stereo_right->SetPinholeIntrinsics(64, 48, 200.0, 200.0, 50.0, 10.0);

    const auto mono_after = mono_sensor.Capture(snap);
    const StereoCameraFrame single_after = single_stereo_sensor.Capture(snap);
    const StereoCameraFrame dual_after = dual_stereo_sensor.Capture(snap);

    EXPECT_DOUBLE_EQ(mono_after->GetIntrinsics().fx, 80.0);
    EXPECT_DOUBLE_EQ(mono_after->GetIntrinsics().fy, 82.0);
    EXPECT_DOUBLE_EQ(mono_after->GetIntrinsics().cx, 32.0);
    EXPECT_DOUBLE_EQ(mono_after->GetIntrinsics().cy, 24.0);
    EXPECT_NEAR(mono_after->GetStereoBaseline(), 0.10, 1.0e-6);
    EXPECT_DOUBLE_EQ(mono_after->GetStereoBaseline(), mono_before->GetStereoBaseline());
    EXPECT_EQ(mono_after->GetFrameId(), "orig_cam_frame");
    EXPECT_EQ(mono_after->GetEnvironmentEpoch(), 7u);
    EXPECT_EQ(mono_after->GetSimulationEpoch(), 3u);
    EXPECT_TRUE(mono_after->GetExtrinsics().world_from_camera_gl.isApprox(
            mono_before->GetExtrinsics().world_from_camera_gl, 1.0e-12));

    EXPECT_NEAR(single_after.baseline_m, 0.10, 1.0e-6);
    EXPECT_DOUBLE_EQ(single_after.baseline_m, single_before.baseline_m);
    EXPECT_EQ(single_after.environment_epoch, 7u);
    EXPECT_DOUBLE_EQ(single_after.left->GetIntrinsics().fx, 80.0);
    EXPECT_DOUBLE_EQ(single_after.right->GetIntrinsics().fx, 80.0);
    EXPECT_EQ(single_after.left->GetFrameId(), "orig_cam_frame/left");
    EXPECT_TRUE(single_after.left->GetExtrinsics().world_from_camera_gl.isApprox(
            single_before.left->GetExtrinsics().world_from_camera_gl, 1.0e-12));
    EXPECT_TRUE(single_after.right->GetExtrinsics().world_from_camera_gl.isApprox(
            single_before.right->GetExtrinsics().world_from_camera_gl, 1.0e-12));

    EXPECT_NEAR(dual_after.baseline_m, dual_before.baseline_m, 1.0e-12);
    EXPECT_EQ(dual_after.environment_epoch, 7u);
    EXPECT_DOUBLE_EQ(dual_after.left->GetIntrinsics().fx, 80.0);
    EXPECT_DOUBLE_EQ(dual_after.right->GetIntrinsics().fx, 80.0);
    EXPECT_TRUE(dual_after.left->GetExtrinsics().world_from_camera_gl.isApprox(
            dual_before.left->GetExtrinsics().world_from_camera_gl, 1.0e-12));
    EXPECT_TRUE(dual_after.right->GetExtrinsics().world_from_camera_gl.isApprox(
            dual_before.right->GetExtrinsics().world_from_camera_gl, 1.0e-12));

    Object::Delete(detached_cam);
    Object::Delete(detached_right);
    Object::Delete(world_root);
}

TEST(TestCameraObservations, EnvironmentEpochMonotonicAcrossPerEnvResetCheckpointRestoreAndBatchStep) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    auto render_server = std::make_unique<RenderServer>();
    DualArmCameraRig rig = BuildDualArmCameraRig();

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = 0.002;
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.BuildWorldFromScene(rig.world_root)) << sim.GetLastError();
    ASSERT_TRUE(sim.ConfigureEnvironmentBatch(2)) << sim.GetLastError();

    Ref<PhysicsWorld> world = sim.GetWorld();
    ASSERT_TRUE(world.IsValid());

    const std::uint64_t initial_sim_epoch = sim.GetSessionClockEpoch();
    const std::uint64_t initial_env0_epoch = sim.GetEnvironmentEpoch(0);
    const std::uint64_t initial_env1_epoch = sim.GetEnvironmentEpoch(1);
    EXPECT_GE(initial_env0_epoch, 1u);
    EXPECT_GE(initial_env1_epoch, 1u);

    // 1. Batch step advances ticks/times without altering environment_epoch or simulation_epoch.
    ASSERT_TRUE(world->SetEnvironmentJointControl(0, "DualRig", "left_shoulder", PhysicsJointControlMode::Position, 0.4));
    ASSERT_TRUE(world->SetEnvironmentJointControl(1, "DualRig", "left_shoulder", PhysicsJointControlMode::Position, 0.8));
    ASSERT_TRUE(sim.StepEnvironmentBatch(20)) << sim.GetLastError();

    const ObservationSceneSnapshot batch_env0 = CaptureObsFromServer(sim, 0);
    const ObservationSceneSnapshot batch_env1 = CaptureObsFromServer(sim, 1);
    EXPECT_EQ(batch_env0.simulation_tick, 20u);
    EXPECT_EQ(batch_env1.simulation_tick, 20u);
    EXPECT_EQ(batch_env0.simulation_epoch, initial_sim_epoch);
    EXPECT_EQ(batch_env1.simulation_epoch, initial_sim_epoch);
    EXPECT_EQ(batch_env0.environment_epoch, initial_env0_epoch);
    EXPECT_EQ(batch_env1.environment_epoch, initial_env1_epoch);

    // 2. Per-environment ResetEnvironment(1): opposite trajectories reaching the exact same
    //    (environment_id=1, simulation_epoch, tick=90, simulation_time=0.18s) MUST have distinct environment_epoch,
    //    while env 0's epoch and global simulation_epoch remain unchanged.
    ASSERT_TRUE(sim.StepEnvironment(1, 70)) << sim.GetLastError();
    const ObservationSceneSnapshot env1_round1 = CaptureObsFromServer(sim, 1);
    EXPECT_EQ(env1_round1.environment_id, 1u);
    EXPECT_EQ(env1_round1.simulation_tick, 90u);
    EXPECT_NEAR(env1_round1.simulation_time, 0.18, 1.0e-5);
    EXPECT_EQ(env1_round1.simulation_epoch, initial_sim_epoch);
    EXPECT_EQ(env1_round1.environment_epoch, initial_env1_epoch);
    const Vector3d cam1_round1 =
            env1_round1.FindCameraById(rig.left_wrist_cam->GetInstanceId())->extrinsics.world_position;

    ASSERT_TRUE(sim.ResetEnvironment(1)) << sim.GetLastError();
    EXPECT_EQ(sim.GetSessionClockEpoch(), initial_sim_epoch);
    EXPECT_EQ(sim.GetEnvironmentEpoch(0), initial_env0_epoch);
    EXPECT_GT(sim.GetEnvironmentEpoch(1), initial_env1_epoch);

    ASSERT_TRUE(world->SetEnvironmentJointControl(1, "DualRig", "left_shoulder", PhysicsJointControlMode::Position, -0.8));
    ASSERT_TRUE(sim.StepEnvironment(1, 90)) << sim.GetLastError();
    const ObservationSceneSnapshot env1_round2 = CaptureObsFromServer(sim, 1);
    const ObservationSceneSnapshot env0_still = CaptureObsFromServer(sim, 0);
    EXPECT_EQ(env1_round2.environment_id, 1u);
    EXPECT_EQ(env1_round2.simulation_tick, 90u);
    EXPECT_NEAR(env1_round2.simulation_time, 0.18, 1.0e-5);
    EXPECT_DOUBLE_EQ(env1_round2.simulation_time, env1_round1.simulation_time);
    EXPECT_EQ(env1_round2.simulation_epoch, initial_sim_epoch);
    EXPECT_GT(env1_round2.environment_epoch, env1_round1.environment_epoch);
    EXPECT_EQ(env0_still.simulation_tick, 20u);
    EXPECT_EQ(env0_still.environment_epoch, initial_env0_epoch);
    const Vector3d cam1_round2 =
            env1_round2.FindCameraById(rig.left_wrist_cam->GetInstanceId())->extrinsics.world_position;
    EXPECT_GT((cam1_round1 - cam1_round2).norm(), 0.05);

    // Confirm RenderFrame and StereoCameraFrame propagate environment_epoch faithfully.
    RenderProductDesc desc;
    desc.width = 16;
    desc.height = 12;
    desc.outputs = {RenderOutputType::Rgb};
    desc.device = RenderDevice::Cpu;
    CameraSensor wrist_sensor(rig.left_wrist_cam, rig.world_root, desc);
    StereoCameraSensor head_stereo(rig.head_stereo, rig.world_root, desc);
    const auto f_r1 = wrist_sensor.Capture(env1_round1);
    const auto f_r2 = wrist_sensor.Capture(env1_round2);
    const StereoCameraFrame s_r2 = head_stereo.Capture(env1_round2);
    EXPECT_EQ(f_r1->GetEnvironmentEpoch(), env1_round1.environment_epoch);
    EXPECT_EQ(f_r2->GetEnvironmentEpoch(), env1_round2.environment_epoch);
    EXPECT_GT(f_r2->GetEnvironmentEpoch(), f_r1->GetEnvironmentEpoch());
    EXPECT_EQ(s_r2.environment_epoch, env1_round2.environment_epoch);
    EXPECT_EQ(s_r2.left->GetEnvironmentEpoch(), env1_round2.environment_epoch);
    EXPECT_EQ(s_r2.right->GetEnvironmentEpoch(), env1_round2.environment_epoch);

    // 3. Checkpoint save -> step (+target) -> checkpoint restore -> step (-target):
    //    restores per-env ticks/times while monotonically advancing simulation_epoch AND every environment_epoch.
    ASSERT_TRUE(sim.RequestCheckpoint()) << sim.GetLastError();
    const SimulationCheckpoint checkpoint = sim.GetCompletedCheckpoint();
    ASSERT_TRUE(checkpoint.physics.IsValid());

    const std::uint64_t env0_epoch_pre_restore = sim.GetEnvironmentEpoch(0);
    const std::uint64_t env1_epoch_pre_restore = sim.GetEnvironmentEpoch(1);

    ASSERT_TRUE(world->SetEnvironmentJointControl(1, "DualRig", "left_shoulder", PhysicsJointControlMode::Position, 0.9));
    ASSERT_TRUE(sim.StepEnvironmentBatch(30)) << sim.GetLastError();
    const ObservationSceneSnapshot pre_restore_env1 = CaptureObsFromServer(sim, 1);
    EXPECT_EQ(pre_restore_env1.simulation_tick, 120u);
    EXPECT_EQ(pre_restore_env1.environment_epoch, env1_epoch_pre_restore);
    const Vector3d cam1_pre_restore =
            pre_restore_env1.FindCameraById(rig.left_wrist_cam->GetInstanceId())->extrinsics.world_position;

    ASSERT_TRUE(sim.RequestRestoreCheckpoint(checkpoint)) << sim.GetLastError();
    EXPECT_GT(sim.GetSessionClockEpoch(), initial_sim_epoch);
    EXPECT_GT(sim.GetEnvironmentEpoch(0), env0_epoch_pre_restore);
    EXPECT_GT(sim.GetEnvironmentEpoch(1), env1_epoch_pre_restore);

    const ObservationSceneSnapshot restored_env0 = CaptureObsFromServer(sim, 0);
    const ObservationSceneSnapshot restored_env1 = CaptureObsFromServer(sim, 1);
    EXPECT_EQ(restored_env0.simulation_tick, 20u);
    EXPECT_EQ(restored_env1.simulation_tick, 90u);
    EXPECT_GT(restored_env0.environment_epoch, env0_epoch_pre_restore);
    EXPECT_GT(restored_env1.environment_epoch, env1_epoch_pre_restore);

    ASSERT_TRUE(world->SetEnvironmentJointControl(1, "DualRig", "left_shoulder", PhysicsJointControlMode::Position, -0.9));
    ASSERT_TRUE(sim.StepEnvironmentBatch(30)) << sim.GetLastError();
    const ObservationSceneSnapshot post_restore_env1 = CaptureObsFromServer(sim, 1);
    EXPECT_EQ(post_restore_env1.simulation_tick, 120u);
    EXPECT_GT(post_restore_env1.simulation_epoch, pre_restore_env1.simulation_epoch);
    EXPECT_GT(post_restore_env1.environment_epoch, pre_restore_env1.environment_epoch);
    const Vector3d cam1_post_restore =
            post_restore_env1.FindCameraById(rig.left_wrist_cam->GetInstanceId())->extrinsics.world_position;
    EXPECT_GT((cam1_pre_restore - cam1_post_restore).norm(), 0.02);

    rig.Destroy();
}

} // namespace gobot
