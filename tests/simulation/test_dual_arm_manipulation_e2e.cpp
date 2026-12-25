/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/core/camera_types.hpp>
#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/io/resource_format_scene.hpp>
#include <gobot/core/io/resource_loader.hpp>
#include <gobot/core/io/resource_saver.hpp>
#include <gobot/physics/physics_server.hpp>
#include <gobot/rendering/headless_render_context.hpp>
#include <gobot/rendering/render_product.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/rendering/scene_render_items.hpp>
#include <gobot/scene/attachment_pad_3d.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/resources/box_shape_3d.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/rigid_body_3d.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/simulation/simulation_server.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace gobot {
namespace {

constexpr double kFixedDt = 0.002;
constexpr double kGravity = 9.81;
constexpr double kPayloadMassKg = 1.0;
constexpr double kPayloadHalfX = 0.18;
constexpr double kPayloadHalfY = 0.18;
constexpr double kPayloadHalfZ = 0.12;
constexpr double kTableTopZ = 0.80;
constexpr double kDropTableCenterX = 0.56;
constexpr double kPadBaseOffsetX = 0.28; // Left base at -0.28, right base at +0.28
constexpr double kPadBaseZ = kTableTopZ + kPayloadHalfZ; // 0.92 m

// Pad approach coordinates for centered payload at x = 0.0:
// Left pad world X = -0.28 + q_lx; payload -X face is at -0.18 -> q_lx = 0.095 gives 5 mm gap.
// Right pad world X = +0.28 + q_rx; payload +X face is at +0.18 -> q_rx = -0.095 gives 5 mm gap.
constexpr RealType kLeftEngageX = static_cast<RealType>(0.095);
constexpr RealType kRightEngageX = static_cast<RealType>(-0.095);

struct DualArmWorkstationConfig {
    double max_peel_moment_nm = 1.6;
    double overload_break_time_s = 0.05;
    Vector3 payload_com_offset = Vector3::Zero();
    bool roundtrip_jscn = true;
    bool palm_collision_plate = false;
    double constraint_time_constant = 0.004;
};

struct DualArmWorkstation {
    SceneTree* tree{nullptr};
    Node3D* world_root{nullptr};
    Camera3D* head_stereo{nullptr};
    Camera3D* left_wrist_cam{nullptr};
    Camera3D* right_wrist_cam{nullptr};
    std::filesystem::path temp_dir;
    std::unique_ptr<ProjectSettings> project_settings;

    static AttachmentPadRef LeftPad() { return {"DualArmBot", "left_tool/suction_pad"}; }
    static AttachmentPadRef RightPad() { return {"DualArmBot", "right_tool/suction_pad"}; }

    void Destroy() {
        if (tree != nullptr) {
            tree->Finalize();
            Object::Delete(tree);
            tree = nullptr;
        }
        world_root = nullptr;
        head_stereo = nullptr;
        left_wrist_cam = nullptr;
        right_wrist_cam = nullptr;
        project_settings.reset();
        if (!temp_dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(temp_dir, ec);
            temp_dir.clear();
        }
    }
};

Node3D* AddStaticTable(Node* parent,
                       const std::string& name,
                       const Vector3& center,
                       const Vector3& size,
                       const Color& albedo) {
    auto* table = Object::New<Node3D>();
    table->SetName(name);
    table->SetPosition(center);

    auto* col = Object::New<CollisionShape3D>();
    col->SetName(name + "_col");
    auto shape = MakeRef<BoxShape3D>();
    shape->SetSize(size);
    col->SetShape(shape);
    table->AddChild(col);

    auto* vis = Object::New<MeshInstance3D>();
    vis->SetName(name + "_vis");
    auto mesh = MakeRef<BoxMesh>();
    mesh->SetSize(size);
    auto mat = MakeRef<PBRMaterial3D>();
    mat->SetAlbedo(albedo);
    mesh->SetMaterial(mat);
    vis->SetMesh(mesh);
    table->AddChild(vis);

    parent->AddChild(table);
    return table;
}

Link3D* AddCarrierLink(Node* parent,
                       const std::string& name,
                       const Vector3& local_pos,
                       RealType mass) {
    auto* link = Object::New<Link3D>();
    link->SetName(name);
    link->SetPosition(local_pos);
    link->SetMass(mass);
    link->SetInertiaDiagonal({0.02, 0.02, 0.02});
    parent->AddChild(link);
    return link;
}

Joint3D* AddDrivenJoint(Node* parent,
                        const std::string& name,
                        JointType type,
                        const std::string& parent_link,
                        const std::string& child_link,
                        const Vector3& local_pos,
                        const Vector3& axis,
                        RealType lower,
                        RealType upper,
                        RealType kp,
                        RealType kd,
                        RealType armature,
                        RealType damping) {
    auto* joint = Object::New<Joint3D>();
    joint->SetName(name);
    joint->SetPosition(local_pos);
    joint->SetJointType(type);
    joint->SetParentLink(parent_link);
    joint->SetChildLink(child_link);
    joint->SetAxis(axis);
    joint->SetLowerLimit(lower);
    joint->SetUpperLimit(upper);
    joint->SetArmature(armature);
    joint->SetDamping(damping);
    joint->SetDriveMode(JointDriveMode::Position);
    joint->SetDriveStiffness(kp);
    joint->SetDriveDamping(kd);
    parent->AddChild(joint);
    return joint;
}

// Reusable modular end-effector sub-robot carrying both an AttachmentPad3D and a wrist Camera3D.
// Mounted on both left (identity) and right (180-deg Z) flanges via Joint3D(Fixed).
Robot3D* MakeSharedSuctionToolModule(const DualArmWorkstationConfig& cfg) {
    auto* tool = Object::New<Robot3D>();
    tool->SetName("SuctionToolModule");
    tool->SetMode(RobotMode::Motion);

    auto* palm = Object::New<Link3D>();
    palm->SetName("tool_palm");
    palm->SetMass(0.35);
    palm->SetInertiaDiagonal({0.005, 0.005, 0.005});

    // Visual backing plate placed behind x = 0 so it never obstructs pad rays or collides early.
    auto* palm_vis = Object::New<MeshInstance3D>();
    palm_vis->SetName("palm_vis");
    palm_vis->SetPosition({-0.025, 0.0, 0.0});
    auto palm_mesh = MakeRef<BoxMesh>();
    palm_mesh->SetSize({0.03, 0.09, 0.09});
    palm_vis->SetMesh(palm_mesh);
    palm->AddChild(palm_vis);

    if (cfg.palm_collision_plate) {
        // Optional backing collision plate 0.5 mm behind the pad face (x = -0.0105, size_x = 0.02 -> front at -0.0005)
        // so free-air carry at 1 mm pad standoff (1.5 mm plate clearance) has 0 unilateral contact while
        // opposing inward touchdown squeeze compresses the compliant weld into unilateral contact.
        auto* palm_col = Object::New<CollisionShape3D>();
        palm_col->SetName("palm_col");
        palm_col->SetPosition({-0.0105, 0.0, 0.0});
        auto palm_box = MakeRef<BoxShape3D>();
        palm_box->SetSize({0.02, 0.08, 0.08});
        palm_col->SetShape(palm_box);
        palm->AddChild(palm_col);
    }

    // 4-point vacuum attachment pad facing +X in local tool coordinates.
    auto* pad = Object::New<AttachmentPad3D>();
    pad->SetName("suction_pad");
    pad->SetEnabled(true);
    pad->SetMechanism(AttachmentPadMechanism::Vacuum);
    pad->SetConstraintType(AttachmentPadConstraintType::Weld);
    pad->SetPadNormal({1.0, 0.0, 0.0});
    pad->SetPadRadius(0.05);
    pad->SetContactPointOffsets({
            {0.0, -0.03, -0.025},
            {0.0,  0.03, -0.025},
            {0.0, -0.03,  0.025},
            {0.0,  0.03,  0.025},
    });
    pad->SetEngagementDistance(0.015);
    pad->SetMaxAlignmentAngleDeg(15.0);
    pad->SetMinEngagedPoints(3);
    pad->SetMaxNormalTensionN(80.0);
    pad->SetMaxTangentialShearN(40.0);
    pad->SetMaxPeelMomentNm(static_cast<RealType>(cfg.max_peel_moment_nm));
    pad->SetMaxTwistMomentNm(4.0);
    pad->SetOverloadBreakTimeS(static_cast<RealType>(cfg.overload_break_time_s));
    pad->SetConstraintTimeConstant(static_cast<RealType>(cfg.constraint_time_constant));
    pad->SetConstraintDampingRatio(1.0);
    if (cfg.palm_collision_plate) {
        pad->SetConstraintImpedance({0.80, 0.90, 0.005, 0.5, 2.0});
    } else {
        pad->SetConstraintImpedance({0.95, 0.99, 0.001, 0.5, 2.0});
    }
    pad->SetConstraintTorqueScale(1.0);
    palm->AddChild(pad);

    // Calibrated wrist Camera3D mounted slightly behind/above the pad, looking forward (+X) and
    // pitched 20 deg downward toward the grasped payload face.
    auto* wrist_cam = Object::New<Camera3D>();
    wrist_cam->SetName("wrist_camera");
    wrist_cam->SetPosition({-0.06, 0.0, 0.14});
    const double pitch = 20.0 * Math_PI / 180.0;
    const double cp = std::cos(pitch);
    const double sp = std::sin(pitch);
    Matrix3 r_wrist;
    // OpenCV axes in tool frame: +X_cv = (0, -1, 0), +Y_cv = (-sin(p), 0, -cos(p)), +Z_cv = (cos(p), 0, -sin(p)).
    r_wrist << static_cast<RealType>(0.0), static_cast<RealType>(-sp), static_cast<RealType>(cp),
               static_cast<RealType>(-1.0), static_cast<RealType>(0.0), static_cast<RealType>(0.0),
               static_cast<RealType>(0.0), static_cast<RealType>(-cp), static_cast<RealType>(-sp);
    wrist_cam->SetQuaternion(Quaternion(r_wrist));
    wrist_cam->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    wrist_cam->SetPinholeIntrinsics(96, 72, 65.0, 65.0, 48.0, 36.0);
    wrist_cam->SetNear(0.02);
    wrist_cam->SetFar(15.0);
    palm->AddChild(wrist_cam);

    tool->AddChild(palm);
    return tool;
}

DualArmWorkstation BuildDualArmWorkstation(const std::string& tag,
                                           const DualArmWorkstationConfig& cfg = {}) {
    DualArmWorkstation ws;
    ws.project_settings = std::make_unique<ProjectSettings>();

    auto* authored_root = Object::New<Node3D>();
    authored_root->SetName("WorkstationWorld");

    // Static support surfaces: floor, pickup_table (x=0.0), drop_table (x=0.56).
    AddStaticTable(authored_root, "floor", {0.28, 0.0, 0.0}, {4.0, 4.0, 0.04}, {0.25f, 0.27f, 0.30f, 1.0f});
    AddStaticTable(authored_root, "pickup_table", {0.0, 0.0, 0.76}, {0.48, 0.60, 0.08}, {0.45f, 0.42f, 0.38f, 1.0f});
    AddStaticTable(authored_root, "drop_table", {static_cast<RealType>(kDropTableCenterX), 0.0, 0.76},
                   {0.48, 0.60, 0.08}, {0.32f, 0.45f, 0.38f, 1.0f});

    // Dynamic target payload resting cleanly on pickup_table.
    auto* payload = Object::New<RigidBody3D>();
    payload->SetName("payload");
    payload->SetPosition({0.0, 0.0, static_cast<RealType>(kTableTopZ + kPayloadHalfZ)});
    payload->SetMass(static_cast<RealType>(kPayloadMassKg));
    payload->SetCenterOfMass(cfg.payload_com_offset);
    payload->SetInertiaDiagonal({0.016, 0.016, 0.022});
    payload->SetSemanticLabel("payload");

    auto* payload_col = Object::New<CollisionShape3D>();
    payload_col->SetName("payload_col");
    auto payload_shape = MakeRef<BoxShape3D>();
    payload_shape->SetSize({
            static_cast<RealType>(2.0 * kPayloadHalfX),
            static_cast<RealType>(2.0 * kPayloadHalfY),
            static_cast<RealType>(2.0 * kPayloadHalfZ),
    });
    payload_col->SetShape(payload_shape);
    payload->AddChild(payload_col);

    auto* payload_vis = Object::New<MeshInstance3D>();
    payload_vis->SetName("payload_vis");
    payload_vis->SetSemanticLabel("payload");
    auto payload_mesh = MakeRef<BoxMesh>();
    payload_mesh->SetSize({
            static_cast<RealType>(2.0 * kPayloadHalfX),
            static_cast<RealType>(2.0 * kPayloadHalfY),
            static_cast<RealType>(2.0 * kPayloadHalfZ),
    });
    auto payload_mat = MakeRef<PBRMaterial3D>();
    payload_mat->SetAlbedo({0.85f, 0.45f, 0.15f, 1.0f});
    payload_mesh->SetMaterial(payload_mat);
    payload_vis->SetMesh(payload_mesh);
    payload->AddChild(payload_vis);
    authored_root->AddChild(payload);

    // Dual-arm gantry manipulation robot with articulated head stereo & modular wrist tools.
    auto* robot = Object::New<Robot3D>();
    robot->SetName("DualArmBot");
    robot->SetMode(RobotMode::Motion);
    authored_root->AddChild(robot);

    auto* base_link = AddCarrierLink(robot, "base_link", {0.0, 0.0, 1.80}, 20.0);

    // Head link overlooking both pickup_table and drop_table from -Y looking along +Y.
    auto* head_joint = AddDrivenJoint(
            base_link, "head_yaw", JointType::Revolute, "base_link", "head_link",
            {0.28, -1.15, -0.75}, Vector3::UnitZ(), -0.5, 0.5, 120.0, 12.0, 0.05, 1.0);
    auto* head_link = AddCarrierLink(head_joint, "head_link", {0.0, 0.0, 0.0}, 0.8);

    auto* head_stereo = Object::New<Camera3D>();
    head_stereo->SetName("head_stereo");
    head_stereo->SetPosition({0.0, 0.0, 0.0});
    // Rx(-90 deg): OpenCV +X -> +X_world, +Y -> -Z_world, +Z -> +Y_world.
    Matrix3 r_head;
    r_head << 1.0, 0.0, 0.0,
              0.0, 0.0, 1.0,
              0.0, -1.0, 0.0;
    head_stereo->SetQuaternion(Quaternion(r_head));
    head_stereo->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    head_stereo->SetPinholeIntrinsics(160, 120, 110.0, 110.0, 80.0, 60.0);
    head_stereo->SetStereoBaseline(0.08);
    head_stereo->SetNear(0.05);
    head_stereo->SetFar(20.0);
    head_stereo->SetFrameId("head_stereo_optical");
    head_link->AddChild(head_stereo);

    // Left arm chain: base_link -> left_x -> left_z -> left_pitch -> left_flange -> left_tool(Fixed) -> SuctionToolModule.
    auto* left_x = AddDrivenJoint(
            base_link, "left_x", JointType::Prismatic, "base_link", "left_carriage_x",
            {static_cast<RealType>(-kPadBaseOffsetX), 0.0, static_cast<RealType>(kPadBaseZ - 1.80)},
            Vector3::UnitX(), -0.6, 1.2, 1200.0, 90.0, 0.25, 5.0);
    auto* left_cx = AddCarrierLink(left_x, "left_carriage_x", {0.0, 0.0, 0.0}, 1.0);
    auto* left_z = AddDrivenJoint(
            left_cx, "left_z", JointType::Prismatic, "left_carriage_x", "left_carriage_z",
            {0.0, 0.0, 0.0}, Vector3::UnitZ(), -0.4, 0.7, 1200.0, 90.0, 0.25, 5.0);
    auto* left_cz = AddCarrierLink(left_z, "left_carriage_z", {0.0, 0.0, 0.0}, 1.0);
    auto* left_pitch = AddDrivenJoint(
            left_cz, "left_pitch", JointType::Revolute, "left_carriage_z", "left_flange",
            {0.0, 0.0, 0.0}, Vector3::UnitY(), -1.2, 1.2, 150.0, 15.0, 0.05, 1.0);
    auto* left_flange = AddCarrierLink(left_pitch, "left_flange", {0.0, 0.0, 0.0}, 0.5);

    auto* left_mount = Object::New<Joint3D>();
    left_mount->SetName("left_tool");
    left_mount->SetJointType(JointType::Fixed);
    left_mount->SetParentLink("left_flange");
    left_flange->AddChild(left_mount);
    left_mount->AddChild(MakeSharedSuctionToolModule(cfg));

    // Right arm chain (180-deg rotated shared tool module facing -X).
    auto* right_x = AddDrivenJoint(
            base_link, "right_x", JointType::Prismatic, "base_link", "right_carriage_x",
            {static_cast<RealType>(kPadBaseOffsetX), 0.0, static_cast<RealType>(kPadBaseZ - 1.80)},
            Vector3::UnitX(), -0.6, 1.2, 1200.0, 90.0, 0.25, 5.0);
    auto* right_cx = AddCarrierLink(right_x, "right_carriage_x", {0.0, 0.0, 0.0}, 1.0);
    auto* right_z = AddDrivenJoint(
            right_cx, "right_z", JointType::Prismatic, "right_carriage_x", "right_carriage_z",
            {0.0, 0.0, 0.0}, Vector3::UnitZ(), -0.4, 0.7, 1200.0, 90.0, 0.25, 5.0);
    auto* right_cz = AddCarrierLink(right_z, "right_carriage_z", {0.0, 0.0, 0.0}, 1.0);
    auto* right_pitch = AddDrivenJoint(
            right_cz, "right_pitch", JointType::Revolute, "right_carriage_z", "right_flange",
            {0.0, 0.0, 0.0}, Vector3::UnitY(), -1.2, 1.2, 150.0, 15.0, 0.05, 1.0);
    auto* right_flange = AddCarrierLink(right_pitch, "right_flange", {0.0, 0.0, 0.0}, 0.5);

    auto* right_mount = Object::New<Joint3D>();
    right_mount->SetName("right_tool");
    right_mount->SetJointType(JointType::Fixed);
    right_mount->SetParentLink("right_flange");
    right_mount->SetQuaternion(Quaternion(AngleAxis(static_cast<RealType>(Math_PI), Vector3::UnitZ())));
    right_flange->AddChild(right_mount);
    right_mount->AddChild(MakeSharedSuctionToolModule(cfg));

    Node3D* active_root = authored_root;
    if (cfg.roundtrip_jscn) {
        ws.temp_dir = std::filesystem::temp_directory_path() / ("gobot_s34_" + tag);
        std::filesystem::remove_all(ws.temp_dir);
        std::filesystem::create_directories(ws.temp_dir);
        ws.project_settings->SetProjectPath(ws.temp_dir.string());

        auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
        auto scene_saver = MakeRef<ResourceFormatSaverScene>();
        ResourceLoader::AddResourceFormatLoader(scene_loader);
        ResourceSaver::AddResourceFormatSaver(scene_saver);

        const std::filesystem::path jscn_path = ws.temp_dir / "workstation.jscn";
        auto packed = MakeRef<PackedScene>();
        EXPECT_TRUE(packed->Pack(authored_root));
        EXPECT_TRUE(ResourceSaver::Save(packed, jscn_path.string()));
        Object::Delete(authored_root);

        auto reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(jscn_path.string(), "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        EXPECT_TRUE(reloaded.IsValid());
        active_root = Object::PointerCastTo<Node3D>(reloaded->Instantiate());
        EXPECT_NE(active_root, nullptr);

        ResourceLoader::RemoveResourceFormatLoader(scene_loader);
        ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    }

    ws.tree = Object::New<SceneTree>();
    ws.tree->Initialize();
    ws.world_root = active_root;
    ws.tree->GetRoot()->AddChild(ws.world_root);

    ws.head_stereo = Object::PointerCastTo<Camera3D>(
            ws.world_root->GetNodeOrNull(NodePath("DualArmBot/base_link/head_yaw/head_link/head_stereo")));
    ws.left_wrist_cam = Object::PointerCastTo<Camera3D>(
            ws.world_root->GetNodeOrNull(NodePath(
                    "DualArmBot/base_link/left_x/left_carriage_x/left_z/left_carriage_z/"
                    "left_pitch/left_flange/left_tool/SuctionToolModule/tool_palm/wrist_camera")));
    ws.right_wrist_cam = Object::PointerCastTo<Camera3D>(
            ws.world_root->GetNodeOrNull(NodePath(
                    "DualArmBot/base_link/right_x/right_carriage_x/right_z/right_carriage_z/"
                    "right_pitch/right_flange/right_tool/SuctionToolModule/tool_palm/wrist_camera")));
    return ws;
}

void SetArmTargets(const Ref<PhysicsWorld>& world,
                   std::size_t env_id,
                   RealType lx,
                   RealType lz,
                   RealType lpitch,
                   RealType rx,
                   RealType rz,
                   RealType rpitch) {
    ASSERT_TRUE(world->SetEnvironmentJointControl(env_id, "DualArmBot", "head_yaw", PhysicsJointControlMode::Position, 0.0));
    ASSERT_TRUE(world->SetEnvironmentJointControl(env_id, "DualArmBot", "left_x", PhysicsJointControlMode::Position, lx));
    ASSERT_TRUE(world->SetEnvironmentJointControl(env_id, "DualArmBot", "left_z", PhysicsJointControlMode::Position, lz));
    ASSERT_TRUE(world->SetEnvironmentJointControl(env_id, "DualArmBot", "left_pitch", PhysicsJointControlMode::Position, lpitch));
    ASSERT_TRUE(world->SetEnvironmentJointControl(env_id, "DualArmBot", "right_x", PhysicsJointControlMode::Position, rx));
    ASSERT_TRUE(world->SetEnvironmentJointControl(env_id, "DualArmBot", "right_z", PhysicsJointControlMode::Position, rz));
    ASSERT_TRUE(world->SetEnvironmentJointControl(env_id, "DualArmBot", "right_pitch", PhysicsJointControlMode::Position, rpitch));
}

void DriveEnvSteps(SimulationServer& sim,
                   std::size_t env_id,
                   int steps,
                   RealType lx,
                   RealType lz,
                   RealType lpitch,
                   RealType rx,
                   RealType rz,
                   RealType rpitch) {
    SetArmTargets(sim.GetWorld(), env_id, lx, lz, lpitch, rx, rz, rpitch);
    ASSERT_TRUE(sim.StepEnvironment(env_id, static_cast<std::uint64_t>(steps))) << sim.GetLastError();
}

Vector3d GetPayloadWorldPosition(const SimulationServer& sim, std::size_t env_id = 0) {
    const PhysicsSceneState* state = sim.GetEnvironmentState(env_id);
    EXPECT_NE(state, nullptr);
    for (const PhysicsRobotState& robot : state->robots) {
        if (robot.name == "payload" && !robot.links.empty()) {
            return robot.links.front().global_transform.translation().cast<double>();
        }
    }
    ADD_FAILURE() << "payload not found in environment " << env_id;
    return Vector3d::Zero();
}

Vector3d GetPayloadLinearVelocity(const SimulationServer& sim, std::size_t env_id = 0) {
    const PhysicsSceneState* state = sim.GetEnvironmentState(env_id);
    EXPECT_NE(state, nullptr);
    for (const PhysicsRobotState& robot : state->robots) {
        if (robot.name == "payload" && !robot.links.empty()) {
            return robot.links.front().linear_velocity.cast<double>();
        }
    }
    return Vector3d::Zero();
}

ObservationSceneSnapshot CaptureObs(const SimulationServer& sim, std::size_t env_id = 0) {
    SimulationPoseSnapshot pose;
    std::string error;
    EXPECT_TRUE(sim.CaptureSimulationPoseSnapshot(env_id, &pose, &error)) << error;
    return CaptureObservationSnapshotWithOverrides(
            pose.scene_root,
            pose.world_transform_overrides,
            pose.simulation_time,
            pose.simulation_tick,
            pose.simulation_epoch,
            pose.environment_id,
            pose.has_simulation_state,
            pose.environment_epoch,
            pose.physics_state);
}

} // namespace

TEST(TestDualArmManipulationE2E, DualArmSimultaneousEngageAndSingleSideFailure) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    DualArmWorkstation ws = BuildDualArmWorkstation("engage_and_fail");
    ASSERT_NE(ws.world_root, nullptr);
    ASSERT_NE(ws.head_stereo, nullptr);
    ASSERT_NE(ws.left_wrist_cam, nullptr);
    ASSERT_NE(ws.right_wrist_cam, nullptr);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = static_cast<RealType>(kFixedDt);
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.BuildWorldFromScene(ws.world_root)) << sim.GetLastError();

    // Auto-allocated dynamic weld pool must cover both modular AttachmentPad3D instances.
    EXPECT_EQ(sim.GetWorld()->GetSceneSnapshot().total_attachment_pad_count, 2u);

    // Phase 1: Approach left pad cleanly while right pad stays out of range (q_rx = 0 -> 10 cm gap).
    DriveEnvSteps(sim, 0, 200, kLeftEngageX, 0.0, 0.0, 0.0, 0.0, 0.0);

    const AttachmentPadEngagementResult left_q1 =
            sim.GetRuntimeScene()->QueryAttachmentPadEngagement(DualArmWorkstation::LeftPad());
    const AttachmentPadEngagementResult right_q1 =
            sim.GetRuntimeScene()->QueryAttachmentPadEngagement(DualArmWorkstation::RightPad());
    EXPECT_TRUE(left_q1.eligible) << left_q1.message;
    EXPECT_GE(left_q1.candidate_engaged_points, 3u);
    EXPECT_EQ(left_q1.candidate_body.robot_name, "payload");

    EXPECT_FALSE(right_q1.eligible);
    EXPECT_EQ(right_q1.reject_reason, AttachmentPadRejectReason::NoEligibleCandidate);

    // Engage left succeeds; right fails cleanly without corrupting left's attachment.
    const DynamicAttachmentHandle h_left =
            sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::LeftPad());
    ASSERT_TRUE(h_left.IsValid()) << sim.GetRuntimeScene()->GetLastError();

    AttachmentPadEngagementResult right_fail_eng;
    const DynamicAttachmentHandle h_right_oob = sim.GetRuntimeScene()->AttachAttachmentPad(
            DualArmWorkstation::RightPad(), {}, 0, &right_fail_eng);
    EXPECT_FALSE(h_right_oob.IsValid());
    EXPECT_FALSE(right_fail_eng.eligible);

    // Phase 2: Move right pad close in X, but pitch it 28 deg (> 15 deg max_alignment_angle_deg).
    DriveEnvSteps(sim, 0, 200, kLeftEngageX, 0.0, 0.0, kRightEngageX, 0.0, static_cast<RealType>(0.49));
    const AttachmentPadEngagementResult right_misaligned =
            sim.GetRuntimeScene()->QueryAttachmentPadEngagement(DualArmWorkstation::RightPad());
    EXPECT_FALSE(right_misaligned.eligible);
    EXPECT_FALSE(sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::RightPad()).IsValid());

    // Left attachment remains intact throughout right-side failure attempts.
    const AttachmentPadState* left_state =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad());
    ASSERT_NE(left_state, nullptr);
    EXPECT_TRUE(left_state->attached);
    EXPECT_EQ(left_state->active_handle, h_left);

    // Phase 3: Align right pad cleanly -> simultaneous dual-arm engagement into distinct Weld slots.
    DriveEnvSteps(sim, 0, 200, kLeftEngageX, 0.0, 0.0, kRightEngageX, 0.0, 0.0);
    const AttachmentPadEngagementResult right_aligned =
            sim.GetRuntimeScene()->QueryAttachmentPadEngagement(DualArmWorkstation::RightPad());
    EXPECT_TRUE(right_aligned.eligible) << right_aligned.message;
    EXPECT_EQ(right_aligned.candidate_body.robot_name, "payload");

    const DynamicAttachmentHandle h_right =
            sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::RightPad());
    ASSERT_TRUE(h_right.IsValid()) << sim.GetRuntimeScene()->GetLastError();
    EXPECT_NE(h_left.slot, h_right.slot);

    const AttachmentPadState* right_state =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::RightPad());
    ASSERT_NE(right_state, nullptr);
    EXPECT_TRUE(right_state->attached);
    EXPECT_EQ(right_state->attached_body.robot_name, "payload");

    ws.Destroy();
}

TEST(TestDualArmManipulationE2E, FullPickLiftCarryPlaceAndCleanReleaseCycle) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    DualArmWorkstation ws = BuildDualArmWorkstation("full_pick_place");
    ASSERT_NE(ws.world_root, nullptr);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = static_cast<RealType>(kFixedDt);
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.BuildWorldFromScene(ws.world_root)) << sim.GetLastError();

    // 1. Settle payload on pickup_table and approach both arms.
    DriveEnvSteps(sim, 0, 220, kLeftEngageX, 0.0, 0.0, kRightEngageX, 0.0, 0.0);
    const Vector3d pos_rest = GetPayloadWorldPosition(sim, 0);
    EXPECT_NEAR(pos_rest.x(), 0.0, 0.01);
    EXPECT_NEAR(pos_rest.z(), kTableTopZ + kPayloadHalfZ, 0.01);

    // 2. Dual-arm simultaneous suction engagement.
    ASSERT_TRUE(sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::LeftPad()).IsValid());
    ASSERT_TRUE(sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::RightPad()).IsValid());

    // 3. Smooth vertical lift by +0.30 m off pickup_table.
    constexpr int kLiftSegments = 15;
    for (int s = 1; s <= kLiftSegments; ++s) {
        const RealType z_cmd = static_cast<RealType>(0.30 * static_cast<double>(s) / kLiftSegments);
        DriveEnvSteps(sim, 0, 20, kLeftEngageX, z_cmd, 0.0, kRightEngageX, z_cmd, 0.0);
    }
    DriveEnvSteps(sim, 0, 120, kLeftEngageX, 0.30f, 0.0, kRightEngageX, 0.30f, 0.0);

    const Vector3d pos_lifted = GetPayloadWorldPosition(sim, 0);
    EXPECT_GT(pos_lifted.z(), pos_rest.z() + 0.25);

    // Verify both pads remain Normal (no peel overload) and share the full gravity weight m*g!
    const AttachmentPadState* l_lifted =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad());
    const AttachmentPadState* r_lifted =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::RightPad());
    ASSERT_NE(l_lifted, nullptr);
    ASSERT_NE(r_lifted, nullptr);
    EXPECT_TRUE(l_lifted->attached);
    EXPECT_TRUE(r_lifted->attached);
    EXPECT_EQ(l_lifted->overload.status, AttachmentPadLoadStatus::Normal);
    EXPECT_EQ(r_lifted->overload.status, AttachmentPadLoadStatus::Normal);
    EXPECT_EQ(l_lifted->wrench.wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_EQ(r_lifted->wrench.wrench_validity, AttachmentWrenchValidity::Valid);

    // PayloadOnPad sign convention: suspended payload pulls downward (-Z_world) on the two pads.
    const double combined_downward_force_n =
            -(l_lifted->wrench.force_world.z() + r_lifted->wrench.force_world.z());
    EXPECT_NEAR(combined_downward_force_n, kPayloadMassKg * kGravity, 0.6);
    EXPECT_LT(l_lifted->wrench.peel_moment_nm, 1.6);
    EXPECT_LT(r_lifted->wrench.peel_moment_nm, 1.6);

    // 4. Lateral carry from pickup_table (x=0.0) to drop_table (x=+0.56).
    constexpr int kCarrySegments = 28;
    for (int s = 1; s <= kCarrySegments; ++s) {
        const RealType dx = static_cast<RealType>(kDropTableCenterX * static_cast<double>(s) / kCarrySegments);
        DriveEnvSteps(sim, 0, 18, kLeftEngageX + dx, 0.30f, 0.0, kRightEngageX + dx, 0.30f, 0.0);
    }
    DriveEnvSteps(sim, 0, 100,
                  kLeftEngageX + static_cast<RealType>(kDropTableCenterX), 0.30f, 0.0,
                  kRightEngageX + static_cast<RealType>(kDropTableCenterX), 0.30f, 0.0);

    const Vector3d pos_carried = GetPayloadWorldPosition(sim, 0);
    EXPECT_NEAR(pos_carried.x(), kDropTableCenterX, 0.025);
    EXPECT_GT(pos_carried.z(), pos_rest.z() + 0.24);

    // 5. Controlled descent onto drop_table (soft touchdown transfers load to drop_table).
    constexpr int kLowerSegments = 16;
    for (int s = 1; s <= kLowerSegments; ++s) {
        const RealType z_cmd = static_cast<RealType>(0.30 * (1.0 - static_cast<double>(s) / kLowerSegments));
        DriveEnvSteps(sim, 0, 20,
                      kLeftEngageX + static_cast<RealType>(kDropTableCenterX), z_cmd, 0.0,
                      kRightEngageX + static_cast<RealType>(kDropTableCenterX), z_cmd, 0.0);
    }
    DriveEnvSteps(sim, 0, 80,
                  kLeftEngageX + static_cast<RealType>(kDropTableCenterX), 0.0f, 0.0,
                  kRightEngageX + static_cast<RealType>(kDropTableCenterX), 0.0f, 0.0);

    const AttachmentPadState* l_touchdown =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad());
    const AttachmentPadState* r_touchdown =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::RightPad());
    ASSERT_NE(l_touchdown, nullptr);
    ASSERT_NE(r_touchdown, nullptr);
    EXPECT_TRUE(l_touchdown->attached);
    EXPECT_TRUE(r_touchdown->attached);
    const double touchdown_pad_load_n =
            -(l_touchdown->wrench.force_world.z() + r_touchdown->wrench.force_world.z());
    EXPECT_LT(touchdown_pad_load_n, 0.5 * kPayloadMassKg * kGravity);

    // 6. Clean release and arm retraction -> payload remains stably settled on drop_table!
    ASSERT_TRUE(sim.GetRuntimeScene()->ReleaseAttachmentPad(DualArmWorkstation::LeftPad()));
    ASSERT_TRUE(sim.GetRuntimeScene()->ReleaseAttachmentPad(DualArmWorkstation::RightPad()));

    DriveEnvSteps(sim, 0, 220,
                  static_cast<RealType>(kDropTableCenterX - 0.05), 0.25f, 0.0,
                  static_cast<RealType>(kDropTableCenterX + 0.05), 0.25f, 0.0);

    const AttachmentPadState* l_released =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad());
    const AttachmentPadState* r_released =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::RightPad());
    ASSERT_NE(l_released, nullptr);
    ASSERT_NE(r_released, nullptr);
    EXPECT_FALSE(l_released->attached);
    EXPECT_FALSE(r_released->attached);
    EXPECT_EQ(l_released->overload.overload_break_count, 0u);
    EXPECT_EQ(r_released->overload.overload_break_count, 0u);

    const Vector3d pos_final = GetPayloadWorldPosition(sim, 0);
    const Vector3d vel_final = GetPayloadLinearVelocity(sim, 0);
    EXPECT_NEAR(pos_final.x(), kDropTableCenterX, 0.03);
    EXPECT_NEAR(pos_final.z(), kTableTopZ + kPayloadHalfZ, 0.015);
    EXPECT_LT(vel_final.norm(), 0.05);

    ws.Destroy();
}

TEST(TestDualArmManipulationE2E, EccentricPeelMomentOverloadBreakTransientGuardAndInvalidObsFailClosed) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    // Eccentric CoM (+0.07 m away from left pad): lever arm d = 0.185 + 0.07 = 0.255 m
    // -> single-side cantilever peel moment M_peel ~ 1.0 * 9.81 * 0.255 ~ 2.50 N*m > 1.6 N*m limit,
    // while shear (~9.81 N < 40 N), normal tension (~0 N < 80 N), and twist (~0 N*m < 4 N*m) stay well within limits.
    DualArmWorkstationConfig cfg;
    cfg.max_peel_moment_nm = 1.6;
    cfg.overload_break_time_s = 0.08;
    cfg.payload_com_offset = Vector3(0.07, 0.0, 0.0);
    DualArmWorkstation ws = BuildDualArmWorkstation("peel_overload", cfg);
    ASSERT_NE(ws.world_root, nullptr);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = static_cast<RealType>(kFixedDt);
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.BuildWorldFromScene(ws.world_root)) << sim.GetLastError();

    // Approach left arm ONLY (right arm stays retracted).
    DriveEnvSteps(sim, 0, 200, kLeftEngageX, 0.0, 0.0, 0.0, 0.0, 0.0);
    ASSERT_TRUE(sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::LeftPad()).IsValid());

    // 1. Inject invalid observation fault BEFORE lifting: even under sustained heavy peel load,
    //    invalid observation MUST fail closed (preserve existing constraint, never trigger bogus physical break).
    ASSERT_TRUE(sim.GetRuntimeScene()->SetAttachmentPadObservationFault(
            DualArmWorkstation::LeftPad(), true, AttachmentWrenchInvalidReason::NonFiniteForce));
    for (int s = 1; s <= 4; ++s) {
        const RealType z_cmd = static_cast<RealType>(0.04 * static_cast<double>(s) / 4.0);
        DriveEnvSteps(sim, 0, 15, kLeftEngageX, z_cmd, 0.0, 0.0, 0.0, 0.0);
    }
    DriveEnvSteps(sim, 0, 100, kLeftEngageX, 0.04f, 0.0, 0.0, 0.0, 0.0); // 0.20 s > 2.5x break_time

    const AttachmentPadState* faulted =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad());
    ASSERT_NE(faulted, nullptr);
    EXPECT_TRUE(faulted->attached);
    EXPECT_EQ(faulted->overload.status, AttachmentPadLoadStatus::InvalidObservation);
    EXPECT_EQ(faulted->overload.overload_break_count, 0u);
    const double z_hover_while_faulted = GetPayloadWorldPosition(sim, 0).z();
    EXPECT_GT(z_hover_while_faulted, kTableTopZ + kPayloadHalfZ + 0.015);

    // 2. Clear observation fault: valid eccentric peel moment exceeds limit -> accumulates simulation time
    //    and remains attached BEFORE overload_break_time_s (0.08 s = 40 ticks).
    ASSERT_TRUE(sim.GetRuntimeScene()->SetAttachmentPadObservationFault(
            DualArmWorkstation::LeftPad(), false));

    // Step 10 ticks (0.02 s < 0.08 s): MUST still be attached & OverloadedPendingBreak on peel_moment ONLY!
    DriveEnvSteps(sim, 0, 10, kLeftEngageX, 0.04f, 0.0, 0.0, 0.0, 0.0);
    const AttachmentPadState* pending =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad());
    ASSERT_NE(pending, nullptr);
    EXPECT_TRUE(pending->attached);
    EXPECT_EQ(pending->overload.status, AttachmentPadLoadStatus::OverloadedPendingBreak);
    EXPECT_TRUE(pending->overload.peel_moment_exceeded);
    EXPECT_FALSE(pending->overload.normal_tension_exceeded);
    EXPECT_FALSE(pending->overload.tangential_shear_exceeded);
    EXPECT_GT(pending->wrench.peel_moment_nm, 1.8);
    EXPECT_GT(pending->overload.overload_elapsed_s, 0.015);
    EXPECT_LT(pending->overload.overload_elapsed_s, 0.06);

    // 3. Transient sub-break_time_s impulse guard: lower payload back onto pickup_table before 0.08 s
    //    so table support unloads the peel moment -> timer resets to 0.0 and pad returns to Normal!
    DriveEnvSteps(sim, 0, 80, kLeftEngageX, 0.0f, 0.0, 0.0, 0.0, 0.0);
    const AttachmentPadState* relieved =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad());
    ASSERT_NE(relieved, nullptr);
    EXPECT_TRUE(relieved->attached);
    EXPECT_EQ(relieved->overload.status, AttachmentPadLoadStatus::Normal);
    EXPECT_DOUBLE_EQ(relieved->overload.overload_elapsed_s, 0.0);
    EXPECT_EQ(relieved->overload.overload_break_count, 0u);

    // 4. Lift again, settle static cantilever hang while faulted, then clear fault and sustain eccentric
    //    peel overload for >= 0.08 s -> physical overload break MUST occur cleanly!
    ASSERT_TRUE(sim.GetRuntimeScene()->SetAttachmentPadObservationFault(
            DualArmWorkstation::LeftPad(), true, AttachmentWrenchInvalidReason::NonFiniteForce));
    for (int s = 1; s <= 10; ++s) {
        const RealType z_cmd = static_cast<RealType>(0.22 * static_cast<double>(s) / 10.0);
        DriveEnvSteps(sim, 0, 15, kLeftEngageX, z_cmd, 0.0, 0.0, 0.0, 0.0);
    }
    DriveEnvSteps(sim, 0, 140, kLeftEngageX, 0.22f, 0.0, 0.0, 0.0, 0.0);
    const double z_held_before_break = GetPayloadWorldPosition(sim, 0).z();
    EXPECT_GT(z_held_before_break, kTableTopZ + kPayloadHalfZ + 0.12);

    ASSERT_TRUE(sim.GetRuntimeScene()->SetAttachmentPadObservationFault(
            DualArmWorkstation::LeftPad(), false));
    DriveEnvSteps(sim, 0, 50, kLeftEngageX, 0.22f, 0.0, 0.0, 0.0, 0.0); // 0.10 s >= 0.08 s
    const AttachmentPadState* broken =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad());
    ASSERT_NE(broken, nullptr);
    EXPECT_FALSE(broken->attached);
    EXPECT_EQ(broken->overload.status, AttachmentPadLoadStatus::BrokenOverload);
    EXPECT_TRUE(broken->overload.peel_moment_exceeded);
    EXPECT_EQ(broken->overload.overload_break_count, 1u);

    // Step further to verify payload physically falls under gravity after peel-overload detachment.
    DriveEnvSteps(sim, 0, 120, kLeftEngageX, 0.22f, 0.0, 0.0, 0.0, 0.0);
    const double z_after_drop = GetPayloadWorldPosition(sim, 0).z();
    EXPECT_LT(z_after_drop, z_held_before_break - 0.10);

    ws.Destroy();
}

TEST(TestDualArmManipulationE2E, MultiEnvIsolationAndCheckpointRestoreWithAttachmentsAndEpochs) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    DualArmWorkstationConfig cfg;
    cfg.max_peel_moment_nm = 1.6;
    cfg.overload_break_time_s = 0.05;
    cfg.payload_com_offset = Vector3(0.07, 0.0, 0.0);
    DualArmWorkstation ws = BuildDualArmWorkstation("multienv_cp", cfg);
    ASSERT_NE(ws.world_root, nullptr);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = static_cast<RealType>(kFixedDt);
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.BuildWorldFromScene(ws.world_root)) << sim.GetLastError();
    ASSERT_TRUE(sim.ConfigureEnvironmentBatch(2)) << sim.GetLastError();

    const std::uint64_t sim_epoch_initial = sim.GetSessionClockEpoch();
    const std::uint64_t env0_epoch_initial = sim.GetEnvironmentEpoch(0);
    const std::uint64_t env1_epoch_initial = sim.GetEnvironmentEpoch(1);

    // Env 0: dual-arm approach and engage (balanced carry stays Normal).
    // Env 1: single-arm approach and engage (eccentric peel will overload).
    SetArmTargets(sim.GetWorld(), 0, kLeftEngageX, 0.0, 0.0, kRightEngageX, 0.0, 0.0);
    SetArmTargets(sim.GetWorld(), 1, kLeftEngageX, 0.0, 0.0, 0.0, 0.0, 0.0);
    ASSERT_TRUE(sim.StepEnvironmentBatch(200)) << sim.GetLastError();

    ASSERT_TRUE(sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::LeftPad(), {}, 0).IsValid());
    ASSERT_TRUE(sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::RightPad(), {}, 0).IsValid());
    ASSERT_TRUE(sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::LeftPad(), {}, 1).IsValid());

    // Lift both environments together: env 0 stays safely attached with 2 pads; env 1 breaks on peel overload!
    for (int s = 1; s <= 12; ++s) {
        const RealType z_cmd = static_cast<RealType>(0.24 * static_cast<double>(s) / 12.0);
        SetArmTargets(sim.GetWorld(), 0, kLeftEngageX, z_cmd, 0.0, kRightEngageX, z_cmd, 0.0);
        SetArmTargets(sim.GetWorld(), 1, kLeftEngageX, z_cmd, 0.0, 0.0, 0.0, 0.0);
        ASSERT_TRUE(sim.StepEnvironmentBatch(15)) << sim.GetLastError();
    }
    ASSERT_TRUE(sim.StepEnvironmentBatch(100)) << sim.GetLastError();

    const AttachmentPadState* e0_l =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad(), 0);
    const AttachmentPadState* e0_r =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::RightPad(), 0);
    const AttachmentPadState* e1_l =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad(), 1);
    ASSERT_NE(e0_l, nullptr);
    ASSERT_NE(e0_r, nullptr);
    ASSERT_NE(e1_l, nullptr);

    EXPECT_TRUE(e0_l->attached);
    EXPECT_TRUE(e0_r->attached);
    EXPECT_EQ(e0_l->overload.overload_break_count, 0u);
    EXPECT_FALSE(e1_l->attached);
    EXPECT_EQ(e1_l->overload.status, AttachmentPadLoadStatus::BrokenOverload);
    EXPECT_GT(GetPayloadWorldPosition(sim, 0).z(), GetPayloadWorldPosition(sim, 1).z() + 0.15);

    // Save checkpoint while env 0 is holding elevated payload and env 1 is broken/dropped.
    ASSERT_TRUE(sim.RequestCheckpoint()) << sim.GetLastError();
    const SimulationCheckpoint cp = sim.GetCompletedCheckpoint();
    ASSERT_TRUE(cp.physics.IsValid());
    const double env0_z_at_cp = GetPayloadWorldPosition(sim, 0).z();

    // Reset env 1 ONLY -> bumps env 1 environment_epoch while preserving env 0's epoch, attachments & global sim_epoch!
    ASSERT_TRUE(sim.ResetEnvironment(1)) << sim.GetLastError();
    EXPECT_EQ(sim.GetSessionClockEpoch(), sim_epoch_initial);
    EXPECT_EQ(sim.GetEnvironmentEpoch(0), env0_epoch_initial);
    EXPECT_GT(sim.GetEnvironmentEpoch(1), env1_epoch_initial);
    EXPECT_TRUE(sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad(), 0)->attached);
    EXPECT_TRUE(sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::RightPad(), 0)->attached);

    const std::uint64_t env0_epoch_before_restore = sim.GetEnvironmentEpoch(0);
    const std::uint64_t env1_epoch_before_restore = sim.GetEnvironmentEpoch(1);

    // Diverge env 0 by releasing both pads and letting payload drop.
    ASSERT_TRUE(sim.GetRuntimeScene()->ReleaseAttachmentPad(DualArmWorkstation::LeftPad(), 0));
    ASSERT_TRUE(sim.GetRuntimeScene()->ReleaseAttachmentPad(DualArmWorkstation::RightPad(), 0));
    ASSERT_TRUE(sim.StepEnvironment(0, 120)) << sim.GetLastError();
    EXPECT_LT(GetPayloadWorldPosition(sim, 0).z(), env0_z_at_cp - 0.12);

    // Restore checkpoint -> env 0 returns to elevated dual-attached carry AND both simulation_epoch
    // and every environment_epoch advance strictly monotonically!
    ASSERT_TRUE(sim.RequestRestoreCheckpoint(cp)) << sim.GetLastError();
    EXPECT_GT(sim.GetSessionClockEpoch(), sim_epoch_initial);
    EXPECT_GT(sim.GetEnvironmentEpoch(0), env0_epoch_before_restore);
    EXPECT_GT(sim.GetEnvironmentEpoch(1), env1_epoch_before_restore);

    const AttachmentPadState* e0_l_restored =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad(), 0);
    const AttachmentPadState* e0_r_restored =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::RightPad(), 0);
    ASSERT_NE(e0_l_restored, nullptr);
    ASSERT_NE(e0_r_restored, nullptr);
    EXPECT_TRUE(e0_l_restored->attached);
    EXPECT_TRUE(e0_r_restored->attached);
    EXPECT_NEAR(GetPayloadWorldPosition(sim, 0).z(), env0_z_at_cp, 1.0e-3);

    // Continue stepping env 0 post-restore -> dual attachment keeps holding payload cleanly!
    ASSERT_TRUE(sim.StepEnvironment(0, 60)) << sim.GetLastError();
    EXPECT_NEAR(GetPayloadWorldPosition(sim, 0).z(), env0_z_at_cp, 0.02);
    EXPECT_TRUE(sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad(), 0)->attached);

    ws.Destroy();
}

TEST(TestDualArmManipulationE2E, SynchronizedWristStereoVisionPhysicsAndPadWrenchTemporalConsistency) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }

    HeadlessRenderContext context;
    if (!context.Initialize()) {
        GTEST_SKIP() << "Headless EGL unavailable: " << context.GetLastError();
    }

    DualArmWorkstation ws = BuildDualArmWorkstation("vision_wrench_sync");
    ASSERT_NE(ws.world_root, nullptr);
    ASSERT_NE(ws.head_stereo, nullptr);
    ASSERT_NE(ws.left_wrist_cam, nullptr);
    ASSERT_NE(ws.right_wrist_cam, nullptr);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = static_cast<RealType>(kFixedDt);
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.BuildWorldFromScene(ws.world_root)) << sim.GetLastError();

    RenderProductDesc stereo_desc;
    stereo_desc.width = 160;
    stereo_desc.height = 120;
    stereo_desc.frame_slots = 6;
    stereo_desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::InstanceId};
    stereo_desc.device = RenderDevice::Cpu;
    StereoCameraSensor head_stereo_sensor(ws.head_stereo, ws.world_root, stereo_desc);

    RenderProductDesc wrist_desc;
    wrist_desc.width = 96;
    wrist_desc.height = 72;
    wrist_desc.frame_slots = 6;
    wrist_desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::InstanceId};
    wrist_desc.device = RenderDevice::Cpu;
    CameraSensor left_wrist_sensor(ws.left_wrist_cam, ws.world_root, wrist_desc);
    CameraSensor right_wrist_sensor(ws.right_wrist_cam, ws.world_root, wrist_desc);

    auto find_payload_pixels = [](const RenderFrame& frame, double* out_u, double* out_v, double* out_min_depth) -> int {
        const auto inst_buf = frame.Get(RenderOutputType::InstanceId);
        const auto depth_buf = frame.Get(RenderOutputType::LinearDepth);
        EXPECT_NE(inst_buf, nullptr);
        EXPECT_NE(depth_buf, nullptr);
        std::uint32_t payload_id = 0;
        for (const auto& [id, path] : frame.GetInstancePaths()) {
            if (path.find("payload") != std::string::npos) {
                payload_id = id;
                break;
            }
        }
        if (payload_id == 0) {
            return 0;
        }
        const int w = inst_buf->GetWidth();
        const int h = inst_buf->GetHeight();
        const auto* ids = static_cast<const std::uint32_t*>(inst_buf->GetData());
        const auto* depths = static_cast<const float*>(depth_buf->GetData());
        double sum_u = 0.0;
        double sum_v = 0.0;
        double min_d = 1.0e9;
        int count = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int idx = y * w + x;
                if (ids[idx] == payload_id) {
                    sum_u += static_cast<double>(x) + 0.5;
                    sum_v += static_cast<double>(y) + 0.5;
                    if (std::isfinite(depths[idx]) && depths[idx] > 0.0f) {
                        min_d = std::min(min_d, static_cast<double>(depths[idx]));
                    }
                    ++count;
                }
            }
        }
        if (count > 0) {
            *out_u = sum_u / static_cast<double>(count);
            *out_v = sum_v / static_cast<double>(count);
            *out_min_depth = min_d;
        }
        return count;
    };

    struct MaterializedObservation {
        StereoCameraFrame stereo;
        std::shared_ptr<RenderFrame> left_wrist;
        std::shared_ptr<RenderFrame> right_wrist;
        Vector3d payload_pos{Vector3d::Zero()};
        double combined_downward_force_n{0.0};
        double left_peel_nm{0.0};
        double right_peel_nm{0.0};
        bool both_attached{false};
    };

    // Materializes ALL modalities (stereo RGB/depth/ID, dual wrist RGB/depth/ID, payload pose,
    // and per-pad attachment status + 4-component wrench) EXCLUSIVELY from the frozen
    // ObservationSceneSnapshot — never touching live simulation state!
    auto materialize_from_snapshot = [&](const ObservationSceneSnapshot& obs) -> MaterializedObservation {
        MaterializedObservation m;
        m.stereo = head_stereo_sensor.Capture(obs);
        m.left_wrist = left_wrist_sensor.Capture(obs);
        m.right_wrist = right_wrist_sensor.Capture(obs);

        const PhysicsLinkState* payload_link = obs.FindLinkState("payload", "payload");
        EXPECT_NE(payload_link, nullptr);
        if (payload_link != nullptr) {
            m.payload_pos = payload_link->global_transform.translation().cast<double>();
        }

        const AttachmentPadState* lp = obs.FindAttachmentPad(DualArmWorkstation::LeftPad());
        const AttachmentPadState* rp = obs.FindAttachmentPad(DualArmWorkstation::RightPad());
        EXPECT_NE(lp, nullptr);
        EXPECT_NE(rp, nullptr);
        if (lp != nullptr && rp != nullptr) {
            m.both_attached = lp->attached && rp->attached;
            m.combined_downward_force_n =
                    -(lp->wrench.force_world.z() + rp->wrench.force_world.z());
            m.left_peel_nm = lp->wrench.peel_moment_nm;
            m.right_peel_nm = rp->wrench.peel_moment_nm;
        }

        // Strict cross-modality temporal consistency: every camera stream shares the EXACT same
        // (simulation_epoch, environment_epoch, environment_id, simulation_tick, simulation_time).
        EXPECT_EQ(m.stereo.simulation_tick, obs.simulation_tick);
        EXPECT_EQ(m.stereo.simulation_epoch, obs.simulation_epoch);
        EXPECT_EQ(m.stereo.environment_epoch, obs.environment_epoch);
        EXPECT_EQ(m.stereo.environment_id, obs.environment_id);
        EXPECT_DOUBLE_EQ(m.stereo.simulation_time, obs.simulation_time);

        for (const auto& frame : {m.stereo.left, m.stereo.right, m.left_wrist, m.right_wrist}) {
            EXPECT_NE(frame, nullptr);
            EXPECT_EQ(frame->GetSimulationTick(), obs.simulation_tick);
            EXPECT_EQ(frame->GetSimulationEpoch(), obs.simulation_epoch);
            EXPECT_EQ(frame->GetEnvironmentEpoch(), obs.environment_epoch);
            EXPECT_EQ(frame->GetEnvironmentId(), obs.environment_id);
            EXPECT_DOUBLE_EQ(frame->GetSimulationTime(), obs.simulation_time);
        }
        return m;
    };

    // Phase A: Pre-grasp rest on pickup_table -> capture frozen snapshot ONLY (defer rendering!).
    DriveEnvSteps(sim, 0, 200, kLeftEngageX, 0.0, 0.0, kRightEngageX, 0.0, 0.0);
    const ObservationSceneSnapshot pre_grasp_obs = CaptureObs(sim, 0);

    // Phase B: Engage, lift +0.30 m, and carry +0.40 m -> capture frozen snapshot ONLY (defer rendering!).
    ASSERT_TRUE(sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::LeftPad()).IsValid());
    ASSERT_TRUE(sim.GetRuntimeScene()->AttachAttachmentPad(DualArmWorkstation::RightPad()).IsValid());
    for (int s = 1; s <= 12; ++s) {
        const RealType z_cmd = static_cast<RealType>(0.30 * static_cast<double>(s) / 12.0);
        DriveEnvSteps(sim, 0, 18, kLeftEngageX, z_cmd, 0.0, kRightEngageX, z_cmd, 0.0);
    }
    for (int s = 1; s <= 16; ++s) {
        const RealType dx = static_cast<RealType>(0.40 * static_cast<double>(s) / 16.0);
        DriveEnvSteps(sim, 0, 16, kLeftEngageX + dx, 0.30f, 0.0, kRightEngageX + dx, 0.30f, 0.0);
    }
    DriveEnvSteps(sim, 0, 80, kLeftEngageX + 0.40f, 0.30f, 0.0, kRightEngageX + 0.40f, 0.30f, 0.0);
    const ObservationSceneSnapshot carried_obs = CaptureObs(sim, 0);

    // Record exact live scalar reference at carried_obs capture time to verify bit-for-bit freeze later.
    const AttachmentPadState* lp_at_carry =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad(), 0);
    const AttachmentPadState* rp_at_carry =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::RightPad(), 0);
    ASSERT_NE(lp_at_carry, nullptr);
    ASSERT_NE(rp_at_carry, nullptr);
    ASSERT_TRUE(lp_at_carry->attached && rp_at_carry->attached);
    const double carry_ref_down_n =
            -(lp_at_carry->wrench.force_world.z() + rp_at_carry->wrench.force_world.z());
    const double carry_ref_left_peel_nm = lp_at_carry->wrench.peel_moment_nm;
    const double carry_ref_right_peel_nm = rp_at_carry->wrench.peel_moment_nm;
    const Vector3d carry_ref_payload_pos = GetPayloadWorldPosition(sim, 0);
    EXPECT_NEAR(carry_ref_down_n, kPayloadMassKg * kGravity, 0.6);

    // Phase B2: Advance simulation & apply a safe asymmetric wrist offset (below 1.6 N*m break limit)
    // to measurably shift left/right load sharing while holding pre_grasp_obs & carried_obs unrendered!
    DriveEnvSteps(sim, 0, 80,
                  kLeftEngageX + 0.40f, 0.305f, 0.0,
                  kRightEngageX + 0.40f, 0.295f, 0.0);
    const ObservationSceneSnapshot tilted_obs = CaptureObs(sim, 0);

    // Phase C: Move to drop_table (+0.56 m), lower, RELEASE BOTH PADS, retract arms, and let
    // payload settle so live state completely diverges from pre_grasp_obs, carried_obs, and tilted_obs!
    for (int s = 1; s <= 8; ++s) {
        const RealType dx = static_cast<RealType>(0.40 + 0.16 * static_cast<double>(s) / 8.0);
        DriveEnvSteps(sim, 0, 16, kLeftEngageX + dx, 0.30f, 0.0, kRightEngageX + dx, 0.30f, 0.0);
    }
    for (int s = 1; s <= 12; ++s) {
        const RealType z_cmd = static_cast<RealType>(0.30 * (1.0 - static_cast<double>(s) / 12.0));
        DriveEnvSteps(sim, 0, 18,
                      kLeftEngageX + static_cast<RealType>(kDropTableCenterX), z_cmd, 0.0,
                      kRightEngageX + static_cast<RealType>(kDropTableCenterX), z_cmd, 0.0);
    }
    ASSERT_TRUE(sim.GetRuntimeScene()->ReleaseAttachmentPad(DualArmWorkstation::LeftPad()));
    ASSERT_TRUE(sim.GetRuntimeScene()->ReleaseAttachmentPad(DualArmWorkstation::RightPad()));
    DriveEnvSteps(sim, 0, 160,
                  static_cast<RealType>(kDropTableCenterX - 0.06), 0.25f, 0.0,
                  static_cast<RealType>(kDropTableCenterX + 0.06), 0.25f, 0.0);
    const ObservationSceneSnapshot post_release_obs = CaptureObs(sim, 0);

    // Confirm LIVE world is now completely detached, zero-load, and payload sits on drop_table.
    const AttachmentPadState* lp_live_after =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::LeftPad(), 0);
    const AttachmentPadState* rp_live_after =
            sim.GetRuntimeScene()->GetAttachmentPadState(DualArmWorkstation::RightPad(), 0);
    ASSERT_NE(lp_live_after, nullptr);
    ASSERT_NE(rp_live_after, nullptr);
    EXPECT_FALSE(lp_live_after->attached);
    EXPECT_FALSE(rp_live_after->attached);
    EXPECT_NEAR(lp_live_after->wrench.force_world.norm(), 0.0, 1.0e-6);
    EXPECT_NEAR(rp_live_after->wrench.force_world.norm(), 0.0, 1.0e-6);
    EXPECT_GT(GetPayloadWorldPosition(sim, 0).x(), kDropTableCenterX - 0.06);

    // NOW materialize ALL historical snapshots AFTER live state has moved on and released!
    const MaterializedObservation pre_grasp = materialize_from_snapshot(pre_grasp_obs);
    const MaterializedObservation carried = materialize_from_snapshot(carried_obs);
    const MaterializedObservation tilted = materialize_from_snapshot(tilted_obs);
    const MaterializedObservation post_release = materialize_from_snapshot(post_release_obs);

    EXPECT_LT(pre_grasp_obs.simulation_tick, carried_obs.simulation_tick);
    EXPECT_LT(carried_obs.simulation_tick, tilted_obs.simulation_tick);
    EXPECT_LT(tilted_obs.simulation_tick, post_release_obs.simulation_tick);

    // Historical pre_grasp snapshot stays unattached & ~0 N at pickup_table.
    EXPECT_FALSE(pre_grasp.both_attached);
    EXPECT_NEAR(pre_grasp.combined_downward_force_n, 0.0, 1.0e-6);
    EXPECT_NEAR(pre_grasp.payload_pos.x(), 0.0, 0.03);

    // Historical carried snapshot preserves EXACT bit-for-bit carried wrench, attachment status,
    // and elevated payload pose even though live pads are now detached and payload is on drop_table!
    EXPECT_TRUE(carried.both_attached);
    EXPECT_DOUBLE_EQ(carried.combined_downward_force_n, carry_ref_down_n);
    EXPECT_DOUBLE_EQ(carried.left_peel_nm, carry_ref_left_peel_nm);
    EXPECT_DOUBLE_EQ(carried.right_peel_nm, carry_ref_right_peel_nm);
    EXPECT_NEAR((carried.payload_pos - carry_ref_payload_pos).norm(), 0.0, 1.0e-6);
    EXPECT_GT(carried.payload_pos.z(), kTableTopZ + kPayloadHalfZ + 0.24);

    // Intermediate tilted snapshot froze a distinctly shifted load distribution while still attached!
    EXPECT_TRUE(tilted.both_attached);
    EXPECT_GT(std::abs(tilted.left_peel_nm - carried.left_peel_nm) +
                      std::abs(tilted.right_peel_nm - carried.right_peel_nm),
              0.02);

    // Post-release snapshot reflects detached 0 N state on drop_table.
    EXPECT_FALSE(post_release.both_attached);
    EXPECT_NEAR(post_release.combined_downward_force_n, 0.0, 1.0e-6);
    EXPECT_GT(post_release.payload_pos.x(), kDropTableCenterX - 0.06);

    // Verify deferred-rendered pixel geometry & stereo disparity match exact SAME-TICK frozen poses!
    double u_l_pre = 0, v_l_pre = 0, d_l_pre = 0;
    double u_r_pre = 0, v_r_pre = 0, d_r_pre = 0;
    double u_l_car = 0, v_l_car = 0, d_l_car = 0;
    double u_r_car = 0, v_r_car = 0, d_r_car = 0;
    double u_l_rel = 0, v_l_rel = 0, d_l_rel = 0;
    double u_lw_car = 0, v_lw_car = 0, d_lw_car = 0;
    double u_rw_car = 0, v_rw_car = 0, d_rw_car = 0;

    ASSERT_GT(find_payload_pixels(*pre_grasp.stereo.left, &u_l_pre, &v_l_pre, &d_l_pre), 80);
    ASSERT_GT(find_payload_pixels(*pre_grasp.stereo.right, &u_r_pre, &v_r_pre, &d_r_pre), 80);
    ASSERT_GT(find_payload_pixels(*carried.stereo.left, &u_l_car, &v_l_car, &d_l_car), 80);
    ASSERT_GT(find_payload_pixels(*carried.stereo.right, &u_r_car, &v_r_car, &d_r_car), 80);
    ASSERT_GT(find_payload_pixels(*post_release.stereo.left, &u_l_rel, &v_l_rel, &d_l_rel), 80);
    ASSERT_GT(find_payload_pixels(*carried.left_wrist, &u_lw_car, &v_lw_car, &d_lw_car), 40);
    ASSERT_GT(find_payload_pixels(*carried.right_wrist, &u_rw_car, &v_rw_car, &d_rw_car), 40);

    // 1. Head stereo left/right disparity matches analytical fx * B / Z_front_face from frozen carried pose.
    const double head_y = carried.stereo.left->GetExtrinsics().world_position.y();
    const double z_front_car = (carried.payload_pos.y() - kPayloadHalfY) - head_y;
    const double expected_disp_car = 110.0 * 0.08 / z_front_car;
    EXPECT_NEAR(u_l_car - u_r_car, expected_disp_car, 1.5);
    EXPECT_NEAR(v_l_car, v_r_car, 0.75);
    EXPECT_NEAR(d_l_car, z_front_car, 0.03);

    // 2. Lifting +0.30 m & carrying +0.40 m visibly shifts payload UP (-v) and RIGHT (+u) in head camera.
    EXPECT_LT(v_l_car, v_l_pre - 18.0);
    EXPECT_GT(u_l_car, u_l_pre + 25.0);
    // Lowering onto drop_table (+0.56 m) shifts payload DOWN (+v) and further RIGHT (+u).
    EXPECT_GT(v_l_rel, v_l_car + 18.0);
    EXPECT_GT(u_l_rel, u_l_car + 8.0);

    // 3. Both wrist cameras see the carried payload at close working distance (< 0.40 m).
    EXPECT_LT(d_lw_car, 0.40);
    EXPECT_LT(d_rw_car, 0.40);

    // 4. Even after a full simulation Reset() (advancing simulation_epoch and wiping live attachments),
    //    re-materializing the historical carried_obs snapshot still reproduces bit-for-bit identical
    //    pixels, timestamps, attachment status, and 4-component pad wrenches!
    ASSERT_TRUE(sim.Reset());
    const MaterializedObservation carried_after_reset = materialize_from_snapshot(carried_obs);
    EXPECT_EQ(carried_after_reset.stereo.simulation_tick, carried_obs.simulation_tick);
    EXPECT_EQ(carried_after_reset.stereo.simulation_epoch, carried_obs.simulation_epoch);
    EXPECT_TRUE(carried_after_reset.both_attached);
    EXPECT_DOUBLE_EQ(carried_after_reset.combined_downward_force_n, carry_ref_down_n);
    EXPECT_DOUBLE_EQ(carried_after_reset.left_peel_nm, carry_ref_left_peel_nm);
    EXPECT_DOUBLE_EQ(carried_after_reset.right_peel_nm, carry_ref_right_peel_nm);
    double u_replay = 0, v_replay = 0, d_replay = 0;
    ASSERT_GT(find_payload_pixels(*carried_after_reset.stereo.left, &u_replay, &v_replay, &d_replay), 80);
    EXPECT_NEAR(u_replay, u_l_car, 1.0e-6);
    EXPECT_NEAR(v_replay, v_l_car, 1.0e-6);

    ws.Destroy();
}

TEST(TestDualArmManipulationE2E, AsyncWorkerHistoricalSnapshotFreezesVisionAndAttachmentWrench) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        GTEST_SKIP() << "MuJoCo CPU backend unavailable";
    }
    HeadlessRenderContext context;
    if (!context.Initialize()) {
        GTEST_SKIP() << "Headless EGL unavailable: " << context.GetLastError();
    }

    DualArmWorkstation ws = BuildDualArmWorkstation("async_snapshot_freeze");
    ASSERT_NE(ws.world_root, nullptr);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.fixed_time_step = static_cast<RealType>(kFixedDt);
    sim.SetPhysicsWorldSettings(settings);
    ASSERT_TRUE(sim.SetAsyncSteppingEnabled(true)) << sim.GetLastError();
    ASSERT_TRUE(sim.BuildWorldFromScene(ws.world_root)) << sim.GetLastError();

    auto wait_until = [&](auto&& predicate) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < deadline) {
            sim.AdvanceRealtime(0);
            if (predicate()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        sim.AdvanceRealtime(0);
        return predicate();
    };
    ASSERT_TRUE(wait_until([&] { return !sim.IsAsyncOperationPending(); }));
    ASSERT_TRUE(sim.IsWorldReady()) << sim.GetLastError();

    auto set_async_arm_targets = [&](RealType lx, RealType lz, RealType rx, RealType rz) {
        auto* rt = sim.GetRuntimeScene();
        ASSERT_NE(rt, nullptr);
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "head_yaw", 0.0));
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "left_x", lx));
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "left_z", lz));
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "left_pitch", 0.0));
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "right_x", rx));
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "right_z", rz));
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "right_pitch", 0.0));
    };

    auto async_drive = [&](int steps,
                           RealType lx, RealType lz,
                           RealType rx, RealType rz) {
        for (int i = 0; i < steps; ++i) {
            ASSERT_TRUE(sim.RequestStep([&](RealType) {
                if (i == 0) {
                    set_async_arm_targets(lx, lz, rx, rz);
                }
            })) << sim.GetLastError();
            ASSERT_TRUE(wait_until([&] { return !sim.IsAsyncOperationPending(); }));
            ASSERT_FALSE(sim.IsFaulted()) << sim.GetLastError();
        }
    };

    // 1. Approach payload on the background async worker.
    async_drive(180, kLeftEngageX, 0.0, kRightEngageX, 0.0);

    // 2. Create dual Weld attachments via QueuedPhysicsWorld on the async worker, then lift +0.25 m.
    DynamicAttachmentHandle left_h;
    DynamicAttachmentHandle right_h;
    ASSERT_TRUE(sim.RequestStep([&](RealType) {
        DynamicAttachmentSpec left_spec;
        left_spec.attachment_id = "async_left_weld";
        left_spec.type = DynamicAttachmentType::Weld;
        left_spec.body_a = {"DualArmBot", "left_tool/tool_palm"};
        left_spec.body_b = {"payload", "payload"};
        left_spec.capture_current_relative_pose = true;
        left_spec.compliance.solref = {0.004, 1.0};
        left_h = sim.GetRuntimeScene()->CreateDynamicAttachment(left_spec);

        DynamicAttachmentSpec right_spec;
        right_spec.attachment_id = "async_right_weld";
        right_spec.type = DynamicAttachmentType::Weld;
        right_spec.body_a = {"DualArmBot", "right_tool/tool_palm"};
        right_spec.body_b = {"payload", "payload"};
        right_spec.capture_current_relative_pose = true;
        right_spec.compliance.solref = {0.004, 1.0};
        right_h = sim.GetRuntimeScene()->CreateDynamicAttachment(right_spec);
    })) << sim.GetLastError();
    ASSERT_TRUE(wait_until([&] { return !sim.IsAsyncOperationPending(); }));
    ASSERT_TRUE(left_h.IsValid());
    ASSERT_TRUE(right_h.IsValid());

    for (int s = 1; s <= 10; ++s) {
        const RealType z_cmd = static_cast<RealType>(0.25 * static_cast<double>(s) / 10.0);
        async_drive(16, kLeftEngageX, z_cmd, kRightEngageX, z_cmd);
    }
    async_drive(160, kLeftEngageX, 0.25f, kRightEngageX, 0.25f);

    // 3. Capture historical observation snapshot at carried Tick T_carried (DO NOT render yet!).
    const ObservationSceneSnapshot carried_obs = CaptureObs(sim, 0);
    ASSERT_TRUE(carried_obs.has_simulation_state);
    ASSERT_NE(carried_obs.GetPhysicsState(), nullptr);

    // 4. Release BOTH attachments on the async worker & retract arms so payload falls onto table.
    ASSERT_TRUE(sim.RequestStep([&](RealType) {
        EXPECT_TRUE(sim.GetRuntimeScene()->ReleaseDynamicAttachment(left_h));
        EXPECT_TRUE(sim.GetRuntimeScene()->ReleaseDynamicAttachment(right_h));
        set_async_arm_targets(0.0, 0.25f, 0.0, 0.25f);
    })) << sim.GetLastError();
    ASSERT_TRUE(wait_until([&] { return !sim.IsAsyncOperationPending(); }));
    async_drive(180, 0.0, 0.25f, 0.0, 0.25f);

    const ObservationSceneSnapshot released_obs = CaptureObs(sim, 0);
    EXPECT_GT(released_obs.simulation_tick, carried_obs.simulation_tick);

    // 5. Render BOTH historical carried_obs AND released_obs AFTER live async worker has dropped box.
    RenderProductDesc stereo_desc;
    stereo_desc.width = 160;
    stereo_desc.height = 120;
    stereo_desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::InstanceId};
    stereo_desc.device = RenderDevice::Cpu;
    StereoCameraSensor head_stereo_sensor(ws.head_stereo, ws.world_root, stereo_desc);

    const StereoCameraFrame carried_stereo = head_stereo_sensor.Capture(carried_obs);
    const StereoCameraFrame released_stereo = head_stereo_sensor.Capture(released_obs);
    EXPECT_EQ(carried_stereo.simulation_tick, carried_obs.simulation_tick);
    EXPECT_EQ(released_stereo.simulation_tick, released_obs.simulation_tick);

    // Historical carried_obs still exposes active attachments carrying ~9.81 N and elevated payload!
    const DynamicAttachmentState* hist_left = carried_obs.FindDynamicAttachment(left_h);
    const DynamicAttachmentState* hist_right = carried_obs.FindDynamicAttachment(right_h);
    ASSERT_NE(hist_left, nullptr);
    ASSERT_NE(hist_right, nullptr);
    EXPECT_TRUE(hist_left->active && hist_right->active);
    EXPECT_EQ(hist_left->wrench_validity, AttachmentWrenchValidity::Valid);
    EXPECT_EQ(hist_right->wrench_validity, AttachmentWrenchValidity::Valid);
    const double hist_down_n = -(hist_left->force_world.z() + hist_right->force_world.z());
    EXPECT_NEAR(hist_down_n, kPayloadMassKg * kGravity, 0.6);

    const PhysicsLinkState* hist_payload = carried_obs.FindLinkState("payload", "payload");
    const PhysicsLinkState* live_payload = released_obs.FindLinkState("payload", "payload");
    ASSERT_NE(hist_payload, nullptr);
    ASSERT_NE(live_payload, nullptr);
    EXPECT_GT(hist_payload->global_transform.translation().z(), kTableTopZ + kPayloadHalfZ + 0.18);
    EXPECT_NEAR(live_payload->global_transform.translation().z(), kTableTopZ + kPayloadHalfZ, 0.03);

    // Released snapshot has NO active attachments anymore.
    EXPECT_EQ(released_obs.FindDynamicAttachment(left_h), nullptr);
    EXPECT_EQ(released_obs.FindDynamicAttachment(right_h), nullptr);

    // Visual cross-check: carried historical render shows payload higher (-v) than released render.
    auto mean_payload_v = [](const RenderFrame& frame) -> double {
        const auto inst_buf = frame.Get(RenderOutputType::InstanceId);
        EXPECT_NE(inst_buf, nullptr);
        std::uint32_t payload_id = 0;
        for (const auto& [id, path] : frame.GetInstancePaths()) {
            if (path.find("payload") != std::string::npos) {
                payload_id = id;
                break;
            }
        }
        const int w = inst_buf->GetWidth();
        const int h = inst_buf->GetHeight();
        const auto* ids = static_cast<const std::uint32_t*>(inst_buf->GetData());
        double sum_v = 0.0;
        int count = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                if (ids[y * w + x] == payload_id) {
                    sum_v += static_cast<double>(y) + 0.5;
                    ++count;
                }
            }
        }
        EXPECT_GT(count, 80);
        return count > 0 ? sum_v / static_cast<double>(count) : 0.0;
    };
    EXPECT_LT(mean_payload_v(*carried_stereo.left), mean_payload_v(*released_stereo.left) - 12.0);

    sim.ClearWorld();
    ASSERT_TRUE(wait_until([&] { return !sim.IsWorkerRetiring(); }));
    ws.Destroy();
}

TEST(TestDualArmManipulationE2E, S43b_DualArmDynamicCarryTouchdownContactWrenchAndRelease) {
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) GTEST_SKIP();

    DualArmWorkstationConfig cfg;
    cfg.max_peel_moment_nm = 4.0;
    cfg.overload_break_time_s = 0.05;
    cfg.palm_collision_plate = true;
    cfg.constraint_time_constant = 0.015;
    DualArmWorkstation ws = BuildDualArmWorkstation("s43b_dynamic_carry_contact", cfg);

    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, -static_cast<RealType>(kGravity)};
    settings.fixed_time_step = static_cast<RealType>(kFixedDt);
    settings.dynamic_attachment_pool = DynamicAttachmentPoolSettings::Auto();
    sim.SetPhysicsWorldSettings(settings);
    sim.SetPaused(false);
    ASSERT_TRUE(sim.BuildWorldFromScene(ws.world_root)) << sim.GetLastError();

    auto drive = [&](int steps, RealType lx, RealType lz, RealType rx, RealType rz) {
        auto* rt = sim.GetRuntimeScene();
        ASSERT_NE(rt, nullptr);
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "left_x", lx));
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "left_z", lz));
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "right_x", rx));
        ASSERT_TRUE(rt->SetJointPositionTarget("DualArmBot", "right_z", rz));
        for (int i = 0; i < steps; ++i) {
            ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        }
    };

    // 1. Approach smoothly (220 steps) to 1.0 mm pad standoff (1.5 mm palm_col clearance) and engage both pads.
    const RealType close_lx = kLeftEngageX + static_cast<RealType>(0.004);
    const RealType close_rx = kRightEngageX - static_cast<RealType>(0.004);
    DriveEnvSteps(sim, 0, 220, close_lx, 0.0f, 0.0f, close_rx, 0.0f, 0.0f);
    std::string err;
    ASSERT_TRUE(sim.GetWorld()->AttachAttachmentPad(DualArmWorkstation::LeftPad(), {}, 0, nullptr, &err).IsValid())
            << err;
    ASSERT_TRUE(sim.GetWorld()->AttachAttachmentPad(DualArmWorkstation::RightPad(), {}, 0, nullptr, &err).IsValid())
            << err;

    // 2. Lift-off (+0.18 m Z) and dynamic lateral carry (+0.56 m X over drop_table).
    for (int s = 1; s <= 10; ++s) {
        const RealType z = static_cast<RealType>(0.18 * static_cast<double>(s) / 10.0);
        drive(20, close_lx, z, close_rx, z);
    }
    for (int s = 1; s <= 20; ++s) {
        const RealType dx = static_cast<RealType>(kDropTableCenterX * static_cast<double>(s) / 20.0);
        drive(20, close_lx + dx, 0.18f, close_rx + dx, 0.18f);
    }
    drive(80, close_lx + static_cast<RealType>(kDropTableCenterX), 0.18f,
          close_rx + static_cast<RealType>(kDropTableCenterX), 0.18f);

    // Free-air carry: zero unilateral palm<->payload contact; combined == constraint!
    const auto* lp_air = sim.GetWorld()->GetAttachmentPadState(DualArmWorkstation::LeftPad(), 0);
    const auto* rp_air = sim.GetWorld()->GetAttachmentPadState(DualArmWorkstation::RightPad(), 0);
    ASSERT_NE(lp_air, nullptr);
    ASSERT_NE(rp_air, nullptr);
    EXPECT_TRUE(lp_air->attached && rp_air->attached);
    EXPECT_TRUE(lp_air->wrench.direct_contact_observable && rp_air->wrench.direct_contact_observable);
    EXPECT_EQ(lp_air->wrench.direct_contact_count, 0u);
    EXPECT_EQ(rp_air->wrench.direct_contact_count, 0u);
    EXPECT_NEAR((lp_air->wrench.combined_force_world - lp_air->wrench.force_world).norm(), 0.0, 1e-12);
    EXPECT_NEAR((rp_air->wrench.combined_force_world - rp_air->wrench.force_world).norm(), 0.0, 1e-12);

    // 3. Controlled touchdown onto drop_table + slight inward palm squeeze (+0.008 m per side) so
    //    both palm collision plates exert unilateral contact on payload while payload rests on drop_table.
    const RealType drop_lx = close_lx + static_cast<RealType>(kDropTableCenterX);
    const RealType drop_rx = close_rx + static_cast<RealType>(kDropTableCenterX);
    for (int s = 1; s <= 10; ++s) {
        const RealType z = static_cast<RealType>(0.18 * (1.0 - static_cast<double>(s) / 10.0));
        drive(20, drop_lx, z, drop_rx, z);
    }
    drive(120, drop_lx + 0.030f, -0.002f, drop_rx - 0.030f, -0.002f);

    const auto* lp_td = sim.GetWorld()->GetAttachmentPadState(DualArmWorkstation::LeftPad(), 0);
    const auto* rp_td = sim.GetWorld()->GetAttachmentPadState(DualArmWorkstation::RightPad(), 0);
    ASSERT_NE(lp_td, nullptr);
    ASSERT_NE(rp_td, nullptr);
    ASSERT_TRUE(lp_td->attached && rp_td->attached);
    EXPECT_EQ(lp_td->overload.overload_break_count, 0u);
    EXPECT_EQ(rp_td->overload.overload_break_count, 0u);
    EXPECT_GT(lp_td->wrench.direct_contact_count, 0u);
    EXPECT_GT(rp_td->wrench.direct_contact_count, 0u);
    // Left palm pushes +X -> payload reacts -X on left palm; right palm pushes -X -> payload reacts +X on right palm.
    EXPECT_LT(lp_td->wrench.direct_contact_force_world.x(), -1.0);
    EXPECT_GT(rp_td->wrench.direct_contact_force_world.x(), 1.0);
    for (const auto* st : {lp_td, rp_td}) {
        EXPECT_TRUE(st->wrench.combined_force_observable && st->wrench.combined_torque_observable);
        EXPECT_NEAR((st->wrench.combined_force_world -
                     (st->wrench.force_world + st->wrench.direct_contact_force_world))
                            .norm(),
                    0.0, 1e-11);
        EXPECT_NEAR((st->wrench.combined_torque_at_ref_world -
                     (st->wrench.total_torque_at_ref_world + st->wrench.direct_contact_torque_at_ref_world))
                            .norm(),
                    0.0, 1e-11);
    }

    // Frozen ObservationSceneSnapshot at touchdown preserves exact direct_contact & combined wrenches!
    const ObservationSceneSnapshot td_obs = CaptureObs(sim, 0);
    const AttachmentPadState* snap_lp = td_obs.FindAttachmentPad(DualArmWorkstation::LeftPad());
    ASSERT_NE(snap_lp, nullptr);
    EXPECT_EQ(snap_lp->wrench.direct_contact_count, lp_td->wrench.direct_contact_count);
    EXPECT_NEAR((snap_lp->wrench.combined_force_world - lp_td->wrench.combined_force_world).norm(), 0.0, 1e-12);

    // 4. Active release, retract, and settle on drop_table.
    ASSERT_TRUE(sim.GetWorld()->ReleaseAttachmentPad(DualArmWorkstation::LeftPad(), 0));
    ASSERT_TRUE(sim.GetWorld()->ReleaseAttachmentPad(DualArmWorkstation::RightPad(), 0));
    drive(180, drop_lx - 0.10f, 0.05f, drop_rx + 0.10f, 0.05f);

    const PhysicsLinkState* final_payload = nullptr;
    for (const auto& r : sim.GetWorld()->GetSceneState().robots) {
        if (r.name == "payload" && !r.links.empty()) {
            final_payload = &r.links[0];
        }
    }
    ASSERT_NE(final_payload, nullptr);
    EXPECT_NEAR(final_payload->global_transform.translation().x(), kDropTableCenterX, 0.04);
    EXPECT_NEAR(final_payload->global_transform.translation().z(), kTableTopZ + kPayloadHalfZ, 0.02);

    sim.ClearWorld();
    ws.Destroy();
}

} // namespace gobot
