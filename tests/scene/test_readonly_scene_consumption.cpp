/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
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
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/sha256.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/attachment_pad_3d.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/physics_settings.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/capsule_shape_3d.hpp"
#include "gobot/scene/resources/convex_mesh_shape_3d.hpp"
#include "gobot/scene/resources/cylinder_shape_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/physics_material_3d.hpp"
#include "gobot/scene/resources/sphere_shape_3d.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_descriptor.hpp"
#include "gobot/scene/scene_identity.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace {

using namespace gobot;

struct TempProject {
    std::filesystem::path dir;
    ProjectSettings settings;

    explicit TempProject(const std::string& tag) {
        dir = std::filesystem::temp_directory_path() / ("gobot_s42_" + tag);
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        EXPECT_TRUE(settings.SetProjectPath(dir.string()));
        SceneInitializer::Init();
    }

    ~TempProject() {
        SceneInitializer::Destroy();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::string ReadWholeFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    EXPECT_TRUE(ifs.is_open()) << "Failed to open " << path;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

BoxShape3D* MakeBox(const Vector3& size) {
    auto* box = Object::New<BoxShape3D>();
    box->SetSize(size);
    return box;
}

Robot3D* CreateSharedToolScene(const std::string& pad_name = "suction_pad") {
    auto* tool = Object::New<Robot3D>();
    tool->SetName("EndEffector");

    auto* palm = Object::New<Link3D>();
    palm->SetName("palm");
    palm->SetStableId("palm_link");
    palm->SetHasInertial(true);
    palm->SetMass(static_cast<RealType>(0.4));
    palm->SetInertiaDiagonal(Vector3{0.002, 0.002, 0.002});
    auto* palm_col = Object::New<CollisionShape3D>();
    palm_col->SetName("palm_col");
    palm_col->SetStableId("palm_col");
    auto box = MakeRef<BoxShape3D>();
    box->SetSize(Vector3{0.08, 0.08, 0.04});
    palm_col->SetShape(box);
    palm->AddChild(palm_col);

    auto* pad = Object::New<AttachmentPad3D>();
    pad->SetName(pad_name);
    pad->SetStableId("main_pad");
    pad->SetPosition(Vector3{0.0, 0.0, -0.05});
    pad->SetMechanism(AttachmentPadMechanism::Vacuum);
    pad->SetConstraintType(AttachmentPadConstraintType::Weld);
    pad->SetPadNormal(Vector3{0.0, 0.0, -1.0});
    pad->SetPadRadius(0.035);
    pad->SetContactPointOffsets({
            Vector3{-0.02, -0.02, 0.0},
            Vector3{-0.02, 0.02, 0.0},
            Vector3{0.02, -0.02, 0.0},
            Vector3{0.02, 0.02, 0.0},
    });
    pad->SetEngagementDistance(0.015);
    pad->SetMaxAlignmentAngleDeg(15.0);
    pad->SetMinEngagedPoints(3);
    pad->SetMaxNormalTensionN(75.0);
    pad->SetMaxTangentialShearN(35.0);
    pad->SetMaxPeelMomentNm(4.0);
    pad->SetMaxTwistMomentNm(3.5);
    pad->SetOverloadBreakTimeS(0.05);
    palm->AddChild(pad);

    auto* wrist_cam = Object::New<Camera3D>();
    wrist_cam->SetName("wrist_camera");
    wrist_cam->SetStableId("wrist_cam");
    wrist_cam->SetFrameId("wrist_optical");
    wrist_cam->SetPosition(Vector3{0.04, 0.0, -0.02});
    wrist_cam->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    wrist_cam->SetPinholeIntrinsics(640, 480, 525.0, 525.0, 319.5, 239.5);
    wrist_cam->SetNear(static_cast<RealType>(0.02));
    wrist_cam->SetFar(static_cast<RealType>(20.0));
    palm->AddChild(wrist_cam);

    auto* jaw_joint = Object::New<Joint3D>();
    jaw_joint->SetName("jaw_joint");
    jaw_joint->SetStableId("jaw_joint");
    jaw_joint->SetJointType(JointType::Prismatic);
    jaw_joint->SetParentLink("palm");
    jaw_joint->SetChildLink("jaw_link");
    jaw_joint->SetAxis(Vector3::UnitX());
    jaw_joint->SetLowerLimit(static_cast<RealType>(-0.05));
    jaw_joint->SetUpperLimit(static_cast<RealType>(0.05));
    jaw_joint->SetDriveMode(JointDriveMode::Position);
    jaw_joint->SetDriveStiffness(static_cast<RealType>(80.0));
    jaw_joint->SetDriveDamping(static_cast<RealType>(4.0));
    jaw_joint->SetEffortLimit(static_cast<RealType>(30.0));
    jaw_joint->SetJointReferencePosition(static_cast<RealType>(0.0));
    jaw_joint->SetInitialPosition(static_cast<RealType>(0.015));

    auto* jaw_link = Object::New<Link3D>();
    jaw_link->SetName("jaw_link");
    jaw_link->SetStableId("jaw_link");
    jaw_link->SetHasInertial(true);
    jaw_link->SetMass(static_cast<RealType>(0.1));
    jaw_link->SetInertiaDiagonal(Vector3{0.0005, 0.0005, 0.0005});
    jaw_joint->AddChild(jaw_link);
    palm->AddChild(jaw_joint);

    tool->AddChild(palm);
    return tool;
}

Robot3D* CreateDualArmRobotScene() {
    auto* robot = Object::New<Robot3D>();
    robot->SetName("DualArmBot");
    robot->SetStableId("dual_arm_bot");

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(10.0));
    base->SetInertiaDiagonal(Vector3{0.2, 0.2, 0.2});
    robot->AddChild(base);

    // Stereo head camera mounted on base_link
    auto* head_cam = Object::New<Camera3D>();
    head_cam->SetName("stereo_head");
    head_cam->SetStableId("stereo_head");
    head_cam->SetFrameId("head_stereo_link");
    head_cam->SetPosition(Vector3{0.15, 0.0, 0.65});
    head_cam->SetOpticalFrame(CameraOpticalFrame::OpenGL);
    head_cam->SetResolution(1280, 720);
    head_cam->SetFovy(static_cast<RealType>(68.0));
    head_cam->SetStereoBaseline(static_cast<RealType>(0.065));
    base->AddChild(head_cam);

    // Left arm joint -> left_flange + left_aux_flange
    auto* left_j = Object::New<Joint3D>();
    left_j->SetName("left_arm_joint");
    left_j->SetStableId("left_arm_joint");
    left_j->SetJointType(JointType::Revolute);
    left_j->SetParentLink("base_link");
    left_j->SetChildLink("left_flange");
    left_j->SetAxis(Vector3::UnitY());
    left_j->SetPosition(Vector3{0.0, 0.25, 0.40});
    left_j->SetLowerLimit(static_cast<RealType>(-2.0));
    left_j->SetUpperLimit(static_cast<RealType>(2.0));
    left_j->SetDriveMode(JointDriveMode::Position);
    left_j->SetDriveStiffness(static_cast<RealType>(150.0));
    left_j->SetDriveDamping(static_cast<RealType>(12.0));
    left_j->SetEffortLimit(static_cast<RealType>(80.0));
    left_j->SetJointReferencePosition(static_cast<RealType>(0.0));
    left_j->SetInitialPosition(static_cast<RealType>(0.45));
    left_j->SetInitialVelocity(static_cast<RealType>(0.25));

    auto* left_flange = Object::New<Link3D>();
    left_flange->SetName("left_flange");
    left_flange->SetStableId("left_flange");
    left_flange->SetPosition(Vector3{0.25, 0.0, 0.0});
    left_flange->SetHasInertial(true);
    left_flange->SetMass(static_cast<RealType>(1.5));
    left_flange->SetInertiaDiagonal(Vector3{0.01, 0.01, 0.01});
    left_j->AddChild(left_flange);
    base->AddChild(left_j);

    // Secondary flange on base for remount stability testing
    auto* aux_j = Object::New<Joint3D>();
    aux_j->SetName("left_aux_joint");
    aux_j->SetJointType(JointType::Fixed);
    aux_j->SetParentLink("base_link");
    aux_j->SetChildLink("left_aux_flange");
    aux_j->SetPosition(Vector3{0.05, 0.30, 0.45});
    auto* aux_flange = Object::New<Link3D>();
    aux_flange->SetName("left_aux_flange");
    aux_flange->SetHasInertial(true);
    aux_flange->SetMass(static_cast<RealType>(0.5));
    aux_flange->SetInertiaDiagonal(Vector3{0.005, 0.005, 0.005});
    aux_j->AddChild(aux_flange);
    base->AddChild(aux_j);

    // Right arm joint -> right_flange
    auto* right_j = Object::New<Joint3D>();
    right_j->SetName("right_arm_joint");
    right_j->SetStableId("right_arm_joint");
    right_j->SetJointType(JointType::Revolute);
    right_j->SetParentLink("base_link");
    right_j->SetChildLink("right_flange");
    right_j->SetAxis(Vector3::UnitY());
    right_j->SetPosition(Vector3{0.0, -0.25, 0.40});
    right_j->SetLowerLimit(static_cast<RealType>(-2.0));
    right_j->SetUpperLimit(static_cast<RealType>(2.0));
    right_j->SetDriveMode(JointDriveMode::Position);
    right_j->SetDriveStiffness(static_cast<RealType>(150.0));
    right_j->SetDriveDamping(static_cast<RealType>(12.0));
    right_j->SetEffortLimit(static_cast<RealType>(80.0));
    right_j->SetJointReferencePosition(static_cast<RealType>(0.0));
    right_j->SetInitialPosition(static_cast<RealType>(-0.30));

    auto* right_flange = Object::New<Link3D>();
    right_flange->SetName("right_flange");
    right_flange->SetStableId("right_flange");
    right_flange->SetPosition(Vector3{0.25, 0.0, 0.0});
    right_flange->SetHasInertial(true);
    right_flange->SetMass(static_cast<RealType>(1.5));
    right_flange->SetInertiaDiagonal(Vector3{0.01, 0.01, 0.01});
    right_j->AddChild(right_flange);
    base->AddChild(right_j);

    return robot;
}

Node* FindChildByNameRecursive(Node* root, const std::string& name) {
    if (root == nullptr) return nullptr;
    if (root->GetName() == name) return root;
    for (std::size_t i = 0; i < root->GetChildCount(); ++i) {
        if (Node* found = FindChildByNameRecursive(root->GetChild(static_cast<int>(i)), name)) {
            return found;
        }
    }
    return nullptr;
}

std::string BuildModularWorkstationProject(TempProject& project,
                                           const std::string& tool_rel = "res://tool.jscn",
                                           const std::string& robot_rel = "res://robot.jscn",
                                           const std::string& ws_rel = "res://workstation.jscn") {
    // 1. Save shared tool scene.
    {
        Robot3D* tool = CreateSharedToolScene();
        Ref<PackedScene> packed = MakeRef<PackedScene>();
        EXPECT_TRUE(packed->Pack(tool));
        EXPECT_TRUE(ResourceSaver::Save(packed, tool_rel, ResourceSaverFlags::None));
        Object::Delete(tool);
    }

    // 2. Save robot scene.
    {
        Robot3D* robot = CreateDualArmRobotScene();
        Ref<PackedScene> packed = MakeRef<PackedScene>();
        EXPECT_TRUE(packed->Pack(robot));
        EXPECT_TRUE(ResourceSaver::Save(packed, robot_rel, ResourceSaverFlags::None));
        Object::Delete(robot);
    }

    // 3. Build modular workstation combining robot + 2 instances of the shared tool + payload + table + mesh.
    Ref<PackedScene> tool_res = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(tool_rel, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    Ref<PackedScene> robot_res = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_rel, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    EXPECT_TRUE(tool_res.IsValid());
    EXPECT_TRUE(robot_res.IsValid());

    auto* world = Object::New<Node3D>();
    world->SetName("Workstation");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(0.002));
    ps->SetGravity(Vector3{0.0, 0.0, -9.81});
    ps->SetIntegrator(PhysicsIntegratorType::ImplicitFast);
    ps->SetIterations(60);
    ps->SetMemorySizeMb(16);
    world->AddChild(ps);

    Node* robot_inst = robot_res->Instantiate();
    robot_inst->SetSceneInstance(robot_res);
    world->AddChild(robot_inst);

    Node* left_flange = FindChildByNameRecursive(robot_inst, "left_flange");
    Node* right_flange = FindChildByNameRecursive(robot_inst, "right_flange");
    EXPECT_NE(left_flange, nullptr);
    EXPECT_NE(right_flange, nullptr);

    auto* left_mount = Object::New<Joint3D>();
    left_mount->SetName("left_mount");
    left_mount->SetJointType(JointType::Fixed);
    left_flange->AddChild(left_mount);

    Node* left_tool_inst = tool_res->Instantiate();
    left_tool_inst->SetName("LeftTool");
    left_tool_inst->SetSceneInstance(tool_res);
    EXPECT_TRUE(left_tool_inst->SetPropertyOverride(
            NodePath("."), "stable_id", Variant(std::string("left_tool"))));
    left_mount->AddChild(left_tool_inst);

    auto* right_mount = Object::New<Joint3D>();
    right_mount->SetName("right_mount");
    right_mount->SetJointType(JointType::Fixed);
    right_flange->AddChild(right_mount);

    Node* right_tool_inst = tool_res->Instantiate();
    right_tool_inst->SetName("RightTool");
    right_tool_inst->SetSceneInstance(tool_res);
    EXPECT_TRUE(right_tool_inst->SetPropertyOverride(
            NodePath("."), "stable_id", Variant(std::string("right_tool"))));
    right_mount->AddChild(right_tool_inst);

    // Standalone RigidBody3D payload with explicit stable_id, rotated pose, and initial velocities
    auto* payload = Object::New<RigidBody3D>();
    payload->SetName("PayloadA");
    payload->SetStableId("payload_01");
    payload->SetSemanticLabel("movable_item");
    payload->AddToGroup("dynamic_objects", true);
    payload->SetPosition(Vector3{0.60, 0.0, 0.85});
    payload->SetEulerDegree(Vector3{0.0, 0.0, static_cast<RealType>(90.0)});
    payload->SetHasInertial(true);
    payload->SetMass(static_cast<RealType>(1.25));
    payload->SetInertiaDiagonal(Vector3{0.015, 0.02, 0.025});
    payload->SetInitialLinearVelocity(Vector3{0.15, -0.05, 0.0});
    payload->SetInitialAngularVelocity(Vector3{0.0, 0.25, 0.40});
    auto* payload_col = Object::New<CollisionShape3D>();
    payload_col->SetName("payload_col");
    payload_col->SetStableId("payload_01_col");
    auto pbox = MakeRef<BoxShape3D>();
    pbox->SetSize(Vector3{0.30, 0.24, 0.18});
    payload_col->SetShape(pbox);
    payload->AddChild(payload_col);
    world->AddChild(payload);

    // Loose static box collision shape (worksurface)
    auto* table = Object::New<CollisionShape3D>();
    table->SetName("SupportTable");
    table->SetStableId("support_table");
    table->SetSemanticLabel("support_surface");
    table->AddToGroup("static_surfaces", true);
    table->SetPosition(Vector3{0.60, 0.0, 0.35});
    auto tbox = MakeRef<BoxShape3D>();
    tbox->SetSize(Vector3{0.80, 1.20, 0.70});
    table->SetShape(tbox);
    world->AddChild(table);

    // Loose static mesh shape (verifies content-addressed mesh staging in assets/meshes/)
    auto* mesh_col = Object::New<CollisionShape3D>();
    mesh_col->SetName("StaticWedge");
    mesh_col->SetStableId("static_wedge");
    mesh_col->SetPosition(Vector3{-0.80, 0.0, 0.0});
    auto wedge_mesh = MakeRef<ArrayMesh>();
    MeshSurfaceData wedge_surface;
    wedge_surface.vertices = {
            Vector3{0.0, 0.0, 0.0},
            Vector3{0.2, 0.0, 0.0},
            Vector3{0.0, 0.2, 0.0},
            Vector3{0.0, 0.0, 0.2},
    };
    wedge_surface.indices = {0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3};
    wedge_mesh->SetSurfaces({wedge_surface});
    auto mesh_shape = MakeRef<ConvexMeshShape3D>();
    mesh_shape->SetMesh(wedge_mesh);
    mesh_col->SetShape(mesh_shape);
    world->AddChild(mesh_col);

    Ref<PackedScene> ws_packed = MakeRef<PackedScene>();
    EXPECT_TRUE(ws_packed->Pack(world));
    EXPECT_TRUE(ResourceSaver::Save(ws_packed, ws_rel, ResourceSaverFlags::None));
    Object::Delete(world);
    return ws_rel;
}

TEST(TestReadOnlySceneConsumption, sha256_matches_nist_vectors) {
    EXPECT_EQ(Sha256Hex(""),
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(Sha256Hex("abc"),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(Sha256Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

TEST(TestReadOnlySceneConsumption, modular_scene_extraction_precision_gate_determinism_and_mujoco_parity) {
    TempProject project("modular_extract");
    ProjectSettings::Scope scope(&project.settings);
    const std::string ws_path = BuildModularWorkstationProject(project);

    // 1. Verify D2 precision gate behavior on both f32 and f64 builds.
    ReadOnlySceneExportOptions strict_opts;
    strict_opts.require_double_precision = true;
    strict_opts.include_compiled_mujoco_artifact =
#ifdef GOBOT_HAS_MUJOCO
            true;
#else
            false;
#endif
    ReadOnlySceneExportResult strict_res =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(ws_path, strict_opts);

    ReadOnlySceneExportResult extracted;
    if (ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        ASSERT_TRUE(strict_res.ok) << strict_res.error;
        EXPECT_EQ(strict_res.descriptor.provenance.build_real_precision, "f64");
        EXPECT_FALSE(strict_res.descriptor.provenance.allow_f32_preview);
        extracted = std::move(strict_res);
    } else {
        EXPECT_FALSE(strict_res.ok);
        EXPECT_EQ(strict_res.error_code, ReadOnlySceneExportErrorCode::PrecisionMismatch);
        ReadOnlySceneExportOptions preview_opts = strict_opts;
        preview_opts.require_double_precision = false;
        extracted = ReadOnlySceneExtractor::LoadAndExtractFromPath(ws_path, preview_opts);
        ASSERT_TRUE(extracted.ok) << extracted.error;
        EXPECT_EQ(extracted.descriptor.provenance.build_real_precision, "f32");
        EXPECT_TRUE(extracted.descriptor.provenance.allow_f32_preview);
    }

    const ReadOnlySceneDescriptor& d = extracted.descriptor;
    EXPECT_EQ(d.schema_version, 1u);
    EXPECT_EQ(d.provenance.source_scene_path, "res://workstation.jscn");
    EXPECT_EQ(d.provenance.referenced_scenes.size(), 3u); // robot.jscn, tool.jscn, workstation.jscn
    EXPECT_EQ(d.provenance.staged_assets.size(), 1u);     // static_wedge mesh
    EXPECT_EQ(d.conventions.units, "si_metric");
    EXPECT_EQ(d.conventions.up_axis, "z");
    EXPECT_EQ(d.conventions.quaternion_order, "wxyz");
    EXPECT_EQ(d.conventions.first_step_control_contract, "sync_before_first_step");

    // Physics settings + resolved dynamic attachment pool
    const double real_tol = ReadOnlySceneExtractor::IsDoublePrecisionBuild() ? 1e-12 : 1e-6;
    EXPECT_TRUE(d.physics_settings.has_scene_authored_settings);
    EXPECT_NEAR(d.physics_settings.fixed_time_step_s, 0.002, real_tol);
    EXPECT_EQ(d.physics_settings.integrator, "implicitfast");
    EXPECT_EQ(d.physics_settings.iterations, 60);
    EXPECT_EQ(d.physics_settings.memory_size_mb, 16);
    EXPECT_EQ(d.physics_settings.resolved_dynamic_weld_slots, 2u);
    EXPECT_EQ(d.physics_settings.resolved_dynamic_connect_slots, 0u);

    // Robots: DualArmBot + standalone PayloadA
    ASSERT_EQ(d.robots.size(), 2u);
    const RobotDescriptor* bot = nullptr;
    const RobotDescriptor* payload = nullptr;
    for (const auto& r : d.robots) {
        if (r.identity.name == "DualArmBot") bot = &r;
        if (r.identity.name == "PayloadA") payload = &r;
    }
    ASSERT_NE(bot, nullptr);
    ASSERT_NE(payload, nullptr);
    EXPECT_FALSE(bot->standalone_rigid_body);
    EXPECT_TRUE(payload->standalone_rigid_body);
    EXPECT_EQ(payload->identity.stable_key, "payload_01");
    EXPECT_EQ(payload->identity.stable_id_source, StableIdentitySource::Authored);
    EXPECT_EQ(payload->identity.semantic_label, "movable_item");
    ASSERT_EQ(payload->identity.persistent_groups.size(), 1u);
    EXPECT_EQ(payload->identity.persistent_groups[0], "dynamic_objects");

    // Two distinct scoped AttachmentPad3D instances from shared tool.jscn
    ASSERT_EQ(bot->attachment_pads.size(), 2u);
    EXPECT_NE(bot->attachment_pads[0].identity.stable_id, bot->attachment_pads[1].identity.stable_id);
    EXPECT_EQ(bot->attachment_pads[0].identity.stable_key, "left_tool::main_pad");
    EXPECT_EQ(bot->attachment_pads[1].identity.stable_key, "right_tool::main_pad");
    EXPECT_EQ(bot->attachment_pads[0].host_link_name, "left_mount/palm");
    EXPECT_EQ(bot->attachment_pads[1].host_link_name, "right_mount/palm");
    EXPECT_NEAR(bot->attachment_pads[0].overload_limits.max_peel_moment_nm, 4.0, real_tol);
    EXPECT_DOUBLE_EQ(bot->attachment_pads[0].overload_limits.max_total_force_n, 0.0);
    EXPECT_DOUBLE_EQ(bot->attachment_pads[0].overload_limits.max_total_torque_nm, 0.0);
    EXPECT_NEAR(bot->attachment_pads[0].overload_limits.overload_break_time_s, 0.05, real_tol);

    // Three cameras: stereo head + left wrist + right wrist (all with exact host link ownership)
    ASSERT_EQ(d.cameras.size(), 3u);
    bool found_head = false, found_left_cam = false, found_right_cam = false;
    for (const CameraDescriptor& cam : d.cameras) {
        if (cam.identity.name == "stereo_head") {
            found_head = true;
            EXPECT_EQ(cam.parent_robot_name, "DualArmBot");
            EXPECT_EQ(cam.parent_link_name, "base_link");
            EXPECT_TRUE(cam.local_pose_in_parent_link.has_value());
            EXPECT_NEAR(cam.stereo_baseline_m, 0.065, 1e-6);
            EXPECT_EQ(cam.intrinsics.width, 1280);
            EXPECT_EQ(cam.intrinsics.height, 720);
        } else if (cam.identity.stable_key == "left_tool::wrist_cam") {
            found_left_cam = true;
            EXPECT_EQ(cam.parent_robot_name, "DualArmBot");
            EXPECT_EQ(cam.parent_link_name, "left_mount/palm");
            EXPECT_TRUE(cam.local_pose_in_parent_link.has_value());
            EXPECT_EQ(cam.intrinsics.intrinsics_mode, "pinhole");
            EXPECT_EQ(cam.intrinsics.optical_frame, "opencv");
            EXPECT_NEAR(cam.intrinsics.fx, 525.0, 1e-6);
        } else if (cam.identity.stable_key == "right_tool::wrist_cam") {
            found_right_cam = true;
            EXPECT_EQ(cam.parent_robot_name, "DualArmBot");
            EXPECT_EQ(cam.parent_link_name, "right_mount/palm");
            EXPECT_TRUE(cam.local_pose_in_parent_link.has_value());
        }
    }
    EXPECT_TRUE(found_head);
    EXPECT_TRUE(found_left_cam);
    EXPECT_TRUE(found_right_cam);

    // Loose static shapes: SupportTable + StaticWedge (staged mesh)
    ASSERT_EQ(d.loose_collision_shapes.size(), 2u);

    // State separation & D4 initial_state contract
    EXPECT_EQ(d.initial_state.floating_bases.size(), 1u);
    EXPECT_EQ(d.initial_state.floating_bases[0].robot_name, "PayloadA");
    EXPECT_NEAR(d.initial_state.floating_bases[0].linear_velocity_world_mps[0], 0.15, 1e-6);
    EXPECT_NEAR(d.initial_state.floating_bases[0].angular_velocity_world_radps[2], 0.40, 1e-6);

    bool found_left_arm_init = false;
    for (const auto& ij : d.initial_state.joints) {
        if (ij.joint_name == "left_arm_joint") {
            found_left_arm_init = true;
            EXPECT_NEAR(ij.reference_position, 0.0, 1e-12);
            EXPECT_NEAR(ij.initial_position, 0.45, 1e-6);
            EXPECT_NEAR(ij.initial_velocity, 0.25, 1e-6);
            EXPECT_NEAR(ij.initial_target_position, 0.45, 1e-6);
            EXPECT_NEAR(ij.initial_target_velocity, 0.0, 1e-12);
        }
    }
    EXPECT_TRUE(found_left_arm_init);

    // 2. Write two independent bundles and prove byte-for-byte determinism!
    const std::filesystem::path bundle_a = project.dir / "bundle_a";
    const std::filesystem::path bundle_b = project.dir / "bundle_b";
    std::string write_err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, bundle_a.string(), &write_err)) << write_err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, bundle_b.string(), &write_err)) << write_err;

    EXPECT_EQ(ReadWholeFile(bundle_a / "scene_descriptor.v1.json"),
              ReadWholeFile(bundle_b / "scene_descriptor.v1.json"));
    EXPECT_EQ(ReadWholeFile(bundle_a / "manifest.json"),
              ReadWholeFile(bundle_b / "manifest.json"));
    EXPECT_EQ(ReadWholeFile(bundle_a / "manifest.sha256"),
              ReadWholeFile(bundle_b / "manifest.sha256"));

#ifdef GOBOT_HAS_MUJOCO
    ASSERT_TRUE(d.compiled_physics_artifact.has_value());
    EXPECT_EQ(ReadWholeFile(bundle_a / "compiled_model.xml"),
              ReadWholeFile(bundle_b / "compiled_model.xml"));

    // 3. D4 Native MuJoCo 3.17 verification:
    //    Load exported compiled_model.xml -> verify qpos0 NOT mutated -> apply descriptor.initial_state ->
    //    mj_forward() -> step 25 ticks -> verify exact parity with Gobot SimulationServer!
    char mj_err[1024] = {};
    const std::string xml_path = (bundle_a / "compiled_model.xml").string();
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(
            mj_loadXML(xml_path.c_str(), nullptr, mj_err, sizeof(mj_err)), mj_deleteModel);
    ASSERT_NE(m, nullptr) << mj_err;
    std::unique_ptr<mjData, decltype(&mj_deleteData)> mj_d(mj_makeData(m.get()), mj_deleteData);
    ASSERT_NE(mj_d, nullptr);

    // Verify qpos0 stays at reference_position (0.0), NOT initial_position (0.45)!
    for (const auto& ij : d.initial_state.joints) {
        const int jid = mj_name2id(m.get(), mjOBJ_JOINT, ij.runtime_joint_name.c_str());
        ASSERT_GE(jid, 0) << "Missing runtime joint " << ij.runtime_joint_name;
        const int qadr = m->jnt_qposadr[jid];
        const int dadr = m->jnt_dofadr[jid];
        EXPECT_NEAR(m->qpos0[qadr], ij.reference_position, 1e-6);
        mj_d->qpos[qadr] = ij.initial_position;
        mj_d->qvel[dadr] = ij.initial_velocity;
    }
    for (const auto& fb : d.initial_state.floating_bases) {
        const int jid = mj_name2id(m.get(), mjOBJ_JOINT, fb.runtime_joint_name.c_str());
        ASSERT_GE(jid, 0) << "Missing runtime floating joint " << fb.runtime_joint_name;
        const int qadr = m->jnt_qposadr[jid];
        const int dadr = m->jnt_dofadr[jid];
        mj_d->qpos[qadr + 0] = fb.position_m[0];
        mj_d->qpos[qadr + 1] = fb.position_m[1];
        mj_d->qpos[qadr + 2] = fb.position_m[2];
        mj_d->qpos[qadr + 3] = fb.quaternion_wxyz[0];
        mj_d->qpos[qadr + 4] = fb.quaternion_wxyz[1];
        mj_d->qpos[qadr + 5] = fb.quaternion_wxyz[2];
        mj_d->qpos[qadr + 6] = fb.quaternion_wxyz[3];
        mj_d->qvel[dadr + 0] = fb.linear_velocity_world_mps[0];
        mj_d->qvel[dadr + 1] = fb.linear_velocity_world_mps[1];
        mj_d->qvel[dadr + 2] = fb.linear_velocity_world_mps[2];
        Quaterniond q(fb.quaternion_wxyz[0], fb.quaternion_wxyz[1], fb.quaternion_wxyz[2], fb.quaternion_wxyz[3]);
        q.normalize();
        const Vector3d w_world(fb.angular_velocity_world_radps[0],
                               fb.angular_velocity_world_radps[1],
                               fb.angular_velocity_world_radps[2]);
        const Vector3d w_body = q.conjugate() * w_world;
        mj_d->qvel[dadr + 3] = w_body.x();
        mj_d->qvel[dadr + 4] = w_body.y();
        mj_d->qvel[dadr + 5] = w_body.z();
    }
    mj_forward(m.get(), mj_d.get());

    // Compare initial FK AND 25-step trajectory against Gobot SimulationServer!
    Ref<PackedScene> ws_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(ws_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(ws_scene.IsValid());
    Node* ws_root = ws_scene->Instantiate();
    ASSERT_NE(ws_root, nullptr);
    SimulationServer sim(PhysicsBackendType::MuJoCoCpu, false);
    sim.SetPaused(false);
    ASSERT_TRUE(sim.BuildWorldFromScene(ws_root)) << sim.GetLastError();

    // Verify FK parity after mj_forward before stepping.
    auto check_body_pose = [&](const std::string& gobot_robot, const std::string& gobot_link,
                               const std::string& mj_body_name, double tol) {
        const int bid = mj_name2id(m.get(), mjOBJ_BODY, mj_body_name.c_str());
        ASSERT_GE(bid, 0) << "Missing mj body " << mj_body_name;
        const PhysicsSceneState& st = sim.GetWorld()->GetSceneState();
        bool found = false;
        for (const auto& r : st.robots) {
            if (r.name != gobot_robot) continue;
            for (const auto& l : r.links) {
                if (l.link_name != gobot_link) continue;
                found = true;
                EXPECT_NEAR(l.global_transform.translation().x(), mj_d->xpos[3 * bid + 0], tol);
                EXPECT_NEAR(l.global_transform.translation().y(), mj_d->xpos[3 * bid + 1], tol);
                EXPECT_NEAR(l.global_transform.translation().z(), mj_d->xpos[3 * bid + 2], tol);
            }
        }
        EXPECT_TRUE(found);
    };

    const std::string bot_prefix = d.compiled_physics_artifact->robots[0].name == "DualArmBot"
                                           ? d.compiled_physics_artifact->robots[0].runtime_prefix
                                           : d.compiled_physics_artifact->robots[1].runtime_prefix;
    const std::string payload_prefix = d.compiled_physics_artifact->robots[0].name == "PayloadA"
                                               ? d.compiled_physics_artifact->robots[0].runtime_prefix
                                               : d.compiled_physics_artifact->robots[1].runtime_prefix;
    check_body_pose("DualArmBot", "left_mount/palm", bot_prefix + "left_mount/palm", 1e-5);
    check_body_pose("PayloadA", "PayloadA", payload_prefix + "PayloadA", 1e-5);

    // Sync actuators per first_step_control_contract and step 25 ticks on both engines!
    bool found_left_arm_act = false;
    for (const auto& act : d.initial_state.actuators) {
        ASSERT_GE(act.control_index, 0);
        ASSERT_LT(act.control_index, m->nu);
        if (act.robot_name == "DualArmBot" && act.joint_name == "left_arm_joint") {
            found_left_arm_act = true;
            EXPECT_NEAR(act.initial_ctrl, 0.45, 1e-6);
        }
        mj_d->ctrl[act.control_index] = act.initial_ctrl;
    }
    EXPECT_TRUE(found_left_arm_act);
    for (int step = 0; step < 25; ++step) {
        mj_step(m.get(), mj_d.get());
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
    }
    mj_forward(m.get(), mj_d.get());

    const double step_tol = ReadOnlySceneExtractor::IsDoublePrecisionBuild() ? 1e-10 : 1e-5;
    check_body_pose("DualArmBot", "left_mount/palm", bot_prefix + "left_mount/palm", step_tol);
    check_body_pose("PayloadA", "PayloadA", payload_prefix + "PayloadA", step_tol);

    sim.ClearWorld();
    Object::Delete(ws_root);
#endif
}

TEST(TestReadOnlySceneConsumption, compiled_mjcf_initial_state_keyframe_matches_descriptor_authoritative_state) {
#ifdef GOBOT_HAS_MUJOCO
    TempProject project("s45c_keyframe_equiv");
    ProjectSettings::Scope scope(&project.settings);

    // Author a scene combining:
    //  - articulated robot with non-zero joint_reference_position != initial_position, non-zero initial_velocity,
    //    position-driven joint, velocity-driven joint, and passive joint;
    //  - rotated standalone RigidBody3D with non-zero initial linear & world angular velocities;
    //  - second fixed-base 0-DOF robot checked separately below.
    auto* root = Object::New<Node3D>();
    root->SetName("KeyframeWorld");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(0.002));
    ps->SetGravity(Vector3(0.0, 0.0, -9.81));
    root->AddChild(ps);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("arm_bot");
    robot->SetStableId("arm_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(4.0));
    base->SetInertiaDiagonal(Vector3(0.04, 0.04, 0.04));
    robot->AddChild(base);

    // Joint 1: Revolute with reference_position=0.20, initial_position=0.65, initial_velocity=-0.30, Position drive
    auto* j1 = Object::New<Joint3D>();
    j1->SetName("shoulder_joint");
    j1->SetStableId("shoulder_joint");
    j1->SetJointType(JointType::Revolute);
    j1->SetParentLink("base_link");
    j1->SetChildLink("upper_link");
    j1->SetPosition(Vector3(0.0, 0.0, 0.50));
    j1->SetAxis(Vector3(0.0, 1.0, 0.0));
    j1->SetLowerLimit(static_cast<RealType>(-2.0));
    j1->SetUpperLimit(static_cast<RealType>(2.0));
    j1->SetJointReferencePosition(static_cast<RealType>(0.20));
    j1->SetInitialPosition(static_cast<RealType>(0.65));
    j1->SetInitialVelocity(static_cast<RealType>(-0.30));
    j1->SetDriveMode(JointDriveMode::Position);
    j1->SetDriveStiffness(static_cast<RealType>(60.0));
    j1->SetDriveDamping(static_cast<RealType>(4.0));
    base->AddChild(j1);

    auto* upper = Object::New<Link3D>();
    upper->SetName("upper_link");
    upper->SetStableId("upper_link");
    upper->SetHasInertial(true);
    upper->SetMass(static_cast<RealType>(1.2));
    upper->SetInertiaDiagonal(Vector3(0.01, 0.02, 0.02));
    j1->AddChild(upper);

    // Joint 2: Prismatic with reference_position=0.0, initial_position=0.12, initial_velocity=0.40, Velocity drive
    auto* j2 = Object::New<Joint3D>();
    j2->SetName("slide_joint");
    j2->SetStableId("slide_joint");
    j2->SetJointType(JointType::Prismatic);
    j2->SetParentLink("upper_link");
    j2->SetChildLink("tip_link");
    j2->SetPosition(Vector3(0.30, 0.0, 0.0));
    j2->SetAxis(Vector3(1.0, 0.0, 0.0));
    j2->SetLowerLimit(static_cast<RealType>(-0.5));
    j2->SetUpperLimit(static_cast<RealType>(0.5));
    j2->SetJointReferencePosition(static_cast<RealType>(0.0));
    j2->SetInitialPosition(static_cast<RealType>(0.12));
    j2->SetInitialVelocity(static_cast<RealType>(0.40));
    j2->SetDriveMode(JointDriveMode::Velocity);
    j2->SetDriveDamping(static_cast<RealType>(8.0));
    upper->AddChild(j2);

    auto* tip = Object::New<Link3D>();
    tip->SetName("tip_link");
    tip->SetStableId("tip_link");
    tip->SetHasInertial(true);
    tip->SetMass(static_cast<RealType>(0.5));
    tip->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
    j2->AddChild(tip);

    // Rotated standalone RigidBody3D with non-zero linear & world angular velocities
    auto* rb = Object::New<RigidBody3D>();
    rb->SetName("payload_rb");
    rb->SetStableId("payload_rb");
    rb->SetPosition(Vector3(1.2, -0.4, 0.85));
    rb->SetQuaternion(Quaternion(Eigen::AngleAxis<RealType>(
            static_cast<RealType>(0.65), Vector3(0.3, -0.5, 0.8).normalized())));
    rb->SetHasInertial(true);
    rb->SetMass(static_cast<RealType>(1.5));
    rb->SetInertiaDiagonal(Vector3(0.02, 0.03, 0.04));
    rb->SetInitialLinearVelocity(Vector3(0.15, -0.25, 0.05));
    rb->SetInitialAngularVelocity(Vector3(0.4, -0.6, 0.8));
    auto* rb_col = Object::New<CollisionShape3D>();
    rb_col->SetName("payload_col");
    rb_col->SetStableId("payload_col");
    auto rb_box = MakeRef<BoxShape3D>();
    rb_box->SetSize(Vector3(0.2, 0.2, 0.2));
    rb_col->SetShape(rb_box);
    rb->AddChild(rb_col);
    root->AddChild(rb);

    const std::string scene_path = "res://keyframe_equiv.jscn";
    {
        Ref<PackedScene> packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, scene_path, ResourceSaverFlags::None));
    }
    Object::Delete(root);

    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = ReadOnlySceneExtractor::IsDoublePrecisionBuild();
    opts.include_compiled_mujoco_artifact = true;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(scene_path, opts);
    ASSERT_TRUE(extracted.ok) << extracted.error;
    ASSERT_TRUE(extracted.mujoco_artifact.has_value());

    const std::string& xml = extracted.mujoco_artifact->content;
    EXPECT_NE(xml.find("<keyframe>"), std::string::npos);
    EXPECT_NE(xml.find("name=\"initial_state\""), std::string::npos);

    const std::filesystem::path bundle_dir = project.dir / "keyframe_bundle";
    std::string write_err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, bundle_dir.string(), &write_err)) << write_err;

    char mj_err[1024] = {};
    const std::string xml_path = (bundle_dir / "compiled_model.xml").string();
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(
            mj_loadXML(xml_path.c_str(), nullptr, mj_err, sizeof(mj_err)), mj_deleteModel);
    ASSERT_NE(m, nullptr) << mj_err;
    ASSERT_EQ(m->nkey, 1);
    const int key_id = mj_name2id(m.get(), mjOBJ_KEY, "initial_state");
    ASSERT_EQ(key_id, 0);

    // Verify qpos0 was NOT mutated to initial_position and default mj_makeData does NOT auto-apply keyframe!
    const ReadOnlySceneDescriptor& d = extracted.descriptor;
    const double tol = ReadOnlySceneExtractor::IsDoublePrecisionBuild() ? 1e-12 : 1e-5;
    std::unique_ptr<mjData, decltype(&mj_deleteData)> d_default(mj_makeData(m.get()), mj_deleteData);
    ASSERT_NE(d_default, nullptr);
    for (const auto& ij : d.initial_state.joints) {
        const int jid = mj_name2id(m.get(), mjOBJ_JOINT, ij.runtime_joint_name.c_str());
        ASSERT_GE(jid, 0);
        const int qadr = m->jnt_qposadr[jid];
        EXPECT_NEAR(m->qpos0[qadr], ij.reference_position, tol);
        EXPECT_NEAR(d_default->qpos[qadr], ij.reference_position, tol);
    }

    // Path A: Restore from authoritative scene_descriptor.v1.json initial_state.
    std::unique_ptr<mjData, decltype(&mj_deleteData)> d_desc(mj_makeData(m.get()), mj_deleteData);
    ASSERT_NE(d_desc, nullptr);
    for (const auto& ij : d.initial_state.joints) {
        const int jid = mj_name2id(m.get(), mjOBJ_JOINT, ij.runtime_joint_name.c_str());
        ASSERT_GE(jid, 0);
        d_desc->qpos[m->jnt_qposadr[jid]] = ij.initial_position;
        d_desc->qvel[m->jnt_dofadr[jid]] = ij.initial_velocity;
    }
    for (const auto& fb : d.initial_state.floating_bases) {
        const int jid = mj_name2id(m.get(), mjOBJ_JOINT, fb.runtime_joint_name.c_str());
        ASSERT_GE(jid, 0);
        const int qadr = m->jnt_qposadr[jid];
        const int dadr = m->jnt_dofadr[jid];
        for (int k = 0; k < 3; ++k) d_desc->qpos[qadr + k] = fb.position_m[static_cast<std::size_t>(k)];
        for (int k = 0; k < 4; ++k) d_desc->qpos[qadr + 3 + k] = fb.quaternion_wxyz[static_cast<std::size_t>(k)];
        for (int k = 0; k < 3; ++k) d_desc->qvel[dadr + k] = fb.linear_velocity_world_mps[static_cast<std::size_t>(k)];
        Quaterniond q(fb.quaternion_wxyz[0], fb.quaternion_wxyz[1], fb.quaternion_wxyz[2], fb.quaternion_wxyz[3]);
        q.normalize();
        const Vector3d w_body = q.conjugate() * Vector3d(
                fb.angular_velocity_world_radps[0],
                fb.angular_velocity_world_radps[1],
                fb.angular_velocity_world_radps[2]);
        d_desc->qvel[dadr + 3] = w_body.x();
        d_desc->qvel[dadr + 4] = w_body.y();
        d_desc->qvel[dadr + 5] = w_body.z();
    }
    for (const auto& act : d.initial_state.actuators) {
        ASSERT_GE(act.control_index, 0);
        ASSERT_LT(act.control_index, m->nu);
        d_desc->ctrl[act.control_index] = act.initial_ctrl;
    }

    // Path B: Restore explicitly via mj_resetDataKeyframe(m, d_key, key_id).
    std::unique_ptr<mjData, decltype(&mj_deleteData)> d_key(mj_makeData(m.get()), mj_deleteData);
    ASSERT_NE(d_key, nullptr);
    mj_resetDataKeyframe(m.get(), d_key.get(), key_id);

    // Exact equivalence across qpos, qvel, ctrl immediately after restore!
    // Lossless IEEE-754 MJCF serialization preserves full f64 precision in compiled_model.xml,
    // matching scene_descriptor.v1.json to machine precision on f64 builds.
    const double xml_tol = ReadOnlySceneExtractor::IsDoublePrecisionBuild() ? 1e-14 : 1e-5;
    for (int i = 0; i < m->nq; ++i) {
        EXPECT_NEAR(d_key->qpos[i], d_desc->qpos[i], xml_tol) << "qpos[" << i << "]";
    }
    for (int i = 0; i < m->nv; ++i) {
        EXPECT_NEAR(d_key->qvel[i], d_desc->qvel[i], xml_tol) << "qvel[" << i << "]";
    }
    for (int i = 0; i < m->nu; ++i) {
        EXPECT_NEAR(d_key->ctrl[i], d_desc->ctrl[i], xml_tol) << "ctrl[" << i << "]";
    }

    // Step both paths 25 ticks and prove dynamic trajectory equivalence!
    mj_forward(m.get(), d_desc.get());
    mj_forward(m.get(), d_key.get());
    for (int step = 0; step < 25; ++step) {
        mj_step(m.get(), d_desc.get());
        mj_step(m.get(), d_key.get());
    }
    const double post_step_tol = ReadOnlySceneExtractor::IsDoublePrecisionBuild() ? 1e-13 : 2e-5;
    for (int i = 0; i < m->nq; ++i) {
        EXPECT_NEAR(d_key->qpos[i], d_desc->qpos[i], post_step_tol) << "post-step qpos[" << i << "]";
    }
    for (int i = 0; i < m->nv; ++i) {
        EXPECT_NEAR(d_key->qvel[i], d_desc->qvel[i], post_step_tol) << "post-step qvel[" << i << "]";
    }
    for (int b = 0; b < m->nbody; ++b) {
        for (int k = 0; k < 3; ++k) {
            EXPECT_NEAR(d_key->xpos[3 * b + k], d_desc->xpos[3 * b + k], post_step_tol) << "body " << b;
        }
    }

    // Edge case: 0-DOF fixed-base robot still compiles cleanly with named initial_state keyframe.
    auto* static_root = Object::New<Node3D>();
    static_root->SetName("StaticWorld");
    auto* static_bot = Object::New<Robot3D>();
    static_bot->SetName("fixed_bot");
    static_bot->SetStableId("fixed_bot");
    auto* static_link = Object::New<Link3D>();
    static_link->SetName("fixed_base");
    static_link->SetStableId("fixed_base");
    static_link->SetHasInertial(true);
    static_link->SetMass(static_cast<RealType>(1.0));
    static_link->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
    static_bot->AddChild(static_link);
    static_root->AddChild(static_bot);
    const ReadOnlySceneExportResult static_res =
            ReadOnlySceneExtractor::Extract(static_root, "res://static_world.jscn", opts);
    Object::Delete(static_root);
    ASSERT_TRUE(static_res.ok) << static_res.error;
    ASSERT_TRUE(static_res.mujoco_artifact.has_value());
    EXPECT_NE(static_res.mujoco_artifact->content.find("name=\"initial_state\""), std::string::npos);
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

TEST(TestReadOnlySceneConsumption, stable_identity_survives_rename_remount_and_shared_tool_instantiation) {
    TempProject project("identity_stability");
    ProjectSettings::Scope scope(&project.settings);
    const std::string ws_path = BuildModularWorkstationProject(project);

    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = false; // Focus on identity stability regardless of build precision

    const ReadOnlySceneExportResult before = ReadOnlySceneExtractor::LoadAndExtractFromPath(ws_path, opts);
    ASSERT_TRUE(before.ok) << before.error;

    auto find_pad = [](const ReadOnlySceneDescriptor& desc, const std::string& key) -> const AttachmentPadDescriptor* {
        for (const auto& r : desc.robots) {
            for (const auto& p : r.attachment_pads) {
                if (p.identity.stable_key == key) return &p;
            }
        }
        return nullptr;
    };
    auto find_cam = [](const ReadOnlySceneDescriptor& desc, const std::string& key) -> const CameraDescriptor* {
        for (const auto& c : desc.cameras) {
            if (c.identity.stable_key == key) return &c;
        }
        return nullptr;
    };
    auto find_robot_by_key = [](const ReadOnlySceneDescriptor& desc, const std::string& key) -> const RobotDescriptor* {
        for (const auto& r : desc.robots) {
            if (r.identity.stable_key == key) return &r;
        }
        return nullptr;
    };

    const auto* before_left_pad = find_pad(before.descriptor, "left_tool::main_pad");
    const auto* before_right_pad = find_pad(before.descriptor, "right_tool::main_pad");
    const auto* before_left_cam = find_cam(before.descriptor, "left_tool::wrist_cam");
    const auto* before_right_cam = find_cam(before.descriptor, "right_tool::wrist_cam");
    const auto* before_payload = find_robot_by_key(before.descriptor, "payload_01");
    ASSERT_NE(before_left_pad, nullptr);
    ASSERT_NE(before_right_pad, nullptr);
    ASSERT_NE(before_left_cam, nullptr);
    ASSERT_NE(before_right_cam, nullptr);
    ASSERT_NE(before_payload, nullptr);

    const std::uint64_t left_pad_id = before_left_pad->identity.stable_id;
    const std::uint64_t right_pad_id = before_right_pad->identity.stable_id;
    const std::uint64_t left_cam_id = before_left_cam->identity.stable_id;
    const std::uint64_t right_cam_id = before_right_cam->identity.stable_id;
    const std::uint64_t payload_id = before_payload->identity.stable_id;
    EXPECT_NE(left_pad_id, right_pad_id);
    EXPECT_NE(left_cam_id, right_cam_id);

    // Mutate 1: Rename suction_pad -> vacuum_cup INSIDE shared res://tool.jscn while keeping stable_id="main_pad"!
    {
        Robot3D* updated_tool = CreateSharedToolScene("vacuum_cup");
        Ref<PackedScene> packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(updated_tool));
        ASSERT_TRUE(ResourceSaver::Save(packed, "res://tool.jscn", ResourceSaverFlags::None));
        Object::Delete(updated_tool);
    }

    // Mutate 2: Load workstation, rename & reparent PayloadA -> ZoneB/RenamedCargo,
    //           rename left_mount -> arm_l_aux_mount AND remount LeftTool onto left_aux_flange!
    Ref<PackedScene> ws_loaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(ws_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(ws_loaded.IsValid());
    Node* ws_root = ws_loaded->Instantiate();
    ASSERT_NE(ws_root, nullptr);

    auto* zone_b = Object::New<Node3D>();
    zone_b->SetName("ZoneB");
    ws_root->AddChild(zone_b);
    Node* payload_node = FindChildByNameRecursive(ws_root, "PayloadA");
    ASSERT_NE(payload_node, nullptr);
    payload_node->SetName("RenamedCargo");
    payload_node->Reparent(zone_b);

    Node* left_mount = FindChildByNameRecursive(ws_root, "left_mount");
    Node* aux_flange = FindChildByNameRecursive(ws_root, "left_aux_flange");
    ASSERT_NE(left_mount, nullptr);
    ASSERT_NE(aux_flange, nullptr);
    left_mount->SetName("arm_l_aux_mount");
    left_mount->Reparent(aux_flange);

    const ReadOnlySceneExportResult after =
            ReadOnlySceneExtractor::Extract(ws_root, ws_path, opts);
    ASSERT_TRUE(after.ok) << after.error;

    const auto* after_left_pad = find_pad(after.descriptor, "left_tool::main_pad");
    const auto* after_right_pad = find_pad(after.descriptor, "right_tool::main_pad");
    const auto* after_left_cam = find_cam(after.descriptor, "left_tool::wrist_cam");
    const auto* after_right_cam = find_cam(after.descriptor, "right_tool::wrist_cam");
    const auto* after_payload = find_robot_by_key(after.descriptor, "payload_01");
    ASSERT_NE(after_left_pad, nullptr);
    ASSERT_NE(after_right_pad, nullptr);
    ASSERT_NE(after_left_cam, nullptr);
    ASSERT_NE(after_right_cam, nullptr);
    ASSERT_NE(after_payload, nullptr);

    // Primary stable_id MUST remain bit-for-bit identical across rename, reparent, remount, and source asset rename!
    EXPECT_EQ(after_left_pad->identity.stable_id, left_pad_id);
    EXPECT_EQ(after_right_pad->identity.stable_id, right_pad_id);
    EXPECT_EQ(after_left_cam->identity.stable_id, left_cam_id);
    EXPECT_EQ(after_right_cam->identity.stable_id, right_cam_id);
    EXPECT_EQ(after_payload->identity.stable_id, payload_id);

    // Meanwhile scene_path and scoped_name accurately reflect the new hierarchy for diagnostics/cross-checks!
    EXPECT_EQ(after_payload->identity.name, "RenamedCargo");
    EXPECT_EQ(after_payload->identity.scene_path, "/Workstation/ZoneB/RenamedCargo");
    EXPECT_EQ(after_left_pad->identity.name, "arm_l_aux_mount/vacuum_cup");
    EXPECT_EQ(after_left_pad->host_link_name, "arm_l_aux_mount/palm");
    EXPECT_EQ(after_left_cam->parent_link_name, "arm_l_aux_mount/palm");
    EXPECT_EQ(after_right_pad->identity.name, "right_mount/vacuum_cup");

    // Negative control: assigning identical explicit stable_id to both tool instances MUST fail closed!
    Node* right_tool_node = FindChildByNameRecursive(ws_root, "RightTool");
    ASSERT_NE(right_tool_node, nullptr);
    right_tool_node->SetStableId("left_tool");
    const ReadOnlySceneExportResult dup_res = ReadOnlySceneExtractor::Extract(ws_root, ws_path, opts);
    EXPECT_FALSE(dup_res.ok);
    EXPECT_TRUE(dup_res.error_code == ReadOnlySceneExportErrorCode::DuplicateStableIdentity ||
                dup_res.error_code == ReadOnlySceneExportErrorCode::PhysicsCompileFailed)
            << dup_res.error;

    Object::Delete(ws_root);
}

TEST(TestReadOnlySceneConsumption, fail_closed_negative_controls) {
    TempProject project("neg_controls");
    ProjectSettings::Scope scope(&project.settings);

    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = false;

    // 1. Missing scene file -> MissingDependency
    {
        const auto res = ReadOnlySceneExtractor::LoadAndExtractFromPath("res://does_not_exist.jscn", opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, ReadOnlySceneExportErrorCode::MissingDependency);
    }

    // 2. Missing external .jscn dependency -> MissingDependency
    {
        const std::filesystem::path bad_ref = project.dir / "bad_ref.jscn";
        std::ofstream ofs(bad_ref);
        ofs << R"({
            "__META_TYPE__": "SCENE",
            "__TYPE__": "PackedScene",
            "__EXT_RESOURCES__": [{"__ID__": "1", "__TYPE__": "PackedScene", "__PATH__": "res://missing_child.jscn"}],
            "__NODES__": []
        })";
        ofs.close();
        const auto res = ReadOnlySceneExtractor::LoadAndExtractFromPath("res://bad_ref.jscn", opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, ReadOnlySceneExportErrorCode::MissingDependency);
    }

    // 3. Cyclic .jscn dependency (cycle_a -> cycle_b -> cycle_a) -> CyclicDependency
    {
        std::ofstream(project.dir / "cycle_a.jscn") << R"({
            "__META_TYPE__": "SCENE",
            "__TYPE__": "PackedScene",
            "__EXT_RESOURCES__": [{"__ID__": "1", "__TYPE__": "PackedScene", "__PATH__": "res://cycle_b.jscn"}],
            "__NODES__": []
        })";
        std::ofstream(project.dir / "cycle_b.jscn") << R"({
            "__META_TYPE__": "SCENE",
            "__TYPE__": "PackedScene",
            "__EXT_RESOURCES__": [{"__ID__": "1", "__TYPE__": "PackedScene", "__PATH__": "res://cycle_a.jscn"}],
            "__NODES__": []
        })";
        const auto res = ReadOnlySceneExtractor::LoadAndExtractFromPath("res://cycle_a.jscn", opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, ReadOnlySceneExportErrorCode::CyclicDependency);
    }

    // 4. Multiple enabled PhysicsSettings -> PhysicsCompileFailed
    {
        auto* root = Object::New<Node3D>();
        root->SetName("DupSettings");
        auto* ps1 = Object::New<PhysicsSettings>();
        ps1->SetName("PS1");
        auto* ps2 = Object::New<PhysicsSettings>();
        ps2->SetName("PS2");
        root->AddChild(ps1);
        root->AddChild(ps2);
        const auto res = ReadOnlySceneExtractor::Extract(root, "res://dup_ps.jscn", opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, ReadOnlySceneExportErrorCode::PhysicsCompileFailed);
        Object::Delete(root);
    }

    // 5. Invalid camera calibration (Pinhole mode with unset fx=0, fy=0) -> NonFiniteOrInvalidGeometry
    {
        auto* root = Object::New<Node3D>();
        root->SetName("BadCam");
        auto* cam = Object::New<Camera3D>();
        cam->SetName("Cam");
        cam->SetIntrinsicsMode(CameraIntrinsicsMode::Pinhole);
        root->AddChild(cam);
        const auto res = ReadOnlySceneExtractor::Extract(root, "res://bad_cam.jscn", opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry);
        Object::Delete(root);
    }

    // 6. Duplicate explicit stable_id across a static CollisionShape3D and a Camera3D -> DuplicateStableIdentity
    {
        auto* root = Object::New<Node3D>();
        root->SetName("DupIds");
        auto* col = Object::New<CollisionShape3D>();
        col->SetName("Floor");
        col->SetStableId("shared_uid");
        auto box = MakeRef<BoxShape3D>();
        box->SetSize(Vector3{1.0, 1.0, 0.1});
        col->SetShape(box);
        auto* cam = Object::New<Camera3D>();
        cam->SetName("Cam");
        cam->SetStableId("shared_uid");
        root->AddChild(col);
        root->AddChild(cam);
        const auto res = ReadOnlySceneExtractor::Extract(root, "res://dup_uid.jscn", opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, ReadOnlySceneExportErrorCode::DuplicateStableIdentity);
        Object::Delete(root);
    }

    // 7. Unresolved PropertyOverride -> UnresolvedSceneOverride
    {
        auto* child = Object::New<Node3D>();
        child->SetName("Sub");
        auto* leaf = Object::New<Node3D>();
        leaf->SetName("Leaf");
        child->AddChild(leaf);
        Ref<PackedScene> sub_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(sub_packed->Pack(child));
        ASSERT_TRUE(ResourceSaver::Save(sub_packed, "res://sub_ov.jscn", ResourceSaverFlags::None));
        Object::Delete(child);

        // Save outer scene with override targeting "Leaf", then remove "Leaf" from sub_ov.jscn so override becomes unresolved!
        Ref<PackedScene> loaded_sub = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://sub_ov.jscn", "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(loaded_sub.IsValid());
        auto* outer = Object::New<Node3D>();
        outer->SetName("Outer");
        Node* inst = loaded_sub->Instantiate();
        inst->SetSceneInstance(loaded_sub);
        outer->AddChild(inst);
        ASSERT_TRUE(inst->SetPropertyOverride(NodePath("Leaf"), "semantic_label", Variant(std::string("tag"))));
        Ref<PackedScene> outer_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(outer_packed->Pack(outer));
        ASSERT_TRUE(ResourceSaver::Save(outer_packed, "res://outer_ov.jscn", ResourceSaverFlags::None));
        Object::Delete(outer);

        auto* sub_without_leaf = Object::New<Node3D>();
        sub_without_leaf->SetName("Sub");
        Ref<PackedScene> sub_v2 = MakeRef<PackedScene>();
        ASSERT_TRUE(sub_v2->Pack(sub_without_leaf));
        ASSERT_TRUE(ResourceSaver::Save(sub_v2, "res://sub_ov.jscn", ResourceSaverFlags::None));
        Object::Delete(sub_without_leaf);

        const auto res = ReadOnlySceneExtractor::LoadAndExtractFromPath("res://outer_ov.jscn", opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, ReadOnlySceneExportErrorCode::UnresolvedSceneOverride);
    }

    // 8. Unsupported multi-DOF JointType::Ball -> UnsupportedJointType (never exported as scalar initial_state)
    {
        auto* root = Object::New<Node3D>();
        root->SetName("BallJointWorld");
        auto* robot = Object::New<Robot3D>();
        robot->SetName("BallBot");
        auto* base = Object::New<Link3D>();
        base->SetName("base_link");
        base->SetHasInertial(true);
        base->SetMass(static_cast<RealType>(1.0));
        base->SetInertiaDiagonal(Vector3{0.01, 0.01, 0.01});
        auto* ball_j = Object::New<Joint3D>();
        ball_j->SetName("gimbal_joint");
        ball_j->SetJointType(JointType::Ball);
        ball_j->SetParentLink("base_link");
        ball_j->SetChildLink("gimbal_link");
        ball_j->SetInitialPosition(static_cast<RealType>(0.25));
        auto* child = Object::New<Link3D>();
        child->SetName("gimbal_link");
        child->SetHasInertial(true);
        child->SetMass(static_cast<RealType>(0.5));
        child->SetInertiaDiagonal(Vector3{0.005, 0.005, 0.005});
        ball_j->AddChild(child);
        base->AddChild(ball_j);
        robot->AddChild(base);
        root->AddChild(robot);

        ReadOnlySceneExportOptions no_mj = opts;
        no_mj.include_compiled_mujoco_artifact = false;
        const auto res = ReadOnlySceneExtractor::Extract(root, "res://ball_bot.jscn", no_mj);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, ReadOnlySceneExportErrorCode::UnsupportedJointType);
        EXPECT_NE(res.error.find("ball"), std::string::npos) << res.error;

#ifdef GOBOT_HAS_MUJOCO
        ReadOnlySceneExportOptions with_mj = opts;
        with_mj.include_compiled_mujoco_artifact = true;
        const auto res_mj = ReadOnlySceneExtractor::Extract(root, "res://ball_bot.jscn", with_mj);
        EXPECT_FALSE(res_mj.ok);
        EXPECT_EQ(res_mj.error_code, ReadOnlySceneExportErrorCode::UnsupportedJointType);
#endif
        Object::Delete(root);
    }

    // 9. Unsupported multi-DOF JointType::Planar -> UnsupportedJointType
    {
        auto* root = Object::New<Node3D>();
        root->SetName("PlanarJointWorld");
        auto* robot = Object::New<Robot3D>();
        robot->SetName("PlanarBot");
        auto* base = Object::New<Link3D>();
        base->SetName("base_link");
        base->SetHasInertial(true);
        base->SetMass(static_cast<RealType>(1.0));
        base->SetInertiaDiagonal(Vector3{0.01, 0.01, 0.01});
        auto* planar_j = Object::New<Joint3D>();
        planar_j->SetName("xy_joint");
        planar_j->SetJointType(JointType::Planar);
        planar_j->SetParentLink("base_link");
        planar_j->SetChildLink("carriage_link");
        auto* child = Object::New<Link3D>();
        child->SetName("carriage_link");
        child->SetHasInertial(true);
        child->SetMass(static_cast<RealType>(0.5));
        child->SetInertiaDiagonal(Vector3{0.005, 0.005, 0.005});
        planar_j->AddChild(child);
        base->AddChild(planar_j);
        robot->AddChild(base);
        root->AddChild(robot);

        const auto res = ReadOnlySceneExtractor::Extract(root, "res://planar_bot.jscn", opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, ReadOnlySceneExportErrorCode::UnsupportedJointType);
        EXPECT_NE(res.error.find("planar"), std::string::npos) << res.error;
        Object::Delete(root);
    }
}

TEST(TestReadOnlySceneConsumption, write_bundle_protects_non_empty_dirs_and_replaces_verified_bundles_safely) {
    TempProject project("bundle_write_safety");
    ProjectSettings::Scope scope(&project.settings);
    const std::string ws_path = BuildModularWorkstationProject(project);

    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = false;
    opts.include_compiled_mujoco_artifact = false;
    const ReadOnlySceneExportResult with_mesh =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(ws_path, opts);
    ASSERT_TRUE(with_mesh.ok) << with_mesh.error;
    ASSERT_EQ(with_mesh.descriptor.provenance.staged_assets.size(), 1u);

    // Build a second scene with NO staged mesh assets so we can test replacing a bundle cleanly.
    ReadOnlySceneExportResult without_mesh;
    {
        auto* root = Object::New<Node3D>();
        root->SetName("CleanWorld");
        auto* body = Object::New<RigidBody3D>();
        body->SetName("Block");
        body->SetStableId("block_01");
        body->SetHasInertial(true);
        body->SetMass(static_cast<RealType>(1.0));
        body->SetInertiaDiagonal(Vector3{0.01, 0.01, 0.01});
        auto* col = Object::New<CollisionShape3D>();
        col->SetName("BlockCol");
        col->SetStableId("block_01_col");
        auto box = MakeRef<BoxShape3D>();
        box->SetSize(Vector3{0.2, 0.2, 0.2});
        col->SetShape(box);
        body->AddChild(col);
        root->AddChild(body);
        without_mesh = ReadOnlySceneExtractor::Extract(root, "res://clean.jscn", opts);
        Object::Delete(root);
    }
    ASSERT_TRUE(without_mesh.ok) << without_mesh.error;
    ASSERT_TRUE(without_mesh.descriptor.provenance.staged_assets.empty());

    auto count_temp_siblings = [](const std::filesystem::path& parent) -> int {
        int count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(parent)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind(".gobot_bundle_", 0) == 0) {
                ++count;
            }
        }
        return count;
    };

    // 1. User directory containing unrelated assets/ MUST NEVER be modified (default OR overwrite=true).
    const std::filesystem::path user_dir = project.dir / "user_workspace";
    std::filesystem::create_directories(user_dir / "assets" / "textures");
    {
        std::ofstream(user_dir / "assets" / "textures" / "important.txt") << "do-not-delete";
        std::ofstream(user_dir / "notes.txt") << "keep-me";
    }
    std::string write_err;
    EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(with_mesh, user_dir.string(), &write_err));
    EXPECT_NE(write_err.find("not empty"), std::string::npos) << write_err;
    EXPECT_EQ(ReadWholeFile(user_dir / "assets" / "textures" / "important.txt"), "do-not-delete");
    EXPECT_EQ(ReadWholeFile(user_dir / "notes.txt"), "keep-me");
    EXPECT_FALSE(std::filesystem::exists(user_dir / "manifest.json"));

    ReadOnlySceneBundleWriteOptions overwrite_opts;
    overwrite_opts.overwrite_existing = true;
    EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(with_mesh, user_dir.string(), &write_err, overwrite_opts));
    EXPECT_EQ(ReadWholeFile(user_dir / "assets" / "textures" / "important.txt"), "do-not-delete");
    EXPECT_EQ(ReadWholeFile(user_dir / "notes.txt"), "keep-me");
    EXPECT_EQ(count_temp_siblings(project.dir), 0);

    // 2. Existing empty directory succeeds with default options.
    const std::filesystem::path bundle_dir = project.dir / "managed_bundle";
    std::filesystem::create_directories(bundle_dir);
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(with_mesh, bundle_dir.string(), &write_err)) << write_err;
    EXPECT_TRUE(std::filesystem::is_directory(bundle_dir / "assets"));
    EXPECT_TRUE(std::filesystem::is_regular_file(bundle_dir / "manifest.json"));
    EXPECT_TRUE(std::filesystem::is_regular_file(bundle_dir / "manifest.sha256"));
    EXPECT_EQ(count_temp_siblings(project.dir), 0);

    // 3. Re-exporting over an existing bundle refuses by default (overwrite_existing=false).
    const std::string original_manifest = ReadWholeFile(bundle_dir / "manifest.json");
    EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(without_mesh, bundle_dir.string(), &write_err));
    EXPECT_EQ(ReadWholeFile(bundle_dir / "manifest.json"), original_manifest);
    EXPECT_TRUE(std::filesystem::is_directory(bundle_dir / "assets"));

    // 4. Adding an untracked file under bundle_dir/assets/ blocks even overwrite_existing=true!
    const std::filesystem::path extra_asset = bundle_dir / "assets" / "user_extra.txt";
    {
        std::ofstream(extra_asset) << "user-owned-asset";
    }
    EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(without_mesh, bundle_dir.string(), &write_err, overwrite_opts));
    EXPECT_EQ(ReadWholeFile(extra_asset), "user-owned-asset");
    EXPECT_EQ(ReadWholeFile(bundle_dir / "manifest.json"), original_manifest);
    EXPECT_EQ(count_temp_siblings(project.dir), 0);

    // 5. Once the untracked file is removed, overwrite_existing=true safely replaces the verified bundle
    //    via temp staging and cleans up stale assets/ cleanly.
    std::filesystem::remove(extra_asset);
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(without_mesh, bundle_dir.string(), &write_err, overwrite_opts))
            << write_err;
    EXPECT_FALSE(std::filesystem::exists(bundle_dir / "assets"));
    EXPECT_NE(ReadWholeFile(bundle_dir / "manifest.json"), original_manifest);
    EXPECT_EQ(count_temp_siblings(project.dir), 0);

    // 6. Existing regular file at output_dir is refused without deleting it.
    const std::filesystem::path file_target = project.dir / "not_a_dir.txt";
    {
        std::ofstream(file_target) << "regular-file";
    }
    EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(without_mesh, file_target.string(), &write_err, overwrite_opts));
    EXPECT_EQ(ReadWholeFile(file_target), "regular-file");

    // 7. Modifying a tracked file inside an existing bundle blocks overwrite_existing=true BEFORE staging.
    const std::filesystem::path edited_bundle = project.dir / "edited_bundle";
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(with_mesh, edited_bundle.string(), &write_err)) << write_err;
    {
        std::ofstream(edited_bundle / "scene_descriptor.v1.json", std::ios::binary | std::ios::app)
                << "\n/* user-note */\n";
    }
    const std::string edited_desc = ReadWholeFile(edited_bundle / "scene_descriptor.v1.json");
    EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(without_mesh, edited_bundle.string(), &write_err, overwrite_opts));
    EXPECT_NE(write_err.find("SHA-256 mismatch"), std::string::npos) << write_err;
    EXPECT_EQ(ReadWholeFile(edited_bundle / "scene_descriptor.v1.json"), edited_desc);
    EXPECT_EQ(count_temp_siblings(project.dir), 0);
}

TEST(TestReadOnlySceneConsumption, write_bundle_preserves_concurrent_writes_during_staging) {
    TempProject project("bundle_toctou");
    ProjectSettings::Scope scope(&project.settings);
    const std::string ws_path = BuildModularWorkstationProject(project);

    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = false;
    opts.include_compiled_mujoco_artifact = false;
    const ReadOnlySceneExportResult bundle_v1 =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(ws_path, opts);
    ASSERT_TRUE(bundle_v1.ok) << bundle_v1.error;

    ReadOnlySceneExportResult bundle_v2;
    {
        auto* root = Object::New<Node3D>();
        root->SetName("CleanWorldV2");
        auto* body = Object::New<RigidBody3D>();
        body->SetName("BlockV2");
        body->SetStableId("block_v2");
        body->SetHasInertial(true);
        body->SetMass(static_cast<RealType>(1.0));
        body->SetInertiaDiagonal(Vector3{0.01, 0.01, 0.01});
        auto* col = Object::New<CollisionShape3D>();
        col->SetName("BlockV2Col");
        col->SetStableId("block_v2_col");
        auto box = MakeRef<BoxShape3D>();
        box->SetSize(Vector3{0.2, 0.2, 0.2});
        col->SetShape(box);
        body->AddChild(col);
        root->AddChild(body);
        bundle_v2 = ReadOnlySceneExtractor::Extract(root, "res://clean_v2.jscn", opts);
        Object::Delete(root);
    }
    ASSERT_TRUE(bundle_v2.ok) << bundle_v2.error;

    struct ScopedPrePublishHook {
        explicit ScopedPrePublishHook(ReadOnlySceneExtractor::WriteBundleStageHook fn) {
            ReadOnlySceneExtractor::SetWriteBundlePrePublishHookForTesting(std::move(fn));
        }
        ~ScopedPrePublishHook() {
            ReadOnlySceneExtractor::SetWriteBundlePrePublishHookForTesting({});
        }
    };

    auto count_temp_siblings = [](const std::filesystem::path& parent) -> int {
        int count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(parent)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind(".gobot_bundle_", 0) == 0) {
                ++count;
            }
        }
        return count;
    };

    ReadOnlySceneBundleWriteOptions overwrite_opts;
    overwrite_opts.overwrite_existing = true;
    std::string write_err;

    // Case 1 (exact reviewer repro): Existing EMPTY output dir + default mode (overwrite=false);
    // concurrent writer creates keep.txt during staging -> MUST fail and preserve keep.txt!
    {
        const std::filesystem::path out_dir = project.dir / "race_empty_default";
        std::filesystem::create_directories(out_dir);
        bool hook_fired = false;
        ScopedPrePublishHook guard([&](const std::string& stage_dir, const std::string& target_dir) {
            hook_fired = true;
            EXPECT_TRUE(std::filesystem::is_directory(stage_dir));
            std::ofstream(std::filesystem::path(target_dir) / "keep.txt") << "precious-user-file";
        });
        EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(bundle_v1, out_dir.string(), &write_err));
        EXPECT_TRUE(hook_fired);
        EXPECT_NE(write_err.find("concurrently"), std::string::npos) << write_err;
        EXPECT_EQ(ReadWholeFile(out_dir / "keep.txt"), "precious-user-file");
        EXPECT_FALSE(std::filesystem::exists(out_dir / "manifest.json"));
        EXPECT_EQ(count_temp_siblings(project.dir), 0);
    }

    // Case 2: Existing EMPTY output dir + overwrite=true; concurrent writer creates keep.txt during staging ->
    // MUST still fail and preserve keep.txt!
    {
        const std::filesystem::path out_dir = project.dir / "race_empty_overwrite";
        std::filesystem::create_directories(out_dir);
        ScopedPrePublishHook guard([&](const std::string&, const std::string& target_dir) {
            std::ofstream(std::filesystem::path(target_dir) / "keep.txt") << "keep-under-overwrite";
        });
        EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(bundle_v1, out_dir.string(), &write_err, overwrite_opts));
        EXPECT_EQ(ReadWholeFile(out_dir / "keep.txt"), "keep-under-overwrite");
        EXPECT_FALSE(std::filesystem::exists(out_dir / "manifest.json"));
        EXPECT_EQ(count_temp_siblings(project.dir), 0);
    }

    // Case 3: Existing VERIFIED bundle + overwrite=true; concurrent writer adds untracked keep.txt during staging ->
    // MUST fail, roll back, and preserve BOTH keep.txt and original bundle!
    {
        const std::filesystem::path out_dir = project.dir / "race_bundle_add_file";
        ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(bundle_v1, out_dir.string(), &write_err)) << write_err;
        const std::string orig_manifest = ReadWholeFile(out_dir / "manifest.json");
        ScopedPrePublishHook guard([&](const std::string&, const std::string& target_dir) {
            std::ofstream(std::filesystem::path(target_dir) / "keep.txt") << "added-mid-export";
        });
        EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(bundle_v2, out_dir.string(), &write_err, overwrite_opts));
        EXPECT_EQ(ReadWholeFile(out_dir / "keep.txt"), "added-mid-export");
        EXPECT_EQ(ReadWholeFile(out_dir / "manifest.json"), orig_manifest);
        EXPECT_EQ(count_temp_siblings(project.dir), 0);
    }

    // Case 4: Existing VERIFIED bundle + overwrite=true; concurrent writer edits scene_descriptor.v1.json in place ->
    // MUST detect SHA-256 mismatch after move, roll back, and preserve user's edited file!
    {
        const std::filesystem::path out_dir = project.dir / "race_bundle_modify_tracked";
        ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(bundle_v1, out_dir.string(), &write_err)) << write_err;
        std::string modified_content;
        ScopedPrePublishHook guard([&](const std::string&, const std::string& target_dir) {
            std::ofstream(std::filesystem::path(target_dir) / "scene_descriptor.v1.json",
                          std::ios::binary | std::ios::app)
                    << "\n// concurrent edit\n";
            modified_content = ReadWholeFile(std::filesystem::path(target_dir) / "scene_descriptor.v1.json");
        });
        EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(bundle_v2, out_dir.string(), &write_err, overwrite_opts));
        EXPECT_FALSE(modified_content.empty());
        EXPECT_EQ(ReadWholeFile(out_dir / "scene_descriptor.v1.json"), modified_content);
        EXPECT_EQ(count_temp_siblings(project.dir), 0);
    }

    // Case 5: Existing VERIFIED bundle + overwrite=true; concurrent exporter replaces out_dir with ANOTHER valid bundle ->
    // MUST detect post_move_snapshot != pre_stage_snapshot, roll back, and preserve concurrent bundle!
    {
        const std::filesystem::path out_dir = project.dir / "race_bundle_replaced_by_other";
        const std::filesystem::path other_dir = project.dir / "other_valid_bundle";
        ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(bundle_v1, out_dir.string(), &write_err)) << write_err;
        ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(bundle_v2, other_dir.string(), &write_err)) << write_err;
        const std::string other_manifest = ReadWholeFile(other_dir / "manifest.json");
        ScopedPrePublishHook guard([&](const std::string&, const std::string& target_dir) {
            const std::filesystem::path target_p(target_dir);
            const std::filesystem::path tmp_old = project.dir / "tmp_swapped_old";
            std::filesystem::rename(target_p, tmp_old);
            std::filesystem::rename(other_dir, target_p);
            std::filesystem::remove_all(tmp_old);
        });
        EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(bundle_v1, out_dir.string(), &write_err, overwrite_opts));
        EXPECT_NE(write_err.find("mismatch"), std::string::npos) << write_err;
        EXPECT_EQ(ReadWholeFile(out_dir / "manifest.json"), other_manifest);
        EXPECT_EQ(count_temp_siblings(project.dir), 0);
    }

    // Case 6: Non-existent output_dir initially; concurrent writer creates out_dir/keep.txt during staging ->
    // MUST fail and preserve out_dir/keep.txt!
    {
        const std::filesystem::path out_dir = project.dir / "race_not_found_created";
        ScopedPrePublishHook guard([&](const std::string&, const std::string& target_dir) {
            std::filesystem::create_directories(target_dir);
            std::ofstream(std::filesystem::path(target_dir) / "keep.txt") << "created-concurrently";
        });
        EXPECT_FALSE(ReadOnlySceneExtractor::WriteBundle(bundle_v1, out_dir.string(), &write_err));
        EXPECT_EQ(ReadWholeFile(out_dir / "keep.txt"), "created-concurrently");
        EXPECT_FALSE(std::filesystem::exists(out_dir / "manifest.json"));
        EXPECT_EQ(count_temp_siblings(project.dir), 0);
    }
}

TEST(TestReadOnlySceneConsumption, empty_stable_id_is_omitted_from_packed_scene_serialization) {
    TempProject project("stable_id_omit_default");
    ProjectSettings::Scope scope(&project.settings);

    auto* root = Object::New<Node3D>();
    root->SetName("Root");
    auto* plain_child = Object::New<Node3D>();
    plain_child->SetName("PlainChild");
    auto* tagged_child = Object::New<Node3D>();
    tagged_child->SetName("TaggedChild");
    tagged_child->SetStableId("explicit_uid_01");
    root->AddChild(plain_child);
    root->AddChild(tagged_child);

    Ref<PackedScene> packed = MakeRef<PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    ASSERT_TRUE(ResourceSaver::Save(packed, "res://omit_check.jscn", ResourceSaverFlags::None));
    Object::Delete(root);

    const Json saved = Json::parse(ReadWholeFile(project.dir / "omit_check.jscn"));
    ASSERT_TRUE(saved.contains("__NODES__") && saved["__NODES__"].is_array());
    bool checked_root = false;
    bool checked_plain = false;
    bool checked_tagged = false;
    for (const auto& node_entry : saved["__NODES__"]) {
        const std::string name = node_entry.value("name", "");
        const Json& props = node_entry.at("properties");
        if (name == "Root") {
            checked_root = true;
            EXPECT_FALSE(props.contains("stable_id"));
        } else if (name == "PlainChild") {
            checked_plain = true;
            EXPECT_FALSE(props.contains("stable_id"));
        } else if (name == "TaggedChild") {
            checked_tagged = true;
            ASSERT_TRUE(props.contains("stable_id"));
            EXPECT_EQ(props.at("stable_id").get<std::string>(), "explicit_uid_01");
        }
    }
    EXPECT_TRUE(checked_root);
    EXPECT_TRUE(checked_plain);
    EXPECT_TRUE(checked_tagged);
}

#ifdef GOBOT_SCENE_EXPORT_BIN
TEST(TestReadOnlySceneConsumption, cli_exporter_end_to_end) {
    TempProject project("cli_e2e");
    ProjectSettings::Scope scope(&project.settings);
    const std::string ws_path = BuildModularWorkstationProject(project);
    const std::filesystem::path out_dir = project.dir / "cli_bundle";

    std::string cmd = std::string("\"") + GOBOT_SCENE_EXPORT_BIN + "\"" +
                      " --project \"" + project.dir.string() + "\"" +
                      " --scene \"" + ws_path + "\"" +
                      " --out \"" + out_dir.string() + "\"";
    if (!ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        // Without --allow-f32 on f32 build, CLI MUST fail closed (non-zero)!
        const int fail_rc = std::system((cmd + " >/dev/null 2>&1").c_str());
        EXPECT_NE(fail_rc, 0);
        EXPECT_FALSE(std::filesystem::exists(out_dir / "manifest.json"));
        cmd += " --allow-f32";
    }
#ifdef GOBOT_HAS_MUJOCO
    cmd += " --with-mujoco-artifact";
#endif
    const std::filesystem::path stdout_path = project.dir / "cli_stdout.json";
    const int rc = std::system((cmd + " >\"" + stdout_path.string() + "\" 2>/dev/null").c_str());
    EXPECT_EQ(rc, 0);
    const Json cli_summary = Json::parse(ReadWholeFile(stdout_path));
    EXPECT_TRUE(cli_summary.at("ok").get<bool>());
    EXPECT_EQ(cli_summary.at("schema_version").get<std::uint32_t>(), 1u);
    EXPECT_TRUE(std::filesystem::is_regular_file(out_dir / "scene_descriptor.v1.json"));
    EXPECT_TRUE(std::filesystem::is_regular_file(out_dir / "manifest.json"));
    EXPECT_TRUE(std::filesystem::is_regular_file(out_dir / "manifest.sha256"));
#ifdef GOBOT_HAS_MUJOCO
    EXPECT_TRUE(std::filesystem::is_regular_file(out_dir / "compiled_model.xml"));
#endif

    // Re-running CLI against the existing non-empty bundle MUST fail by default and succeed with --overwrite.
    const int no_overwrite_rc = std::system((cmd + " >/dev/null 2>&1").c_str());
    EXPECT_NE(no_overwrite_rc, 0);
    const std::filesystem::path overwrite_stdout = project.dir / "cli_overwrite_stdout.json";
    const int overwrite_rc = std::system(
            (cmd + " --overwrite >\"" + overwrite_stdout.string() + "\" 2>/dev/null").c_str());
    EXPECT_EQ(overwrite_rc, 0);
    const Json overwrite_summary = Json::parse(ReadWholeFile(overwrite_stdout));
    EXPECT_TRUE(overwrite_summary.at("ok").get<bool>());
}

TEST(TestReadOnlySceneConsumption, legacy_five_arg_overload_limits_descriptor_aggregate_init) {
    const AttachmentPadOverloadLimitsDescriptor legacy{80.0, 40.0, 4.0, 3.5, 0.05};
    EXPECT_DOUBLE_EQ(legacy.max_normal_tension_n, 80.0);
    EXPECT_DOUBLE_EQ(legacy.max_tangential_shear_n, 40.0);
    EXPECT_DOUBLE_EQ(legacy.max_peel_moment_nm, 4.0);
    EXPECT_DOUBLE_EQ(legacy.max_twist_moment_nm, 3.5);
    EXPECT_DOUBLE_EQ(legacy.overload_break_time_s, 0.05);
    EXPECT_DOUBLE_EQ(legacy.max_total_force_n, 0.0);
    EXPECT_DOUBLE_EQ(legacy.max_total_torque_nm, 0.0);

    const AttachmentPadOverloadLimitsDescriptor full{80.0, 40.0, 4.0, 3.5, 0.05, 80.0, 4.0};
    EXPECT_DOUBLE_EQ(full.max_total_force_n, 80.0);
    EXPECT_DOUBLE_EQ(full.max_total_torque_nm, 4.0);
}

#ifndef _WIN32
TEST(TestReadOnlySceneConsumption, cli_exporter_unwritable_home_keeps_stdout_pure_json) {
    TempProject project("cli_ro_home");
    ProjectSettings::Scope scope(&project.settings);
    const std::string ws_path = BuildModularWorkstationProject(project);

    // Construct a fake HOME where ~/.gobot/log/gobot.log is a directory (fails open even as root)
    // AND restrict permissions on ~/.gobot/log and cwd so file logging initialization cannot succeed.
    const std::filesystem::path fake_home = project.dir / "unwritable_home";
    const std::filesystem::path fake_log_dir = fake_home / ".gobot" / "log";
    const std::filesystem::path blocking_log_dir = fake_log_dir / "gobot.log";
    const std::filesystem::path ro_cwd = project.dir / "ro_cwd";
    std::filesystem::create_directories(blocking_log_dir);
    std::filesystem::create_directories(ro_cwd);

    struct PermsRestoreGuard {
        std::vector<std::filesystem::path> paths;
        ~PermsRestoreGuard() {
            std::error_code ec;
            for (const auto& p : paths) {
                std::filesystem::permissions(
                        p, std::filesystem::perms::owner_all, std::filesystem::perm_options::add, ec);
            }
        }
    } perms_guard{{fake_home, fake_home / ".gobot", fake_log_dir, blocking_log_dir, ro_cwd}};

    std::error_code perm_ec;
    std::filesystem::permissions(
            fake_log_dir,
            std::filesystem::perms::owner_write | std::filesystem::perms::group_write |
                    std::filesystem::perms::others_write,
            std::filesystem::perm_options::remove,
            perm_ec);
    std::filesystem::permissions(
            ro_cwd,
            std::filesystem::perms::owner_write | std::filesystem::perms::group_write |
                    std::filesystem::perms::others_write,
            std::filesystem::perm_options::remove,
            perm_ec);

    const std::filesystem::path out_dir = project.dir / "ro_home_bundle";
    const std::filesystem::path stdout_summary_path = project.dir / "ro_home_summary.json";
    const std::filesystem::path stderr_summary_path = project.dir / "ro_home_stderr.txt";
    const std::filesystem::path stdout_desc_path = project.dir / "ro_home_descriptor.json";

    std::string base_cmd =
            std::string("cd \"") + ro_cwd.string() + "\" && env -u GOBOT_LOG_DIR HOME=\"" +
            fake_home.string() + "\" \"" + GOBOT_SCENE_EXPORT_BIN + "\"" +
            " --project \"" + project.dir.string() + "\"" +
            " --scene \"" + ws_path + "\"";
    if (!ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        base_cmd += " --allow-f32";
    }

    const int rc1 = std::system(
            (base_cmd + " --out \"" + out_dir.string() + "\" >\"" + stdout_summary_path.string() +
             "\" 2>\"" + stderr_summary_path.string() + "\"")
                    .c_str());
    EXPECT_EQ(rc1, 0) << ReadWholeFile(stderr_summary_path);
    const std::string raw_summary_stdout = ReadWholeFile(stdout_summary_path);
    EXPECT_EQ(raw_summary_stdout.find("Gobot file logging disabled"), std::string::npos) << raw_summary_stdout;
    const Json summary = Json::parse(raw_summary_stdout);
    EXPECT_TRUE(summary.at("ok").get<bool>());
    EXPECT_FALSE(std::filesystem::exists(ro_cwd / "gobot.log"));

    // Also verify --print-json emits pure descriptor JSON on stdout with unwritable HOME.
    const int rc2 = std::system(
            (base_cmd + " --print-json >\"" + stdout_desc_path.string() + "\" 2>/dev/null").c_str());
    EXPECT_EQ(rc2, 0);
    const Json desc_json = Json::parse(ReadWholeFile(stdout_desc_path));
    EXPECT_EQ(desc_json.at("schema_version").get<std::uint32_t>(), 1u);

    // Even early error paths (invalid --project before SceneRuntimeGuard) MUST NOT pollute stdout.
    const std::filesystem::path err_stdout_path = project.dir / "ro_home_err_stdout.txt";
    const std::string bad_project_cmd =
            std::string("cd \"") + ro_cwd.string() + "\" && env -u GOBOT_LOG_DIR HOME=\"" +
            fake_home.string() + "\" \"" + GOBOT_SCENE_EXPORT_BIN + "\"" +
            " --project \"" + (project.dir / "does_not_exist").string() + "\"" +
            " --scene \"" + ws_path + "\" --print-json >\"" + err_stdout_path.string() + "\" 2>/dev/null";
    const int rc3 = std::system(bad_project_cmd.c_str());
    EXPECT_NE(rc3, 0);
    EXPECT_TRUE(ReadWholeFile(err_stdout_path).empty());
}
#endif
#endif

TEST(TestReadOnlySceneConsumption, primitive_collision_shapes_preserve_real_type_precision_across_jscn_and_mjcf_import) {
    TempProject project("shape_precision");
    ProjectSettings::Scope scope(&project.settings);

    constexpr double kCylRadius = 0.018;
    constexpr double kCylHeight = 0.019;
    constexpr double kCapRadius = 0.0123456789012345;
    constexpr double kCapHeight = 0.0987654321098765;
    constexpr double kSphRadius = 0.0314159265358979;

    auto cyl = MakeRef<CylinderShape3D>();
    cyl->SetRadius(static_cast<RealType>(kCylRadius));
    cyl->SetHeight(static_cast<RealType>(kCylHeight));
    auto cap = MakeRef<CapsuleShape3D>();
    cap->SetRadius(static_cast<RealType>(kCapRadius));
    cap->SetHeight(static_cast<RealType>(kCapHeight));
    auto sph = MakeRef<SphereShape3D>();
    sph->SetRadius(static_cast<RealType>(kSphRadius));

    Variant accepted;
    ASSERT_TRUE(cyl->ValidatePropertyValue("radius", Variant(kCylRadius), &accepted));
    const double tol = ReadOnlySceneExtractor::IsDoublePrecisionBuild() ? 1e-15 : 1e-6;
    EXPECT_NEAR(accepted.convert<double>(), kCylRadius, tol);

    auto* root = Object::New<Node3D>();
    root->SetName("PrecisionShapes");
    auto add_col = [&](const char* name, Ref<Shape3D> s) {
        auto* col = Object::New<CollisionShape3D>();
        col->SetName(name);
        col->SetShape(std::move(s));
        root->AddChild(col);
    };
    add_col("cyl_col", cyl);
    add_col("cap_col", cap);
    add_col("sph_col", sph);

    const std::string jscn_res = "res://precision_shapes.jscn";
    auto packed = MakeRef<PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    ASSERT_TRUE(ResourceSaver::Save(packed, jscn_res));
    Object::Delete(root);

    auto loaded_packed = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(jscn_res));
    ASSERT_TRUE(loaded_packed.IsValid());
    Node* reloaded = loaded_packed->Instantiate();
    ASSERT_NE(reloaded, nullptr);
    auto* r_cyl = dynamic_cast<CollisionShape3D*>(reloaded->GetNode(NodePath("cyl_col")));
    auto* r_cap = dynamic_cast<CollisionShape3D*>(reloaded->GetNode(NodePath("cap_col")));
    auto* r_sph = dynamic_cast<CollisionShape3D*>(reloaded->GetNode(NodePath("sph_col")));
    ASSERT_NE(r_cyl, nullptr);
    ASSERT_NE(r_cap, nullptr);
    ASSERT_NE(r_sph, nullptr);
    auto cyl_out = dynamic_pointer_cast<CylinderShape3D>(r_cyl->GetShape());
    auto cap_out = dynamic_pointer_cast<CapsuleShape3D>(r_cap->GetShape());
    auto sph_out = dynamic_pointer_cast<SphereShape3D>(r_sph->GetShape());
    ASSERT_TRUE(cyl_out.IsValid());
    ASSERT_TRUE(cap_out.IsValid());
    ASSERT_TRUE(sph_out.IsValid());
    EXPECT_NEAR(static_cast<double>(cyl_out->GetRadius()), kCylRadius, tol);
    EXPECT_NEAR(static_cast<double>(cyl_out->GetHeight()), kCylHeight, tol);
    EXPECT_NEAR(static_cast<double>(cap_out->GetRadius()), kCapRadius, tol);
    EXPECT_NEAR(static_cast<double>(cap_out->GetHeight()), kCapHeight, tol);
    EXPECT_NEAR(static_cast<double>(sph_out->GetRadius()), kSphRadius, tol);
    Object::Delete(reloaded);

#ifdef GOBOT_HAS_MUJOCO
    // Also verify MJCF importer preserves full RealType precision for sphere/cylinder/capsule geoms.
    const std::filesystem::path mjcf_path = project.dir / "precision_geoms.xml";
    {
        std::ofstream ofs(mjcf_path);
        ofs << R"(<mujoco model="prec_geoms">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base_link" pos="0 0 0">
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <geom name="cup_cyl" type="cylinder" size="0.018 0.0095" contype="1" conaffinity="1"/>
      <geom name="cap_geom" type="capsule" size="0.0123456789012345 0.04938271605493825" contype="1" conaffinity="1"/>
      <geom name="sph_geom" type="sphere" size="0.0314159265358979" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
</mujoco>)";
    }
    auto mj_packed = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load("res://precision_geoms.xml"));
    ASSERT_TRUE(mj_packed.IsValid());
    Node* mj_root = mj_packed->Instantiate();
    ASSERT_NE(mj_root, nullptr);
    auto find_col = [&](const std::string& target) -> CollisionShape3D* {
        std::vector<Node*> stack{mj_root};
        while (!stack.empty()) {
            Node* cur = stack.back();
            stack.pop_back();
            if (auto* c = dynamic_cast<CollisionShape3D*>(cur); c != nullptr && c->GetName() == target) {
                return c;
            }
            for (std::size_t idx = 0; idx < cur->GetChildCount(); ++idx) stack.push_back(cur->GetChild(idx));
        }
        return nullptr;
    };
    auto* mj_cyl = find_col("cup_cyl");
    auto* mj_cap = find_col("cap_geom");
    auto* mj_sph = find_col("sph_geom");
    ASSERT_NE(mj_cyl, nullptr);
    ASSERT_NE(mj_cap, nullptr);
    ASSERT_NE(mj_sph, nullptr);
    EXPECT_NEAR(static_cast<double>(dynamic_pointer_cast<CylinderShape3D>(mj_cyl->GetShape())->GetRadius()), 0.018, tol);
    EXPECT_NEAR(static_cast<double>(dynamic_pointer_cast<CylinderShape3D>(mj_cyl->GetShape())->GetHeight()), 0.019, tol);
    EXPECT_NEAR(static_cast<double>(dynamic_pointer_cast<CapsuleShape3D>(mj_cap->GetShape())->GetRadius()), kCapRadius, tol);
    EXPECT_NEAR(static_cast<double>(dynamic_pointer_cast<CapsuleShape3D>(mj_cap->GetShape())->GetHeight()), kCapHeight, tol);
    EXPECT_NEAR(static_cast<double>(dynamic_pointer_cast<SphereShape3D>(mj_sph->GetShape())->GetRadius()), kSphRadius, tol);
    Object::Delete(mj_root);
#endif
}

TEST(TestReadOnlySceneConsumption, compiled_mjcf_preserves_full_ieee754_precision_across_model_keyframe_and_hfield) {
#ifdef GOBOT_HAS_MUJOCO
    TempProject project("mjcf_high_precision");
    ProjectSettings::Scope scope(&project.settings);

    constexpr double kJawLimit = 3.7524578917878086;
    constexpr double kBodyPosX = 0.1234567890123456;
    constexpr double kBodyMass = 1.234567890123456;
    constexpr double kInertiaX = 0.0123456789012345;
    constexpr double kDamping = 0.0234567890123456;
    constexpr double kArmature = 0.00123456789012345;
    constexpr double kGainKp = 12.34567890123456;
    constexpr double kGainKv = 0.2567890123456789;
    constexpr double kTimestep = 0.002000123456789;
    constexpr double kGravityZ = -9.80665123456789;

    auto* root = Object::New<Node3D>();
    root->SetName("HighPrecisionWorld");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(kTimestep));
    ps->SetGravity(Vector3(0.0, 0.0, static_cast<RealType>(kGravityZ)));
    ps->SetTolerance(static_cast<RealType>(1.234567890123e-8));
    ps->SetImpedanceRatio(static_cast<RealType>(1.123456789012345));
    root->AddChild(ps);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("prec_bot");
    robot->SetStableId("prec_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(kBodyMass));
    base->SetCenterOfMass(Vector3(static_cast<RealType>(0.00123456789012345), 0.0, 0.0));
    base->SetInertiaDiagonal(Vector3(static_cast<RealType>(kInertiaX),
                                     static_cast<RealType>(0.0234567890123456),
                                     static_cast<RealType>(0.0345678901234567)));
    robot->AddChild(base);

    auto* cup_col = Object::New<CollisionShape3D>();
    cup_col->SetName("cup_cyl");
    auto cyl = MakeRef<CylinderShape3D>();
    cyl->SetRadius(static_cast<RealType>(0.018));
    cyl->SetHeight(static_cast<RealType>(0.019));
    cup_col->SetShape(cyl);
    auto mat = MakeRef<PhysicsMaterial3D>();
    mat->SetSlidingFriction(static_cast<RealType>(0.8123456789012345));
    mat->SetContactCompliance(static_cast<RealType>(0.0123456789012345 * 0.0123456789012345));
    mat->SetContactDamping(static_cast<RealType>(1.0123456789012345));
    cup_col->SetPhysicsMaterial(mat);
    base->AddChild(cup_col);

    auto* jaw = Object::New<Link3D>();
    jaw->SetName("jaw_link");
    jaw->SetStableId("jaw_link");
    jaw->SetPosition(Vector3(static_cast<RealType>(kBodyPosX), 0.0, 0.0));
    jaw->SetHasInertial(true);
    jaw->SetMass(static_cast<RealType>(0.1023456789012345));
    jaw->SetInertiaDiagonal(Vector3(static_cast<RealType>(0.00018997123456789),
                                    static_cast<RealType>(0.00017712345678901),
                                    static_cast<RealType>(0.00001866941234567)));
    base->AddChild(jaw);

    auto* j1 = Object::New<Joint3D>();
    j1->SetName("jaw_joint");
    j1->SetStableId("jaw_joint");
    j1->SetParentLink("base_link");
    j1->SetChildLink("jaw_link");
    j1->SetJointType(JointType::Revolute);
    Vector3 axis(static_cast<RealType>(0.1234567890123456),
                 static_cast<RealType>(0.9876543210987654),
                 static_cast<RealType>(0.0976543210987654));
    axis.normalize();
    j1->SetAxis(axis);
    j1->SetLowerLimit(static_cast<RealType>(0.0));
    j1->SetUpperLimit(static_cast<RealType>(kJawLimit));
    j1->SetControlLowerLimit(static_cast<RealType>(0.0));
    j1->SetControlUpperLimit(static_cast<RealType>(kJawLimit));
    j1->SetForceLowerLimit(static_cast<RealType>(-2.123456789012345));
    j1->SetForceUpperLimit(static_cast<RealType>(2.123456789012345));
    j1->SetDamping(static_cast<RealType>(kDamping));
    j1->SetArmature(static_cast<RealType>(kArmature));
    j1->SetDriveMode(JointDriveMode::Position);
    j1->SetDriveStiffness(static_cast<RealType>(kGainKp));
    j1->SetDriveDamping(static_cast<RealType>(kGainKv));
    j1->SetInitialPosition(static_cast<RealType>(kJawLimit));
    j1->SetInitialVelocity(static_cast<RealType>(0.05123456789012345));
    jaw->AddChild(j1);

    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = false;
    opts.include_compiled_mujoco_artifact = true;
    opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult res =
            ReadOnlySceneExtractor::Extract(root, "res://high_prec.jscn", opts);
    Object::Delete(root);
    ASSERT_TRUE(res.ok) << res.error;
    ASSERT_TRUE(res.mujoco_artifact.has_value());

    const std::string& xml = res.mujoco_artifact->content;
    if (ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        // Must NOT be truncated to 6 significant digits (3.75246)!
        EXPECT_NE(xml.find("3.7524578917878086"), std::string::npos) << xml;
    }

    char mj_err[1024] = {};
    mjSpec* parsed_spec = mj_parseXMLString(xml.c_str(), nullptr, mj_err, sizeof(mj_err));
    ASSERT_NE(parsed_spec, nullptr) << mj_err;
    std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)> spec_guard(parsed_spec, mj_deleteSpec);
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(mj_compile(parsed_spec, nullptr), mj_deleteModel);
    ASSERT_NE(m, nullptr) << (mjs_getError(parsed_spec) ? mjs_getError(parsed_spec) : "compile failed");

    const double tol = ReadOnlySceneExtractor::IsDoublePrecisionBuild() ? 1e-14 : 1e-5;
    EXPECT_NEAR(m->opt.timestep, kTimestep, tol);
    EXPECT_NEAR(m->opt.gravity[2], kGravityZ, tol);
    EXPECT_NEAR(m->opt.tolerance, 1.234567890123e-8, tol);
    EXPECT_NEAR(m->opt.impratio, 1.123456789012345, tol);

    const int base_bid = mj_name2id(m.get(), mjOBJ_BODY, "prec_bot_base_link");
    const int jaw_bid = mj_name2id(m.get(), mjOBJ_BODY, "prec_bot_jaw_link");
    const int jid = mj_name2id(m.get(), mjOBJ_JOINT, "prec_bot_jaw_joint");
    const int gid = mj_name2id(m.get(), mjOBJ_GEOM, "prec_bot_cup_cyl");
    const int key_id = mj_name2id(m.get(), mjOBJ_KEY, "initial_state");
    ASSERT_GE(base_bid, 0);
    ASSERT_GE(jaw_bid, 0);
    ASSERT_GE(jid, 0);
    ASSERT_GE(gid, 0);
    ASSERT_GE(key_id, 0);

    EXPECT_NEAR(m->body_mass[base_bid], kBodyMass, tol);
    EXPECT_NEAR(m->body_inertia[3 * base_bid + 0], kInertiaX, tol);
    EXPECT_NEAR(m->body_pos[3 * jaw_bid + 0], kBodyPosX, tol);
    EXPECT_NEAR(m->jnt_range[2 * jid + 1], kJawLimit, tol);
    EXPECT_NEAR(m->jnt_axis[3 * jid + 0], static_cast<double>(axis.x()), tol);
    EXPECT_NEAR(m->jnt_axis[3 * jid + 1], static_cast<double>(axis.y()), tol);
    EXPECT_NEAR(m->jnt_axis[3 * jid + 2], static_cast<double>(axis.z()), tol);
    EXPECT_NEAR(m->dof_damping[m->jnt_dofadr[jid]], kDamping, tol);
    EXPECT_NEAR(m->dof_armature[m->jnt_dofadr[jid]], kArmature, tol);
    EXPECT_NEAR(m->geom_size[3 * gid + 0], 0.018, tol);
    EXPECT_NEAR(m->geom_size[3 * gid + 1], 0.0095, tol);
    EXPECT_NEAR(m->geom_friction[3 * gid + 0], 0.8123456789012345, tol);
    EXPECT_NEAR(m->geom_solref[2 * gid + 0], 0.0123456789012345, tol);
    EXPECT_NEAR(m->geom_solref[2 * gid + 1], 1.0123456789012345, tol);
    ASSERT_EQ(m->nu, 1);
    EXPECT_NEAR(m->actuator_ctrlrange[1], kJawLimit, tol);
    EXPECT_NEAR(m->actuator_forcerange[1], 2.123456789012345, tol);
    EXPECT_NEAR(m->actuator_gainprm[0], kGainKp, tol);
    EXPECT_NEAR(m->actuator_biasprm[1], -kGainKp, tol);
    EXPECT_NEAR(m->actuator_biasprm[2], -kGainKv, tol);
    EXPECT_NEAR(m->key_qpos[m->jnt_qposadr[jid]], kJawLimit, tol);
    EXPECT_NEAR(m->key_qvel[m->jnt_dofadr[jid]], 0.05123456789012345, tol);
    EXPECT_NEAR(m->key_ctrl[0], kJawLimit, tol);

    // Also verify PhysicsTerrainSnapshot heightfield row-reversed elevation lossless round-trip!
    PhysicsSceneSnapshot hf_snap;
    PhysicsRobotSnapshot dummy_robot;
    dummy_robot.name = "ball";
    dummy_robot.standalone_rigid_body = true;
    PhysicsLinkSnapshot dummy_link;
    dummy_link.name = "ball";
    dummy_link.mass = static_cast<RealType>(1.0);
    dummy_link.inertia_diagonal = Vector3(0.01, 0.01, 0.01);
    dummy_link.global_transform.translation() = Vector3(0.0, 0.0, 2.0);
    dummy_robot.links.push_back(dummy_link);
    hf_snap.robots.push_back(dummy_robot);

    PhysicsTerrainSnapshot terrain;
    terrain.name = "asym_hf";
    PhysicsTerrainHeightFieldSnapshot hf;
    hf.rows = 2;
    hf.cols = 3;
    hf.size = Vector2(static_cast<RealType>(2.123456789012345), static_cast<RealType>(3.234567890123456));
    hf.base_thickness = static_cast<RealType>(0.1234567890123456);
    // Asymmetric 2x3 matrix so row-flip bugs would immediately fail!
    hf.heights = {
            static_cast<RealType>(0.0), static_cast<RealType>(0.1234567), static_cast<RealType>(0.2345678),
            static_cast<RealType>(0.5432109), static_cast<RealType>(0.8765432), static_cast<RealType>(1.0)};
    terrain.heightfields.push_back(hf);
    hf_snap.terrains.push_back(terrain);

    PhysicsSceneArtifact hf_artifact;
    std::string hf_err;
    ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
            PhysicsBackendType::MuJoCoCpu, hf_snap, PhysicsWorldSettings{}, &hf_artifact, &hf_err))
            << hf_err;
    mjSpec* hf_spec = mj_parseXMLString(hf_artifact.content.c_str(), nullptr, mj_err, sizeof(mj_err));
    ASSERT_NE(hf_spec, nullptr) << mj_err;
    std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)> hf_spec_guard(hf_spec, mj_deleteSpec);
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m_hf(mj_compile(hf_spec, nullptr), mj_deleteModel);
    ASSERT_NE(m_hf, nullptr);
    ASSERT_EQ(m_hf->nhfield, 1);
    EXPECT_NEAR(m_hf->hfield_size[0], 2.123456789012345 * 0.5, tol);
    EXPECT_NEAR(m_hf->hfield_size[1], 3.234567890123456 * 0.5, tol);
    EXPECT_NEAR(m_hf->hfield_size[3], 0.1234567890123456, tol);
    ASSERT_EQ(m_hf->nhfielddata, 6);
    // NormalizeHeightFieldData flips source_row -> MuJoCo row 0 = bottom (source row 1), row 1 = top (source row 0)
    const std::array<float, 6> expected_hf = {0.5432109f, 0.8765432f, 1.0f, 0.0f, 0.1234567f, 0.2345678f};
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(m_hf->hfield_data[i], expected_hf[static_cast<std::size_t>(i)], 1e-7f) << "hfield_data[" << i << "]";
    }

    // Also verify near-default 1e-16 pose residuals (which mj_saveXMLString omits) survive round-trip bit-exact.
    if (ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        PhysicsSceneSnapshot eps_snap;
        PhysicsRobotSnapshot eps_robot;
        eps_robot.name = "eps_bot";
        PhysicsLinkSnapshot base_l;
        base_l.name = "base";
        base_l.has_inertial = true;
        base_l.mass = static_cast<RealType>(1.0);
        base_l.inertia_diagonal = Vector3(0.01, 0.01, 0.01);
        eps_robot.links.push_back(base_l);

        PhysicsLinkSnapshot child_l;
        child_l.name = "child";
        child_l.has_inertial = true;
        child_l.mass = static_cast<RealType>(1.0);
        child_l.inertia_diagonal = Vector3(0.01, 0.01, 0.01);
        constexpr double kTinyPos = 1.25e-16;
        constexpr double kTinyAngle = -2.4492935982947064e-16; // sin(angle/2) == -1.2246467991473532e-16
        child_l.global_transform = Affine3::Identity();
        child_l.global_transform.translation() = Vector3(kTinyPos, 0.0, 0.0);
        child_l.global_transform.linear() =
                AngleAxis(static_cast<RealType>(kTinyAngle), Vector3::UnitX()).toRotationMatrix();
        eps_robot.links.push_back(child_l);

        PhysicsJointSnapshot j;
        j.name = "j";
        j.parent_link = "base";
        j.child_link = "child";
        j.joint_type = static_cast<int>(JointType::Revolute);
        j.global_transform = child_l.global_transform;
        j.axis = Vector3(0.0, 1.25e-16, 1.0);
        eps_robot.joints.push_back(j);
        eps_snap.robots.push_back(eps_robot);

        PhysicsSceneArtifact eps_artifact;
        std::string eps_err;
        ASSERT_TRUE(PhysicsServer::CompileSceneArtifact(
                PhysicsBackendType::MuJoCoCpu, eps_snap, PhysicsWorldSettings{}, &eps_artifact, &eps_err))
                << eps_err;
        mjSpec* eps_spec = mj_parseXMLString(eps_artifact.content.c_str(), nullptr, mj_err, sizeof(mj_err));
        ASSERT_NE(eps_spec, nullptr) << mj_err;
        std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)> eps_spec_guard(eps_spec, mj_deleteSpec);
        std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m_eps(mj_compile(eps_spec, nullptr), mj_deleteModel);
        ASSERT_NE(m_eps, nullptr);
        const int eps_bid = mj_name2id(m_eps.get(), mjOBJ_BODY, "eps_bot_child");
        const int eps_jid = mj_name2id(m_eps.get(), mjOBJ_JOINT, "eps_bot_j");
        ASSERT_GE(eps_bid, 0);
        ASSERT_GE(eps_jid, 0);
        EXPECT_DOUBLE_EQ(m_eps->body_pos[3 * eps_bid + 0], kTinyPos);
        EXPECT_NEAR(m_eps->body_quat[4 * eps_bid + 1], -1.2246467991473532e-16, 1e-30);
        EXPECT_NEAR(m_eps->jnt_axis[3 * eps_jid + 1], 1.25e-16, 1e-30);
    }
#else
    GTEST_SKIP() << "MuJoCo backend disabled in this build.";
#endif
}

} // namespace
