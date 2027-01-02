/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#ifdef GOBOT_HAS_MUJOCO
#include <mujoco/mujoco.h>
#endif

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/object.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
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
#include "gobot/scene/resources/convex_mesh_shape_3d.hpp"
#include "gobot/scene/resources/cylinder_shape_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/physics_material_3d.hpp"
#include "gobot/scene/resources/sensor_noise_model.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_bundle_reader.hpp"
#include "gobot/scene/scene_descriptor.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/scene/sensor_3d.hpp"
#include "gobot/scene/terrain_3d.hpp"

namespace {

using namespace gobot;

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        dir = std::filesystem::temp_directory_path() / ("gobot_s47b1_" + tag);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

struct TempProject {
    std::filesystem::path dir;
    ProjectSettings settings{false};
    explicit TempProject(const std::string& tag) {
        dir = std::filesystem::temp_directory_path() / ("gobot_s47b1_proj_" + tag);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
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
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void WriteWholeFile(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
}

Ref<BoxShape3D> MakeBox(double sx, double sy, double sz) {
    auto b = MakeRef<BoxShape3D>();
    b->SetSize(Vector3(static_cast<RealType>(sx), static_cast<RealType>(sy), static_cast<RealType>(sz)));
    return b;
}

Ref<ConvexMeshShape3D> MakeTetraConvexMesh() {
    auto arr_mesh = MakeRef<ArrayMesh>();
    MeshSurfaceData surface;
    surface.vertices = {
            Vector3(0.0, 0.0, 0.0),
            Vector3(0.08, 0.0, 0.0),
            Vector3(0.0, 0.08, 0.0),
            Vector3(0.0, 0.0, 0.08),
    };
    surface.indices = {0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3};
    arr_mesh->SetSurfaces({surface});
    auto mesh = MakeRef<ConvexMeshShape3D>();
    mesh->SetMesh(arr_mesh);
    return mesh;
}

// Re-signs scene_descriptor.v1.json (updating compiled_physics_artifact.xml_sha256 when XML changed),
// manifest.json, and manifest.sha256 so cryptographic verification succeeds and tests exercise
// deep physics/structural/keyframe cross-checks.
void ReSignBundleDirectory(const std::filesystem::path& bundle_dir, bool sync_descriptor_xml_sha = true) {
    Json manifest = Json::parse(ReadWholeFile(bundle_dir / "manifest.json"));
    if (sync_descriptor_xml_sha &&
        manifest.contains("compiled_mujoco_xml_relpath") &&
        manifest["compiled_mujoco_xml_relpath"].is_string() &&
        !manifest["compiled_mujoco_xml_relpath"].get<std::string>().empty()) {
        const std::string xml_rel = manifest["compiled_mujoco_xml_relpath"].get<std::string>();
        if (std::filesystem::exists(bundle_dir / xml_rel)) {
            const std::string xml_sha = ReadOnlySceneExtractor::ComputeSha256Hex(ReadWholeFile(bundle_dir / xml_rel));
            Json desc = Json::parse(ReadWholeFile(bundle_dir / "scene_descriptor.v1.json"));
            if (desc.contains("compiled_physics_artifact") && desc["compiled_physics_artifact"].is_object()) {
                desc["compiled_physics_artifact"]["xml_sha256"] = xml_sha;
                WriteWholeFile(bundle_dir / "scene_descriptor.v1.json", desc.dump(2) + "\n");
            }
        }
    }
    std::map<std::string, std::string> sha_inventory;
    for (Json& item : manifest["files"]) {
        const std::string rel = item["relpath"].get<std::string>();
        const std::string bytes = ReadWholeFile(bundle_dir / rel);
        const std::string sha = ReadOnlySceneExtractor::ComputeSha256Hex(bytes);
        item["bytes"] = static_cast<std::uint64_t>(bytes.size());
        item["sha256"] = sha;
        sha_inventory[rel] = sha;
        if (rel == "scene_descriptor.v1.json") {
            manifest["descriptor_sha256"] = sha;
        }
        if (manifest.contains("compiled_mujoco_xml_relpath") &&
            manifest["compiled_mujoco_xml_relpath"].is_string() &&
            manifest["compiled_mujoco_xml_relpath"].get<std::string>() == rel) {
            manifest["compiled_mujoco_xml_sha256"] = sha;
        }
    }
    const std::string manifest_text = manifest.dump(2) + "\n";
    WriteWholeFile(bundle_dir / "manifest.json", manifest_text);
    sha_inventory["manifest.json"] = ReadOnlySceneExtractor::ComputeSha256Hex(manifest_text);

    std::ostringstream sha_file;
    for (const auto& [rel, sha] : sha_inventory) {
        sha_file << sha << "  " << rel << "\n";
    }
    WriteWholeFile(bundle_dir / "manifest.sha256", sha_file.str());
}

// Builds a rich multi-entity scene:
//   - Custom PhysicsSettings (timestep=0.0025, gravity=-9.80665, newton/implicitfast)
//   - Robot3D with revolute (non-zero reference_position != initial_position, initial_velocity != 0),
//     prismatic mimic follower, continuous joint, AttachmentPad3D (6-flag limits), Sensor3D (IMU),
//     mounted Camera3D, convex mesh collision shape
//   - Standalone RigidBody3D with tilted quaternion + non-zero linear & world angular velocity
//   - World Camera3D, Terrain3D box, and loose static CollisionShape3D
Node3D* CreateRichVerificationScene() {
    auto* root = Object::New<Node3D>();
    root->SetName("WorkcellRoot");
    root->SetStableId("workcell_root");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(0.0025));
    ps->SetGravity(Vector3(0.0, 0.0, static_cast<RealType>(-9.80665)));
    root->AddChild(ps);

    // Static ground table
    auto* table_col = Object::New<CollisionShape3D>();
    table_col->SetName("table_top");
    table_col->SetStableId("table_top");
    table_col->SetPosition(Vector3(0.0, 0.0, -0.05));
    table_col->SetShape(MakeBox(2.0, 2.0, 0.1));
    root->AddChild(table_col);

    // Terrain box
    auto* terrain = Object::New<Terrain3D>();
    terrain->SetName("floor_terrain");
    terrain->SetStableId("floor_terrain");
    TerrainBox tb;
    tb.center = Vector3(0.0, 0.0, -0.5);
    tb.size = Vector3(4.0, 4.0, 0.2);
    terrain->SetBoxes({tb});
    root->AddChild(terrain);

    // World camera
    auto* world_cam = Object::New<Camera3D>();
    world_cam->SetName("overview_cam");
    world_cam->SetStableId("overview_cam");
    world_cam->SetFrameId("world_overview");
    world_cam->SetPosition(Vector3(1.5, -1.2, 1.1));
    root->AddChild(world_cam);

    // Articulated robot
    auto* robot = Object::New<Robot3D>();
    robot->SetName("arm_bot");
    robot->SetStableId("arm_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetPosition(Vector3(0.0, 0.0, 0.15));
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(8.0));
    base->SetInertiaDiagonal(Vector3(0.08, 0.08, 0.08));
    auto* base_col = Object::New<CollisionShape3D>();
    base_col->SetName("base_col");
    base_col->SetStableId("base_col");
    base_col->SetShape(MakeBox(0.24, 0.24, 0.20));
    base->AddChild(base_col);
    robot->AddChild(base);

    auto* upper = Object::New<Link3D>();
    upper->SetName("upper_link");
    upper->SetStableId("upper_link");
    upper->SetPosition(Vector3(0.0, 0.0, 0.25));
    upper->SetHasInertial(true);
    upper->SetMass(static_cast<RealType>(2.2));
    upper->SetInertiaDiagonal(Vector3(0.02, 0.02, 0.01));
    auto* upper_col = Object::New<CollisionShape3D>();
    upper_col->SetName("upper_mesh_col");
    upper_col->SetStableId("upper_mesh_col");
    upper_col->SetPosition(Vector3(0.0, 0.0, 0.12));
    upper_col->SetShape(MakeTetraConvexMesh());
    upper->AddChild(upper_col);
    base->AddChild(upper);

    auto* shoulder = Object::New<Joint3D>();
    shoulder->SetName("shoulder_joint");
    shoulder->SetStableId("shoulder_joint");
    shoulder->SetParentLink("base_link");
    shoulder->SetChildLink("upper_link");
    shoulder->SetJointType(JointType::Revolute);
    shoulder->SetAxis(Vector3(0.0, 1.0, 0.0));
    shoulder->SetLowerLimit(static_cast<RealType>(-1.5));
    shoulder->SetUpperLimit(static_cast<RealType>(1.5));
    shoulder->SetControlLowerLimit(static_cast<RealType>(-1.5));
    shoulder->SetControlUpperLimit(static_cast<RealType>(1.5));
    shoulder->SetForceLowerLimit(static_cast<RealType>(-35.0));
    shoulder->SetForceUpperLimit(static_cast<RealType>(35.0));
    shoulder->SetDamping(static_cast<RealType>(0.25));
    shoulder->SetArmature(static_cast<RealType>(0.01));
    shoulder->SetDriveMode(JointDriveMode::Position);
    shoulder->SetDriveStiffness(static_cast<RealType>(120.0));
    shoulder->SetDriveDamping(static_cast<RealType>(8.0));
    // Intentionally separate reference_position (qpos0) from initial_position!
    shoulder->SetJointReferencePosition(static_cast<RealType>(0.125));
    shoulder->SetInitialPosition(static_cast<RealType>(0.425));
    shoulder->SetInitialVelocity(static_cast<RealType>(-0.15));
    upper->AddChild(shoulder);

    auto* wrist = Object::New<Link3D>();
    wrist->SetName("wrist_link");
    wrist->SetStableId("wrist_link");
    wrist->SetPosition(Vector3(0.0, 0.0, 0.25));
    wrist->SetHasInertial(true);
    wrist->SetMass(static_cast<RealType>(0.9));
    wrist->SetInertiaDiagonal(Vector3(0.005, 0.005, 0.004));
    auto* wrist_col = Object::New<CollisionShape3D>();
    wrist_col->SetName("wrist_cyl");
    wrist_col->SetStableId("wrist_cyl");
    auto cyl = MakeRef<CylinderShape3D>();
    cyl->SetRadius(static_cast<RealType>(0.035));
    cyl->SetHeight(static_cast<RealType>(0.06));
    wrist_col->SetShape(cyl);
    wrist->AddChild(wrist_col);

    // Mounted wrist camera
    auto* wrist_cam = Object::New<Camera3D>();
    wrist_cam->SetName("wrist_cam");
    wrist_cam->SetStableId("wrist_cam");
    wrist_cam->SetFrameId("arm_bot/wrist_cam");
    wrist_cam->SetPosition(Vector3(0.0, 0.04, 0.02));
    wrist->AddChild(wrist_cam);

    // IMU sensor on wrist
    auto* imu = Object::New<IMUSensor3D>();
    imu->SetName("wrist_imu");
    imu->SetStableId("wrist_imu");
    wrist->AddChild(imu);

    // AttachmentPad3D with 6-flag overload limits
    auto* pad = Object::New<AttachmentPad3D>();
    pad->SetName("suction_pad");
    pad->SetStableId("suction_pad");
    pad->SetPosition(Vector3(0.0, 0.0, 0.04));
    pad->SetPadRadius(static_cast<RealType>(0.022));
    pad->SetMaxNormalTensionN(static_cast<RealType>(60.0));
    pad->SetMaxTangentialShearN(static_cast<RealType>(30.0));
    pad->SetMaxTotalForceN(static_cast<RealType>(70.0));
    pad->SetMaxPeelMomentNm(static_cast<RealType>(3.5));
    pad->SetMaxTwistMomentNm(static_cast<RealType>(3.0));
    pad->SetMaxTotalTorqueNm(static_cast<RealType>(4.2));
    pad->SetOverloadBreakTimeS(static_cast<RealType>(0.04));
    wrist->AddChild(pad);
    upper->AddChild(wrist);

    auto* wrist_roll = Object::New<Joint3D>();
    wrist_roll->SetName("wrist_roll");
    wrist_roll->SetStableId("wrist_roll");
    wrist_roll->SetParentLink("upper_link");
    wrist_roll->SetChildLink("wrist_link");
    wrist_roll->SetJointType(JointType::Continuous);
    wrist_roll->SetAxis(Vector3(0.0, 0.0, 1.0));
    wrist_roll->SetDriveMode(JointDriveMode::Velocity);
    wrist_roll->SetDriveDamping(static_cast<RealType>(4.0));
    wrist_roll->SetEffortLimit(static_cast<RealType>(12.0));
    wrist_roll->SetInitialPosition(static_cast<RealType>(-0.3));
    wrist_roll->SetInitialVelocity(static_cast<RealType>(0.2));
    wrist->AddChild(wrist_roll);

    // Prismatic finger with mimic on shoulder_joint
    auto* finger = Object::New<Link3D>();
    finger->SetName("finger_link");
    finger->SetStableId("finger_link");
    finger->SetPosition(Vector3(0.05, 0.0, 0.06));
    finger->SetHasInertial(true);
    finger->SetMass(static_cast<RealType>(0.2));
    finger->SetInertiaDiagonal(Vector3(0.001, 0.001, 0.001));
    auto* finger_col = Object::New<CollisionShape3D>();
    finger_col->SetName("finger_box");
    finger_col->SetStableId("finger_box");
    finger_col->SetShape(MakeBox(0.02, 0.02, 0.04));
    finger->AddChild(finger_col);
    wrist->AddChild(finger);

    auto* finger_slide = Object::New<Joint3D>();
    finger_slide->SetName("finger_slide");
    finger_slide->SetStableId("finger_slide");
    finger_slide->SetParentLink("wrist_link");
    finger_slide->SetChildLink("finger_link");
    finger_slide->SetJointType(JointType::Prismatic);
    finger_slide->SetAxis(Vector3(1.0, 0.0, 0.0));
    finger_slide->SetLowerLimit(static_cast<RealType>(-0.04));
    finger_slide->SetUpperLimit(static_cast<RealType>(0.04));
    finger_slide->SetDriveMode(JointDriveMode::Passive);
    finger_slide->SetMimicJoint("shoulder_joint");
    finger_slide->SetMimicMultiplier(static_cast<RealType>(0.05));
    finger_slide->SetMimicOffset(static_cast<RealType>(0.0));
    finger_slide->SetInitialPosition(static_cast<RealType>(0.015));
    finger->AddChild(finger_slide);

    // Standalone RigidBody3D with tilted pose and non-zero linear + world angular velocity
    auto* box_body = Object::New<RigidBody3D>();
    box_body->SetName("payload_box");
    box_body->SetStableId("payload_box");
    box_body->SetPosition(Vector3(0.65, 0.15, 0.25));
    const Quaternion tilt(AngleAxis(static_cast<RealType>(0.45), Vector3(0.0, 0.0, 1.0)) *
                          AngleAxis(static_cast<RealType>(0.25), Vector3(1.0, 0.0, 0.0)));
    box_body->SetQuaternion(tilt);
    box_body->SetHasInertial(true);
    box_body->SetMass(static_cast<RealType>(1.5));
    box_body->SetInertiaDiagonal(Vector3(0.01, 0.012, 0.014));
    box_body->SetInitialLinearVelocity(Vector3(0.18, -0.07, 0.05));
    box_body->SetInitialAngularVelocity(Vector3(0.3, -0.2, 0.6));
    auto* box_col = Object::New<CollisionShape3D>();
    box_col->SetName("payload_col");
    box_col->SetStableId("payload_col");
    box_col->SetShape(MakeBox(0.16, 0.14, 0.12));
    box_body->AddChild(box_col);
    root->AddChild(box_body);

    return root;
}

TEST(TestSceneBundleReader, from_json_lossless_round_trip_and_strict_rejections) {
    TempProject project("from_json_roundtrip");
    ProjectSettings::Scope scope(&project.settings);

    Node3D* root = CreateRichVerificationScene();
    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = false;
    opts.include_compiled_mujoco_artifact = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();
    opts.check_initial_self_contacts = false;

    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://rich_workcell.jscn", opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const Json canonical = ReadOnlySceneExtractor::ToJson(extracted.descriptor);
    ReadOnlySceneDescriptor parsed;
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::FromJson(canonical, &parsed, &err)) << err;
    EXPECT_EQ(ReadOnlySceneExtractor::ToJson(parsed), canonical);

    // Backward-compatibility: older v1 bundle without max_total_force_n / max_total_torque_nm parses cleanly.
    {
        Json legacy = canonical;
        ASSERT_FALSE(legacy["robots"][0]["attachment_pads"].empty());
        legacy["robots"][0]["attachment_pads"][0]["overload_limits"].erase("max_total_force_n");
        legacy["robots"][0]["attachment_pads"][0]["overload_limits"].erase("max_total_torque_nm");
        ReadOnlySceneDescriptor legacy_parsed;
        ASSERT_TRUE(ReadOnlySceneExtractor::FromJson(legacy, &legacy_parsed, &err)) << err;
        EXPECT_DOUBLE_EQ(legacy_parsed.robots[0].attachment_pads[0].overload_limits.max_total_force_n, 0.0);
        EXPECT_DOUBLE_EQ(legacy_parsed.robots[0].attachment_pads[0].overload_limits.max_total_torque_nm, 0.0);
    }

    // Strict rejections
    {
        Json bad_ver = canonical;
        bad_ver["schema_version"] = 2;
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_ver, &parsed, &err));
    }
    {
        Json dup_id = canonical;
        dup_id["robots"][0]["links"][1]["stable_id"] = dup_id["robots"][0]["links"][0]["stable_id"];
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(dup_id, &parsed, &err));
    }
    {
        Json bad_quat = canonical;
        bad_quat["initial_state"]["floating_bases"][0]["quaternion_wxyz"] = {2.0, 0.0, 0.0, 0.0};
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_quat, &parsed, &err));
    }
    {
        Json bad_jt = canonical;
        bad_jt["robots"][0]["joints"][0]["joint_type"] = "ball";
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_jt, &parsed, &err));
    }
    {
        Json bad_dt = canonical;
        bad_dt["physics_settings"]["fixed_time_step_s"] = 0.0;
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_dt, &parsed, &err));
    }
    {
        Json bad_so3 = canonical;
        bad_so3["cameras"][0]["extrinsics"]["world_from_opencv"][0] = 2.5;
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_so3, &parsed, &err));
    }
    // P2-1: Stable identity linkage mismatches in initial_state must fail closed.
    {
        Json bad_j_id = canonical;
        ASSERT_FALSE(bad_j_id["initial_state"]["joints"].empty());
        bad_j_id["initial_state"]["joints"][0]["stable_id"] =
                bad_j_id["initial_state"]["joints"][0]["stable_id"].get<std::uint64_t>() + 1u;
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_j_id, &parsed, &err));
    }
    {
        Json bad_fb_id = canonical;
        ASSERT_FALSE(bad_fb_id["initial_state"]["floating_bases"].empty());
        bad_fb_id["initial_state"]["floating_bases"][0]["stable_id"] =
                bad_fb_id["initial_state"]["floating_bases"][0]["stable_id"].get<std::uint64_t>() + 1u;
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_fb_id, &parsed, &err));
    }
    {
        Json bad_rt_name = canonical;
        bad_rt_name["initial_state"]["joints"][0]["runtime_joint_name"] = "wrong_prefix_shoulder_joint";
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_rt_name, &parsed, &err));
    }
    {
        Json bad_init_jtype = canonical;
        bad_init_jtype["initial_state"]["joints"][0]["joint_type"] = "prismatic";
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_init_jtype, &parsed, &err));
    }
    {
        Json dup_init_joint = canonical;
        dup_init_joint["initial_state"]["joints"].push_back(dup_init_joint["initial_state"]["joints"][0]);
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(dup_init_joint, &parsed, &err));
    }
    {
        Json missing_init_joint = canonical;
        missing_init_joint["initial_state"]["joints"].erase(0);
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(missing_init_joint, &parsed, &err));
    }
    // P1-2: Descriptor-level actuator mode & drive_mode inconsistencies must fail closed.
    {
        Json bad_act_mode = canonical;
        ASSERT_FALSE(bad_act_mode["initial_state"]["actuators"].empty());
        bad_act_mode["initial_state"]["actuators"][0]["mode"] = "velocity";
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_act_mode, &parsed, &err));
    }
    {
        Json bad_drive_mode = canonical;
        bad_drive_mode["robots"][0]["joints"][0]["actuator"]["drive_mode"] = "velocity";
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_drive_mode, &parsed, &err));
    }
    {
        Json bad_init_drive_mode = canonical;
        bad_init_drive_mode["initial_state"]["joints"][0]["drive_mode"] = "velocity";
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad_init_drive_mode, &parsed, &err));
    }
    {
        Json zero_axis = canonical;
        zero_axis["robots"][0]["joints"][0]["axis"] = {0.0, 0.0, 0.0};
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(zero_axis, &parsed, &err));
    }

    // Positive multi-RigidBody3D descriptor-only round-trip (two standalone bodies both have
    // joint_name/runtime_joint_name == "free_joint" when no compiled_physics_artifact is present).
    {
        auto* two_root = Object::New<Node3D>();
        two_root->SetName("TwoBodiesRoot");
        two_root->SetStableId("two_bodies_root");
        for (int idx = 0; idx < 2; ++idx) {
            auto* rb = Object::New<RigidBody3D>();
            rb->SetName(idx == 0 ? "box_a" : "box_b");
            rb->SetStableId(idx == 0 ? "box_a" : "box_b");
            rb->SetPosition(Vector3(static_cast<RealType>(idx * 0.5), 0.0, 0.2));
            rb->SetHasInertial(true);
            rb->SetMass(static_cast<RealType>(1.0));
            rb->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
            auto* col = Object::New<CollisionShape3D>();
            col->SetName(idx == 0 ? "col_a" : "col_b");
            col->SetStableId(idx == 0 ? "col_a" : "col_b");
            col->SetShape(MakeBox(0.1, 0.1, 0.1));
            rb->AddChild(col);
            two_root->AddChild(rb);
        }
        ReadOnlySceneExportOptions no_art_opts;
        no_art_opts.require_double_precision = false;
        no_art_opts.include_compiled_mujoco_artifact = false;
        no_art_opts.check_initial_self_contacts = false;
        const ReadOnlySceneExportResult two_res =
                ReadOnlySceneExtractor::Extract(two_root, "res://two_bodies.jscn", no_art_opts);
        Object::Delete(two_root);
        ASSERT_TRUE(two_res.ok) << two_res.error;
        const Json two_json = ReadOnlySceneExtractor::ToJson(two_res.descriptor);
        ReadOnlySceneDescriptor two_parsed;
        ASSERT_TRUE(ReadOnlySceneExtractor::FromJson(two_json, &two_parsed, &err)) << err;
        EXPECT_EQ(two_parsed.initial_state.floating_bases.size(), 2u);
    }
}

TEST(TestSceneBundleReader, load_verified_authoritative_initial_state_and_t0_parity) {
    TempDirGuard isolated("hermetic_load");
    const std::filesystem::path isolated_bundle = isolated.dir / "copied_bundle";

    ReadOnlySceneExportResult extracted;
    PhysicsSceneSnapshot live_snapshot;
    PhysicsWorldSettings live_settings;

    // Export inside a temporary project, copy bundle to isolated dir, then destroy the source project!
    {
        TempProject project("authoritative_t0");
        ProjectSettings::Scope scope(&project.settings);

        Node3D* root = CreateRichVerificationScene();
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, "res://rich_workcell.jscn"));

        CompiledPhysicsScene live_compiled;
        std::string compile_err;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(root, &live_compiled, &compile_err)) << compile_err;
        live_snapshot = std::move(live_compiled.snapshot);
        live_settings = live_snapshot.authored_world_settings.value_or(PhysicsWorldSettings{});

        ReadOnlySceneExportOptions exp_opts;
        exp_opts.require_double_precision = false;
        exp_opts.include_compiled_mujoco_artifact = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();
        exp_opts.check_initial_self_contacts = false;
        extracted = ReadOnlySceneExtractor::LoadAndExtractFromPath("res://rich_workcell.jscn", exp_opts);
        Object::Delete(root);
        ASSERT_TRUE(extracted.ok) << extracted.error;

        const std::filesystem::path src_bundle = project.dir / "exported_bundle";
        std::string write_err;
        ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, src_bundle.string(), &write_err)) << write_err;
        std::filesystem::copy(src_bundle, isolated_bundle, std::filesystem::copy_options::recursive);
    }
    // Source project is now completely deleted from disk.

    SceneBundleLoadOptions load_opts;
    load_opts.allow_f32_preview = false;

    if (!ReadOnlySceneExtractor::IsMuJoCoArtifactSupported()) {
        // Without MuJoCo compiled in, descriptor has no compiled artifact (MissingCompiledPhysicsArtifact);
        // also verify BackendUnavailable when forcing a synthetic compiled_physics_artifact.
        const SceneBundleLoadResult no_art = SceneBundleReader::LoadVerified(isolated_bundle.string(), load_opts);
        EXPECT_FALSE(no_art.ok);
        EXPECT_EQ(no_art.error_code, SceneBundleLoadErrorCode::MissingCompiledPhysicsArtifact);

        load_opts.require_compiled_physics_artifact = false;
        load_opts.verify_physics_model_and_initial_state = false;
        const SceneBundleLoadResult desc_only = SceneBundleReader::LoadVerified(isolated_bundle.string(), load_opts);
        ASSERT_TRUE(desc_only.ok) << desc_only.error;
        EXPECT_EQ(desc_only.bundle.descriptor.robots.size(), 2u);

        PhysicsBundleContract dummy_contract;
        dummy_contract.compiled_xml_bytes = "<mujoco/>";
        PhysicsBundleVerificationReport dummy_report;
        EXPECT_FALSE(PhysicsServer::VerifyCompiledBundle(
                PhysicsBackendType::MuJoCoCpu, dummy_contract, &dummy_report));
        EXPECT_EQ(dummy_report.error_code, "backend_unavailable");
        return;
    }

    const SceneBundleLoadResult loaded = SceneBundleReader::LoadVerified(isolated_bundle.string(), load_opts);
    ASSERT_TRUE(loaded.ok) << loaded.error;
    EXPECT_EQ(loaded.error_code, SceneBundleLoadErrorCode::Ok);
    EXPECT_FALSE(loaded.bundle.preview_f32);
    ASSERT_TRUE(loaded.bundle.HasCompiledPhysicsArtifact());
    ASSERT_TRUE(loaded.bundle.physics_verification.has_value());

    const PhysicsBundleVerificationReport& pv = *loaded.bundle.physics_verification;
    EXPECT_TRUE(pv.ok);
    EXPECT_TRUE(pv.has_initial_state_keyframe);
    constexpr double tol = 1e-12;
    EXPECT_LE(pv.max_keyframe_qpos_diff, tol);
    EXPECT_LE(pv.max_keyframe_qvel_diff, tol);
    EXPECT_LE(pv.max_keyframe_ctrl_diff, tol);

    // Check qpos0 stayed at reference_position (0.125), NOT initial_position (0.425)!
#ifdef GOBOT_HAS_MUJOCO
    char mj_err[1024] = {};
    mjVFS vfs;
    mj_defaultVFS(&vfs);
    ASSERT_EQ(mj_addBufferVFS(&vfs, "ref.xml",
                              loaded.bundle.compiled_mujoco_xml_bytes.data(),
                              static_cast<int>(loaded.bundle.compiled_mujoco_xml_bytes.size())),
              0);
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> raw_m(
            mj_loadXML("ref.xml", &vfs, mj_err, sizeof(mj_err)), mj_deleteModel);
    mj_deleteVFS(&vfs);
    ASSERT_NE(raw_m, nullptr) << mj_err;

    const int sh_jid = mj_name2id(raw_m.get(), mjOBJ_JOINT, "arm_bot_shoulder_joint");
    ASSERT_GE(sh_jid, 0);
    const int sh_qadr = raw_m->jnt_qposadr[sh_jid];
    const int sh_dadr = raw_m->jnt_dofadr[sh_jid];
    EXPECT_NEAR(pv.qpos0[static_cast<std::size_t>(sh_qadr)], 0.125, tol);
    EXPECT_NEAR(pv.initial_qpos[static_cast<std::size_t>(sh_qadr)], 0.425, tol);
    EXPECT_NEAR(pv.initial_qvel[static_cast<std::size_t>(sh_dadr)], -0.15, tol);

    // Verify floating-base world-to-local angular velocity conversion explicitly!
    const int fb_jid = mj_name2id(raw_m.get(), mjOBJ_JOINT, "payload_box_free_joint");
    ASSERT_GE(fb_jid, 0);
    const int fb_qadr = raw_m->jnt_qposadr[fb_jid];
    const int fb_dadr = raw_m->jnt_dofadr[fb_jid];
    const Eigen::Quaterniond fb_q(
            pv.initial_qpos[static_cast<std::size_t>(fb_qadr + 3)],
            pv.initial_qpos[static_cast<std::size_t>(fb_qadr + 4)],
            pv.initial_qpos[static_cast<std::size_t>(fb_qadr + 5)],
            pv.initial_qpos[static_cast<std::size_t>(fb_qadr + 6)]);
    const Eigen::Vector3d expected_w_body = fb_q.normalized().conjugate() * Eigen::Vector3d(0.3, -0.2, 0.6);
    EXPECT_NEAR(pv.initial_qvel[static_cast<std::size_t>(fb_dadr + 3)], expected_w_body.x(), tol);
    EXPECT_NEAR(pv.initial_qvel[static_cast<std::size_t>(fb_dadr + 4)], expected_w_body.y(), tol);
    EXPECT_NEAR(pv.initial_qvel[static_cast<std::size_t>(fb_dadr + 5)], expected_w_body.z(), tol);

    // Compare against raw MuJoCo mj_resetDataKeyframe + mj_forward()
    std::unique_ptr<mjData, decltype(&mj_deleteData)> raw_d(mj_makeData(raw_m.get()), mj_deleteData);
    ASSERT_NE(raw_d, nullptr);
    const int key_id = mj_name2id(raw_m.get(), mjOBJ_KEY, "initial_state");
    ASSERT_GE(key_id, 0);
    mj_resetDataKeyframe(raw_m.get(), raw_d.get(), key_id);
    mj_forward(raw_m.get(), raw_d.get());

    EXPECT_EQ(pv.contact_count, static_cast<std::uint64_t>(raw_d->ncon));
    for (const PhysicsBundleVerifiedLinkPose& lp : pv.link_world_poses) {
        const int bid = mj_name2id(raw_m.get(), mjOBJ_BODY, lp.runtime_body_name.c_str());
        ASSERT_GT(bid, 0);
        for (int k = 0; k < 3; ++k) {
            EXPECT_NEAR(lp.position_m[static_cast<std::size_t>(k)], raw_d->xpos[3 * bid + k], tol);
        }
        for (int k = 0; k < 4; ++k) {
            EXPECT_NEAR(lp.quaternion_wxyz[static_cast<std::size_t>(k)], raw_d->xquat[4 * bid + k], tol);
        }
    }

    // Compare t=0 link world poses against live MuJoCoPhysicsWorld::Build!
    Ref<PhysicsWorld> live_world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu, live_settings);
    ASSERT_TRUE(live_world.IsValid());
    ASSERT_TRUE(live_world->Build(live_snapshot)) << live_world->GetLastError();
    const PhysicsSceneState& live_state = live_world->GetSceneState();
    for (const PhysicsBundleVerifiedLinkPose& lp : pv.link_world_poses) {
        bool matched = false;
        for (const PhysicsRobotState& r : live_state.robots) {
            if (r.name != lp.robot_name) continue;
            for (const PhysicsLinkState& l : r.links) {
                if (l.link_name != lp.link_name) continue;
                matched = true;
                EXPECT_NEAR(lp.position_m[0], static_cast<double>(l.global_transform.translation().x()), tol);
                EXPECT_NEAR(lp.position_m[1], static_cast<double>(l.global_transform.translation().y()), tol);
                EXPECT_NEAR(lp.position_m[2], static_cast<double>(l.global_transform.translation().z()), tol);
            }
        }
        EXPECT_TRUE(matched) << lp.robot_name << "::" << lp.link_name;
    }
#endif
}

TEST(TestSceneBundleReader, zero_dof_fixed_base_bundle_loads_cleanly) {
    if (!ReadOnlySceneExtractor::IsMuJoCoArtifactSupported()) {
        GTEST_SKIP() << "MuJoCo backend disabled in this build.";
    }
    TempProject project("zero_dof");
    ProjectSettings::Scope scope(&project.settings);

    auto* root = Object::New<Node3D>();
    root->SetName("StaticRoot");
    root->SetStableId("static_root");
    auto* robot = Object::New<Robot3D>();
    robot->SetName("fixed_pedestal");
    robot->SetStableId("fixed_pedestal");
    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(10.0));
    base->SetInertiaDiagonal(Vector3(0.1, 0.1, 0.1));
    auto* col = Object::New<CollisionShape3D>();
    col->SetName("pedestal_box");
    col->SetStableId("pedestal_box");
    col->SetShape(MakeBox(0.3, 0.3, 0.5));
    base->AddChild(col);
    robot->AddChild(base);
    root->AddChild(robot);

    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = false;
    exp_opts.include_compiled_mujoco_artifact = true;
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://fixed_pedestal.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const std::filesystem::path bundle_dir = project.dir / "bundle_0dof";
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, bundle_dir.string(), &err)) << err;

    SceneBundleLoadOptions load_opts;
    load_opts.allow_f32_preview = false;
    const SceneBundleLoadResult loaded = SceneBundleReader::LoadVerified(bundle_dir.string(), load_opts);
    ASSERT_TRUE(loaded.ok) << loaded.error;
    ASSERT_TRUE(loaded.bundle.physics_verification.has_value());
    EXPECT_EQ(loaded.bundle.physics_verification->nq, 0u);
    EXPECT_EQ(loaded.bundle.physics_verification->nv, 0u);
    EXPECT_EQ(loaded.bundle.physics_verification->nu, 0u);
    EXPECT_EQ(loaded.bundle.physics_verification->link_world_poses.size(), 1u);
}

TEST(TestSceneBundleReader, precision_gate_and_missing_compiled_artifact_fail_closed) {
    TempProject project("precision_and_no_xml");
    ProjectSettings::Scope scope(&project.settings);

    Node3D* root = CreateRichVerificationScene();
    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = false;
    exp_opts.include_compiled_mujoco_artifact = false;
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://no_xml.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const std::filesystem::path bundle_dir = project.dir / "bundle_no_xml";
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, bundle_dir.string(), &err)) << err;

    // 1. Missing compiled XML fails closed under default D1=A policy.
    {
        SceneBundleLoadOptions load_opts;
        load_opts.allow_f32_preview = true;
        const SceneBundleLoadResult res = SceneBundleReader::LoadVerified(bundle_dir.string(), load_opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::MissingCompiledPhysicsArtifact);
    }

    // 2. Explicit descriptor-only load succeeds when compiled artifact is not required.
    {
        SceneBundleLoadOptions load_opts;
        load_opts.allow_f32_preview = true;
        load_opts.require_compiled_physics_artifact = false;
        load_opts.verify_physics_model_and_initial_state = false;
        const SceneBundleLoadResult res = SceneBundleReader::LoadVerified(bundle_dir.string(), load_opts);
        ASSERT_TRUE(res.ok) << res.error;
        EXPECT_FALSE(res.bundle.HasCompiledPhysicsArtifact());
    }

    // 3. Explicit f32 preview bundle fails closed by default (allow_f32_preview=false), succeeds with opt-in.
    {
        const std::filesystem::path f32_bundle = project.dir / "bundle_f32_preview";
        std::filesystem::copy(bundle_dir, f32_bundle, std::filesystem::copy_options::recursive);
        Json manifest = Json::parse(ReadWholeFile(f32_bundle / "manifest.json"));
        Json desc = Json::parse(ReadWholeFile(f32_bundle / "scene_descriptor.v1.json"));
        manifest["build_real_precision"] = "f32";
        manifest["allow_f32_preview"] = true;
        desc["provenance"]["build_real_precision"] = "f32";
        desc["provenance"]["allow_f32_preview"] = true;
        WriteWholeFile(f32_bundle / "manifest.json", manifest.dump(2) + "\n");
        WriteWholeFile(f32_bundle / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(f32_bundle);

        SceneBundleLoadOptions strict_opts;
        strict_opts.allow_f32_preview = false;
        strict_opts.require_compiled_physics_artifact = false;
        strict_opts.verify_physics_model_and_initial_state = false;
        const SceneBundleLoadResult rejected = SceneBundleReader::LoadVerified(f32_bundle.string(), strict_opts);
        EXPECT_FALSE(rejected.ok);
        EXPECT_EQ(rejected.error_code, SceneBundleLoadErrorCode::PrecisionMismatch);

        strict_opts.allow_f32_preview = true;
        const SceneBundleLoadResult accepted = SceneBundleReader::LoadVerified(f32_bundle.string(), strict_opts);
        ASSERT_TRUE(accepted.ok) << accepted.error;
        EXPECT_TRUE(accepted.bundle.preview_f32);
    }
}

TEST(TestSceneBundleReader, tamper_inventory_symlink_and_schema_attacks_fail_closed) {
    TempProject project("tamper_attacks");
    ProjectSettings::Scope scope(&project.settings);

    Node3D* root = CreateRichVerificationScene();
    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = false;
    exp_opts.include_compiled_mujoco_artifact = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://tamper.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const std::filesystem::path base_bundle = project.dir / "clean_bundle";
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, base_bundle.string(), &err)) << err;

    auto make_copy = [&](const std::string& name) {
        const std::filesystem::path dst = project.dir / name;
        std::filesystem::copy(base_bundle, dst, std::filesystem::copy_options::recursive);
        return dst;
    };

    SceneBundleLoadOptions opts;
    opts.allow_f32_preview = true;
    opts.require_compiled_physics_artifact = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();
    opts.verify_physics_model_and_initial_state = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();

    // 1. Descriptor single-byte tamper
    {
        const auto d = make_copy("tamper_desc");
        std::string txt = ReadWholeFile(d / "scene_descriptor.v1.json");
        txt.push_back(' ');
        WriteWholeFile(d / "scene_descriptor.v1.json", txt);
        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::IntegrityMismatch);
    }

    // 2. Compiled XML single-byte tamper (when present)
    if (ReadOnlySceneExtractor::IsMuJoCoArtifactSupported()) {
        const auto d = make_copy("tamper_xml");
        std::string txt = ReadWholeFile(d / "compiled_model.xml");
        ASSERT_FALSE(txt.empty());
        txt.back() = (txt.back() == '\n') ? ' ' : '\n';
        WriteWholeFile(d / "compiled_model.xml", txt);
        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::IntegrityMismatch);
    }

    // 3. Staged mesh asset tamper
    ASSERT_FALSE(extracted.staged_asset_payloads.empty());
    {
        const std::string mesh_rel = extracted.staged_asset_payloads.begin()->first;
        const auto d = make_copy("tamper_mesh");
        std::string txt = ReadWholeFile(d / mesh_rel);
        txt.push_back(' ');
        WriteWholeFile(d / mesh_rel, txt);
        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::IntegrityMismatch);
    }

    // 4. Untracked file
    {
        const auto d = make_copy("untracked_file");
        WriteWholeFile(d / "rogue.txt", "hello");
        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::IntegrityMismatch);
    }

    // 5. Untracked subdirectory
    {
        const auto d = make_copy("untracked_dir");
        std::filesystem::create_directories(d / "extra_dir");
        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::IntegrityMismatch);
    }

    // 6. Symlink inside bundle dir
#ifndef _WIN32
    {
        const auto d = make_copy("symlink_entry");
        std::filesystem::create_symlink(d / "manifest.json", d / "rogue_link");
        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::IntegrityMismatch);
    }
#endif

    // 7. Unsupported schema_version
    {
        const auto d = make_copy("bad_schema");
        Json manifest = Json::parse(ReadWholeFile(d / "manifest.json"));
        manifest["schema_version"] = 99;
        WriteWholeFile(d / "manifest.json", manifest.dump(2) + "\n");
        ReSignBundleDirectory(d);
        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::UnsupportedSchemaVersion);
    }
}

TEST(TestSceneBundleReader, forged_manifest_structural_and_keyframe_mismatches_fail_closed) {
    if (!ReadOnlySceneExtractor::IsMuJoCoArtifactSupported()) {
        GTEST_SKIP() << "MuJoCo backend disabled in this build.";
    }
    TempProject project("forged_mismatches");
    ProjectSettings::Scope scope(&project.settings);

    Node3D* root = CreateRichVerificationScene();
    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = false;
    exp_opts.include_compiled_mujoco_artifact = true;
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://forged.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const std::filesystem::path base_bundle = project.dir / "clean_bundle";
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, base_bundle.string(), &err)) << err;

    auto make_copy = [&](const std::string& name) {
        const std::filesystem::path dst = project.dir / name;
        std::filesystem::copy(base_bundle, dst, std::filesystem::copy_options::recursive);
        return dst;
    };

    SceneBundleLoadOptions opts;
    opts.allow_f32_preview = false;

    // Forgery A: Mutate <key name="initial_state"> qpos value in XML & re-sign manifest -> InitialStateMismatch!
    {
        const auto d = make_copy("forge_keyframe");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t key_pos = xml.find("name=\"initial_state\"");
        ASSERT_NE(key_pos, std::string::npos);
        const std::size_t qpos_attr = xml.find("qpos=\"", key_pos);
        ASSERT_NE(qpos_attr, std::string::npos);
        const std::size_t val_start = qpos_attr + 6;
        const std::size_t space_pos = xml.find(' ', val_start);
        ASSERT_NE(space_pos, std::string::npos);
        xml.replace(val_start, space_pos - val_start, "1.234567");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::InitialStateMismatch) << res.error;
    }

    // Forgery B: Mutate joint ref (qpos0) in XML & re-sign -> ModelDescriptorMismatch!
    {
        const auto d = make_copy("forge_qpos0");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t j_pos = xml.find("name=\"arm_bot_shoulder_joint\"");
        ASSERT_NE(j_pos, std::string::npos);
        const std::size_t ref_pos = xml.find("ref=\"", j_pos);
        ASSERT_NE(ref_pos, std::string::npos);
        const std::size_t ref_end = xml.find('"', ref_pos + 5);
        ASSERT_NE(ref_end, std::string::npos);
        xml.replace(ref_pos + 5, ref_end - (ref_pos + 5), "0.333");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // Forgery C: Mutate timestep in XML & re-sign -> ModelDescriptorMismatch!
    {
        const auto d = make_copy("forge_timestep");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t ts_pos = xml.find("timestep=\"");
        ASSERT_NE(ts_pos, std::string::npos);
        const std::size_t ts_end = xml.find('"', ts_pos + 10);
        ASSERT_NE(ts_end, std::string::npos);
        xml.replace(ts_pos + 10, ts_end - (ts_pos + 10), "0.01");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // Forgery D: Rename an actuator in XML & re-sign -> ModelDescriptorMismatch!
    {
        const auto d = make_copy("forge_actuator");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t act_pos = xml.find("arm_bot_shoulder_joint_position");
        ASSERT_NE(act_pos, std::string::npos);
        xml.replace(act_pos, std::string("arm_bot_shoulder_joint_position").size(),
                    "arm_bot_shoulder_joint_tampered");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // Forgery E: Inject <include file="..."/> into XML & re-sign -> PhysicsModelLoadFailed (hermetic VFS)!
    {
        const auto d = make_copy("forge_include");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t wb = xml.find("<worldbody>");
        ASSERT_NE(wb, std::string::npos);
        xml.insert(wb, "<include file=\"/etc/hosts\"/>\n");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::PhysicsModelLoadFailed) << res.error;
    }

    // Forgery F: Tamper actuator ctrlrange in XML & re-sign -> ModelDescriptorMismatch!
    {
        const auto d = make_copy("forge_ctrlrange");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t act_pos = xml.find("arm_bot_shoulder_joint_position");
        ASSERT_NE(act_pos, std::string::npos);
        const std::size_t cr_pos = xml.find("ctrlrange=\"", act_pos);
        ASSERT_NE(cr_pos, std::string::npos);
        const std::size_t cr_end = xml.find('"', cr_pos + 11);
        ASSERT_NE(cr_end, std::string::npos);
        xml.replace(cr_pos + 11, cr_end - (cr_pos + 11), "-0.5 0.5");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // Forgery G: XML digest disagrees between manifest.json and scene_descriptor.v1.json -> IntegrityMismatch!
    {
        const auto d = make_copy("forge_xml_sha_split");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        xml += "\n<!-- split digest -->\n";
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d, /*sync_descriptor_xml_sha=*/false);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::IntegrityMismatch) << res.error;
    }

    // Backward compatibility: older v1 XML without <keyframe> still loads cleanly and restores
    // authoritative initial_state from scene_descriptor.v1.json.
    {
        const auto d = make_copy("compat_no_keyframe");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t kf_begin = xml.find("<keyframe>");
        const std::size_t kf_end = xml.find("</keyframe>");
        ASSERT_NE(kf_begin, std::string::npos);
        ASSERT_NE(kf_end, std::string::npos);
        xml.erase(kf_begin, (kf_end + std::string("</keyframe>").size()) - kf_begin);
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        ASSERT_TRUE(res.ok) << res.error;
        ASSERT_TRUE(res.bundle.physics_verification.has_value());
        EXPECT_FALSE(res.bundle.physics_verification->has_initial_state_keyframe);
        EXPECT_EQ(res.bundle.physics_verification->nq, 10u);
    }
}

TEST(TestSceneBundleReader, mujoco_disabled_fails_closed_through_scene_bundle_reader) {
    if (ReadOnlySceneExtractor::IsMuJoCoArtifactSupported()) {
        GTEST_SKIP() << "MuJoCo backend is enabled in this build.";
    }
    TempProject project("mujoco_off_e2e");
    ProjectSettings::Scope scope(&project.settings);

    auto* root = Object::New<Node3D>();
    root->SetName("StaticRoot");
    root->SetStableId("static_root");
    auto* robot = Object::New<Robot3D>();
    robot->SetName("fixed_pedestal");
    robot->SetStableId("fixed_pedestal");
    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(10.0));
    base->SetInertiaDiagonal(Vector3(0.1, 0.1, 0.1));
    robot->AddChild(base);
    root->AddChild(robot);

    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = false;
    exp_opts.include_compiled_mujoco_artifact = false;
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://fixed_pedestal.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const std::filesystem::path bundle_dir = project.dir / "bundle_with_synthetic_xml";
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, bundle_dir.string(), &err)) << err;

    // Attach a minimal compiled_model.xml + compiled_physics_artifact metadata & re-sign, simulating
    // a valid MuJoCo-ON bundle loaded on a MuJoCo-OFF build.
    const std::string minimal_xml =
            "<mujoco model=\"fixed_pedestal\"><worldbody><body name=\"fixed_pedestal_base_link\"/>"
            "</worldbody></mujoco>\n";
    WriteWholeFile(bundle_dir / "compiled_model.xml", minimal_xml);
    const std::string xml_sha = ReadOnlySceneExtractor::ComputeSha256Hex(minimal_xml);

    Json desc = Json::parse(ReadWholeFile(bundle_dir / "scene_descriptor.v1.json"));
    desc["compiled_physics_artifact"] = Json{
            {"backend", "mujoco_cpu"},
            {"content_digest", xml_sha},
            {"controls", Json::array()},
            {"dimensions", {
                    {"nbody", 2}, {"ngeom", 0}, {"nhfield", 0}, {"njoint", 0},
                    {"nq", 0}, {"nsensor", 0}, {"nu", 0}, {"nv", 0},
            }},
            {"dynamic_connect_slot_count", 0},
            {"dynamic_weld_slot_count", 0},
            {"robots", Json::array({Json{
                    {"body_names", Json::array({"fixed_pedestal_base_link"})},
                    {"control_indices", Json::array()},
                    {"joint_names", Json::array()},
                    {"name", "fixed_pedestal"},
                    {"runtime_prefix", "fixed_pedestal_"},
            }})},
            {"schema_version", 3},
            {"xml_relpath", "compiled_model.xml"},
            {"xml_sha256", xml_sha},
    };
    WriteWholeFile(bundle_dir / "scene_descriptor.v1.json", desc.dump(2) + "\n");

    Json manifest = Json::parse(ReadWholeFile(bundle_dir / "manifest.json"));
    manifest["compiled_mujoco_xml_relpath"] = "compiled_model.xml";
    manifest["compiled_mujoco_xml_sha256"] = xml_sha;
    manifest["files"].push_back(Json{
            {"bytes", static_cast<std::uint64_t>(minimal_xml.size())},
            {"relpath", "compiled_model.xml"},
            {"sha256", xml_sha},
    });
    WriteWholeFile(bundle_dir / "manifest.json", manifest.dump(2) + "\n");
    ReSignBundleDirectory(bundle_dir);

    SceneBundleLoadOptions load_opts;
    load_opts.allow_f32_preview = true;
    load_opts.require_compiled_physics_artifact = true;
    load_opts.verify_physics_model_and_initial_state = true;
    const SceneBundleLoadResult res = SceneBundleReader::LoadVerified(bundle_dir.string(), load_opts);
    EXPECT_FALSE(res.ok);
    EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::BackendUnavailable) << res.error;
}

TEST(TestSceneBundleReader, post_verify_disk_mutation_toctou_uses_only_in_memory_verified_bytes) {
    if (!ReadOnlySceneExtractor::IsMuJoCoArtifactSupported()) {
        GTEST_SKIP() << "MuJoCo backend disabled in this build.";
    }
    TempProject project("toctou_in_memory");
    ProjectSettings::Scope scope(&project.settings);

    Node3D* root = CreateRichVerificationScene();
    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = false;
    exp_opts.include_compiled_mujoco_artifact = true;
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://toctou.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const std::filesystem::path bundle_dir = project.dir / "bundle_toctou";
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, bundle_dir.string(), &err)) << err;

    SceneBundleLoadOptions opts;
    opts.allow_f32_preview = false;

    const SceneBundleLoadResult baseline = SceneBundleReader::LoadVerified(bundle_dir.string(), opts);
    ASSERT_TRUE(baseline.ok) << baseline.error;
    ASSERT_TRUE(baseline.bundle.physics_verification.has_value());

    struct HookResetGuard {
        ~HookResetGuard() { SceneBundleReader::SetPostVerifyHookForTesting({}); }
    } hook_guard;

    bool hook_invoked = false;
    SceneBundleReader::SetPostVerifyHookForTesting([&](const std::string& dir) {
        hook_invoked = true;
        // Corrupt descriptor on disk, delete compiled_model.xml completely, and corrupt manifest!
        WriteWholeFile(std::filesystem::path(dir) / "scene_descriptor.v1.json", "{ CORRUPT_AFTER_VERIFY");
        std::filesystem::remove(std::filesystem::path(dir) / "compiled_model.xml");
        WriteWholeFile(std::filesystem::path(dir) / "manifest.json", "NOT_JSON");
    });

    const SceneBundleLoadResult loaded_under_toctou = SceneBundleReader::LoadVerified(bundle_dir.string(), opts);
    EXPECT_TRUE(hook_invoked);
    ASSERT_TRUE(loaded_under_toctou.ok) << loaded_under_toctou.error;
    ASSERT_TRUE(loaded_under_toctou.bundle.physics_verification.has_value());

    // Exact bit-for-bit parity against untampered baseline load proves zero post-verify disk re-read!
    EXPECT_EQ(loaded_under_toctou.bundle.descriptor_sha256, baseline.bundle.descriptor_sha256);
    EXPECT_EQ(loaded_under_toctou.bundle.compiled_mujoco_xml_sha256, baseline.bundle.compiled_mujoco_xml_sha256);
    EXPECT_EQ(loaded_under_toctou.bundle.physics_verification->qpos0,
              baseline.bundle.physics_verification->qpos0);
    EXPECT_EQ(loaded_under_toctou.bundle.physics_verification->initial_qpos,
              baseline.bundle.physics_verification->initial_qpos);
    EXPECT_EQ(loaded_under_toctou.bundle.physics_verification->initial_qvel,
              baseline.bundle.physics_verification->initial_qvel);
    EXPECT_EQ(loaded_under_toctou.bundle.physics_verification->initial_ctrl,
              baseline.bundle.physics_verification->initial_ctrl);
    EXPECT_EQ(loaded_under_toctou.bundle.physics_verification->contact_count,
              baseline.bundle.physics_verification->contact_count);
    ASSERT_EQ(loaded_under_toctou.bundle.physics_verification->link_world_poses.size(),
              baseline.bundle.physics_verification->link_world_poses.size());
    for (std::size_t i = 0; i < baseline.bundle.physics_verification->link_world_poses.size(); ++i) {
        EXPECT_EQ(loaded_under_toctou.bundle.physics_verification->link_world_poses[i].position_m,
                  baseline.bundle.physics_verification->link_world_poses[i].position_m);
        EXPECT_EQ(loaded_under_toctou.bundle.physics_verification->link_world_poses[i].quaternion_wxyz,
                  baseline.bundle.physics_verification->link_world_poses[i].quaternion_wxyz);
    }
}

TEST(TestSceneBundleReader, non_finite_physical_parameters_and_semantics_mismatches_fail_closed) {
    if (!ReadOnlySceneExtractor::IsMuJoCoArtifactSupported()) {
        GTEST_SKIP() << "MuJoCo backend disabled in this build.";
    }
    TempProject project("p1_p2_hardening");
    ProjectSettings::Scope scope(&project.settings);

    Node3D* root = CreateRichVerificationScene();
    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = false;
    exp_opts.include_compiled_mujoco_artifact = true;
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://hardening.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const std::filesystem::path base_bundle = project.dir / "clean_bundle";
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, base_bundle.string(), &err)) << err;

    auto make_copy = [&](const std::string& name) {
        const std::filesystem::path dst = project.dir / name;
        std::filesystem::copy(base_bundle, dst, std::filesystem::copy_options::recursive);
        return dst;
    };

    SceneBundleLoadOptions opts;
    opts.allow_f32_preview = false;

    // --- P1-1: Non-finite physical parameters in compiled_model.xml must fail closed ---

    // 1a. NaN gravity Z (re-signed) -> ModelDescriptorMismatch
    {
        const auto d = make_copy("nan_gravity_z");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t g_pos = xml.find("gravity=\"");
        ASSERT_NE(g_pos, std::string::npos);
        const std::size_t g_end = xml.find('"', g_pos + 9);
        ASSERT_NE(g_end, std::string::npos);
        xml.replace(g_pos + 9, g_end - (g_pos + 9), "0 0 NaN");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // 1b. NaN timestep (re-signed) -> rejected
    {
        const auto d = make_copy("nan_timestep");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t ts_pos = xml.find("timestep=\"");
        ASSERT_NE(ts_pos, std::string::npos);
        const std::size_t ts_end = xml.find('"', ts_pos + 10);
        ASSERT_NE(ts_end, std::string::npos);
        xml.replace(ts_pos + 10, ts_end - (ts_pos + 10), "NaN");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
    }

    // 1c. NaN joint damping (re-signed) -> rejected
    {
        const auto d = make_copy("nan_joint_damping");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t j_pos = xml.find("name=\"arm_bot_shoulder_joint\"");
        ASSERT_NE(j_pos, std::string::npos);
        const std::size_t damp_pos = xml.find("damping=\"", j_pos);
        ASSERT_NE(damp_pos, std::string::npos);
        const std::size_t damp_end = xml.find('"', damp_pos + 9);
        ASSERT_NE(damp_end, std::string::npos);
        xml.replace(damp_pos + 9, damp_end - (damp_pos + 9), "NaN");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
    }

    // 1d. NaN body mass (unmapped model numeric array finiteness audit) -> rejected
    {
        const auto d = make_copy("nan_body_mass");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t b_pos = xml.find("name=\"arm_bot_upper_link\"");
        ASSERT_NE(b_pos, std::string::npos);
        const std::size_t m_pos = xml.find("mass=\"", b_pos);
        ASSERT_NE(m_pos, std::string::npos);
        const std::size_t m_end = xml.find('"', m_pos + 6);
        ASSERT_NE(m_end, std::string::npos);
        xml.replace(m_pos + 6, m_end - (m_pos + 6), "NaN");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
    }

    // 1e. Finite model parameters, but extreme finite initial_velocity causes mj_forward() to overflow
    //     qacc / qfrc_bias / sensordata to non-finite -> InitialStateMismatch!
    {
        const auto d = make_copy("forward_overflow_nonfinite_qacc");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["initial_state"]["joints"][0]["initial_velocity"] = 1.0e200;
        desc["robots"][0]["joints"][0]["state_separation"]["initial_velocity"] = 1.0e200;
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        // Drop keyframe so the test passes descriptor/keyframe checks and exercises post-mj_forward() guard directly.
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t kf_begin = xml.find("<keyframe>");
        const std::size_t kf_end = xml.find("</keyframe>");
        ASSERT_NE(kf_begin, std::string::npos);
        ASSERT_NE(kf_end, std::string::npos);
        xml.erase(kf_begin, (kf_end + std::string("</keyframe>").size()) - kf_begin);
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::InitialStateMismatch) << res.error;
    }

    // --- P1-2: Actuator & joint physical semantics mismatches must fail closed ---

    // 2a. Actuator mode position -> velocity in descriptor (re-signed) -> ValidationError
    {
        const auto d = make_copy("mismatch_actuator_mode_desc");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        ASSERT_EQ(desc["initial_state"]["actuators"][0]["mode"], "position");
        desc["initial_state"]["actuators"][0]["mode"] = "velocity";
        desc["compiled_physics_artifact"]["controls"][0]["mode"] = "velocity";
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }

    // 2b. Actuator mode position -> velocity in XML (<position> replaced by <velocity> with same name)
    //     -> ModelDescriptorMismatch
    {
        const auto d = make_copy("mismatch_actuator_mode_xml");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t act_pos = xml.find("name=\"arm_bot_shoulder_joint_position\"");
        ASSERT_NE(act_pos, std::string::npos);
        const std::size_t tag_start = xml.rfind('<', act_pos);
        const std::size_t tag_end = xml.find("/>", act_pos);
        ASSERT_NE(tag_start, std::string::npos);
        ASSERT_NE(tag_end, std::string::npos);
        xml.replace(tag_start, (tag_end + 2) - tag_start,
                    "<velocity name=\"arm_bot_shoulder_joint_position\" joint=\"arm_bot_shoulder_joint\" "
                    "ctrlrange=\"-1.5 1.5\" forcerange=\"-35 35\" kv=\"8\"/>");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // 2c. Joint drive_mode position -> velocity in descriptor (both single-field and full coherent rewrite)
    {
        const auto d = make_copy("mismatch_drive_mode_single");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["robots"][0]["joints"][0]["actuator"]["drive_mode"] = "velocity";
        desc["initial_state"]["joints"][0]["drive_mode"] = "velocity";
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }
    {
        const auto d = make_copy("mismatch_drive_mode_coherent_vs_xml");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["robots"][0]["joints"][0]["actuator"]["drive_mode"] = "velocity";
        desc["initial_state"]["joints"][0]["drive_mode"] = "velocity";
        desc["initial_state"]["actuators"][0]["actuator_name"] = "arm_bot_shoulder_joint_velocity";
        desc["initial_state"]["actuators"][0]["mode"] = "velocity";
        desc["compiled_physics_artifact"]["controls"][0]["name"] = "arm_bot_shoulder_joint_velocity";
        desc["compiled_physics_artifact"]["controls"][0]["mode"] = "velocity";
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // 2d. Joint rotation axis Y -> X (both XML-side and descriptor-side) -> ModelDescriptorMismatch
    {
        const auto d = make_copy("mismatch_axis_xml");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t j_pos = xml.find("name=\"arm_bot_shoulder_joint\"");
        ASSERT_NE(j_pos, std::string::npos);
        const std::size_t ax_pos = xml.find("axis=\"", j_pos);
        ASSERT_NE(ax_pos, std::string::npos);
        const std::size_t ax_end = xml.find('"', ax_pos + 6);
        ASSERT_NE(ax_end, std::string::npos);
        xml.replace(ax_pos + 6, ax_end - (ax_pos + 6), "1 0 0");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }
    {
        const auto d = make_copy("mismatch_axis_desc");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["robots"][0]["joints"][0]["axis"] = {1.0, 0.0, 0.0};
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // 2e. Position actuator gain 120 -> 240 (both XML-side and descriptor-side) -> ModelDescriptorMismatch
    {
        const auto d = make_copy("mismatch_gain_xml");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t act_pos = xml.find("name=\"arm_bot_shoulder_joint_position\"");
        ASSERT_NE(act_pos, std::string::npos);
        const std::size_t tag_end = xml.find("/>", act_pos);
        ASSERT_NE(tag_end, std::string::npos);
        std::string act_tag = xml.substr(act_pos, tag_end - act_pos);
        const std::size_t kp_pos = act_tag.find("kp=\"");
        const std::size_t gp_pos = act_tag.find("gainprm=\"");
        if (kp_pos != std::string::npos) {
            const std::size_t kp_end = act_tag.find('"', kp_pos + 4);
            ASSERT_NE(kp_end, std::string::npos);
            act_tag.replace(kp_pos + 4, kp_end - (kp_pos + 4), "240");
        } else {
            ASSERT_NE(gp_pos, std::string::npos) << act_tag;
            const std::size_t gp_end = act_tag.find('"', gp_pos + 9);
            ASSERT_NE(gp_end, std::string::npos);
            act_tag.replace(gp_pos + 9, gp_end - (gp_pos + 9), "240");
            const std::size_t bp_pos = act_tag.find("biasprm=\"");
            ASSERT_NE(bp_pos, std::string::npos) << act_tag;
            const std::size_t bp_end = act_tag.find('"', bp_pos + 9);
            ASSERT_NE(bp_end, std::string::npos);
            act_tag.replace(bp_pos + 9, bp_end - (bp_pos + 9), "0 -240 -8");
        }
        xml.replace(act_pos, tag_end - act_pos, act_tag);
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }
    {
        const auto d = make_copy("mismatch_gain_desc");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["robots"][0]["joints"][0]["actuator"]["stiffness"] = 240.0;
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // 2f. Velocity actuator damping gain 4 -> 9 (descriptor-side) -> ModelDescriptorMismatch
    {
        const auto d = make_copy("mismatch_vel_gain_desc");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["robots"][0]["joints"][1]["actuator"]["damping"] = 9.0;
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // 2g. Actuator target joint swapped in XML -> ModelDescriptorMismatch
    {
        const auto d = make_copy("mismatch_actuator_target_joint");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t act_pos = xml.find("name=\"arm_bot_shoulder_joint_position\"");
        ASSERT_NE(act_pos, std::string::npos);
        const std::size_t j_attr = xml.find("joint=\"arm_bot_shoulder_joint\"", act_pos);
        ASSERT_NE(j_attr, std::string::npos);
        xml.replace(j_attr, std::string("joint=\"arm_bot_shoulder_joint\"").size(),
                    "joint=\"arm_bot_wrist_roll\"");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // --- P2-1: Stable identity linkage mismatch in re-signed bundle fails closed ---
    {
        const auto d = make_copy("mismatch_joint_stable_id");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["initial_state"]["joints"][0]["stable_id"] =
                desc["initial_state"]["joints"][0]["stable_id"].get<std::uint64_t>() + 42u;
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }
    // Swapping two valid joint stable_ids between joints[0] and joints[1] must also fail closed!
    {
        const auto d = make_copy("swap_joint_stable_ids");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        ASSERT_GE(desc["initial_state"]["joints"].size(), 2u);
        const auto id0 = desc["initial_state"]["joints"][0]["stable_id"];
        const auto id1 = desc["initial_state"]["joints"][1]["stable_id"];
        desc["initial_state"]["joints"][0]["stable_id"] = id1;
        desc["initial_state"]["joints"][1]["stable_id"] = id0;
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }
}

TEST(TestSceneBundleReader, affine_motor_and_rotated_frame_joint_axis_semantics) {
    if (!ReadOnlySceneExtractor::IsMuJoCoArtifactSupported()) {
        GTEST_SKIP() << "MuJoCo backend disabled in this build.";
    }
    TempProject project("affine_motor_rotated");
    ProjectSettings::Scope scope(&project.settings);

    auto* root = Object::New<Node3D>();
    root->SetName("AffineWorkcell");
    root->SetStableId("affine_workcell");

    auto* robot = Object::New<Robot3D>();
    robot->SetName("hybrid_bot");
    robot->SetStableId("hybrid_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(6.0));
    base->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
    robot->AddChild(base);

    // Rotated child link + rotated joint with non-trivial local axis -> verifies exact R_child^T * R_joint * axis
    // transform parity with MuJoCoSceneCompiler, plus Position + Affine dual actuator compatibility.
    auto* link1 = Object::New<Link3D>();
    link1->SetName("tilted_link");
    link1->SetStableId("tilted_link");
    link1->SetPosition(Vector3(0.1, -0.05, 0.3));
    link1->SetQuaternion(Quaternion(AngleAxis(static_cast<RealType>(0.65), Vector3(0.0, 0.0, 1.0)) *
                                    AngleAxis(static_cast<RealType>(0.35), Vector3(1.0, 0.0, 0.0))));
    link1->SetHasInertial(true);
    link1->SetMass(static_cast<RealType>(1.8));
    link1->SetInertiaDiagonal(Vector3(0.015, 0.015, 0.01));
    base->AddChild(link1);

    auto* j1 = Object::New<Joint3D>();
    j1->SetName("tilted_hinge");
    j1->SetStableId("tilted_hinge");
    j1->SetParentLink("base_link");
    j1->SetChildLink("tilted_link");
    j1->SetJointType(JointType::Revolute);
    j1->SetPosition(Vector3(0.02, -0.03, 0.04));
    j1->SetQuaternion(Quaternion(AngleAxis(static_cast<RealType>(-0.4), Vector3(0.0, 1.0, 0.0))));
    j1->SetAxis(Vector3(0.0, 0.6, 0.8)); // intentionally tilted local axis
    j1->SetLowerLimit(static_cast<RealType>(-1.2));
    j1->SetUpperLimit(static_cast<RealType>(1.2));
    j1->SetDriveMode(JointDriveMode::Position);
    j1->SetDriveStiffness(static_cast<RealType>(80.0));
    j1->SetDriveDamping(static_cast<RealType>(5.0));
    j1->SetEffortLimit(static_cast<RealType>(40.0));
    j1->SetAffineActuatorEnabled(true);
    j1->SetAffineActuatorControlGain(static_cast<RealType>(18.0));
    j1->SetAffineActuatorForceOffset(static_cast<RealType>(0.25));
    j1->SetAffineActuatorPositionGain(static_cast<RealType>(-18.0));
    j1->SetAffineActuatorVelocityGain(static_cast<RealType>(-0.75));
    j1->SetAffineActuatorInheritRange(static_cast<RealType>(0.8));
    link1->AddChild(j1);

    // Motor (effort) actuator with non-default gear
    auto* link2 = Object::New<Link3D>();
    link2->SetName("motor_link");
    link2->SetStableId("motor_link");
    link2->SetPosition(Vector3(0.0, 0.0, 0.25));
    link2->SetHasInertial(true);
    link2->SetMass(static_cast<RealType>(1.0));
    link2->SetInertiaDiagonal(Vector3(0.008, 0.008, 0.006));
    link1->AddChild(link2);

    auto* j2 = Object::New<Joint3D>();
    j2->SetName("motor_joint");
    j2->SetStableId("motor_joint");
    j2->SetParentLink("tilted_link");
    j2->SetChildLink("motor_link");
    j2->SetJointType(JointType::Continuous);
    j2->SetAxis(Vector3(0.0, 0.0, 1.0));
    j2->SetDriveMode(JointDriveMode::Motor);
    j2->SetEffortLimit(static_cast<RealType>(25.0));
    j2->SetGear({static_cast<RealType>(2.5), 0.0, 0.0, 0.0, 0.0, 0.0});
    link2->AddChild(j2);

    // Passive joint with auxiliary affine-only actuator
    auto* link3 = Object::New<Link3D>();
    link3->SetName("affine_only_link");
    link3->SetStableId("affine_only_link");
    link3->SetPosition(Vector3(0.0, 0.0, 0.15));
    link3->SetHasInertial(true);
    link3->SetMass(static_cast<RealType>(0.5));
    link3->SetInertiaDiagonal(Vector3(0.003, 0.003, 0.003));
    link2->AddChild(link3);

    auto* j3 = Object::New<Joint3D>();
    j3->SetName("affine_only_joint");
    j3->SetStableId("affine_only_joint");
    j3->SetParentLink("motor_link");
    j3->SetChildLink("affine_only_link");
    j3->SetJointType(JointType::Prismatic);
    j3->SetAxis(Vector3(1.0, 0.0, 0.0));
    j3->SetLowerLimit(static_cast<RealType>(-0.1));
    j3->SetUpperLimit(static_cast<RealType>(0.1));
    j3->SetDriveMode(JointDriveMode::Passive);
    j3->SetAffineActuatorEnabled(true);
    j3->SetAffineActuatorControlGain(static_cast<RealType>(12.0));
    j3->SetAffineActuatorForceOffset(static_cast<RealType>(0.5));
    j3->SetAffineActuatorPositionGain(static_cast<RealType>(-12.0));
    j3->SetAffineActuatorVelocityGain(static_cast<RealType>(-1.5));
    link3->AddChild(j3);

    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = false;
    exp_opts.include_compiled_mujoco_artifact = true;
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://affine_motor.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const std::filesystem::path base_bundle = project.dir / "affine_bundle";
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, base_bundle.string(), &err)) << err;

    SceneBundleLoadOptions opts;
    opts.allow_f32_preview = false;

    // Positive: rotated frames, Position+Affine, Motor(gear=2.5), and Passive+Affine all pass cleanly!
    const auto loaded = SceneBundleReader::LoadVerified(base_bundle.string(), opts);
    ASSERT_TRUE(loaded.ok) << loaded.error;
    ASSERT_TRUE(loaded.bundle.physics_verification.has_value());
    EXPECT_EQ(loaded.bundle.physics_verification->nu, 4u);

    auto make_copy = [&](const std::string& name) {
        const std::filesystem::path dst = project.dir / name;
        std::filesystem::copy(base_bundle, dst, std::filesystem::copy_options::recursive);
        return dst;
    };

    // Negative 1: Tamper affine control gain in descriptor -> ModelDescriptorMismatch
    {
        const auto d = make_copy("tamper_affine_gain");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["robots"][0]["joints"][0]["actuator"]["affine_control_gain"] = 36.0;
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // Negative 2: Tamper motor gear in descriptor -> ModelDescriptorMismatch
    {
        const auto d = make_copy("tamper_motor_gear");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["robots"][0]["joints"][1]["actuator"]["gear"][0] = 5.0;
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // Negative 3: Disable affine_enabled in descriptor while _affine channel remains -> ValidationError
    {
        const auto d = make_copy("tamper_disable_affine");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["robots"][0]["joints"][2]["actuator"]["affine_enabled"] = false;
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }

    // Negative 4: Replace <motor> with <velocity> in XML keeping actuator name -> ModelDescriptorMismatch
    {
        const auto d = make_copy("tamper_motor_to_velocity_xml");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t act_pos = xml.find("name=\"hybrid_bot_motor_joint_motor\"");
        ASSERT_NE(act_pos, std::string::npos);
        const std::size_t tag_start = xml.rfind('<', act_pos);
        const std::size_t tag_end = xml.find("/>", act_pos);
        ASSERT_NE(tag_start, std::string::npos);
        ASSERT_NE(tag_end, std::string::npos);
        xml.replace(tag_start, (tag_end + 2) - tag_start,
                    "<velocity name=\"hybrid_bot_motor_joint_motor\" joint=\"hybrid_bot_motor_joint\" "
                    "gear=\"2.5 0 0 0 0 0\" ctrlrange=\"-25 25\" forcerange=\"-25 25\" kv=\"1\"/>");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }
}

TEST(TestSceneBundleReader, topology_body_joint_binding_virtual_root_fixed_links_and_options) {
    if (!ReadOnlySceneExtractor::IsMuJoCoArtifactSupported()) {
        GTEST_SKIP() << "MuJoCo backend disabled in this build.";
    }
    TempProject project("topology_and_options");
    ProjectSettings::Scope scope(&project.settings);

    SceneBundleLoadOptions opts;
    opts.allow_f32_preview = false;

    // Part A: Rich positive scene exercising VirtualRoot, floating base, fixed child links,
    // fixed sibling links, fixed-from-VirtualRoot base, multi-joint body, and non-default RK4/CG/Elliptic options.
    auto build_topology_scene = []() {
        auto* root = Object::New<Node3D>();
        root->SetName("TopologyWorkcell");
        root->SetStableId("topology_workcell");

        auto* ps = Object::New<PhysicsSettings>();
        ps->SetName("PhysicsSettings");
        ps->SetStableId("topology_physics_settings");
        ps->SetFixedTimeStep(static_cast<RealType>(0.002));
        ps->SetGravity(Vector3(0.0, 0.0, -9.81));
        ps->SetIntegrator(PhysicsIntegratorType::RungeKutta4);
        ps->SetSolver(PhysicsSolverType::ConjugateGradient);
        ps->SetCone(PhysicsFrictionConeType::Elliptic);
        ps->SetIterations(60);
        root->AddChild(ps);

        // 1. Floating-base robot with VirtualRoot (at non-identity pose!), fixed torso, revolute head,
        //    and two fixed sibling bumpers at symmetric Y offsets.
        auto* mobile = Object::New<Robot3D>();
        mobile->SetName("mobile_bot");
        mobile->SetStableId("mobile_bot");
        root->AddChild(mobile);

        auto* world_dummy = Object::New<Link3D>();
        world_dummy->SetName("world_dummy");
        world_dummy->SetStableId("mobile_world_dummy");
        world_dummy->SetRole(LinkRole::VirtualRoot);
        world_dummy->SetPosition(Vector3(1.0, 2.0, 3.0)); // non-identity virtual root must not shift MuJoCo world parent
        mobile->AddChild(world_dummy);

        auto* pelvis = Object::New<Link3D>();
        pelvis->SetName("pelvis");
        pelvis->SetStableId("mobile_pelvis");
        pelvis->SetPosition(Vector3(0.25, -0.15, 0.80));
        pelvis->SetHasInertial(true);
        pelvis->SetMass(static_cast<RealType>(8.0));
        pelvis->SetInertiaDiagonal(Vector3(0.08, 0.08, 0.06));
        mobile->AddChild(pelvis);

        auto* pelvis_col = Object::New<CollisionShape3D>();
        pelvis_col->SetName("pelvis_col");
        pelvis_col->SetStableId("mobile_pelvis_col");
        pelvis_col->SetShape(MakeBox(0.2, 0.2, 0.12));
        pelvis->AddChild(pelvis_col);

        auto* fb_joint = Object::New<Joint3D>();
        fb_joint->SetName("floating_base");
        fb_joint->SetStableId("mobile_floating_base");
        fb_joint->SetParentLink("world_dummy");
        fb_joint->SetChildLink("pelvis");
        fb_joint->SetJointType(JointType::Floating);
        pelvis->AddChild(fb_joint);

        auto* torso = Object::New<Link3D>();
        torso->SetName("torso_fixed");
        torso->SetStableId("mobile_torso_fixed");
        torso->SetPosition(Vector3(0.0, 0.0, 0.28));
        torso->SetQuaternion(Quaternion(AngleAxis(static_cast<RealType>(0.25), Vector3(0.0, 0.0, 1.0))));
        torso->SetHasInertial(true);
        torso->SetMass(static_cast<RealType>(3.0));
        torso->SetInertiaDiagonal(Vector3(0.03, 0.03, 0.02));
        pelvis->AddChild(torso);

        auto* torso_joint = Object::New<Joint3D>();
        torso_joint->SetName("pelvis_to_torso");
        torso_joint->SetStableId("mobile_pelvis_to_torso");
        torso_joint->SetParentLink("pelvis");
        torso_joint->SetChildLink("torso_fixed");
        torso_joint->SetJointType(JointType::Fixed);
        torso->AddChild(torso_joint);

        auto* head = Object::New<Link3D>();
        head->SetName("head_link");
        head->SetStableId("mobile_head_link");
        head->SetPosition(Vector3(0.0, 0.0, 0.18));
        head->SetHasInertial(true);
        head->SetMass(static_cast<RealType>(0.9));
        head->SetInertiaDiagonal(Vector3(0.005, 0.005, 0.005));
        torso->AddChild(head);

        auto* neck_joint = Object::New<Joint3D>();
        neck_joint->SetName("neck_yaw");
        neck_joint->SetStableId("mobile_neck_yaw");
        neck_joint->SetParentLink("torso_fixed");
        neck_joint->SetChildLink("head_link");
        neck_joint->SetJointType(JointType::Revolute);
        neck_joint->SetAxis(Vector3(0.0, 0.0, 1.0));
        neck_joint->SetLowerLimit(static_cast<RealType>(-1.0));
        neck_joint->SetUpperLimit(static_cast<RealType>(1.0));
        neck_joint->SetDriveMode(JointDriveMode::Position);
        neck_joint->SetDriveStiffness(static_cast<RealType>(40.0));
        neck_joint->SetDriveDamping(static_cast<RealType>(2.0));
        neck_joint->SetEffortLimit(static_cast<RealType>(15.0));
        head->AddChild(neck_joint);

        auto* left_bumper = Object::New<Link3D>();
        left_bumper->SetName("left_bumper");
        left_bumper->SetStableId("mobile_left_bumper");
        left_bumper->SetPosition(Vector3(0.0, 0.20, 0.0));
        left_bumper->SetHasInertial(true);
        left_bumper->SetMass(static_cast<RealType>(0.4));
        left_bumper->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        pelvis->AddChild(left_bumper);

        auto* left_bumper_j = Object::New<Joint3D>();
        left_bumper_j->SetName("left_bumper_fixed");
        left_bumper_j->SetStableId("mobile_left_bumper_fixed");
        left_bumper_j->SetParentLink("pelvis");
        left_bumper_j->SetChildLink("left_bumper");
        left_bumper_j->SetJointType(JointType::Fixed);
        left_bumper->AddChild(left_bumper_j);

        auto* right_bumper = Object::New<Link3D>();
        right_bumper->SetName("right_bumper");
        right_bumper->SetStableId("mobile_right_bumper");
        right_bumper->SetPosition(Vector3(0.0, -0.20, 0.0));
        right_bumper->SetHasInertial(true);
        right_bumper->SetMass(static_cast<RealType>(0.4));
        right_bumper->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        pelvis->AddChild(right_bumper);

        auto* right_bumper_j = Object::New<Joint3D>();
        right_bumper_j->SetName("right_bumper_fixed");
        right_bumper_j->SetStableId("mobile_right_bumper_fixed");
        right_bumper_j->SetParentLink("pelvis");
        right_bumper_j->SetChildLink("right_bumper");
        right_bumper_j->SetJointType(JointType::Fixed);
        right_bumper->AddChild(right_bumper_j);

        // 2. Fixed-base robot with VirtualRoot -> Fixed -> base_link and a 2-joint child carriage.
        auto* pedestal = Object::New<Robot3D>();
        pedestal->SetName("pedestal_bot");
        pedestal->SetStableId("pedestal_bot");
        pedestal->SetPosition(Vector3(-1.0, 0.0, 0.0));
        root->AddChild(pedestal);

        auto* vr_mount = Object::New<Link3D>();
        vr_mount->SetName("vr_mount");
        vr_mount->SetStableId("pedestal_vr_mount");
        vr_mount->SetRole(LinkRole::VirtualRoot);
        pedestal->AddChild(vr_mount);

        auto* pbase = Object::New<Link3D>();
        pbase->SetName("base_link");
        pbase->SetStableId("pedestal_base_link");
        pbase->SetPosition(Vector3(0.0, 0.0, 0.10));
        pbase->SetHasInertial(true);
        pbase->SetMass(static_cast<RealType>(5.0));
        pbase->SetInertiaDiagonal(Vector3(0.04, 0.04, 0.04));
        pedestal->AddChild(pbase);

        auto* vr_fixed = Object::New<Joint3D>();
        vr_fixed->SetName("vr_to_base");
        vr_fixed->SetStableId("pedestal_vr_to_base");
        vr_fixed->SetParentLink("vr_mount");
        vr_fixed->SetChildLink("base_link");
        vr_fixed->SetJointType(JointType::Fixed);
        pbase->AddChild(vr_fixed);

        auto* carriage = Object::New<Link3D>();
        carriage->SetName("carriage_link");
        carriage->SetStableId("pedestal_carriage_link");
        carriage->SetPosition(Vector3(0.0, 0.0, 0.25));
        carriage->SetHasInertial(true);
        carriage->SetMass(static_cast<RealType>(1.5));
        carriage->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
        pbase->AddChild(carriage);

        auto* slide_x = Object::New<Joint3D>();
        slide_x->SetName("slide_x");
        slide_x->SetStableId("pedestal_slide_x");
        slide_x->SetParentLink("base_link");
        slide_x->SetChildLink("carriage_link");
        slide_x->SetJointType(JointType::Prismatic);
        slide_x->SetAxis(Vector3(1.0, 0.0, 0.0));
        slide_x->SetLowerLimit(static_cast<RealType>(-0.3));
        slide_x->SetUpperLimit(static_cast<RealType>(0.3));
        slide_x->SetDriveMode(JointDriveMode::Position);
        slide_x->SetDriveStiffness(static_cast<RealType>(50.0));
        slide_x->SetDriveDamping(static_cast<RealType>(3.0));
        slide_x->SetEffortLimit(static_cast<RealType>(20.0));
        carriage->AddChild(slide_x);

        auto* yaw_z = Object::New<Joint3D>();
        yaw_z->SetName("yaw_z");
        yaw_z->SetStableId("pedestal_yaw_z");
        yaw_z->SetParentLink("base_link");
        yaw_z->SetChildLink("carriage_link");
        yaw_z->SetJointType(JointType::Continuous);
        yaw_z->SetAxis(Vector3(0.0, 0.0, 1.0));
        yaw_z->SetDriveMode(JointDriveMode::Velocity);
        yaw_z->SetDriveDamping(static_cast<RealType>(2.5));
        yaw_z->SetEffortLimit(static_cast<RealType>(12.0));
        carriage->AddChild(yaw_z);

        // 3. Standalone floating RigidBody3D
        auto* crate = Object::New<RigidBody3D>();
        crate->SetName("crate_box");
        crate->SetStableId("crate_box");
        crate->SetPosition(Vector3(1.2, 0.4, 0.5));
        crate->SetMass(static_cast<RealType>(1.2));
        crate->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
        auto* crate_col = Object::New<CollisionShape3D>();
        crate_col->SetName("crate_col");
        crate_col->SetStableId("crate_col");
        crate_col->SetShape(MakeBox(0.16, 0.16, 0.16));
        crate->AddChild(crate_col);
        root->AddChild(crate);

        return root;
    };

    Node3D* topo_root = build_topology_scene();
    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = false;
    exp_opts.include_compiled_mujoco_artifact = true;
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult topo_extracted =
            ReadOnlySceneExtractor::Extract(topo_root, "res://topology_scene.jscn", exp_opts);
    Object::Delete(topo_root);
    ASSERT_TRUE(topo_extracted.ok) << topo_extracted.error;

    const std::filesystem::path topo_bundle = project.dir / "topo_clean";
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(topo_extracted, topo_bundle.string(), &err)) << err;

    // Positive: VirtualRoot + floating base + fixed child + fixed siblings + multi-joint body + RK4/CG/Elliptic passes!
    {
        const auto res = SceneBundleReader::LoadVerified(topo_bundle.string(), opts);
        ASSERT_TRUE(res.ok) << res.error;
        ASSERT_TRUE(res.bundle.physics_verification.has_value());
        EXPECT_EQ(res.bundle.physics_verification->nbody, 9u); // world + 5 mobile + 2 pedestal + 1 crate
        EXPECT_EQ(res.bundle.physics_verification->njoint, 5u); // 2 free + 3 scalar
        EXPECT_EQ(res.bundle.physics_verification->nu, 3u);
    }

    auto copy_bundle = [&](const std::filesystem::path& src, const std::string& name) {
        const std::filesystem::path dst = project.dir / name;
        std::filesystem::copy(src, dst, std::filesystem::copy_options::recursive);
        return dst;
    };

    // Part B: Rich verification scene (Euler + Newton + base_link -> upper_link -> wrist_link)
    Node3D* rich_root = CreateRichVerificationScene();
    const ReadOnlySceneExportResult rich_extracted =
            ReadOnlySceneExtractor::Extract(rich_root, "res://rich_topo.jscn", exp_opts);
    Object::Delete(rich_root);
    ASSERT_TRUE(rich_extracted.ok) << rich_extracted.error;

    const std::filesystem::path rich_bundle = project.dir / "rich_clean";
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(rich_extracted, rich_bundle.string(), &err)) << err;

    // P1-1: Exact reviewer repro — swap arm_bot_base_link and arm_bot_upper_link names in XML + re-sign -> REJECTED!
    {
        const auto d = copy_bundle(rich_bundle, "swap_base_and_upper_body_names");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::string base_tok = "name=\"arm_bot_base_link\"";
        const std::string upper_tok = "name=\"arm_bot_upper_link\"";
        const std::size_t p_base = xml.find(base_tok);
        const std::size_t p_upper = xml.find(upper_tok);
        ASSERT_NE(p_base, std::string::npos);
        ASSERT_NE(p_upper, std::string::npos);
        xml.replace(p_base, base_tok.size(), "name=\"__TMP_SWAP_BODY__\"");
        const std::size_t p_upper2 = xml.find(upper_tok);
        ASSERT_NE(p_upper2, std::string::npos);
        xml.replace(p_upper2, upper_tok.size(), base_tok);
        const std::size_t p_tmp = xml.find("name=\"__TMP_SWAP_BODY__\"");
        ASSERT_NE(p_tmp, std::string::npos);
        xml.replace(p_tmp, std::string("name=\"__TMP_SWAP_BODY__\"").size(), upper_tok);
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // P1-2: Scalar joint moved onto wrong body (arm_bot_wrist_roll moved from wrist_link to upper_link)
    //       while keeping all body names, nesting, and positions identical -> REJECTED on jnt_bodyid!
    {
        const auto d = copy_bundle(rich_bundle, "scalar_joint_wrong_body");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t wj_name = xml.find("name=\"arm_bot_wrist_roll\"");
        ASSERT_NE(wj_name, std::string::npos);
        const std::size_t wj_start = xml.rfind('<', wj_name);
        const std::size_t wj_end = xml.find("/>", wj_name);
        ASSERT_NE(wj_start, std::string::npos);
        ASSERT_NE(wj_end, std::string::npos);
        const std::string wrist_joint_tag = xml.substr(wj_start, (wj_end + 2) - wj_start);
        xml.erase(wj_start, (wj_end + 2) - wj_start);

        const std::size_t sj_name = xml.find("name=\"arm_bot_shoulder_joint\"");
        ASSERT_NE(sj_name, std::string::npos);
        const std::size_t sj_end = xml.find("/>", sj_name);
        ASSERT_NE(sj_end, std::string::npos);
        xml.insert(sj_end + 2, "\n        " + wrist_joint_tag);
        // Drop keyframe so jnt_bodyid check itself rejects cleanly.
        const std::size_t kf_begin = xml.find("<keyframe>");
        const std::size_t kf_end = xml.find("</keyframe>");
        if (kf_begin != std::string::npos && kf_end != std::string::npos) {
            xml.erase(kf_begin, (kf_end + std::string("</keyframe>").size()) - kf_begin);
        }
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // P1-3: Floating-base joints swapped between mobile_bot_pelvis and crate_box_crate_box
    //       while keeping all body names, nesting, and positions identical -> REJECTED on floating jnt_bodyid!
    {
        const auto d = copy_bundle(topo_bundle, "swap_floating_joint_ownership");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::string j_mob = "name=\"mobile_bot_floating_base\"";
        const std::string j_crate = "name=\"crate_box_free_joint\"";
        const std::size_t p1 = xml.find(j_mob);
        ASSERT_NE(p1, std::string::npos);
        xml.replace(p1, j_mob.size(), "name=\"__TMP_FREE_J__\"");
        const std::size_t p2 = xml.find(j_crate);
        ASSERT_NE(p2, std::string::npos);
        xml.replace(p2, j_crate.size(), j_mob);
        const std::size_t p3 = xml.find("name=\"__TMP_FREE_J__\"");
        ASSERT_NE(p3, std::string::npos);
        xml.replace(p3, std::string("name=\"__TMP_FREE_J__\"").size(), j_crate);
        // Drop keyframe so floating-base jnt_bodyid check is directly exercised.
        const std::size_t kf_begin = xml.find("<keyframe>");
        const std::size_t kf_end = xml.find("</keyframe>");
        if (kf_begin != std::string::npos && kf_end != std::string::npos) {
            xml.erase(kf_begin, (kf_end + std::string("</keyframe>").size()) - kf_begin);
        }
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // P1-4: Fixed child body reparented from pelvis to worldbody -> REJECTED on body_parentid!
    {
        const auto d = copy_bundle(topo_bundle, "reparent_fixed_child_to_world");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t lb_name = xml.find("name=\"mobile_bot_left_bumper\"");
        ASSERT_NE(lb_name, std::string::npos);
        const std::size_t lb_start = xml.rfind("<body", lb_name);
        const std::size_t lb_end = xml.find("</body>", lb_name);
        ASSERT_NE(lb_start, std::string::npos);
        ASSERT_NE(lb_end, std::string::npos);
        const std::string bumper_block = xml.substr(lb_start, (lb_end + 7) - lb_start);
        xml.erase(lb_start, (lb_end + 7) - lb_start);
        const std::size_t wb_close = xml.find("</worldbody>");
        ASSERT_NE(wb_close, std::string::npos);
        xml.insert(wb_close, "    " + bumper_block + "\n  ");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // P1-5: Two fixed sibling links (same parent pelvis, zero joints) swapped in XML -> REJECTED on relative pose!
    {
        const auto d = copy_bundle(topo_bundle, "swap_fixed_sibling_links");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::string left_tok = "name=\"mobile_bot_left_bumper\"";
        const std::string right_tok = "name=\"mobile_bot_right_bumper\"";
        const std::size_t p1 = xml.find(left_tok);
        ASSERT_NE(p1, std::string::npos);
        xml.replace(p1, left_tok.size(), "name=\"__TMP_BUMPER__\"");
        const std::size_t p2 = xml.find(right_tok);
        ASSERT_NE(p2, std::string::npos);
        xml.replace(p2, right_tok.size(), left_tok);
        const std::size_t p3 = xml.find("name=\"__TMP_BUMPER__\"");
        ASSERT_NE(p3, std::string::npos);
        xml.replace(p3, std::string("name=\"__TMP_BUMPER__\"").size(), right_tok);
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }

    // P2-1: compiled_physics_artifact.robots inventory completeness & unique ownership
    // 1a. Delete a control_index -> ValidationError
    {
        const auto d = copy_bundle(rich_bundle, "artifact_missing_control_index");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        ASSERT_FALSE(desc["compiled_physics_artifact"]["robots"][0]["control_indices"].empty());
        desc["compiled_physics_artifact"]["robots"][0]["control_indices"].erase(0);
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }
    // 1b. Clear body_names -> ValidationError
    {
        const auto d = copy_bundle(rich_bundle, "artifact_empty_body_names");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["compiled_physics_artifact"]["robots"][0]["body_names"] = Json::array();
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }
    // 1c. Clear joint_names -> ValidationError
    {
        const auto d = copy_bundle(rich_bundle, "artifact_empty_joint_names");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        desc["compiled_physics_artifact"]["robots"][0]["joint_names"] = Json::array();
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }
    // 1d. Swap / share joint_names between two robots -> ValidationError
    {
        const auto d = copy_bundle(topo_bundle, "artifact_swapped_joint_ownership");
        Json desc = Json::parse(ReadWholeFile(d / "scene_descriptor.v1.json"));
        auto& r0 = desc["compiled_physics_artifact"]["robots"][0];
        auto& r2 = desc["compiled_physics_artifact"]["robots"][2];
        ASSERT_FALSE(r0["joint_names"].empty());
        ASSERT_FALSE(r2["joint_names"].empty());
        const auto tmp = r0["joint_names"][0];
        r0["joint_names"][0] = r2["joint_names"][0];
        r2["joint_names"][0] = tmp;
        WriteWholeFile(d / "scene_descriptor.v1.json", desc.dump(2) + "\n");
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }

    // P2-2: Integrator, solver, cone, and iteration mismatches fail closed!
    // 2a. Exact reviewer repro: XML changed to integrator="RK4" while descriptor remains "euler" -> ModelDescriptorMismatch
    {
        const auto d = copy_bundle(rich_bundle, "mismatch_integrator_rk4_vs_euler");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t opt_pos = xml.find("<option ");
        ASSERT_NE(opt_pos, std::string::npos);
        xml.insert(opt_pos + 8, "integrator=\"RK4\" ");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }
    // 2b. XML changed to solver="PGS" while descriptor remains "newton" -> ModelDescriptorMismatch
    {
        const auto d = copy_bundle(rich_bundle, "mismatch_solver_pgs_vs_newton");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t opt_pos = xml.find("<option ");
        ASSERT_NE(opt_pos, std::string::npos);
        xml.insert(opt_pos + 8, "solver=\"PGS\" ");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }
    // 2c. XML changed to cone="elliptic" while descriptor remains "pyramidal" -> ModelDescriptorMismatch
    {
        const auto d = copy_bundle(rich_bundle, "mismatch_cone_elliptic_vs_pyramidal");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t opt_pos = xml.find("<option ");
        ASSERT_NE(opt_pos, std::string::npos);
        xml.insert(opt_pos + 8, "cone=\"elliptic\" ");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }
    // 2d. XML changed to iterations="25" while descriptor remains 100 -> ModelDescriptorMismatch
    {
        const auto d = copy_bundle(rich_bundle, "mismatch_iterations_25_vs_100");
        std::string xml = ReadWholeFile(d / "compiled_model.xml");
        const std::size_t opt_pos = xml.find("<option ");
        ASSERT_NE(opt_pos, std::string::npos);
        xml.insert(opt_pos + 8, "iterations=\"25\" ");
        WriteWholeFile(d / "compiled_model.xml", xml);
        ReSignBundleDirectory(d);

        const auto res = SceneBundleReader::LoadVerified(d.string(), opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << res.error;
    }
}

TEST(TestSceneBundleReader, descriptor_inventory_and_topology_strict_validation_without_mujoco) {
    // Runs on ALL configurations (including MuJoCo OFF) to guarantee FromJson semantic invariants.
    TempProject project("descriptor_topo_no_mj");
    ProjectSettings::Scope scope(&project.settings);

    Node3D* root = CreateRichVerificationScene();
    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = false;
    exp_opts.include_compiled_mujoco_artifact = false;
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://no_mj_topo.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const Json base = ReadOnlySceneExtractor::ToJson(extracted.descriptor);

    // Construct a coherent synthetic compiled_physics_artifact matching CreateRichVerificationScene
    // (arm_bot: base_link, upper_link, wrist_link, finger_link; shoulder_joint [pos], wrist_roll [vel],
    //  finger_slide [passive]; payload_box: free_joint).
    Json with_art = base;
    const std::string fake_sha = ReadOnlySceneExtractor::ComputeSha256Hex("<mujoco/>");
    with_art["initial_state"]["floating_bases"][0]["runtime_joint_name"] = "payload_box_free_joint";
    with_art["initial_state"]["joints"][0]["runtime_joint_name"] = "arm_bot_shoulder_joint";
    with_art["initial_state"]["joints"][1]["runtime_joint_name"] = "arm_bot_wrist_roll";
    with_art["initial_state"]["joints"][2]["runtime_joint_name"] = "arm_bot_finger_slide";
    with_art["initial_state"]["actuators"][0]["control_index"] = 0;
    with_art["initial_state"]["actuators"][0]["actuator_name"] = "arm_bot_shoulder_joint_position";
    with_art["initial_state"]["actuators"][1]["control_index"] = 1;
    with_art["initial_state"]["actuators"][1]["actuator_name"] = "arm_bot_wrist_roll_velocity";
    with_art["compiled_physics_artifact"] = Json{
            {"backend", "mujoco_cpu"},
            {"content_digest", fake_sha},
            {"controls", Json::array({
                    Json{{"index", 0}, {"joint", "arm_bot_shoulder_joint"}, {"mode", "position"},
                         {"name", "arm_bot_shoulder_joint_position"}, {"robot", "arm_bot"}},
                    Json{{"index", 1}, {"joint", "arm_bot_wrist_roll"}, {"mode", "velocity"},
                         {"name", "arm_bot_wrist_roll_velocity"}, {"robot", "arm_bot"}},
            })},
            {"dimensions", {
                    {"nbody", 6u}, {"ngeom", 6u}, {"nhfield", 0u}, {"njoint", 4u},
                    {"nq", 10u}, {"nsensor", 0u}, {"nu", 2u}, {"nv", 9u},
            }},
            {"dynamic_connect_slot_count", 0u},
            {"dynamic_weld_slot_count", 0u},
            {"robots", Json::array({
                    Json{
                            {"body_names", Json::array({
                                    "arm_bot_base_link", "arm_bot_upper_link",
                                    "arm_bot_wrist_link", "arm_bot_finger_link"})},
                            {"control_indices", Json::array({0, 1})},
                            {"joint_names", Json::array({
                                    "arm_bot_shoulder_joint", "arm_bot_wrist_roll",
                                    "arm_bot_finger_slide"})},
                            {"name", "arm_bot"},
                            {"runtime_prefix", "arm_bot_"},
                    },
                    Json{
                            {"body_names", Json::array({"payload_box_payload_box"})},
                            {"control_indices", Json::array()},
                            {"joint_names", Json::array({"payload_box_free_joint"})},
                            {"name", "payload_box"},
                            {"runtime_prefix", "payload_box_"},
                    },
            })},
            {"schema_version", 3u},
            {"xml_relpath", "compiled_model.xml"},
            {"xml_sha256", fake_sha},
    };

    ReadOnlySceneDescriptor parsed;
    std::string err;
    ASSERT_TRUE(ReadOnlySceneExtractor::FromJson(with_art, &parsed, &err)) << err;

    // 1. Missing control_index in compiled_physics_artifact.robots[0]
    {
        Json bad = with_art;
        bad["compiled_physics_artifact"]["robots"][0]["control_indices"] = Json::array({0});
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad, &parsed, &err));
    }
    // 2. Empty body_names
    {
        Json bad = with_art;
        bad["compiled_physics_artifact"]["robots"][0]["body_names"] = Json::array();
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad, &parsed, &err));
    }
    // 3. Empty joint_names
    {
        Json bad = with_art;
        bad["compiled_physics_artifact"]["robots"][1]["joint_names"] = Json::array();
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad, &parsed, &err));
    }
    // 4. Duplicate body_name within robot (same size, wrong set)
    {
        Json bad = with_art;
        bad["compiled_physics_artifact"]["robots"][0]["body_names"] = Json::array({
                "arm_bot_base_link", "arm_bot_base_link", "arm_bot_wrist_link", "arm_bot_finger_link"});
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad, &parsed, &err));
    }
    // 5. Foreign body_name owned by another robot
    {
        Json bad = with_art;
        bad["compiled_physics_artifact"]["robots"][0]["body_names"][2] = "payload_box_payload_box";
        bad["compiled_physics_artifact"]["robots"][1]["body_names"][0] = "arm_bot_wrist_link";
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad, &parsed, &err));
    }
    // 6. Unsupported integrator / solver strings
    {
        Json bad = base;
        bad["physics_settings"]["mujoco_solver"]["integrator"] = "verlet";
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad, &parsed, &err));
    }
    {
        Json bad = base;
        bad["physics_settings"]["mujoco_solver"]["solver"] = "lcp";
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad, &parsed, &err));
    }
    // 7. Self-loop joint (parent_link == child_link)
    {
        Json bad = base;
        bad["robots"][0]["joints"][0]["parent_link"] = "upper_link";
        bad["robots"][0]["joints"][0]["child_link"] = "upper_link";
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad, &parsed, &err));
    }
    // 8. Cyclic physical parent-child graph (base_link <- wrist_link <- upper_link <- base_link)
    {
        Json bad = base;
        Json cycle_joint = bad["robots"][0]["joints"][0];
        cycle_joint["identity"]["name"] = "cycle_fixed";
        cycle_joint["identity"]["stable_id"] = 999999999999ull;
        cycle_joint["identity"]["stable_key"] = "cycle_fixed_key";
        cycle_joint["joint_type"] = "fixed";
        cycle_joint["parent_link"] = "wrist_link";
        cycle_joint["child_link"] = "base_link";
        bad["robots"][0]["joints"].push_back(cycle_joint);
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad, &parsed, &err));
    }
}

TEST(TestSceneBundleReader, rigid_pose_canonicalization_handles_f32_scale_noise_and_rejects_genuine_scale) {
    TempProject project("rigid_pose_canonicalization");
    ProjectSettings::Scope scope(&project.settings);

    // Helper building a 3-link articulated arm + wrist camera with configurable scales on joint2 and link2.
    auto build_arm_scene = [](const Vector3& joint2_scale, const Vector3& link2_scale) -> Node3D* {
        auto* root = Object::New<Node3D>();
        root->SetName("ArmRoot");

        auto* ps = Object::New<PhysicsSettings>();
        ps->SetName("PhysicsSettings");
        ps->SetFixedTimeStep(static_cast<RealType>(0.002));
        root->AddChild(ps);

        auto* robot = Object::New<Robot3D>();
        robot->SetName("test_arm");
        robot->SetStableId("test_arm");
        robot->SetPosition(Vector3(0.25, -0.40, 0.10));
        robot->SetEulerDegree(Vector3(0.0, 0.0, 35.0));
        root->AddChild(robot);

        auto* link0 = Object::New<Link3D>();
        link0->SetName("link0");
        link0->SetStableId("link0");
        link0->SetHasInertial(true);
        link0->SetMass(static_cast<RealType>(4.0));
        link0->SetInertiaDiagonal(Vector3(0.04, 0.04, 0.04));
        robot->AddChild(link0);

        auto* joint1 = Object::New<Joint3D>();
        joint1->SetName("joint1");
        joint1->SetStableId("joint1");
        joint1->SetJointType(JointType::Revolute);
        joint1->SetParentLink("link0");
        joint1->SetChildLink("link1");
        joint1->SetPosition(Vector3(0.0, 0.0, 0.333));
        joint1->SetAxis(Vector3(0.0, 0.0, 1.0));
        joint1->SetLowerLimit(static_cast<RealType>(-2.8));
        joint1->SetUpperLimit(static_cast<RealType>(2.8));
        joint1->SetDriveMode(JointDriveMode::Position);
        joint1->SetDriveStiffness(static_cast<RealType>(120.0));
        joint1->SetDriveDamping(static_cast<RealType>(8.0));
        link0->AddChild(joint1);

        auto* link1 = Object::New<Link3D>();
        link1->SetName("link1");
        link1->SetStableId("link1");
        link1->SetHasInertial(true);
        link1->SetMass(static_cast<RealType>(2.5));
        link1->SetInertiaDiagonal(Vector3(0.02, 0.02, 0.02));
        link1->SetEulerDegree(Vector3(180.0, 180.0, 158.78099060058594));
        joint1->AddChild(link1);

        // Mirrors dual_arm_rope_twist.jscn fr3_joint2/fr3_joint3 (1 + FLT_EPSILON on Y/Z)
        // and conveyor_packages.jscn openarm_left_link2 (1 - 0.5*FLT_EPSILON on Y).
        auto* joint2 = Object::New<Joint3D>();
        joint2->SetName("joint2");
        joint2->SetStableId("joint2");
        joint2->SetJointType(JointType::Revolute);
        joint2->SetParentLink("link1");
        joint2->SetChildLink("link2");
        joint2->SetPosition(Vector3(0.0, -0.3160000145435333, 0.0));
        joint2->SetEulerDegree(Vector3(90.0, 0.0, 0.0));
        joint2->SetScale(joint2_scale);
        joint2->SetAxis(Vector3(0.0, 0.0, 1.0));
        joint2->SetLowerLimit(static_cast<RealType>(-2.8));
        joint2->SetUpperLimit(static_cast<RealType>(2.8));
        joint2->SetDriveMode(JointDriveMode::Position);
        joint2->SetDriveStiffness(static_cast<RealType>(120.0));
        joint2->SetDriveDamping(static_cast<RealType>(8.0));
        link1->AddChild(joint2);

        auto* link2 = Object::New<Link3D>();
        link2->SetName("link2");
        link2->SetStableId("link2");
        link2->SetHasInertial(true);
        link2->SetMass(static_cast<RealType>(1.8));
        link2->SetInertiaDiagonal(Vector3(0.015, 0.015, 0.015));
        link2->SetEulerDegree(Vector3(20.875, 0.0, 0.0));
        link2->SetScale(link2_scale);
        joint2->AddChild(link2);

        auto* joint3 = Object::New<Joint3D>();
        joint3->SetName("joint3");
        joint3->SetStableId("joint3");
        joint3->SetJointType(JointType::Revolute);
        joint3->SetParentLink("link2");
        joint3->SetChildLink("link3");
        joint3->SetPosition(Vector3(0.0825, -0.384, 0.0));
        joint3->SetEulerDegree(Vector3(-90.0, 15.0, 25.0));
        joint3->SetAxis(Vector3(0.0, 0.0, 1.0));
        joint3->SetLowerLimit(static_cast<RealType>(-2.8));
        joint3->SetUpperLimit(static_cast<RealType>(2.8));
        joint3->SetDriveMode(JointDriveMode::Position);
        joint3->SetDriveStiffness(static_cast<RealType>(120.0));
        joint3->SetDriveDamping(static_cast<RealType>(8.0));
        link2->AddChild(joint3);

        auto* link3 = Object::New<Link3D>();
        link3->SetName("link3");
        link3->SetStableId("link3");
        link3->SetHasInertial(true);
        link3->SetMass(static_cast<RealType>(1.2));
        link3->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
        joint3->AddChild(link3);

        auto* cam = Object::New<Camera3D>();
        cam->SetName("wrist_cam");
        cam->SetStableId("wrist_cam");
        cam->SetPosition(Vector3(0.05, 0.0, 0.08));
        cam->SetEulerDegree(Vector3(10.0, -5.0, 0.0));
        link3->AddChild(cam);

        return root;
    };

    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = true;
#ifdef GOBOT_HAS_MUJOCO
    exp_opts.include_compiled_mujoco_artifact = true;
#else
    exp_opts.include_compiled_mujoco_artifact = false;
#endif
    exp_opts.check_initial_self_contacts = false;

    // 1. Exact unit-scale reference vs float32 1-2 ULP scale noise (exact patterns seen in real .jscn assets).
    Node3D* clean_root = build_arm_scene(Vector3(1.0, 1.0, 1.0), Vector3(1.0, 1.0, 1.0));
    Node3D* noisy_root = build_arm_scene(
            Vector3(1.0, 1.0000001192092896, 1.0000001192092896),
            Vector3(1.0, 0.9999999403953552, 1.0));

    // Clean unit-scale rotated chains must remain bit-for-bit unperturbed by PhysicsSceneCompiler
    // in both f32 (no spurious double-SVD -> float32 re-quantization) and f64 (<= 1e-14 fast path).
    {
        CompiledPhysicsScene clean_compiled;
        std::string compile_err;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(clean_root, &clean_compiled, &compile_err)) << compile_err;
        ASSERT_EQ(clean_compiled.snapshot.robots.size(), 1u);
        const Node* cursor = clean_root;
        const std::vector<std::string> chain = {
                "test_arm", "link0", "joint1", "link1", "joint2", "link2", "joint3", "link3"};
        Affine3 expected_link3_global = clean_root->GetTransform();
        for (const std::string& child_name : chain) {
            const Node* next = nullptr;
            for (std::size_t idx = 0; idx < cursor->GetChildCount(); ++idx) {
                const Node* child = cursor->GetChild(static_cast<int>(idx));
                if (child != nullptr && child->GetName() == child_name) {
                    next = child;
                    break;
                }
            }
            ASSERT_NE(next, nullptr) << "Missing node in test chain: " << child_name;
            const auto* next_3d = Object::PointerCastTo<Node3D>(next);
            ASSERT_NE(next_3d, nullptr);
            expected_link3_global = expected_link3_global * next_3d->GetTransform();
            cursor = next;
        }
        bool found_link3 = false;
        for (const auto& link : clean_compiled.snapshot.robots[0].links) {
            if (link.name == "link3") {
                found_link3 = true;
                EXPECT_EQ(link.global_transform.matrix(), expected_link3_global.matrix());
                break;
            }
        }
        EXPECT_TRUE(found_link3);
    }

    const auto clean_res = ReadOnlySceneExtractor::Extract(clean_root, "res://clean_arm.jscn", exp_opts);
    const auto noisy_res = ReadOnlySceneExtractor::Extract(noisy_root, "res://noisy_arm.jscn", exp_opts);
    ASSERT_TRUE(clean_res.ok) << clean_res.error;
    ASSERT_TRUE(noisy_res.ok) << noisy_res.error;

    // Exact polar projection must recover the unscaled SE(3) link and camera world poses.
    ASSERT_EQ(clean_res.descriptor.robots.size(), 1u);
    ASSERT_EQ(noisy_res.descriptor.robots.size(), 1u);
    ASSERT_EQ(clean_res.descriptor.robots[0].links.size(), noisy_res.descriptor.robots[0].links.size());
    constexpr double pose_tol = 1.0e-13;
    for (std::size_t i = 0; i < clean_res.descriptor.robots[0].links.size(); ++i) {
        const auto& cl = clean_res.descriptor.robots[0].links[i].world_pose;
        const auto& nl = noisy_res.descriptor.robots[0].links[i].world_pose;
        for (int k = 0; k < 3; ++k) {
            EXPECT_NEAR(nl.position_m[static_cast<std::size_t>(k)],
                        cl.position_m[static_cast<std::size_t>(k)], pose_tol);
        }
        double dot = 0.0;
        for (int k = 0; k < 4; ++k) {
            dot += nl.quaternion_wxyz[static_cast<std::size_t>(k)] *
                   cl.quaternion_wxyz[static_cast<std::size_t>(k)];
        }
        EXPECT_NEAR(std::abs(dot), 1.0, pose_tol);
    }
    ASSERT_EQ(clean_res.descriptor.cameras.size(), 1u);
    ASSERT_EQ(noisy_res.descriptor.cameras.size(), 1u);
    for (int k = 0; k < 3; ++k) {
        EXPECT_NEAR(noisy_res.descriptor.cameras[0].world_pose.position_m[static_cast<std::size_t>(k)],
                    clean_res.descriptor.cameras[0].world_pose.position_m[static_cast<std::size_t>(k)],
                    pose_tol);
    }

#ifdef GOBOT_HAS_MUJOCO
    const std::filesystem::path bundle_dir = project.dir / "noisy_arm_bundle";
    std::string write_err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(noisy_res, bundle_dir.string(), &write_err)) << write_err;

    SceneBundleLoadOptions load_opts;
    load_opts.allow_f32_preview = false;
    const auto loaded = SceneBundleReader::LoadVerified(bundle_dir.string(), load_opts);
    ASSERT_TRUE(loaded.ok) << loaded.error;

    // Tampering body pos in XML by 1e-8 m must STILL fail closed under strict f64 (tolerance not relaxed).
    {
        const std::filesystem::path tampered_dir = project.dir / "noisy_arm_tampered_pos";
        std::filesystem::copy(bundle_dir, tampered_dir, std::filesystem::copy_options::recursive);
        std::string xml = ReadWholeFile(tampered_dir / "compiled_model.xml");
        const std::size_t link2_pos = xml.find("name=\"test_arm_link2\"");
        ASSERT_NE(link2_pos, std::string::npos);
        const std::size_t pos_attr = xml.find("pos=\"", link2_pos);
        ASSERT_NE(pos_attr, std::string::npos);
        const std::size_t pos_end = xml.find('"', pos_attr + 5);
        ASSERT_NE(pos_end, std::string::npos);
        xml.replace(pos_attr + 5, pos_end - (pos_attr + 5), "1.0e-8 -0.3160000145435333 0");
        WriteWholeFile(tampered_dir / "compiled_model.xml", xml);
        ReSignBundleDirectory(tampered_dir);

        const auto tampered_res = SceneBundleReader::LoadVerified(tampered_dir.string(), load_opts);
        EXPECT_FALSE(tampered_res.ok);
        EXPECT_EQ(tampered_res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch)
                << tampered_res.error;
    }
#endif

    Object::Delete(clean_root);
    Object::Delete(noisy_root);

    // 2. Genuine non-unit scales and reflections (> 1e-5 ortho/det error) must NEVER be silently snapped;
    //    export must fail closed with NonFiniteOrInvalidGeometry.
    const std::vector<Vector3> invalid_scales = {
            Vector3(1.0, 1.0001, 1.0),
            Vector3(1.0, 1.01, 1.0),
            Vector3(2.0, 2.0, 2.0),
            Vector3(1.0, 1.0, -1.0),
    };
    for (const Vector3& bad_scale : invalid_scales) {
        Node3D* bad_root = build_arm_scene(bad_scale, Vector3(1.0, 1.0, 1.0));
        const auto bad_res = ReadOnlySceneExtractor::Extract(bad_root, "res://bad_scale_arm.jscn", exp_opts);
        EXPECT_FALSE(bad_res.ok) << "Expected genuine scale [" << bad_scale.transpose() << "] to fail closed";
        EXPECT_EQ(bad_res.error_code, ReadOnlySceneExportErrorCode::NonFiniteOrInvalidGeometry)
                << bad_res.error;
        Object::Delete(bad_root);
    }
}

Node3D* CreateAllSensorsBundleScene() {
    auto* root = Object::New<Node3D>();
    root->SetName("AllSensorsRoot");
    root->SetStableId("all_sensors_root");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(0.005));
    ps->SetGravity(Vector3(0.0, 0.0, static_cast<RealType>(-9.81)));
    root->AddChild(ps);

    auto* terrain = Object::New<Terrain3D>();
    terrain->SetName("floor_terrain");
    terrain->SetStableId("floor_terrain");
    TerrainBox tb;
    tb.center = Vector3(0.0, 0.0, -0.5);
    tb.size = Vector3(6.0, 6.0, 1.0);
    terrain->SetBoxes({tb});
    root->AddChild(terrain);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("sensor_bot");
    robot->SetStableId("sensor_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetPosition(Vector3(0.1, -0.05, 0.25));
    base->SetQuaternion(Quaternion(AngleAxis(static_cast<RealType>(0.35), Vector3(0.0, 0.0, 1.0))));
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(4.0));
    base->SetInertiaDiagonal(Vector3(0.04, 0.04, 0.04));
    auto* base_col = Object::New<CollisionShape3D>();
    base_col->SetName("base_col");
    base_col->SetStableId("base_col");
    base_col->SetShape(MakeBox(0.2, 0.2, 0.2));
    base->AddChild(base_col);
    robot->AddChild(base);

    auto* arm = Object::New<Link3D>();
    arm->SetName("arm_link");
    arm->SetStableId("arm_link");
    arm->SetPosition(Vector3(0.0, 0.0, 0.30));
    arm->SetQuaternion(Quaternion(AngleAxis(static_cast<RealType>(0.25), Vector3(0.0, 1.0, 0.0))));
    arm->SetHasInertial(true);
    arm->SetMass(static_cast<RealType>(1.5));
    arm->SetInertiaDiagonal(Vector3(0.015, 0.015, 0.01));
    auto* arm_col = Object::New<CollisionShape3D>();
    arm_col->SetName("arm_col");
    arm_col->SetStableId("arm_col");
    arm_col->SetShape(MakeBox(0.12, 0.12, 0.22));
    arm->AddChild(arm_col);
    base->AddChild(arm);

    auto* shoulder = Object::New<Joint3D>();
    shoulder->SetName("shoulder");
    shoulder->SetStableId("shoulder");
    shoulder->SetParentLink("base_link");
    shoulder->SetChildLink("arm_link");
    shoulder->SetJointType(JointType::Revolute);
    shoulder->SetAxis(Vector3(0.0, 1.0, 0.0));
    shoulder->SetLowerLimit(static_cast<RealType>(-1.4));
    shoulder->SetUpperLimit(static_cast<RealType>(1.4));
    shoulder->SetDriveMode(JointDriveMode::Position);
    shoulder->SetDriveStiffness(static_cast<RealType>(40.0));
    shoulder->SetDriveDamping(static_cast<RealType>(4.0));
    shoulder->SetInitialPosition(static_cast<RealType>(0.2));
    shoulder->SetInitialVelocity(static_cast<RealType>(-0.1));
    arm->AddChild(shoulder);

    auto* foot = Object::New<Link3D>();
    foot->SetName("foot_link");
    foot->SetStableId("foot_link");
    foot->SetPosition(Vector3(0.12, 0.0, -0.10));
    foot->SetHasInertial(true);
    foot->SetMass(static_cast<RealType>(0.5));
    foot->SetInertiaDiagonal(Vector3(0.005, 0.005, 0.005));
    auto* foot_col = Object::New<CollisionShape3D>();
    foot_col->SetName("foot_col");
    foot_col->SetStableId("foot_col");
    foot_col->SetShape(MakeBox(0.08, 0.08, 0.08));
    foot->AddChild(foot_col);
    base->AddChild(foot);

    auto* foot_joint = Object::New<Joint3D>();
    foot_joint->SetName("foot_joint");
    foot_joint->SetStableId("foot_joint");
    foot_joint->SetParentLink("base_link");
    foot_joint->SetChildLink("foot_link");
    foot_joint->SetJointType(JointType::Revolute);
    foot_joint->SetAxis(Vector3(1.0, 0.0, 0.0));
    foot_joint->SetLowerLimit(static_cast<RealType>(-0.5));
    foot_joint->SetUpperLimit(static_cast<RealType>(0.5));
    foot_joint->SetDriveMode(JointDriveMode::Passive);
    foot->AddChild(foot_joint);

    // 1. IMUSensor3D with rotated offset pose + half-unbounded SensorNoiseModel
    auto* imu = Object::New<IMUSensor3D>();
    imu->SetName("imu_noisy");
    imu->SetStableId("imu_noisy");
    imu->SetPosition(Vector3(0.03, -0.02, 0.05));
    imu->SetQuaternion(Quaternion(
            AngleAxis(static_cast<RealType>(0.4), Vector3(0.0, 0.0, 1.0)) *
            AngleAxis(static_cast<RealType>(-0.15), Vector3(0.0, 1.0, 0.0)) *
            AngleAxis(static_cast<RealType>(0.2), Vector3(1.0, 0.0, 0.0))));
    imu->SetSensorPeriod(static_cast<RealType>(0.01));
    auto imu_noise = MakeRef<SensorNoiseModel>();
    imu_noise->SetWhiteNoiseStddev(static_cast<RealType>(0.002));
    imu_noise->SetBiasMean(static_cast<RealType>(0.01));
    imu_noise->SetBiasStddev(static_cast<RealType>(0.005));
    imu_noise->SetRandomWalkStddev(static_cast<RealType>(0.001));
    imu_noise->SetQuantizationStep(static_cast<RealType>(0.0005));
    imu_noise->SetClipMin(static_cast<RealType>(-25.0));
    imu_noise->SetClipMax(std::numeric_limits<RealType>::infinity());
    imu_noise->SetSeedOffset(11u);
    imu->SetNoiseModel(imu_noise);
    arm->AddChild(imu);

    // 2. AngularMomentumSensor3D with bounded SensorNoiseModel
    auto* angmom = Object::New<AngularMomentumSensor3D>();
    angmom->SetName("angmom");
    angmom->SetStableId("angmom");
    angmom->SetSensorPeriod(static_cast<RealType>(0.02));
    auto ang_noise = MakeRef<SensorNoiseModel>();
    ang_noise->SetWhiteNoiseStddev(static_cast<RealType>(0.003));
    ang_noise->SetClipMin(static_cast<RealType>(-10.0));
    ang_noise->SetClipMax(static_cast<RealType>(10.0));
    ang_noise->SetSeedOffset(22u);
    angmom->SetNoiseModel(ang_noise);
    arm->AddChild(angmom);

    // 3. ContactSensor3D with rotated offset pose + custom radius / thresholds
    auto* contact = Object::New<ContactSensor3D>();
    contact->SetName("foot_touch");
    contact->SetStableId("foot_touch");
    contact->SetPosition(Vector3(0.01, 0.02, -0.04));
    contact->SetQuaternion(Quaternion(AngleAxis(static_cast<RealType>(0.3), Vector3(1.0, 0.0, 0.0))));
    contact->SetSensorPeriod(static_cast<RealType>(0.005));
    contact->SetRadius(static_cast<RealType>(0.035));
    contact->SetMinThreshold(static_cast<RealType>(0.5));
    contact->SetMaxThreshold(static_cast<RealType>(45.0));
    foot->AddChild(contact);

    // 4. RayCastSensor3D
    auto* ray = Object::New<RayCastSensor3D>();
    ray->SetName("lidar_ray");
    ray->SetStableId("lidar_ray");
    ray->SetSampleOffsets({Vector3(0.0, 0.0, 0.0), Vector3(0.05, -0.03, 0.0)});
    ray->SetRayDirection(Vector3(0.1, 0.0, -1.0));
    ray->SetRayDirectionWorldSpace(false);
    ray->SetMaxDistance(static_cast<RealType>(4.5));
    ray->SetRayAlignment(RayAlignmentMode::Base);
    arm->AddChild(ray);

    // 5. TerrainHeightSensor3D
    auto* th = Object::New<TerrainHeightSensor3D>();
    th->SetName("height_probe");
    th->SetStableId("height_probe");
    th->SetSampleOffsets({Vector3(-0.04, 0.0, 0.0), Vector3(0.04, 0.0, 0.0)});
    th->SetReductionMode(RayReductionMode::Min);
    th->SetRayAlignment(RayAlignmentMode::Yaw);
    th->SetMaxDistance(static_cast<RealType>(3.2));
    arm->AddChild(th);

    // 6. HeightScanner3D (grid mode)
    auto* hs = Object::New<HeightScanner3D>();
    hs->SetName("grid_scan");
    hs->SetStableId("grid_scan");
    hs->SetPatternMode(RayPatternMode::Grid);
    hs->SetGridSize(Vector2(static_cast<RealType>(0.4), static_cast<RealType>(0.2)));
    hs->SetGridResolution(static_cast<RealType>(0.2));
    hs->SetReductionMode(RayReductionMode::None);
    hs->SetRayAlignment(RayAlignmentMode::Yaw);
    hs->SetMaxDistance(static_cast<RealType>(5.0));
    arm->AddChild(hs);

    // 7. Loose world-attached RayCastSensor3D with SensorNoiseModel
    auto* loose_ray = Object::New<RayCastSensor3D>();
    loose_ray->SetName("world_lidar");
    loose_ray->SetStableId("world_lidar");
    loose_ray->SetPosition(Vector3(0.5, 0.5, 1.5));
    loose_ray->SetSampleOffsets({Vector3(0.0, 0.0, 0.0), Vector3(0.1, 0.0, 0.0)});
    loose_ray->SetRayDirection(Vector3(0.0, 0.0, -1.0));
    loose_ray->SetRayDirectionWorldSpace(true);
    loose_ray->SetMaxDistance(static_cast<RealType>(6.0));
    auto loose_noise = MakeRef<SensorNoiseModel>();
    loose_noise->SetWhiteNoiseStddev(static_cast<RealType>(0.001));
    loose_noise->SetSeedOffset(77u);
    loose_ray->SetNoiseModel(loose_noise);
    root->AddChild(loose_ray);

    return root;
}

TEST(TestSceneBundleReader, sensor_v1_extensions_round_trip_and_required_features_gate) {
    TempProject project("sensor_v1_ext");
    ProjectSettings::Scope scope(&project.settings);

    Node3D* root = CreateAllSensorsBundleScene();
    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = true;
    exp_opts.include_compiled_mujoco_artifact = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://all_sensors.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const std::vector<std::string> expected_features = {
            "loose_sensors_v1",
            "sensor_contact_v1",
            "sensor_noise_model_v1",
            "sensor_raycast_v1",
    };
    EXPECT_EQ(extracted.descriptor.provenance.required_features, expected_features);
    ASSERT_EQ(extracted.descriptor.robots.size(), 1u);
    ASSERT_EQ(extracted.descriptor.robots[0].sensors.size(), 6u);
    ASSERT_EQ(extracted.descriptor.loose_sensors.size(), 1u);

    // Lossless JSON round-trip: ToJson -> FromJson -> ToJson
    const Json orig_json = ReadOnlySceneExtractor::ToJson(extracted.descriptor);
    ReadOnlySceneDescriptor parsed;
    std::string parse_err;
    ASSERT_TRUE(ReadOnlySceneExtractor::FromJson(orig_json, &parsed, &parse_err)) << parse_err;
    EXPECT_EQ(ReadOnlySceneExtractor::ToJson(parsed), orig_json);
    EXPECT_EQ(parsed.provenance.required_features, expected_features);

    // Verify typed fields survived round-trip faithfully (lookup by name, independent of DFS order).
    auto find_sensor = [&](const std::string& name) -> const SensorDescriptor& {
        for (const auto& s : parsed.robots[0].sensors) {
            if (s.identity.name == name) {
                return s;
            }
        }
        ADD_FAILURE() << "Missing sensor: " << name;
        return parsed.robots[0].sensors[0];
    };
    auto find_sensor_json_index = [&](const Json& j, const std::string& name) -> std::size_t {
        const auto& arr = j["robots"][0]["sensors"];
        for (std::size_t idx = 0; idx < arr.size(); ++idx) {
            if (arr[idx]["name"] == name) {
                return idx;
            }
        }
        ADD_FAILURE() << "Missing JSON sensor: " << name;
        return 0;
    };

    const SensorDescriptor& imu_d = find_sensor("imu_noisy");
    EXPECT_EQ(imu_d.type, "imu");
    EXPECT_EQ(imu_d.channel_names.size(), 13u);
    ASSERT_TRUE(imu_d.noise_model.has_value());
    EXPECT_DOUBLE_EQ(imu_d.noise_model->white_noise_stddev, 0.002);
    EXPECT_DOUBLE_EQ(imu_d.noise_model->bias_mean, 0.01);
    EXPECT_DOUBLE_EQ(imu_d.noise_model->bias_stddev, 0.005);
    EXPECT_DOUBLE_EQ(imu_d.noise_model->random_walk_stddev, 0.001);
    EXPECT_DOUBLE_EQ(imu_d.noise_model->quantization_step, 0.0005);
    ASSERT_TRUE(imu_d.noise_model->clip_min.has_value());
    EXPECT_DOUBLE_EQ(*imu_d.noise_model->clip_min, -25.0);
    EXPECT_FALSE(imu_d.noise_model->clip_max.has_value());
    EXPECT_EQ(imu_d.noise_model->seed_offset, 11u);

    const SensorDescriptor& ang_d = find_sensor("angmom");
    ASSERT_TRUE(ang_d.noise_model.has_value());
    ASSERT_TRUE(ang_d.noise_model->clip_min.has_value());
    ASSERT_TRUE(ang_d.noise_model->clip_max.has_value());
    EXPECT_DOUBLE_EQ(*ang_d.noise_model->clip_min, -10.0);
    EXPECT_DOUBLE_EQ(*ang_d.noise_model->clip_max, 10.0);

    const SensorDescriptor& contact_d = find_sensor("foot_touch");
    ASSERT_TRUE(contact_d.contact.has_value());
    EXPECT_DOUBLE_EQ(contact_d.contact->radius_m, 0.035);
    EXPECT_DOUBLE_EQ(contact_d.contact->min_threshold_n, 0.5);
    EXPECT_DOUBLE_EQ(contact_d.contact->max_threshold_n, 45.0);
    EXPECT_EQ(contact_d.channel_names, std::vector<std::string>({"contact_strength"}));

    const SensorDescriptor& hs_d = find_sensor("grid_scan");
    ASSERT_TRUE(hs_d.raycast.has_value());
    EXPECT_EQ(hs_d.raycast->pattern_mode, "grid");
    EXPECT_EQ(hs_d.raycast->ray_alignment, "yaw");
    EXPECT_EQ(hs_d.raycast->sample_offsets_m.size(), hs_d.channel_names.size());

    const SensorDescriptor& loose_d = parsed.loose_sensors[0];
    EXPECT_EQ(loose_d.identity.name, "world_lidar");
    EXPECT_TRUE(loose_d.link_name.empty());
    ASSERT_TRUE(loose_d.raycast.has_value());
    ASSERT_TRUE(loose_d.noise_model.has_value());
    EXPECT_EQ(loose_d.noise_model->seed_offset, 77u);

    const std::size_t imu_idx = find_sensor_json_index(orig_json, "imu_noisy");
    const std::size_t ang_idx = find_sensor_json_index(orig_json, "angmom");
    const std::size_t contact_idx = find_sensor_json_index(orig_json, "foot_touch");
    const std::size_t ray_idx = find_sensor_json_index(orig_json, "lidar_ray");

    auto expect_from_json_rejected = [&](const std::string& label, const std::function<void(Json&)>& mutate) {
        SCOPED_TRACE(label);
        Json bad = orig_json;
        mutate(bad);
        ReadOnlySceneDescriptor out;
        std::string err;
        EXPECT_FALSE(ReadOnlySceneExtractor::FromJson(bad, &out, &err))
                << "Expected FromJson rejection for: " << label;
    };

    expect_from_json_rejected("unknown_required_feature", [](Json& j) {
        j["provenance"]["required_features"].push_back("sensor_camera_stream_v2");
    });
    expect_from_json_rejected("missing_required_feature_for_contact", [](Json& j) {
        j["provenance"]["required_features"] = Json::array(
                {"loose_sensors_v1", "sensor_noise_model_v1", "sensor_raycast_v1"});
    });
    expect_from_json_rejected("missing_required_feature_for_loose", [](Json& j) {
        j["provenance"]["required_features"] = Json::array(
                {"sensor_contact_v1", "sensor_noise_model_v1", "sensor_raycast_v1"});
    });
    expect_from_json_rejected("bad_channel_names_on_imu", [&](Json& j) {
        j["robots"][0]["sensors"][imu_idx]["channel_names"][0] = "wrong_channel";
    });
    expect_from_json_rejected("noise_model_with_has_noise_model_false", [&](Json& j) {
        j["robots"][0]["sensors"][imu_idx]["has_noise_model"] = false;
    });
    expect_from_json_rejected("noise_model_white_stddev_mismatch", [&](Json& j) {
        j["robots"][0]["sensors"][imu_idx]["noise_model"]["white_noise_stddev"] = 0.99;
    });
    expect_from_json_rejected("noise_model_clip_min_gt_max", [&](Json& j) {
        j["robots"][0]["sensors"][ang_idx]["noise_model"]["clip_min"] = 20.0;
        j["robots"][0]["sensors"][ang_idx]["noise_model"]["clip_max"] = 10.0;
    });
    expect_from_json_rejected("contact_block_on_imu", [&](Json& j) {
        j["robots"][0]["sensors"][imu_idx]["contact"] = Json{
                {"radius_m", 0.02}, {"min_threshold_n", 0.0}, {"max_threshold_n", 0.0}};
    });
    expect_from_json_rejected("raycast_block_on_contact", [&](Json& j) {
        j["robots"][0]["sensors"][contact_idx]["raycast"] = j["robots"][0]["sensors"][ray_idx]["raycast"];
    });
    expect_from_json_rejected("loose_sensor_non_empty_link_name", [](Json& j) {
        j["loose_sensors"][0]["link_name"] = "base_link";
    });
    expect_from_json_rejected("robot_sensor_unknown_link_name", [&](Json& j) {
        j["robots"][0]["sensors"][imu_idx]["link_name"] = "nonexistent_link";
    });

    // Write bundle & verify manifest required_features cross-checks via SceneBundleReader::LoadVerified.
    const std::filesystem::path base_bundle = project.dir / "all_sensors_bundle";
    std::string write_err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, base_bundle.string(), &write_err)) << write_err;

    SceneBundleLoadOptions load_opts;
    load_opts.allow_f32_preview = false;
    load_opts.require_compiled_physics_artifact = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();
    load_opts.verify_physics_model_and_initial_state = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();

    const SceneBundleLoadResult ok_res = SceneBundleReader::LoadVerified(base_bundle.string(), load_opts);
    ASSERT_TRUE(ok_res.ok) << ok_res.error;
    EXPECT_EQ(ok_res.bundle.required_features, expected_features);

    // Unknown feature in manifest.json fails closed.
    {
        const std::filesystem::path d = project.dir / "unknown_manifest_feature";
        std::filesystem::copy(base_bundle, d, std::filesystem::copy_options::recursive);
        Json manifest = Json::parse(ReadWholeFile(d / "manifest.json"));
        manifest["required_features"].push_back("future_sensor_v9");
        WriteWholeFile(d / "manifest.json", manifest.dump(2) + "\n");
        ReSignBundleDirectory(d, false);
        const auto res = SceneBundleReader::LoadVerified(d.string(), load_opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }

    // Mismatch between manifest.json and descriptor provenance.required_features fails closed.
    {
        const std::filesystem::path d = project.dir / "mismatch_manifest_feature";
        std::filesystem::copy(base_bundle, d, std::filesystem::copy_options::recursive);
        Json manifest = Json::parse(ReadWholeFile(d / "manifest.json"));
        manifest["required_features"] = Json::array({"loose_sensors_v1"});
        WriteWholeFile(d / "manifest.json", manifest.dump(2) + "\n");
        ReSignBundleDirectory(d, false);
        const auto res = SceneBundleReader::LoadVerified(d.string(), load_opts);
        EXPECT_FALSE(res.ok);
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ValidationError) << res.error;
    }
}

TEST(TestSceneBundleReader, mjcf_sensor_site_body_and_parameter_tampering_fails_closed) {
    if (!ReadOnlySceneExtractor::IsMuJoCoArtifactSupported()) {
        GTEST_SKIP() << "MuJoCo backend disabled in this build.";
    }
    TempProject project("mjcf_sensor_tamper");
    ProjectSettings::Scope scope(&project.settings);

    Node3D* root = CreateAllSensorsBundleScene();
    ReadOnlySceneExportOptions exp_opts;
    exp_opts.require_double_precision = true;
    exp_opts.include_compiled_mujoco_artifact = true;
    exp_opts.check_initial_self_contacts = false;
    const ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::Extract(root, "res://mjcf_sensor_tamper.jscn", exp_opts);
    Object::Delete(root);
    ASSERT_TRUE(extracted.ok) << extracted.error;

    const std::filesystem::path base_bundle = project.dir / "base_bundle";
    std::string write_err;
    ASSERT_TRUE(ReadOnlySceneExtractor::WriteBundle(extracted, base_bundle.string(), &write_err)) << write_err;

    SceneBundleLoadOptions load_opts;
    load_opts.allow_f32_preview = false;
    ASSERT_TRUE(SceneBundleReader::LoadVerified(base_bundle.string(), load_opts).ok);

    auto expect_xml_tamper_rejected = [&](const std::string& tag, const std::function<void(std::string&)>& mutate) {
        SCOPED_TRACE(tag);
        const std::filesystem::path dst = project.dir / ("tamper_" + tag);
        std::filesystem::copy(base_bundle, dst, std::filesystem::copy_options::recursive);
        std::string xml = ReadWholeFile(dst / "compiled_model.xml");
        const std::string before = xml;
        mutate(xml);
        ASSERT_NE(xml, before) << "Mutation did not alter XML for: " << tag;
        WriteWholeFile(dst / "compiled_model.xml", xml);
        ReSignBundleDirectory(dst);
        const auto res = SceneBundleReader::LoadVerified(dst.string(), load_opts);
        EXPECT_FALSE(res.ok) << "Expected rejection for MJCF sensor tamper: " << tag;
        EXPECT_EQ(res.error_code, SceneBundleLoadErrorCode::ModelDescriptorMismatch) << tag << ": " << res.error;
    };

    auto replace_first = [](std::string& s, const std::string& from, const std::string& to) {
        const std::size_t pos = s.find(from);
        ASSERT_NE(pos, std::string::npos) << "Missing token: " << from;
        s.replace(pos, from.size(), to);
    };

    auto replace_attr_on_element = [](std::string& xml,
                                      const std::string& element_needle,
                                      const std::string& attr_name,
                                      const std::string& new_val) {
        const std::size_t elem_pos = xml.find(element_needle);
        ASSERT_NE(elem_pos, std::string::npos) << "Missing element: " << element_needle;
        const std::size_t tag_start = xml.rfind('<', elem_pos);
        const std::size_t tag_end = xml.find('>', elem_pos);
        ASSERT_NE(tag_start, std::string::npos);
        ASSERT_NE(tag_end, std::string::npos);
        const std::string needle = attr_name + "=\"";
        const std::size_t attr_pos = xml.find(needle, tag_start);
        if (attr_pos != std::string::npos && attr_pos < tag_end) {
            const std::size_t val_start = attr_pos + needle.size();
            const std::size_t val_end = xml.find('"', val_start);
            ASSERT_NE(val_end, std::string::npos);
            xml.replace(val_start, val_end - val_start, new_val);
        } else {
            const std::size_t insert_pos = (xml[tag_end - 1] == '/') ? (tag_end - 1) : tag_end;
            xml.insert(insert_pos, " " + attr_name + "=\"" + new_val + "\"");
        }
    };

    // 1. Missing sensor (delete accelerometer line)
    expect_xml_tamper_rejected("missing_accelerometer", [&](std::string& xml) {
        const std::size_t p = xml.find("name=\"sensor_bot_arm_link_imu_noisy_linear_acceleration\"");
        ASSERT_NE(p, std::string::npos);
        const std::size_t s = xml.rfind('<', p);
        const std::size_t e = xml.find('>', p);
        xml.erase(s, e - s + 1);
    });

    // 2. Extra sensor injected
    expect_xml_tamper_rejected("extra_sensor", [&](std::string& xml) {
        replace_first(xml, "</sensor>",
                      "<gyro name=\"extra_injected_gyro\" site=\"sensor_bot_arm_link_imu_noisy_site\"/>\n  </sensor>");
    });

    // 3. Swapped sensor type (<accelerometer> -> <gyro>)
    expect_xml_tamper_rejected("swapped_sensor_type", [&](std::string& xml) {
        const std::size_t p = xml.find("name=\"sensor_bot_arm_link_imu_noisy_linear_acceleration\"");
        ASSERT_NE(p, std::string::npos);
        const std::size_t s = xml.rfind("<accelerometer", p);
        ASSERT_NE(s, std::string::npos);
        xml.replace(s, std::string("<accelerometer").size(), "<gyro");
    });

    // 4. Non-zero MJCF noise
    expect_xml_tamper_rejected("nonzero_mjcf_noise", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_imu_noisy_angular_velocity\"", "noise", "0.01");
    });

    // 5. Wrong interval period
    expect_xml_tamper_rejected("wrong_interval_period", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_imu_noisy_orientation\"", "interval", "0.05 0");
    });

    // 6. Non-zero interval phase (MuJoCo requires phase <= 0; negative phase loads into model and must be rejected!)
    expect_xml_tamper_rejected("nonzero_interval_phase", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_imu_noisy_orientation\"", "interval", "0.01 -0.002");
    });

    // 7. Non-zero MJCF delay / history nsample
    expect_xml_tamper_rejected("nonzero_delay_history", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_imu_noisy_linear_velocity\"", "delay", "0.01");
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_imu_noisy_linear_velocity\"", "nsample", "4");
    });

    // 8. Wrong Contact <touch> cutoff
    expect_xml_tamper_rejected("wrong_contact_cutoff", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_foot_link_foot_touch_contact\"", "cutoff", "99.0");
    });

    // 9. Wrong Contact site sphere radius
    expect_xml_tamper_rejected("wrong_contact_site_radius", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_foot_link_foot_touch_site\"", "size", "0.09");
    });

    // 10. Shifted IMU site position
    expect_xml_tamper_rejected("shifted_imu_site_pos", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_imu_noisy_site\"", "pos", "0.030001 -0.02 0.05");
    });

    // 11. Rotated IMU site quaternion
    expect_xml_tamper_rejected("rotated_imu_site_quat", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_imu_noisy_site\"", "quat", "1 0 0 0");
    });

    // 12. Reparented IMU site to wrong host body (base_link instead of arm_link)
    expect_xml_tamper_rejected("reparented_imu_site_wrong_body", [&](std::string& xml) {
        const std::size_t p = xml.find("name=\"sensor_bot_arm_link_imu_noisy_site\"");
        ASSERT_NE(p, std::string::npos);
        const std::size_t s = xml.rfind('<', p);
        const std::size_t e = xml.find('>', p);
        const std::string site_tag = xml.substr(s, e - s + 1);
        xml.erase(s, e - s + 1);
        const std::size_t base_pos = xml.find("name=\"sensor_bot_base_link\"");
        ASSERT_NE(base_pos, std::string::npos);
        const std::size_t base_end = xml.find('>', base_pos);
        ASSERT_NE(base_end, std::string::npos);
        xml.insert(base_end + 1, "\n        " + site_tag);
    });

    // 13. Site sensor rebound to wrong site (foot_touch_site instead of imu_noisy_site)
    expect_xml_tamper_rejected("rebound_gyro_wrong_site", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_imu_noisy_angular_velocity\"",
                                "site", "sensor_bot_foot_link_foot_touch_site");
    });

    // 14. Body sensor <subtreeangmom> rebound to wrong body (base_link instead of arm_link)
    expect_xml_tamper_rejected("rebound_angmom_wrong_body", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_angmom_angular_momentum\"",
                                "body", "sensor_bot_base_link");
    });

    // 15. Non-global reference frame injected on <framequat>
    expect_xml_tamper_rejected("nonglobal_framequat_ref", [&](std::string& xml) {
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_imu_noisy_orientation\"", "reftype", "body");
        replace_attr_on_element(xml, "name=\"sensor_bot_arm_link_imu_noisy_orientation\"",
                                "refname", "sensor_bot_base_link");
    });
}

} // namespace
