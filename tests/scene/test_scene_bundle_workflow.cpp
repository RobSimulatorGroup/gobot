/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#endif

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/sha256.hpp"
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
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/physics_material_3d.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_bundle_workflow.hpp"
#include "gobot/scene/scene_descriptor.hpp"
#include "gobot/scene/scene_initializer.hpp"

namespace {

using namespace gobot;

int ExtractExitCode(int raw_status) {
#ifdef _WIN32
    return raw_status;
#else
    if (WIFEXITED(raw_status)) {
        return WEXITSTATUS(raw_status);
    }
    return raw_status;
#endif
}

struct WorkflowTempProject {
    std::filesystem::path dir;
    ProjectSettings settings;

    explicit WorkflowTempProject(const std::string& tag) {
        dir = std::filesystem::temp_directory_path() / ("gobot_s44a_" + tag);
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        EXPECT_TRUE(settings.SetProjectPath(dir.string()));
        SceneInitializer::Init();
    }

    ~WorkflowTempProject() {
        SceneInitializer::Destroy();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::string ReadFileBytes(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    EXPECT_TRUE(ifs.is_open()) << "Failed to open " << path;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void WriteFileBytes(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << "Failed to write " << path;
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ASSERT_TRUE(ofs.good());
}

void SaveSceneTree(Node* root, const std::filesystem::path& fs_path) {
    std::filesystem::create_directories(fs_path.parent_path());
    auto packed = MakeRef<PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    ASSERT_TRUE(ResourceSaver::Save(packed, fs_path.string()));
}

ReadOnlySceneExportOptions DefaultTestExportOptions(bool with_mujoco = false) {
    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = true;
    opts.include_compiled_mujoco_artifact = with_mujoco;
    return opts;
}

SceneBundleVerifyOptions DefaultTestVerifyOptions(const std::string& against_project = {}) {
    SceneBundleVerifyOptions opts;
    opts.require_double_precision = true;
    opts.verify_sha256 = true;
    opts.against_project_dir = against_project;
    return opts;
}

SceneBundleDiffOptions DefaultTestDiffOptions() {
    SceneBundleDiffOptions opts;
    opts.require_double_precision = true;
    return opts;
}

std::string MakeMinimalValidPng1x1() {
    // Valid 1x1 RGBA PNG (67 bytes, precomputed valid CRC/zlib stream).
    static constexpr unsigned char kPngBytes[] = {
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
            0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
            0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
            0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41,
            0x54, 0x08, 0xd7, 0x63, 0xf8, 0xcf, 0xc0, 0x00,
            0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d,
            0xb0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
            0x44, 0xae, 0x42, 0x60, 0x82,
    };
    return std::string(reinterpret_cast<const char*>(kPngBytes), sizeof(kPngBytes));
}

std::string MakeMinimalValidGltfBin(float scale = 0.05f) {
    // 3 vertices (float32 x 3 = 36 bytes) + 3 uint16 indices (6 bytes) + 2 bytes pad = 44 bytes.
    const float verts[9] = {0.0f, 0.0f, 0.0f, scale, 0.0f, 0.0f, 0.0f, scale, 0.0f};
    const std::uint16_t idx[4] = {0, 1, 2, 0};
    std::string out(44, '\0');
    std::memcpy(out.data(), verts, sizeof(verts));
    std::memcpy(out.data() + 36, idx, sizeof(idx));
    return out;
}

std::string MakeMinimalValidGltfJson(const std::string& bin_uri) {
    Json doc = {
            {"asset", {{"version", "2.0"}}},
            {"scene", 0},
            {"scenes", Json::array({{{"nodes", Json::array({0})}}})},
            {"nodes", Json::array({{{"mesh", 0}}})},
            {"meshes", Json::array({{{"primitives", Json::array({{{"attributes", {{"POSITION", 0}}}, {"indices", 1}}})}}})},
            {"buffers", Json::array({{{"uri", bin_uri}, {"byteLength", 44}}})},
            {"bufferViews", Json::array({
                    {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 36}, {"target", 34962}},
                    {{"buffer", 0}, {"byteOffset", 36}, {"byteLength", 6}, {"target", 34963}},
            })},
            {"accessors", Json::array({
                    {{"bufferView", 0}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"},
                     {"min", Json::array({0.0, 0.0, 0.0})}, {"max", Json::array({0.1, 0.1, 0.0})}},
                    {{"bufferView", 1}, {"componentType", 5123}, {"count", 3}, {"type", "SCALAR"}},
            })},
    };
    return doc.dump(2) + "\n";
}

std::string MakeMinimalObjWithMtl(const std::string& mtl_name, double scale = 0.05) {
    std::ostringstream oss;
    oss << "mtllib " << mtl_name << "\n"
        << "v 0 0 0\n"
        << "v " << scale << " 0 0\n"
        << "v 0 " << scale << " 0\n"
        << "v 0 0 " << scale << "\n"
        << "f 1 3 2\n"
        << "f 1 2 4\n"
        << "f 2 3 4\n"
        << "f 3 1 4\n";
    return oss.str();
}

std::string MakeMinimalAsciiStl(double scale = 0.04) {
    std::ostringstream oss;
    oss << "solid tetra\n"
        << "  facet normal 0 0 -1\n    outer loop\n"
        << "      vertex 0 0 0\n      vertex 0 " << scale << " 0\n      vertex " << scale << " 0 0\n"
        << "    endloop\n  endfacet\n"
        << "  facet normal 0 -1 0\n    outer loop\n"
        << "      vertex 0 0 0\n      vertex " << scale << " 0 0\n      vertex 0 0 " << scale << "\n"
        << "    endloop\n  endfacet\n"
        << "  facet normal 1 1 1\n    outer loop\n"
        << "      vertex " << scale << " 0 0\n      vertex 0 " << scale << " 0\n      vertex 0 0 " << scale << "\n"
        << "    endloop\n  endfacet\n"
        << "  facet normal -1 0 0\n    outer loop\n"
        << "      vertex 0 " << scale << " 0\n      vertex 0 0 0\n      vertex 0 0 " << scale << "\n"
        << "    endloop\n  endfacet\n"
        << "endsolid tetra\n";
    return oss.str();
}

void BuildToolScene(const std::filesystem::path& path,
                    const std::string& root_name,
                    const std::string& pad_name,
                    double pad_peel_nm = 4.0,
                    double palm_mass = 0.4,
                    const std::string& external_mesh_res_path = {},
                    const std::string& external_phys_mat_res_path = {}) {
    auto* tool = Object::New<Robot3D>();
    tool->SetName(root_name);
    tool->SetStableId("tool_root");

    auto* palm = Object::New<Link3D>();
    palm->SetName("palm");
    palm->SetStableId("palm_link");
    palm->SetHasInertial(true);
    palm->SetMass(static_cast<RealType>(palm_mass));
    palm->SetInertiaDiagonal(Vector3{0.002, 0.002, 0.002});

    auto* palm_col = Object::New<CollisionShape3D>();
    palm_col->SetName("palm_col");
    palm_col->SetStableId("palm_col");
    if (!external_mesh_res_path.empty()) {
        Ref<Mesh> loaded_mesh = dynamic_pointer_cast<Mesh>(
                ResourceLoader::Load(external_mesh_res_path, "Mesh", ResourceFormatLoader::CacheMode::Replace));
        if (loaded_mesh.IsValid()) {
            auto mesh_shape = MakeRef<ConvexMeshShape3D>();
            mesh_shape->SetMesh(loaded_mesh);
            palm_col->SetShape(mesh_shape);
        } else {
            auto box = MakeRef<BoxShape3D>();
            box->SetSize(Vector3{0.08, 0.08, 0.04});
            palm_col->SetShape(box);
        }
    } else {
        auto box = MakeRef<BoxShape3D>();
        box->SetSize(Vector3{0.08, 0.08, 0.04});
        palm_col->SetShape(box);
    }
    if (!external_phys_mat_res_path.empty()) {
        Ref<PhysicsMaterial3D> loaded_mat = dynamic_pointer_cast<PhysicsMaterial3D>(
                ResourceLoader::Load(external_phys_mat_res_path, "PhysicsMaterial3D",
                                     ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(loaded_mat.IsValid());
        palm_col->SetPhysicsMaterial(loaded_mat);
    }
    palm->AddChild(palm_col);

    auto* pad = Object::New<AttachmentPad3D>();
    pad->SetName(pad_name);
    pad->SetStableId("main_pad");
    pad->SetPosition(Vector3{0.0, 0.0, -0.05});
    pad->SetMechanism(AttachmentPadMechanism::Vacuum);
    pad->SetConstraintType(AttachmentPadConstraintType::Weld);
    pad->SetPadNormal(Vector3{0.0, 0.0, -1.0});
    pad->SetPadRadius(0.03);
    pad->SetContactPointOffsets({
            Vector3{-0.015, -0.015, 0.0},
            Vector3{0.015, -0.015, 0.0},
            Vector3{0.0, 0.015, 0.0},
    });
    pad->SetMaxNormalTensionN(80.0);
    pad->SetMaxTangentialShearN(40.0);
    pad->SetMaxPeelMomentNm(pad_peel_nm);
    pad->SetMaxTwistMomentNm(4.0);
    pad->SetOverloadBreakTimeS(0.05);
    palm->AddChild(pad);

    tool->AddChild(palm);
    SaveSceneTree(tool, path);
    Object::Delete(tool);
}

struct ModularProjectVariant {
    std::string robot_name{"ArmSystem"};
    std::string base_link_name{"base_link"};
    std::string arm_link_name{"arm_link"};
    std::string joint_name{"shoulder_joint"};
    std::string tool_scene_res{"res://tools/tool_v1.jscn"};
    std::string tool_instance_name{"EndEffector"};
    std::string pad_name{"suction_pad"};
    std::string cargo_name{"CargoBox"};
    double arm_mass{1.0};
    double cargo_mass{1.2};
    Vector3 cargo_pos{0.4, 0.0, 0.5};
    double pad_peel_nm{4.0};
    double camera_fov_deg{60.0};
    double fixed_dt{0.002};
    bool include_extra_obstacle{false};
    bool omit_cargo_stable_id{false};
    bool include_static_box{true};
    std::string cargo_semantic_label{"payload"};
};

std::string BuildModularSceneVariant(WorkflowTempProject& project,
                                     const std::string& rel_scene_path,
                                     const ModularProjectVariant& v) {
    // Save robot scene.
    auto* robot = Object::New<Robot3D>();
    robot->SetName(v.robot_name);
    robot->SetStableId("arm_robot_id");

    auto* base = Object::New<Link3D>();
    base->SetName(v.base_link_name);
    base->SetStableId("base_link_id");
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(4.0));
    base->SetInertiaDiagonal(Vector3{0.05, 0.05, 0.05});
    auto* base_col = Object::New<CollisionShape3D>();
    base_col->SetName("base_col");
    base_col->SetStableId("base_col_id");
    auto base_box = MakeRef<BoxShape3D>();
    base_box->SetSize(Vector3{0.2, 0.2, 0.2});
    base_col->SetShape(base_box);
    base->AddChild(base_col);

    auto* joint = Object::New<Joint3D>();
    joint->SetName(v.joint_name);
    joint->SetStableId("shoulder_joint_id");
    joint->SetJointType(JointType::Revolute);
    joint->SetAxis(Vector3{0.0, 1.0, 0.0});
    joint->SetLowerLimit(static_cast<RealType>(-1.5));
    joint->SetUpperLimit(static_cast<RealType>(1.5));
    joint->SetInitialPosition(static_cast<RealType>(0.25));
    joint->SetPosition(Vector3{0.0, 0.0, 0.2});

    auto* arm = Object::New<Link3D>();
    arm->SetName(v.arm_link_name);
    arm->SetStableId("arm_link_id");
    arm->SetHasInertial(true);
    arm->SetMass(static_cast<RealType>(v.arm_mass));
    arm->SetInertiaDiagonal(Vector3{0.01, 0.01, 0.01});
    auto* arm_col = Object::New<CollisionShape3D>();
    arm_col->SetName("arm_col");
    arm_col->SetStableId("arm_col_id");
    auto arm_box = MakeRef<BoxShape3D>();
    arm_box->SetSize(Vector3{0.08, 0.08, 0.3});
    arm_col->SetShape(arm_box);
    arm->AddChild(arm_col);

    auto* cam = Object::New<Camera3D>();
    cam->SetName("wrist_cam");
    cam->SetStableId("wrist_cam_id");
    cam->SetPosition(Vector3{0.05, 0.0, 0.1});
    cam->SetImageWidth(640);
    cam->SetImageHeight(480);
    cam->SetFovy(static_cast<RealType>(v.camera_fov_deg));
    arm->AddChild(cam);

    auto* mount = Object::New<Joint3D>();
    mount->SetName("tool_mount");
    mount->SetStableId("tool_mount_id");
    mount->SetJointType(JointType::Fixed);
    mount->SetPosition(Vector3{0.0, 0.0, 0.2});

    Ref<PackedScene> tool_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(v.tool_scene_res, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    EXPECT_TRUE(tool_scene.IsValid());
    Node* tool_inst = tool_scene->Instantiate();
    EXPECT_NE(tool_inst, nullptr);
    tool_inst->SetName(v.tool_instance_name);
    tool_inst->SetSceneInstance(tool_scene);
    EXPECT_TRUE(tool_inst->SetPropertyOverride(
            NodePath("."), "stable_id", Variant(std::string("mounted_tool_id"))));
    mount->AddChild(tool_inst);

    arm->AddChild(mount);
    joint->AddChild(arm);
    base->AddChild(joint);
    robot->AddChild(base);

    const std::filesystem::path robot_fs = project.dir / "robots" / "arm_robot.jscn";
    SaveSceneTree(robot, robot_fs);
    Object::Delete(robot);

    // Save world scene.
    auto* world = Object::New<Node3D>();
    world->SetName("World");

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(static_cast<RealType>(v.fixed_dt));
    world->AddChild(ps);

    Ref<PackedScene> loaded_robot = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load("res://robots/arm_robot.jscn", "PackedScene",
                                 ResourceFormatLoader::CacheMode::Replace));
    EXPECT_TRUE(loaded_robot.IsValid());
    Node* robot_inst = loaded_robot->Instantiate();
    EXPECT_NE(robot_inst, nullptr);
    robot_inst->SetName(v.robot_name);
    robot_inst->SetSceneInstance(loaded_robot);
    EXPECT_TRUE(robot_inst->SetPropertyOverride(
            NodePath("."), "stable_id", Variant(std::string("station_arm"))));
    world->AddChild(robot_inst);

    auto* cargo = Object::New<RigidBody3D>();
    cargo->SetName(v.cargo_name);
    if (!v.omit_cargo_stable_id) {
        cargo->SetStableId("cargo_01");
    }
    cargo->SetSemanticLabel(v.cargo_semantic_label);
    cargo->SetPosition(v.cargo_pos);
    cargo->SetMass(static_cast<RealType>(v.cargo_mass));
    auto* cargo_col = Object::New<CollisionShape3D>();
    cargo_col->SetName("cargo_col");
    if (!v.omit_cargo_stable_id) {
        cargo_col->SetStableId("cargo_01_col");
    }
    auto cbox = MakeRef<BoxShape3D>();
    cbox->SetSize(Vector3{0.2, 0.2, 0.2});
    cargo_col->SetShape(cbox);
    cargo->AddChild(cargo_col);
    world->AddChild(cargo);

    if (v.include_static_box) {
        auto* table_col = Object::New<CollisionShape3D>();
        table_col->SetName("work_table");
        table_col->SetStableId("work_table_id");
        table_col->SetPosition(Vector3{0.4, 0.0, 0.2});
        auto tbox = MakeRef<BoxShape3D>();
        tbox->SetSize(Vector3{0.8, 0.8, 0.05});
        table_col->SetShape(tbox);
        world->AddChild(table_col);
    }

    if (v.include_extra_obstacle) {
        auto* extra = Object::New<CollisionShape3D>();
        extra->SetName("guard_post");
        extra->SetStableId("guard_post_id");
        extra->SetPosition(Vector3{0.9, 0.3, 0.5});
        auto ebox = MakeRef<BoxShape3D>();
        ebox->SetSize(Vector3{0.1, 0.1, 0.5});
        extra->SetShape(ebox);
        world->AddChild(extra);
    }

    const std::filesystem::path world_fs = project.dir / rel_scene_path;
    SaveSceneTree(world, world_fs);
    Object::Delete(world);
    return "res://" + rel_scene_path;
}

TEST(TestSceneBundleWorkflow, validate_zero_write_and_authored_stable_id_gate) {
    WorkflowTempProject project("validate_gate");
    ProjectSettings::Scope scope(&project.settings);

    BuildToolScene(project.dir / "tools" / "tool_v1.jscn", "EndEffector", "suction_pad");
    ModularProjectVariant v;
    v.omit_cargo_stable_id = true;
    const std::string scene_res = BuildModularSceneVariant(project, "worlds/station.jscn", v);

    // 1. Standard validate passes and reports PathFallback entities without writing any files.
    ReadOnlySceneExportOptions opts = DefaultTestExportOptions();
    const SceneValidationReport vr = SceneBundleWorkflow::ValidateSceneFromPath(scene_res, opts);
    ASSERT_TRUE(vr.ok) << vr.error;
    EXPECT_EQ(vr.robot_count, 2u); // ArmSystem + standalone CargoBox
    EXPECT_EQ(vr.camera_count, 1u);
    EXPECT_EQ(vr.attachment_pad_count, 1u);
    EXPECT_EQ(vr.referenced_scene_count, 3u);
    EXPECT_FALSE(vr.path_fallback_entity_paths.empty());

    // 2. Strict authored stable_id gate fails closed on PathFallback entities.
    opts.require_authored_stable_ids = true;
    const SceneValidationReport strict_fail = SceneBundleWorkflow::ValidateSceneFromPath(scene_res, opts);
    EXPECT_FALSE(strict_fail.ok);
    EXPECT_EQ(strict_fail.error_code, ReadOnlySceneExportErrorCode::PathFallbackIdentityNotAllowed);

    // 3. Authoring stable_ids makes strict gate pass.
    v.omit_cargo_stable_id = false;
    const std::string strict_scene_res = BuildModularSceneVariant(project, "worlds/station_strict.jscn", v);
    const SceneValidationReport strict_ok = SceneBundleWorkflow::ValidateSceneFromPath(strict_scene_res, opts);
    ASSERT_TRUE(strict_ok.ok) << strict_ok.error;
    EXPECT_TRUE(strict_ok.path_fallback_entity_paths.empty());
}

TEST(TestSceneBundleWorkflow, verify_bundle_full_resource_staleness_p1_1) {
    WorkflowTempProject project("staleness_p1_1");
    ProjectSettings::Scope scope(&project.settings);

    // Author external mesh + companion .mtl + texture + external PhysicsMaterial3D .jres + .stl + .gltf/.bin.
    const std::filesystem::path obj_path = project.dir / "assets" / "meshes" / "palm.obj";
    const std::filesystem::path mtl_path = project.dir / "assets" / "meshes" / "palm.mtl";
    const std::filesystem::path tex_path = project.dir / "assets" / "meshes" / "palm_albedo.png";
    const std::filesystem::path stl_path = project.dir / "assets" / "meshes" / "bracket.stl";
    const std::filesystem::path gltf_path = project.dir / "assets" / "meshes" / "sensor_pod.gltf";
    const std::filesystem::path bin_path = project.dir / "assets" / "meshes" / "sensor_pod.bin";
    const std::filesystem::path phys_mat_path = project.dir / "assets" / "materials" / "rubber.jres";

    WriteFileBytes(tex_path, MakeMinimalValidPng1x1());
    WriteFileBytes(mtl_path, "newmtl palm_mat\nKd 0.8 0.8 0.8\nmap_Kd palm_albedo.png\n");
    WriteFileBytes(obj_path, MakeMinimalObjWithMtl("palm.mtl", 0.05));
    WriteFileBytes(stl_path, MakeMinimalAsciiStl(0.04));
    WriteFileBytes(bin_path, MakeMinimalValidGltfBin(0.05f));
    WriteFileBytes(gltf_path, MakeMinimalValidGltfJson("sensor_pod.bin"));

    auto phys_mat = MakeRef<PhysicsMaterial3D>();
    phys_mat->SetSlidingFriction(static_cast<RealType>(1.1));
    std::filesystem::create_directories(phys_mat_path.parent_path());
    ASSERT_TRUE(ResourceSaver::Save(phys_mat, phys_mat_path.string()));

    // Build tool referencing external OBJ (if Assimp available) and external .jres PhysicsMaterial3D.
    BuildToolScene(project.dir / "tools" / "tool_v1.jscn",
                   "EndEffector",
                   "suction_pad",
                   4.0,
                   0.4,
                   "res://assets/meshes/palm.obj",
                   "res://assets/materials/rubber.jres");

    // Also explicitly attach .obj, .stl, and .gltf into tool_v1.jscn __EXT_RESOURCES__ so P1-1
    // coverage is deterministic regardless of optional Assimp build flags.
    {
        const std::filesystem::path tool_fs = project.dir / "tools" / "tool_v1.jscn";
        Json tool_doc = Json::parse(ReadFileBytes(tool_fs));
        ASSERT_TRUE(tool_doc.contains("__EXT_RESOURCES__") && tool_doc["__EXT_RESOURCES__"].is_array());
        auto ensure_ext = [&](const std::string& id, const std::string& path, const std::string& type) {
            for (const auto& entry : tool_doc["__EXT_RESOURCES__"]) {
                if (entry.value("__PATH__", std::string{}) == path) {
                    return;
                }
            }
            tool_doc["__EXT_RESOURCES__"].push_back(Json{
                    {"__ID__", id},
                    {"__PATH__", path},
                    {"__TYPE__", type},
            });
        };
        ensure_ext("ext_obj", "res://assets/meshes/palm.obj", "ArrayMesh");
        ensure_ext("ext_stl", "res://assets/meshes/bracket.stl", "ArrayMesh");
        ensure_ext("ext_gltf", "res://assets/meshes/sensor_pod.gltf", "ArrayMesh");
        WriteFileBytes(tool_fs, tool_doc.dump(4) + "\n");
    }

    ModularProjectVariant v;
    const std::string scene_res = BuildModularSceneVariant(project, "worlds/station.jscn", v);

    const std::filesystem::path bundle_dir = project.dir / "out_bundle";
    const SceneBundleExportReport exp = SceneBundleWorkflow::ExportSceneBundleFromPath(
            scene_res, bundle_dir.string(), DefaultTestExportOptions());
    ASSERT_TRUE(exp.ok) << exp.error;
    EXPECT_EQ(exp.referenced_scene_count, 3u);
    EXPECT_GE(exp.referenced_resource_count, 7u); // obj + mtl + png + stl + gltf + bin + jres

    // Baseline verification against live project passes.
    const SceneBundleVerifyReport fresh = SceneBundleWorkflow::VerifySceneBundle(
            bundle_dir.string(), DefaultTestVerifyOptions(project.dir.string()));
    ASSERT_TRUE(fresh.ok) << fresh.error;
    EXPECT_FALSE(fresh.stale);
    EXPECT_EQ(fresh.checked_scene_count, 3u);
    EXPECT_GE(fresh.checked_resource_count, 7u);

    auto expect_stale_on_mutation = [&](const std::filesystem::path& file_to_mutate,
                                        const std::string& new_content,
                                        const std::string& expected_kind,
                                        const std::string& expected_path_substr) {
        const std::string orig = ReadFileBytes(file_to_mutate);
        WriteFileBytes(file_to_mutate, new_content);
        const SceneBundleVerifyReport rep = SceneBundleWorkflow::VerifySceneBundle(
                bundle_dir.string(), DefaultTestVerifyOptions(project.dir.string()));
        EXPECT_FALSE(rep.ok);
        EXPECT_TRUE(rep.stale);
        EXPECT_EQ(rep.error_code, "stale_bundle");
        bool matched = false;
        for (const auto& s : rep.stale_dependencies) {
            if (s.kind == expected_kind && s.reason == "modified" &&
                s.path.find(expected_path_substr) != std::string::npos) {
                matched = true;
            }
        }
        EXPECT_TRUE(matched) << "Expected stale dependency containing '" << expected_path_substr << "'";
        WriteFileBytes(file_to_mutate, orig);
    };

    // Mutate ONLY .stl collision mesh (no .jscn modified) -> MUST flag stale_bundle!
    expect_stale_on_mutation(stl_path, MakeMinimalAsciiStl(0.09), "resource", "bracket.stl");
    // Mutate ONLY .obj mesh -> MUST flag stale_bundle!
    expect_stale_on_mutation(obj_path, MakeMinimalObjWithMtl("palm.mtl", 0.08), "resource", "palm.obj");
    // Mutate ONLY .mtl material sidecar -> MUST flag stale_bundle!
    expect_stale_on_mutation(mtl_path, "newmtl palm_mat\nKd 0.1 0.2 0.3\nmap_Kd palm_albedo.png\n",
                             "resource", "palm.mtl");
    // Mutate ONLY texture referenced by .mtl -> MUST flag stale_bundle!
    expect_stale_on_mutation(tex_path, MakeMinimalValidPng1x1() + " ", "resource", "palm_albedo.png");
    // Mutate ONLY external .jres PhysicsMaterial3D -> MUST flag stale_bundle!
    expect_stale_on_mutation(phys_mat_path, ReadFileBytes(phys_mat_path) + "\n", "resource", "rubber.jres");
    // Mutate ONLY .gltf external .bin buffer -> MUST flag stale_bundle!
    expect_stale_on_mutation(bin_path, MakeMinimalValidGltfBin(0.09f), "resource", "sensor_pod.bin");
    // Mutate sub-scene .jscn -> MUST flag stale_bundle (kind=scene)!
    expect_stale_on_mutation(project.dir / "tools" / "tool_v1.jscn",
                             ReadFileBytes(project.dir / "tools" / "tool_v1.jscn") + " ",
                             "scene", "tool_v1.jscn");

    // Restoring everything passes again.
    const SceneBundleVerifyReport restored = SceneBundleWorkflow::VerifySceneBundle(
            bundle_dir.string(), DefaultTestVerifyOptions(project.dir.string()));
    ASSERT_TRUE(restored.ok) << restored.error;

    // Deleting an external resource referenced by the scene MUST fail closed as stale_bundle (missing).
    const std::string saved_stl = ReadFileBytes(stl_path);
    std::filesystem::remove(stl_path);
    const SceneBundleVerifyReport missing_res = SceneBundleWorkflow::VerifySceneBundle(
            bundle_dir.string(), DefaultTestVerifyOptions(project.dir.string()));
    EXPECT_FALSE(missing_res.ok);
    EXPECT_TRUE(missing_res.stale);
    EXPECT_EQ(missing_res.error_code, "stale_bundle");
    WriteFileBytes(stl_path, saved_stl);

    // Simulate legacy S4.2 bundle (no provenance.referenced_resources) -> MUST fail closed when
    // external resources exist in the live project.
    const std::filesystem::path legacy_dir = project.dir / "legacy_bundle";
    std::filesystem::copy(bundle_dir, legacy_dir, std::filesystem::copy_options::recursive);
    {
        Json desc = Json::parse(ReadFileBytes(legacy_dir / "scene_descriptor.v1.json"));
        desc["provenance"].erase("referenced_resources");
        const std::string new_desc = desc.dump(2) + "\n";
        WriteFileBytes(legacy_dir / "scene_descriptor.v1.json", new_desc);
        const std::string new_desc_sha = Sha256Hex(new_desc);

        Json manifest = Json::parse(ReadFileBytes(legacy_dir / "manifest.json"));
        manifest["descriptor_sha256"] = new_desc_sha;
        for (auto& f : manifest["files"]) {
            if (f["relpath"] == "scene_descriptor.v1.json") {
                f["sha256"] = new_desc_sha;
                f["bytes"] = static_cast<std::uint64_t>(new_desc.size());
            }
        }
        const std::string new_manifest = manifest.dump(2) + "\n";
        WriteFileBytes(legacy_dir / "manifest.json", new_manifest);

        std::map<std::string, std::string> shas;
        shas["manifest.json"] = Sha256Hex(new_manifest);
        for (const auto& f : manifest["files"]) {
            shas[f["relpath"].get<std::string>()] = f["sha256"].get<std::string>();
        }
        std::ostringstream sha_out;
        for (const auto& [rel, sha] : shas) {
            sha_out << sha << "  " << rel << "\n";
        }
        WriteFileBytes(legacy_dir / "manifest.sha256", sha_out.str());
    }
    const SceneBundleVerifyReport legacy_rep = SceneBundleWorkflow::VerifySceneBundle(
            legacy_dir.string(), DefaultTestVerifyOptions(project.dir.string()));
    EXPECT_FALSE(legacy_rep.ok);
    EXPECT_TRUE(legacy_rep.stale);
    EXPECT_EQ(legacy_rep.error_code, "stale_bundle");
    ASSERT_FALSE(legacy_rep.stale_dependencies.empty());
    EXPECT_EQ(legacy_rep.stale_dependencies.front().reason, "missing_resource_provenance");

    // Tampering with bundle file triggers integrity_mismatch (not stale).
    WriteFileBytes(bundle_dir / "scene_descriptor.v1.json",
                   ReadFileBytes(bundle_dir / "scene_descriptor.v1.json") + " ");
    const SceneBundleVerifyReport tampered = SceneBundleWorkflow::VerifySceneBundle(
            bundle_dir.string(), DefaultTestVerifyOptions());
    EXPECT_FALSE(tampered.ok);
    EXPECT_FALSE(tampered.stale);
    EXPECT_EQ(tampered.error_code, "integrity_mismatch");
}

TEST(TestSceneBundleWorkflow, diff_bundles_instance_scoped_stable_id_semantics_p1_2) {
    WorkflowTempProject project("diff_p1_2");
    ProjectSettings::Scope scope(&project.settings);

    BuildToolScene(project.dir / "tools" / "tool_v1.jscn", "EndEffector", "suction_pad", 4.0, 0.4);
    BuildToolScene(project.dir / "tools" / "tool_v2.jscn", "AltEffector", "alt_pad", 6.0, 0.7);

    ModularProjectVariant base_v;
    const std::string base_scene = BuildModularSceneVariant(project, "worlds/base.jscn", base_v);
    const std::filesystem::path b_base = project.dir / "b_base";
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
            base_scene, b_base.string(), DefaultTestExportOptions()).ok);

    // 1. Pure Rename (robot, link, joint, tool pad, cargo) -> ZERO physics changes, ZERO moves, NOT breaking!
    BuildToolScene(project.dir / "tools" / "tool_v1.jscn", "EndEffector", "vacuum_pad_renamed", 4.0, 0.4);
    ModularProjectVariant rename_v = base_v;
    rename_v.robot_name = "ArmSystemRenamed";
    rename_v.base_link_name = "chassis_link_renamed";
    rename_v.arm_link_name = "forearm_link_renamed";
    rename_v.joint_name = "pitch_joint_renamed";
    rename_v.cargo_name = "CargoBoxRenamed";
    const std::string rename_scene = BuildModularSceneVariant(project, "worlds/renamed.jscn", rename_v);
    const std::filesystem::path b_renamed = project.dir / "b_renamed";
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
            rename_scene, b_renamed.string(), DefaultTestExportOptions()).ok);

    const SceneBundleDiffReport d_rename = SceneBundleWorkflow::DiffSceneBundles(
            b_base.string(), b_renamed.string(), DefaultTestDiffOptions());
    ASSERT_TRUE(d_rename.ok) << d_rename.error;
    EXPECT_GT(d_rename.renamed_count, 0u);
    EXPECT_EQ(d_rename.moved_count, 0u);
    EXPECT_EQ(d_rename.physics_changed_count, 0u);
    EXPECT_EQ(d_rename.instance_replaced_count, 0u);
    EXPECT_EQ(d_rename.added_count, 0u);
    EXPECT_EQ(d_rename.removed_count, 0u);
    EXPECT_FALSE(d_rename.initial_state_changed);
    EXPECT_FALSE(d_rename.has_breaking_changes);

    // Restore original tool_v1.jscn for subsequent comparisons.
    BuildToolScene(project.dir / "tools" / "tool_v1.jscn", "EndEffector", "suction_pad", 4.0, 0.4);

    // 2. Node Move (cargo translated by +0.05m) -> moved_count > 0, breaking=true.
    ModularProjectVariant moved_v = base_v;
    moved_v.cargo_pos = Vector3{0.45, 0.0, 0.5};
    const std::string moved_scene = BuildModularSceneVariant(project, "worlds/moved.jscn", moved_v);
    const std::filesystem::path b_moved = project.dir / "b_moved";
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
            moved_scene, b_moved.string(), DefaultTestExportOptions()).ok);

    const SceneBundleDiffReport d_moved = SceneBundleWorkflow::DiffSceneBundles(
            b_base.string(), b_moved.string(), DefaultTestDiffOptions());
    ASSERT_TRUE(d_moved.ok) << d_moved.error;
    EXPECT_GT(d_moved.moved_count, 0u);
    EXPECT_EQ(d_moved.physics_changed_count, 0u);
    EXPECT_TRUE(d_moved.has_breaking_changes);

    // 3. Physics parameter changes (arm mass, pad peel moment, camera FOV, PhysicsSettings dt).
    BuildToolScene(project.dir / "tools" / "tool_v1.jscn", "EndEffector", "suction_pad", 3.1, 0.4);
    ModularProjectVariant phys_v = base_v;
    phys_v.arm_mass = 1.75;
    phys_v.camera_fov_deg = 72.0;
    phys_v.fixed_dt = 0.004;
    const std::string phys_scene = BuildModularSceneVariant(project, "worlds/phys.jscn", phys_v);
    const std::filesystem::path b_phys = project.dir / "b_phys";
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
            phys_scene, b_phys.string(), DefaultTestExportOptions()).ok);

    const SceneBundleDiffReport d_phys = SceneBundleWorkflow::DiffSceneBundles(
            b_base.string(), b_phys.string(), DefaultTestDiffOptions());
    ASSERT_TRUE(d_phys.ok) << d_phys.error;
    EXPECT_GE(d_phys.physics_changed_count, 3u); // arm link + pad + camera
    EXPECT_TRUE(d_phys.physics_settings_changed);
    EXPECT_TRUE(d_phys.has_breaking_changes);

    // Restore original tool_v1.jscn.
    BuildToolScene(project.dir / "tools" / "tool_v1.jscn", "EndEffector", "suction_pad", 4.0, 0.4);

    // 4. Mounted Instance Replacement (tool_v1.jscn -> tool_v2.jscn).
    ModularProjectVariant swap_v = base_v;
    swap_v.tool_scene_res = "res://tools/tool_v2.jscn";
    swap_v.tool_instance_name = "AltEffector";
    const std::string swap_scene = BuildModularSceneVariant(project, "worlds/swapped.jscn", swap_v);
    const std::filesystem::path b_swap = project.dir / "b_swap";
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
            swap_scene, b_swap.string(), DefaultTestExportOptions()).ok);

    const SceneBundleDiffReport d_swap = SceneBundleWorkflow::DiffSceneBundles(
            b_base.string(), b_swap.string(), DefaultTestDiffOptions());
    ASSERT_TRUE(d_swap.ok) << d_swap.error;
    EXPECT_GE(d_swap.instance_replaced_count, 1u);
    ASSERT_FALSE(d_swap.instance_replacements.empty());
    EXPECT_EQ(d_swap.instance_replacements.front().before_source_scene, "res://tools/tool_v1.jscn");
    EXPECT_EQ(d_swap.instance_replacements.front().after_source_scene, "res://tools/tool_v2.jscn");
    EXPECT_TRUE(d_swap.has_breaking_changes);

    // 5. Add vs Remove entities.
    ModularProjectVariant add_v = base_v;
    add_v.include_extra_obstacle = true;
    const std::string add_scene = BuildModularSceneVariant(project, "worlds/added.jscn", add_v);
    const std::filesystem::path b_add = project.dir / "b_add";
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
            add_scene, b_add.string(), DefaultTestExportOptions()).ok);
    const SceneBundleDiffReport d_add = SceneBundleWorkflow::DiffSceneBundles(
            b_base.string(), b_add.string(), DefaultTestDiffOptions());
    ASSERT_TRUE(d_add.ok) << d_add.error;
    EXPECT_EQ(d_add.added_count, 1u);
    EXPECT_EQ(d_add.removed_count, 0u);
    EXPECT_FALSE(d_add.has_breaking_changes);

    ModularProjectVariant rem_v = base_v;
    rem_v.include_static_box = false;
    const std::string rem_scene = BuildModularSceneVariant(project, "worlds/removed.jscn", rem_v);
    const std::filesystem::path b_rem = project.dir / "b_rem";
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
            rem_scene, b_rem.string(), DefaultTestExportOptions()).ok);
    const SceneBundleDiffReport d_rem = SceneBundleWorkflow::DiffSceneBundles(
            b_base.string(), b_rem.string(), DefaultTestDiffOptions());
    ASSERT_TRUE(d_rem.ok) << d_rem.error;
    EXPECT_EQ(d_rem.removed_count, 1u);
    EXPECT_TRUE(d_rem.has_breaking_changes);
}

TEST(TestSceneBundleWorkflow, single_authoritative_export_parity_p1_3) {
    WorkflowTempProject project("parity_p1_3");
    ProjectSettings::Scope scope(&project.settings);

    BuildToolScene(project.dir / "tools" / "tool_v1.jscn", "EndEffector", "suction_pad");
    ModularProjectVariant v;
    const std::string scene_res = BuildModularSceneVariant(project, "worlds/station.jscn", v);

    // Path A: C++ ExportSceneBundleFromPath.
    const std::filesystem::path b_path = project.dir / "b_path";
    const SceneBundleExportReport r_path = SceneBundleWorkflow::ExportSceneBundleFromPath(
            scene_res, b_path.string(), DefaultTestExportOptions());
    ASSERT_TRUE(r_path.ok) << r_path.error;

    // Path B: C++ ExportSceneBundleFromNode (Editor entry point).
    Ref<PackedScene> packed = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_res, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(packed.IsValid());
    Node* root = packed->Instantiate();
    ASSERT_NE(root, nullptr);
    const std::filesystem::path b_node = project.dir / "b_node";
    const SceneBundleExportReport r_node = SceneBundleWorkflow::ExportSceneBundleFromNode(
            root, scene_res, b_node.string(), DefaultTestExportOptions());
    Object::Delete(root);
    ASSERT_TRUE(r_node.ok) << r_node.error;

    EXPECT_EQ(r_path.descriptor_sha256, r_node.descriptor_sha256);
    EXPECT_EQ(ReadFileBytes(b_path / "scene_descriptor.v1.json"),
              ReadFileBytes(b_node / "scene_descriptor.v1.json"));
    EXPECT_EQ(ReadFileBytes(b_path / "manifest.json"),
              ReadFileBytes(b_node / "manifest.json"));
    EXPECT_EQ(ReadFileBytes(b_path / "manifest.sha256"),
              ReadFileBytes(b_node / "manifest.sha256"));

#ifdef GOBOT_SCENE_EXPORT_BIN
    // Path C: Headless CLI `gobot_scene_export export`.
    const std::filesystem::path b_cli = project.dir / "b_cli";
    const std::string cmd = std::string("\"") + GOBOT_SCENE_EXPORT_BIN + "\"" +
                      " export --project \"" + project.dir.string() + "\"" +
                      " --scene \"" + scene_res + "\"" +
                      " --out \"" + b_cli.string() + "\"";
    const int rc = ExtractExitCode(std::system((cmd + " >/dev/null 2>&1").c_str()));
    ASSERT_EQ(rc, 0);
    EXPECT_EQ(ReadFileBytes(b_path / "scene_descriptor.v1.json"),
              ReadFileBytes(b_cli / "scene_descriptor.v1.json"));
    EXPECT_EQ(ReadFileBytes(b_path / "manifest.json"),
              ReadFileBytes(b_cli / "manifest.json"));
    EXPECT_EQ(ReadFileBytes(b_path / "manifest.sha256"),
              ReadFileBytes(b_cli / "manifest.sha256"));
#endif
}

TEST(TestSceneBundleWorkflow, batch_catalog_failure_isolation_p2) {
    WorkflowTempProject project("batch_p2");
    ProjectSettings::Scope scope(&project.settings);

    BuildToolScene(project.dir / "tools" / "tool_v1.jscn", "EndEffector", "suction_pad");
    ModularProjectVariant v;
    const std::string s1 = BuildModularSceneVariant(project, "worlds/s1.jscn", v);
    const std::string s2 = BuildModularSceneVariant(project, "worlds/s2.jscn", v);
    const std::string s3 = BuildModularSceneVariant(project, "worlds/s3.jscn", v);

    // Pre-export a valid bundle for s2 BEFORE breaking s2, to verify P2 preserves prior valid bundles on failure.
    const std::filesystem::path b2 = project.dir / "bundles" / "s2";
    const SceneBundleExportReport s2_initial = SceneBundleWorkflow::ExportSceneBundleFromPath(
            s2, b2.string(), DefaultTestExportOptions());
    ASSERT_TRUE(s2_initial.ok) << s2_initial.error;
    const std::string s2_preserved_manifest = ReadFileBytes(b2 / "manifest.json");

    // Break s2 by referencing a nonexistent sub-scene in __EXT_RESOURCES__.
    const std::string s2_original_bytes = ReadFileBytes(project.dir / "worlds" / "s2.jscn");
    {
        Json s2_doc = Json::parse(s2_original_bytes);
        s2_doc["__EXT_RESOURCES__"].push_back(Json{
                {"__ID__", "broken_dep"},
                {"__PATH__", "res://tools/does_not_exist.jscn"},
                {"__TYPE__", "PackedScene"},
        });
        WriteFileBytes(project.dir / "worlds" / "s2.jscn", s2_doc.dump(2) + "\n");
    }

    const std::filesystem::path catalog_path = project.dir / "gobot_scene_catalog.v1.json";
    Json catalog = {
            {"schema_version", 1},
            {"project_root", "."},
            {"default_export_options", {
                    {"require_double_precision", true},
                    {"with_mujoco_artifact", false},
            }},
            {"scenes", Json::array({
                    {{"id", "scene_1"}, {"scene", s1}, {"bundle_dir", "bundles/s1"}},
                    {{"id", "scene_2_broken"}, {"scene", s2}, {"bundle_dir", "bundles/s2"}},
                    {{"id", "scene_3"}, {"scene", s3}, {"bundle_dir", "bundles/s3"}},
            })},
    };
    WriteFileBytes(catalog_path, catalog.dump(2) + "\n");

    // 1. Batch export: s1 and s3 MUST succeed; s2 fails cleanly; s2's existing valid bundle MUST stay intact!
    SceneCatalogBatchOptions b_opts;
    b_opts.mode = SceneCatalogBatchMode::Export;
    b_opts.overwrite_existing = true;
    const SceneCatalogBatchReport export_rep =
            SceneBundleWorkflow::RunSceneCatalogBatch(catalog_path.string(), b_opts);
    EXPECT_FALSE(export_rep.ok);
    EXPECT_FALSE(export_rep.catalog_error);
    EXPECT_EQ(export_rep.total_count, 3u);
    EXPECT_EQ(export_rep.passed_count, 2u);
    EXPECT_EQ(export_rep.failed_count, 1u);
    EXPECT_EQ(export_rep.results[0].status, "passed");
    EXPECT_EQ(export_rep.results[1].status, "failed");
    EXPECT_EQ(export_rep.results[1].error_code, "missing_dependency");
    EXPECT_EQ(export_rep.results[2].status, "passed");
    EXPECT_TRUE(std::filesystem::is_regular_file(project.dir / "bundles" / "s1" / "manifest.json"));
    EXPECT_TRUE(std::filesystem::is_regular_file(project.dir / "bundles" / "s3" / "manifest.json"));
    // Existing valid bundle for s2 was NOT corrupted or deleted!
    EXPECT_EQ(ReadFileBytes(b2 / "manifest.json"), s2_preserved_manifest);
    EXPECT_TRUE(SceneBundleWorkflow::VerifySceneBundle(b2.string(), DefaultTestVerifyOptions()).ok);

    // 2. Restore s2, re-run batch export -> 3/3 PASS, batch verify -> 3/3 PASS.
    WriteFileBytes(project.dir / "worlds" / "s2.jscn", s2_original_bytes);
    const SceneCatalogBatchReport export_ok =
            SceneBundleWorkflow::RunSceneCatalogBatch(catalog_path.string(), b_opts);
    ASSERT_TRUE(export_ok.ok) << export_ok.error;
    EXPECT_EQ(export_ok.passed_count, 3u);

    b_opts.mode = SceneCatalogBatchMode::Verify;
    const SceneCatalogBatchReport verify_ok =
            SceneBundleWorkflow::RunSceneCatalogBatch(catalog_path.string(), b_opts);
    ASSERT_TRUE(verify_ok.ok) << verify_ok.error;
    EXPECT_EQ(verify_ok.passed_count, 3u);

    // 3. Mutate s3 only -> batch verify isolates staleness to s3 while s1 & s2 remain passed.
    WriteFileBytes(project.dir / "worlds" / "s3.jscn",
                   ReadFileBytes(project.dir / "worlds" / "s3.jscn") + " ");
    const SceneCatalogBatchReport verify_stale =
            SceneBundleWorkflow::RunSceneCatalogBatch(catalog_path.string(), b_opts);
    EXPECT_FALSE(verify_stale.ok);
    EXPECT_EQ(verify_stale.passed_count, 2u);
    EXPECT_EQ(verify_stale.stale_count, 1u);
    EXPECT_EQ(verify_stale.failed_count, 0u);
    EXPECT_EQ(verify_stale.error_code, "stale_bundle");
    EXPECT_EQ(verify_stale.results[2].status, "stale");
}

#ifdef GOBOT_SCENE_EXPORT_BIN
TEST(TestSceneBundleWorkflow, cli_subcommands_exit_codes_and_pure_json_stdout) {
    WorkflowTempProject project("cli_subcmds");
    ProjectSettings::Scope scope(&project.settings);

    BuildToolScene(project.dir / "tools" / "tool_v1.jscn", "EndEffector", "suction_pad");
    ModularProjectVariant v1;
    const std::string s1 = BuildModularSceneVariant(project, "worlds/s1.jscn", v1);
    ModularProjectVariant v2 = v1;
    v2.cargo_pos = Vector3{0.55, 0.0, 0.5};
    const std::string s2 = BuildModularSceneVariant(project, "worlds/s2.jscn", v2);

    const std::string bin = std::string("\"") + GOBOT_SCENE_EXPORT_BIN + "\"";
    const std::filesystem::path out_json = project.dir / "cli_out.json";

    auto run_cli = [&](const std::string& args) -> std::pair<int, Json> {
        const std::string env_pfx =
#ifndef _WIN32
                "HOME=/proc ";
#else
                "";
#endif
        const std::string full = env_pfx + bin + " " + args + " >\"" + out_json.string() + "\" 2>/dev/null";
        const int rc = ExtractExitCode(std::system(full.c_str()));
        return {rc, Json::parse(ReadFileBytes(out_json))};
    };

    // validate -> exit 0
    {
        auto [rc, doc] = run_cli("validate --project \"" + project.dir.string() + "\" --scene \"" + s1 + "\"");
        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(doc.at("ok").get<bool>());
    }

    // export s1 and s2 -> exit 0
    const std::filesystem::path b1 = project.dir / "b1";
    const std::filesystem::path b2 = project.dir / "b2";
    {
        auto [rc, doc] = run_cli("export --project \"" + project.dir.string() + "\" --scene \"" + s1 +
                                 "\" --out \"" + b1.string() + "\"");
        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(doc.at("ok").get<bool>());
    }
    {
        auto [rc, doc] = run_cli("export --project \"" + project.dir.string() + "\" --scene \"" + s2 +
                                 "\" --out \"" + b2.string() + "\"");
        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(doc.at("ok").get<bool>());
    }

    // verify-bundle -> exit 0 fresh, exit 3 when stale
    {
        auto [rc, doc] = run_cli("verify-bundle --bundle \"" + b1.string() +
                                 "\" --against-project \"" + project.dir.string() + "\"");
        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(doc.at("ok").get<bool>());
        EXPECT_FALSE(doc.at("stale").get<bool>());
    }
    {
        const std::string orig = ReadFileBytes(project.dir / "tools" / "tool_v1.jscn");
        WriteFileBytes(project.dir / "tools" / "tool_v1.jscn", orig + " ");
        auto [rc, doc] = run_cli("verify-bundle --bundle \"" + b1.string() +
                                 "\" --against-project \"" + project.dir.string() + "\"");
        EXPECT_EQ(rc, 3);
        EXPECT_FALSE(doc.at("ok").get<bool>());
        EXPECT_TRUE(doc.at("stale").get<bool>());
        WriteFileBytes(project.dir / "tools" / "tool_v1.jscn", orig);
    }

    // diff-bundles --fail-on-breaking -> exit 4 on moved cargo, exit 0 on identical bundles
    {
        auto [rc, doc] = run_cli("diff-bundles --before \"" + b1.string() + "\" --after \"" + b2.string() +
                                 "\" --fail-on-breaking");
        EXPECT_EQ(rc, 4);
        EXPECT_TRUE(doc.at("ok").get<bool>());
        EXPECT_TRUE(doc.at("has_breaking_changes").get<bool>());
        EXPECT_GT(doc.at("moved_count").get<std::uint64_t>(), 0u);
    }
    {
        auto [rc, doc] = run_cli("diff-bundles --before \"" + b1.string() + "\" --after \"" + b1.string() +
                                 "\" --fail-on-breaking");
        EXPECT_EQ(rc, 0);
        EXPECT_FALSE(doc.at("has_changes").get<bool>());
    }

    // batch verify -> exit 0
    const std::filesystem::path cat_path = project.dir / "catalog.json";
    Json cat = {
            {"schema_version", 1},
            {"project_root", "."},
            {"default_export_options", {{"require_double_precision", true}}},
            {"scenes", Json::array({
                    {{"id", "s1"}, {"scene", s1}, {"bundle_dir", "b1"}},
                    {{"id", "s2"}, {"scene", s2}, {"bundle_dir", "b2"}},
            })},
    };
    WriteFileBytes(cat_path, cat.dump(2) + "\n");
    {
        auto [rc, doc] = run_cli("batch --catalog \"" + cat_path.string() + "\" --mode verify");
        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(doc.at("ok").get<bool>());
        EXPECT_EQ(doc.at("passed_count").get<std::uint64_t>(), 2u);
    }

    // Legacy --allow-f32 on export, validate, and batch export remains accepted for CLI compatibility
    // while always producing strict f64 bundles (allow_f32_preview=false).
    const std::filesystem::path b1_allow_f32 = project.dir / "b1_allow_f32";
    {
        auto [rc, doc] = run_cli("validate --project \"" + project.dir.string() + "\" --scene \"" + s1 +
                                 "\" --allow-f32");
        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(doc.at("ok").get<bool>());
        EXPECT_EQ(doc.at("build_real_precision").get<std::string>(), "f64");
        EXPECT_FALSE(doc.at("allow_f32_preview").get<bool>());
    }
    {
        auto [rc, doc] = run_cli("export --project \"" + project.dir.string() + "\" --scene \"" + s1 +
                                 "\" --out \"" + b1_allow_f32.string() + "\" --allow-f32");
        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(doc.at("ok").get<bool>());
        EXPECT_EQ(doc.at("build_real_precision").get<std::string>(), "f64");
        EXPECT_FALSE(doc.at("allow_f32_preview").get<bool>());

        const Json manifest = Json::parse(ReadFileBytes(b1_allow_f32 / "manifest.json"));
        EXPECT_EQ(manifest.at("build_real_precision").get<std::string>(), "f64");
        EXPECT_FALSE(manifest.at("allow_f32_preview").get<bool>());

        const Json desc = Json::parse(ReadFileBytes(b1_allow_f32 / "scene_descriptor.v1.json"));
        EXPECT_EQ(desc.at("provenance").at("build_real_precision").get<std::string>(), "f64");
        EXPECT_FALSE(desc.at("provenance").at("allow_f32_preview").get<bool>());
    }
    {
        auto [rc, doc] = run_cli("verify-bundle --bundle \"" + b1_allow_f32.string() +
                                 "\" --against-project \"" + project.dir.string() + "\"");
        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(doc.at("ok").get<bool>());
        EXPECT_EQ(doc.at("build_real_precision").get<std::string>(), "f64");
        EXPECT_FALSE(doc.at("allow_f32_preview").get<bool>());
    }
    const std::filesystem::path batch_allow_cat = project.dir / "catalog_allow_f32.json";
    Json allow_cat = {
            {"schema_version", 1},
            {"project_root", "."},
            {"default_export_options", {{"require_double_precision", true}}},
            {"scenes", Json::array({
                    {{"id", "s1"}, {"scene", s1}, {"bundle_dir", "b1_batch_allow_f32"}},
            })},
    };
    WriteFileBytes(batch_allow_cat, allow_cat.dump(2) + "\n");
    {
        auto [rc, doc] = run_cli("batch --catalog \"" + batch_allow_cat.string() +
                                 "\" --mode export --allow-f32");
        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(doc.at("ok").get<bool>());
        EXPECT_EQ(doc.at("passed_count").get<std::uint64_t>(), 1u);

        const std::filesystem::path batch_bundle = project.dir / "b1_batch_allow_f32";
        const Json manifest = Json::parse(ReadFileBytes(batch_bundle / "manifest.json"));
        EXPECT_EQ(manifest.at("build_real_precision").get<std::string>(), "f64");
        EXPECT_FALSE(manifest.at("allow_f32_preview").get<bool>());

        auto [vrc, vdoc] = run_cli("verify-bundle --bundle \"" + batch_bundle.string() +
                                   "\" --against-project \"" + project.dir.string() + "\"");
        EXPECT_EQ(vrc, 0);
        EXPECT_TRUE(vdoc.at("ok").get<bool>());
        EXPECT_FALSE(vdoc.at("allow_f32_preview").get<bool>());
    }
}
#endif

TEST(TestSceneBundleWorkflow, initial_self_contact_preflight_aggregates_respects_initial_state_and_ignores_support) {
    WorkflowTempProject project("initial_self_contact");

    // Build a generic dual-jaw articulated robot whose opposing jaw collision boxes overlap
    // by ~10 mm at initial_position=0.0 (producing multiple box-box contact points on one geom pair),
    // and separate cleanly at initial_position=0.5 rad. Also place a dynamic RigidBody3D cargo box
    // resting with ~3 mm overlap on a static support table so environment support contacts exist at t=0.
    auto build_scene = [&](double jaw_initial_pos, const std::string& filename) -> std::string {
        auto* root = Object::New<Node3D>();
        root->SetName("Workstation");

        auto* ps = Object::New<PhysicsSettings>();
        ps->SetName("PhysicsSettings");
        ps->SetFixedTimeStep(static_cast<RealType>(0.002));
        root->AddChild(ps);

        auto* robot = Object::New<Robot3D>();
        robot->SetName("dual_jaw_bot");
        robot->SetStableId("dual_jaw_bot");
        root->AddChild(robot);

        auto* base_link = Object::New<Link3D>();
        base_link->SetName("base_link");
        base_link->SetStableId("base_link");
        base_link->SetHasInertial(true);
        base_link->SetMass(static_cast<RealType>(5.0));
        base_link->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
        robot->AddChild(base_link);

        // Include a declared AttachmentPad3D on the robot to verify t=0 preflight preserves
        // scene-declared dynamic attachment pool capacity.
        auto* pad = Object::New<AttachmentPad3D>();
        pad->SetName("tool_pad");
        pad->SetStableId("tool_pad");
        pad->SetConstraintType(AttachmentPadConstraintType::Weld);
        base_link->AddChild(pad);

        auto add_jaw = [&](const std::string& side, double sign_x, double init_pos) {
            auto* j = Object::New<Joint3D>();
            j->SetName(side + "_jaw_joint");
            j->SetStableId(side + "_jaw_joint");
            j->SetJointType(JointType::Revolute);
            j->SetParentLink("base_link");
            j->SetChildLink(side + "_jaw_link");
            j->SetPosition(Vector3(sign_x * 0.05, 0.0, 0.50));
            j->SetAxis(Vector3(0.0, -sign_x, 0.0));
            j->SetLowerLimit(static_cast<RealType>(0.0));
            j->SetUpperLimit(static_cast<RealType>(2.0));
            j->SetJointReferencePosition(static_cast<RealType>(0.0));
            j->SetInitialPosition(static_cast<RealType>(init_pos));
            j->SetDriveMode(JointDriveMode::Position);
            j->SetDriveStiffness(static_cast<RealType>(20.0));
            j->SetDriveDamping(static_cast<RealType>(1.0));
            base_link->AddChild(j);

            auto* link = Object::New<Link3D>();
            link->SetName(side + "_jaw_link");
            link->SetStableId(side + "_jaw_link");
            link->SetHasInertial(true);
            link->SetMass(static_cast<RealType>(0.25));
            link->SetInertiaDiagonal(Vector3(0.001, 0.001, 0.001));
            j->AddChild(link);

            // At q=0, jaw_a spans x in [-0.005, 0.055] and jaw_b spans x in [-0.055, 0.005] -> 10 mm overlap!
            // Rotating outward by +0.5 rad separates the distal tips cleanly beyond contact.
            auto* col = Object::New<CollisionShape3D>();
            col->SetName(side + "_jaw_pad");
            col->SetStableId(side + "_jaw_pad");
            col->SetPosition(Vector3(-sign_x * 0.025, 0.0, -0.06));
            auto box = MakeRef<BoxShape3D>();
            box->SetSize(Vector3(0.06, 0.04, 0.04));
            col->SetShape(box);
            link->AddChild(col);
        };
        add_jaw("left", -1.0, jaw_initial_pos);
        add_jaw("right", 1.0, jaw_initial_pos);

        // Static support table + resting dynamic cargo RigidBody3D (3 mm support overlap — must NEVER be
        // misclassified as robot internal self-contact!).
        auto* table_col = Object::New<CollisionShape3D>();
        table_col->SetName("support_table");
        table_col->SetStableId("support_table");
        table_col->SetPosition(Vector3(1.0, 0.0, 0.40));
        auto table_box = MakeRef<BoxShape3D>();
        table_box->SetSize(Vector3(0.80, 0.80, 0.08));
        table_col->SetShape(table_box);
        root->AddChild(table_col);

        auto* cargo = Object::New<RigidBody3D>();
        cargo->SetName("cargo_box");
        cargo->SetStableId("cargo_box");
        cargo->SetPosition(Vector3(1.0, 0.0, 0.537)); // top of table=0.44, bottom of 0.20m cargo=0.437 -> 3 mm overlap
        cargo->SetHasInertial(true);
        cargo->SetMass(static_cast<RealType>(1.0));
        cargo->SetInertiaDiagonal(Vector3(0.01, 0.01, 0.01));
        auto* cargo_col = Object::New<CollisionShape3D>();
        cargo_col->SetName("cargo_collision");
        cargo_col->SetStableId("cargo_collision");
        auto cargo_box = MakeRef<BoxShape3D>();
        cargo_box->SetSize(Vector3(0.20, 0.20, 0.20));
        cargo_col->SetShape(cargo_box);
        cargo->AddChild(cargo_col);
        root->AddChild(cargo);

        SaveSceneTree(root, project.dir / filename);
        Object::Delete(root);
        return "res://" + filename;
    };

    const std::string overlapping_scene = build_scene(0.0, "overlapping_jaws.jscn");
    const std::string clean_scene = build_scene(0.5, "clean_jaws.jscn");

    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = true;
    opts.check_initial_self_contacts = true;
    opts.initial_self_contact_penetration_threshold_m = 0.001;
    opts.fail_on_initial_self_contact = false;

    // 1. Overlapping initial state (0.0 rad): Warning in v1 (does NOT block validate or export).
    const SceneValidationReport vr = SceneBundleWorkflow::ValidateSceneFromPath(overlapping_scene, opts);
    ASSERT_TRUE(vr.ok) << vr.error;
    const Json vr_json = SceneBundleWorkflow::ToJson(vr);
    ASSERT_TRUE(vr_json.contains("initial_self_contact_check"));

#ifdef GOBOT_HAS_MUJOCO
    EXPECT_TRUE(vr.initial_self_contact_check.executed);
    EXPECT_EQ(vr.initial_self_contact_check.status, "warning");
    EXPECT_EQ(vr.initial_self_contact_check.checked_robot_count, 1u);
    // Multi-point box-box contact aggregated to 1 geom pair; cargo-table support contact ignored!
    ASSERT_EQ(vr.initial_self_contact_check.pairs.size(), 1u);
    const InitialSelfContactPair& pair = vr.initial_self_contact_check.pairs.front();
    EXPECT_EQ(pair.robot_name, "dual_jaw_bot");
    EXPECT_NE(pair.robot_stable_id, 0u);
    EXPECT_FALSE(pair.robot_scene_path.empty());
    EXPECT_NE(pair.link_a_stable_id, 0u);
    EXPECT_NE(pair.link_b_stable_id, 0u);
    EXPECT_NE(pair.shape_a_stable_id, 0u);
    EXPECT_NE(pair.shape_b_stable_id, 0u);
    EXPECT_FALSE(pair.shape_a_scene_path.empty());
    EXPECT_FALSE(pair.shape_b_scene_path.empty());
    EXPECT_GE(pair.contact_point_count, 1u);
    EXPECT_EQ(vr.initial_self_contact_check.total_self_contact_points, pair.contact_point_count);
    EXPECT_NEAR(pair.max_penetration_m, 0.010, 0.002);
    EXPECT_NEAR(pair.contact_position_m[0], 0.0, 0.02);
    EXPECT_GT(vr.warning_count, 0u);

    // Relevant joints must identify BOTH opposing jaw joints with their initial positions (0.0).
    std::set<std::string> rel_joint_names;
    for (const auto& rj : pair.relevant_joints) {
        rel_joint_names.insert(rj.joint_name);
        EXPECT_NE(rj.stable_id, 0u);
        EXPECT_FALSE(rj.scene_path.empty());
        EXPECT_NEAR(rj.initial_position, 0.0, 1e-9);
        EXPECT_NEAR(rj.reference_position, 0.0, 1e-9);
    }
    EXPECT_EQ(rel_joint_names, (std::set<std::string>{"left_jaw_joint", "right_jaw_joint"}));

    // Default export must NOT be globally blocked by initial self-contact warnings, and descriptor
    // JSON diagnostics must stay compiler-only (deterministic across MuJoCo-ON/OFF builds).
    const std::filesystem::path warn_bundle = project.dir / "warn_bundle";
    const SceneBundleExportReport exp_warn =
            SceneBundleWorkflow::ExportSceneBundleFromPath(overlapping_scene, warn_bundle.string(), opts);
    ASSERT_TRUE(exp_warn.ok) << exp_warn.error;
    EXPECT_EQ(exp_warn.initial_self_contact_check.status, "warning");
    const Json exported_desc = Json::parse(ReadFileBytes(warn_bundle / "scene_descriptor.v1.json"));
    EXPECT_TRUE(exported_desc.at("diagnostics").empty());

    // 2. Configurable threshold above actual penetration (~10 mm < 25 mm) -> clean pass!
    ReadOnlySceneExportOptions loose_opts = opts;
    loose_opts.initial_self_contact_penetration_threshold_m = 0.025;
    const SceneValidationReport vr_loose =
            SceneBundleWorkflow::ValidateSceneFromPath(overlapping_scene, loose_opts);
    ASSERT_TRUE(vr_loose.ok);
    EXPECT_EQ(vr_loose.initial_self_contact_check.status, "passed");
    EXPECT_TRUE(vr_loose.initial_self_contact_check.pairs.empty());
    EXPECT_EQ(vr_loose.warning_count, 0u);

    // 3. Strict production gate (fail_on_initial_self_contact=true) -> fails closed on validate & export!
    ReadOnlySceneExportOptions strict_opts = opts;
    strict_opts.fail_on_initial_self_contact = true;
    const SceneValidationReport vr_strict =
            SceneBundleWorkflow::ValidateSceneFromPath(overlapping_scene, strict_opts);
    EXPECT_FALSE(vr_strict.ok);
    EXPECT_EQ(vr_strict.error_code, ReadOnlySceneExportErrorCode::InitialSelfContactDetected);
    EXPECT_EQ(vr_strict.initial_self_contact_check.status, "failed");
    ASSERT_EQ(vr_strict.initial_self_contact_check.pairs.size(), 1u);

    const std::filesystem::path blocked_bundle = project.dir / "blocked_bundle";
    const SceneBundleExportReport exp_blocked =
            SceneBundleWorkflow::ExportSceneBundleFromPath(overlapping_scene, blocked_bundle.string(), strict_opts);
    EXPECT_FALSE(exp_blocked.ok);
    EXPECT_EQ(exp_blocked.error_code, ReadOnlySceneExportErrorCode::InitialSelfContactDetected);
    EXPECT_FALSE(std::filesystem::exists(blocked_bundle));

    // 4. Clean authored initial state (0.5 rad while reference_position=0.0): proves mj_forward
    //    evaluates authored initial_state (not qpos0), and ignores cargo-table support overlap!
    strict_opts.initial_self_contact_penetration_threshold_m = 0.0;
    const SceneValidationReport vr_clean =
            SceneBundleWorkflow::ValidateSceneFromPath(clean_scene, strict_opts);
    ASSERT_TRUE(vr_clean.ok) << vr_clean.error;
    EXPECT_TRUE(vr_clean.initial_self_contact_check.executed);
    EXPECT_EQ(vr_clean.initial_self_contact_check.status, "passed");
    EXPECT_TRUE(vr_clean.initial_self_contact_check.pairs.empty());
    EXPECT_EQ(vr_clean.warning_count, 0u);
#else
    EXPECT_FALSE(vr.initial_self_contact_check.executed);
    EXPECT_EQ(vr.initial_self_contact_check.status, "skipped_backend_unavailable");
    EXPECT_FALSE(vr.initial_self_contact_check.reason.empty());

    // Strict gate fails closed honestly when MuJoCo backend is unavailable.
    ReadOnlySceneExportOptions strict_opts = opts;
    strict_opts.fail_on_initial_self_contact = true;
    const SceneValidationReport vr_strict =
            SceneBundleWorkflow::ValidateSceneFromPath(overlapping_scene, strict_opts);
    EXPECT_FALSE(vr_strict.ok);
    EXPECT_EQ(vr_strict.error_code, ReadOnlySceneExportErrorCode::ArtifactCompileFailed);
#endif

    // 5. Disabled check & negative threshold validation (applies on both MuJoCo-ON and MuJoCo-OFF).
    ReadOnlySceneExportOptions disabled_opts = opts;
    disabled_opts.check_initial_self_contacts = false;
    const SceneValidationReport vr_disabled =
            SceneBundleWorkflow::ValidateSceneFromPath(overlapping_scene, disabled_opts);
    ASSERT_TRUE(vr_disabled.ok);
    EXPECT_FALSE(vr_disabled.initial_self_contact_check.executed);
    EXPECT_EQ(vr_disabled.initial_self_contact_check.status, "disabled");

    ReadOnlySceneExportOptions bad_opts = opts;
    bad_opts.initial_self_contact_penetration_threshold_m = -0.001;
    const SceneValidationReport vr_bad =
            SceneBundleWorkflow::ValidateSceneFromPath(overlapping_scene, bad_opts);
    EXPECT_FALSE(vr_bad.ok);
    EXPECT_EQ(vr_bad.error_code, ReadOnlySceneExportErrorCode::InvalidArgument);

#if defined(GOBOT_SCENE_EXPORT_BIN) && defined(GOBOT_HAS_MUJOCO)
    // 6. Headless CLI validate reports structured initial_self_contact_check JSON & enforces strict exit code.
    auto run_cli_validate = [&](const std::string& extra) -> std::pair<int, Json> {
        const std::filesystem::path out_file = project.dir / "cli_isc_out.json";
        const std::string cmd = std::string("\"") + GOBOT_SCENE_EXPORT_BIN + "\" validate --project \"" +
                                project.dir.string() + "\" --scene \"" + overlapping_scene + "\" " +
                                extra + " > \"" + out_file.string() + "\" 2>/dev/null";
        const int rc = ExtractExitCode(std::system(cmd.c_str()));
        return {rc, Json::parse(ReadFileBytes(out_file))};
    };
    {
        auto [rc, doc] = run_cli_validate("");
        EXPECT_EQ(rc, 0);
        EXPECT_TRUE(doc.at("ok").get<bool>());
        EXPECT_EQ(doc.at("initial_self_contact_check").at("status").get<std::string>(), "warning");
        EXPECT_EQ(doc.at("initial_self_contact_check").at("pair_count").get<std::uint64_t>(), 1u);
    }
    {
        auto [rc, doc] = run_cli_validate("--fail-on-initial-self-contact");
        EXPECT_EQ(rc, 1);
        EXPECT_FALSE(doc.at("ok").get<bool>());
        EXPECT_EQ(doc.at("error_code").get<std::string>(), "initial_self_contact_detected");
        EXPECT_EQ(doc.at("initial_self_contact_check").at("status").get<std::string>(), "failed");
    }
#endif
}

TEST(TestSceneBundleWorkflow, workflow_info_and_precision_capability_contract) {
    const SceneWorkflowCapabilities default_caps{};
    EXPECT_FALSE(default_caps.f32_preview_export);
    EXPECT_FALSE(default_caps.f32_preview_validate);

    const SceneWorkflowInfoReport info = SceneBundleWorkflow::GetWorkflowInfo();
    EXPECT_TRUE(ReadOnlySceneExtractor::IsDoublePrecisionBuild());
    EXPECT_STREQ(ReadOnlySceneExtractor::GetBuildRealPrecision(), "f64");
    EXPECT_TRUE(info.ok);
    EXPECT_EQ(info.schema_version, kSceneWorkflowToolSchemaVersion);
    EXPECT_EQ(info.bundle_format_version, kReadOnlySceneDescriptorSchemaVersion);
    EXPECT_EQ(info.descriptor_schema_version, kReadOnlySceneDescriptorSchemaVersion);
    EXPECT_EQ(info.workflow_schema_version, kSceneWorkflowToolSchemaVersion);
    EXPECT_FALSE(info.gobot_version.empty());
    EXPECT_EQ(info.build_real_precision, "f64");
    EXPECT_TRUE(info.is_double_precision_build);
    EXPECT_EQ(info.real_t_bytes, 8u);
    EXPECT_EQ(info.mujoco_enabled, ReadOnlySceneExtractor::IsMuJoCoArtifactSupported());
    EXPECT_EQ(info.strict_export_default_precision, "f64");
    EXPECT_TRUE(info.capabilities.info);
    EXPECT_TRUE(info.capabilities.strict_f64_export);
    EXPECT_TRUE(info.capabilities.strict_f64_validate);
    EXPECT_FALSE(info.capabilities.f32_preview_export);
    EXPECT_FALSE(info.capabilities.f32_preview_validate);
    EXPECT_TRUE(info.capabilities.verify_bundle);
    EXPECT_TRUE(info.capabilities.verify_bundle_against_project);
    EXPECT_TRUE(info.capabilities.verify_f64_bundle);
    EXPECT_TRUE(info.capabilities.diff_bundles);
    EXPECT_TRUE(info.capabilities.diff_f64_bundle);
    EXPECT_TRUE(info.capabilities.batch_verify);
    EXPECT_TRUE(info.capabilities.batch_strict_f64_export);
    EXPECT_TRUE(info.capabilities.batch_strict_f64_validate);
    EXPECT_EQ(info.capabilities.mujoco_artifact_export, info.mujoco_enabled);

    const Json info_json = SceneBundleWorkflow::ToJson(info);
    EXPECT_EQ(info_json.at("build_real_precision").get<std::string>(), "f64");
    EXPECT_EQ(info_json.at("bundle_format_version").get<std::uint32_t>(), 1u);
    EXPECT_EQ(info_json.at("mujoco_enabled").get<bool>(), info.mujoco_enabled);
    EXPECT_TRUE(info_json.at("capabilities").at("strict_f64_export").get<bool>());
    EXPECT_TRUE(info_json.at("capabilities").at("strict_f64_validate").get<bool>());
    EXPECT_FALSE(info_json.at("capabilities").at("f32_preview_export").get<bool>());
    EXPECT_FALSE(info_json.at("capabilities").at("f32_preview_validate").get<bool>());
    EXPECT_TRUE(info_json.at("capabilities").at("verify_bundle_against_project").get<bool>());

#ifdef GOBOT_SCENE_EXPORT_BIN
    WorkflowTempProject cli_project("cli_info");
    const std::filesystem::path out_file = cli_project.dir / "info_out.json";
    const std::filesystem::path err_file = cli_project.dir / "info_err.txt";
    const std::string bin = std::string("\"") + GOBOT_SCENE_EXPORT_BIN + "\"";
    auto run_raw = [&](const std::string& args) -> int {
        const std::string cmd = bin + " " + args + " >\"" + out_file.string() +
                                "\" 2>\"" + err_file.string() + "\"";
        return ExtractExitCode(std::system(cmd.c_str()));
    };

    for (const std::string& args : {std::string("info"), std::string("info --json")}) {
        EXPECT_EQ(run_raw(args), 0);
        EXPECT_TRUE(ReadFileBytes(err_file).empty());
        const Json doc = Json::parse(ReadFileBytes(out_file));
        EXPECT_TRUE(doc.at("ok").get<bool>());
        EXPECT_EQ(doc.at("build_real_precision").get<std::string>(), "f64");
        EXPECT_EQ(doc.at("bundle_format_version").get<std::uint32_t>(), 1u);
        EXPECT_EQ(doc.at("mujoco_enabled").get<bool>(), info.mujoco_enabled);
        EXPECT_TRUE(doc.at("capabilities").at("strict_f64_export").get<bool>());
        EXPECT_TRUE(doc.at("capabilities").at("strict_f64_validate").get<bool>());
        EXPECT_FALSE(doc.at("capabilities").at("f32_preview_export").get<bool>());
        EXPECT_FALSE(doc.at("capabilities").at("f32_preview_validate").get<bool>());
    }

    auto normalize_ws = [](const std::string& text) -> std::string {
        std::string out;
        out.reserve(text.size());
        bool in_ws = false;
        for (const char ch : text) {
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                if (!in_ws) {
                    out.push_back(' ');
                    in_ws = true;
                }
            } else {
                out.push_back(ch);
                in_ws = false;
            }
        }
        return out;
    };

    EXPECT_EQ(run_raw("info --help"), 0);
    EXPECT_NE(ReadFileBytes(out_file).find("--json"), std::string::npos);
    EXPECT_EQ(run_raw("export --help"), 0);
    {
        const std::string help_text = normalize_ws(ReadFileBytes(out_file));
        EXPECT_NE(help_text.find("--allow-f32"), std::string::npos);
        EXPECT_NE(help_text.find("always exports f64"), std::string::npos);
    }
    EXPECT_EQ(run_raw("validate --help"), 0);
    {
        const std::string help_text = normalize_ws(ReadFileBytes(out_file));
        EXPECT_NE(help_text.find("--allow-f32"), std::string::npos);
        EXPECT_NE(help_text.find("always validates in f64"), std::string::npos);
    }
    EXPECT_EQ(run_raw("batch --help"), 0);
    {
        const std::string help_text = normalize_ws(ReadFileBytes(out_file));
        EXPECT_NE(help_text.find("--allow-f32"), std::string::npos);
        EXPECT_NE(help_text.find("always uses f64"), std::string::npos);
    }
    EXPECT_EQ(run_raw("info --unknown-flag"), 2);
#endif
}

TEST(TestSceneBundleWorkflow, cross_precision_high_precision_f64_bundle_verify_and_diff) {
    // Construct a synthetic high-precision f64 Scene Bundle containing double-precision values
    // that cannot be represented exactly in float32 (ULP differences ~5e-8 < float32 ULP 1.19e-7).
    // Both f32 and f64 builds must verify, detect tampering, and diff this bundle in full f64 precision.
    WorkflowTempProject project("cross_prec_f64_bundle");
    const std::filesystem::path scene_fs = project.dir / "worlds" / "precision_cell.jscn";
    const std::string scene_bytes =
            "{\n"
            "  \"__VERSION__\": 1,\n"
            "  \"__TYPE__\": \"PackedScene\",\n"
            "  \"__NODES__\": [],\n"
            "  \"__PRECISION_MARKER__\": 3.7524578917878086\n"
            "}\n";
    WriteFileBytes(scene_fs, scene_bytes);
    const std::string scene_sha = ReadOnlySceneExtractor::ComputeSha256Hex(scene_bytes);

    auto make_high_precision_descriptor = [&](double inertia_diag_x, double joint_upper) -> Json {
        // High-precision unit quaternion: normalized (0.9238795325112867, 0.22094238269039457, 0.22094238269039457, 0.22094238269039457)
        // Check norm: 0.8535533905932737 + 3 * 0.04881553646890876 = 1.0000000000000000.
        const Json unit_q = Json::array({
                0.9238795325112867,
                0.22094238269039457,
                0.22094238269039457,
                0.22094238269039457,
        });
        const Json hp_pose = {
                {"position_m", Json::array({1.0000001192092896, -0.5000000596046448, 0.7500000298023224})},
                {"quaternion_wxyz", unit_q},
        };
        return Json{
                {"schema_version", 1},
                {"provenance", {
                        {"allow_f32_preview", false},
                        {"build_real_precision", "f64"},
                        {"source_scene_path", "res://worlds/precision_cell.jscn"},
                        {"referenced_scenes", Json::array({
                                {{"path", "res://worlds/precision_cell.jscn"}, {"sha256", scene_sha}},
                        })},
                        {"referenced_resources", Json::array()},
                }},
                {"conventions", {{"frame", "right_handed_z_up"}}},
                {"physics_settings", {{"fixed_time_step_s", 0.0020000000474974513}}},
                {"robots", Json::array({
                        {
                                {"name", "PrecisionBot"},
                                {"scene_path", "/PrecisionBot"},
                                {"stable_id", 1001u},
                                {"stable_id_source", "authored"},
                                {"stable_key", "id:1001"},
                                {"standalone_rigid_body", false},
                                {"source_scene_path", "res://worlds/precision_cell.jscn"},
                                {"world_pose", hp_pose},
                                {"links", Json::array({
                                        {
                                                {"name", "base_link"},
                                                {"scene_path", "/PrecisionBot/base_link"},
                                                {"stable_id", 1002u},
                                                {"stable_id_source", "authored"},
                                                {"stable_key", "id:1002"},
                                                {"role", "base"},
                                                {"local_pose", hp_pose},
                                                {"world_pose", hp_pose},
                                                {"inertial", {
                                                        {"has_inertial", true},
                                                        {"mass_kg", 4.123456789012345},
                                                        {"com_m", Json::array({0.0123456789012345, -0.0234567890123456, 0.0345678901234567})},
                                                        {"inertia_quat_wxyz", unit_q},
                                                        {"diagonal", Json::array({inertia_diag_x, 0.2500000149011612, 0.3750000223517418})},
                                                        {"off_diagonal", Json::array({1.23456789e-5, -2.34567891e-5, 3.45678912e-5})},
                                                        {"gravity_compensation", 0.0},
                                                }},
                                                {"collision_shapes", Json::array()},
                                        },
                                })},
                                {"joints", Json::array({
                                        {
                                                {"name", "j1"},
                                                {"scene_path", "/PrecisionBot/j1"},
                                                {"stable_id", 1003u},
                                                {"stable_id_source", "authored"},
                                                {"stable_key", "id:1003"},
                                                {"joint_type", "revolute"},
                                                {"parent_link", "base_link"},
                                                {"child_link", "base_link"},
                                                {"axis", Json::array({0.0, 0.0, 1.0})},
                                                {"local_pose", hp_pose},
                                                {"world_pose", hp_pose},
                                                {"limits", {
                                                        {"lower", -3.7524578917878086},
                                                        {"upper", joint_upper},
                                                        {"effort", 85.00000012345678},
                                                        {"velocity", 2.500000098765432},
                                                }},
                                                {"dynamics", {
                                                        {"damping", 0.1250000123456789},
                                                        {"armature", 0.0150000098765432},
                                                        {"friction_loss", 0.0050000045678901},
                                                }},
                                                {"state_separation", {
                                                        {"reference_position", 0.0},
                                                        {"initial_position", 3.7524578917878086},
                                                        {"initial_velocity", 0.0},
                                                }},
                                                {"actuator", Json::object()},
                                        },
                                })},
                                {"attachment_pads", Json::array()},
                                {"sensors", Json::array()},
                        },
                })},
                {"cameras", Json::array()},
                {"terrains", Json::array()},
                {"loose_collision_shapes", Json::array()},
                {"initial_state", Json::object()},
        };
    };

    auto write_signed_bundle = [&](const std::filesystem::path& dir, const Json& desc) {
        std::filesystem::create_directories(dir);
        const std::string desc_text = desc.dump(2) + "\n";
        const std::string desc_sha = ReadOnlySceneExtractor::ComputeSha256Hex(desc_text);
        WriteFileBytes(dir / "scene_descriptor.v1.json", desc_text);
        Json manifest = {
                {"schema_version", 1},
                {"build_real_precision", "f64"},
                {"allow_f32_preview", false},
                {"source_scene_path", "res://worlds/precision_cell.jscn"},
                {"descriptor_relpath", "scene_descriptor.v1.json"},
                {"descriptor_sha256", desc_sha},
                {"files", Json::array({
                        {
                                {"relpath", "scene_descriptor.v1.json"},
                                {"sha256", desc_sha},
                                {"bytes", static_cast<std::uint64_t>(desc_text.size())},
                        },
                })},
        };
        const std::string manifest_text = manifest.dump(2) + "\n";
        const std::string manifest_sha = ReadOnlySceneExtractor::ComputeSha256Hex(manifest_text);
        WriteFileBytes(dir / "manifest.json", manifest_text);
        WriteFileBytes(dir / "manifest.sha256",
                       manifest_sha + "  manifest.json\n" +
                       desc_sha + "  scene_descriptor.v1.json\n");
    };

    const double base_inertia_x = 1.0000000000000000;
    const double shifted_inertia_x = 1.0000000500000000; // 5e-8 delta (< float32 ULP 1.19e-7 at 1.0!)
    const double base_joint_upper = 3.7524578917878086;
    const double shifted_joint_upper = 3.7524579417878086; // 5e-8 delta (< float32 ULP 2.38e-7 at 3.75!)

    const std::filesystem::path bundle_a = project.dir / "bundle_f64_a";
    const std::filesystem::path bundle_b = project.dir / "bundle_f64_b";
    write_signed_bundle(bundle_a, make_high_precision_descriptor(base_inertia_x, base_joint_upper));
    write_signed_bundle(bundle_b, make_high_precision_descriptor(shifted_inertia_x, shifted_joint_upper));

    // 1. Positive control: strict f64 verification (standalone + --against-project) passes on BOTH f32 & f64 builds.
    SceneBundleVerifyOptions vopts;
    vopts.require_double_precision = true;
    vopts.verify_sha256 = true;
    const SceneBundleVerifyReport standalone_vr = SceneBundleWorkflow::VerifySceneBundle(bundle_a.string(), vopts);
    ASSERT_TRUE(standalone_vr.ok) << standalone_vr.error;
    EXPECT_EQ(standalone_vr.build_real_precision, "f64");

    vopts.against_project_dir = project.dir.string();
    const SceneBundleVerifyReport project_vr = SceneBundleWorkflow::VerifySceneBundle(bundle_a.string(), vopts);
    ASSERT_TRUE(project_vr.ok) << project_vr.error;
    EXPECT_FALSE(project_vr.stale);

    // 2. Cross-precision semantic diff detects sub-float32-ULP (5e-8) inertia & joint deltas in full f64 precision.
    SceneBundleDiffOptions dopts;
    dopts.require_double_precision = true;
    dopts.param_tolerance = 1e-9;
    const SceneBundleDiffReport diff = SceneBundleWorkflow::DiffSceneBundles(bundle_a.string(), bundle_b.string(), dopts);
    ASSERT_TRUE(diff.ok) << diff.error;
    EXPECT_TRUE(diff.has_changes);
    EXPECT_TRUE(diff.has_breaking_changes);
    EXPECT_GE(diff.physics_changed_count, 2u);
    bool saw_inertia_delta = false;
    bool saw_joint_upper_delta = false;
    for (const auto& ed : diff.entity_diffs) {
        for (const auto& fd : ed.field_deltas) {
            if (fd.field == "inertial.diagonal") saw_inertia_delta = true;
            if (fd.field == "limits.upper") saw_joint_upper_delta = true;
        }
    }
    EXPECT_TRUE(saw_inertia_delta);
    EXPECT_TRUE(saw_joint_upper_delta);

    // 3. Negative control A: sub-float32-ULP tamper in scene_descriptor.v1.json is caught by SHA-256 verification.
    const std::filesystem::path tampered_sha_dir = project.dir / "bundle_tampered_sha";
    write_signed_bundle(tampered_sha_dir, make_high_precision_descriptor(base_inertia_x, base_joint_upper));
    std::string raw_desc = ReadFileBytes(tampered_sha_dir / "scene_descriptor.v1.json");
    const std::size_t pos = raw_desc.find("3.7524578917878086");
    ASSERT_NE(pos, std::string::npos);
    raw_desc.replace(pos, 18, "3.7524578917878090");
    WriteFileBytes(tampered_sha_dir / "scene_descriptor.v1.json", raw_desc);
    SceneBundleVerifyOptions strict_standalone;
    strict_standalone.require_double_precision = true;
    strict_standalone.verify_sha256 = true;
    const SceneBundleVerifyReport tampered_vr =
            SceneBundleWorkflow::VerifySceneBundle(tampered_sha_dir.string(), strict_standalone);
    EXPECT_FALSE(tampered_vr.ok);
    EXPECT_EQ(tampered_vr.error_code, "integrity_mismatch");

    // 4. Negative control B: re-signed semantic tamper (negative mass or non-unit inertia quaternion) fails validation.
    {
        Json bad_mass_desc = make_high_precision_descriptor(base_inertia_x, base_joint_upper);
        bad_mass_desc["robots"][0]["links"][0]["inertial"]["mass_kg"] = -0.5;
        const std::filesystem::path bad_mass_dir = project.dir / "bundle_bad_mass";
        write_signed_bundle(bad_mass_dir, bad_mass_desc);
        const SceneBundleVerifyReport r = SceneBundleWorkflow::VerifySceneBundle(bad_mass_dir.string(), strict_standalone);
        EXPECT_FALSE(r.ok);
        EXPECT_EQ(r.error_code, "validation_error");
    }
    {
        Json bad_iq_desc = make_high_precision_descriptor(base_inertia_x, base_joint_upper);
        bad_iq_desc["robots"][0]["links"][0]["inertial"]["inertia_quat_wxyz"] = Json::array({1.0, 0.5, 0.0, 0.0});
        const std::filesystem::path bad_iq_dir = project.dir / "bundle_bad_iq";
        write_signed_bundle(bad_iq_dir, bad_iq_desc);
        const SceneBundleVerifyReport r = SceneBundleWorkflow::VerifySceneBundle(bad_iq_dir.string(), strict_standalone);
        EXPECT_FALSE(r.ok);
        EXPECT_EQ(r.error_code, "validation_error");
    }

    // 5. Negative control C: sub-float32-ULP tamper in source .jscn triggers stale_bundle under --against-project.
    const std::string mutated_scene =
            "{\n"
            "  \"__VERSION__\": 1,\n"
            "  \"__TYPE__\": \"PackedScene\",\n"
            "  \"__NODES__\": [],\n"
            "  \"__PRECISION_MARKER__\": 3.7524578917878090\n"
            "}\n";
    WriteFileBytes(scene_fs, mutated_scene);
    const SceneBundleVerifyReport stale_vr = SceneBundleWorkflow::VerifySceneBundle(bundle_a.string(), vopts);
    EXPECT_FALSE(stale_vr.ok);
    EXPECT_TRUE(stale_vr.stale);
    EXPECT_EQ(stale_vr.error_code, "stale_bundle");
}

TEST(TestSceneBundleWorkflow, export_with_artifact_and_preflight_matches_standalone_preflight_and_sleep_fallback) {
    WorkflowTempProject project("s47b4_preflight_reuse");

    auto build_scene = [&](double jaw_initial_pos, bool enable_sleep, const std::string& filename) -> std::string {
        auto* root = Object::New<Node3D>();
        root->SetName("Workstation");

        auto* ps = Object::New<PhysicsSettings>();
        ps->SetName("PhysicsSettings");
        ps->SetFixedTimeStep(static_cast<RealType>(0.002));
        ps->SetEnableSleep(enable_sleep);
        root->AddChild(ps);

        auto* robot = Object::New<Robot3D>();
        robot->SetName("dual_jaw_bot");
        robot->SetStableId("dual_jaw_bot");
        root->AddChild(robot);

        auto* base_link = Object::New<Link3D>();
        base_link->SetName("base_link");
        base_link->SetStableId("base_link");
        base_link->SetHasInertial(true);
        base_link->SetMass(static_cast<RealType>(5.0));
        base_link->SetInertiaDiagonal(Vector3(0.05, 0.05, 0.05));
        robot->AddChild(base_link);

        auto* pad = Object::New<AttachmentPad3D>();
        pad->SetName("tool_pad");
        pad->SetStableId("tool_pad");
        pad->SetConstraintType(AttachmentPadConstraintType::Weld);
        base_link->AddChild(pad);

        auto add_jaw = [&](const std::string& side, double sign_x, double init_pos) {
            auto* j = Object::New<Joint3D>();
            j->SetName(side + "_jaw_joint");
            j->SetStableId(side + "_jaw_joint");
            j->SetJointType(JointType::Revolute);
            j->SetParentLink("base_link");
            j->SetChildLink(side + "_jaw_link");
            j->SetPosition(Vector3(sign_x * 0.05, 0.0, 0.50));
            j->SetAxis(Vector3(0.0, -sign_x, 0.0));
            j->SetLowerLimit(static_cast<RealType>(0.0));
            j->SetUpperLimit(static_cast<RealType>(2.0));
            j->SetJointReferencePosition(static_cast<RealType>(0.0));
            j->SetInitialPosition(static_cast<RealType>(init_pos));
            j->SetDriveMode(JointDriveMode::Position);
            j->SetDriveStiffness(static_cast<RealType>(20.0));
            j->SetDriveDamping(static_cast<RealType>(1.0));
            base_link->AddChild(j);

            auto* link = Object::New<Link3D>();
            link->SetName(side + "_jaw_link");
            link->SetStableId(side + "_jaw_link");
            link->SetHasInertial(true);
            link->SetMass(static_cast<RealType>(0.25));
            link->SetInertiaDiagonal(Vector3(0.001, 0.001, 0.001));
            j->AddChild(link);

            auto* col = Object::New<CollisionShape3D>();
            col->SetName(side + "_jaw_pad");
            col->SetStableId(side + "_jaw_pad");
            col->SetPosition(Vector3(-sign_x * 0.025, 0.0, -0.06));
            auto box = MakeRef<BoxShape3D>();
            box->SetSize(Vector3(0.06, 0.04, 0.04));
            col->SetShape(box);
            link->AddChild(col);
        };
        add_jaw("left", -1.0, jaw_initial_pos);
        add_jaw("right", 1.0, jaw_initial_pos);

        SaveSceneTree(root, project.dir / filename);
        Object::Delete(root);
        return "res://" + filename;
    };

    const std::string overlap_scene = build_scene(0.0, false, "overlap_nosleep.jscn");
    const std::string clean_scene = build_scene(0.5, false, "clean_nosleep.jscn");
    const std::string overlap_sleep_scene = build_scene(0.0, true, "overlap_sleep.jscn");

    ReadOnlySceneExportOptions shared_opts = DefaultTestExportOptions(true);
    shared_opts.check_initial_self_contacts = true;
    shared_opts.initial_self_contact_penetration_threshold_m = 0.001;
    shared_opts.fail_on_initial_self_contact = false;

    ReadOnlySceneExportOptions standalone_preflight_opts = DefaultTestExportOptions(false);
    standalone_preflight_opts.check_initial_self_contacts = true;
    standalone_preflight_opts.initial_self_contact_penetration_threshold_m = 0.001;
    standalone_preflight_opts.fail_on_initial_self_contact = false;

    ReadOnlySceneExportOptions artifact_only_opts = DefaultTestExportOptions(true);
    artifact_only_opts.check_initial_self_contacts = false;

#ifdef GOBOT_HAS_MUJOCO
    const ReadOnlySceneExportResult res_shared =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(overlap_scene, shared_opts);
    const ReadOnlySceneExportResult res_standalone =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(overlap_scene, standalone_preflight_opts);
    const ReadOnlySceneExportResult res_art_only =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(overlap_scene, artifact_only_opts);

    ASSERT_TRUE(res_shared.ok) << res_shared.error;
    ASSERT_TRUE(res_standalone.ok) << res_standalone.error;
    ASSERT_TRUE(res_art_only.ok) << res_art_only.error;

    // 1. Shared world preflight matches standalone preflight report identically.
    EXPECT_EQ(ReadOnlySceneExtractor::ToJson(res_shared.initial_self_contact_check),
              ReadOnlySceneExtractor::ToJson(res_standalone.initial_self_contact_check));
    EXPECT_EQ(res_shared.initial_self_contact_check.status, "warning");
    ASSERT_EQ(res_shared.initial_self_contact_check.pairs.size(), 1u);

    // 2. Compiled XML from shared preflight world matches artifact-only compile byte-for-byte.
    ASSERT_TRUE(res_shared.mujoco_artifact.has_value());
    ASSERT_TRUE(res_art_only.mujoco_artifact.has_value());
    EXPECT_EQ(res_shared.mujoco_artifact->content_digest, res_art_only.mujoco_artifact->content_digest);
    EXPECT_EQ(res_shared.mujoco_artifact->content, res_art_only.mujoco_artifact->content);

    // 3. Strict fail_on_initial_self_contact gate on shared world path fails overlapping & passes clean.
    ReadOnlySceneExportOptions strict_shared = shared_opts;
    strict_shared.fail_on_initial_self_contact = true;
    const ReadOnlySceneExportResult res_strict_overlap =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(overlap_scene, strict_shared);
    EXPECT_FALSE(res_strict_overlap.ok);
    EXPECT_EQ(res_strict_overlap.error_code, ReadOnlySceneExportErrorCode::InitialSelfContactDetected);
    EXPECT_EQ(res_strict_overlap.initial_self_contact_check.status, "failed");

    strict_shared.initial_self_contact_penetration_threshold_m = 0.0;
    const ReadOnlySceneExportResult res_strict_clean =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(clean_scene, strict_shared);
    ASSERT_TRUE(res_strict_clean.ok) << res_strict_clean.error;
    EXPECT_EQ(res_strict_clean.initial_self_contact_check.status, "passed");
    EXPECT_TRUE(res_strict_clean.initial_self_contact_check.pairs.empty());

    // 4. enable_sleep=true fallback preserves <flag sleep="enable"/> in exported XML while still
    //    executing t=0 self-contact preflight cleanly with sleep disabled.
    const ReadOnlySceneExportResult res_sleep =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(overlap_sleep_scene, shared_opts);
    ASSERT_TRUE(res_sleep.ok) << res_sleep.error;
    ASSERT_TRUE(res_sleep.mujoco_artifact.has_value());
    EXPECT_NE(res_sleep.mujoco_artifact->content.find("<flag sleep=\"enable\"/>"), std::string::npos);
    EXPECT_TRUE(res_sleep.initial_self_contact_check.executed);
    EXPECT_EQ(res_sleep.initial_self_contact_check.status, "warning");
    EXPECT_EQ(ReadOnlySceneExtractor::ToJson(res_sleep.initial_self_contact_check),
              ReadOnlySceneExtractor::ToJson(res_standalone.initial_self_contact_check));
#else
    const ReadOnlySceneExportResult res_shared =
            ReadOnlySceneExtractor::LoadAndExtractFromPath(overlap_scene, shared_opts);
    EXPECT_FALSE(res_shared.ok);
    EXPECT_EQ(res_shared.error_code, ReadOnlySceneExportErrorCode::ArtifactCompileFailed);
#endif
}

} // namespace
