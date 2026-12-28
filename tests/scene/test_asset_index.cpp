/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "gobot/scene/asset_index.hpp"

namespace {

using namespace gobot;

struct TempProjectDir {
    std::filesystem::path root;

    explicit TempProjectDir(const std::string& name) {
        root = std::filesystem::temp_directory_path() / name;
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
        std::filesystem::create_directories(root, ec);
        EXPECT_FALSE(ec);
    }

    ~TempProjectDir() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }

    std::filesystem::path WriteFile(const std::string& rel_path, const std::string& content) const {
        const std::filesystem::path full = root / rel_path;
        std::filesystem::create_directories(full.parent_path());
        std::ofstream ofs(full, std::ios::binary | std::ios::trunc);
        EXPECT_TRUE(ofs.is_open()) << "Failed to write " << full;
        ofs << content;
        ofs.flush();
        return full;
    }
};

std::string MakeDualArmRobotJscn() {
    return R"({
  "__META_TYPE__": "SCENE",
  "__VERSION__": 1,
  "__EXT_RESOURCES__": [],
  "__NODES__": [
    {"name": "DualArmBot", "type": "Robot3D", "parent": -1, "properties": {"semantic_label": "dual_arm_manipulator", "stable_id": "bot_root", "groups": ["gobot:mount:iso_50"]}},
    {"name": "base_link", "type": "Link3D", "parent": 0, "properties": {}},
    {"name": "j1", "type": "Joint3D", "parent": 1, "properties": {"joint_type": "Revolute"}},
    {"name": "l1", "type": "Link3D", "parent": 2, "properties": {}},
    {"name": "j2", "type": "Joint3D", "parent": 3, "properties": {"joint_type": "Revolute"}},
    {"name": "l2", "type": "Link3D", "parent": 4, "properties": {}},
    {"name": "j3", "type": "Joint3D", "parent": 5, "properties": {"joint_type": "Revolute"}},
    {"name": "l3", "type": "Link3D", "parent": 6, "properties": {}},
    {"name": "left_tool_mount", "type": "Joint3D", "parent": 7, "properties": {"joint_type": "Fixed"}},
    {"name": "right_tool_mount", "type": "Joint3D", "parent": 1, "properties": {"joint_type": "Fixed"}}
  ]
})";
}

std::string MakeHybridGripperJscn() {
    return R"({
  "__META_TYPE__": "SCENE",
  "__VERSION__": 1,
  "__EXT_RESOURCES__": [{"__ID__": "m1", "__PATH__": "res://meshes/palm.obj", "__TYPE__": "Mesh"}],
  "__NODES__": [
    {"name": "HybridGripper", "type": "Robot3D", "parent": -1, "properties": {"semantic_label": "hybrid_ee", "stable_id": "hybrid_tool", "groups": ["mount:iso_50"]}},
    {"name": "palm_link", "type": "Link3D", "parent": 0, "properties": {}},
    {"name": "palm_mesh", "type": "MeshInstance3D", "parent": 1, "properties": {}},
    {"name": "suction_pad", "type": "AttachmentPad3D", "parent": 1, "properties": {"mechanism": "Vacuum", "constraint_type": "Weld"}},
    {"name": "jaw_left_joint", "type": "Joint3D", "parent": 1, "properties": {"joint_type": "Prismatic"}},
    {"name": "jaw_left_link", "type": "Link3D", "parent": 4, "properties": {}},
    {"name": "jaw_right_joint", "type": "Joint3D", "parent": 1, "properties": {"joint_type": "Prismatic", "mimic_joint": "jaw_left_joint"}},
    {"name": "jaw_right_link", "type": "Link3D", "parent": 6, "properties": {}}
  ]
})";
}

std::string MakeMagneticPadToolJscn() {
    return R"({
  "__META_TYPE__": "SCENE",
  "__VERSION__": 1,
  "__EXT_RESOURCES__": [],
  "__NODES__": [
    {"name": "MagPadTool", "type": "Robot3D", "parent": -1, "properties": {"semantic_label": "magnetic_ee", "groups": ["mount:iso_80"]}},
    {"name": "mag_palm", "type": "Link3D", "parent": 0, "properties": {}},
    {"name": "mag_pad", "type": "AttachmentPad3D", "parent": 1, "properties": {"mechanism": "Magnetic", "constraint_type": "Connect"}}
  ]
})";
}

std::string MakeMultiRootRobotJscn() {
    return R"({
  "__META_TYPE__": "SCENE",
  "__VERSION__": 1,
  "__EXT_RESOURCES__": [],
  "__NODES__": [
    {"name": "TwoRootBot", "type": "Robot3D", "parent": -1, "properties": {}},
    {"name": "root_a", "type": "Link3D", "parent": 0, "properties": {}},
    {"name": "root_b", "type": "Link3D", "parent": 0, "properties": {}}
  ]
})";
}

std::string MakeStereoCameraRigJscn() {
    return R"({
  "__META_TYPE__": "SCENE",
  "__VERSION__": 1,
  "__EXT_RESOURCES__": [],
  "__NODES__": [
    {"name": "StereoHeadRig", "type": "Node3D", "parent": -1, "properties": {"semantic_label": "head_stereo_sensor"}},
    {"name": "StereoCam", "type": "Camera3D", "parent": 0, "properties": {"stereo_baseline": 0.06}},
    {"name": "TactilePatch", "type": "TactileSensor3D", "parent": 0, "properties": {}}
  ]
})";
}

std::string MakeWorkpieceJscn() {
    return R"({
  "__META_TYPE__": "SCENE",
  "__VERSION__": 1,
  "__EXT_RESOURCES__": [],
  "__NODES__": [
    {"name": "ShippingContainer", "type": "RigidBody3D", "parent": -1, "properties": {"semantic_label": "workpiece_box", "groups": ["payload"]}},
    {"name": "BoxMesh", "type": "MeshInstance3D", "parent": 0, "properties": {}},
    {"name": "BoxCol", "type": "CollisionShape3D", "parent": 0, "properties": {}}
  ]
})";
}

std::string MakeWorkstationJscn() {
    return R"JSON({
  "__META_TYPE__": "SCENE",
  "__VERSION__": 1,
  "__EXT_RESOURCES__": [
    {"__ID__": "r1", "__PATH__": "res://robots/dual_arm.jscn", "__TYPE__": "PackedScene"},
    {"__ID__": "t1", "__PATH__": "res://tools/hybrid_gripper.jscn", "__TYPE__": "PackedScene"},
    {"__ID__": "p1", "__PATH__": "res://props/container.jscn", "__TYPE__": "PackedScene"}
  ],
  "__NODES__": [
    {"name": "AssemblyCell", "type": "Node3D", "parent": -1, "properties": {"semantic_label": "packing_cell"}},
    {"name": "Bot", "parent": 0, "instance": "ExtResource(r1)"},
    {"name": "LeftTool", "parent": 1, "parent_subpath": "base_link/j1/l1/j2/l2/j3/l3/left_tool_mount", "instance": "ExtResource(t1)"},
    {"name": "Container", "parent": 0, "instance": "ExtResource(p1)"}
  ]
})JSON";
}

TEST(TestAssetIndex, ClassifiesRoboticsAssetsDropBehaviorsAndReverseRefsHeadlessly) {
    TempProjectDir proj("gobot_s246a_classify_assets");
    proj.WriteFile("robots/dual_arm.jscn", MakeDualArmRobotJscn());
    proj.WriteFile("tools/hybrid_gripper.jscn", MakeHybridGripperJscn());
    proj.WriteFile("tools/mag_pad.jscn", MakeMagneticPadToolJscn());
    proj.WriteFile("sensors/stereo_rig.jscn", MakeStereoCameraRigJscn());
    proj.WriteFile("props/container.jscn", MakeWorkpieceJscn());
    proj.WriteFile("cells/assembly_cell.jscn", MakeWorkstationJscn());
    proj.WriteFile("cells/broken.jscn", "{ this is not valid json");
    proj.WriteFile("models/arm.urdf", "<robot name=\"urdf_arm\"><link name=\"base\"/><joint name=\"j0\"/></robot>");
    proj.WriteFile("models/arm.xml", "<mujoco model=\"mj_arm\"><worldbody><body name=\"b0\"><joint name=\"j0\"/></body></worldbody></mujoco>");
    proj.WriteFile("models/plain.xml", "<config><item value=\"1\"/></config>");
    proj.WriteFile("meshes/palm.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    proj.WriteFile("materials/aluminum.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"PBRMaterial3D","__RESOURCE__":{"resource_name":"BrushedAlu"}})");
    proj.WriteFile("materials/safety_orange.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"PBRMaterial3D","__RESOURCE__":{"resource_name":"SafetyOrange"}})");
    proj.WriteFile("scripts/controller.py", "print('hello')\n");

    const AssetIndexSnapshot snap = ProjectAssetIndex::ScanProjectSync(proj.root.string());
    ASSERT_TRUE(snap.ok) << snap.error;
    EXPECT_EQ(snap.entries.size(), 14u);

    const auto* robot = snap.FindByResPath("res://robots/dual_arm.jscn");
    ASSERT_NE(robot, nullptr);
    EXPECT_EQ(robot->category, RoboticsAssetCategory::Robot);
    EXPECT_EQ(robot->default_drop_behavior, AssetDropBehavior::InstantiateSceneReference);
    EXPECT_EQ(robot->actuated_dof_count, 3u);
    EXPECT_EQ(robot->open_mount_socket_names.size(), 2u);
    EXPECT_TRUE(robot->HasOpenMountSockets());

    const auto* hybrid = snap.FindByResPath("res://tools/hybrid_gripper.jscn");
    ASSERT_NE(hybrid, nullptr);
    EXPECT_EQ(hybrid->category, RoboticsAssetCategory::EndEffectorTool);
    EXPECT_EQ(hybrid->default_drop_behavior, AssetDropBehavior::MountOrReplaceTool);
    EXPECT_TRUE(hybrid->is_mountable_tool_candidate);
    EXPECT_EQ(hybrid->single_root_link_name, "palm_link");
    EXPECT_NE(hybrid->tool_mechanism_flags & ToolMechanism_Vacuum, 0u);
    EXPECT_NE(hybrid->tool_mechanism_flags & ToolMechanism_JawGripper, 0u);
    EXPECT_NE(hybrid->tool_mechanism_flags & ToolMechanism_Hybrid, 0u);
    EXPECT_NE(hybrid->sensor_flags & SensorCapability_AttachmentPad, 0u);
    ASSERT_EQ(hybrid->mount_interface_tags.size(), 1u);
    EXPECT_EQ(hybrid->mount_interface_tags[0], "iso_50");

    const auto* mag = snap.FindByResPath("res://tools/mag_pad.jscn");
    ASSERT_NE(mag, nullptr);
    EXPECT_EQ(mag->category, RoboticsAssetCategory::EndEffectorTool);
    EXPECT_NE(mag->tool_mechanism_flags & ToolMechanism_Magnetic, 0u);
    EXPECT_EQ(mag->tool_mechanism_flags & ToolMechanism_Vacuum, 0u);

    const auto* sensor = snap.FindByResPath("res://sensors/stereo_rig.jscn");
    ASSERT_NE(sensor, nullptr);
    EXPECT_EQ(sensor->category, RoboticsAssetCategory::SensorAssembly);
    EXPECT_NE(sensor->sensor_flags & SensorCapability_StereoCamera, 0u);
    EXPECT_NE(sensor->sensor_flags & SensorCapability_TactileSensor, 0u);

    const auto* prop = snap.FindByResPath("res://props/container.jscn");
    ASSERT_NE(prop, nullptr);
    EXPECT_EQ(prop->category, RoboticsAssetCategory::WorkpieceOrProp);
    EXPECT_EQ(prop->default_drop_behavior, AssetDropBehavior::InstantiateSceneReference);

    const auto* cell = snap.FindByResPath("res://cells/assembly_cell.jscn");
    ASSERT_NE(cell, nullptr);
    EXPECT_EQ(cell->category, RoboticsAssetCategory::WorkstationScene);
    EXPECT_EQ(cell->sub_scene_instance_count, 3u);
    EXPECT_EQ(cell->referenced_scene_paths.size(), 3u);

    // Reverse reference lookup
    const auto rev_hybrid = snap.GetReverseReferences("res://tools/hybrid_gripper.jscn");
    ASSERT_EQ(rev_hybrid.size(), 1u);
    EXPECT_EQ(rev_hybrid[0], "res://cells/assembly_cell.jscn");

    // Malformed scene fails gracefully without crashing indexing
    const auto* broken = snap.FindByResPath("res://cells/broken.jscn");
    ASSERT_NE(broken, nullptr);
    EXPECT_FALSE(broken->parse_ok);
    EXPECT_FALSE(broken->parse_error.empty());

    // URDF / MJCF / plain XML / Mesh / Material / Script
    const auto* urdf = snap.FindByResPath("res://models/arm.urdf");
    ASSERT_NE(urdf, nullptr);
    EXPECT_EQ(urdf->file_kind, AssetFileKind::UrdfModel);
    EXPECT_EQ(urdf->category, RoboticsAssetCategory::RobotModelSource);
    EXPECT_EQ(urdf->default_drop_behavior, AssetDropBehavior::ImportInMemory);
    EXPECT_EQ(urdf->root_name, "urdf_arm");

    const auto* mjcf = snap.FindByResPath("res://models/arm.xml");
    ASSERT_NE(mjcf, nullptr);
    EXPECT_EQ(mjcf->file_kind, AssetFileKind::MjcfModel);
    EXPECT_EQ(mjcf->category, RoboticsAssetCategory::RobotModelSource);
    EXPECT_EQ(mjcf->default_drop_behavior, AssetDropBehavior::ImportInMemory);
    EXPECT_EQ(mjcf->root_name, "mj_arm");

    const auto* plain_xml = snap.FindByResPath("res://models/plain.xml");
    ASSERT_NE(plain_xml, nullptr);
    EXPECT_EQ(plain_xml->file_kind, AssetFileKind::Other);

    const auto* mesh = snap.FindByResPath("res://meshes/palm.obj");
    ASSERT_NE(mesh, nullptr);
    EXPECT_EQ(mesh->category, RoboticsAssetCategory::Mesh);
    EXPECT_EQ(mesh->default_drop_behavior, AssetDropBehavior::CreateMeshNode);

    const auto* mat = snap.FindByResPath("res://materials/aluminum.jres");
    ASSERT_NE(mat, nullptr);
    EXPECT_EQ(mat->category, RoboticsAssetCategory::Material);
    EXPECT_EQ(mat->default_drop_behavior, AssetDropBehavior::ApplyMaterialResource);

    const auto* top_level_mat = snap.FindByResPath("res://materials/safety_orange.jres");
    ASSERT_NE(top_level_mat, nullptr);
    EXPECT_EQ(top_level_mat->category, RoboticsAssetCategory::Material);
    EXPECT_EQ(top_level_mat->default_drop_behavior, AssetDropBehavior::ApplyMaterialResource);
    EXPECT_EQ(top_level_mat->root_type, "PBRMaterial3D");
    EXPECT_EQ(top_level_mat->root_name, "SafetyOrange");

    const auto* script = snap.FindByResPath("res://scripts/controller.py");
    ASSERT_NE(script, nullptr);
    EXPECT_EQ(script->category, RoboticsAssetCategory::Script);
}

TEST(TestAssetIndex, SuppressesSidecarMeshesAndHiddenDirectoriesByDefault) {
    TempProjectDir proj("gobot_s246a_sidecar_and_hidden");
    proj.WriteFile("assets/scenes/bot.jscn", MakeDualArmRobotJscn());
    proj.WriteFile("assets/scenes/bot.meshes/mesh_0000.ply", "ply\nend_header\n");
    proj.WriteFile("assets/scenes/bot.meshes/mesh_0001.ply", "ply\nend_header\n");
    proj.WriteFile(".git/HEAD", "ref: refs/heads/master\n");
    proj.WriteFile(".hidden/secret.jscn", MakeWorkpieceJscn());

    const AssetIndexSnapshot snap = ProjectAssetIndex::ScanProjectSync(proj.root.string());
    ASSERT_TRUE(snap.ok);
    EXPECT_EQ(snap.FindByResPath("res://.git/HEAD"), nullptr);
    EXPECT_EQ(snap.FindByResPath("res://.hidden/secret.jscn"), nullptr);

    const auto* sidecar = snap.FindByResPath("res://assets/scenes/bot.meshes/mesh_0000.ply");
    ASSERT_NE(sidecar, nullptr);
    EXPECT_TRUE(sidecar->is_internal_sidecar);

    AssetIndexQuery default_q;
    const auto default_hits = snap.Query(default_q);
    ASSERT_EQ(default_hits.size(), 1u);
    EXPECT_EQ(snap.entries[default_hits[0]].res_path, "res://assets/scenes/bot.jscn");

    AssetIndexQuery with_sidecars;
    with_sidecars.include_internal_sidecars = true;
    EXPECT_EQ(snap.Query(with_sidecars).size(), 3u);
}

TEST(TestAssetIndex, IncrementalScanReusesUnchangedAndReparsesOnlyModified) {
    TempProjectDir proj("gobot_s246a_incremental");
    proj.WriteFile("robots/dual_arm.jscn", MakeDualArmRobotJscn());
    const auto tool_path = proj.WriteFile("tools/hybrid_gripper.jscn", MakeHybridGripperJscn());
    proj.WriteFile("props/container.jscn", MakeWorkpieceJscn());

    const AssetIndexSnapshot snap1 = ProjectAssetIndex::ScanProjectSync(proj.root.string());
    ASSERT_TRUE(snap1.ok);
    EXPECT_EQ(snap1.reparsed_count, 3u);
    EXPECT_EQ(snap1.reused_from_cache_count, 0u);

    const AssetIndexSnapshot snap2 = ProjectAssetIndex::ScanProjectSync(proj.root.string(), {}, &snap1);
    ASSERT_TRUE(snap2.ok);
    EXPECT_EQ(snap2.reparsed_count, 0u);
    EXPECT_EQ(snap2.reused_from_cache_count, 3u);

    // Modify one file (changes size -> guaranteed cache miss regardless of filesystem mtime granularity).
    proj.WriteFile("tools/hybrid_gripper.jscn", MakeHybridGripperJscn() + "\n   \n");
    const AssetIndexSnapshot snap3 = ProjectAssetIndex::ScanProjectSync(proj.root.string(), {}, &snap2);
    ASSERT_TRUE(snap3.ok);
    EXPECT_EQ(snap3.reparsed_count, 1u);
    EXPECT_EQ(snap3.reused_from_cache_count, 2u);
    EXPECT_NE(snap3.FindByResPath("res://tools/hybrid_gripper.jscn")->file_size_bytes,
              snap2.FindByResPath("res://tools/hybrid_gripper.jscn")->file_size_bytes);
    (void)tool_path;
}

TEST(TestAssetIndex, EvaluatesJoint3DMountCompatibilityAndRejectsIncompatibleWithReasons) {
    TempProjectDir proj("gobot_s246a_compatibility");
    proj.WriteFile("tools/hybrid_iso50.jscn", MakeHybridGripperJscn());
    proj.WriteFile("tools/mag_iso80.jscn", MakeMagneticPadToolJscn());
    proj.WriteFile("robots/two_root.jscn", MakeMultiRootRobotJscn());
    proj.WriteFile("props/container.jscn", MakeWorkpieceJscn());
    proj.WriteFile("cells/assembly_cell.jscn", MakeWorkstationJscn());

    const AssetIndexSnapshot snap = ProjectAssetIndex::ScanProjectSync(proj.root.string());
    ASSERT_TRUE(snap.ok);

    // Open terminal Joint3D requiring mount interface tag "iso_50"
    AssetSelectionContext joint_sel;
    joint_sel.has_selection = true;
    joint_sel.owner_scene_path = "res://cells/assembly_cell.jscn";
    joint_sel.selected_is_mount_joint = true;
    joint_sel.required_mount_interface_tags = {"iso_50"};

    const auto ok_hybrid = ProjectAssetIndex::EvaluateCompatibility(
            *snap.FindByResPath("res://tools/hybrid_iso50.jscn"), joint_sel);
    EXPECT_TRUE(ok_hybrid.compatible);
    EXPECT_EQ(ok_hybrid.kind, AssetMountCompatibilityKind::MountableOnJoint);

    const auto bad_tag = ProjectAssetIndex::EvaluateCompatibility(
            *snap.FindByResPath("res://tools/mag_iso80.jscn"), joint_sel);
    EXPECT_FALSE(bad_tag.compatible);
    EXPECT_EQ(bad_tag.kind, AssetMountCompatibilityKind::Incompatible);
    EXPECT_NE(bad_tag.reason.find("iso_50"), std::string::npos);

    const auto bad_two_root = ProjectAssetIndex::EvaluateCompatibility(
            *snap.FindByResPath("res://robots/two_root.jscn"), joint_sel);
    EXPECT_FALSE(bad_two_root.compatible);
    EXPECT_NE(bad_two_root.reason.find("2 top-level physical links"), std::string::npos);

    const auto bad_prop = ProjectAssetIndex::EvaluateCompatibility(
            *snap.FindByResPath("res://props/container.jscn"), joint_sel);
    EXPECT_FALSE(bad_prop.compatible);
    EXPECT_NE(bad_prop.reason.find("Robot3D"), std::string::npos);

    // Self-reference cycle rejection (direct owner and enclosing ancestor scene instance)
    AssetSelectionContext self_cycle = joint_sel;
    self_cycle.owner_scene_path = "res://tools/hybrid_iso50.jscn";
    const auto bad_cycle = ProjectAssetIndex::EvaluateCompatibility(
            *snap.FindByResPath("res://tools/hybrid_iso50.jscn"), self_cycle);
    EXPECT_FALSE(bad_cycle.compatible);
    EXPECT_NE(bad_cycle.reason.find("cycle"), std::string::npos);

    AssetSelectionContext ancestor_cycle = joint_sel;
    ancestor_cycle.owner_scene_path.clear();
    ancestor_cycle.enclosing_scene_paths = {"res://tools/hybrid_iso50.jscn"};
    const auto bad_ancestor = ProjectAssetIndex::EvaluateCompatibility(
            *snap.FindByResPath("res://tools/hybrid_iso50.jscn"), ancestor_cycle);
    EXPECT_FALSE(bad_ancestor.compatible);
    EXPECT_NE(bad_ancestor.reason.find("ancestor"), std::string::npos);

    // Contextual query returns ONLY compatible tool
    AssetIndexQuery compat_q;
    compat_q.only_compatible_with_selection = true;
    compat_q.selection_context = joint_sel;
    const auto compat_hits = snap.Query(compat_q);
    ASSERT_EQ(compat_hits.size(), 1u);
    EXPECT_EQ(snap.entries[compat_hits[0]].res_path, "res://tools/hybrid_iso50.jscn");

    // Selected already-mounted tool instance -> ReplaceExistingInstance
    AssetSelectionContext replace_sel;
    replace_sel.has_selection = true;
    replace_sel.selected_is_mounted_tool_instance = true;
    const auto replace_res = ProjectAssetIndex::EvaluateCompatibility(
            *snap.FindByResPath("res://tools/mag_iso80.jscn"), replace_sel);
    EXPECT_TRUE(replace_res.compatible);
    EXPECT_EQ(replace_res.kind, AssetMountCompatibilityKind::ReplaceExistingInstance);
}

TEST(TestAssetIndex, AsyncWorkerScansAndHandlesInvalidationCleanly) {
    TempProjectDir proj("gobot_s246a_async_worker");
    proj.WriteFile("robots/dual_arm.jscn", MakeDualArmRobotJscn());
    proj.WriteFile("tools/hybrid_gripper.jscn", MakeHybridGripperJscn());

    ProjectAssetIndexWorker worker;
    ASSERT_NE(worker.RequestScan(proj.root.string()), 0u);
    ASSERT_TRUE(worker.WaitForIdleForTesting());
    auto snap = worker.PollCompletedSnapshot();
    ASSERT_TRUE(snap.has_value());
    ASSERT_NE(*snap, nullptr);
    EXPECT_TRUE((*snap)->ok);
    EXPECT_EQ((*snap)->entries.size(), 2u);

    // Incremental background rescan reuses prior snapshot entries.
    ASSERT_NE(worker.RequestScan(proj.root.string(), {}, *snap), 0u);
    ASSERT_TRUE(worker.WaitForIdleForTesting());
    auto snap2 = worker.PollCompletedSnapshot();
    ASSERT_TRUE(snap2.has_value());
    EXPECT_EQ((*snap2)->reused_from_cache_count, 2u);
    EXPECT_EQ((*snap2)->reparsed_count, 0u);
}

TEST(TestAssetIndex, SyntheticTenThousandEntriesSearchFilterPerformanceBudget) {
    constexpr std::size_t kEntryCount = 10000;
    AssetIndexSnapshot snap;
    snap.ok = true;
    snap.project_root = "/synthetic_10k_benchmark";
    snap.entries.reserve(kEntryCount);

    for (std::size_t i = 0; i < kEntryCount; ++i) {
        AssetMetadataEntry e;
        const std::size_t bucket = i % 10u;
        e.file_size_bytes = 1024u + (i * 37u);
        e.mtime_ns = static_cast<std::int64_t>(1700000000000LL + i);
        if (bucket == 0u) {
            e.res_path = "res://tools/vacuum/suction_tool_" + std::to_string(i) + ".jscn";
            e.file_kind = AssetFileKind::SceneJscn;
            e.category = RoboticsAssetCategory::EndEffectorTool;
            e.default_drop_behavior = AssetDropBehavior::MountOrReplaceTool;
            e.root_type = "Robot3D";
            e.is_mountable_tool_candidate = true;
            e.root_physical_link_count = 1u;
            e.single_root_link_name = "palm";
            e.tool_mechanism_flags = ToolMechanism_Vacuum;
            e.sensor_flags = SensorCapability_AttachmentPad;
            e.groups = {"mount:iso_50", "vacuum"};
            e.semantic_label = "suction_end_effector";
        } else if (bucket == 1u) {
            e.res_path = "res://tools/hybrid/hybrid_gripper_" + std::to_string(i) + ".jscn";
            e.file_kind = AssetFileKind::SceneJscn;
            e.category = RoboticsAssetCategory::EndEffectorTool;
            e.default_drop_behavior = AssetDropBehavior::MountOrReplaceTool;
            e.root_type = "Robot3D";
            e.is_mountable_tool_candidate = true;
            e.root_physical_link_count = 1u;
            e.single_root_link_name = "palm";
            e.tool_mechanism_flags = ToolMechanism_Vacuum | ToolMechanism_JawGripper | ToolMechanism_Hybrid;
            e.sensor_flags = SensorCapability_AttachmentPad;
            e.groups = {"mount:iso_50", "hybrid"};
            e.semantic_label = "hybrid_gripper";
        } else if (bucket == 2u) {
            e.res_path = "res://robots/arm_" + std::to_string(i) + ".jscn";
            e.file_kind = AssetFileKind::SceneJscn;
            e.category = RoboticsAssetCategory::Robot;
            e.root_type = "Robot3D";
            e.actuated_dof_count = 6u;
            e.open_mount_socket_names = {"tool_flange_joint"};
        } else if (bucket == 3u) {
            e.res_path = "res://sensors/stereo_cam_" + std::to_string(i) + ".jscn";
            e.file_kind = AssetFileKind::SceneJscn;
            e.category = RoboticsAssetCategory::SensorAssembly;
            e.root_type = "Camera3D";
            e.camera_count = 2u;
            e.sensor_flags = SensorCapability_StereoCamera;
        } else if (bucket == 4u) {
            e.res_path = "res://props/workpiece_" + std::to_string(i) + ".jscn";
            e.file_kind = AssetFileKind::SceneJscn;
            e.category = RoboticsAssetCategory::WorkpieceOrProp;
            e.root_type = "RigidBody3D";
        } else if (bucket == 5u) {
            e.res_path = "res://robots/arm_" + std::to_string(i) + ".meshes/part.ply";
            e.file_kind = AssetFileKind::Mesh;
            e.category = RoboticsAssetCategory::Mesh;
            e.is_internal_sidecar = true;
        } else {
            e.res_path = "res://meshes/part_" + std::to_string(i) + ".obj";
            e.file_kind = AssetFileKind::Mesh;
            e.category = RoboticsAssetCategory::Mesh;
            e.root_type = "Mesh";
        }
        snap.entries.push_back(ProjectAssetIndex::BuildSyntheticEntryForTesting(std::move(e)));
    }
    snap.RebuildDerivedTables();
    ASSERT_EQ(snap.entries.size(), kEntryCount);

    AssetIndexQuery q;
    q.category = RoboticsAssetCategory::EndEffectorTool;
    q.required_tool_mechanism_mask = ToolMechanism_Hybrid;
    q.only_mountable_tools = true;
    q.required_mount_interface_tag = "iso_50";
    q.search_text = "hybrid gripper";

    // Warmup + 40 timed queries to report P50/P95 latency without flaky strict CI wall-clock assertions.
    ASSERT_EQ(snap.Query(q).size(), 1000u);
    std::vector<double> durations_ms;
    durations_ms.reserve(40);
    for (int iter = 0; iter < 40; ++iter) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto hits = snap.Query(q);
        const auto t1 = std::chrono::steady_clock::now();
        ASSERT_EQ(hits.size(), 1000u);
        durations_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(durations_ms.begin(), durations_ms.end());
    const double p50_ms = durations_ms[durations_ms.size() / 2u];
    const double p95_ms = durations_ms[(durations_ms.size() * 95u) / 100u];
    std::cout << "[S2.4.6a Perf] 10,000-entry search+filter: P50=" << p50_ms
              << " ms, P95=" << p95_ms << " ms (target <= 10 ms)" << std::endl;
    // Generous CI-safe upper sanity guard (10x budget) to catch accidental O(N^2) regressions only.
    EXPECT_LT(p95_ms, 100.0);
}

TEST(TestAssetIndex, DiffSnapshotsAndTransitiveReverseDependenciesHandleMultiHopDeleteRecreateAndCycles) {
    TempProjectDir dir("gobot_s246_diff_transitive");

    // 4-hop chain: Texture -> Material (.jres) -> Tool (.jscn) -> Robot (.jscn) -> Workstation (.jscn)
    // Plus Mesh (.obj) -> Tool (.jscn), Mesh (.obj) -> URDF, and an unrelated prop scene.
    const auto tex_path = dir.WriteFile("textures/paint.png", "PNG_V1");
    const auto mesh_path = dir.WriteFile("meshes/jaw.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    dir.WriteFile("materials/jaw_mat.jres", R"JSON({
  "__VERSION__": 1,
  "__META_TYPE__": "RESOURCE",
  "__TYPE__": "PBRMaterial3D",
  "__EXT_RESOURCES__": [
    {"__ID__": "tex0", "__TYPE__": "Image", "__PATH__": "res://textures/paint.png"}
  ],
  "__RESOURCE__": {"resource_name": "JawMat"}
})JSON");
    dir.WriteFile("tools/jaw_tool.jscn", R"JSON({
  "__VERSION__": 1,
  "__META_TYPE__": "SCENE",
  "__TYPE__": "PackedScene",
  "__EXT_RESOURCES__": [
    {"__ID__": "m0", "__TYPE__": "Mesh", "__PATH__": "res://meshes/jaw.obj"},
    {"__ID__": "mat0", "__TYPE__": "PBRMaterial3D", "__PATH__": "res://materials/jaw_mat.jres"}
  ],
  "__NODES__": [
    {"name": "JawTool", "type": "Robot3D", "parent": -1, "properties": {}},
    {"name": "palm", "type": "Link3D", "parent": 0, "properties": {}}
  ]
})JSON");
    dir.WriteFile("robots/arm.jscn", R"JSON({
  "__VERSION__": 1,
  "__META_TYPE__": "SCENE",
  "__TYPE__": "PackedScene",
  "__EXT_RESOURCES__": [
    {"__ID__": "t0", "__TYPE__": "PackedScene", "__PATH__": "res://tools/jaw_tool.jscn"}
  ],
  "__NODES__": [
    {"name": "Arm", "type": "Robot3D", "parent": -1, "properties": {}},
    {"name": "tool_inst", "type": "Robot3D", "parent": 0, "instance": "ExtResource(t0)", "properties": {}}
  ]
})JSON");
    dir.WriteFile("cells/workstation.jscn", R"JSON({
  "__VERSION__": 1,
  "__META_TYPE__": "SCENE",
  "__TYPE__": "PackedScene",
  "__EXT_RESOURCES__": [
    {"__ID__": "r0", "__TYPE__": "PackedScene", "__PATH__": "res://robots/arm.jscn"}
  ],
  "__NODES__": [
    {"name": "Workstation", "type": "Node3D", "parent": -1, "properties": {}},
    {"name": "arm_inst", "type": "Robot3D", "parent": 0, "instance": "ExtResource(r0)", "properties": {}}
  ]
})JSON");
    dir.WriteFile("models/jaw_arm.urdf", R"XML(<?xml version="1.0"?>
<robot name="jaw_arm">
  <link name="base"><visual><geometry><mesh filename="../meshes/jaw.obj"/></geometry></visual></link>
</robot>
)XML");
    dir.WriteFile("props/unrelated_box.jscn", R"JSON({
  "__VERSION__": 1,
  "__META_TYPE__": "SCENE",
  "__TYPE__": "PackedScene",
  "__EXT_RESOURCES__": [],
  "__NODES__": [
    {"name": "UnrelatedBox", "type": "RigidBody3D", "parent": -1, "properties": {}}
  ]
})JSON");

    const AssetIndexSnapshot snap1 = ProjectAssetIndex::ScanProjectSync(dir.root.string());
    ASSERT_TRUE(snap1.ok);

    // Direct and transitive reverse dependencies from leaf Mesh and leaf Texture.
    EXPECT_EQ(snap1.GetReverseAssetReferences("res://meshes/jaw.obj"),
              std::vector<std::string>({"res://models/jaw_arm.urdf", "res://tools/jaw_tool.jscn"}));
    EXPECT_EQ(snap1.GetTransitiveReverseAssetReferences("res://meshes/jaw.obj"),
              std::vector<std::string>({"res://cells/workstation.jscn",
                                        "res://models/jaw_arm.urdf",
                                        "res://robots/arm.jscn",
                                        "res://tools/jaw_tool.jscn"}));
    EXPECT_EQ(snap1.GetTransitiveReverseAssetReferences("res://textures/paint.png"),
              std::vector<std::string>({"res://cells/workstation.jscn",
                                        "res://materials/jaw_mat.jres",
                                        "res://robots/arm.jscn",
                                        "res://tools/jaw_tool.jscn"}));

    // Identical rescan produces an empty diff.
    const AssetIndexSnapshot snap_same = ProjectAssetIndex::ScanProjectSync(dir.root.string(), {}, &snap1);
    ASSERT_TRUE(snap_same.ok);
    EXPECT_TRUE(ProjectAssetIndex::DiffSnapshots(&snap1, &snap_same).Empty());

    // 1. Modify leaf mesh -> Mesh, Tool, Robot, Workstation, and URDF are affected; unrelated_box is NOT.
    dir.WriteFile("meshes/jaw.obj", "v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n# edited\n");
    std::filesystem::last_write_time(
            mesh_path, std::filesystem::last_write_time(mesh_path) + std::chrono::seconds(2));
    const AssetIndexSnapshot snap2 = ProjectAssetIndex::ScanProjectSync(dir.root.string(), {}, &snap1);
    ASSERT_TRUE(snap2.ok);
    const AssetIndexDiff diff_mod = ProjectAssetIndex::DiffSnapshots(&snap1, &snap2);
    EXPECT_EQ(diff_mod.modified_paths, std::vector<std::string>({"res://meshes/jaw.obj"}));
    EXPECT_TRUE(diff_mod.added_paths.empty());
    EXPECT_TRUE(diff_mod.removed_paths.empty());
    EXPECT_EQ(diff_mod.affected_paths,
              std::vector<std::string>({"res://cells/workstation.jscn",
                                        "res://meshes/jaw.obj",
                                        "res://models/jaw_arm.urdf",
                                        "res://robots/arm.jscn",
                                        "res://tools/jaw_tool.jscn"}));

    // 2. Delete leaf texture -> Texture, Material, Tool, Robot, Workstation all affected via prev graph.
    ASSERT_TRUE(std::filesystem::remove(tex_path));
    const AssetIndexSnapshot snap3 = ProjectAssetIndex::ScanProjectSync(dir.root.string(), {}, &snap2);
    ASSERT_TRUE(snap3.ok);
    const AssetIndexDiff diff_del = ProjectAssetIndex::DiffSnapshots(&snap2, &snap3);
    EXPECT_EQ(diff_del.removed_paths, std::vector<std::string>({"res://textures/paint.png"}));
    EXPECT_EQ(diff_del.affected_paths,
              std::vector<std::string>({"res://cells/workstation.jscn",
                                        "res://materials/jaw_mat.jres",
                                        "res://robots/arm.jscn",
                                        "res://textures/paint.png",
                                        "res://tools/jaw_tool.jscn"}));

    // 3. Recreate leaf texture -> Texture, Material, Tool, Robot, Workstation all affected via current graph.
    dir.WriteFile("textures/paint.png", "PNG_V2_RECREATED");
    const AssetIndexSnapshot snap4 = ProjectAssetIndex::ScanProjectSync(dir.root.string(), {}, &snap3);
    ASSERT_TRUE(snap4.ok);
    const AssetIndexDiff diff_recreate = ProjectAssetIndex::DiffSnapshots(&snap3, &snap4);
    EXPECT_EQ(diff_recreate.added_paths, std::vector<std::string>({"res://textures/paint.png"}));
    EXPECT_EQ(diff_recreate.affected_paths,
              std::vector<std::string>({"res://cells/workstation.jscn",
                                        "res://materials/jaw_mat.jres",
                                        "res://robots/arm.jscn",
                                        "res://textures/paint.png",
                                        "res://tools/jaw_tool.jscn"}));

    // 4. Cyclic scene references must terminate cleanly without infinite recursion.
    AssetIndexSnapshot cyc_a;
    cyc_a.ok = true;
    AssetMetadataEntry ca;
    ca.res_path = "res://a.jscn";
    ca.referenced_scene_paths = {"res://b.jscn"};
    ca.mtime_ns = 1;
    AssetMetadataEntry cb;
    cb.res_path = "res://b.jscn";
    cb.referenced_scene_paths = {"res://a.jscn"};
    cb.mtime_ns = 1;
    cyc_a.entries.push_back(ProjectAssetIndex::BuildSyntheticEntryForTesting(ca));
    cyc_a.entries.push_back(ProjectAssetIndex::BuildSyntheticEntryForTesting(cb));
    cyc_a.RebuildDerivedTables();

    AssetIndexSnapshot cyc_b = cyc_a;
    cyc_b.entries[0].mtime_ns = 2;
    cyc_b.RebuildDerivedTables();
    const AssetIndexDiff cyc_diff = ProjectAssetIndex::DiffSnapshots(&cyc_a, &cyc_b);
    EXPECT_EQ(cyc_diff.affected_paths, std::vector<std::string>({"res://a.jscn", "res://b.jscn"}));
}

TEST(TestAssetIndex, ValidatesJresHeaderVersionMetaTypeAndDistinguishesMaterialSubtypes) {
    TempProjectDir proj("gobot_asset_compat_jres_validation");

    // Valid canonical v1 resources covering Material hierarchy vs non-Material categories.
    proj.WriteFile("materials/base_mat.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"Material","__RESOURCE__":{"resource_name":"BaseMat"}})");
    proj.WriteFile("materials/pbr_mat.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"PBRMaterial3D","__RESOURCE__":{"resource_name":"PbrMat"}})");
    proj.WriteFile("materials/tex_res.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"Texture2D","__RESOURCE__":{"resource_name":"TexRes"}})");
    proj.WriteFile("materials/shader_res.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"Shader","__RESOURCE__":{"resource_name":"ShaderRes"}})");
    proj.WriteFile("materials/phys_mat.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"PhysicsMaterial3D","__RESOURCE__":{"resource_name":"PhysMat"}})");
    proj.WriteFile("terrain/rough_terrain.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"TerrainGeneratorConfig","__RESOURCE__":{"seed":7}})");
    proj.WriteFile("textures/carton_img.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"Image","__RESOURCE__":{}})");

    // Invalid .jres and .jscn documents: retained in index with parse_ok=false and diagnostic errors.
    proj.WriteFile("bad/future_v3.jres",
                   R"({"__VERSION__":3,"__META_TYPE__":"RESOURCE","__TYPE__":"TerrainGeneratorConfig","__RESOURCE__":{}})");
    proj.WriteFile("bad/legacy_v0.jres",
                   R"({"__VERSION__":0,"__META_TYPE__":"RESOURCE","__TYPE__":"PBRMaterial3D","__RESOURCE__":{}})");
    proj.WriteFile("bad/missing_version.jres",
                   R"({"__META_TYPE__":"RESOURCE","__TYPE__":"PBRMaterial3D","__RESOURCE__":{}})");
    proj.WriteFile("bad/scene_in_jres.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"SCENE","__TYPE__":"PackedScene","__NODES__":[]})");
    proj.WriteFile("bad/missing_type.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__RESOURCE__":{"__TYPE__":"PBRMaterial3D"}})");
    proj.WriteFile("bad/missing_resource_obj.jres",
                   R"({"__VERSION__":1,"__META_TYPE__":"RESOURCE","__TYPE__":"PBRMaterial3D"})");
    proj.WriteFile("bad/future_v3_scene.jscn",
                   R"({"__VERSION__":3,"__META_TYPE__":"SCENE","__TYPE__":"PackedScene","__NODES__":[{"type":"Node3D","name":"Root","parent":-1,"properties":{}}]})");

    const AssetIndexSnapshot snap = ProjectAssetIndex::ScanProjectSync(proj.root.string());
    ASSERT_TRUE(snap.ok) << snap.error;

    // Reflection-based Material subtype check.
    EXPECT_TRUE(ProjectAssetIndex::IsMaterialResourceType("Material"));
    EXPECT_TRUE(ProjectAssetIndex::IsMaterialResourceType("PBRMaterial3D"));
    EXPECT_FALSE(ProjectAssetIndex::IsMaterialResourceType("PhysicsMaterial3D"));
    EXPECT_FALSE(ProjectAssetIndex::IsMaterialResourceType("Texture2D"));
    EXPECT_FALSE(ProjectAssetIndex::IsMaterialResourceType("Shader"));
    EXPECT_FALSE(ProjectAssetIndex::IsMaterialResourceType("TerrainGeneratorConfig"));
    EXPECT_FALSE(ProjectAssetIndex::IsMaterialResourceType("Image"));
    EXPECT_FALSE(ProjectAssetIndex::IsMaterialResourceType(""));

    // Valid Material and PBRMaterial3D get ApplyMaterialResource.
    for (const char* path : {"res://materials/base_mat.jres", "res://materials/pbr_mat.jres"}) {
        const auto* e = snap.FindByResPath(path);
        ASSERT_NE(e, nullptr) << path;
        EXPECT_TRUE(e->parse_ok) << path << ": " << e->parse_error;
        EXPECT_TRUE(e->parse_error.empty()) << path;
        EXPECT_EQ(e->category, RoboticsAssetCategory::Material) << path;
        EXPECT_EQ(e->default_drop_behavior, AssetDropBehavior::ApplyMaterialResource) << path;
    }

    // Texture2D and Shader belong to Material category for browsing, but are NOT render Material resources.
    for (const char* path : {"res://materials/tex_res.jres", "res://materials/shader_res.jres"}) {
        const auto* e = snap.FindByResPath(path);
        ASSERT_NE(e, nullptr) << path;
        EXPECT_TRUE(e->parse_ok) << path << ": " << e->parse_error;
        EXPECT_EQ(e->category, RoboticsAssetCategory::Material) << path;
        EXPECT_EQ(e->default_drop_behavior, AssetDropBehavior::None) << path;
    }

    // PhysicsMaterial3D, TerrainGeneratorConfig, and Image are valid non-Material resources.
    for (const char* path : {"res://materials/phys_mat.jres",
                             "res://terrain/rough_terrain.jres",
                             "res://textures/carton_img.jres"}) {
        const auto* e = snap.FindByResPath(path);
        ASSERT_NE(e, nullptr) << path;
        EXPECT_TRUE(e->parse_ok) << path << ": " << e->parse_error;
        EXPECT_EQ(e->category, RoboticsAssetCategory::Other) << path;
        EXPECT_EQ(e->default_drop_behavior, AssetDropBehavior::None) << path;
    }

    // Every invalid document is retained with parse_ok=false, diagnostic parse_error, and DropBehavior::None.
    const auto* future_jres = snap.FindByResPath("res://bad/future_v3.jres");
    ASSERT_NE(future_jres, nullptr);
    EXPECT_FALSE(future_jres->parse_ok);
    EXPECT_NE(future_jres->parse_error.find("version 3"), std::string::npos) << future_jres->parse_error;
    EXPECT_EQ(future_jres->category, RoboticsAssetCategory::Other);
    EXPECT_EQ(future_jres->default_drop_behavior, AssetDropBehavior::None);

    const auto* legacy_jres = snap.FindByResPath("res://bad/legacy_v0.jres");
    ASSERT_NE(legacy_jres, nullptr);
    EXPECT_FALSE(legacy_jres->parse_ok);
    EXPECT_NE(legacy_jres->parse_error.find("version 0"), std::string::npos) << legacy_jres->parse_error;
    EXPECT_EQ(legacy_jres->default_drop_behavior, AssetDropBehavior::None);

    const auto* missing_ver = snap.FindByResPath("res://bad/missing_version.jres");
    ASSERT_NE(missing_ver, nullptr);
    EXPECT_FALSE(missing_ver->parse_ok);
    EXPECT_NE(missing_ver->parse_error.find("__VERSION__"), std::string::npos) << missing_ver->parse_error;
    EXPECT_EQ(missing_ver->default_drop_behavior, AssetDropBehavior::None);

    const auto* scene_in_jres = snap.FindByResPath("res://bad/scene_in_jres.jres");
    ASSERT_NE(scene_in_jres, nullptr);
    EXPECT_FALSE(scene_in_jres->parse_ok);
    EXPECT_NE(scene_in_jres->parse_error.find("RESOURCE"), std::string::npos) << scene_in_jres->parse_error;
    EXPECT_EQ(scene_in_jres->default_drop_behavior, AssetDropBehavior::None);

    const auto* missing_type = snap.FindByResPath("res://bad/missing_type.jres");
    ASSERT_NE(missing_type, nullptr);
    EXPECT_FALSE(missing_type->parse_ok);
    EXPECT_NE(missing_type->parse_error.find("__TYPE__"), std::string::npos) << missing_type->parse_error;
    EXPECT_EQ(missing_type->default_drop_behavior, AssetDropBehavior::None);

    const auto* missing_res_obj = snap.FindByResPath("res://bad/missing_resource_obj.jres");
    ASSERT_NE(missing_res_obj, nullptr);
    EXPECT_FALSE(missing_res_obj->parse_ok);
    EXPECT_NE(missing_res_obj->parse_error.find("__RESOURCE__"), std::string::npos) << missing_res_obj->parse_error;
    EXPECT_EQ(missing_res_obj->default_drop_behavior, AssetDropBehavior::None);

    const auto* future_jscn = snap.FindByResPath("res://bad/future_v3_scene.jscn");
    ASSERT_NE(future_jscn, nullptr);
    EXPECT_FALSE(future_jscn->parse_ok);
    EXPECT_NE(future_jscn->parse_error.find("version 3"), std::string::npos) << future_jscn->parse_error;
    EXPECT_EQ(future_jscn->category, RoboticsAssetCategory::Other);
    EXPECT_EQ(future_jscn->default_drop_behavior, AssetDropBehavior::None);
}

} // namespace
