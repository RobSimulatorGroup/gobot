/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"

#include <gobot/editor/imgui/scene_bundle_panel.hpp>
#include <gobot/editor/scene_authoring.hpp>
#include <gobot/editor/scene_bundle_async_worker.hpp>
#include <gobot/scene/attachment_pad_3d.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/physics_settings.hpp>
#include <gobot/scene/rigid_body_3d.hpp>
#include <gobot/scene/scene_bundle_workflow.hpp>
#include <gobot/scene/scene_descriptor.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace {

using namespace gobot;

std::string ReadWholeFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    EXPECT_TRUE(ifs.is_open()) << "Failed to open: " << path;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void WriteWholeFile(const std::filesystem::path& path, const std::string& bytes) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << "Failed to write: " << path;
    ofs << bytes;
    ofs.flush();
    ASSERT_TRUE(ofs.good());
}

void AddBoxCollision(Node3D* parent,
                     const std::string& name,
                     const Vector3& size,
                     const std::string& stable_id = {},
                     const Vector3& local_pos = Vector3::Zero()) {
    auto* col = Object::New<CollisionShape3D>();
    col->SetName(name);
    if (!stable_id.empty()) {
        col->SetStableId(stable_id);
    }
    auto shape = MakeRef<BoxShape3D>();
    shape->SetSize(size);
    col->SetShape(shape);
    col->SetPosition(local_pos);
    parent->AddChild(col);
}

struct SceneBundleEditorFixture {
    std::filesystem::path temp_dir;
    ProjectSettings settings;
    SimulationServer simulation_server;
    RenderServer render_server;
    Ref<ResourceFormatLoaderScene> scene_loader;
    Ref<ResourceFormatSaverScene> scene_saver;
    SceneTree* tree{nullptr};
    Editor* editor{nullptr};
    Node* edited_parent{nullptr};

    explicit SceneBundleEditorFixture(const std::string& folder_name) {
        temp_dir = std::filesystem::temp_directory_path() / folder_name;
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
        std::filesystem::create_directories(temp_dir / "assets", ec);
        EXPECT_FALSE(ec);
        EXPECT_TRUE(settings.SetProjectPath(temp_dir.string()));

        scene_loader = MakeRef<ResourceFormatLoaderScene>();
        scene_saver = MakeRef<ResourceFormatSaverScene>();
        ResourceLoader::AddResourceFormatLoader(scene_loader, true);
        ResourceSaver::AddResourceFormatSaver(scene_saver, true);

        tree = Object::New<SceneTree>();
        tree->Initialize();
        editor = Object::New<Editor>();
        tree->GetRoot()->AddChild(editor);

        Node* edited_root = editor->GetEditedSceneRoot();
        EXPECT_NE(edited_root, nullptr);
        if (edited_root != nullptr) {
            edited_parent = edited_root->GetParent();
            if (edited_parent != nullptr) {
                editor->RemoveChild(edited_parent);
                tree->GetRoot()->AddChild(edited_parent);
            }
        }
    }

    ~SceneBundleEditorFixture() {
        Editor::SetDirtyAssetProvider({});
        if (editor != nullptr) {
            editor->StopScenePlaySession();
            if (edited_parent != nullptr && tree != nullptr) {
                tree->GetRoot()->RemoveChild(edited_parent);
                editor->AddChild(edited_parent);
            }
            Object::Delete(editor);
        }
        if (tree != nullptr) {
            tree->Finalize();
            Object::Delete(tree);
        }
        SceneAuthoring::InvalidateAssetCache();
        if (scene_saver.IsValid()) {
            ResourceSaver::RemoveResourceFormatSaver(scene_saver);
        }
        if (scene_loader.IsValid()) {
            ResourceLoader::RemoveResourceFormatLoader(scene_loader);
        }
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
    }

    Node3D* Root() const { return editor->GetEditedSceneRoot(); }
    EngineContext* Context() const { return editor->GetEngineContext(); }
    SceneBundlePanel* Panel() const { return editor->GetSceneBundlePanel(); }
};

void SaveToolSubScene(const std::string& res_path,
                      const std::string& tool_name,
                      double pad_max_peel_nm,
                      const Vector3& palm_box_size) {
    auto* tool = Object::New<Robot3D>();
    tool->SetName(tool_name);
    tool->SetStableId("tool_root");

    auto* palm = Object::New<Link3D>();
    palm->SetName("palm_link");
    palm->SetStableId("palm_link");
    palm->SetMass(0.35);
    AddBoxCollision(palm, "palm_col", palm_box_size, "palm_col");
    tool->AddChild(palm);

    auto* pad = Object::New<AttachmentPad3D>();
    pad->SetName("suction_pad");
    pad->SetStableId("suction_pad");
    pad->SetMaxNormalTensionN(80.0);
    pad->SetMaxPeelMomentNm(pad_max_peel_nm);
    pad->SetOverloadBreakTimeS(0.05);
    pad->SetPosition(Vector3(0.0, 0.0, 0.03));
    palm->AddChild(pad);

    Ref<PackedScene> packed = MakeRef<PackedScene>();
    ASSERT_TRUE(packed->Pack(tool));
    ASSERT_TRUE(ResourceSaver::Save(packed, res_path));
    Object::Delete(tool);
}

void BuildModularWorkstationInEditor(SceneBundleEditorFixture& f,
                                     const std::string& tool_v1_path,
                                     bool leave_prop_missing_stable_id = false) {
    SaveToolSubScene(tool_v1_path, "VacuumToolV1", 4.0, Vector3(0.08, 0.08, 0.04));

    auto* ps = Object::New<PhysicsSettings>();
    ps->SetName("PhysicsSettings");
    ps->SetFixedTimeStep(0.002);
    ps->SetIterations(50);
    f.Root()->AddChild(ps);

    auto* robot = Object::New<Robot3D>();
    robot->SetName("DualArmBot");
    robot->SetStableId("dual_arm_bot");
    f.Root()->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetMass(10.0);
    AddBoxCollision(base, "base_col", Vector3(0.4, 0.4, 0.2), "base_col");
    robot->AddChild(base);

    auto* arm = Object::New<Link3D>();
    arm->SetName("arm_link");
    arm->SetStableId("arm_link");
    arm->SetMass(2.0);
    arm->SetPosition(Vector3(0.0, 0.0, 0.3));
    AddBoxCollision(arm, "arm_col", Vector3(0.1, 0.1, 0.3), "arm_col");
    robot->AddChild(arm);

    auto* shoulder = Object::New<Joint3D>();
    shoulder->SetName("shoulder_joint");
    shoulder->SetStableId("shoulder_joint");
    shoulder->SetJointType(JointType::Revolute);
    shoulder->SetParentLink("base_link");
    shoulder->SetChildLink("arm_link");
    shoulder->SetAxis(Vector3(0.0, 1.0, 0.0));
    shoulder->SetLowerLimit(-1.5);
    shoulder->SetUpperLimit(1.5);
    shoulder->SetDriveMode(JointDriveMode::Position);
    shoulder->SetDriveStiffness(250.0);
    shoulder->SetDriveDamping(15.0);
    robot->AddChild(shoulder);

    auto* mount = Object::New<Joint3D>();
    mount->SetName("tool_mount");
    mount->SetStableId("tool_mount");
    mount->SetJointType(JointType::Fixed);
    mount->SetParentLink("arm_link");
    mount->SetChildLink("palm_link");
    mount->SetPosition(Vector3(0.0, 0.0, 0.18));
    arm->AddChild(mount);

    std::string add_err;
    ASSERT_TRUE(f.editor->AddSceneToEditedScene(tool_v1_path, mount, &add_err)) << add_err;
    Node* tool_inst = mount->GetChildCount() > 0 ? mount->GetChild(0) : nullptr;
    ASSERT_NE(tool_inst, nullptr);
    tool_inst->SetName("MountedTool");

    auto* cam = Object::New<Camera3D>();
    cam->SetName("WristCamera");
    cam->SetStableId("wrist_camera");
    cam->SetPosition(Vector3(0.05, 0.0, 0.05));
    arm->AddChild(cam);

    auto* prop = Object::New<RigidBody3D>();
    prop->SetName("WorkpieceBox");
    if (!leave_prop_missing_stable_id) {
        prop->SetStableId("workpiece_box");
    }
    prop->SetMass(1.0);
    prop->SetPosition(Vector3(0.5, 0.0, 0.2));
    AddBoxCollision(prop, "box_col", Vector3(0.2, 0.2, 0.2), leave_prop_missing_stable_id ? "" : "box_col");
    f.Root()->AddChild(prop);
}

ReadOnlySceneExportOptions MakeNativePrecisionExportOptions() {
    ReadOnlySceneExportOptions opts;
    opts.require_double_precision = ReadOnlySceneExtractor::IsDoublePrecisionBuild();
    return opts;
}

TEST(TestEditorSceneBundleWorkflow, S44d_1_ValidationSourceDistinctionAndQuickFix) {
    SceneBundleEditorFixture f("gobot_s44d_1_validation_sources");
    const std::string tool_path = "res://assets/tool_v1.jscn";
    BuildModularWorkstationInEditor(f, tool_path, /*leave_prop_missing_stable_id=*/true);

    // 1. Before saving: Live Scene validates in memory, Saved Scene fails clearly.
    EditorSceneValidationOptions live_opts;
    live_opts.source = SceneBundleValidationSource::LiveScene;
    live_opts.export_options = MakeNativePrecisionExportOptions();
    const EditorSceneValidationResult live_unsaved = f.editor->ValidateEditedScene(live_opts);
    EXPECT_TRUE(live_unsaved.executed);
    EXPECT_EQ(live_unsaved.source, SceneBundleValidationSource::LiveScene);
    EXPECT_FALSE(live_unsaved.has_saved_scene_path);
    EXPECT_TRUE(live_unsaved.dirty_state.root_scene_unsaved);
    EXPECT_TRUE(live_unsaved.report.ok) << live_unsaved.report.error;
    EXPECT_GE(live_unsaved.report.path_fallback_entity_paths.size(), 1u);
    for (const std::string& pf_path : live_unsaved.report.path_fallback_entity_paths) {
        EXPECT_EQ(pf_path.rfind("/Scene/", 0), 0u) << "Live Scene path must be rooted at edited scene: " << pf_path;
    }

    EditorSceneValidationOptions saved_opts;
    saved_opts.source = SceneBundleValidationSource::SavedScene;
    saved_opts.export_options = MakeNativePrecisionExportOptions();
    const EditorSceneValidationResult saved_unsaved = f.editor->ValidateEditedScene(saved_opts);
    EXPECT_FALSE(saved_unsaved.executed);
    EXPECT_FALSE(saved_unsaved.report.ok);

    // 2. Save scene, verify Saved Scene passes cleanly, then dirty Live Scene and verify distinction.
    const std::string scene_path = "res://workstation.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_path));

    const EditorSceneValidationResult saved_clean = f.editor->ValidateEditedScene(saved_opts);
    EXPECT_TRUE(saved_clean.executed);
    EXPECT_EQ(saved_clean.source, SceneBundleValidationSource::SavedScene);
    EXPECT_FALSE(saved_clean.scene_was_dirty);
    EXPECT_TRUE(saved_clean.report.ok) << saved_clean.report.error;

    // 3. Require authored stable IDs catches WorkpieceBox PathFallback; ResolveNodeByScenePath jumps to it;
    //    AssignMissingStableIds fixes it in one Undoable step.
    live_opts.export_options.require_authored_stable_ids = true;
    const EditorSceneValidationResult strict_before = f.editor->ValidateEditedScene(live_opts);
    EXPECT_FALSE(strict_before.report.ok);
    EXPECT_EQ(strict_before.report.error_code, ReadOnlySceneExportErrorCode::PathFallbackIdentityNotAllowed);
    ASSERT_FALSE(strict_before.report.path_fallback_entity_paths.empty());

    Node* resolved = Editor::ResolveNodeByScenePath(
            f.Root(), strict_before.report.path_fallback_entity_paths.front());
    ASSERT_NE(resolved, nullptr);

    std::size_t assigned = 0;
    std::string assign_err;
    ASSERT_TRUE(f.editor->AssignMissingStableIds(
            f.Root(), &assigned, &assign_err, /*include_attached_collision_shapes=*/true))
            << assign_err;
    EXPECT_GE(assigned, 1u);
    EXPECT_TRUE(f.editor->IsSceneDirty());

    const EditorSceneValidationResult strict_live_after = f.editor->ValidateEditedScene(live_opts);
    EXPECT_EQ(strict_live_after.source, SceneBundleValidationSource::LiveScene);
    EXPECT_TRUE(strict_live_after.scene_was_dirty);
    EXPECT_TRUE(strict_live_after.report.ok) << strict_live_after.report.error;
    EXPECT_TRUE(strict_live_after.report.path_fallback_entity_paths.empty());

    // Meanwhile Saved Scene on disk STILL fails strict stable IDs because the fix has not been saved yet!
    saved_opts.export_options.require_authored_stable_ids = true;
    const EditorSceneValidationResult strict_saved_before_save = f.editor->ValidateEditedScene(saved_opts);
    EXPECT_EQ(strict_saved_before_save.source, SceneBundleValidationSource::SavedScene);
    EXPECT_TRUE(strict_saved_before_save.dirty_state.root_scene_dirty);
    EXPECT_FALSE(strict_saved_before_save.report.ok);
}

TEST(TestEditorSceneBundleWorkflow, S44d_2_CleanDiskExportCliByteParityAndGuards) {
    SceneBundleEditorFixture f("gobot_s44d_2_cli_parity_guards");
    const std::string tool_path = "res://assets/tool_v1.jscn";
    BuildModularWorkstationInEditor(f, tool_path, /*leave_prop_missing_stable_id=*/false);

    const std::string scene_path = "res://workstation.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_path));

    // Guard 1: Precision guard behavior on f32 vs f64.
    const std::filesystem::path precision_out = f.temp_dir / "bundle_precision_test";
    {
        EditorSceneBundleExportOptions strict_f64_opts;
        strict_f64_opts.output_dir = precision_out.string();
        strict_f64_opts.export_options.require_double_precision = true;
        const EditorSceneBundleExportResult res = f.editor->ExportEditedSceneBundle(strict_f64_opts);
        if (ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
            ASSERT_TRUE(res.ok) << res.error;
            EXPECT_EQ(res.export_report.build_real_precision, "f64");
            EXPECT_FALSE(res.export_report.allow_f32_preview);
        } else {
            EXPECT_FALSE(res.ok);
            EXPECT_TRUE(res.blocked_by_precision);
            EXPECT_EQ(res.error_code, "precision_mismatch");
            EXPECT_FALSE(std::filesystem::exists(precision_out));
        }
    }

    // Verify FormatCliExportCommand produces a production f64 command (no --allow-f32) when forced.
    {
        ReadOnlySceneExportOptions exp_opts;
        exp_opts.require_double_precision = false;
        exp_opts.require_authored_stable_ids = true;
        ReadOnlySceneBundleWriteOptions wr_opts;
        wr_opts.overwrite_existing = true;
        const std::string cmd = f.editor->FormatCliExportCommand(
                (f.temp_dir / "out dir").string(), exp_opts, wr_opts, /*force_production_f64=*/true);
        EXPECT_NE(cmd.find("gobot_scene_export export"), std::string::npos) << cmd;
        EXPECT_NE(cmd.find("--require-authored-stable-ids"), std::string::npos) << cmd;
        EXPECT_NE(cmd.find("--overwrite"), std::string::npos) << cmd;
        EXPECT_EQ(cmd.find("--allow-f32"), std::string::npos) << cmd;
    }

    // Guard 2: Play Mode blocks export completely without creating output_dir.
    if (PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        const std::filesystem::path play_out = f.temp_dir / "bundle_during_play";
        ASSERT_TRUE(f.editor->StartScenePlaySession());
        EditorSceneBundleExportOptions opts;
        opts.output_dir = play_out.string();
        opts.export_options = MakeNativePrecisionExportOptions();
        const EditorSceneBundleExportResult res = f.editor->ExportEditedSceneBundle(opts);
        EXPECT_FALSE(res.ok);
        EXPECT_TRUE(res.blocked_by_play_mode);
        EXPECT_EQ(res.error_code, "play_mode_active");
        EXPECT_FALSE(std::filesystem::exists(play_out));
        f.editor->StopScenePlaySession();
    }

    // Guard 3: Byte-for-byte parity between Editor export and headless CLI SceneBundleWorkflow::ExportSceneBundleFromPath,
    //          plus zero Undo/Redo stack mutation.
    const std::uint64_t change_ver_before = f.editor->GetSceneChangeVersion();
    const bool can_undo_before = f.Context()->CanUndoSceneCommand();
    const std::filesystem::path bundle_editor = f.temp_dir / "bundle_editor";
    const std::filesystem::path bundle_cli = f.temp_dir / "bundle_cli";

    EditorSceneBundleExportOptions ed_opts;
    ed_opts.output_dir = bundle_editor.string();
    ed_opts.export_options = MakeNativePrecisionExportOptions();
    ed_opts.export_options.include_compiled_mujoco_artifact =
            ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();
    ed_opts.verify_after_export = true;
    const EditorSceneBundleExportResult ed_res = f.editor->ExportEditedSceneBundle(ed_opts);
    ASSERT_TRUE(ed_res.ok) << ed_res.error;
    ASSERT_TRUE(ed_res.has_verify_report);
    EXPECT_TRUE(ed_res.verify_report.ok) << ed_res.verify_report.error;
    EXPECT_FALSE(ed_res.verify_report.stale);
    EXPECT_EQ(f.editor->GetSceneChangeVersion(), change_ver_before);
    EXPECT_EQ(f.Context()->CanUndoSceneCommand(), can_undo_before);

    const SceneBundleExportReport cli_res = SceneBundleWorkflow::ExportSceneBundleFromPath(
            scene_path, bundle_cli.string(), ed_opts.export_options, {});
    ASSERT_TRUE(cli_res.ok) << cli_res.error;

    EXPECT_EQ(ed_res.export_report.descriptor_sha256, cli_res.descriptor_sha256);
    EXPECT_EQ(ReadWholeFile(bundle_editor / "scene_descriptor.v1.json"),
              ReadWholeFile(bundle_cli / "scene_descriptor.v1.json"));
    EXPECT_EQ(ReadWholeFile(bundle_editor / "manifest.json"),
              ReadWholeFile(bundle_cli / "manifest.json"));
    EXPECT_EQ(ReadWholeFile(bundle_editor / "manifest.sha256"),
              ReadWholeFile(bundle_cli / "manifest.sha256"));

    // Guard 4: Refuses to overwrite non-empty non-bundle user directory even with overwrite_existing=true.
    const std::filesystem::path user_dir = f.temp_dir / "non_bundle_user_dir";
    WriteWholeFile(user_dir / "user_notes.txt", "keep me safe");
    ed_opts.output_dir = user_dir.string();
    ed_opts.write_options.overwrite_existing = true;
    const EditorSceneBundleExportResult refuse_res = f.editor->ExportEditedSceneBundle(ed_opts);
    EXPECT_FALSE(refuse_res.ok);
    EXPECT_EQ(ReadWholeFile(user_dir / "user_notes.txt"), "keep me safe");
}

TEST(TestEditorSceneBundleWorkflow, S44d_3_AssociatedDirtySubSceneDetectionSaveAndExternalDrift) {
    SceneBundleEditorFixture f("gobot_s44d_3_dirty_subscene");
    const std::string tool_path = "res://assets/tool_v1.jscn";
    BuildModularWorkstationInEditor(f, tool_path, /*leave_prop_missing_stable_id=*/false);

    const std::string scene_path = "res://workstation.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_path));
    ASSERT_FALSE(f.editor->IsSceneDirty());

    // 1. Root scene is CLEAN, but referenced sub-scene res://assets/tool_v1.jscn has unsaved edits in an open buffer.
    bool tool_dirty = true;
    bool tool_can_auto_save = true;
    int save_calls = 0;

    EditorDirtyAssetProvider provider;
    provider.inspect_dirty_asset = [&](const std::string& asset_path,
                                       std::string* out_kind,
                                       std::string* out_reason,
                                       bool* out_can_auto_save) -> bool {
        if (tool_dirty && asset_path == tool_path) {
            if (out_kind) *out_kind = "sub_scene";
            if (out_reason) *out_reason = "Mounted tool sub-scene has unsaved edits.";
            if (out_can_auto_save) *out_can_auto_save = tool_can_auto_save;
            return true;
        }
        return false;
    };
    provider.save_dirty_asset = [&](const std::string& asset_path, std::string* /*out_error*/) -> bool {
        if (asset_path == tool_path) {
            ++save_calls;
            // Flush updated sub-scene (max_peel_moment_nm changed from 4.0 to 6.5) to disk!
            SaveToolSubScene(tool_path, "VacuumToolV1", 6.5, Vector3(0.08, 0.08, 0.04));
            tool_dirty = false;
            return true;
        }
        return false;
    };
    Editor::SetDirtyAssetProvider(provider);

    const std::filesystem::path out_dir = f.temp_dir / "bundle_after_subscene_save";
    EditorSceneBundleExportOptions opts;
    opts.output_dir = out_dir.string();
    opts.export_options = MakeNativePrecisionExportOptions();
    opts.save_dirty_dependencies_before_export = false;

    const EditorSceneBundleExportResult blocked = f.editor->ExportEditedSceneBundle(opts);
    EXPECT_FALSE(blocked.ok);
    EXPECT_TRUE(blocked.blocked_by_dirty_scene);
    EXPECT_EQ(blocked.error_code, "dirty_scene");
    EXPECT_NE(blocked.error.find(tool_path), std::string::npos) << blocked.error;
    EXPECT_FALSE(std::filesystem::exists(out_dir));
    EXPECT_EQ(save_calls, 0);

    // 2. If sub-scene cannot be auto-saved, even save_dirty_dependencies_before_export=true refuses safely.
    tool_can_auto_save = false;
    opts.save_dirty_dependencies_before_export = true;
    const EditorSceneBundleExportResult blocked_manual = f.editor->ExportEditedSceneBundle(opts);
    EXPECT_FALSE(blocked_manual.ok);
    EXPECT_TRUE(blocked_manual.blocked_by_dirty_scene);
    EXPECT_NE(blocked_manual.error.find(tool_path), std::string::npos) << blocked_manual.error;
    EXPECT_FALSE(std::filesystem::exists(out_dir));

    // 3. With auto-save enabled, Save & Export flushes the dirty sub-scene FIRST, then exports & verifies FRESH!
    tool_can_auto_save = true;
    const EditorSceneBundleExportResult ok_res = f.editor->ExportEditedSceneBundle(opts);
    ASSERT_TRUE(ok_res.ok) << ok_res.error;
    EXPECT_EQ(save_calls, 1);
    EXPECT_FALSE(tool_dirty);
    ASSERT_TRUE(ok_res.has_verify_report);
    EXPECT_TRUE(ok_res.verify_report.ok) << ok_res.verify_report.error;

    // Verify exported descriptor actually contains the newly saved 6.5 N*m peel limit from tool_v1.jscn!
    const Json desc = Json::parse(ReadWholeFile(out_dir / "scene_descriptor.v1.json"));
    ASSERT_FALSE(desc["robots"].empty());
    ASSERT_FALSE(desc["robots"][0]["attachment_pads"].empty());
    EXPECT_NEAR(desc["robots"][0]["attachment_pads"][0]["overload_limits"]["max_peel_moment_nm"].get<double>(),
                6.5, 1e-6);

    // 4. External disk drift detection: modifying tool_v1.jscn externally on disk surfaces a drift warning.
    Editor::SetDirtyAssetProvider({});
    SaveToolSubScene(tool_path, "VacuumToolV1", 7.25, Vector3(0.09, 0.08, 0.04));
    const EditorExportDirtyState drift_state = f.editor->InspectExportDirtyDependencies();
    bool found_drift = false;
    for (const auto& e : drift_state.entries) {
        if (e.kind == "external_disk_drift" && e.path == tool_path) {
            found_drift = true;
            EXPECT_FALSE(e.blocks_export);
        }
    }
    EXPECT_TRUE(found_drift);
}

TEST(TestEditorSceneBundleWorkflow, S44d_4_PreOverwriteDiffPreviewAndPostOverwriteHighlightsAllSixBuckets) {
    SceneBundleEditorFixture f("gobot_s44d_4_overwrite_diff_six_buckets");
    const std::string tool_v1 = "res://assets/tool_v1.jscn";
    const std::string tool_v2 = "res://assets/tool_v2.jscn";
    BuildModularWorkstationInEditor(f, tool_v1, /*leave_prop_missing_stable_id=*/false);
    SaveToolSubScene(tool_v2, "VacuumToolV2", 2.75, Vector3(0.11, 0.11, 0.05));

    const std::string scene_path = "res://workstation.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_path));

    const std::filesystem::path bundle_dir = f.temp_dir / "workstation_bundle";
    EditorSceneBundleExportOptions exp_opts;
    exp_opts.output_dir = bundle_dir.string();
    exp_opts.export_options = MakeNativePrecisionExportOptions();
    const EditorSceneBundleExportResult v1_res = f.editor->ExportEditedSceneBundle(exp_opts);
    ASSERT_TRUE(v1_res.ok) << v1_res.error;
    const std::string v1_manifest_sha_bytes = ReadWholeFile(bundle_dir / "manifest.sha256");

    // Mutate ALL 6 reviewer-specified high-impact categories in the live scene:
    // (1) Replace mounted tool sub-scene (tool_v1 -> tool_v2) -> Robot Instance Replacement + Pad overload + Collision
    Node* mounted_tool = Editor::ResolveNodeByScenePath(f.Root(), "/Scene/DualArmBot/arm_link/tool_mount/MountedTool");
    ASSERT_NE(mounted_tool, nullptr);
    ReplaceSceneInstanceReport rep_report;
    std::string rep_err;
    ASSERT_TRUE(f.editor->ReplaceSceneInstance(mounted_tool, tool_v2, &rep_report, &rep_err)) << rep_err;

    // Also modify pad overload threshold explicitly on a direct pad on arm_link (keeps stable_key matched across v1/v2!)
    // Wait: tool_v2 keeps stable_id "suction_pad" under "tool_mount" so its stable_key matches v1's pad!
    // (2) Stable ID change: add a new loose RigidBody3D ("ExtraPayload") + change WorkpieceBox collision size.
    auto* extra_prop = Object::New<RigidBody3D>();
    extra_prop->SetName("ExtraPayload");
    extra_prop->SetStableId("extra_payload");
    extra_prop->SetMass(0.75);
    extra_prop->SetPosition(Vector3(-0.4, 0.2, 0.2));
    AddBoxCollision(extra_prop, "extra_col", Vector3(0.15, 0.15, 0.15), "extra_col");
    f.Root()->AddChild(extra_prop);

    // (3) Joint & actuator parameter change: shoulder_joint stiffness 250 -> 420.
    auto* shoulder = Object::PointerCastTo<Joint3D>(
            Editor::ResolveNodeByScenePath(f.Root(), "/Scene/DualArmBot/shoulder_joint"));
    ASSERT_NE(shoulder, nullptr);
    shoulder->SetDriveStiffness(420.0);

    // (4) Collision geometry change: WorkpieceBox box_col size 0.2 -> 0.32.
    auto* box_col = Object::PointerCastTo<CollisionShape3D>(
            Editor::ResolveNodeByScenePath(f.Root(), "/Scene/WorkpieceBox/box_col"));
    ASSERT_NE(box_col, nullptr);
    auto bigger_box = MakeRef<BoxShape3D>();
    bigger_box->SetSize(Vector3(0.32, 0.25, 0.2));
    box_col->SetShape(bigger_box);

    // (5) Attachment pad overload threshold changed via tool_v2 (4.0 -> 2.75 N*m on matched stable_key!).
    // (6) Physics timestep & solver change: fixed_time_step 0.002 -> 0.001, iterations 50 -> 80.
    auto* ps = Object::PointerCastTo<PhysicsSettings>(
            Editor::ResolveNodeByScenePath(f.Root(), "/Scene/PhysicsSettings"));
    ASSERT_NE(ps, nullptr);
    ps->SetFixedTimeStep(0.001);
    ps->SetIterations(80);

    // Pre-overwrite diff preview BEFORE touching bundle_dir on disk!
    const EditorPreOverwriteDiffResult preview = f.editor->PreviewOverwriteSceneBundleDiff(
            bundle_dir.string(),
            exp_opts.export_options,
            /*allow_f32_existing_bundle=*/!ReadOnlySceneExtractor::IsDoublePrecisionBuild());
    ASSERT_TRUE(preview.ok) << preview.error;
    EXPECT_TRUE(preview.target_exists);
    EXPECT_TRUE(preview.target_is_verified_bundle);
    EXPECT_EQ(preview.candidate_source, SceneBundleValidationSource::LiveScene);
    EXPECT_TRUE(preview.diff_report.has_breaking_changes);
    for (const auto& ed : preview.diff_report.entity_diffs) {
        if (!ed.after_scene_path.empty()) {
            EXPECT_EQ(ed.after_scene_path.rfind("/root/", 0), std::string::npos)
                    << "Live-scene diff leaked Editor SceneTree prefix: " << ed.after_scene_path;
        }
    }
    // Bundle on disk MUST remain completely untouched after preview!
    EXPECT_EQ(ReadWholeFile(bundle_dir / "manifest.sha256"), v1_manifest_sha_bytes);

    EXPECT_FALSE(preview.highlights.robot_instance_replacements.empty());
    EXPECT_FALSE(preview.highlights.stable_id_changes.empty());
    EXPECT_FALSE(preview.highlights.joint_and_actuator_changes.empty());
    EXPECT_FALSE(preview.highlights.collision_geometry_changes.empty());
    EXPECT_FALSE(preview.highlights.attachment_pad_overload_changes.empty());
    EXPECT_FALSE(preview.highlights.physics_timestep_and_solver_changes.empty());

    // Now formally save & overwrite bundle_dir and verify automatic post-overwrite diff matches!
    ASSERT_TRUE(f.editor->SaveCurrentScene());
    exp_opts.write_options.overwrite_existing = true;
    exp_opts.diff_previous_bundle_on_overwrite = true;
    const EditorSceneBundleExportResult v2_res = f.editor->ExportEditedSceneBundle(exp_opts);
    ASSERT_TRUE(v2_res.ok) << v2_res.error;
    ASSERT_TRUE(v2_res.has_overwrite_diff);
    EXPECT_TRUE(v2_res.overwrite_diff.ok);
    EXPECT_TRUE(v2_res.overwrite_diff.has_breaking_changes);
    // Live-scene pre-overwrite diff MUST match disk-exported post-overwrite diff counts identically
    // (no spurious renames from /root/Editor/EditedScene ancestor paths).
    EXPECT_EQ(preview.diff_report.renamed_count, v2_res.overwrite_diff.renamed_count);
    EXPECT_EQ(preview.diff_report.added_count, v2_res.overwrite_diff.added_count);
    EXPECT_EQ(preview.diff_report.removed_count, v2_res.overwrite_diff.removed_count);
    EXPECT_EQ(preview.diff_report.physics_changed_count, v2_res.overwrite_diff.physics_changed_count);
    EXPECT_EQ(preview.diff_report.breaking_change_count, v2_res.overwrite_diff.breaking_change_count);
    EXPECT_FALSE(v2_res.overwrite_highlights.robot_instance_replacements.empty());
    EXPECT_FALSE(v2_res.overwrite_highlights.stable_id_changes.empty());
    EXPECT_FALSE(v2_res.overwrite_highlights.joint_and_actuator_changes.empty());
    EXPECT_FALSE(v2_res.overwrite_highlights.collision_geometry_changes.empty());
    EXPECT_FALSE(v2_res.overwrite_highlights.attachment_pad_overload_changes.empty());
    EXPECT_FALSE(v2_res.overwrite_highlights.physics_timestep_and_solver_changes.empty());
    EXPECT_NE(ReadWholeFile(bundle_dir / "manifest.sha256"), v1_manifest_sha_bytes);
}

TEST(TestEditorSceneBundleWorkflow, S44d_5_StalenessBackgroundWorkerProgressCancelAndHeadlessPanel) {
    SceneBundleEditorFixture f("gobot_s44d_5_async_worker_and_panel");
    const std::string tool_path = "res://assets/tool_v1.jscn";
    BuildModularWorkstationInEditor(f, tool_path, /*leave_prop_missing_stable_id=*/false);

    const std::string scene_path = "res://workstation.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_path));

    SceneBundlePanel* panel = f.Panel();
    ASSERT_NE(panel, nullptr);
    const std::filesystem::path bundle_dir = f.temp_dir / "panel_bundle";
    panel->SetOutputBundleDir(bundle_dir.string());
    if (!ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        // Without explicit opt-in, f32 export via panel MUST fail closed!
        EXPECT_FALSE(panel->TriggerExport(false));
        EXPECT_TRUE(panel->GetLastExportResult().blocked_by_precision);
        panel->SetAllowF32PreviewExport(true);
        panel->SetInspectF32PreviewBundles(true);
    }
    ASSERT_TRUE(panel->TriggerExport(false)) << panel->GetLastExportResult().error;
    EXPECT_EQ(panel->GetActiveTab(), SceneBundlePanel::Tab::Audit);

    // 1. Background verification reports FRESH.
    ASSERT_NE(panel->TriggerVerifyBundleAsync(), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->HasLastVerifyReport());
    EXPECT_TRUE(panel->GetLastVerifyReport().ok) << panel->GetLastVerifyReport().error;
    EXPECT_FALSE(panel->GetLastVerifyReport().stale);

    // 2. Edit shared sub-scene on disk -> background verification detects STALE + exact asset path.
    SaveToolSubScene(tool_path, "VacuumToolV1", 5.5, Vector3(0.08, 0.08, 0.04));
    ASSERT_NE(panel->TriggerVerifyBundleAsync(), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    EXPECT_FALSE(panel->GetLastVerifyReport().ok);
    EXPECT_TRUE(panel->GetLastVerifyReport().stale);
    bool found_tool_stale = false;
    for (const auto& dep : panel->GetLastVerifyReport().stale_dependencies) {
        if (dep.kind == "scene" && dep.path == tool_path && dep.reason == "modified") {
            found_tool_stale = true;
        }
    }
    EXPECT_TRUE(found_tool_stale);

    // 3. Direct progress & cancellation contract in SceneBundleWorkflow::VerifySceneBundle.
    {
        std::atomic<int> progress_events{0};
        SceneBundleVerifyOptions cancel_opts;
        cancel_opts.require_double_precision = ReadOnlySceneExtractor::IsDoublePrecisionBuild();
        cancel_opts.verify_sha256 = true;
        cancel_opts.against_project_dir = f.temp_dir.string();
        cancel_opts.progress_callback = [&](const SceneBundleProgressInfo&) {
            progress_events.fetch_add(1, std::memory_order_relaxed);
        };
        cancel_opts.is_cancelled = [&]() {
            return progress_events.load(std::memory_order_relaxed) >= 1;
        };
        const SceneBundleVerifyReport cancelled =
                SceneBundleWorkflow::VerifySceneBundle(bundle_dir.string(), cancel_opts);
        EXPECT_FALSE(cancelled.ok);
        EXPECT_EQ(cancelled.error_code, "cancelled");
        EXPECT_GE(progress_events.load(), 1);
    }

    // 4. Background pre-overwrite preview through panel async worker.
    ASSERT_NE(panel->TriggerPreviewOverwriteDiffAsync(), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->HasLastPreOverwritePreview());
    EXPECT_TRUE(panel->GetLastPreOverwritePreview().ok) << panel->GetLastPreOverwritePreview().error;

    // 5. Render headless ImGui frames across Validate / Export / Audit tabs without error or ID conflicts.
    ImGuiIO& io = ImGui::GetIO();
    const bool prev_conflict = io.ConfigDebugHighlightIdConflicts;
    io.ConfigDebugHighlightIdConflicts = true;
    io.DisplaySize = ImVec2(1280.0f, 720.0f);
    io.DeltaTime = 1.0f / 60.0f;
    if (!io.Fonts->IsBuilt()) {
        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
    }
    for (SceneBundlePanel::Tab tab : {SceneBundlePanel::Tab::Validate,
                                      SceneBundlePanel::Tab::Export,
                                      SceneBundlePanel::Tab::Audit}) {
        panel->OpenAndFocusTab(tab, tab == SceneBundlePanel::Tab::Validate);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(900.0f, 420.0f), ImGuiCond_Always);
        if (ImGui::Begin("SceneBundleHeadlessHost")) {
            panel->OnImGuiContent();
        }
        ImGui::End();
        ImGui::Render();
    }
    io.ConfigDebugHighlightIdConflicts = prev_conflict;
    EXPECT_TRUE(panel->GetLastValidationResult().report.ok);
}

} // namespace
