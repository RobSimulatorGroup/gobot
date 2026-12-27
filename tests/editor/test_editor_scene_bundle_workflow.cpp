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
#include <future>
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

TEST(TestEditorSceneBundleWorkflow, S44d_6_SceneSwitchResetsOverwriteAndCrossSourceGuard) {
    SceneBundleEditorFixture f("gobot_s44d_6_scene_switch_and_cross_source");
    const std::string tool_path = "res://assets/tool_v1.jscn";
    BuildModularWorkstationInEditor(f, tool_path, /*leave_prop_missing_stable_id=*/false);

    const std::string scene_a = "res://scene_a.jscn";
    const std::string scene_b = "res://scene_b.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_a));

    // Create a second distinct saved scene B (never exported yet).
    ASSERT_TRUE(f.editor->NewEditedScene());
    {
        auto* prop_b = Object::New<RigidBody3D>();
        prop_b->SetName("SceneBProp");
        prop_b->SetStableId("scene_b_prop");
        prop_b->SetMass(2.0);
        prop_b->SetPosition(Vector3(0.0, 0.3, 0.25));
        AddBoxCollision(prop_b, "scene_b_col", Vector3(0.25, 0.25, 0.25), "scene_b_col");
        f.Root()->AddChild(prop_b);
    }
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_b));

    // 1. Open Scene A, export to bundle_a, arm Overwrite, populate Validate/Verify/Preview/Diff.
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_a));
    SceneBundlePanel* panel = f.Panel();
    ASSERT_NE(panel, nullptr);
    const std::filesystem::path bundle_a = f.temp_dir / "bundle_scene_a";
    panel->SetOutputBundleDir(bundle_a.string());
    if (!ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        panel->SetAllowF32PreviewExport(true);
        panel->SetInspectF32PreviewBundles(true);
    }
    ASSERT_TRUE(panel->TriggerValidate(SceneBundleValidationSource::LiveScene));
    ASSERT_TRUE(panel->TriggerExport(false)) << panel->GetLastExportResult().error;
    EXPECT_EQ(panel->GetLastExportResult().outcome, EditorSceneBundleExportOutcome::SucceededVerified);
    const std::string bundle_a_manifest_sha = ReadWholeFile(bundle_a / "manifest.sha256");
    const std::string bundle_a_desc_bytes = ReadWholeFile(bundle_a / "scene_descriptor.v1.json");

    panel->SetOverwriteExisting(true);
    panel->SetDiffBaselineDir(bundle_a.string());
    ASSERT_NE(panel->TriggerPreviewOverwriteDiffAsync(), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->HasLastPreOverwritePreview());
    ASSERT_TRUE(panel->HasLastVerifyReport());
    ASSERT_TRUE(panel->HasLastDiffReport());
    EXPECT_TRUE(panel->IsOverwriteExistingChecked());

    // 2. Switch A -> B (never exported): output/verify/diff paths MUST clear, Overwrite MUST reset,
    //    and all stale Validate/Export/Verify/Diff/Preview results MUST clear.
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_b));
    EXPECT_TRUE(panel->GetOutputBundleDir().empty());
    EXPECT_TRUE(panel->GetVerifyBundleDir().empty());
    EXPECT_TRUE(panel->GetDiffBaselineDir().empty());
    EXPECT_TRUE(panel->GetDiffTargetDir().empty());
    EXPECT_FALSE(panel->IsOverwriteExistingChecked());
    EXPECT_FALSE(panel->IsConfirmCrossSourceOverwriteChecked());
    EXPECT_FALSE(panel->HasLastValidationResult());
    EXPECT_FALSE(panel->HasLastExportResult());
    EXPECT_FALSE(panel->HasLastVerifyReport());
    EXPECT_FALSE(panel->HasLastDiffReport());
    EXPECT_FALSE(panel->HasLastPreOverwritePreview());

    // Clicking export immediately on B MUST fail cleanly without touching bundle_a!
    EXPECT_FALSE(panel->TriggerExport(false));
    EXPECT_EQ(panel->GetLastExportResult().error_code, "invalid_argument");
    EXPECT_EQ(ReadWholeFile(bundle_a / "manifest.sha256"), bundle_a_manifest_sha);

    // 3. Even if the user manually points B at bundle_a and checks Overwrite, Pre-Overwrite Diff
    //    MUST surface cross-source identity change, and Export MUST block without explicit opt-in.
    panel->SetOutputBundleDir(bundle_a.string());
    panel->SetOverwriteExisting(true);

    ASSERT_NE(panel->TriggerPreviewOverwriteDiffAsync(), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->HasLastPreOverwritePreview());
    const EditorPreOverwriteDiffResult& cross_preview = panel->GetLastPreOverwritePreview();
    ASSERT_TRUE(cross_preview.ok) << cross_preview.error;
    EXPECT_TRUE(cross_preview.cross_source_scene_overwrite);
    EXPECT_EQ(cross_preview.existing_source_scene_path, scene_a);
    EXPECT_EQ(cross_preview.candidate_source_scene_path, scene_b);
    EXPECT_TRUE(cross_preview.diff_report.source_scene_changed);
    EXPECT_EQ(cross_preview.diff_report.before_source_scene_path, scene_a);
    EXPECT_EQ(cross_preview.diff_report.after_source_scene_path, scene_b);
    EXPECT_TRUE(panel->IsLastStatusWarning());

    EXPECT_FALSE(panel->TriggerExport(false));
    const EditorSceneBundleExportResult& blocked = panel->GetLastExportResult();
    EXPECT_FALSE(blocked.ok);
    EXPECT_FALSE(blocked.bundle_written);
    EXPECT_TRUE(blocked.blocked_by_cross_source_scene_overwrite);
    EXPECT_EQ(blocked.error_code, "cross_source_scene_overwrite");
    EXPECT_EQ(blocked.existing_bundle_source_scene_path, scene_a);
    EXPECT_EQ(blocked.target_source_scene_path, scene_b);
    EXPECT_EQ(ReadWholeFile(bundle_a / "manifest.sha256"), bundle_a_manifest_sha);
    EXPECT_EQ(ReadWholeFile(bundle_a / "scene_descriptor.v1.json"), bundle_a_desc_bytes);

    // 4. Switch B -> A: A's own bundle_a directory is restored, but Overwrite & cross-source opt-in
    //    stay disarmed and B's preview/diff reports remain cleared!
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_a));
    EXPECT_EQ(panel->GetOutputBundleDir(), bundle_a.string());
    EXPECT_EQ(panel->GetVerifyBundleDir(), bundle_a.string());
    EXPECT_FALSE(panel->IsOverwriteExistingChecked());
    EXPECT_FALSE(panel->IsConfirmCrossSourceOverwriteChecked());
    EXPECT_FALSE(panel->HasLastPreOverwritePreview());
    EXPECT_FALSE(panel->HasLastDiffReport());
    EXPECT_FALSE(panel->HasLastVerifyReport());

    // 5. Explicit opt-in cross-source overwrite MUST require a valid Preview snapshot first, then
    //    succeeds when confirmed and automatically disarms Cross-Source Confirm afterward.
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_b));
    panel->SetOutputBundleDir(bundle_a.string());
    panel->SetOverwriteExisting(true);
    // Attempting to confirm without a valid Preview snapshot MUST stay disarmed and block export!
    panel->SetConfirmCrossSourceOverwrite(true);
    EXPECT_FALSE(panel->HasValidPreOverwritePreviewSnapshot());
    EXPECT_FALSE(panel->IsConfirmCrossSourceOverwriteChecked());
    EXPECT_FALSE(panel->TriggerExport(false));
    EXPECT_EQ(panel->GetLastExportResult().error_code, "cross_source_scene_overwrite");
    EXPECT_EQ(ReadWholeFile(bundle_a / "manifest.sha256"), bundle_a_manifest_sha);

    // Run Preview -> locks bundle_a snapshot -> explicit confirmation succeeds and disarms afterward.
    ASSERT_NE(panel->TriggerPreviewOverwriteDiffAsync(), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->HasValidPreOverwritePreviewSnapshot());
    panel->SetConfirmCrossSourceOverwrite(true);
    ASSERT_TRUE(panel->IsConfirmCrossSourceOverwriteChecked());
    ASSERT_TRUE(panel->TriggerExport(false)) << panel->GetLastExportResult().error;
    EXPECT_TRUE(panel->GetLastExportResult().bundle_written);
    EXPECT_EQ(panel->GetLastExportResult().outcome, EditorSceneBundleExportOutcome::SucceededVerified);
    EXPECT_FALSE(panel->IsConfirmCrossSourceOverwriteChecked());
    EXPECT_EQ(panel->GetLastExportResult().export_report.source_scene_path, scene_b);
    EXPECT_NE(ReadWholeFile(bundle_a / "manifest.sha256"), bundle_a_manifest_sha);
}

TEST(TestEditorSceneBundleWorkflow, S44d_7_PostExportVerificationThreeWayOutcomes) {
    SceneBundleEditorFixture f("gobot_s44d_7_post_export_verify_outcomes");
    const std::string tool_path = "res://assets/tool_v1.jscn";
    BuildModularWorkstationInEditor(f, tool_path, /*leave_prop_missing_stable_id=*/false);

    const std::string scene_path = "res://workstation.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_path));

    SceneBundlePanel* panel = f.Panel();
    ASSERT_NE(panel, nullptr);
    if (!ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        panel->SetAllowF32PreviewExport(true);
        panel->SetInspectF32PreviewBundles(true);
    }

    struct ScopedPostWriteHook {
        explicit ScopedPostWriteHook(std::function<void(const std::string&)> fn) {
            SetSceneBundleExportPostWriteBeforeVerifyHookForTesting(std::move(fn));
        }
        ~ScopedPostWriteHook() {
            SetSceneBundleExportPostWriteBeforeVerifyHookForTesting({});
        }
    };

    // Outcome 1: Export succeeded AND post-export verification PASSED -> ok=true, SucceededVerified.
    const std::filesystem::path bundle_ok = f.temp_dir / "bundle_verified_ok";
    panel->SetOutputBundleDir(bundle_ok.string());
    ASSERT_TRUE(panel->TriggerExport(false)) << panel->GetLastExportResult().error;
    EXPECT_TRUE(panel->GetLastExportResult().ok);
    EXPECT_TRUE(panel->GetLastExportResult().bundle_written);
    EXPECT_EQ(panel->GetLastExportResult().outcome, EditorSceneBundleExportOutcome::SucceededVerified);
    EXPECT_TRUE(panel->GetLastExportResult().verify_report.ok);
    EXPECT_FALSE(panel->GetLastExportResult().verify_report.stale);
    EXPECT_FALSE(panel->IsLastStatusError());
    EXPECT_FALSE(panel->IsLastStatusWarning());

    // Outcome 2: Export succeeded on disk, BUT source sub-scene changed before verification ->
    //            STALE, ok=false (MUST NOT report production-ready), exported files preserved on disk!
    const std::filesystem::path bundle_stale = f.temp_dir / "bundle_post_export_stale";
    panel->SetOutputBundleDir(bundle_stale.string());
    {
        const std::filesystem::path tool_fs = f.temp_dir / "assets" / "tool_v1.jscn";
        const std::string orig_tool_bytes = ReadWholeFile(tool_fs);
        ScopedPostWriteHook hook([tool_fs, orig_tool_bytes](const std::string& /*out_dir*/) {
            WriteWholeFile(tool_fs, orig_tool_bytes + "\n");
        });
        EXPECT_FALSE(panel->TriggerExport(false));
    }
    const EditorSceneBundleExportResult& stale_res = panel->GetLastExportResult();
    EXPECT_FALSE(stale_res.ok);
    EXPECT_TRUE(stale_res.bundle_written);
    EXPECT_EQ(stale_res.outcome, EditorSceneBundleExportOutcome::ExportedButStale);
    EXPECT_EQ(stale_res.error_code, "post_export_stale");
    ASSERT_TRUE(stale_res.has_verify_report);
    EXPECT_FALSE(stale_res.verify_report.ok);
    EXPECT_TRUE(stale_res.verify_report.stale);
    EXPECT_TRUE(std::filesystem::is_regular_file(bundle_stale / "manifest.json"));
    EXPECT_TRUE(std::filesystem::is_regular_file(bundle_stale / "scene_descriptor.v1.json"));
    EXPECT_TRUE(ReadOnlySceneExtractor::VerifyBundleDirectoryIntegrity(bundle_stale.string()));
    EXPECT_FALSE(panel->IsLastStatusError());
    EXPECT_TRUE(panel->IsLastStatusWarning());
    EXPECT_NE(panel->GetLastStatusBanner().find("STALE"), std::string::npos) << panel->GetLastStatusBanner();
    EXPECT_NE(panel->GetLastStatusBanner().find("NOT ready for production"), std::string::npos)
            << panel->GetLastStatusBanner();

    // Outcome 3: Export succeeded on disk, BUT post-export cryptographic integrity verification FAILED ->
    //            ExportedButVerifyFailed, ok=false, exported files preserved on disk!
    const std::filesystem::path bundle_corrupt = f.temp_dir / "bundle_post_export_verify_failed";
    panel->SetOutputBundleDir(bundle_corrupt.string());
    {
        ScopedPostWriteHook hook([](const std::string& out_dir) {
            WriteWholeFile(std::filesystem::path(out_dir) / "untracked_tamper.txt", "tamper");
        });
        EXPECT_FALSE(panel->TriggerExport(false));
    }
    const EditorSceneBundleExportResult& bad_res = panel->GetLastExportResult();
    EXPECT_FALSE(bad_res.ok);
    EXPECT_TRUE(bad_res.bundle_written);
    EXPECT_EQ(bad_res.outcome, EditorSceneBundleExportOutcome::ExportedButVerifyFailed);
    EXPECT_EQ(bad_res.error_code, "post_export_verify_failed");
    ASSERT_TRUE(bad_res.has_verify_report);
    EXPECT_FALSE(bad_res.verify_report.ok);
    EXPECT_FALSE(bad_res.verify_report.stale);
    EXPECT_EQ(bad_res.verify_report.error_code, "integrity_mismatch");
    EXPECT_TRUE(std::filesystem::is_regular_file(bundle_corrupt / "manifest.json"));
    EXPECT_TRUE(std::filesystem::is_regular_file(bundle_corrupt / "scene_descriptor.v1.json"));
    EXPECT_TRUE(panel->IsLastStatusError());
    EXPECT_NE(panel->GetLastStatusBanner().find("VERIFY FAILED"), std::string::npos)
            << panel->GetLastStatusBanner();
}

TEST(TestEditorSceneBundleWorkflow, S44d_8_AsyncExportProgressPrePublishCancelAndPublishStageProtection) {
    SceneBundleEditorFixture f("gobot_s44d_8_async_export_cancel_publish_guard");
    const std::string tool_path = "res://assets/tool_v1.jscn";
    BuildModularWorkstationInEditor(f, tool_path, /*leave_prop_missing_stable_id=*/false);

    const std::string scene_path = "res://workstation.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_path));
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_path));

    SceneBundlePanel* panel = f.Panel();
    ASSERT_NE(panel, nullptr);
    if (!ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        panel->SetAllowF32PreviewExport(true);
        panel->SetInspectF32PreviewBundles(true);
    }

    auto count_leftover_temp_dirs = [](const std::filesystem::path& parent) -> std::size_t {
        std::size_t count = 0;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(parent, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind(".gobot_bundle_stage", 0) == 0 || name.rfind(".gobot_bundle_backup", 0) == 0) {
                ++count;
            }
        }
        return count;
    };

    // Baseline v1 export via async export path.
    const std::filesystem::path bundle_dir = f.temp_dir / "async_bundle_target";
    panel->SetOutputBundleDir(bundle_dir.string());
    const std::uint64_t v1_job = panel->TriggerExportAsync(false);
    ASSERT_NE(v1_job, 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->GetLastExportResult().ok) << panel->GetLastExportResult().error;
    EXPECT_EQ(panel->GetLastExportResult().outcome, EditorSceneBundleExportOutcome::SucceededVerified);
    const std::string v1_manifest_sha = ReadWholeFile(bundle_dir / "manifest.sha256");

    // Mutate PhysicsSettings iterations 50 -> 90 and save so v2 has a distinct descriptor.
    auto* ps = Object::PointerCastTo<PhysicsSettings>(
            Editor::ResolveNodeByScenePath(f.Root(), "/Scene/PhysicsSettings"));
    ASSERT_NE(ps, nullptr);
    ps->SetIterations(90);
    ASSERT_TRUE(f.editor->SaveCurrentScene());
    panel->SetOverwriteExisting(true);

    // 1. Pre-publish cancellation: pause worker right before staging, verify status is running &
    //    cancellable, cancel from UI thread -> target bundle v1 MUST remain untouched, zero temp dirs!
    {
        std::promise<void> reached_pre_stage;
        std::promise<void> allow_continue;
        auto reached_future = reached_pre_stage.get_future();
        auto continue_future = allow_continue.get_future().share();

        struct ScopedPreStageHook {
            explicit ScopedPreStageHook(std::function<void(const std::string&)> fn) {
                SetSceneBundleExportBeforeStageHookForTesting(std::move(fn));
            }
            ~ScopedPreStageHook() {
                SetSceneBundleExportBeforeStageHookForTesting({});
            }
        } pre_stage_guard([&](const std::string& /*out_dir*/) {
            reached_pre_stage.set_value();
            continue_future.wait();
        });

        const std::uint64_t cancel_job = panel->TriggerExportAsync(false);
        ASSERT_NE(cancel_job, 0u);
        ASSERT_EQ(reached_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

        const SceneBundleAsyncStatus mid_status = panel->GetAsyncStatus();
        EXPECT_TRUE(mid_status.running);
        EXPECT_EQ(mid_status.kind, SceneBundleAsyncJobKind::ExportBundle);
        EXPECT_FALSE(mid_status.publish_in_progress);
        EXPECT_TRUE(mid_status.cancellable);

        // Submitting a duplicate export or audit job while export is running is refused safely
        // (cannot silently cancel an in-flight export).
        EXPECT_EQ(panel->TriggerExportAsync(false), 0u);
        EXPECT_EQ(panel->TriggerVerifyBundleAsync(), 0u);
        EXPECT_EQ(panel->TriggerPreviewOverwriteDiffAsync(), 0u);

        panel->CancelBackgroundJob();
        allow_continue.set_value();

        ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
        const EditorSceneBundleExportResult& cancelled_res = panel->GetLastExportResult();
        EXPECT_FALSE(cancelled_res.ok);
        EXPECT_FALSE(cancelled_res.bundle_written);
        EXPECT_TRUE(cancelled_res.cancelled);
        EXPECT_EQ(cancelled_res.outcome, EditorSceneBundleExportOutcome::Cancelled);
        EXPECT_EQ(ReadWholeFile(bundle_dir / "manifest.sha256"), v1_manifest_sha);
        EXPECT_EQ(count_leftover_temp_dirs(f.temp_dir), 0u);
    }

    // 2. Publish-stage protection: pause worker INSIDE the atomic publish critical section, verify
    //    publish_in_progress=true and cancellable=false, request cancel during publish -> atomic
    //    publish MUST finish cleanly with zero corruption, zero leftover temp dirs, and MUST NOT
    //    falsely claim post-export verification succeeded!
    {
        std::promise<void> reached_publish;
        std::promise<void> allow_publish;
        auto reached_future = reached_publish.get_future();
        auto continue_future = allow_publish.get_future().share();

        struct ScopedInPublishHook {
            explicit ScopedInPublishHook(ReadOnlySceneExtractor::WriteBundleInPublishHook fn) {
                ReadOnlySceneExtractor::SetWriteBundleInPublishHookForTesting(std::move(fn));
            }
            ~ScopedInPublishHook() {
                ReadOnlySceneExtractor::SetWriteBundleInPublishHookForTesting({});
            }
        } in_publish_guard([&](const std::string& /*target_dir*/) {
            reached_publish.set_value();
            continue_future.wait();
        });

        const std::uint64_t pub_job = panel->TriggerExportAsync(false);
        ASSERT_NE(pub_job, 0u);
        ASSERT_EQ(reached_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

        const SceneBundleAsyncStatus pub_status = panel->GetAsyncStatus();
        EXPECT_TRUE(pub_status.running);
        EXPECT_EQ(pub_status.kind, SceneBundleAsyncJobKind::ExportBundle);
        EXPECT_TRUE(pub_status.publish_in_progress);
        EXPECT_FALSE(pub_status.cancellable);

        panel->CancelBackgroundJob();
        allow_publish.set_value();

        ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
        const EditorSceneBundleExportResult& pub_res = panel->GetLastExportResult();
        EXPECT_TRUE(pub_res.bundle_written);
        EXPECT_FALSE(pub_res.ok);
        EXPECT_EQ(pub_res.outcome, EditorSceneBundleExportOutcome::ExportedButVerifyFailed);
        EXPECT_EQ(pub_res.error_code, "post_export_verify_cancelled");
        EXPECT_NE(ReadWholeFile(bundle_dir / "manifest.sha256"), v1_manifest_sha);
        EXPECT_EQ(count_leftover_temp_dirs(f.temp_dir), 0u);

        // Independently verify the published bundle on disk is 100% cryptographically intact & has v2 iterations=90!
        SceneBundleVerifyOptions verify_opts;
        verify_opts.require_double_precision = ReadOnlySceneExtractor::IsDoublePrecisionBuild();
        verify_opts.verify_sha256 = true;
        verify_opts.against_project_dir = f.temp_dir.string();
        const SceneBundleVerifyReport disk_verify =
                SceneBundleWorkflow::VerifySceneBundle(bundle_dir.string(), verify_opts);
        EXPECT_TRUE(disk_verify.ok) << disk_verify.error;
        const Json v2_desc = Json::parse(ReadWholeFile(bundle_dir / "scene_descriptor.v1.json"));
        EXPECT_EQ(v2_desc["physics_settings"]["mujoco_solver"]["iterations"].get<int>(), 90);
    }

    // 3. Full async export byte-for-byte parity with headless CLI SceneBundleWorkflow::ExportSceneBundleFromPath.
    const std::filesystem::path async_parity_dir = f.temp_dir / "async_parity_bundle";
    const std::filesystem::path cli_parity_dir = f.temp_dir / "cli_parity_bundle";
    panel->SetOutputBundleDir(async_parity_dir.string());
    panel->SetOverwriteExisting(false);
    ASSERT_NE(panel->TriggerExportAsync(false), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->GetLastExportResult().ok) << panel->GetLastExportResult().error;

    const SceneBundleExportReport cli_res = SceneBundleWorkflow::ExportSceneBundleFromPath(
            scene_path, cli_parity_dir.string(), MakeNativePrecisionExportOptions(), {});
    ASSERT_TRUE(cli_res.ok) << cli_res.error;
    EXPECT_EQ(ReadWholeFile(async_parity_dir / "scene_descriptor.v1.json"),
              ReadWholeFile(cli_parity_dir / "scene_descriptor.v1.json"));
    EXPECT_EQ(ReadWholeFile(async_parity_dir / "manifest.json"),
              ReadWholeFile(cli_parity_dir / "manifest.json"));
    EXPECT_EQ(ReadWholeFile(async_parity_dir / "manifest.sha256"),
              ReadWholeFile(cli_parity_dir / "manifest.sha256"));
}

TEST(TestEditorSceneBundleWorkflow, S44d_9_ConcurrentTargetReplacementRejectedWithTargetChangedSincePreflight) {
    SceneBundleEditorFixture f("gobot_s44d_9_concurrent_target_replacement");
    const std::string tool_path = "res://assets/tool_v1.jscn";
    BuildModularWorkstationInEditor(f, tool_path, /*leave_prop_missing_stable_id=*/false);

    const std::string scene_a = "res://scene_a.jscn";
    const std::string scene_b = "res://scene_b.jscn";
    const std::string scene_c = "res://scene_c.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_a));

    auto create_distinct_prop_scene = [&](const std::string& path,
                                          const std::string& name,
                                          const std::string& stable_id,
                                          double mass) {
        ASSERT_TRUE(f.editor->NewEditedScene());
        auto* prop = Object::New<RigidBody3D>();
        prop->SetName(name);
        prop->SetStableId(stable_id);
        prop->SetMass(mass);
        prop->SetPosition(Vector3(0.0, 0.3, 0.25));
        AddBoxCollision(prop, stable_id + "_col", Vector3(0.25, 0.25, 0.25), stable_id + "_col");
        f.Root()->AddChild(prop);
        ASSERT_TRUE(f.editor->SaveEditedScene(path));
    };
    create_distinct_prop_scene(scene_b, "SceneBProp", "scene_b_prop", 2.0);
    create_distinct_prop_scene(scene_c, "SceneCProp", "scene_c_prop", 3.5);

    // Pre-generate valid canonical bundles for Scene B and Scene C to inject concurrently.
    const std::filesystem::path seed_bundle_b = f.temp_dir / "seed_bundle_b";
    const std::filesystem::path seed_bundle_c = f.temp_dir / "seed_bundle_c";
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
                        scene_b, seed_bundle_b.string(), MakeNativePrecisionExportOptions(), {})
                        .ok);
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
                        scene_c, seed_bundle_c.string(), MakeNativePrecisionExportOptions(), {})
                        .ok);
    const std::string bundle_b_manifest_sha = ReadWholeFile(seed_bundle_b / "manifest.sha256");
    const std::string bundle_b_desc_bytes = ReadWholeFile(seed_bundle_b / "scene_descriptor.v1.json");
    const std::string bundle_c_manifest_sha = ReadWholeFile(seed_bundle_c / "manifest.sha256");
    const std::string bundle_c_desc_bytes = ReadWholeFile(seed_bundle_c / "scene_descriptor.v1.json");

    auto replace_target_with_bundle = [](const std::filesystem::path& target,
                                         const std::filesystem::path& source_bundle) {
        std::error_code ec;
        std::filesystem::remove_all(target, ec);
        std::filesystem::copy(source_bundle, target, std::filesystem::copy_options::recursive, ec);
        ASSERT_FALSE(ec) << ec.message();
    };
    auto count_leftover_temp_dirs = [](const std::filesystem::path& parent) -> std::size_t {
        std::size_t count = 0;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(parent, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind(".gobot_bundle_stage", 0) == 0 || name.rfind(".gobot_bundle_backup", 0) == 0) {
                ++count;
            }
        }
        return count;
    };

    struct ScopedBeforeStageHook {
        explicit ScopedBeforeStageHook(std::function<void(const std::string&)> fn) {
            SetSceneBundleExportBeforeStageHookForTesting(std::move(fn));
        }
        ~ScopedBeforeStageHook() {
            SetSceneBundleExportBeforeStageHookForTesting({});
        }
    };
    struct ScopedPrePublishHook {
        explicit ScopedPrePublishHook(ReadOnlySceneExtractor::WriteBundleStageHook fn) {
            ReadOnlySceneExtractor::SetWriteBundlePrePublishHookForTesting(std::move(fn));
        }
        ~ScopedPrePublishHook() {
            ReadOnlySceneExtractor::SetWriteBundlePrePublishHookForTesting({});
        }
    };

    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_a));
    SceneBundlePanel* panel = f.Panel();
    ASSERT_NE(panel, nullptr);
    if (!ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        panel->SetAllowF32PreviewExport(true);
        panel->SetInspectF32PreviewBundles(true);
    }

    // Case 1: Initial state = ExistingVerifiedBundle (same-source Bundle A).
    // Between Step 1 preflight (confirmed same-source A) and WriteBundle(), another task replaces
    // target with valid cross-source Bundle B. Even with overwrite_existing=true, WriteBundle()
    // MUST fail closed with target_changed_since_preflight and preserve Bundle B untouched!
    const std::filesystem::path target_existing = f.temp_dir / "race_existing_bundle";
    panel->SetOutputBundleDir(target_existing.string());
    panel->SetOverwriteExisting(false);
    ASSERT_TRUE(panel->TriggerExport(false)) << panel->GetLastExportResult().error;
    panel->SetOverwriteExisting(true);
    {
        ScopedBeforeStageHook hook([&](const std::string& out_dir) {
            replace_target_with_bundle(std::filesystem::path(out_dir), seed_bundle_b);
        });
        EXPECT_FALSE(panel->TriggerExport(false));
    }
    {
        const EditorSceneBundleExportResult& res = panel->GetLastExportResult();
        EXPECT_FALSE(res.ok);
        EXPECT_FALSE(res.bundle_written);
        EXPECT_TRUE(res.blocked_by_target_changed_since_preflight);
        EXPECT_EQ(res.error_code, "target_changed_since_preflight");
        EXPECT_EQ(ReadWholeFile(target_existing / "manifest.sha256"), bundle_b_manifest_sha);
        EXPECT_EQ(ReadWholeFile(target_existing / "scene_descriptor.v1.json"), bundle_b_desc_bytes);
        EXPECT_TRUE(ReadOnlySceneExtractor::VerifyBundleDirectoryIntegrity(target_existing.string()));
        EXPECT_EQ(count_leftover_temp_dirs(f.temp_dir), 0u);
    }

    // Case 2a & 2b: Initial state = NotFound (tested with BOTH overwrite=false and overwrite=true).
    // Another task publishes valid Bundle B into target after preflight saw NotFound -> MUST fail
    // closed with target_changed_since_preflight and preserve Bundle B untouched!
    for (bool allow_overwrite : {false, true}) {
        const std::filesystem::path target_missing =
                f.temp_dir / (allow_overwrite ? "race_nonexistent_overwrite_on" : "race_nonexistent_overwrite_off");
        ASSERT_FALSE(std::filesystem::exists(target_missing));
        panel->SetOutputBundleDir(target_missing.string());
        panel->SetOverwriteExisting(allow_overwrite);
        {
            ScopedBeforeStageHook hook([&](const std::string& out_dir) {
                replace_target_with_bundle(std::filesystem::path(out_dir), seed_bundle_b);
            });
            EXPECT_FALSE(panel->TriggerExport(false));
        }
        const EditorSceneBundleExportResult& res = panel->GetLastExportResult();
        EXPECT_FALSE(res.ok);
        EXPECT_FALSE(res.bundle_written);
        EXPECT_TRUE(res.blocked_by_target_changed_since_preflight);
        EXPECT_EQ(res.error_code, "target_changed_since_preflight");
        EXPECT_EQ(ReadWholeFile(target_missing / "manifest.sha256"), bundle_b_manifest_sha);
        EXPECT_EQ(ReadWholeFile(target_missing / "scene_descriptor.v1.json"), bundle_b_desc_bytes);
        EXPECT_TRUE(ReadOnlySceneExtractor::VerifyBundleDirectoryIntegrity(target_missing.string()));
        EXPECT_EQ(count_leftover_temp_dirs(f.temp_dir), 0u);
    }

    // Case 3: Initial state = ExistingEmptyDir (with overwrite_existing=true).
    // Another task populates that empty directory with valid Bundle B before WriteBundle() ->
    // MUST fail closed with target_changed_since_preflight and preserve Bundle B untouched!
    {
        const std::filesystem::path target_empty = f.temp_dir / "race_empty_dir";
        std::filesystem::create_directories(target_empty);
        panel->SetOutputBundleDir(target_empty.string());
        panel->SetOverwriteExisting(true);
        {
            ScopedBeforeStageHook hook([&](const std::string& out_dir) {
                replace_target_with_bundle(std::filesystem::path(out_dir), seed_bundle_b);
            });
            EXPECT_FALSE(panel->TriggerExport(false));
        }
        const EditorSceneBundleExportResult& res = panel->GetLastExportResult();
        EXPECT_FALSE(res.ok);
        EXPECT_FALSE(res.bundle_written);
        EXPECT_TRUE(res.blocked_by_target_changed_since_preflight);
        EXPECT_EQ(res.error_code, "target_changed_since_preflight");
        EXPECT_EQ(ReadWholeFile(target_empty / "manifest.sha256"), bundle_b_manifest_sha);
        EXPECT_EQ(ReadWholeFile(target_empty / "scene_descriptor.v1.json"), bundle_b_desc_bytes);
        EXPECT_TRUE(ReadOnlySceneExtractor::VerifyBundleDirectoryIntegrity(target_empty.string()));
        EXPECT_EQ(count_leftover_temp_dirs(f.temp_dir), 0u);
    }

    // Case 4: Stage -> Publish window (ExistingVerifiedBundle A replaced by valid Bundle B right
    // before atomic swap inside WriteBundle) -> rollback MUST preserve Bundle B and return
    // target_changed_since_preflight!
    {
        const std::filesystem::path target_prepublish = f.temp_dir / "race_pre_publish_bundle";
        panel->SetOutputBundleDir(target_prepublish.string());
        panel->SetOverwriteExisting(false);
        ASSERT_TRUE(panel->TriggerExport(false)) << panel->GetLastExportResult().error;
        panel->SetOverwriteExisting(true);
        {
            ScopedPrePublishHook hook([&](const std::string& /*stage_dir*/, const std::string& target_dir) {
                replace_target_with_bundle(std::filesystem::path(target_dir), seed_bundle_b);
            });
            EXPECT_FALSE(panel->TriggerExport(false));
        }
        const EditorSceneBundleExportResult& res = panel->GetLastExportResult();
        EXPECT_FALSE(res.ok);
        EXPECT_FALSE(res.bundle_written);
        EXPECT_TRUE(res.blocked_by_target_changed_since_preflight);
        EXPECT_EQ(res.error_code, "target_changed_since_preflight");
        EXPECT_EQ(ReadWholeFile(target_prepublish / "manifest.sha256"), bundle_b_manifest_sha);
        EXPECT_EQ(ReadWholeFile(target_prepublish / "scene_descriptor.v1.json"), bundle_b_desc_bytes);
        EXPECT_TRUE(ReadOnlySceneExtractor::VerifyBundleDirectoryIntegrity(target_prepublish.string()));
        EXPECT_EQ(count_leftover_temp_dirs(f.temp_dir), 0u);
    }

    // Case 5: UI Pre-Overwrite Diff Preview -> user confirms cross-source overwrite for Bundle A ->
    // external task swaps target to Bundle C before clicking Export -> MUST reject with
    // target_changed_since_preflight, disarm ConfirmCrossSourceOverwrite, clear stale preview,
    // and preserve Bundle C untouched!
    {
        const std::filesystem::path target_preview_race = f.temp_dir / "race_preview_to_export";
        panel->SetOutputBundleDir(target_preview_race.string());
        panel->SetOverwriteExisting(false);
        ASSERT_TRUE(panel->TriggerExport(false)) << panel->GetLastExportResult().error;

        ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_b));
        panel->SetOutputBundleDir(target_preview_race.string());
        panel->SetOverwriteExisting(true);
        ASSERT_NE(panel->TriggerPreviewOverwriteDiffAsync(), 0u);
        ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
        ASSERT_TRUE(panel->HasLastPreOverwritePreview());
        ASSERT_TRUE(panel->GetLastPreOverwritePreview().ok);
        ASSERT_TRUE(panel->GetLastPreOverwritePreview().cross_source_scene_overwrite);
        ASSERT_TRUE(panel->GetLastPreOverwritePreview().target_preflight_snapshot.has_value());

        panel->SetConfirmCrossSourceOverwrite(true);
        // External process replaces Bundle A with Bundle C between Preview and clicking Export.
        replace_target_with_bundle(target_preview_race, seed_bundle_c);

        EXPECT_FALSE(panel->TriggerExport(false));
        const EditorSceneBundleExportResult& res = panel->GetLastExportResult();
        EXPECT_FALSE(res.ok);
        EXPECT_FALSE(res.bundle_written);
        EXPECT_TRUE(res.blocked_by_target_changed_since_preflight);
        EXPECT_EQ(res.error_code, "target_changed_since_preflight");
        EXPECT_FALSE(panel->IsConfirmCrossSourceOverwriteChecked());
        EXPECT_FALSE(panel->HasLastPreOverwritePreview());
        EXPECT_EQ(ReadWholeFile(target_preview_race / "manifest.sha256"), bundle_c_manifest_sha);
        EXPECT_EQ(ReadWholeFile(target_preview_race / "scene_descriptor.v1.json"), bundle_c_desc_bytes);
        EXPECT_TRUE(ReadOnlySceneExtractor::VerifyBundleDirectoryIntegrity(target_preview_race.string()));
        EXPECT_EQ(count_leftover_temp_dirs(f.temp_dir), 0u);
    }
}

TEST(TestEditorSceneBundleWorkflow, S44d_10_CrossSourceConfirmationRequiresFreshPreviewAndDisarmsOnSceneChange) {
    SceneBundleEditorFixture f("gobot_s44d_10_cross_source_preview_and_scene_edit_guard");
    const std::string tool_path = "res://assets/tool_v1.jscn";
    BuildModularWorkstationInEditor(f, tool_path, /*leave_prop_missing_stable_id=*/false);

    const std::string scene_a = "res://scene_a.jscn";
    const std::string scene_b = "res://scene_b.jscn";
    const std::string scene_c = "res://scene_c.jscn";
    ASSERT_TRUE(f.editor->SaveEditedScene(scene_a));

    auto create_prop_scene = [&](const std::string& path,
                                 const std::string& name,
                                 const std::string& stable_id,
                                 double mass) {
        ASSERT_TRUE(f.editor->NewEditedScene());
        auto* prop = Object::New<RigidBody3D>();
        prop->SetName(name);
        prop->SetStableId(stable_id);
        prop->SetMass(mass);
        prop->SetPosition(Vector3(0.0, 0.3, 0.25));
        AddBoxCollision(prop, stable_id + "_col", Vector3(0.25, 0.25, 0.25), stable_id + "_col");
        f.Root()->AddChild(prop);
        ASSERT_TRUE(f.editor->SaveEditedScene(path));
    };
    create_prop_scene(scene_b, "SceneBProp", "scene_b_prop", 2.0);
    create_prop_scene(scene_c, "SceneCProp", "scene_c_prop", 4.0);

    const std::filesystem::path target_dir = f.temp_dir / "cross_source_target";
    const std::filesystem::path seed_bundle_c = f.temp_dir / "seed_bundle_c";
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
                        scene_b, target_dir.string(), MakeNativePrecisionExportOptions(), {})
                        .ok);
    ASSERT_TRUE(SceneBundleWorkflow::ExportSceneBundleFromPath(
                        scene_c, seed_bundle_c.string(), MakeNativePrecisionExportOptions(), {})
                        .ok);
    const std::string bundle_b_manifest_sha = ReadWholeFile(target_dir / "manifest.sha256");
    const std::string bundle_c_manifest_sha = ReadWholeFile(seed_bundle_c / "manifest.sha256");
    const std::string bundle_c_desc_bytes = ReadWholeFile(seed_bundle_c / "scene_descriptor.v1.json");

    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_a));
    SceneBundlePanel* panel = f.Panel();
    ASSERT_NE(panel, nullptr);
    if (!ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        panel->SetAllowF32PreviewExport(true);
        panel->SetInspectF32PreviewBundles(true);
    }

    // Negative Control 1: Unpreviewed direct Export blocked on Bundle B -> user tries to confirm
    // without running Preview -> external task replaces Bundle B with Bundle C -> retry Export
    // MUST stay blocked and preserve Bundle C untouched!
    panel->SetOutputBundleDir(target_dir.string());
    panel->SetOverwriteExisting(true);
    EXPECT_FALSE(panel->TriggerExport(false));
    EXPECT_TRUE(panel->GetLastExportResult().blocked_by_cross_source_scene_overwrite);
    EXPECT_EQ(panel->GetLastExportResult().error_code, "cross_source_scene_overwrite");
    EXPECT_FALSE(panel->HasValidPreOverwritePreviewSnapshot());

    panel->SetConfirmCrossSourceOverwrite(true);
    EXPECT_FALSE(panel->IsConfirmCrossSourceOverwriteChecked());

    {
        std::error_code ec;
        std::filesystem::remove_all(target_dir, ec);
        std::filesystem::copy(seed_bundle_c, target_dir, std::filesystem::copy_options::recursive, ec);
        ASSERT_FALSE(ec) << ec.message();
    }

    EXPECT_FALSE(panel->TriggerExport(false));
    EXPECT_FALSE(panel->GetLastExportResult().bundle_written);
    EXPECT_TRUE(panel->GetLastExportResult().blocked_by_cross_source_scene_overwrite);
    EXPECT_EQ(panel->GetLastExportResult().error_code, "cross_source_scene_overwrite");
    EXPECT_EQ(ReadWholeFile(target_dir / "manifest.sha256"), bundle_c_manifest_sha);
    EXPECT_EQ(ReadWholeFile(target_dir / "scene_descriptor.v1.json"), bundle_c_desc_bytes);

    // Backend defense-in-depth: even calling Editor::ExportEditedSceneBundle directly with
    // allow_cross_source_scene_overwrite=true but NO expected_target_snapshot MUST refuse!
    {
        EditorSceneBundleExportOptions raw_opts;
        raw_opts.output_dir = target_dir.string();
        raw_opts.export_options = MakeNativePrecisionExportOptions();
        raw_opts.write_options.overwrite_existing = true;
        raw_opts.allow_cross_source_scene_overwrite = true;
        const EditorSceneBundleExportResult raw_res = f.editor->ExportEditedSceneBundle(raw_opts);
        EXPECT_FALSE(raw_res.ok);
        EXPECT_FALSE(raw_res.bundle_written);
        EXPECT_TRUE(raw_res.blocked_by_cross_source_scene_overwrite);
        EXPECT_EQ(raw_res.error_code, "cross_source_scene_overwrite");
        EXPECT_EQ(ReadWholeFile(target_dir / "manifest.sha256"), bundle_c_manifest_sha);
    }

    // Negative Control 2: Preview locks Bundle C -> user confirms -> scene is edited/saved ->
    // NotifySceneSavedOrChanged() and SceneChangeVersion MUST immediately invalidate Preview AND
    // disarm cross-source confirmation so Export is refused until a fresh Preview is run!
    ASSERT_NE(panel->TriggerPreviewOverwriteDiffAsync(), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->HasValidPreOverwritePreviewSnapshot());
    ASSERT_TRUE(panel->GetLastPreOverwritePreview().cross_source_scene_overwrite);
    panel->SetConfirmCrossSourceOverwrite(true);
    ASSERT_TRUE(panel->IsConfirmCrossSourceOverwriteChecked());

    // Mutate scene via PhysicsSettings + SaveCurrentScene (triggers NotifySceneSavedOrChanged).
    auto* ps = Object::PointerCastTo<PhysicsSettings>(
            Editor::ResolveNodeByScenePath(f.Root(), "/Scene/PhysicsSettings"));
    ASSERT_NE(ps, nullptr);
    ps->SetIterations(75);
    ASSERT_TRUE(f.editor->SaveCurrentScene());
    EXPECT_FALSE(panel->HasValidPreOverwritePreviewSnapshot());
    EXPECT_FALSE(panel->HasLastPreOverwritePreview());
    EXPECT_FALSE(panel->IsConfirmCrossSourceOverwriteChecked());

    EXPECT_FALSE(panel->TriggerExport(false));
    EXPECT_FALSE(panel->GetLastExportResult().bundle_written);
    EXPECT_TRUE(panel->GetLastExportResult().blocked_by_cross_source_scene_overwrite);
    EXPECT_EQ(panel->GetLastExportResult().error_code, "cross_source_scene_overwrite");
    EXPECT_EQ(ReadWholeFile(target_dir / "manifest.sha256"), bundle_c_manifest_sha);

    // Negative Control 2b: In-memory scene change (without saving) via SceneCommand also immediately
    // invalidates Preview & confirmation even before SaveCurrentScene is invoked!
    ASSERT_NE(panel->TriggerPreviewOverwriteDiffAsync(), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->HasValidPreOverwritePreviewSnapshot());
    panel->SetConfirmCrossSourceOverwrite(true);
    ASSERT_TRUE(panel->IsConfirmCrossSourceOverwriteChecked());

    const std::uint64_t ver_before = f.editor->GetSceneChangeVersion();
    auto cmd = std::make_unique<SetNodePropertyCommand>(
            ps->GetInstanceId(), "iterations", Variant(80));
    ASSERT_TRUE(f.Context()->ExecuteSceneCommand(std::move(cmd)));
    ASSERT_NE(f.editor->GetSceneChangeVersion(), ver_before);
    EXPECT_FALSE(panel->HasValidPreOverwritePreviewSnapshot());
    EXPECT_FALSE(panel->IsConfirmCrossSourceOverwriteChecked());

    // Saving & running a fresh Preview -> Confirm -> Export now succeeds cleanly!
    ASSERT_TRUE(f.editor->SaveCurrentScene());
    ASSERT_NE(panel->TriggerPreviewOverwriteDiffAsync(), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->HasValidPreOverwritePreviewSnapshot());
    panel->SetConfirmCrossSourceOverwrite(true);
    ASSERT_TRUE(panel->IsConfirmCrossSourceOverwriteChecked());
    ASSERT_TRUE(panel->TriggerExport(false)) << panel->GetLastExportResult().error;
    EXPECT_TRUE(panel->GetLastExportResult().bundle_written);
    EXPECT_EQ(panel->GetLastExportResult().outcome, EditorSceneBundleExportOutcome::SucceededVerified);
    EXPECT_EQ(panel->GetLastExportResult().export_report.source_scene_path, scene_a);
    EXPECT_NE(ReadWholeFile(target_dir / "manifest.sha256"), bundle_c_manifest_sha);
    EXPECT_NE(ReadWholeFile(target_dir / "manifest.sha256"), bundle_b_manifest_sha);
}

TEST(TestEditorSceneBundleWorkflow, S45b_InitialSelfContactPreflightPanelControlsAndDiagnostics) {
    SceneBundleEditorFixture f("s45b_self_contact_panel");
    SceneBundlePanel* panel = f.Panel();
    ASSERT_NE(panel, nullptr);

    // Author a live robot with two opposing jaw boxes overlapping by ~10 mm at initial_position=0.
    auto* root = Object::New<Node3D>();
    root->SetName("SelfContactScene");
    auto* robot = Object::New<Robot3D>();
    robot->SetName("jaw_bot");
    robot->SetStableId("jaw_bot");
    root->AddChild(robot);

    auto* base = Object::New<Link3D>();
    base->SetName("base");
    base->SetStableId("base");
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(2.0));
    base->SetInertiaDiagonal(Vector3(0.02, 0.02, 0.02));
    robot->AddChild(base);

    for (const auto& [side, sign_x] : std::vector<std::pair<std::string, double>>{{"a", -1.0}, {"b", 1.0}}) {
        auto* j = Object::New<Joint3D>();
        j->SetName("jaw_" + side + "_joint");
        j->SetStableId("jaw_" + side + "_joint");
        j->SetJointType(JointType::Revolute);
        j->SetParentLink("base");
        j->SetChildLink("jaw_" + side + "_link");
        j->SetPosition(Vector3(sign_x * 0.05, 0.0, 0.40));
        j->SetAxis(Vector3(0.0, -sign_x, 0.0));
        j->SetLowerLimit(static_cast<RealType>(0.0));
        j->SetUpperLimit(static_cast<RealType>(2.0));
        j->SetInitialPosition(static_cast<RealType>(0.0));
        base->AddChild(j);

        auto* link = Object::New<Link3D>();
        link->SetName("jaw_" + side + "_link");
        link->SetStableId("jaw_" + side + "_link");
        link->SetHasInertial(true);
        link->SetMass(static_cast<RealType>(0.2));
        link->SetInertiaDiagonal(Vector3(0.001, 0.001, 0.001));
        j->AddChild(link);

        auto* col = Object::New<CollisionShape3D>();
        col->SetName("jaw_" + side + "_col");
        col->SetStableId("jaw_" + side + "_col");
        col->SetPosition(Vector3(-sign_x * 0.025, 0.0, -0.05));
        auto box = MakeRef<BoxShape3D>();
        box->SetSize(Vector3(0.06, 0.04, 0.04));
        col->SetShape(box);
        link->AddChild(col);
    }

    const std::string scene_res = "res://s45b_self_contact.jscn";
    Ref<PackedScene> packed = MakeRef<PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    ASSERT_TRUE(ResourceSaver::Save(packed, scene_res, ResourceSaverFlags::None));
    Object::Delete(root);
    ASSERT_TRUE(f.editor->OpenSceneFromPath(scene_res));

    // Default Validate Live Scene: warning-only, surfaces structured pair & renders panel without ImGui errors.
    panel->SetCheckInitialSelfContacts(true);
    panel->SetInitialSelfContactThresholdMm(1.0);
    panel->SetFailOnInitialSelfContact(false);
    ASSERT_TRUE(panel->TriggerValidate(SceneBundleValidationSource::LiveScene));

    const auto& res_warn = panel->GetLastValidationResult().report;
#ifdef GOBOT_HAS_MUJOCO
    EXPECT_TRUE(res_warn.initial_self_contact_check.executed);
    EXPECT_EQ(res_warn.initial_self_contact_check.status, "warning");
    ASSERT_EQ(res_warn.initial_self_contact_check.pairs.size(), 1u);
    EXPECT_EQ(res_warn.initial_self_contact_check.pairs.front().relevant_joints.size(), 2u);
    EXPECT_TRUE(panel->IsLastStatusWarning());
#else
    EXPECT_FALSE(res_warn.initial_self_contact_check.executed);
    EXPECT_EQ(res_warn.initial_self_contact_check.status, "skipped_backend_unavailable");
#endif

    // Render Validate tab in headless ImGui to verify controls & InitialSelfContacts tree layout.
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
    panel->OpenAndFocusTab(SceneBundlePanel::Tab::Validate, false);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(900.0f, 480.0f), ImGuiCond_Always);
    if (ImGui::Begin("SceneBundleHeadlessHostS45b")) {
        panel->OnImGuiContent();
    }
    ImGui::End();
    ImGui::Render();
    io.ConfigDebugHighlightIdConflicts = prev_conflict;

#ifdef GOBOT_HAS_MUJOCO
    // Tightening strict mode fails validation; raising threshold above 10 mm clears it cleanly.
    panel->SetFailOnInitialSelfContact(true);
    EXPECT_FALSE(panel->TriggerValidate(SceneBundleValidationSource::LiveScene));
    EXPECT_EQ(panel->GetLastValidationResult().report.error_code,
              ReadOnlySceneExportErrorCode::InitialSelfContactDetected);

    panel->SetInitialSelfContactThresholdMm(25.0);
    ASSERT_TRUE(panel->TriggerValidate(SceneBundleValidationSource::LiveScene));
    EXPECT_EQ(panel->GetLastValidationResult().report.initial_self_contact_check.status, "passed");
    EXPECT_TRUE(panel->GetLastValidationResult().report.initial_self_contact_check.pairs.empty());

    // Async export must also propagate initial_self_contact_check into export_report.
    const std::filesystem::path async_out = f.temp_dir / "s45b_async_export_bundle";
    panel->SetOutputBundleDir(async_out.string());
    panel->SetOverwriteExisting(false);
    panel->SetAllowF32PreviewExport(!ReadOnlySceneExtractor::IsDoublePrecisionBuild());
    ASSERT_NE(panel->TriggerExportAsync(false), 0u);
    ASSERT_TRUE(panel->WaitForAsyncIdleForTesting());
    ASSERT_TRUE(panel->HasLastExportResult());
    ASSERT_TRUE(panel->GetLastExportResult().ok) << panel->GetLastExportResult().error;
    EXPECT_TRUE(panel->GetLastExportResult().export_report.initial_self_contact_check.executed);
    EXPECT_EQ(panel->GetLastExportResult().export_report.initial_self_contact_check.status, "passed");
    EXPECT_TRUE(panel->GetLastExportResult().export_report.initial_self_contact_check.pairs.empty());
#endif
}

TEST(TestEditorSceneBundleWorkflow, S45d_SharedMountedToolPreservesScopedStableIdInExpandInstancesAndPlayMode) {
    SceneBundleEditorFixture f("s45d_shared_tool_play_identity");

    // 1. Author a reusable tool scene with explicit authored stable_ids on link, shape, and AttachmentPad3D.
    const std::string tool_res = "res://shared_play_tool.jscn";
    {
        auto* tool = Object::New<Robot3D>();
        tool->SetName("SharedTool");
        tool->SetMode(RobotMode::Assembly);

        auto* palm = Object::New<Link3D>();
        palm->SetName("palm");
        palm->SetStableId("palm");
        palm->SetHasInertial(true);
        palm->SetMass(static_cast<RealType>(0.4));
        palm->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        AddBoxCollision(palm, "palm_col", Vector3(0.06, 0.06, 0.04), "palm_col");
        tool->AddChild(palm);

        auto* pad = Object::New<AttachmentPad3D>();
        pad->SetName("suction_pad");
        pad->SetStableId("suction_pad");
        pad->SetPosition(Vector3(0.0, 0.0, -0.025));
        palm->AddChild(pad);

        auto* jaw_j = Object::New<Joint3D>();
        jaw_j->SetName("jaw_joint");
        jaw_j->SetStableId("jaw_joint");
        jaw_j->SetJointType(JointType::Revolute);
        jaw_j->SetParentLink("palm");
        jaw_j->SetChildLink("jaw_link");
        jaw_j->SetPosition(Vector3(0.0, 0.03, 0.0));
        jaw_j->SetAxis(Vector3(1.0, 0.0, 0.0));
        jaw_j->SetLowerLimit(static_cast<RealType>(0.0));
        jaw_j->SetUpperLimit(static_cast<RealType>(2.0));
        jaw_j->SetJointReferencePosition(static_cast<RealType>(0.0));
        jaw_j->SetInitialPosition(static_cast<RealType>(0.75));
        palm->AddChild(jaw_j);

        auto* jaw_l = Object::New<Link3D>();
        jaw_l->SetName("jaw_link");
        jaw_l->SetStableId("jaw_link");
        jaw_l->SetHasInertial(true);
        jaw_l->SetMass(static_cast<RealType>(0.1));
        jaw_l->SetInertiaDiagonal(Vector3(0.0005, 0.0005, 0.0005));
        jaw_j->AddChild(jaw_l);

        Ref<PackedScene> packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(tool));
        ASSERT_TRUE(ResourceSaver::Save(packed, tool_res, ResourceSaverFlags::None));
        Object::Delete(tool);
    }

    // 2. Build a dual-arm robot mounting the SAME tool asset onto both left and right mounts.
    auto* root = Object::New<Node3D>();
    root->SetName("DualArmWorkstation");
    auto* bot = Object::New<Robot3D>();
    bot->SetName("dual_bot");
    bot->SetStableId("dual_bot");
    root->AddChild(bot);

    auto* base = Object::New<Link3D>();
    base->SetName("base_link");
    base->SetStableId("base_link");
    base->SetHasInertial(true);
    base->SetMass(static_cast<RealType>(5.0));
    base->SetInertiaDiagonal(Vector3(0.08, 0.08, 0.08));
    bot->AddChild(base);

    Ref<PackedScene> loaded_tool = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(tool_res, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded_tool.IsValid());

    auto mount_tool = [&](const std::string& side, RealType y_offset) -> Node* {
        auto* mount = Object::New<Joint3D>();
        mount->SetName(side + "_mount");
        mount->SetStableId(side + "_mount");
        mount->SetJointType(JointType::Fixed);
        mount->SetPosition(Vector3(0.25, y_offset, 0.50));
        base->AddChild(mount);

        Node* inst = loaded_tool->Instantiate();
        EXPECT_NE(inst, nullptr);
        inst->SetName("SharedTool");
        inst->SetSceneInstance(loaded_tool);
        inst->SetStableId(side + "_tool");
        EXPECT_TRUE(inst->SetPropertyOverride(NodePath("."), "stable_id", Variant(side + "_tool")));
        mount->AddChild(inst);
        return inst;
    };
    Node* left_tool = mount_tool("left", static_cast<RealType>(0.25));
    Node* right_tool = mount_tool("right", static_cast<RealType>(-0.25));
    ASSERT_NE(left_tool, nullptr);
    ASSERT_NE(right_tool, nullptr);

    const std::string ws_res = "res://dual_shared_tool_play.jscn";
    {
        Ref<PackedScene> packed_ws = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_ws->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed_ws, ws_res, ResourceSaverFlags::None));
        Object::Delete(root);
    }

    ASSERT_TRUE(f.editor->OpenSceneFromPath(ws_res));
    Node3D* edited_root = f.editor->GetEditedSceneRoot();
    ASSERT_NE(edited_root, nullptr);

    Node* ed_left_pad = edited_root->GetNodeOrNull(NodePath("dual_bot/base_link/left_mount/SharedTool/palm/suction_pad"));
    Node* ed_right_pad = edited_root->GetNodeOrNull(NodePath("dual_bot/base_link/right_mount/SharedTool/palm/suction_pad"));
    ASSERT_NE(ed_left_pad, nullptr);
    ASSERT_NE(ed_right_pad, nullptr);
    const ResolvedStableIdentity ed_l_id = ResolveNodeStableIdentity(ed_left_pad, edited_root);
    const ResolvedStableIdentity ed_r_id = ResolveNodeStableIdentity(ed_right_pad, edited_root);
    EXPECT_EQ(ed_l_id.source, StableIdentitySource::InstanceScoped);
    EXPECT_EQ(ed_r_id.source, StableIdentitySource::InstanceScoped);
    EXPECT_EQ(ed_l_id.stable_key, "left_tool::suction_pad");
    EXPECT_EQ(ed_r_id.stable_key, "right_tool::suction_pad");
    EXPECT_NE(ed_l_id.stable_id, ed_r_id.stable_id);

    // 3. ExpandInstances (the exact clone path used by ScenePlaySession) must preserve bit-for-bit
    //    identical InstanceScoped stable_key & stable_id on both arms with zero duplicate collision!
    {
        Ref<PackedScene> expanded = MakeRef<PackedScene>();
        ASSERT_TRUE(expanded->Pack(edited_root, PackedScene::PackMode::ExpandInstances));
        Node* flat_root = expanded->Instantiate();
        ASSERT_NE(flat_root, nullptr);

        Node* flat_left_pad = flat_root->GetNodeOrNull(NodePath("dual_bot/base_link/left_mount/SharedTool/palm/suction_pad"));
        Node* flat_right_pad = flat_root->GetNodeOrNull(NodePath("dual_bot/base_link/right_mount/SharedTool/palm/suction_pad"));
        ASSERT_NE(flat_left_pad, nullptr);
        ASSERT_NE(flat_right_pad, nullptr);
        const ResolvedStableIdentity fl_id = ResolveNodeStableIdentity(flat_left_pad, flat_root);
        const ResolvedStableIdentity fr_id = ResolveNodeStableIdentity(flat_right_pad, flat_root);
        EXPECT_EQ(fl_id.source, StableIdentitySource::InstanceScoped);
        EXPECT_EQ(fr_id.source, StableIdentitySource::InstanceScoped);
        EXPECT_EQ(fl_id.stable_key, ed_l_id.stable_key);
        EXPECT_EQ(fr_id.stable_key, ed_r_id.stable_key);
        EXPECT_EQ(fl_id.stable_id, ed_l_id.stable_id);
        EXPECT_EQ(fr_id.stable_id, ed_r_id.stable_id);

        CompiledPhysicsScene compiled;
        std::string compile_err;
        EXPECT_TRUE(PhysicsSceneCompiler::Compile(flat_root, &compiled, &compile_err)) << compile_err;

        // Explicit SetStableId on an expanded node cleanly overrides the baked expanded key.
        flat_left_pad->SetStableId("override_pad");
        const ResolvedStableIdentity ov_id = ResolveNodeStableIdentity(flat_left_pad, flat_root);
        EXPECT_EQ(ov_id.source, StableIdentitySource::Authored);
        EXPECT_EQ(ov_id.stable_key, "override_pad");

        Object::Delete(flat_root);
    }

    // 4. Real Editor::PlayScene() must start cleanly without Duplicate physics stable id,
    //    switch the throwaway runtime Robot3D clone to Motion mode so authored initial_position
    //    syncs visually in the 3D viewport, and leave the authored edited Robot3D in Assembly mode!
    auto* ed_bot = Object::PointerCastTo<Robot3D>(edited_root->GetNodeOrNull(NodePath("dual_bot")));
    ASSERT_NE(ed_bot, nullptr);
    EXPECT_EQ(ed_bot->GetMode(), RobotMode::Assembly);

    ASSERT_TRUE(f.editor->PlayScene()) << f.simulation_server.GetLastError();
    Node* play_root = f.editor->GetActiveSceneRoot();
    ASSERT_NE(play_root, nullptr);
    auto* play_bot = Object::PointerCastTo<Robot3D>(play_root->GetNodeOrNull(NodePath("dual_bot")));
    ASSERT_NE(play_bot, nullptr);
    EXPECT_EQ(play_bot->GetMode(), RobotMode::Motion);
    EXPECT_EQ(ed_bot->GetMode(), RobotMode::Assembly);
    auto* play_left_jaw = Object::PointerCastTo<Joint3D>(
            play_root->GetNodeOrNull(NodePath("dual_bot/base_link/left_mount/SharedTool/palm/jaw_joint")));
    auto* play_right_jaw = Object::PointerCastTo<Joint3D>(
            play_root->GetNodeOrNull(NodePath("dual_bot/base_link/right_mount/SharedTool/palm/jaw_joint")));
    ASSERT_NE(play_left_jaw, nullptr);
    ASSERT_NE(play_right_jaw, nullptr);
#ifdef GOBOT_HAS_MUJOCO
    EXPECT_NEAR(static_cast<double>(play_left_jaw->GetJointPosition()), 0.75, 1e-5);
    EXPECT_NEAR(static_cast<double>(play_right_jaw->GetJointPosition()), 0.75, 1e-5);
#endif
    Node* play_left_pad = play_root->GetNodeOrNull(NodePath("dual_bot/base_link/left_mount/SharedTool/palm/suction_pad"));
    Node* play_right_pad = play_root->GetNodeOrNull(NodePath("dual_bot/base_link/right_mount/SharedTool/palm/suction_pad"));
    ASSERT_NE(play_left_pad, nullptr);
    ASSERT_NE(play_right_pad, nullptr);
    EXPECT_EQ(ResolveNodeStableIdentity(play_left_pad, play_root).stable_id, ed_l_id.stable_id);
    EXPECT_EQ(ResolveNodeStableIdentity(play_right_pad, play_root).stable_id, ed_r_id.stable_id);
    ASSERT_TRUE(f.editor->StopScene());
    EXPECT_EQ(ed_bot->GetMode(), RobotMode::Assembly);

    // 5. Negative control: duplicate instance stable_id must still fail closed in PlayScene!
    Node* ed_right_tool = edited_root->GetNodeOrNull(NodePath("dual_bot/base_link/right_mount/SharedTool"));
    ASSERT_NE(ed_right_tool, nullptr);
    ASSERT_TRUE(ed_right_tool->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("left_tool"))));
    ed_right_tool->SetStableId("left_tool");
    EXPECT_FALSE(f.editor->PlayScene());
    EXPECT_NE(f.simulation_server.GetLastError().find("Duplicate physics stable id"), std::string::npos)
            << f.simulation_server.GetLastError();
}

} // namespace
