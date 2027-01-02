/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gobot/scene/scene_descriptor.hpp"
#include "gobot_export.h"

namespace gobot {

inline constexpr std::uint32_t kSceneWorkflowToolSchemaVersion = 1;

enum class SceneWorkflowExitCode : int {
    Ok = 0,
    Error = 1,
    InvalidArguments = 2,
    StaleBundle = 3,
    BreakingDiff = 4,
};

struct SceneValidationReport {
    std::uint32_t schema_version{kSceneWorkflowToolSchemaVersion};
    bool ok{false};
    ReadOnlySceneExportErrorCode error_code{ReadOnlySceneExportErrorCode::Ok};
    std::string error;
    std::string build_real_precision;
    bool allow_f32_preview{false};
    std::string source_scene_path;
    std::string descriptor_sha256;
    std::uint64_t robot_count{0};
    std::uint64_t link_count{0};
    std::uint64_t joint_count{0};
    std::uint64_t attachment_pad_count{0};
    std::uint64_t camera_count{0};
    std::uint64_t terrain_count{0};
    std::uint64_t loose_collision_shape_count{0};
    std::uint64_t referenced_scene_count{0};
    std::uint64_t referenced_resource_count{0};
    std::uint64_t warning_count{0};
    std::uint64_t error_count{0};
    std::vector<std::string> path_fallback_entity_paths;
    bool has_compiled_mujoco_artifact{false};
    std::vector<PhysicsSceneCompileDiagnostic> diagnostics;
    InitialSelfContactCheckReport initial_self_contact_check;
};

struct SceneBundleExportReport {
    std::uint32_t schema_version{kReadOnlySceneDescriptorSchemaVersion};
    bool ok{false};
    ReadOnlySceneExportErrorCode error_code{ReadOnlySceneExportErrorCode::Ok};
    std::string error;
    std::string build_real_precision;
    bool allow_f32_preview{false};
    std::string source_scene_path;
    std::string descriptor_sha256;
    std::string output_dir;
    std::uint64_t robot_count{0};
    std::uint64_t camera_count{0};
    std::uint64_t loose_collision_shape_count{0};
    std::uint64_t referenced_scene_count{0};
    std::uint64_t referenced_resource_count{0};
    bool has_compiled_mujoco_artifact{false};
    InitialSelfContactCheckReport initial_self_contact_check;
    ReadOnlySceneExportResult extracted;
};

struct StaleDependencyEntry {
    std::string kind;          // "scene" | "resource"
    std::string path;          // normalized res://... or relative path
    std::string reason;        // "modified" | "added" | "removed" | "missing" | "missing_resource_provenance"
    std::string expected_sha256;
    std::string actual_sha256;
    std::string resource_type;
};

struct SceneBundleVerifyOptions {
    bool require_double_precision{true};
    bool verify_sha256{true};
    // Optional project root directory for full transitive dependency staleness verification
    // (covers .jscn scenes + all external STL/OBJ/PLY/GLB/GLTF/MTL/BIN/JRES/textures/configs).
    std::string against_project_dir;
    // Optional override for source scene path when checking against a project.
    std::string source_scene_override;
    // Optional background progress & cancellation hooks (safe on worker threads).
    SceneBundleProgressCallback progress_callback;
    SceneBundleCancelCheck is_cancelled;
};

struct SceneBundleVerifyReport {
    std::uint32_t schema_version{kSceneWorkflowToolSchemaVersion};
    bool ok{false};
    bool stale{false};
    std::string error_code{"ok"};
    std::string error;
    std::string bundle_dir;
    std::uint32_t descriptor_schema_version{0};
    std::string build_real_precision;
    bool allow_f32_preview{false};
    std::string source_scene_path;
    std::string descriptor_sha256;
    std::uint64_t checked_file_count{0};
    std::uint64_t checked_scene_count{0};
    std::uint64_t checked_resource_count{0};
    bool has_compiled_mujoco_artifact{false};
    std::vector<StaleDependencyEntry> stale_dependencies;
};

struct SceneBundleDiffOptions {
    bool require_double_precision{true};
    double position_tolerance_m{1e-6};
    double angle_tolerance_deg{1e-4};
    double mass_tolerance_kg{1e-6};
    double param_tolerance{1e-9};
    SceneBundleProgressCallback progress_callback;
    SceneBundleCancelCheck is_cancelled;
};

struct SceneBundleDescriptorSnapshot {
    std::string label;
    std::string descriptor_sha256;
    Json descriptor_json;
    std::string build_real_precision;
    bool allow_f32_preview{false};
    std::string source_scene_path;
    bool has_compiled_mujoco_artifact{false};
};

// High-impact change summary extracted deterministically from SceneBundleDiffReport for
// pre-overwrite review and audit dashboards.
struct SceneBundleDiffHighlights {
    std::vector<std::string> robot_instance_replacements;
    std::vector<std::string> stable_id_changes;
    std::vector<std::string> joint_and_actuator_changes;
    std::vector<std::string> collision_geometry_changes;
    std::vector<std::string> attachment_pad_overload_changes;
    std::vector<std::string> physics_timestep_and_solver_changes;

    [[nodiscard]] bool HasAny() const noexcept {
        return !robot_instance_replacements.empty() ||
               !stable_id_changes.empty() ||
               !joint_and_actuator_changes.empty() ||
               !collision_geometry_changes.empty() ||
               !attachment_pad_overload_changes.empty() ||
               !physics_timestep_and_solver_changes.empty();
    }
};

struct SceneBundleFieldDelta {
    std::string field;
    Json before;
    Json after;
    std::optional<double> max_abs_delta;
};

struct SceneBundleInstanceReplacement {
    std::string stable_key;
    std::string before_stable_key;
    std::string after_stable_key;
    std::string scene_path;
    std::string parent_scene_path;
    std::string before_source_scene;
    std::string after_source_scene;
};

struct SceneBundleEntityDiff {
    std::string entity_kind; // "robot" | "link" | "joint" | "collision_shape" | "attachment_pad" | "sensor" | "camera" | "terrain"
    std::string stable_key;
    std::uint64_t stable_id{0};
    std::string stable_id_source;
    std::string before_name;
    std::string after_name;
    std::string before_scene_path;
    std::string after_scene_path;
    std::vector<std::string> categories; // subset of: "renamed", "moved", "physics_changed", "instance_replaced", "metadata_changed", "added", "removed"
    bool breaking{false};
    bool path_fallback_identity{false};
    std::string replaced_instance_scope;
    std::vector<SceneBundleFieldDelta> field_deltas;
};

struct SceneBundleDiffReport {
    std::uint32_t schema_version{kSceneWorkflowToolSchemaVersion};
    bool ok{false};
    std::string error_code{"ok"};
    std::string error;
    std::string before_bundle_dir;
    std::string after_bundle_dir;
    std::string before_source_scene_path;
    std::string after_source_scene_path;
    bool source_scene_changed{false};
    std::string before_descriptor_sha256;
    std::string after_descriptor_sha256;
    bool has_changes{false};
    bool has_breaking_changes{false};
    bool physics_settings_changed{false};
    bool compiled_artifact_changed{false};
    bool initial_state_changed{false};
    std::uint64_t renamed_count{0};
    std::uint64_t moved_count{0};
    std::uint64_t physics_changed_count{0};
    std::uint64_t instance_replaced_count{0};
    std::uint64_t metadata_changed_count{0};
    std::uint64_t added_count{0};
    std::uint64_t removed_count{0};
    std::uint64_t breaking_change_count{0};
    std::vector<SceneBundleFieldDelta> physics_settings_deltas;
    std::vector<SceneBundleFieldDelta> compiled_artifact_deltas;
    std::vector<SceneBundleFieldDelta> initial_state_deltas;
    std::vector<SceneBundleInstanceReplacement> instance_replacements;
    std::vector<SceneBundleEntityDiff> entity_diffs;
    std::vector<StaleDependencyEntry> provenance_changes;
};

enum class SceneCatalogBatchMode : std::uint8_t {
    Validate = 0,
    Export = 1,
    Verify = 2,
};

GOBOT_EXPORT const char* ToString(SceneCatalogBatchMode mode) noexcept;

struct SceneCatalogBatchOptions {
    SceneCatalogBatchMode mode{SceneCatalogBatchMode::Validate};
    bool overwrite_existing{false};
    bool allow_f32_override{false};
    bool fail_on_warnings_override{false};
    bool require_authored_stable_ids_override{false};
    bool fail_on_initial_self_contact_override{false};
};

struct SceneCatalogBatchEntryReport {
    std::string id;
    std::string scene;
    std::string bundle_dir;
    bool ok{false};
    bool stale{false};
    std::string status; // "passed" | "failed" | "stale" | "skipped"
    std::string error_code{"ok"};
    std::string error;
    std::string descriptor_sha256;
    std::uint64_t warning_count{0};
    std::string initial_self_contact_status;
    std::uint64_t initial_self_contact_pair_count{0};
    std::vector<StaleDependencyEntry> stale_dependencies;
};

struct SceneCatalogBatchReport {
    std::uint32_t schema_version{kSceneWorkflowToolSchemaVersion};
    bool ok{false};
    bool catalog_error{false};
    std::string error_code{"ok"};
    std::string error;
    std::string mode;
    std::string catalog_path;
    std::string project_root;
    std::uint64_t total_count{0};
    std::uint64_t passed_count{0};
    std::uint64_t failed_count{0};
    std::uint64_t stale_count{0};
    std::uint64_t skipped_count{0};
    std::vector<SceneCatalogBatchEntryReport> results;
};

struct SceneWorkflowCapabilities {
    bool info{true};
    bool strict_f64_export{false};
    bool strict_f64_validate{false};
    bool f32_preview_export{false};
    bool f32_preview_validate{false};
    bool verify_bundle{true};
    bool verify_bundle_against_project{true};
    bool verify_f64_bundle{true};
    bool diff_bundles{true};
    bool diff_f64_bundle{true};
    bool batch_verify{true};
    bool batch_strict_f64_export{false};
    bool batch_strict_f64_validate{false};
    bool mujoco_artifact_export{false};
};

struct SceneWorkflowInfoReport {
    std::uint32_t schema_version{kSceneWorkflowToolSchemaVersion};
    bool ok{true};
    std::string gobot_version;
    std::string gobot_version_commit;
    std::uint32_t bundle_format_version{kReadOnlySceneDescriptorSchemaVersion};
    std::uint32_t descriptor_schema_version{kReadOnlySceneDescriptorSchemaVersion};
    std::uint32_t workflow_schema_version{kSceneWorkflowToolSchemaVersion};
    std::string build_real_precision;
    bool is_double_precision_build{false};
    std::uint32_t real_t_bytes{0};
    bool mujoco_enabled{false};
    std::string strict_export_default_precision{"f64"};
    SceneWorkflowCapabilities capabilities;
};

// Single authoritative C++ workflow pipeline shared by Headless CLI, Python bindings, and Editor.
class GOBOT_EXPORT SceneBundleWorkflow {
public:
    static SceneWorkflowInfoReport GetWorkflowInfo();

    static SceneValidationReport ValidateSceneFromPath(
            const std::string& scene_path,
            const ReadOnlySceneExportOptions& options = {});

    static SceneValidationReport ValidateSceneFromNode(
            const Node* scene_root,
            const std::string& source_scene_path = {},
            const ReadOnlySceneExportOptions& options = {});

    static SceneBundleExportReport ExportSceneBundleFromPath(
            const std::string& scene_path,
            const std::string& output_dir,
            const ReadOnlySceneExportOptions& export_options = {},
            const ReadOnlySceneBundleWriteOptions& write_options = {});

    static SceneBundleExportReport ExportSceneBundleFromNode(
            const Node* scene_root,
            const std::string& source_scene_path,
            const std::string& output_dir,
            const ReadOnlySceneExportOptions& export_options = {},
            const ReadOnlySceneBundleWriteOptions& write_options = {});

    static SceneBundleVerifyReport VerifySceneBundle(
            const std::string& bundle_dir,
            const SceneBundleVerifyOptions& options = {});

    // Verifies an on-disk bundle directory and captures its canonical descriptor JSON & metadata
    // in memory (used by both DiffSceneBundles and Editor pre-/post-overwrite diffing).
    static bool CaptureVerifiedBundleSnapshot(
            const std::string& bundle_dir,
            const SceneBundleVerifyOptions& verify_options,
            SceneBundleDescriptorSnapshot* out_snapshot,
            SceneBundleVerifyReport* out_verify_report = nullptr);

    // Core descriptor-to-descriptor semantic & physical diff engine shared by CLI DiffSceneBundles
    // and Editor in-memory pre-overwrite preview / post-overwrite audit.
    static SceneBundleDiffReport DiffSceneDescriptorSnapshots(
            const SceneBundleDescriptorSnapshot& before_snapshot,
            const SceneBundleDescriptorSnapshot& after_snapshot,
            const SceneBundleDiffOptions& options = {});

    // Summarizes high-impact physical & identity changes from a diff report into 6 audit buckets.
    static SceneBundleDiffHighlights SummarizeDiffHighlights(const SceneBundleDiffReport& report);

    static SceneBundleDiffReport DiffSceneBundles(
            const std::string& before_bundle_dir,
            const std::string& after_bundle_dir,
            const SceneBundleDiffOptions& options = {});

    static SceneCatalogBatchReport RunSceneCatalogBatch(
            const std::string& catalog_path,
            const SceneCatalogBatchOptions& options = {});

    static Json ToJson(const SceneWorkflowInfoReport& report);
    static Json ToJson(const SceneValidationReport& report);
    static Json ToJson(const SceneBundleExportReport& report);
    static Json ToJson(const SceneBundleVerifyReport& report);
    static Json ToJson(const SceneBundleDiffReport& report);
    static Json ToJson(const SceneCatalogBatchReport& report);
};

} // namespace gobot
