/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/imgui/scene_bundle_panel.hpp"

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <utility>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/node3d_editor.hpp"
#include "gobot/scene/node_3d.hpp"
#include "imgui.h"
#include "imgui_stdlib.h"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

namespace gobot {
namespace {

std::string ShortHash(const std::string& sha) {
    if (sha.size() <= 12) {
        return sha;
    }
    return sha.substr(0, 12);
}

const char* JobKindLabel(SceneBundleAsyncJobKind kind) {
    switch (kind) {
        case SceneBundleAsyncJobKind::None: return "Idle";
        case SceneBundleAsyncJobKind::VerifyBundle: return "Verifying Scene Bundle";
        case SceneBundleAsyncJobKind::DiffBundles: return "Diffing Scene Bundles";
        case SceneBundleAsyncJobKind::PreviewOverwriteDiff: return "Previewing Pre-Overwrite Diff";
        case SceneBundleAsyncJobKind::ExportBundle: return "Exporting Scene Bundle";
    }
    return "Working";
}

std::string JoinCategories(const std::vector<std::string>& cats) {
    std::string out;
    for (std::size_t i = 0; i < cats.size(); ++i) {
        if (i > 0) out += ", ";
        out += cats[i];
    }
    return out;
}

std::string FormatCompactScenePath(const std::string& path) {
    constexpr std::size_t kMaxLen = 48;
    if (path.size() <= kMaxLen) {
        return path;
    }
    const std::size_t last_slash = path.find_last_of('/');
    if (last_slash == std::string::npos || last_slash + 1 >= path.size()) {
        return path;
    }
    const std::string leaf = path.substr(last_slash + 1);
    const std::size_t prev_slash = last_slash > 0 ? path.find_last_of('/', last_slash - 1) : std::string::npos;
    if (prev_slash != std::string::npos && prev_slash < last_slash) {
        const std::string parent = path.substr(prev_slash + 1, last_slash - prev_slash - 1);
        return leaf + "  (.../" + parent + "/" + leaf + ")";
    }
    return leaf + "  (" + path + ")";
}

float EffectivePanelUIScale(const Editor* editor) {
    if (editor != nullptr) {
        return editor->GetEffectiveUIScale();
    }
    return std::clamp(ImGui::GetFontSize() / 18.0f, 0.75f, 4.0f);
}

float CalcButtonWidth(const char* label) {
    return ImGui::CalcTextSize(label, nullptr, true).x + ImGui::GetStyle().FramePadding.x * 2.0f;
}

float CalcCheckboxWidth(const char* label) {
    return ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x +
           ImGui::CalcTextSize(label, nullptr, true).x;
}

float CalcInputWithLabelWidth(float input_w, const char* label) {
    const float label_w = ImGui::CalcTextSize(label, nullptr, true).x;
    return input_w + (label_w > 0.0f ? (ImGui::GetStyle().ItemInnerSpacing.x + label_w) : 0.0f);
}

const char* PrecisionBannerText(bool is_f64) {
    return is_f64
                   ? (ICON_MDI_SHIELD_CHECK " Precision: f64 (Production Ready)")
                   : (ICON_MDI_SHIELD_OFF " Precision: f32 (Preview Only — Production export requires f64)");
}

float CalcPrecisionBannerWidth(bool is_f64) {
    return ImGui::CalcTextSize(PrecisionBannerText(is_f64)).x;
}

bool SameLineIfFits(float row_start_screen_x, float row_right_screen_x, float next_item_w) {
    const float spacing_x = ImGui::GetStyle().ItemSpacing.x;
    const float cur_right = ImGui::GetItemRectMax().x;
    if (cur_right > row_start_screen_x && cur_right + spacing_x + next_item_w <= row_right_screen_x) {
        ImGui::SameLine();
        return false;
    }
    return true;
}

std::string TruncateLabelToWidth(const std::string& text, float max_w) {
    if (max_w <= 12.0f || text.empty()) {
        return {};
    }
    if (ImGui::CalcTextSize(text.c_str()).x <= max_w) {
        return text;
    }
    const std::string ell = "...";
    const float ell_w = ImGui::CalcTextSize(ell.c_str()).x;
    if (max_w <= ell_w) {
        return ell;
    }
    std::size_t len = text.size();
    while (len > 1 && ImGui::CalcTextSize(text.c_str(), text.c_str() + len).x + ell_w > max_w) {
        --len;
    }
    return text.substr(0, len) + ell;
}

} // namespace

SceneBundlePanel::SceneBundlePanel()
    : async_worker_(std::make_unique<SceneBundleAsyncWorker>()) {
    SetName("SceneBundlePanel");
    SetImGuiWindow(ICON_MDI_PACKAGE_VARIANT " Scene Bundle", "scene_bundle");
    SetImGuiWindowSize(Vector2f(820, 420), ImGuiCond_FirstUseEver);
}

SceneBundlePanel::~SceneBundlePanel() {
    if (async_worker_) {
        async_worker_->InvalidatePendingResults();
        async_worker_.reset();
    }
}

void SceneBundlePanel::NotificationCallBack(NotificationType notification) {
    if (notification == NotificationType::PreDelete) {
        if (async_worker_) {
            async_worker_->InvalidatePendingResults();
        }
    }
}

void SceneBundlePanel::OpenAndFocusTab(Tab tab, bool trigger_default_action) {
    SetOpen(true);
    pending_select_tab_ = tab;
    active_tab_ = tab;
    if (Editor* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
        editor->FocusSceneBundlePanel();
    } else {
        RequestFocus();
    }
    if (trigger_default_action) {
        if (tab == Tab::Validate) {
            TriggerValidate(SceneBundleValidationSource::LiveScene);
        } else if (tab == Tab::Audit && !verify_bundle_dir_.empty()) {
            TriggerVerifyBundleAsync();
        }
    }
}

void SceneBundlePanel::SelectTab(Tab tab) {
    active_tab_ = tab;
    pending_select_tab_ = tab;
}

void SceneBundlePanel::InvalidatePreOverwritePreviewAndCrossSourceConfirmation() {
    has_pre_overwrite_preview_ = false;
    last_pre_overwrite_preview_ = {};
    preview_scene_change_version_ = 0;
    preview_source_scene_path_.clear();
    confirm_cross_source_overwrite_ = false;
    detected_cross_source_existing_scene_.clear();
    detected_cross_source_current_scene_.clear();
}

void SceneBundlePanel::SyncSceneVersionInvalidation() {
    if (!has_pre_overwrite_preview_ && !confirm_cross_source_overwrite_) {
        return;
    }
    Editor* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr) {
        return;
    }
    if (editor->GetSceneChangeVersion() != preview_scene_change_version_ ||
        editor->GetCurrentScenePath() != preview_source_scene_path_) {
        InvalidatePreOverwritePreviewAndCrossSourceConfirmation();
    }
}

bool SceneBundlePanel::HasValidPreOverwritePreviewSnapshot() const {
    if (!has_pre_overwrite_preview_ || !last_pre_overwrite_preview_.ok ||
        !last_pre_overwrite_preview_.target_is_verified_bundle ||
        !last_pre_overwrite_preview_.target_preflight_snapshot.has_value() ||
        last_pre_overwrite_preview_.target_bundle_dir != output_bundle_dir_) {
        return false;
    }
    if (Editor* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
        if (editor->GetSceneChangeVersion() != preview_scene_change_version_ ||
            editor->GetCurrentScenePath() != preview_source_scene_path_) {
            return false;
        }
    }
    return true;
}

void SceneBundlePanel::SetOverwriteExisting(bool enable) noexcept {
    overwrite_existing_ = enable;
    if (!overwrite_existing_) {
        confirm_cross_source_overwrite_ = false;
    }
}

void SceneBundlePanel::SetConfirmCrossSourceOverwrite(bool enable) {
    if (!enable) {
        confirm_cross_source_overwrite_ = false;
        return;
    }
    SyncSceneVersionInvalidation();
    // Cross-source overwrite confirmation MUST be bound to a fresh, verified Preview snapshot.
    confirm_cross_source_overwrite_ = HasValidPreOverwritePreviewSnapshot();
}

bool SceneBundlePanel::IsConfirmCrossSourceOverwriteChecked() const {
    return confirm_cross_source_overwrite_ && HasValidPreOverwritePreviewSnapshot();
}

void SceneBundlePanel::SetOutputBundleDir(std::string dir) {
    if (output_bundle_dir_ != dir) {
        output_bundle_dir_ = std::move(dir);
        InvalidatePreOverwritePreviewAndCrossSourceConfirmation();
    }
}

void SceneBundlePanel::SetVerifyBundleDir(std::string dir) {
    verify_bundle_dir_ = std::move(dir);
    pending_reverify_after_save_ = false;
}

void SceneBundlePanel::SetDiffBaselineDir(std::string dir) {
    diff_baseline_dir_ = std::move(dir);
}

void SceneBundlePanel::SetDiffTargetDir(std::string dir) {
    diff_target_dir_ = std::move(dir);
}

ReadOnlySceneExportOptions SceneBundlePanel::BuildExportOptions(bool for_validation) const {
    ReadOnlySceneExportOptions opts;
    opts.include_compiled_mujoco_artifact =
            include_compiled_mujoco_artifact_ && ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();
    opts.require_authored_stable_ids = require_authored_stable_ids_;
    opts.fail_on_compile_warnings = fail_on_compile_warnings_;
    opts.check_initial_self_contacts = check_initial_self_contacts_;
    opts.initial_self_contact_penetration_threshold_m =
            std::max(0.0, initial_self_contact_threshold_mm_) * 0.001;
    opts.fail_on_initial_self_contact = fail_on_initial_self_contact_;
    opts.fail_on_unresolved_overrides = true;
    opts.stage_external_mesh_assets = true;
    if (ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        opts.require_double_precision = true;
    } else {
        // In f32 builds, Validate allows inspecting structural/physics diagnostics (clearly labeled
        // as f32 preview), whereas Export remains fail-closed unless the user explicitly opts in.
        opts.require_double_precision = for_validation ? false : !allow_f32_preview_export_;
    }
    return opts;
}

bool SceneBundlePanel::TriggerValidate(SceneBundleValidationSource source) {
    Editor* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr) {
        return false;
    }
    EditorSceneValidationOptions opts;
    opts.source = (source == SceneBundleValidationSource::SavedScene)
                          ? SceneBundleValidationSource::SavedScene
                          : SceneBundleValidationSource::LiveScene;
    opts.export_options = BuildExportOptions(/*for_validation=*/true);
    last_validation_ = editor->ValidateEditedScene(opts);
    has_validation_result_ = true;
    last_status_is_error_ = !last_validation_.report.ok;
    last_status_is_warning_ = last_validation_.report.ok && last_validation_.report.warning_count > 0;
    if (last_validation_.report.ok) {
        last_status_banner_ = std::string("Validation PASSED (source: ") +
                              ToString(last_validation_.source) + ", precision: " +
                              last_validation_.report.build_real_precision +
                              (last_validation_.report.warning_count > 0
                                       ? (", warnings: " + std::to_string(last_validation_.report.warning_count))
                                       : std::string()) +
                              ").";
    } else {
        last_status_banner_ = last_validation_.report.error.empty()
                                      ? "Scene validation failed."
                                      : last_validation_.report.error;
    }
    return last_validation_.report.ok;
}

void SceneBundlePanel::ApplyCompletedExportResult(EditorSceneBundleExportResult result) {
    Editor* editor = Editor::GetInstanceOrNull();
    last_export_ = std::move(result);
    has_export_result_ = true;

    if (last_export_.blocked_by_cross_source_scene_overwrite) {
        confirm_cross_source_overwrite_ = false;
        detected_cross_source_existing_scene_ = last_export_.existing_bundle_source_scene_path;
        detected_cross_source_current_scene_ = last_export_.target_source_scene_path;
        last_status_is_error_ = true;
        last_status_is_warning_ = false;
        last_status_banner_ = last_export_.error;
        return;
    }

    if (last_export_.blocked_by_target_changed_since_preflight ||
        last_export_.error_code == "target_changed_since_preflight") {
        // Target directory changed after preflight/preview: invalidate cached preview and disarm any
        // prior cross-source confirmation so the user must re-preview and re-confirm the new target.
        InvalidatePreOverwritePreviewAndCrossSourceConfirmation();
        last_status_is_error_ = true;
        last_status_is_warning_ = false;
        last_status_banner_ = last_export_.error.empty()
                                      ? "Target bundle directory changed since preflight; refresh preview and retry."
                                      : last_export_.error;
        return;
    }

    if (!last_export_.bundle_written) {
        if (last_export_.cancelled) {
            last_status_is_error_ = false;
            last_status_is_warning_ = true;
            last_status_banner_ = "Scene Bundle export cancelled before publication (target directory untouched).";
        } else {
            last_status_is_error_ = true;
            last_status_is_warning_ = false;
            last_status_banner_ = last_export_.error.empty() ? "Scene Bundle export failed." : last_export_.error;
        }
        return;
    }

    // Bundle was atomically written on disk. Synchronize main-thread caches & reflect exact P2-1 status!
    if (editor != nullptr) {
        editor->FinalizeBundleExportMainThread(last_export_);
        if (editor->HasCurrentScenePath() && !last_export_.export_report.output_dir.empty()) {
            last_export_dir_by_scene_[editor->GetCurrentScenePath()] = last_export_.export_report.output_dir;
        }
    }
    verify_bundle_dir_ = last_export_.export_report.output_dir;
    diff_target_dir_ = last_export_.export_report.output_dir;
    pending_reverify_after_save_ = false;
    InvalidatePreOverwritePreviewAndCrossSourceConfirmation();

    if (last_export_.has_verify_report) {
        last_verify_report_ = last_export_.verify_report;
        has_verify_report_ = true;
    }
    if (last_export_.has_overwrite_diff) {
        last_diff_report_ = last_export_.overwrite_diff;
        last_diff_highlights_ = last_export_.overwrite_highlights;
        last_diff_heading_ = "Post-Overwrite Diff (Prev -> New)";
        has_diff_report_ = true;
    }

    if (last_export_.outcome == EditorSceneBundleExportOutcome::SucceededVerified && last_export_.ok) {
        last_status_is_error_ = false;
        last_status_is_warning_ = false;
        last_status_banner_ = "Exported and verified Scene Bundle (FRESH) to '" +
                              last_export_.export_report.output_dir + "' (SHA-256: " +
                              ShortHash(last_export_.export_report.descriptor_sha256) + "...).";
    } else if (last_export_.outcome == EditorSceneBundleExportOutcome::ExportedButStale) {
        last_status_is_error_ = false;
        last_status_is_warning_ = true;
        last_status_banner_ = "STALE: Bundle written to '" + last_export_.export_report.output_dir +
                              "' (files preserved on disk), but source assets changed — NOT ready for production.";
    } else {
        last_status_is_error_ = true;
        last_status_is_warning_ = false;
        const std::string code = last_export_.has_verify_report ? last_export_.verify_report.error_code
                                                                : last_export_.error_code;
        last_status_banner_ = "VERIFY FAILED [" + code + "]: Bundle written to '" +
                              last_export_.export_report.output_dir +
                              "' (files preserved on disk) — NOT ready for production.";
    }
    SelectTab(Tab::Audit);
}

std::uint64_t SceneBundlePanel::TriggerExportAsync(bool save_dirty_dependencies_first) {
    Editor* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr || !async_worker_) {
        return 0;
    }
    const SceneBundleAsyncStatus current_status = async_worker_->GetStatus();
    if (current_status.running && current_status.kind == SceneBundleAsyncJobKind::ExportBundle) {
        last_status_is_error_ = false;
        last_status_is_warning_ = true;
        last_status_banner_ = "A Scene Bundle export is already in progress.";
        return 0;
    }

    SyncSceneVersionInvalidation();
    const bool has_valid_preview = HasValidPreOverwritePreviewSnapshot();
    if (confirm_cross_source_overwrite_ && !has_valid_preview) {
        confirm_cross_source_overwrite_ = false;
    }

    EditorSceneBundleExportOptions opts;
    opts.output_dir = output_bundle_dir_;
    opts.export_options = BuildExportOptions(/*for_validation=*/false);
    opts.write_options.overwrite_existing = overwrite_existing_;
    if (has_valid_preview) {
        opts.write_options.expected_target_snapshot = last_pre_overwrite_preview_.target_preflight_snapshot;
    }
    opts.save_dirty_dependencies_before_export = save_dirty_dependencies_first;
    opts.allow_cross_source_scene_overwrite = confirm_cross_source_overwrite_ && has_valid_preview;
    opts.verify_after_export = true;
    opts.diff_previous_bundle_on_overwrite = true;

    SceneBundleExportDiskJob disk_job;
    EditorSceneBundleExportResult early_failure;
    if (!editor->PrepareSceneBundleDiskExportJob(opts, &disk_job, &early_failure)) {
        ApplyCompletedExportResult(std::move(early_failure));
        return 0;
    }

    last_status_is_error_ = false;
    last_status_is_warning_ = false;
    last_status_banner_ = "Exporting Scene Bundle to '" + output_bundle_dir_ + "' in background...";
    return async_worker_->SubmitExportBundle(std::move(disk_job));
}

bool SceneBundlePanel::TriggerExport(bool save_dirty_dependencies_first) {
    const std::uint64_t job_id = TriggerExportAsync(save_dirty_dependencies_first);
    if (job_id == 0) {
        return false;
    }
    if (!WaitForAsyncIdleForTesting(std::chrono::milliseconds(60000))) {
        last_status_is_error_ = true;
        last_status_is_warning_ = false;
        last_status_banner_ = "Timed out waiting for background Scene Bundle export.";
        return false;
    }
    return has_export_result_ && last_export_.ok;
}

std::uint64_t SceneBundlePanel::TriggerPreviewOverwriteDiffAsync() {
    Editor* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr || !async_worker_) {
        return 0;
    }
    const SceneBundleAsyncStatus current_status = async_worker_->GetStatus();
    if (current_status.running && current_status.kind == SceneBundleAsyncJobKind::ExportBundle) {
        last_status_is_error_ = false;
        last_status_is_warning_ = true;
        last_status_banner_ = "Wait for active Scene Bundle export to finish (or cancel it) before previewing.";
        return 0;
    }
    if (output_bundle_dir_.empty()) {
        has_pre_overwrite_preview_ = true;
        last_pre_overwrite_preview_ = {};
        last_pre_overwrite_preview_.error_code = "invalid_argument";
        last_pre_overwrite_preview_.error = "Specify an Output Bundle Directory first.";
        return 0;
    }

    // Extract candidate snapshot strictly on the Editor main thread (safe for SceneTree).
    const ReadOnlySceneExportOptions export_opts = BuildExportOptions(/*for_validation=*/true);
    SceneBundleDescriptorSnapshot candidate;
    SceneBundleValidationSource actual_source = SceneBundleValidationSource::None;
    std::string extract_err;
    if (!editor->ExtractCandidateDescriptorSnapshot(
                SceneBundleValidationSource::None, export_opts, &candidate, &actual_source, &extract_err)) {
        has_pre_overwrite_preview_ = true;
        last_pre_overwrite_preview_ = {};
        last_pre_overwrite_preview_.target_bundle_dir = output_bundle_dir_;
        last_pre_overwrite_preview_.error_code = "validation_error";
        last_pre_overwrite_preview_.error = "Cannot build candidate snapshot for preview: " + extract_err;
        return 0;
    }

    // Starting a new preview always requires explicit re-confirmation after inspecting the fresh diff.
    confirm_cross_source_overwrite_ = false;
    pending_preview_scene_change_version_ = editor->GetSceneChangeVersion();
    pending_preview_source_scene_path_ = editor->GetCurrentScenePath();

    const bool require_f64 = ReadOnlySceneExtractor::IsDoublePrecisionBuild() && !inspect_f32_preview_bundles_;
    SceneBundleVerifyOptions verify_opts;
    verify_opts.require_double_precision = require_f64;
    verify_opts.verify_sha256 = true;

    SceneBundleDiffOptions diff_opts;
    diff_opts.require_double_precision = require_f64;

    return async_worker_->SubmitPreviewOverwriteDiff(
            output_bundle_dir_, std::move(candidate), actual_source, std::move(verify_opts), std::move(diff_opts));
}

std::uint64_t SceneBundlePanel::TriggerVerifyBundleAsync() {
    if (!async_worker_ || verify_bundle_dir_.empty()) {
        return 0;
    }
    const SceneBundleAsyncStatus current_status = async_worker_->GetStatus();
    if (current_status.running && current_status.kind == SceneBundleAsyncJobKind::ExportBundle) {
        last_status_is_error_ = false;
        last_status_is_warning_ = true;
        last_status_banner_ = "Wait for active Scene Bundle export to finish (or cancel it) before verifying.";
        return 0;
    }
    SceneBundleVerifyOptions opts;
    opts.require_double_precision = !inspect_f32_preview_bundles_;
    opts.verify_sha256 = true;
    if (ProjectSettings::HasInstance()) {
        const std::string proj = ProjectSettings::GetInstance()->GetProjectPath();
        if (!proj.empty()) {
            opts.against_project_dir = proj;
        }
    }
    pending_reverify_after_save_ = false;
    return async_worker_->SubmitVerifyBundle(verify_bundle_dir_, std::move(opts));
}

std::uint64_t SceneBundlePanel::TriggerDiffBundlesAsync() {
    if (!async_worker_ || diff_baseline_dir_.empty() || diff_target_dir_.empty()) {
        return 0;
    }
    const SceneBundleAsyncStatus current_status = async_worker_->GetStatus();
    if (current_status.running && current_status.kind == SceneBundleAsyncJobKind::ExportBundle) {
        last_status_is_error_ = false;
        last_status_is_warning_ = true;
        last_status_banner_ = "Wait for active Scene Bundle export to finish (or cancel it) before diffing.";
        return 0;
    }
    SceneBundleDiffOptions opts;
    opts.require_double_precision = !inspect_f32_preview_bundles_;
    return async_worker_->SubmitDiffBundles(diff_baseline_dir_, diff_target_dir_, std::move(opts));
}

void SceneBundlePanel::CancelBackgroundJob() {
    if (async_worker_) {
        async_worker_->CancelActiveJob();
    }
}

bool SceneBundlePanel::PollAsyncResults() {
    if (!async_worker_) {
        return false;
    }
    auto completed = async_worker_->PollCompletedResult();
    if (!completed.has_value()) {
        return false;
    }
    if (completed->cancelled) {
        if (completed->kind == SceneBundleAsyncJobKind::ExportBundle) {
            ApplyCompletedExportResult(std::move(completed->export_result));
            return true;
        }
        last_status_is_error_ = false;
        last_status_is_warning_ = true;
        last_status_banner_ = "Background Scene Bundle operation cancelled.";
        return true;
    }
    if (completed->kind == SceneBundleAsyncJobKind::ExportBundle) {
        ApplyCompletedExportResult(std::move(completed->export_result));
    } else if (completed->kind == SceneBundleAsyncJobKind::VerifyBundle) {
        last_verify_report_ = std::move(completed->verify_report);
        has_verify_report_ = true;
        last_status_is_error_ = !last_verify_report_.ok && !last_verify_report_.stale;
        last_status_is_warning_ = last_verify_report_.stale;
        if (last_verify_report_.ok) {
            last_status_banner_ = "Bundle verified FRESH (" +
                                  std::to_string(last_verify_report_.checked_file_count) + " bundle files, " +
                                  std::to_string(last_verify_report_.checked_scene_count) + " scenes, " +
                                  std::to_string(last_verify_report_.checked_resource_count) + " resources).";
        } else {
            last_status_banner_ = last_verify_report_.error;
        }
    } else if (completed->kind == SceneBundleAsyncJobKind::DiffBundles) {
        last_diff_report_ = std::move(completed->diff_report);
        last_diff_highlights_ = std::move(completed->diff_highlights);
        last_diff_heading_ = "Manual Bundle Diff";
        has_diff_report_ = true;
        last_status_is_error_ = !last_diff_report_.ok;
        last_status_is_warning_ = false;
        last_status_banner_ = last_diff_report_.ok
                                      ? ("Diff complete: " + std::to_string(last_diff_report_.breaking_change_count) +
                                         " breaking change(s).")
                                      : last_diff_report_.error;
    } else if (completed->kind == SceneBundleAsyncJobKind::PreviewOverwriteDiff) {
        confirm_cross_source_overwrite_ = false;
        Editor* editor = Editor::GetInstanceOrNull();
        const bool scene_mutated_during_preview =
                (editor != nullptr) &&
                (editor->GetSceneChangeVersion() != pending_preview_scene_change_version_ ||
                 editor->GetCurrentScenePath() != pending_preview_source_scene_path_);
        if (scene_mutated_during_preview ||
            completed->preview_diff_result.target_bundle_dir != output_bundle_dir_) {
            InvalidatePreOverwritePreviewAndCrossSourceConfirmation();
            last_status_is_error_ = false;
            last_status_is_warning_ = true;
            last_status_banner_ =
                    "Pre-overwrite preview invalidated because the scene or target path changed; run Preview again.";
            return true;
        }

        last_pre_overwrite_preview_ = std::move(completed->preview_diff_result);
        has_pre_overwrite_preview_ = true;
        preview_scene_change_version_ = pending_preview_scene_change_version_;
        preview_source_scene_path_ = pending_preview_source_scene_path_;
        last_status_is_error_ = !last_pre_overwrite_preview_.ok;
        last_status_is_warning_ = last_pre_overwrite_preview_.ok &&
                                  last_pre_overwrite_preview_.cross_source_scene_overwrite;
        if (last_pre_overwrite_preview_.ok) {
            if (last_pre_overwrite_preview_.cross_source_scene_overwrite) {
                detected_cross_source_existing_scene_ = last_pre_overwrite_preview_.existing_source_scene_path;
                detected_cross_source_current_scene_ = last_pre_overwrite_preview_.candidate_source_scene_path;
            } else {
                detected_cross_source_existing_scene_.clear();
                detected_cross_source_current_scene_.clear();
            }
            last_diff_report_ = last_pre_overwrite_preview_.diff_report;
            last_diff_highlights_ = last_pre_overwrite_preview_.highlights;
            last_diff_heading_ = std::string("Pre-Overwrite Preview (Existing Bundle -> ") +
                                 ToString(last_pre_overwrite_preview_.candidate_source) + ")";
            has_diff_report_ = true;
            if (last_pre_overwrite_preview_.cross_source_scene_overwrite) {
                last_status_banner_ =
                        "WARNING: Target bundle comes from different source scene '" +
                        last_pre_overwrite_preview_.existing_source_scene_path + "' (current: '" +
                        last_pre_overwrite_preview_.candidate_source_scene_path + "').";
            } else {
                last_status_banner_ = "Pre-overwrite diff preview ready: " +
                                      std::to_string(last_pre_overwrite_preview_.diff_report.breaking_change_count) +
                                      " breaking change(s).";
            }
        } else {
            detected_cross_source_existing_scene_.clear();
            detected_cross_source_current_scene_.clear();
            last_status_banner_ = last_pre_overwrite_preview_.error;
        }
    }
    return true;
}

void SceneBundlePanel::NotifySceneSavedOrChanged() {
    InvalidatePreOverwritePreviewAndCrossSourceConfirmation();
    if (!verify_bundle_dir_.empty()) {
        pending_reverify_after_save_ = true;
    }
}

void SceneBundlePanel::NotifySceneSwitched(const std::string& new_scene_path) {
    if (async_worker_) {
        async_worker_->InvalidatePendingResults();
    }
    // P1 guard: Always clear previous scene's paths, overwrite arming, cross-source confirmation,
    // and cached Validate/Export/Verify/Diff/Preview state before restoring the new scene's history.
    output_bundle_dir_.clear();
    verify_bundle_dir_.clear();
    diff_baseline_dir_.clear();
    diff_target_dir_.clear();
    overwrite_existing_ = false;
    InvalidatePreOverwritePreviewAndCrossSourceConfirmation();

    has_validation_result_ = false;
    last_validation_ = {};
    has_export_result_ = false;
    last_export_ = {};
    has_pre_overwrite_preview_ = false;
    last_pre_overwrite_preview_ = {};
    has_verify_report_ = false;
    last_verify_report_ = {};
    has_diff_report_ = false;
    last_diff_report_ = {};
    last_diff_highlights_ = {};
    last_diff_heading_.clear();
    pending_reverify_after_save_ = false;
    last_status_banner_.clear();
    last_status_is_error_ = false;
    last_status_is_warning_ = false;

    if (!new_scene_path.empty()) {
        if (const auto it = last_export_dir_by_scene_.find(new_scene_path); it != last_export_dir_by_scene_.end()) {
            output_bundle_dir_ = it->second;
            verify_bundle_dir_ = it->second;
        }
    }
}

SceneBundleAsyncStatus SceneBundlePanel::GetAsyncStatus() const {
    return async_worker_ ? async_worker_->GetStatus() : SceneBundleAsyncStatus{};
}

bool SceneBundlePanel::WaitForAsyncIdleForTesting(std::chrono::milliseconds timeout) {
    if (!async_worker_) {
        return true;
    }
    const bool idle = async_worker_->WaitForIdleForTesting(timeout);
    PollAsyncResults();
    return idle;
}

void SceneBundlePanel::JumpToScenePath(const std::string& scene_path, bool focus_camera) {
    Editor* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr) {
        return;
    }
    Node* target = Editor::ResolveNodeByScenePath(editor->GetEditedSceneRoot(), scene_path);
    if (target == nullptr) {
        return;
    }
    editor->SetSelected(target);
    if (focus_camera) {
        if (auto* node3d = Object::PointerCastTo<Node3D>(target);
            node3d != nullptr && editor->GetNode3dEditor() != nullptr) {
            editor->GetNode3dEditor()->FocusNode(node3d);
        }
    }
}

void SceneBundlePanel::DrawPrecisionBanner(bool compact) {
    const bool is_f64 = ReadOnlySceneExtractor::IsDoublePrecisionBuild();
    ImGui::PushTextWrapPos(0.0f);
    if (is_f64) {
        ImGui::TextColored(ImVec4(0.32f, 0.85f, 0.42f, 1.0f), "%s", PrecisionBannerText(true));
    } else {
        ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.22f, 1.0f), "%s", PrecisionBannerText(false));
        if (!compact) {
            ImGui::TextWrapped(
                    "This Editor binary was built with RealType=f32. Production Scene Bundles must be exported "
                    "with an f64 build (GOB_REAL_T_IS_DOUBLE=ON). Preview f32 exports are marked "
                    "allow_f32_preview=true and rejected by strict f64 consumers.");
        }
    }
    ImGui::PopTextWrapPos();
}

void SceneBundlePanel::DrawAsyncProgressBar() {
    const SceneBundleAsyncStatus status = GetAsyncStatus();
    if (!status.running) {
        return;
    }
    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.45f, 0.78f, 1.0f, 1.0f), "%s [%s]",
                       JobKindLabel(status.kind), status.progress.stage.c_str());
    ImGui::SameLine();
    if (status.publish_in_progress) {
        ImGui::BeginDisabled();
        ImGui::SmallButton("Publishing...##SceneBundleAsyncPublishLock");
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Atomic bundle publication is in progress and cannot be interrupted.");
        }
    } else if (ImGui::SmallButton("Cancel##SceneBundleAsyncCancel")) {
        CancelBackgroundJob();
    }
    if (status.progress.total > 0) {
        const float frac = std::clamp(
                static_cast<float>(status.progress.completed) / static_cast<float>(status.progress.total),
                0.0f, 1.0f);
        std::string overlay = std::to_string(status.progress.completed) + " / " +
                              std::to_string(status.progress.total);
        ImGui::ProgressBar(frac, ImVec2(-1.0f, 0.0f), overlay.c_str());
    } else {
        std::string overlay = status.progress.completed > 0
                                      ? ("Hashed " + std::to_string(status.progress.completed) + " item(s)...")
                                      : "Working...";
        ImGui::ProgressBar(-1.0f * static_cast<float>(ImGui::GetTime()), ImVec2(-1.0f, 0.0f), overlay.c_str());
    }
    if (!status.progress.current_path.empty()) {
        ImGui::TextDisabled("Current: %s", status.progress.current_path.c_str());
    }
}

void SceneBundlePanel::DrawDiffHighlightsSection(const SceneBundleDiffHighlights& h, const char* id_prefix) {
    ImGui::PushID(id_prefix);
    if (!h.HasAny()) {
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.50f, 1.0f),
                           "High-Impact Physical/Identity Highlights: None detected.");
        ImGui::PopID();
        return;
    }

    auto draw_bucket = [](const char* title, const std::vector<std::string>& items, ImVec4 color) {
        if (items.empty()) {
            return;
        }
        ImGui::PushStyleColor(ImGuiCol_Text, color);
        const std::string header = std::string(title) + " (" + std::to_string(items.size()) + ")";
        const bool open = ImGui::TreeNodeEx(title, ImGuiTreeNodeFlags_DefaultOpen, "%s", header.c_str());
        ImGui::PopStyleColor();
        if (open) {
            for (const std::string& line : items) {
                ImGui::BulletText("%s", line.c_str());
            }
            ImGui::TreePop();
        }
    };

    draw_bucket("Robot Instance Replacements", h.robot_instance_replacements, ImVec4(0.98f, 0.45f, 0.35f, 1.0f));
    draw_bucket("Stable ID Changes", h.stable_id_changes, ImVec4(0.98f, 0.62f, 0.25f, 1.0f));
    draw_bucket("Joint & Actuator Parameter Changes", h.joint_and_actuator_changes, ImVec4(0.96f, 0.78f, 0.30f, 1.0f));
    draw_bucket("Collision Geometry Changes", h.collision_geometry_changes, ImVec4(0.96f, 0.78f, 0.30f, 1.0f));
    draw_bucket("Attachment Pad Overload & Compliance Changes", h.attachment_pad_overload_changes,
                ImVec4(0.98f, 0.45f, 0.35f, 1.0f));
    draw_bucket("Physics Timestep & Solver Changes", h.physics_timestep_and_solver_changes,
                ImVec4(0.98f, 0.55f, 0.30f, 1.0f));
    ImGui::PopID();
}

void SceneBundlePanel::DrawDiffReportDetails(const SceneBundleDiffReport& diff,
                                             const SceneBundleDiffHighlights& highlights,
                                             const char* id_prefix) {
    ImGui::PushID(id_prefix);
    if (!diff.ok) {
        ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                           "Diff Failed [%s]: %s", diff.error_code.c_str(), diff.error.c_str());
        ImGui::PopID();
        return;
    }

    if (diff.source_scene_changed) {
        ImGui::TextColored(ImVec4(0.98f, 0.42f, 0.28f, 1.0f),
                           "SOURCE SCENE CHANGED: %s -> %s",
                           diff.before_source_scene_path.empty() ? "[unsaved]" : diff.before_source_scene_path.c_str(),
                           diff.after_source_scene_path.empty() ? "[unsaved]" : diff.after_source_scene_path.c_str());
    }

    const ImVec4 break_col = diff.has_breaking_changes ? ImVec4(0.98f, 0.36f, 0.36f, 1.0f)
                                                       : ImVec4(0.35f, 0.85f, 0.45f, 1.0f);
    ImGui::TextColored(break_col, "Brk:%llu", static_cast<unsigned long long>(diff.breaking_change_count));
    ImGui::SameLine();
    ImGui::Text("| Phys:%llu | Mov:%llu | Ren:%llu | Rep:%llu | Meta:%llu | +%llu/-%llu",
                static_cast<unsigned long long>(diff.physics_changed_count),
                static_cast<unsigned long long>(diff.moved_count),
                static_cast<unsigned long long>(diff.renamed_count),
                static_cast<unsigned long long>(diff.instance_replaced_count),
                static_cast<unsigned long long>(diff.metadata_changed_count),
                static_cast<unsigned long long>(diff.added_count),
                static_cast<unsigned long long>(diff.removed_count));

    DrawDiffHighlightsSection(highlights, "Highlights");

    if (!diff.provenance_changes.empty() && ImGui::TreeNode("Provenance Dependency Changes")) {
        for (const auto& dep : diff.provenance_changes) {
            ImGui::BulletText("[%s] %s (%s): %s -> %s",
                              dep.kind.c_str(), dep.path.c_str(), dep.reason.c_str(),
                              ShortHash(dep.expected_sha256).c_str(), ShortHash(dep.actual_sha256).c_str());
        }
        ImGui::TreePop();
    }

    if (!diff.entity_diffs.empty() && ImGui::TreeNode("Entity Diffs (Click to Select Node)")) {
        const float ui_scale = EffectivePanelUIScale(Editor::GetInstanceOrNull());
        if (ImGui::BeginTable("EntityDiffTable", 5,
                              ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_Resizable |
                                      ImGuiTableFlags_ScrollY | ImGuiTableFlags_NoSavedSettings,
                              ImVec2(0.0f, 180.0f * ui_scale))) {
            ImGui::TableSetupColumn("Kind", ImGuiTableColumnFlags_WidthFixed, 90.0f * ui_scale);
            ImGui::TableSetupColumn("Stable Key");
            ImGui::TableSetupColumn("Categories", ImGuiTableColumnFlags_WidthFixed, 150.0f * ui_scale);
            ImGui::TableSetupColumn("Breaking", ImGuiTableColumnFlags_WidthFixed, 65.0f * ui_scale);
            ImGui::TableSetupColumn("Fields");
            ImGui::TableHeadersRow();
            for (std::size_t i = 0; i < diff.entity_diffs.size(); ++i) {
                const auto& ed = diff.entity_diffs[i];
                ImGui::TableNextRow();
                ImGui::PushID(static_cast<int>(i));
                ImGui::TableSetColumnIndex(0);
                ImGui::TextUnformatted(ed.entity_kind.c_str());
                ImGui::TableSetColumnIndex(1);
                const std::string jump_path = !ed.after_scene_path.empty() ? ed.after_scene_path : ed.before_scene_path;
                if (ImGui::Selectable(ed.stable_key.c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) {
                    if (!jump_path.empty()) {
                        JumpToScenePath(jump_path, false);
                    }
                }
                ImGui::TableSetColumnIndex(2);
                ImGui::TextUnformatted(JoinCategories(ed.categories).c_str());
                ImGui::TableSetColumnIndex(3);
                ImGui::TextColored(ed.breaking ? ImVec4(0.95f, 0.35f, 0.35f, 1.0f)
                                               : ImVec4(0.65f, 0.65f, 0.65f, 1.0f),
                                   "%s", ed.breaking ? "YES" : "no");
                ImGui::TableSetColumnIndex(4);
                std::string fields;
                for (std::size_t fi = 0; fi < ed.field_deltas.size(); ++fi) {
                    if (fi > 0) fields += ", ";
                    fields += ed.field_deltas[fi].field;
                }
                ImGui::TextUnformatted(fields.c_str());
                ImGui::PopID();
            }
            ImGui::EndTable();
        }
        ImGui::TreePop();
    }
    ImGui::PopID();
}

void SceneBundlePanel::DrawValidateTab() {
    Editor* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr) {
        ImGui::TextDisabled("Editor instance unavailable.");
        return;
    }

    // Compact row 1: primary actions + inline quick-fix + precision badge (wraps cleanly on narrow/HiDPI widths).
    const float ui_scale = EffectivePanelUIScale(editor);
    const ImGuiStyle& style = ImGui::GetStyle();
    const float row_start_x = ImGui::GetCursorScreenPos().x;
    const float avail_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float row_right_x = row_start_x + avail_w;
    last_layout_metrics_ = {};
    last_layout_metrics_.avail_width = avail_w;
    auto record_overflow = [&]() {
        const float overflow = ImGui::GetItemRectMax().x - row_right_x;
        if (overflow > last_layout_metrics_.max_control_overflow_x) {
            last_layout_metrics_.max_control_overflow_x = overflow;
        }
    };

    if (ImGui::Button("Validate Live Scene##BtnValidateLive")) {
        TriggerValidate(SceneBundleValidationSource::LiveScene);
    }
    record_overflow();

    const char* validate_saved_label = "Validate Saved Scene (.jscn)##BtnValidateSaved";
    if (SameLineIfFits(row_start_x, row_right_x, CalcButtonWidth(validate_saved_label))) {
        last_layout_metrics_.validate_controls_wrapped = true;
    }
    const bool has_saved_path = editor->HasCurrentScenePath();
    if (!has_saved_path) ImGui::BeginDisabled();
    if (ImGui::Button(validate_saved_label)) {
        TriggerValidate(SceneBundleValidationSource::SavedScene);
    }
    record_overflow();
    if (!has_saved_path) ImGui::EndDisabled();

    if (has_validation_result_ && !last_validation_.report.path_fallback_entity_paths.empty() &&
        !editor->IsPlayActiveOrResetPending()) {
        const std::string full_btn_label =
                "Assign Missing Stable IDs (" +
                std::to_string(last_validation_.report.path_fallback_entity_paths.size()) + ")";
        const float max_btn_w = std::max(110.0f, avail_w - style.FramePadding.x * 2.0f - 8.0f);
        const std::string display_btn = TruncateLabelToWidth(full_btn_label, max_btn_w);
        const std::string btn_id = display_btn + "##BtnAssignMissingIds";
        if (SameLineIfFits(row_start_x, row_right_x, CalcButtonWidth(btn_id.c_str()))) {
            last_layout_metrics_.validate_controls_wrapped = true;
        }
        if (ImGui::Button(btn_id.c_str())) {
            std::size_t assigned = 0;
            std::string err;
            if (editor->AssignMissingStableIds(
                        editor->GetEditedSceneRoot(),
                        &assigned,
                        &err,
                        /*include_attached_collision_shapes=*/true)) {
                TriggerValidate(SceneBundleValidationSource::LiveScene);
            } else {
                last_status_is_error_ = true;
                last_status_banner_ = err;
            }
        }
        record_overflow();
        if (display_btn != full_btn_label && ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s", full_btn_label.c_str());
        }
    }

    const bool is_f64 = ReadOnlySceneExtractor::IsDoublePrecisionBuild();
    if (SameLineIfFits(row_start_x, row_right_x, CalcPrecisionBannerWidth(is_f64))) {
        last_layout_metrics_.validate_controls_wrapped = true;
    }
    DrawPrecisionBanner(/*compact=*/true);
    record_overflow();

    // Compact row 2: validation gates (wrap cleanly using exact font metrics at any DPI scale).
    const bool mujoco_available = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();
    if (!mujoco_available) {
        ImGui::BeginDisabled();
        bool disabled_val = false;
        ImGui::Checkbox("MuJoCo XML (disabled in build)", &disabled_val);
        record_overflow();
        ImGui::EndDisabled();
    } else {
        ImGui::Checkbox("Include compiled MuJoCo artifact", &include_compiled_mujoco_artifact_);
        record_overflow();
    }
    const char* req_ids_label = "Require authored stable IDs";
    if (SameLineIfFits(row_start_x, row_right_x, CalcCheckboxWidth(req_ids_label))) {
        last_layout_metrics_.validate_controls_wrapped = true;
    }
    ImGui::Checkbox(req_ids_label, &require_authored_stable_ids_);
    record_overflow();
    const char* fail_warn_label = "Fail on compile warnings";
    if (SameLineIfFits(row_start_x, row_right_x, CalcCheckboxWidth(fail_warn_label))) {
        last_layout_metrics_.validate_controls_wrapped = true;
    }
    ImGui::Checkbox(fail_warn_label, &fail_on_compile_warnings_);
    record_overflow();

    // Compact row 3: t=0 initial self-contact preflight controls (wrap cleanly at HiDPI).
    ImGui::Checkbox("Check initial self-contacts", &check_initial_self_contacts_);
    record_overflow();
    const char* threshold_label = "Threshold (mm)##SelfContactThresholdMm";
    const float threshold_input_w = std::max(
            72.0f * ui_scale,
            ImGui::CalcTextSize("000.00").x + style.FramePadding.x * 2.0f + 12.0f * ui_scale);
    if (SameLineIfFits(row_start_x, row_right_x,
                       CalcInputWithLabelWidth(threshold_input_w, threshold_label))) {
        last_layout_metrics_.validate_controls_wrapped = true;
    }
    if (!check_initial_self_contacts_) ImGui::BeginDisabled();
    ImGui::SetNextItemWidth(threshold_input_w);
    if (ImGui::InputDouble(threshold_label,
                           &initial_self_contact_threshold_mm_,
                           0.0,
                           0.0,
                           "%.2f")) {
        if (initial_self_contact_threshold_mm_ < 0.0) {
            initial_self_contact_threshold_mm_ = 0.0;
        }
    }
    record_overflow();
    const char* fail_self_contact_label = "Fail on initial self-contact";
    if (SameLineIfFits(row_start_x, row_right_x, CalcCheckboxWidth(fail_self_contact_label))) {
        last_layout_metrics_.validate_controls_wrapped = true;
    }
    ImGui::Checkbox(fail_self_contact_label, &fail_on_initial_self_contact_);
    record_overflow();
    if (!check_initial_self_contacts_) ImGui::EndDisabled();

    if (!has_validation_result_) {
        ImGui::TextWrapped("Click 'Validate Live Scene' (in-memory) or 'Validate Saved Scene' (on-disk .jscn) to run preflight checks.");
        return;
    }

    ImGui::Separator();
    const SceneValidationReport& r = last_validation_.report;
    const bool stacked_validate = (avail_w < 540.0f * ui_scale);
    last_layout_metrics_.stacked_split = stacked_validate;
    const int validate_cols = stacked_validate ? 1 : 2;
    const ImGuiTableFlags validate_table_flags =
            (stacked_validate ? ImGuiTableFlags_None : (ImGuiTableFlags_Resizable | ImGuiTableFlags_BordersInnerV)) |
            ImGuiTableFlags_NoSavedSettings;
    if (ImGui::BeginTable("ValidateSplit", validate_cols, validate_table_flags)) {
        if (!stacked_validate) {
            ImGui::TableSetupColumn("Summary", ImGuiTableColumnFlags_WidthStretch, 0.50f);
            ImGui::TableSetupColumn("Diagnostics", ImGuiTableColumnFlags_WidthStretch, 0.50f);
        }
        ImGui::TableNextRow();

        ImGui::TableSetColumnIndex(0);
        ImGui::PushTextWrapPos(0.0f);
        // Constraint 1: Explicit validation source banner.
        if (last_validation_.source == SceneBundleValidationSource::LiveScene) {
            if (last_validation_.scene_was_dirty || !last_validation_.has_saved_scene_path) {
                ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.22f, 1.0f),
                                   "Source: LIVE SCENE (In-Memory Draft — Unsaved Edits)");
            } else {
                ImGui::TextColored(ImVec4(0.45f, 0.78f, 1.0f, 1.0f),
                                   "Source: LIVE SCENE (In-Memory Buffer)");
            }
        } else if (last_validation_.source == SceneBundleValidationSource::SavedScene) {
            ImGui::TextColored(ImVec4(0.35f, 0.85f, 0.55f, 1.0f),
                               "Source: SAVED SCENE (%s)",
                               last_validation_.report.source_scene_path.c_str());
            if (editor->IsSceneDirty()) {
                ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.22f, 1.0f),
                                   "Note: Live Scene has unsaved edits differing from disk.");
            }
        }

        if (r.ok) {
            ImGui::TextColored(ImVec4(0.35f, 0.85f, 0.45f, 1.0f),
                               ICON_MDI_CHECK_CIRCLE " Validation PASSED (%s%s)",
                               r.build_real_precision.c_str(),
                               r.allow_f32_preview ? " preview" : "");
        } else {
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                               "Validation FAILED [%s]: %s",
                               ToString(r.error_code), r.error.c_str());
        }

        ImGui::Text("Robots: %llu | Links: %llu | Joints: %llu | Pads: %llu | Cams: %llu | Shapes: %llu",
                    static_cast<unsigned long long>(r.robot_count),
                    static_cast<unsigned long long>(r.link_count),
                    static_cast<unsigned long long>(r.joint_count),
                    static_cast<unsigned long long>(r.attachment_pad_count),
                    static_cast<unsigned long long>(r.camera_count),
                    static_cast<unsigned long long>(r.loose_collision_shape_count));
        ImGui::Text("Scenes: %llu | Resources: %llu | Errors: %llu | Warnings: %llu | PathFallback: %zu",
                    static_cast<unsigned long long>(r.referenced_scene_count),
                    static_cast<unsigned long long>(r.referenced_resource_count),
                    static_cast<unsigned long long>(r.error_count),
                    static_cast<unsigned long long>(r.warning_count),
                    r.path_fallback_entity_paths.size());

        const InitialSelfContactCheckReport& isc = r.initial_self_contact_check;
        if (isc.status == "passed") {
            ImGui::TextColored(ImVec4(0.35f, 0.85f, 0.50f, 1.0f),
                               "Self-Contact Preflight: PASSED (0 pairs > %.2f mm, %llu robot(s))",
                               isc.penetration_threshold_m * 1000.0,
                               static_cast<unsigned long long>(isc.checked_robot_count));
        } else if (isc.status == "warning") {
            ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.30f, 1.0f),
                               "Self-Contact Preflight: WARNING (%zu pair(s), max %.2f mm > %.2f mm)",
                               isc.pairs.size(),
                               isc.max_penetration_m * 1000.0,
                               isc.penetration_threshold_m * 1000.0);
        } else if (isc.status == "failed") {
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                               "Self-Contact Preflight: FAILED (%zu pair(s), max %.2f mm > %.2f mm)",
                               isc.pairs.size(),
                               isc.max_penetration_m * 1000.0,
                               isc.penetration_threshold_m * 1000.0);
        } else if (isc.status == "skipped_backend_unavailable") {
            ImGui::TextColored(ImVec4(0.85f, 0.72f, 0.35f, 1.0f),
                               "Self-Contact Preflight: NOT EXECUTED (%s)",
                               isc.reason.c_str());
        } else if (isc.status == "disabled") {
            ImGui::TextDisabled("Self-Contact Preflight: DISABLED");
        } else if (!isc.status.empty()) {
            ImGui::TextColored(ImVec4(0.95f, 0.55f, 0.30f, 1.0f),
                               "Self-Contact Preflight: %s (%s)",
                               isc.status.c_str(),
                               isc.reason.c_str());
        }
        ImGui::PopTextWrapPos();

        if (stacked_validate) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::Separator();
        } else {
            ImGui::TableSetColumnIndex(1);
        }
        if (r.diagnostics.empty() && r.path_fallback_entity_paths.empty() && isc.pairs.empty()) {
            ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.50f, 1.0f), "No diagnostics or PathFallback identities.");
        }
        if (!isc.pairs.empty() &&
            ImGui::TreeNodeEx("InitialSelfContacts", ImGuiTreeNodeFlags_DefaultOpen,
                              "Initial Self-Contacts (%zu) — Max %.2f mm",
                              isc.pairs.size(),
                              isc.max_penetration_m * 1000.0)) {
            for (std::size_t i = 0; i < isc.pairs.size(); ++i) {
                const InitialSelfContactPair& pair = isc.pairs[i];
                ImGui::PushID(static_cast<int>(i));
                const ImVec4 col = (isc.status == "failed")
                                           ? ImVec4(0.95f, 0.35f, 0.35f, 1.0f)
                                           : ImVec4(0.95f, 0.78f, 0.30f, 1.0f);
                ImGui::TextColored(col, "%.2f mm (%llu pt)",
                                   pair.max_penetration_m * 1000.0,
                                   static_cast<unsigned long long>(pair.contact_point_count));
                ImGui::SameLine();
                ImGui::TextWrapped("%s: %s/%s <-> %s/%s",
                                   pair.robot_name.c_str(),
                                   pair.link_a_name.c_str(),
                                   pair.shape_a_name.c_str(),
                                   pair.link_b_name.c_str(),
                                   pair.shape_b_name.c_str());
                ImGui::TextDisabled("Pos: [%.4f, %.4f, %.4f] m | Robot ID: %llu | Shapes: %llu / %llu",
                                    pair.contact_position_m[0],
                                    pair.contact_position_m[1],
                                    pair.contact_position_m[2],
                                    static_cast<unsigned long long>(pair.robot_stable_id),
                                    static_cast<unsigned long long>(pair.shape_a_stable_id),
                                    static_cast<unsigned long long>(pair.shape_b_stable_id));
                if (!pair.shape_a_scene_path.empty()) {
                    if (ImGui::SmallButton("Focus Shape A")) {
                        JumpToScenePath(pair.shape_a_scene_path, true);
                    }
                    ImGui::SameLine();
                }
                if (!pair.shape_b_scene_path.empty()) {
                    if (ImGui::SmallButton("Focus Shape B")) {
                        JumpToScenePath(pair.shape_b_scene_path, true);
                    }
                    ImGui::SameLine();
                }
                if (!pair.robot_scene_path.empty()) {
                    if (ImGui::SmallButton("Select Robot")) {
                        JumpToScenePath(pair.robot_scene_path, false);
                    }
                }
                if (!pair.relevant_joints.empty()) {
                    ImGui::TextDisabled("Relevant joints:");
                    for (std::size_t ji = 0; ji < pair.relevant_joints.size(); ++ji) {
                        const InitialSelfContactJointInfo& j = pair.relevant_joints[ji];
                        ImGui::PushID(static_cast<int>(ji));
                        ImGui::SameLine();
                        const std::string jlbl = j.joint_name + "=" +
                                                 std::to_string(j.initial_position).substr(0, 6);
                        if (ImGui::SmallButton(jlbl.c_str()) && !j.scene_path.empty()) {
                            JumpToScenePath(j.scene_path, false);
                        }
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("%s\ninitial_position=%.6f, ref=%.6f, stable_id=%llu",
                                              j.scene_path.c_str(),
                                              j.initial_position,
                                              j.reference_position,
                                              static_cast<unsigned long long>(j.stable_id));
                        }
                        ImGui::PopID();
                    }
                }
                ImGui::PopID();
            }
            ImGui::TreePop();
        }
        if (!r.diagnostics.empty() && ImGui::TreeNodeEx("Diagnostics", ImGuiTreeNodeFlags_DefaultOpen)) {
            for (std::size_t i = 0; i < r.diagnostics.size(); ++i) {
                const auto& diag = r.diagnostics[i];
                ImGui::PushID(static_cast<int>(i));
                const bool is_err = (diag.severity == PhysicsSceneCompileSeverity::Error);
                const ImVec4 col = is_err ? ImVec4(0.95f, 0.35f, 0.35f, 1.0f) : ImVec4(0.95f, 0.78f, 0.30f, 1.0f);
                ImGui::TextColored(col, "%s", is_err ? "[ERROR]" : "[WARN]");
                ImGui::SameLine();
                const std::string line = (diag.path.empty() ? std::string() : (diag.path + ": ")) + diag.message;
                if (ImGui::Selectable(line.c_str(), false)) {
                    if (!diag.path.empty()) {
                        JumpToScenePath(diag.path, false);
                    }
                }
                if (!diag.path.empty() && ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0)) {
                    JumpToScenePath(diag.path, true);
                }
                ImGui::PopID();
            }
            ImGui::TreePop();
        }
        if (!r.path_fallback_entity_paths.empty() &&
            ImGui::TreeNodeEx("PathFallbackEntities", ImGuiTreeNodeFlags_DefaultOpen,
                              "PathFallback Entities (%zu) — Click to Select",
                              r.path_fallback_entity_paths.size())) {
            for (std::size_t i = 0; i < r.path_fallback_entity_paths.size(); ++i) {
                const std::string& p = r.path_fallback_entity_paths[i];
                const std::string compact = FormatCompactScenePath(p);
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::SmallButton("Focus")) {
                    JumpToScenePath(p, true);
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Focus in 3D Viewport: %s", p.c_str());
                }
                ImGui::SameLine();
                const float label_max_w = std::max(40.0f, ImGui::GetContentRegionAvail().x);
                const std::string truncated = TruncateLabelToWidth(compact, label_max_w);
                if (ImGui::Selectable((truncated + "##PathFallbackRow").c_str(), false)) {
                    JumpToScenePath(p, false);
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("%s", p.c_str());
                }
                ImGui::PopID();
            }
            ImGui::TreePop();
        }
        ImGui::EndTable();
    }
}

void SceneBundlePanel::DrawExportTab() {
    Editor* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr) {
        ImGui::TextDisabled("Editor instance unavailable.");
        return;
    }
    SyncSceneVersionInvalidation();

    const bool is_f64 = ReadOnlySceneExtractor::IsDoublePrecisionBuild();
    const bool play_active = editor->IsPlayActiveOrResetPending();
    const EditorExportDirtyState dirty = editor->InspectExportDirtyDependencies();
    const ReadOnlySceneExportOptions cli_export_opts = BuildExportOptions(/*for_validation=*/false);
    ReadOnlySceneBundleWriteOptions cli_write_opts;
    cli_write_opts.overwrite_existing = overwrite_existing_;

    std::error_code target_ec;
    const bool target_dir_exists = !output_bundle_dir_.empty() &&
                                   std::filesystem::exists(output_bundle_dir_, target_ec) && !target_ec;

    // Row 1: Always-visible action toolbar (Async Export / Save & Export + Pre-Overwrite Diff + CLI Copy + Precision).
    const SceneBundleAsyncStatus async_status = GetAsyncStatus();
    const bool export_running = async_status.running && async_status.kind == SceneBundleAsyncJobKind::ExportBundle;
    const bool precision_allowed = is_f64 || allow_f32_preview_export_;
    const bool can_export_directly = !export_running && !play_active && precision_allowed &&
                                     !output_bundle_dir_.empty() && !dirty.HasBlockingDirtyAssets();
    const bool can_save_and_export = !export_running && !play_active && precision_allowed &&
                                     !output_bundle_dir_.empty() && dirty.HasBlockingDirtyAssets() &&
                                     dirty.CanAutoSaveAllBlocking();

    const float ui_scale = EffectivePanelUIScale(editor);
    const ImGuiStyle& style = ImGui::GetStyle();
    const float exp_row_start_x = ImGui::GetCursorScreenPos().x;
    const float exp_avail_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float exp_row_right_x = exp_row_start_x + exp_avail_w;
    last_layout_metrics_ = {};
    last_layout_metrics_.avail_width = exp_avail_w;
    auto record_export_overflow = [&]() {
        const float overflow = ImGui::GetItemRectMax().x - exp_row_right_x;
        if (overflow > last_layout_metrics_.max_control_overflow_x) {
            last_layout_metrics_.max_control_overflow_x = overflow;
        }
    };

    const char* primary_export_label =
            can_save_and_export
                    ? (is_f64 ? ICON_MDI_EXPORT " Save Dirty Assets & Export (f64)"
                              : ICON_MDI_EXPORT " Save Dirty & Export f32 Preview")
                    : (is_f64 ? ICON_MDI_EXPORT " Export Scene Bundle (f64)"
                              : ICON_MDI_EXPORT " Export f32 Preview Bundle");

    if (dirty.root_scene_unsaved) {
        if (ImGui::Button("Save Scene As...##BtnExportSaveAs")) {
            editor->SaveCurrentScene();
        }
        record_export_overflow();
        if (SameLineIfFits(exp_row_start_x, exp_row_right_x, CalcButtonWidth(primary_export_label))) {
            last_layout_metrics_.export_controls_wrapped = true;
        }
    }
    if (can_save_and_export) {
        if (ImGui::Button(primary_export_label)) {
            TriggerExportAsync(/*save_dirty_dependencies_first=*/true);
        }
        record_export_overflow();
    } else {
        if (!can_export_directly) ImGui::BeginDisabled();
        if (ImGui::Button(primary_export_label)) {
            TriggerExportAsync(/*save_dirty_dependencies_first=*/false);
        }
        record_export_overflow();
        if (!can_export_directly) ImGui::EndDisabled();
    }
    if (target_dir_exists) {
        const char* preview_diff_label = "Preview Overwrite Diff##BtnPreOverwriteDiff";
        if (SameLineIfFits(exp_row_start_x, exp_row_right_x, CalcButtonWidth(preview_diff_label))) {
            last_layout_metrics_.export_controls_wrapped = true;
        }
        if (export_running) ImGui::BeginDisabled();
        if (ImGui::Button(preview_diff_label)) {
            TriggerPreviewOverwriteDiffAsync();
        }
        record_export_overflow();
        if (export_running) ImGui::EndDisabled();
    }
    const char* copy_cli_label = "Copy f64 CLI##BtnCopyCli";
    if (SameLineIfFits(exp_row_start_x, exp_row_right_x, CalcButtonWidth(copy_cli_label))) {
        last_layout_metrics_.export_controls_wrapped = true;
    }
    if (ImGui::Button(copy_cli_label)) {
        const std::string cli_cmd = editor->FormatCliExportCommand(
                output_bundle_dir_, cli_export_opts, cli_write_opts, /*force_production_f64=*/true);
        ImGui::SetClipboardText(cli_cmd.c_str());
        last_status_is_error_ = false;
        last_status_is_warning_ = false;
        last_status_banner_ = "Copied production f64 CLI export command to clipboard.";
    }
    record_export_overflow();
    if (SameLineIfFits(exp_row_start_x, exp_row_right_x, CalcPrecisionBannerWidth(is_f64))) {
        last_layout_metrics_.export_controls_wrapped = true;
    }
    DrawPrecisionBanner(/*compact=*/true);
    record_export_overflow();

    // Row 2: Output directory + Browse + compact checkboxes (wraps cleanly using font metrics).
    const char* browse_export_label = "Browse...##BrowseExportDir";
    const float browse_export_w = CalcButtonWidth(browse_export_label);
    const float max_dir_input_w = std::max(80.0f, exp_avail_w - browse_export_w - style.ItemSpacing.x);
    const float min_dir_input_w = std::min(150.0f * ui_scale, max_dir_input_w);
    ImGui::SetNextItemWidth(std::clamp(exp_avail_w * 0.44f, min_dir_input_w, max_dir_input_w));
    if (ImGui::InputTextWithHint("##OutputBundleDir", "Output Scene Bundle directory...", &output_bundle_dir_)) {
        InvalidatePreOverwritePreviewAndCrossSourceConfirmation();
    }
    record_export_overflow();
    ImGui::SameLine();
    if (ImGui::Button(browse_export_label)) {
        editor->OpenExportSceneBundleDirDialog();
    }
    record_export_overflow();
    const bool mujoco_available = ReadOnlySceneExtractor::IsMuJoCoArtifactSupported();
    const char* exp_mj_label = mujoco_available ? "MuJoCo XML##ExpMj" : "MuJoCo XML (off)##ExpMj";
    if (SameLineIfFits(exp_row_start_x, exp_row_right_x, CalcCheckboxWidth(exp_mj_label))) {
        last_layout_metrics_.export_controls_wrapped = true;
    }
    if (!mujoco_available) {
        ImGui::BeginDisabled();
        bool disabled_val = false;
        ImGui::Checkbox(exp_mj_label, &disabled_val);
        record_export_overflow();
        ImGui::EndDisabled();
    } else {
        ImGui::Checkbox(exp_mj_label, &include_compiled_mujoco_artifact_);
        record_export_overflow();
    }
    const char* exp_ids_label = "Authored IDs##ExpIds";
    if (SameLineIfFits(exp_row_start_x, exp_row_right_x, CalcCheckboxWidth(exp_ids_label))) {
        last_layout_metrics_.export_controls_wrapped = true;
    }
    ImGui::Checkbox(exp_ids_label, &require_authored_stable_ids_);
    record_export_overflow();
    const char* exp_warn_label = "Fail Warn##ExpWarn";
    if (SameLineIfFits(exp_row_start_x, exp_row_right_x, CalcCheckboxWidth(exp_warn_label))) {
        last_layout_metrics_.export_controls_wrapped = true;
    }
    ImGui::Checkbox(exp_warn_label, &fail_on_compile_warnings_);
    record_export_overflow();
    const char* exp_overwrite_label = "Overwrite##ExpOverwrite";
    if (SameLineIfFits(exp_row_start_x, exp_row_right_x, CalcCheckboxWidth(exp_overwrite_label))) {
        last_layout_metrics_.export_controls_wrapped = true;
    }
    if (ImGui::Checkbox(exp_overwrite_label, &overwrite_existing_) && !overwrite_existing_) {
        confirm_cross_source_overwrite_ = false;
    }
    record_export_overflow();

    if (!is_f64) {
        const char* full_f32_label =
                "Allow f32 preview export (non-production; rejected by f64 consumers)";
        const char* compact_f32_label = "Allow f32 preview export (non-production)";
        const char* chosen_f32_label =
                (CalcCheckboxWidth(full_f32_label) <= exp_avail_w) ? full_f32_label : compact_f32_label;
        ImGui::Checkbox(chosen_f32_label, &allow_f32_preview_export_);
        record_export_overflow();
        if (chosen_f32_label != full_f32_label && ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s", full_f32_label);
        }
    }
    if (play_active) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                           "Scene Play is active. Stop simulation before exporting.");
        ImGui::PopTextWrapPos();
    }
    const bool has_valid_preview_snapshot = HasValidPreOverwritePreviewSnapshot();
    const bool has_cross_source_alert =
            (has_valid_preview_snapshot && last_pre_overwrite_preview_.cross_source_scene_overwrite) ||
            !detected_cross_source_existing_scene_.empty() || !detected_cross_source_current_scene_.empty();
    if (has_cross_source_alert) {
        const std::string& prev_src = !detected_cross_source_existing_scene_.empty()
                                              ? detected_cross_source_existing_scene_
                                              : last_pre_overwrite_preview_.existing_source_scene_path;
        const std::string& curr_src = !detected_cross_source_current_scene_.empty()
                                              ? detected_cross_source_current_scene_
                                              : last_pre_overwrite_preview_.candidate_source_scene_path;
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(ImVec4(0.98f, 0.42f, 0.28f, 1.0f),
                           "CROSS-SOURCE OVERWRITE: Existing bundle is from '%s', current scene is '%s'.",
                           prev_src.empty() ? "[unsaved]" : prev_src.c_str(),
                           curr_src.empty() ? "[unsaved]" : curr_src.c_str());
        ImGui::PopTextWrapPos();
        if (has_valid_preview_snapshot) {
            ImGui::Checkbox("Confirm cross-source overwrite##ExpCrossSource", &confirm_cross_source_overwrite_);
            record_export_overflow();
        } else {
            confirm_cross_source_overwrite_ = false;
            if (export_running) ImGui::BeginDisabled();
            if (ImGui::Button("Preview Overwrite Diff to Confirm##BtnCrossSourcePreview")) {
                TriggerPreviewOverwriteDiffAsync();
            }
            record_export_overflow();
            if (export_running) ImGui::EndDisabled();
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                        "Cross-source overwrite requires a valid Pre-Overwrite Diff preview snapshot so the target bundle cannot change before export.");
            }
        }
    }

    ImGui::Separator();
    // Row 3: 2-column body (stacks cleanly to 1 column when panel width < 540dp).
    const bool stacked_export = (exp_avail_w < 540.0f * ui_scale);
    last_layout_metrics_.stacked_split = stacked_export;
    const int export_cols = stacked_export ? 1 : 2;
    const ImGuiTableFlags export_table_flags =
            (stacked_export ? ImGuiTableFlags_None : (ImGuiTableFlags_Resizable | ImGuiTableFlags_BordersInnerV)) |
            ImGuiTableFlags_NoSavedSettings;
    if (ImGui::BeginTable("ExportSplit", export_cols, export_table_flags)) {
        if (!stacked_export) {
            ImGui::TableSetupColumn("SaveState", ImGuiTableColumnFlags_WidthStretch, 0.44f);
            ImGui::TableSetupColumn("PreOverwrite", ImGuiTableColumnFlags_WidthStretch, 0.56f);
        }
        ImGui::TableNextRow();

        ImGui::TableSetColumnIndex(0);
        ImGui::PushTextWrapPos(0.0f);
        if (dirty.HasBlockingDirtyAssets() || dirty.HasWarnings()) {
            ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.22f, 1.0f), "Dirty / Out-of-Sync Dependencies:");
            for (const auto& entry : dirty.entries) {
                const ImVec4 col = entry.blocks_export ? ImVec4(0.98f, 0.50f, 0.32f, 1.0f)
                                                       : ImVec4(0.95f, 0.78f, 0.35f, 1.0f);
                ImGui::TextColored(col, "[%s] %s", entry.kind.c_str(), entry.path.c_str());
                ImGui::TextWrapped("  %s", entry.reason.c_str());
            }
        } else {
            ImGui::TextColored(ImVec4(0.35f, 0.85f, 0.45f, 1.0f),
                               ICON_MDI_CHECK_CIRCLE " Clean Saved Scene — ready for formal export.");
        }
        if (has_export_result_ && !last_export_.ok) {
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                               "Export Blocked [%s]: %s",
                               last_export_.error_code.c_str(), last_export_.error.c_str());
        }
        ImGui::PopTextWrapPos();

        if (stacked_export) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::Separator();
        } else {
            ImGui::TableSetColumnIndex(1);
        }
        ImGui::PushTextWrapPos(0.0f);
        if (!target_dir_exists) {
            ImGui::TextDisabled("Pre-Overwrite Diff Preview: target directory does not exist yet (fresh export).");
        } else if (!has_pre_overwrite_preview_) {
            ImGui::TextDisabled("Target directory exists. Click 'Preview Overwrite Diff' to inspect changes before writing.");
        } else if (last_pre_overwrite_preview_.ok) {
            ImGui::TextColored(ImVec4(0.45f, 0.78f, 1.0f, 1.0f),
                               "Pre-Overwrite Preview (Existing Bundle -> %s)",
                               ToString(last_pre_overwrite_preview_.candidate_source));
            DrawDiffReportDetails(last_pre_overwrite_preview_.diff_report,
                                  last_pre_overwrite_preview_.highlights,
                                  "PreOverwrite");
        } else {
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                               "Pre-Overwrite Check [%s]: %s",
                               last_pre_overwrite_preview_.error_code.c_str(),
                               last_pre_overwrite_preview_.error.c_str());
        }
        ImGui::PopTextWrapPos();
        ImGui::EndTable();
    }
}

void SceneBundlePanel::DrawAuditTab() {
    Editor* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr) {
        ImGui::TextDisabled("Editor instance unavailable.");
        return;
    }

    const SceneBundleAsyncStatus audit_async_status = GetAsyncStatus();
    const bool export_running =
            audit_async_status.running && audit_async_status.kind == SceneBundleAsyncJobKind::ExportBundle;
    if (pending_reverify_after_save_ && !verify_bundle_dir_.empty() && !audit_async_status.running) {
        TriggerVerifyBundleAsync();
    }

    // 2-column horizontal layout above 540dp; stacks cleanly to 1 column on narrow/HiDPI panes.
    const float ui_scale = EffectivePanelUIScale(editor);
    const ImGuiStyle& style = ImGui::GetStyle();
    const float audit_avail_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const bool stacked_audit = (audit_avail_w < 540.0f * ui_scale);
    last_layout_metrics_ = {};
    last_layout_metrics_.avail_width = audit_avail_w;
    last_layout_metrics_.stacked_split = stacked_audit;
    const int audit_cols = stacked_audit ? 1 : 2;
    const ImGuiTableFlags audit_table_flags =
            (stacked_audit ? ImGuiTableFlags_None : (ImGuiTableFlags_Resizable | ImGuiTableFlags_BordersInnerV)) |
            ImGuiTableFlags_NoSavedSettings;
    if (ImGui::BeginTable("AuditSplit", audit_cols, audit_table_flags)) {
        if (!stacked_audit) {
            ImGui::TableSetupColumn("VerifyBundle", ImGuiTableColumnFlags_WidthStretch, 0.48f);
            ImGui::TableSetupColumn("DiffBundles", ImGuiTableColumnFlags_WidthStretch, 0.52f);
        }
        ImGui::TableNextRow();

        // Left column: Verify Exported Bundle + Stale Dependencies
        ImGui::TableSetColumnIndex(0);
        const float col0_start_x = ImGui::GetCursorScreenPos().x;
        const float col0_avail_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
        const float col0_right_x = col0_start_x + col0_avail_w;
        auto record_audit_overflow = [&](float right_x) {
            const float overflow = ImGui::GetItemRectMax().x - right_x;
            if (overflow > last_layout_metrics_.max_control_overflow_x) {
                last_layout_metrics_.max_control_overflow_x = overflow;
            }
        };
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(ImVec4(0.45f, 0.82f, 0.95f, 1.0f),
                           "Source: EXPORTED BUNDLE (On-Disk Consumer Artifact)");
        ImGui::PopTextWrapPos();
        const char* audit_f32_label = "f32##AuditAllowF32";
        SameLineIfFits(col0_start_x, col0_right_x, CalcCheckboxWidth(audit_f32_label));
        ImGui::Checkbox(audit_f32_label, &inspect_f32_preview_bundles_);
        record_audit_overflow(col0_right_x);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Inspect f32 preview bundles (relax strict f64 check)");
        }

        const char* browse_verify_label = "Browse##BrowseVerify";
        const char* verify_btn_label = "Verify##BtnVerifyBundle";
        const float verify_btns_w =
                CalcButtonWidth(browse_verify_label) + CalcButtonWidth(verify_btn_label) +
                style.ItemSpacing.x * 2.0f;
        ImGui::SetNextItemWidth(std::max(80.0f, ImGui::GetContentRegionAvail().x - verify_btns_w));
        ImGui::InputTextWithHint("##VerifyBundleDir", "Bundle directory...", &verify_bundle_dir_);
        ImGui::SameLine();
        if (ImGui::Button(browse_verify_label)) {
            editor->OpenVerifySceneBundleDirDialog();
        }
        ImGui::SameLine();
        if (export_running) ImGui::BeginDisabled();
        if (ImGui::Button(verify_btn_label)) {
            TriggerVerifyBundleAsync();
        }
        record_audit_overflow(col0_right_x);
        if (export_running) ImGui::EndDisabled();

        if (has_verify_report_) {
            const SceneBundleVerifyReport& v = last_verify_report_;
            if (v.ok) {
                if (editor->IsSceneDirty()) {
                    ImGui::TextColored(ImVec4(0.45f, 0.78f, 1.0f, 1.0f),
                                       "STATUS: VERIFIED · EDITOR DIRTY");
                } else {
                    ImGui::TextColored(ImVec4(0.32f, 0.85f, 0.42f, 1.0f),
                                       ICON_MDI_SHIELD_CHECK " STATUS: VERIFIED · FRESH");
                }
            } else if (v.stale) {
                ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.22f, 1.0f),
                                   "STATUS: STALE · %zu DEPENDENCY CHANGE(S)", v.stale_dependencies.size());
            } else {
                ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                                   "STATUS: INVALID [%s] — %s", v.error_code.c_str(), v.error.c_str());
            }

            ImGui::Text("%s%s | Files:%llu | Scenes:%llu | Res:%llu | XML:%s",
                        v.build_real_precision.c_str(),
                        v.allow_f32_preview ? " [PREVIEW]" : "",
                        static_cast<unsigned long long>(v.checked_file_count),
                        static_cast<unsigned long long>(v.checked_scene_count),
                        static_cast<unsigned long long>(v.checked_resource_count),
                        v.has_compiled_mujoco_artifact ? "yes" : "no");
            if (!v.descriptor_sha256.empty()) {
                ImGui::Text("SHA-256: %s...", ShortHash(v.descriptor_sha256).c_str());
                ImGui::SameLine();
                if (ImGui::SmallButton("Copy SHA-256")) {
                    ImGui::SetClipboardText(v.descriptor_sha256.c_str());
                }
            }
            if (has_export_result_ && last_export_.bundle_written &&
                last_export_.export_report.output_dir == v.bundle_dir &&
                last_export_.export_report.extracted.descriptor.compiled_physics_artifact.has_value()) {
                const auto& art = *last_export_.export_report.extracted.descriptor.compiled_physics_artifact;
                ImGui::SameLine();
                ImGui::TextDisabled("(nq=%llu nv=%llu nu=%llu)",
                                    static_cast<unsigned long long>(art.nq),
                                    static_cast<unsigned long long>(art.nv),
                                    static_cast<unsigned long long>(art.nu));
            }
            if (has_export_result_ && last_export_.bundle_written && !last_export_.ok &&
                last_export_.export_report.output_dir == v.bundle_dir) {
                if (last_export_.outcome == EditorSceneBundleExportOutcome::ExportedButStale) {
                    ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.22f, 1.0f),
                                       "Export wrote files to disk, but source assets changed (STALE — NOT production-ready).");
                } else {
                    ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                                       "Export wrote files to disk, but verification FAILED (files kept on disk — NOT production-ready).");
                }
            }
            if (!v.stale_dependencies.empty() &&
                ImGui::TreeNodeEx("StaleDeps", ImGuiTreeNodeFlags_DefaultOpen,
                                  "Stale Dependencies (%zu)", v.stale_dependencies.size())) {
                for (const auto& dep : v.stale_dependencies) {
                    ImGui::BulletText("[%s] %s (%s): %s -> %s",
                                      dep.kind.c_str(), dep.path.c_str(), dep.reason.c_str(),
                                      ShortHash(dep.expected_sha256).c_str(), ShortHash(dep.actual_sha256).c_str());
                }
                ImGui::TreePop();
            }
        }

        // Right column: Semantic & Physics Diff + always-visible Diff Two Bundles toggle.
        if (stacked_audit) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::Separator();
        } else {
            ImGui::TableSetColumnIndex(1);
        }
        if (!last_diff_heading_.empty() && has_diff_report_) {
            ImGui::TextColored(ImVec4(0.45f, 0.78f, 1.0f, 1.0f), "%s", last_diff_heading_.c_str());
        } else {
            ImGui::TextUnformatted("Semantic & Physics Diff");
        }
        ImGui::SameLine();
        ImGuiStorage* storage = ImGui::GetStateStorage();
        const ImGuiID manual_diff_id = ImGui::GetID("ShowManualTwoBundleDiff");
        bool show_manual_diff = storage != nullptr && storage->GetBool(manual_diff_id, !has_diff_report_);
        if (ImGui::SmallButton(show_manual_diff ? "Hide Diff##BtnToggleDiff"
                                                : "Diff Bundles##BtnToggleDiff")) {
            show_manual_diff = !show_manual_diff;
            if (storage != nullptr) {
                storage->SetBool(manual_diff_id, show_manual_diff);
            }
        }
        if (show_manual_diff) {
            const float col1_right_x = ImGui::GetCursorScreenPos().x + std::max(1.0f, ImGui::GetContentRegionAvail().x);
            const char* browse_base_label = "Browse##BrowseBase";
            ImGui::SetNextItemWidth(std::max(
                    80.0f,
                    ImGui::GetContentRegionAvail().x - CalcButtonWidth(browse_base_label) - style.ItemSpacing.x));
            ImGui::InputTextWithHint("##DiffBaseline", "Baseline bundle dir...", &diff_baseline_dir_);
            ImGui::SameLine();
            if (ImGui::Button(browse_base_label)) {
                editor->OpenDiffBaselineBundleDirDialog();
            }
            record_audit_overflow(col1_right_x);
            const char* browse_target_label = "Browse##BrowseTarget";
            const char* run_diff_label = "Run Diff##BtnRunDiff";
            const float target_btns_w =
                    CalcButtonWidth(browse_target_label) + CalcButtonWidth(run_diff_label) +
                    style.ItemSpacing.x * 2.0f;
            ImGui::SetNextItemWidth(std::max(80.0f, ImGui::GetContentRegionAvail().x - target_btns_w));
            ImGui::InputTextWithHint("##DiffTarget", "Target bundle dir...", &diff_target_dir_);
            ImGui::SameLine();
            if (ImGui::Button(browse_target_label)) {
                editor->OpenDiffTargetBundleDirDialog();
            }
            ImGui::SameLine();
            if (export_running) ImGui::BeginDisabled();
            if (ImGui::Button(run_diff_label)) {
                TriggerDiffBundlesAsync();
            }
            record_audit_overflow(col1_right_x);
            if (export_running) ImGui::EndDisabled();
            if (has_diff_report_) {
                ImGui::Separator();
            }
        }
        if (has_diff_report_) {
            DrawDiffReportDetails(last_diff_report_, last_diff_highlights_, "AuditDiff");
        }
        ImGui::EndTable();
    }
}

void SceneBundlePanel::OnImGuiContent() {
    PollAsyncResults();

    if (ImGui::BeginTabBar("SceneBundleTabs")) {
        auto tab_flags = [&](Tab t) -> ImGuiTabItemFlags {
            return (pending_select_tab_.has_value() && *pending_select_tab_ == t)
                           ? ImGuiTabItemFlags_SetSelected
                           : ImGuiTabItemFlags_None;
        };

        if (ImGui::BeginTabItem("Validate", nullptr, tab_flags(Tab::Validate))) {
            active_tab_ = Tab::Validate;
            DrawValidateTab();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Export", nullptr, tab_flags(Tab::Export))) {
            active_tab_ = Tab::Export;
            DrawExportTab();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Audit / Verify / Diff", nullptr, tab_flags(Tab::Audit))) {
            active_tab_ = Tab::Audit;
            DrawAuditTab();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
        pending_select_tab_.reset();
    }

    DrawAsyncProgressBar();

    if (!last_status_banner_.empty()) {
        ImGui::Separator();
        const ImVec4 col = last_status_is_error_
                                   ? ImVec4(0.95f, 0.35f, 0.35f, 1.0f)
                                   : (last_status_is_warning_ ? ImVec4(0.95f, 0.72f, 0.22f, 1.0f)
                                                              : ImVec4(0.75f, 0.85f, 0.78f, 1.0f));
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(col, "%s", last_status_banner_.c_str());
        ImGui::PopTextWrapPos();
    }
    ImGui::Dummy(ImVec2(0.0f, ImGui::GetStyle().FramePadding.y * 2.0f));
}

} // namespace gobot

GOBOT_REGISTRATION {
    gobot::Class_<gobot::SceneBundlePanel>("SceneBundlePanel")
            .constructor()(gobot::CtorAsRawPtr);
};
