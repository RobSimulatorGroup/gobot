/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

#include "gobot/editor/scene_bundle_async_worker.hpp"
#include "gobot/scene/imgui_window.hpp"

namespace gobot {

struct GOBOT_EXPORT SceneBundlePanelLayoutMetrics {
    float avail_width{0.0f};
    float max_control_overflow_x{0.0f};
    bool validate_controls_wrapped{false};
    bool export_controls_wrapped{false};
    bool stacked_split{false};
};

class GOBOT_EXPORT SceneBundlePanel : public ImGuiWindow {
    GOBCLASS(SceneBundlePanel, ImGuiWindow)

public:
    enum class Tab : std::uint8_t {
        Validate = 0,
        Export = 1,
        Audit = 2,
    };

    SceneBundlePanel();
    ~SceneBundlePanel() override;

    void NotificationCallBack(NotificationType notification);

    void OnImGuiContent() override;

    void OpenAndFocusTab(Tab tab, bool trigger_default_action = false);
    void SelectTab(Tab tab);
    [[nodiscard]] Tab GetActiveTab() const noexcept { return active_tab_; }

    // Directory selection targets (populated by Editor FileBrowser or programmatic tests).
    void SetOutputBundleDir(std::string dir);
    void SetVerifyBundleDir(std::string dir);
    void SetDiffBaselineDir(std::string dir);
    void SetDiffTargetDir(std::string dir);

    [[nodiscard]] const std::string& GetOutputBundleDir() const noexcept { return output_bundle_dir_; }
    [[nodiscard]] const std::string& GetVerifyBundleDir() const noexcept { return verify_bundle_dir_; }
    [[nodiscard]] const std::string& GetDiffBaselineDir() const noexcept { return diff_baseline_dir_; }
    [[nodiscard]] const std::string& GetDiffTargetDir() const noexcept { return diff_target_dir_; }

    // Options accessors for UI and automated tests.
    void SetIncludeCompiledMuJoCoArtifact(bool enable) noexcept { include_compiled_mujoco_artifact_ = enable; }
    void SetRequireAuthoredStableIds(bool enable) noexcept { require_authored_stable_ids_ = enable; }
    void SetFailOnCompileWarnings(bool enable) noexcept { fail_on_compile_warnings_ = enable; }
    void SetCheckInitialSelfContacts(bool enable) noexcept { check_initial_self_contacts_ = enable; }
    void SetInitialSelfContactThresholdMm(double threshold_mm) noexcept {
        initial_self_contact_threshold_mm_ = threshold_mm >= 0.0 ? threshold_mm : 0.0;
    }
    void SetFailOnInitialSelfContact(bool enable) noexcept { fail_on_initial_self_contact_ = enable; }
    void SetOverwriteExisting(bool enable) noexcept;
    void SetConfirmCrossSourceOverwrite(bool enable);
    void SetAllowF32PreviewExport(bool enable) noexcept { allow_f32_preview_export_ = enable; }
    void SetInspectF32PreviewBundles(bool enable) noexcept { inspect_f32_preview_bundles_ = enable; }

    [[nodiscard]] bool IsCheckInitialSelfContactsChecked() const noexcept { return check_initial_self_contacts_; }
    [[nodiscard]] double GetInitialSelfContactThresholdMm() const noexcept { return initial_self_contact_threshold_mm_; }
    [[nodiscard]] bool IsFailOnInitialSelfContactChecked() const noexcept { return fail_on_initial_self_contact_; }
    [[nodiscard]] bool IsAllowF32PreviewExportChecked() const noexcept { return allow_f32_preview_export_; }
    [[nodiscard]] bool IsOverwriteExistingChecked() const noexcept { return overwrite_existing_; }
    [[nodiscard]] bool IsConfirmCrossSourceOverwriteChecked() const;
    [[nodiscard]] bool HasValidPreOverwritePreviewSnapshot() const;

    // Programmatic actions (UI buttons invoke TriggerExportAsync / Trigger*Async directly without blocking).
    bool TriggerValidate(SceneBundleValidationSource source = SceneBundleValidationSource::LiveScene);
    std::uint64_t TriggerExportAsync(bool save_dirty_dependencies_first = false);
    bool TriggerExport(bool save_dirty_dependencies_first = false);
    std::uint64_t TriggerPreviewOverwriteDiffAsync();
    std::uint64_t TriggerVerifyBundleAsync();
    std::uint64_t TriggerDiffBundlesAsync();
    void CancelBackgroundJob();

    // Polls completed background verify/diff/preview results on the Editor main thread.
    bool PollAsyncResults();

    // Lifecycle notifications from Editor.
    void NotifySceneSavedOrChanged();
    void NotifySceneSwitched(const std::string& new_scene_path);

    // State inspection for tests and diagnostics.
    [[nodiscard]] SceneBundleAsyncStatus GetAsyncStatus() const;
    bool WaitForAsyncIdleForTesting(std::chrono::milliseconds timeout = std::chrono::milliseconds(10000));

    [[nodiscard]] const EditorSceneValidationResult& GetLastValidationResult() const noexcept {
        return last_validation_;
    }
    [[nodiscard]] bool HasLastExportResult() const noexcept { return has_export_result_; }
    [[nodiscard]] const EditorSceneBundleExportResult& GetLastExportResult() const noexcept {
        return last_export_;
    }
    [[nodiscard]] bool HasLastValidationResult() const noexcept { return has_validation_result_; }
    [[nodiscard]] const std::string& GetLastStatusBanner() const noexcept { return last_status_banner_; }
    [[nodiscard]] bool IsLastStatusError() const noexcept { return last_status_is_error_; }
    [[nodiscard]] bool IsLastStatusWarning() const noexcept { return last_status_is_warning_; }
    [[nodiscard]] bool HasLastVerifyReport() const noexcept { return has_verify_report_; }
    [[nodiscard]] const SceneBundleVerifyReport& GetLastVerifyReport() const noexcept {
        return last_verify_report_;
    }
    [[nodiscard]] bool HasLastDiffReport() const noexcept { return has_diff_report_; }
    [[nodiscard]] const SceneBundleDiffReport& GetLastDiffReport() const noexcept {
        return last_diff_report_;
    }
    [[nodiscard]] const SceneBundleDiffHighlights& GetLastDiffHighlights() const noexcept {
        return last_diff_highlights_;
    }
    [[nodiscard]] const std::string& GetLastDiffHeading() const noexcept {
        return last_diff_heading_;
    }
    [[nodiscard]] bool HasLastPreOverwritePreview() const noexcept { return has_pre_overwrite_preview_; }
    [[nodiscard]] const EditorPreOverwriteDiffResult& GetLastPreOverwritePreview() const noexcept {
        return last_pre_overwrite_preview_;
    }
    [[nodiscard]] const SceneBundlePanelLayoutMetrics& GetLastLayoutMetrics() const noexcept {
        return last_layout_metrics_;
    }

private:
    void DrawPrecisionBanner(bool compact);
    void DrawAsyncProgressBar();
    void DrawValidateTab();
    void DrawExportTab();
    void DrawAuditTab();
    void DrawDiffHighlightsSection(const SceneBundleDiffHighlights& highlights, const char* id_prefix);
    void DrawDiffReportDetails(const SceneBundleDiffReport& diff,
                               const SceneBundleDiffHighlights& highlights,
                               const char* id_prefix);
    void JumpToScenePath(const std::string& scene_path, bool focus_camera);
    void ApplyCompletedExportResult(EditorSceneBundleExportResult result);
    void InvalidatePreOverwritePreviewAndCrossSourceConfirmation();
    void SyncSceneVersionInvalidation();

    ReadOnlySceneExportOptions BuildExportOptions(bool for_validation) const;

    Tab active_tab_{Tab::Validate};
    std::optional<Tab> pending_select_tab_;

    // Export / Validate / Audit inputs (session-only; never written to .jscn).
    std::string output_bundle_dir_;
    std::string verify_bundle_dir_;
    std::string diff_baseline_dir_;
    std::string diff_target_dir_;
    std::unordered_map<std::string, std::string> last_export_dir_by_scene_;

    bool include_compiled_mujoco_artifact_{false};
    bool require_authored_stable_ids_{false};
    bool fail_on_compile_warnings_{false};
    bool check_initial_self_contacts_{true};
    double initial_self_contact_threshold_mm_{1.0};
    bool fail_on_initial_self_contact_{false};
    bool overwrite_existing_{false};
    bool confirm_cross_source_overwrite_{false};
    bool allow_f32_preview_export_{false};
    bool inspect_f32_preview_bundles_{false};
    std::string detected_cross_source_existing_scene_;
    std::string detected_cross_source_current_scene_;

    bool pending_reverify_after_save_{false};
    bool has_validation_result_{false};
    EditorSceneValidationResult last_validation_;
    bool has_export_result_{false};
    EditorSceneBundleExportResult last_export_;
    bool has_pre_overwrite_preview_{false};
    EditorPreOverwriteDiffResult last_pre_overwrite_preview_;
    std::uint64_t preview_scene_change_version_{0};
    std::string preview_source_scene_path_;
    std::uint64_t pending_preview_scene_change_version_{0};
    std::string pending_preview_source_scene_path_;
    bool has_verify_report_{false};
    SceneBundleVerifyReport last_verify_report_;
    bool has_diff_report_{false};
    SceneBundleDiffReport last_diff_report_;
    SceneBundleDiffHighlights last_diff_highlights_;
    std::string last_diff_heading_;
    std::string last_status_banner_;
    bool last_status_is_error_{false};
    bool last_status_is_warning_{false};
    SceneBundlePanelLayoutMetrics last_layout_metrics_{};

    std::unique_ptr<SceneBundleAsyncWorker> async_worker_;
};

} // namespace gobot
