/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "gobot/scene/scene_bundle_workflow.hpp"
#include "gobot_export.h"

namespace gobot {

enum class SceneBundleValidationSource : std::uint8_t {
    None = 0,
    LiveScene = 1,       // Current in-memory edited SceneTree (may contain unsaved edits)
    SavedScene = 2,      // Official on-disk .jscn file (exact source CLI exports from)
    ExportedBundle = 3,  // Verified on-disk consumer bundle artifact
};

GOBOT_EXPORT const char* ToString(SceneBundleValidationSource source) noexcept;

struct GOBOT_EXPORT EditorDirtyDependencyEntry {
    std::string kind;          // "root_scene" | "sub_scene" | "script" | "resource" | "external_disk_drift"
    std::string path;          // res://... or "[unsaved]"
    std::string reason;
    bool can_auto_save{false};
    bool blocks_export{true};
};

struct GOBOT_EXPORT EditorExportDirtyState {
    bool root_scene_unsaved{false};
    bool root_scene_dirty{false};
    std::vector<EditorDirtyDependencyEntry> entries;

    [[nodiscard]] bool HasBlockingDirtyAssets() const noexcept {
        for (const auto& entry : entries) {
            if (entry.blocks_export) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool CanAutoSaveAllBlocking() const noexcept {
        for (const auto& entry : entries) {
            if (entry.blocks_export && !entry.can_auto_save) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool HasWarnings() const noexcept {
        for (const auto& entry : entries) {
            if (!entry.blocks_export) {
                return true;
            }
        }
        return false;
    }
};

// Optional provider enabling multi-document / sub-scene editors (and tests) to report unsaved
// in-memory edits on transitively referenced sub-scenes or resources and save them atomically
// during "Save Scene & Export".
struct GOBOT_EXPORT EditorDirtyAssetProvider {
    // Given a normalized res:// or absolute path in the active scene's dependency closure,
    // returns true if an open editor buffer currently holds unsaved modifications for it.
    std::function<bool(const std::string& asset_path,
                       std::string* out_kind,
                       std::string* out_reason,
                       bool* out_can_auto_save)>
            inspect_dirty_asset;
    // Saves the dirty asset at asset_path to disk; returns true on success.
    std::function<bool(const std::string& asset_path, std::string* out_error)> save_dirty_asset;
};

struct GOBOT_EXPORT EditorSceneValidationOptions {
    SceneBundleValidationSource source{SceneBundleValidationSource::LiveScene};
    ReadOnlySceneExportOptions export_options{};
};

struct GOBOT_EXPORT EditorSceneValidationResult {
    SceneBundleValidationSource source{SceneBundleValidationSource::None};
    bool executed{false};
    bool scene_was_dirty{false};
    bool has_saved_scene_path{false};
    EditorExportDirtyState dirty_state;
    SceneValidationReport report;
};

struct GOBOT_EXPORT EditorSceneBundleExportOptions {
    std::string output_dir;
    ReadOnlySceneExportOptions export_options{};
    ReadOnlySceneBundleWriteOptions write_options{};
    bool save_dirty_dependencies_before_export{false};
    bool verify_after_export{true};
    bool diff_previous_bundle_on_overwrite{true};
};

struct GOBOT_EXPORT EditorSceneBundleExportResult {
    bool ok{false};
    bool blocked_by_play_mode{false};
    bool blocked_by_dirty_scene{false};
    bool blocked_by_precision{false};
    std::string error_code;
    std::string error;
    EditorExportDirtyState dirty_state;
    SceneBundleExportReport export_report;
    bool has_verify_report{false};
    SceneBundleVerifyReport verify_report;
    bool has_overwrite_diff{false};
    SceneBundleDiffReport overwrite_diff;
    SceneBundleDiffHighlights overwrite_highlights;
};

struct GOBOT_EXPORT EditorPreOverwriteDiffResult {
    bool ok{false};
    bool cancelled{false};
    bool target_exists{false};
    bool target_is_verified_bundle{false};
    SceneBundleValidationSource candidate_source{SceneBundleValidationSource::None};
    std::string target_bundle_dir;
    std::string error_code;
    std::string error;
    SceneBundleVerifyReport existing_bundle_verify;
    SceneBundleDiffReport diff_report;
    SceneBundleDiffHighlights highlights;
};

enum class SceneBundleAsyncJobKind : std::uint8_t {
    None = 0,
    VerifyBundle = 1,
    DiffBundles = 2,
    PreviewOverwriteDiff = 3,
};

struct GOBOT_EXPORT SceneBundleAsyncStatus {
    bool running{false};
    bool cancel_requested{false};
    std::uint64_t job_id{0};
    SceneBundleAsyncJobKind kind{SceneBundleAsyncJobKind::None};
    SceneBundleProgressInfo progress;
};

struct GOBOT_EXPORT SceneBundleAsyncResult {
    std::uint64_t job_id{0};
    SceneBundleAsyncJobKind kind{SceneBundleAsyncJobKind::None};
    bool cancelled{false};
    SceneBundleVerifyReport verify_report;
    SceneBundleDiffReport diff_report;
    SceneBundleDiffHighlights diff_highlights;
    EditorPreOverwriteDiffResult preview_diff_result;
};

// Dedicated background worker for disk hashing, bundle verification, and snapshot diffing.
// Strictly isolated from live SceneTree / ObjectDB / ResourceLoader (pure disk/JSON/SHA-256).
class GOBOT_EXPORT SceneBundleAsyncWorker {
public:
    SceneBundleAsyncWorker();
    ~SceneBundleAsyncWorker();

    SceneBundleAsyncWorker(const SceneBundleAsyncWorker&) = delete;
    SceneBundleAsyncWorker& operator=(const SceneBundleAsyncWorker&) = delete;

    std::uint64_t SubmitVerifyBundle(std::string bundle_dir, SceneBundleVerifyOptions options);

    std::uint64_t SubmitDiffBundles(std::string before_dir,
                                    std::string after_dir,
                                    SceneBundleDiffOptions options);

    std::uint64_t SubmitPreviewOverwriteDiff(std::string existing_bundle_dir,
                                             SceneBundleDescriptorSnapshot candidate_snapshot,
                                             SceneBundleValidationSource candidate_source,
                                             SceneBundleVerifyOptions verify_options,
                                             SceneBundleDiffOptions diff_options);

    void CancelActiveJob();

    // Cancels any running job and discards any queued/completed results from earlier generations.
    void InvalidatePendingResults();

    [[nodiscard]] SceneBundleAsyncStatus GetStatus() const;

    std::optional<SceneBundleAsyncResult> PollCompletedResult();

    bool WaitForIdleForTesting(std::chrono::milliseconds timeout = std::chrono::milliseconds(10000));

private:
    struct PendingJob {
        std::uint64_t job_id{0};
        SceneBundleAsyncJobKind kind{SceneBundleAsyncJobKind::None};
        std::shared_ptr<std::atomic<bool>> cancel_flag;

        // VerifyBundle / PreviewOverwriteDiff
        std::string bundle_dir;
        SceneBundleVerifyOptions verify_options;

        // DiffBundles / PreviewOverwriteDiff
        std::string before_dir;
        std::string after_dir;
        SceneBundleDiffOptions diff_options;
        SceneBundleDescriptorSnapshot candidate_snapshot;
        SceneBundleValidationSource candidate_source{SceneBundleValidationSource::None};
    };

    void WorkerLoop();
    std::uint64_t EnqueueJob(PendingJob job);

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    bool stop_{false};
    bool worker_busy_{false};
    std::uint64_t next_job_id_{1};
    std::uint64_t min_accepted_job_id_{1};
    std::uint64_t active_job_id_{0};
    SceneBundleAsyncJobKind active_kind_{SceneBundleAsyncJobKind::None};
    std::shared_ptr<std::atomic<bool>> active_cancel_flag_;
    SceneBundleProgressInfo active_progress_;
    std::optional<PendingJob> pending_job_;
    std::optional<SceneBundleAsyncResult> completed_result_;
    std::thread worker_;
};

} // namespace gobot
