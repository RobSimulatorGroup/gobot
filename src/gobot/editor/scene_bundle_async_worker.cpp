/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/scene_bundle_async_worker.hpp"

#include <filesystem>
#include <utility>

#include "gobot/core/config/project_setting.hpp"

namespace gobot {
namespace {

std::mutex g_export_test_hooks_mutex;
std::function<void(const std::string&)> g_export_before_stage_hook;
std::function<void(const std::string&)> g_export_post_write_before_verify_hook;

bool SourceSceneDiffers(const std::string& a, const std::string& b) {
    return (a != b) && !(a.empty() && b.empty());
}

} // namespace

const char* ToString(SceneBundleValidationSource source) noexcept {
    switch (source) {
        case SceneBundleValidationSource::None: return "none";
        case SceneBundleValidationSource::LiveScene: return "live_scene";
        case SceneBundleValidationSource::SavedScene: return "saved_scene";
        case SceneBundleValidationSource::ExportedBundle: return "exported_bundle";
    }
    return "none";
}

const char* ToString(EditorSceneBundleExportOutcome outcome) noexcept {
    switch (outcome) {
        case EditorSceneBundleExportOutcome::Failed: return "failed";
        case EditorSceneBundleExportOutcome::SucceededVerified: return "succeeded_verified";
        case EditorSceneBundleExportOutcome::ExportedButStale: return "exported_but_stale";
        case EditorSceneBundleExportOutcome::ExportedButVerifyFailed: return "exported_but_verify_failed";
        case EditorSceneBundleExportOutcome::Cancelled: return "cancelled";
    }
    return "failed";
}

void SetSceneBundleExportBeforeStageHookForTesting(
        std::function<void(const std::string& output_dir)> hook) {
    std::lock_guard<std::mutex> lock(g_export_test_hooks_mutex);
    g_export_before_stage_hook = std::move(hook);
}

void SetSceneBundleExportPostWriteBeforeVerifyHookForTesting(
        std::function<void(const std::string& output_dir)> hook) {
    std::lock_guard<std::mutex> lock(g_export_test_hooks_mutex);
    g_export_post_write_before_verify_hook = std::move(hook);
}

EditorSceneBundleExportResult ExecuteSceneBundleDiskExportJob(
        SceneBundleExportDiskJob job,
        const SceneBundleProgressCallback& progress_callback,
        const SceneBundleCancelCheck& is_cancelled,
        const std::function<void(bool)>& on_publish_phase_changed) {
    EditorSceneBundleExportResult result;
    result.dirty_state = std::move(job.dirty_state);
    result.export_report.output_dir = job.output_dir;
    result.export_report.build_real_precision = ReadOnlySceneExtractor::GetBuildRealPrecision();
    result.export_report.allow_f32_preview = !ReadOnlySceneExtractor::IsDoublePrecisionBuild();

    auto fail = [&](std::string code, std::string msg) -> EditorSceneBundleExportResult {
        result.ok = false;
        result.outcome = EditorSceneBundleExportOutcome::Failed;
        result.error_code = std::move(code);
        result.error = std::move(msg);
        return result;
    };
    auto cancel_before_publish = [&]() -> EditorSceneBundleExportResult {
        result.ok = false;
        result.bundle_written = false;
        result.cancelled = true;
        result.outcome = EditorSceneBundleExportOutcome::Cancelled;
        result.error_code = "cancelled";
        result.error = "Scene Bundle export cancelled before publication.";
        return result;
    };
    auto cancelled_now = [&]() -> bool {
        return is_cancelled && is_cancelled();
    };

    if (cancelled_now()) {
        return cancel_before_publish();
    }
    if (!job.extracted.ok) {
        return fail(ToString(job.extracted.error_code),
                    job.extracted.error.empty() ? "Scene extraction failed before disk export."
                                                : job.extracted.error);
    }
    if (job.output_dir.empty()) {
        return fail("invalid_argument", "Output Scene Bundle directory must not be empty.");
    }

    // Step 1: Pre-overwrite target check, SHA-256 snapshot capture, and cross-source-scene identity guard.
    bool has_before_snapshot = false;
    SceneBundleDescriptorSnapshot before_snapshot;
    {
        std::error_code ec;
        const std::filesystem::path target_path(job.output_dir);
        const auto target_st = std::filesystem::symlink_status(target_path, ec);
        if (!ec && target_st.type() == std::filesystem::file_type::directory) {
            auto dir_it = std::filesystem::directory_iterator(target_path, ec);
            if (!ec && dir_it != std::filesystem::directory_iterator()) {
                if (!job.write_options.overwrite_existing) {
                    return fail("io_error",
                                "Bundle output directory '" + job.output_dir +
                                "' is not empty; refusing to overwrite existing contents without explicit "
                                "overwrite_existing=true (--overwrite).");
                }
                if (progress_callback) {
                    progress_callback(SceneBundleProgressInfo{"pre_overwrite_snapshot", 0, 0, job.output_dir});
                }
                SceneBundleVerifyOptions pre_verify;
                pre_verify.require_double_precision = job.export_options.require_double_precision;
                pre_verify.verify_sha256 = true;
                pre_verify.progress_callback = progress_callback;
                pre_verify.is_cancelled = is_cancelled;

                SceneBundleVerifyReport pre_verify_report;
                has_before_snapshot = SceneBundleWorkflow::CaptureVerifiedBundleSnapshot(
                        job.output_dir, pre_verify, &before_snapshot, &pre_verify_report);
                if (!has_before_snapshot && pre_verify_report.error_code == "precision_mismatch") {
                    // Existing bundle is a valid f32 preview bundle being overwritten by an f64 export:
                    // still verify cryptographic integrity and source-scene identity.
                    pre_verify.require_double_precision = false;
                    has_before_snapshot = SceneBundleWorkflow::CaptureVerifiedBundleSnapshot(
                            job.output_dir, pre_verify, &before_snapshot, &pre_verify_report);
                }
                if (pre_verify_report.error_code == "cancelled" || cancelled_now()) {
                    return cancel_before_publish();
                }
                if (!has_before_snapshot) {
                    return fail("io_error",
                                "Refusing to overwrite non-bundle or modified directory '" + job.output_dir +
                                "': " + pre_verify_report.error);
                }

                const std::string& existing_src = before_snapshot.source_scene_path;
                const std::string& target_src = job.extracted.descriptor.provenance.source_scene_path;
                if (SourceSceneDiffers(existing_src, target_src)) {
                    result.existing_bundle_source_scene_path = existing_src;
                    result.target_source_scene_path = target_src;
                    if (!job.allow_cross_source_scene_overwrite) {
                        result.blocked_by_cross_source_scene_overwrite = true;
                        return fail("cross_source_scene_overwrite",
                                    "Refusing to overwrite bundle exported from '" +
                                    (existing_src.empty() ? std::string("[unsaved]") : existing_src) +
                                    "' with a different source scene '" +
                                    (target_src.empty() ? std::string("[unsaved]") : target_src) +
                                    "'. Inspect Pre-Overwrite Diff and explicitly confirm cross-source overwrite if intended.");
                    }
                }
            }
        }
    }

    if (cancelled_now()) {
        return cancel_before_publish();
    }

    // Step 2: Hash full transitive scene + external resource provenance off the UI thread.
    if (!job.dependency_provenance_populated && !job.source_scene_path.empty()) {
        std::unique_ptr<ProjectSettings> scoped_settings;
        std::unique_ptr<ProjectSettings::Scope> scoped_guard;
        if (!job.project_dir.empty()) {
            scoped_settings = std::make_unique<ProjectSettings>(/*register_singleton=*/false);
            if (!scoped_settings->SetProjectPath(job.project_dir)) {
                return fail("invalid_argument",
                            "Failed to initialize project settings for '" + job.project_dir + "'.");
            }
            scoped_guard = std::make_unique<ProjectSettings::Scope>(scoped_settings.get());
        }
        SceneDependencyClosure closure;
        ReadOnlySceneExportErrorCode audit_code = ReadOnlySceneExportErrorCode::Ok;
        std::string audit_error;
        if (!ReadOnlySceneExtractor::CollectSceneDependencyClosureWithProgress(
                    job.source_scene_path,
                    &closure,
                    progress_callback,
                    is_cancelled,
                    &audit_code,
                    &audit_error)) {
            if (audit_code == ReadOnlySceneExportErrorCode::Cancelled || cancelled_now()) {
                return cancel_before_publish();
            }
            return fail(ToString(audit_code), audit_error);
        }
        job.extracted.descriptor.provenance.referenced_scenes = std::move(closure.referenced_scenes);
        job.extracted.descriptor.provenance.referenced_resources = std::move(closure.referenced_resources);
    }

    {
        std::function<void(const std::string&)> before_stage_hook;
        {
            std::lock_guard<std::mutex> lock(g_export_test_hooks_mutex);
            before_stage_hook = g_export_before_stage_hook;
        }
        if (before_stage_hook) {
            before_stage_hook(job.output_dir);
        }
    }

    if (cancelled_now()) {
        return cancel_before_publish();
    }

    // Step 3: Stage, re-verify staged SHA-256, and atomically publish with publish-stage protection.
    ReadOnlySceneBundleWriteOptions write_opts = job.write_options;
    write_opts.progress_callback = progress_callback;
    write_opts.is_cancelled = is_cancelled;
    write_opts.on_publish_phase_changed = on_publish_phase_changed;

    std::string write_err;
    bool write_cancelled = false;
    if (!ReadOnlySceneExtractor::WriteBundle(
                job.extracted, job.output_dir, &write_err, write_opts, &write_cancelled)) {
        if (write_cancelled) {
            return cancel_before_publish();
        }
        result.export_report.ok = false;
        result.export_report.error_code = ReadOnlySceneExportErrorCode::IoError;
        result.export_report.error = write_err;
        result.export_report.extracted = std::move(job.extracted);
        return fail("io_error", write_err.empty() ? "Scene Bundle export failed." : write_err);
    }

    // Bundle has been atomically published on disk. Preserve files even if subsequent verify fails!
    result.bundle_written = true;
    {
        const ReadOnlySceneDescriptor& d = job.extracted.descriptor;
        const std::string desc_text = ReadOnlySceneExtractor::ToJson(d).dump(2) + "\n";
        result.export_report.ok = true;
        result.export_report.error_code = ReadOnlySceneExportErrorCode::Ok;
        result.export_report.schema_version = d.schema_version;
        result.export_report.build_real_precision = d.provenance.build_real_precision;
        result.export_report.allow_f32_preview = d.provenance.allow_f32_preview;
        result.export_report.source_scene_path = d.provenance.source_scene_path;
        result.export_report.descriptor_sha256 = ReadOnlySceneExtractor::ComputeSha256Hex(desc_text);
        result.export_report.output_dir = job.output_dir;
        result.export_report.robot_count = d.robots.size();
        result.export_report.camera_count = d.cameras.size();
        result.export_report.loose_collision_shape_count = d.loose_collision_shapes.size();
        result.export_report.referenced_scene_count = d.provenance.referenced_scenes.size();
        result.export_report.referenced_resource_count = d.provenance.referenced_resources.size();
        result.export_report.has_compiled_mujoco_artifact = d.compiled_physics_artifact.has_value();
        result.export_report.extracted = std::move(job.extracted);
    }

    {
        std::function<void(const std::string&)> post_write_hook;
        {
            std::lock_guard<std::mutex> lock(g_export_test_hooks_mutex);
            post_write_hook = g_export_post_write_before_verify_hook;
        }
        if (post_write_hook) {
            post_write_hook(job.output_dir);
        }
    }

    // Step 4: Post-export verification (strict 3-way outcome classification: Verified vs Stale vs VerifyFailed).
    if (job.verify_after_export) {
        SceneBundleVerifyOptions post_verify;
        post_verify.require_double_precision = job.export_options.require_double_precision;
        post_verify.verify_sha256 = true;
        post_verify.against_project_dir = job.project_dir;
        post_verify.progress_callback = progress_callback;
        post_verify.is_cancelled = is_cancelled;
        result.verify_report = SceneBundleWorkflow::VerifySceneBundle(job.output_dir, post_verify);
        result.has_verify_report = true;
        if (result.verify_report.error_code == "cancelled") {
            result.cancelled = true;
        }
    }

    // Step 5: Post-overwrite semantic diff (off UI thread).
    if (has_before_snapshot && job.diff_previous_bundle_on_overwrite && !cancelled_now()) {
        SceneBundleDescriptorSnapshot after_snapshot;
        after_snapshot.label = job.output_dir;
        after_snapshot.descriptor_json =
                ReadOnlySceneExtractor::ToJson(result.export_report.extracted.descriptor);
        after_snapshot.descriptor_sha256 = result.export_report.descriptor_sha256;
        after_snapshot.build_real_precision = result.export_report.build_real_precision;
        after_snapshot.allow_f32_preview = result.export_report.allow_f32_preview;
        after_snapshot.source_scene_path = result.export_report.source_scene_path;
        after_snapshot.has_compiled_mujoco_artifact = result.export_report.has_compiled_mujoco_artifact;

        SceneBundleDiffOptions diff_opts;
        diff_opts.require_double_precision =
                (!before_snapshot.allow_f32_preview) && job.export_options.require_double_precision;
        diff_opts.progress_callback = progress_callback;
        diff_opts.is_cancelled = is_cancelled;
        result.overwrite_diff = SceneBundleWorkflow::DiffSceneDescriptorSnapshots(
                before_snapshot, after_snapshot, diff_opts);
        if (result.overwrite_diff.ok) {
            result.overwrite_highlights = SceneBundleWorkflow::SummarizeDiffHighlights(result.overwrite_diff);
            result.has_overwrite_diff = true;
        }
    }

    // Step 6: Explicitly distinguish (1) SucceededVerified, (2) ExportedButStale, (3) ExportedButVerifyFailed.
    if (!job.verify_after_export || result.verify_report.ok) {
        result.outcome = EditorSceneBundleExportOutcome::SucceededVerified;
        result.ok = true;
        result.error_code = "ok";
        result.error.clear();
    } else if (result.verify_report.stale) {
        result.outcome = EditorSceneBundleExportOutcome::ExportedButStale;
        result.ok = false;
        result.error_code = "post_export_stale";
        result.error = "Bundle was written to '" + job.output_dir +
                       "' (files preserved on disk), but source assets changed before verification completed "
                       "(STALE — not ready for production): " +
                       result.verify_report.error;
    } else {
        result.outcome = EditorSceneBundleExportOutcome::ExportedButVerifyFailed;
        result.ok = false;
        result.error_code = (result.verify_report.error_code == "cancelled")
                                    ? "post_export_verify_cancelled"
                                    : "post_export_verify_failed";
        result.error = "Bundle was written to '" + job.output_dir +
                       "' (files preserved on disk), but post-export verification FAILED [" +
                       result.verify_report.error_code + "]: " + result.verify_report.error;
    }
    return result;
}

SceneBundleAsyncWorker::SceneBundleAsyncWorker() {
    worker_ = std::thread(&SceneBundleAsyncWorker::WorkerLoop, this);
}

SceneBundleAsyncWorker::~SceneBundleAsyncWorker() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        pending_job_.reset();
        if (active_cancel_flag_) {
            active_cancel_flag_->store(true, std::memory_order_relaxed);
        }
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

std::uint64_t SceneBundleAsyncWorker::EnqueueJob(PendingJob job) {
    std::uint64_t id = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        id = next_job_id_++;
        job.job_id = id;
        job.cancel_flag = std::make_shared<std::atomic<bool>>(false);
        if (active_cancel_flag_) {
            active_cancel_flag_->store(true, std::memory_order_relaxed);
        }
        // Only the latest submitted job is relevant to the UI.
        min_accepted_job_id_ = id;
        completed_result_.reset();
        pending_job_ = std::move(job);
    }
    cv_.notify_one();
    return id;
}

std::uint64_t SceneBundleAsyncWorker::SubmitVerifyBundle(std::string bundle_dir,
                                                         SceneBundleVerifyOptions options) {
    PendingJob job;
    job.kind = SceneBundleAsyncJobKind::VerifyBundle;
    job.bundle_dir = std::move(bundle_dir);
    job.verify_options = std::move(options);
    return EnqueueJob(std::move(job));
}

std::uint64_t SceneBundleAsyncWorker::SubmitDiffBundles(std::string before_dir,
                                                        std::string after_dir,
                                                        SceneBundleDiffOptions options) {
    PendingJob job;
    job.kind = SceneBundleAsyncJobKind::DiffBundles;
    job.before_dir = std::move(before_dir);
    job.after_dir = std::move(after_dir);
    job.diff_options = std::move(options);
    return EnqueueJob(std::move(job));
}

std::uint64_t SceneBundleAsyncWorker::SubmitPreviewOverwriteDiff(
        std::string existing_bundle_dir,
        SceneBundleDescriptorSnapshot candidate_snapshot,
        SceneBundleValidationSource candidate_source,
        SceneBundleVerifyOptions verify_options,
        SceneBundleDiffOptions diff_options) {
    PendingJob job;
    job.kind = SceneBundleAsyncJobKind::PreviewOverwriteDiff;
    job.bundle_dir = std::move(existing_bundle_dir);
    job.candidate_snapshot = std::move(candidate_snapshot);
    job.candidate_source = candidate_source;
    job.verify_options = std::move(verify_options);
    job.diff_options = std::move(diff_options);
    return EnqueueJob(std::move(job));
}

std::uint64_t SceneBundleAsyncWorker::SubmitExportBundle(SceneBundleExportDiskJob export_job) {
    PendingJob job;
    job.kind = SceneBundleAsyncJobKind::ExportBundle;
    job.export_job = std::move(export_job);
    return EnqueueJob(std::move(job));
}

void SceneBundleAsyncWorker::CancelActiveJob() {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_job_.reset();
    if (active_cancel_flag_) {
        active_cancel_flag_->store(true, std::memory_order_relaxed);
    }
}

void SceneBundleAsyncWorker::InvalidatePendingResults() {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_job_.reset();
    completed_result_.reset();
    min_accepted_job_id_ = next_job_id_;
    if (active_cancel_flag_) {
        active_cancel_flag_->store(true, std::memory_order_relaxed);
    }
}

SceneBundleAsyncStatus SceneBundleAsyncWorker::GetStatus() const {
    std::lock_guard<std::mutex> lock(mutex_);
    SceneBundleAsyncStatus status;
    status.running = worker_busy_ || pending_job_.has_value();
    if (worker_busy_) {
        status.job_id = active_job_id_;
        status.kind = active_kind_;
        status.progress = active_progress_;
        status.cancel_requested = active_cancel_flag_ && active_cancel_flag_->load(std::memory_order_relaxed);
        status.publish_in_progress = active_publish_in_progress_;
        status.cancellable = !active_publish_in_progress_;
    } else if (pending_job_.has_value()) {
        status.job_id = pending_job_->job_id;
        status.kind = pending_job_->kind;
        status.progress.stage = "queued";
        status.publish_in_progress = false;
        status.cancellable = true;
    }
    return status;
}

std::optional<SceneBundleAsyncResult> SceneBundleAsyncWorker::PollCompletedResult() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!completed_result_.has_value()) {
        return std::nullopt;
    }
    if (completed_result_->job_id < min_accepted_job_id_) {
        completed_result_.reset();
        return std::nullopt;
    }
    SceneBundleAsyncResult out = std::move(*completed_result_);
    completed_result_.reset();
    return out;
}

bool SceneBundleAsyncWorker::WaitForIdleForTesting(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return idle_cv_.wait_for(lock, timeout, [this]() {
        return !worker_busy_ && !pending_job_.has_value();
    });
}

void SceneBundleAsyncWorker::WorkerLoop() {
    for (;;) {
        PendingJob job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() { return stop_ || pending_job_.has_value(); });
            if (stop_) {
                return;
            }
            job = std::move(*pending_job_);
            pending_job_.reset();
            worker_busy_ = true;
            active_publish_in_progress_ = false;
            active_job_id_ = job.job_id;
            active_kind_ = job.kind;
            active_cancel_flag_ = job.cancel_flag;
            active_progress_ = SceneBundleProgressInfo{"starting", 0, 0, {}};
        }

        const auto cancel_flag = job.cancel_flag;
        auto is_cancelled = [cancel_flag]() -> bool {
            return cancel_flag->load(std::memory_order_relaxed);
        };
        auto update_progress = [this, job_id = job.job_id](const SceneBundleProgressInfo& info) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (active_job_id_ == job_id) {
                active_progress_ = info;
            }
        };
        auto on_publish_phase_changed = [this, job_id = job.job_id](bool in_publish) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (active_job_id_ == job_id) {
                active_publish_in_progress_ = in_publish;
            }
        };

        SceneBundleAsyncResult result;
        result.job_id = job.job_id;
        result.kind = job.kind;

        if (job.kind == SceneBundleAsyncJobKind::VerifyBundle) {
            job.verify_options.progress_callback = update_progress;
            job.verify_options.is_cancelled = is_cancelled;
            result.verify_report = SceneBundleWorkflow::VerifySceneBundle(job.bundle_dir, job.verify_options);
            result.cancelled = (result.verify_report.error_code == "cancelled") || is_cancelled();
        } else if (job.kind == SceneBundleAsyncJobKind::DiffBundles) {
            job.diff_options.progress_callback = update_progress;
            job.diff_options.is_cancelled = is_cancelled;
            result.diff_report = SceneBundleWorkflow::DiffSceneBundles(
                    job.before_dir, job.after_dir, job.diff_options);
            if (result.diff_report.ok) {
                result.diff_highlights = SceneBundleWorkflow::SummarizeDiffHighlights(result.diff_report);
            }
            result.cancelled = (result.diff_report.error_code == "cancelled") || is_cancelled();
        } else if (job.kind == SceneBundleAsyncJobKind::PreviewOverwriteDiff) {
            EditorPreOverwriteDiffResult preview;
            preview.target_bundle_dir = job.bundle_dir;
            preview.candidate_source = job.candidate_source;
            std::error_code ec;
            preview.target_exists = !job.bundle_dir.empty() && std::filesystem::exists(job.bundle_dir, ec) && !ec;
            if (!preview.target_exists) {
                preview.ok = false;
                preview.error_code = "missing_target";
                preview.error = "Target output directory does not exist yet; nothing will be overwritten.";
            } else {
                job.verify_options.progress_callback = update_progress;
                job.verify_options.is_cancelled = is_cancelled;
                SceneBundleDescriptorSnapshot before_snapshot;
                const bool captured = SceneBundleWorkflow::CaptureVerifiedBundleSnapshot(
                        job.bundle_dir,
                        job.verify_options,
                        &before_snapshot,
                        &preview.existing_bundle_verify);
                if (!captured) {
                    preview.ok = false;
                    preview.target_is_verified_bundle = false;
                    preview.error_code = preview.existing_bundle_verify.error_code;
                    preview.error = preview.existing_bundle_verify.error;
                    preview.cancelled = (preview.error_code == "cancelled") || is_cancelled();
                } else {
                    preview.target_is_verified_bundle = true;
                    preview.existing_source_scene_path = before_snapshot.source_scene_path;
                    preview.candidate_source_scene_path = job.candidate_snapshot.source_scene_path;
                    preview.cross_source_scene_overwrite =
                            SourceSceneDiffers(before_snapshot.source_scene_path,
                                               job.candidate_snapshot.source_scene_path);
                    job.diff_options.progress_callback = update_progress;
                    job.diff_options.is_cancelled = is_cancelled;
                    preview.diff_report = SceneBundleWorkflow::DiffSceneDescriptorSnapshots(
                            before_snapshot, job.candidate_snapshot, job.diff_options);
                    preview.cancelled = (preview.diff_report.error_code == "cancelled") || is_cancelled();
                    if (preview.diff_report.ok) {
                        preview.ok = true;
                        preview.error_code = "ok";
                        preview.highlights = SceneBundleWorkflow::SummarizeDiffHighlights(preview.diff_report);
                    } else {
                        preview.ok = false;
                        preview.error_code = preview.diff_report.error_code;
                        preview.error = preview.diff_report.error;
                    }
                }
            }
            result.cancelled = preview.cancelled;
            result.preview_diff_result = std::move(preview);
        } else if (job.kind == SceneBundleAsyncJobKind::ExportBundle) {
            result.export_result = ExecuteSceneBundleDiskExportJob(
                    std::move(job.export_job),
                    update_progress,
                    is_cancelled,
                    on_publish_phase_changed);
            // If bundle was already atomically published on disk before cancellation hit post-verify,
            // do NOT collapse the result to a generic pre-publish cancel; surface the exact state!
            result.cancelled = result.export_result.cancelled && !result.export_result.bundle_written;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            worker_busy_ = false;
            active_publish_in_progress_ = false;
            active_job_id_ = 0;
            active_kind_ = SceneBundleAsyncJobKind::None;
            active_cancel_flag_.reset();
            active_progress_ = {};
            if (result.job_id >= min_accepted_job_id_) {
                completed_result_ = std::move(result);
            }
        }
        idle_cv_.notify_all();
    }
}

} // namespace gobot
