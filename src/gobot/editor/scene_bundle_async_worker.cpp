/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/scene_bundle_async_worker.hpp"

#include <filesystem>
#include <utility>

namespace gobot {

const char* ToString(SceneBundleValidationSource source) noexcept {
    switch (source) {
        case SceneBundleValidationSource::None: return "none";
        case SceneBundleValidationSource::LiveScene: return "live_scene";
        case SceneBundleValidationSource::SavedScene: return "saved_scene";
        case SceneBundleValidationSource::ExportedBundle: return "exported_bundle";
    }
    return "none";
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
    } else if (pending_job_.has_value()) {
        status.job_id = pending_job_->job_id;
        status.kind = pending_job_->kind;
        status.progress.stage = "queued";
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
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            worker_busy_ = false;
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
