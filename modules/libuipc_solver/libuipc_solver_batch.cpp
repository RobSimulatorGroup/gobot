/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "libuipc_solver_batch.hpp"

#include <uipc/common/timer.h>

#include <cuda_runtime_api.h>
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gobot::libuipc_solver {
namespace {

using uipc::core::SolverDiagnostics;

IpcSolverDeviceBufferView OffsetDeviceBuffer(
        IpcSolverDeviceBufferView buffer,
        std::size_t scalar_offset,
        std::size_t local_environment_count) {
    if (buffer.data != nullptr) {
        buffer.data = static_cast<double*>(buffer.data) + scalar_offset;
    }
    if (buffer.rank != 0) {
        buffer.shape[0] = local_environment_count;
    }
    return buffer;
}

// The SDK timer state is thread-local. Only explicitly profiled steps enable
// synchronized scopes; ordinary execution retains its existing stream behavior.
class StageProfileScope final {
public:
    StageProfileScope(bool enabled, std::string& output) : output_(output) {
        output_.clear();
        if (!enabled) return;
        previous_ = uipc::GlobalTimer::current();
        previously_enabled_ = uipc::Timer::enabled();
        timer_ = std::make_unique<uipc::GlobalTimer>("Gobot IPC batch step");
        timer_->set_as_current();
        uipc::Timer::enable_all();
    }
    ~StageProfileScope() {
        if (!timer_) return;
        // Never replace a solver exception with a reporting error.
        try { output_ = timer_->report_merged_as_json().dump(); } catch (...) {}
        previous_->set_as_current();
        if (!previously_enabled_) uipc::Timer::disable_all();
    }

private:
    std::string& output_;
    uipc::GlobalTimer* previous_{nullptr};
    std::unique_ptr<uipc::GlobalTimer> timer_;
    bool previously_enabled_{false};
};

}  // namespace

BatchSession::BatchSession(const IpcSolverArtifactView& artifact,
                           const IpcBatchSolverModuleConfig& config)
    : environment_count_(config.environment_count),
      environments_per_shard_(config.environments_per_shard),
      device_index_(config.solver.device_index),
      contact_constitution_(
              config.contact_constitution != nullptr
                      ? config.contact_constitution
                      : ""),
      output_flags_(config.output_flags),
      enable_stage_profiling_(config.enable_stage_profiling),
      workspace_suffix_(MakeBatchWorkspaceSuffix()) {
    if (environment_count_ == 0 || environments_per_shard_ == 0 ||
        environment_count_ % environments_per_shard_ != 0) {
        throw std::runtime_error(
                "libuipc batch environment count must be a positive "
                "multiple of environments_per_shard");
    }
    if (!config.external_affine_proxies) {
        throw std::runtime_error(
                "libuipc batch v5 requires external affine proxies");
    }
    ValidateOutputFlags(output_flags_);
    const std::filesystem::path workspace_root =
            config.solver.workspace != nullptr &&
                            config.solver.workspace[0] != '\0'
                    ? std::filesystem::path(config.solver.workspace)
                    : std::filesystem::temp_directory_path() /
                              "gobot-libuipc";
    std::error_code workspace_error;
    std::filesystem::create_directories(workspace_root, workspace_error);
    if (workspace_error) {
        throw std::runtime_error(
                "cannot create libuipc batch workspace root '" +
                workspace_root.string() + "': " +
                workspace_error.message());
    }
    workspace_lease_.path = workspace_root / workspace_suffix_;
    const bool workspace_created = std::filesystem::create_directory(
            workspace_lease_.path, workspace_error);
    if (workspace_error || !workspace_created) {
        throw std::runtime_error(
                "cannot create an exclusive libuipc batch workspace '" +
                workspace_lease_.path.string() + "'" +
                (workspace_error ? ": " + workspace_error.message() : ""));
    }
    workspace_lease_.owned = true;
    const std::size_t shard_count =
            environment_count_ / environments_per_shard_;
    shards_.reserve(shard_count);
    for (std::size_t shard = 0; shard < shard_count; ++shard) {
        shards_.push_back(std::make_unique<Session>(
                artifact, config.solver, environments_per_shard_, true,
                (std::filesystem::path(workspace_suffix_) /
                 fmt::format("shard_{}", shard))
                        .string(),
                contact_constitution_, config.al_ipc_mu_scale_fem,
                config.al_ipc_mu_scale_abd,
                config.al_ipc_toi_threshold,
                config.al_ipc_alpha_lower_bound,
                config.al_ipc_decay_factor,
                config.newton_max_iterations,
                config.line_search_max_iterations,
                config.linear_system_tolerance_rate,
                config.strict_convergence,
                output_flags_));
    }
    const auto& first_deformables = shards_.front()->DeformableBodies();
    const auto& first_affines = shards_.front()->AffineBodies();
    static_collider_count_per_environment_ =
            shards_.front()->StaticColliderCountPerEnvironment();
    deformable_bodies_ = first_deformables;
    affine_bodies_ = first_affines;
    for (const auto& shard : shards_) {
        if (shard->DeformableBodies().size() !=
                    deformable_bodies_.size() ||
            shard->AffineBodies().size() != affine_bodies_.size() ||
            shard->StaticColliderCountPerEnvironment() !=
                    static_collider_count_per_environment_) {
            throw std::runtime_error(
                    "libuipc batch shards produced inconsistent layouts");
        }
    }
    for (const BodyRecord& body : deformable_bodies_) {
        deformable_vertex_count_per_environment_ += body.count;
    }
    UpdateSolverDiagnostics();
}

BatchSession::~BatchSession() {
    if (external_input_event_ != nullptr) {
        cudaSetDevice(static_cast<int>(device_index_));
        cudaEventDestroy(external_input_event_);
    }
}

void BatchSession::SetExecutionContext(
        const IpcBatchSolverExecutionContext& context) {
    RequireCudaStatus(cudaSetDevice(static_cast<int>(device_index_)),
                "selecting the libuipc batch CUDA device");
    if (context.cuda_stream != 0) {
        if (external_input_event_ == nullptr) {
            RequireCudaStatus(cudaEventCreateWithFlags(
                                &external_input_event_,
                                cudaEventDisableTiming),
                        "creating the libuipc input-ready event");
        }
        auto stream = reinterpret_cast<cudaStream_t>(context.cuda_stream);
        RequireCudaStatus(cudaEventRecord(external_input_event_, stream),
                    "recording the libuipc input-ready event");
        RequireCudaStatus(cudaStreamWaitEvent(nullptr, external_input_event_, 0),
                    "waiting for libuipc device inputs");
    }
    cuda_stream_interop_ = true;
}

void BatchSession::BindDeviceBuffers(
        const IpcBatchSolverModuleBuffers& buffers) {
    const std::size_t vertices =
            deformable_vertex_count_per_environment_;
    const std::size_t affines = affine_bodies_.size();
    for (std::size_t shard = 0; shard < shards_.size(); ++shard) {
        const std::size_t environment_offset =
                shard * environments_per_shard_;
        IpcBatchSolverModuleBuffers local = buffers;
        local.deformable_positions = OffsetDeviceBuffer(
                buffers.deformable_positions,
                environment_offset * vertices * 3,
                environments_per_shard_);
        local.deformable_velocities = OffsetDeviceBuffer(
                buffers.deformable_velocities,
                environment_offset * vertices * 3,
                environments_per_shard_);
        local.deformable_external_forces = OffsetDeviceBuffer(
                buffers.deformable_external_forces,
                environment_offset * vertices * 3,
                environments_per_shard_);
        local.deformable_contact_forces = OffsetDeviceBuffer(
                buffers.deformable_contact_forces,
                environment_offset * vertices * 3,
                environments_per_shard_);
        local.affine_targets = OffsetDeviceBuffer(
                buffers.affine_targets,
                environment_offset * affines * 16,
                environments_per_shard_);
        local.affine_target_twists = OffsetDeviceBuffer(
                buffers.affine_target_twists,
                environment_offset * affines * 6,
                environments_per_shard_);
        local.affine_transforms = OffsetDeviceBuffer(
                buffers.affine_transforms,
                environment_offset * affines * 16,
                environments_per_shard_);
        local.affine_contact_wrenches = OffsetDeviceBuffer(
                buffers.affine_contact_wrenches,
                environment_offset * affines * 6,
                environments_per_shard_);
        shards_[shard]->BindDeviceBuffers(local);
    }
    buffers_bound_ = true;
}

void BatchSession::Step(std::uint32_t steps) {
    if (!buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    StageProfileScope profile(enable_stage_profiling_, last_stage_profile_json_);
    const auto start = SteadyClock::now();
    last_target_staging_latency_ms_ = 0.0;
    last_ipc_advance_latency_ms_ = 0.0;
    last_reaction_export_latency_ms_ = 0.0;
    last_state_sync_latency_ms_ = 0.0;
    failing_shard_index_ = static_cast<std::size_t>(-1);
    for (std::size_t index = 0; index < shards_.size(); ++index) {
        const auto& shard = shards_[index];
        try {
            shard->StepDevice(steps);
        } catch (...) {
            failing_shard_index_ = index;
            UpdateSolverDiagnostics();
            throw;
        }
        last_target_staging_latency_ms_ +=
                shard->LastTargetStagingLatencyMs();
        last_ipc_advance_latency_ms_ +=
                shard->LastIpcAdvanceLatencyMs();
        last_reaction_export_latency_ms_ +=
                shard->LastReactionExportLatencyMs();
        last_state_sync_latency_ms_ +=
                shard->LastStateSyncLatencyMs();
    }
    frame_ += steps;
    last_step_latency_ms_ = ElapsedMilliseconds(start);
    UpdateSolverDiagnostics();
}

void BatchSession::Reset() {
    if (!buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    for (const auto& shard : shards_) {
        shard->ResetDevice();
    }
    frame_ = 0;
    checkpoint_frame_.reset();
    failing_shard_index_ = static_cast<std::size_t>(-1);
    UpdateSolverDiagnostics();
}

void BatchSession::CaptureCheckpoint() {
    if (!buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    if (checkpoint_frame_.has_value()) {
        throw std::runtime_error(
                "libuipc batch checkpoint slot is already active");
    }
    const auto start = SteadyClock::now();
    for (const auto& shard : shards_) {
        shard->CaptureDeviceCheckpoint();
    }
    checkpoint_frame_ = frame_;
    last_checkpoint_latency_ms_ = ElapsedMilliseconds(start);
}

void BatchSession::RewindCheckpoint() {
    if (!checkpoint_frame_.has_value()) {
        throw std::runtime_error(
                "libuipc batch checkpoint slot is not active");
    }
    const auto start = SteadyClock::now();
    for (const auto& shard : shards_) {
        shard->RewindDeviceCheckpoint();
    }
    frame_ = *checkpoint_frame_;
    last_checkpoint_latency_ms_ = ElapsedMilliseconds(start);
    UpdateSolverDiagnostics();
}

void BatchSession::CommitCheckpoint() {
    if (!checkpoint_frame_.has_value()) {
        throw std::runtime_error(
                "libuipc batch checkpoint slot is not active");
    }
    const auto start = SteadyClock::now();
    for (const auto& shard : shards_) {
        shard->CommitDeviceCheckpoint();
    }
    checkpoint_frame_.reset();
    last_checkpoint_latency_ms_ = ElapsedMilliseconds(start);
}

void BatchSession::Synchronize() {
    for (const auto& shard : shards_) {
        shard->SynchronizeDevice();
    }
    RequireCudaStatus(cudaDeviceSynchronize(),
                "synchronizing libuipc batch shards");
}

void BatchSession::SetOutputFlags(std::uint32_t output_flags) {
    ValidateOutputFlags(output_flags);
    for (const auto& shard : shards_) {
        shard->SetOutputFlags(output_flags);
    }
    output_flags_ = output_flags;
}

void BatchSession::RefreshOutputs(std::uint32_t output_flags) {
    ValidateOutputFlags(output_flags);
    if (output_flags == IpcBatchSolverOutputNone) {
        throw std::runtime_error(
                "libuipc batch refresh output flags are empty");
    }
    last_reaction_export_latency_ms_ = 0.0;
    last_state_sync_latency_ms_ = 0.0;
    for (const auto& shard : shards_) {
        shard->RefreshOutputs(output_flags);
        last_reaction_export_latency_ms_ +=
                shard->LastReactionExportLatencyMs();
        last_state_sync_latency_ms_ +=
                shard->LastStateSyncLatencyMs();
    }
}

void BatchSession::SetRuntimeOptions(
        const IpcBatchSolverRuntimeOptions& options) {
    if (options.newton_max_iterations == 0 ||
        options.line_search_max_iterations == 0 ||
        !std::isfinite(options.linear_system_tolerance_rate) ||
        options.linear_system_tolerance_rate <= 0.0) {
        throw std::runtime_error(
                "libuipc runtime solver options are invalid");
    }
    for (const auto& shard : shards_) {
        shard->SetRuntimeOptions(options);
    }
    UpdateSolverDiagnostics();
}

std::uint64_t BatchSession::DeformableContactForceFrame() const {
    if (shards_.empty()) {
        return 0;
    }
    return std::ranges::min(
            shards_ | std::views::transform([](const auto& shard) {
                return shard->DeformableContactForceFrame();
            }));
}

bool BatchSession::DeviceNativeCoupling() const {
    return std::ranges::all_of(shards_, [](const auto& shard) {
        return shard->DeviceNativeCoupling();
    });
}

std::size_t BatchSession::DeviceWorkspaceAllocationCount() const {
    std::size_t result = 0;
    for (const auto& shard : shards_) {
        result += shard->DeviceWorkspaceAllocationCount();
    }
    return result;
}

bool BatchSession::ExactContactWrench() const {
    return !shards_.empty() && shards_.front()->ExactContactWrench();
}

bool BatchSession::IsValid() const {
    return std::ranges::all_of(
            shards_, [](const auto& shard) { return shard->IsValid(); });
}

void BatchSession::UpdateSolverDiagnostics() {
    if (shards_.empty()) {
        solver_diagnostics_ = {};
        return;
    }
    const std::size_t selected =
            failing_shard_index_ < shards_.size()
                    ? failing_shard_index_
                    : 0;
    solver_diagnostics_ = shards_[selected]->GetSolverDiagnostics();
    if (failing_shard_index_ < shards_.size()) {
        return;
    }
    for (std::size_t index = 1; index < shards_.size(); ++index) {
        const SolverDiagnostics current =
                shards_[index]->GetSolverDiagnostics();
        if (solver_diagnostics_.failure_kind ==
                    uipc::core::SolverFailureKind::None &&
            current.failure_kind !=
                    uipc::core::SolverFailureKind::None) {
            solver_diagnostics_.stage = current.stage;
            solver_diagnostics_.failure_kind = current.failure_kind;
            solver_diagnostics_.failure_message = current.failure_message;
        }
        solver_diagnostics_.newton_iterations = std::max(
                solver_diagnostics_.newton_iterations,
                current.newton_iterations);
        solver_diagnostics_.line_search_iterations_total = std::max(
                solver_diagnostics_.line_search_iterations_total,
                current.line_search_iterations_total);
        solver_diagnostics_.line_search_iterations_max = std::max(
                solver_diagnostics_.line_search_iterations_max,
                current.line_search_iterations_max);
        solver_diagnostics_.pcg_iterations_total = std::max(
                solver_diagnostics_.pcg_iterations_total,
                current.pcg_iterations_total);
        solver_diagnostics_.pcg_iterations_max = std::max(
                solver_diagnostics_.pcg_iterations_max,
                current.pcg_iterations_max);
        solver_diagnostics_.pcg_iterations_last = std::max(
                solver_diagnostics_.pcg_iterations_last,
                current.pcg_iterations_last);
        solver_diagnostics_.pcg_relative_residual = std::max(
                solver_diagnostics_.pcg_relative_residual,
                current.pcg_relative_residual);
        solver_diagnostics_.minimum_step_length = std::min(
                solver_diagnostics_.minimum_step_length,
                current.minimum_step_length);
        solver_diagnostics_.newton_converged =
                solver_diagnostics_.newton_converged &&
                current.newton_converged;
        solver_diagnostics_.linear_system_converged =
                solver_diagnostics_.linear_system_converged &&
                current.linear_system_converged;
        solver_diagnostics_.strict_mode =
                solver_diagnostics_.strict_mode && current.strict_mode;
        solver_diagnostics_.recovered =
                solver_diagnostics_.recovered && current.recovered;
    }
}

}  // namespace gobot::libuipc_solver
