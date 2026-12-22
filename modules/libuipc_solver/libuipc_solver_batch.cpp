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

IpcBatchShardDiagnostics ToShardDiagnostics(const SolverDiagnostics& value) {
    IpcBatchShardDiagnostics out;
    out.frame = static_cast<std::uint64_t>(value.frame);
    out.stage = static_cast<IpcSolverPipelineStage>(value.stage);
    out.failure_kind = static_cast<IpcSolverFailureKind>(value.failure_kind);
    out.newton_iterations = static_cast<std::uint32_t>(value.newton_iterations);
    out.line_search_iterations_total =
            static_cast<std::uint32_t>(value.line_search_iterations_total);
    out.line_search_iterations_max =
            static_cast<std::uint32_t>(value.line_search_iterations_max);
    out.pcg_iterations_total =
            static_cast<std::uint32_t>(value.pcg_iterations_total);
    out.pcg_iterations_max =
            static_cast<std::uint32_t>(value.pcg_iterations_max);
    out.pcg_iterations_last =
            static_cast<std::uint32_t>(value.pcg_iterations_last);
    out.pcg_relative_residual = value.pcg_relative_residual;
    out.minimum_step_length = value.minimum_step_length;
    out.newton_converged = value.newton_converged;
    out.linear_system_converged = value.linear_system_converged;
    out.strict_mode = value.strict_mode;
    out.recovered = value.recovered;
    out.failure_message = value.failure_message;
    return out;
}

class SessionShardEndpoint final : public IpcBatchShardEndpoint {
public:
    explicit SessionShardEndpoint(Session* session) : session_(session) {}

    void StepDevice(std::uint32_t steps) override {
        session_->StepDevice(steps);
    }
    void ResetDevice() override { session_->ResetDevice(); }
    void CaptureDeviceCheckpoint() override {
        session_->CaptureDeviceCheckpoint();
    }
    void RewindDeviceCheckpoint() override {
        session_->RewindDeviceCheckpoint();
    }
    void CommitDeviceCheckpoint() override {
        session_->CommitDeviceCheckpoint();
    }
    void SetOutputFlags(std::uint32_t output_flags) override {
        session_->SetOutputFlags(output_flags);
    }
    void RefreshOutputs(std::uint32_t output_flags) override {
        session_->RefreshOutputs(output_flags);
    }
    void SetRuntimeOptions(
            const IpcBatchSolverRuntimeOptions& options) override {
        session_->SetRuntimeOptions(options);
    }
    bool IsValid() const override { return session_->IsValid(); }
    IpcBatchShardDiagnostics GetSolverDiagnostics() const override {
        return ToShardDiagnostics(session_->GetSolverDiagnostics());
    }

private:
    Session* session_{nullptr};
};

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
    ValidateOutputFlags(config.output_flags);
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
                config.output_flags));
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
    shard_endpoints_.reserve(shards_.size());
    std::vector<IpcBatchShardEndpoint*> raw_endpoints;
    raw_endpoints.reserve(shards_.size());
    for (const auto& shard : shards_) {
        shard_endpoints_.push_back(
                std::make_unique<SessionShardEndpoint>(shard.get()));
        raw_endpoints.push_back(shard_endpoints_.back().get());
    }
    coordinator_.Initialize(
            std::move(raw_endpoints),
            IpcBatchSolverRuntimeOptions{
                    config.newton_max_iterations,
                    config.line_search_max_iterations,
                    config.linear_system_tolerance_rate,
                    config.strict_convergence},
            config.output_flags);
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
    coordinator_.Step(steps);
    for (const auto& shard : shards_) {
        last_target_staging_latency_ms_ +=
                shard->LastTargetStagingLatencyMs();
        last_ipc_advance_latency_ms_ +=
                shard->LastIpcAdvanceLatencyMs();
        last_reaction_export_latency_ms_ +=
                shard->LastReactionExportLatencyMs();
        last_state_sync_latency_ms_ +=
                shard->LastStateSyncLatencyMs();
    }
    last_step_latency_ms_ = ElapsedMilliseconds(start);
}

void BatchSession::Reset() {
    if (!buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    coordinator_.Reset();
}

void BatchSession::ResetShards(std::span<const std::size_t> shard_indices) {
    if (!buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    coordinator_.ResetShards(shard_indices);
}

void BatchSession::FillShardDiagnostics(
        std::size_t shard_index,
        IpcBatchSolverShardDiagnostics* diagnostics) const {
    if (diagnostics == nullptr) {
        throw std::runtime_error(
                "libuipc batch shard diagnostics output is null");
    }
    if (shard_index >= shards_.size()) {
        throw std::out_of_range("libuipc batch shard index is out of range");
    }
    const auto& record = coordinator_.ShardState(shard_index);
    const IpcBatchShardDiagnostics& solver = record.diagnostics;
    IpcBatchSolverShardDiagnostics result;
    result.shard_index = shard_index;
    result.frame = record.frame;
    result.deformable_contact_force_frame =
            shards_[shard_index]->DeformableContactForceFrame();
    result.status = record.status;
    result.failure_scope = record.failure_scope;
    result.solver_stage = solver.stage;
    result.solver_failure = solver.failure_kind;
    result.newton_iterations = solver.newton_iterations;
    result.line_search_iterations_total = solver.line_search_iterations_total;
    result.line_search_iterations_max = solver.line_search_iterations_max;
    result.pcg_iterations_total = solver.pcg_iterations_total;
    result.pcg_iterations_max = solver.pcg_iterations_max;
    result.pcg_iterations_last = solver.pcg_iterations_last;
    result.pcg_relative_residual = solver.pcg_relative_residual;
    result.minimum_step_length = solver.minimum_step_length;
    result.solver_failure_message = solver.failure_message.c_str();
    result.newton_converged = solver.newton_converged;
    result.linear_system_converged = solver.linear_system_converged;
    result.strict_convergence = solver.strict_mode;
    result.recovered = solver.recovered;
    result.outputs_exported = record.outputs_exported;
    result.valid = coordinator_.IsShardValid(shard_index);
    *diagnostics = result;
}

void BatchSession::CaptureCheckpoint() {
    if (!buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    const auto start = SteadyClock::now();
    coordinator_.CaptureCheckpoint();
    last_checkpoint_latency_ms_ = ElapsedMilliseconds(start);
}

void BatchSession::RewindCheckpoint() {
    if (!buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    const auto start = SteadyClock::now();
    coordinator_.RewindCheckpoint();
    last_checkpoint_latency_ms_ = ElapsedMilliseconds(start);
}

void BatchSession::CommitCheckpoint() {
    if (!buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    const auto start = SteadyClock::now();
    coordinator_.CommitCheckpoint();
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
    coordinator_.SetOutputFlags(output_flags);
}

void BatchSession::RefreshOutputs(std::uint32_t output_flags) {
    if (!buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    last_reaction_export_latency_ms_ = 0.0;
    last_state_sync_latency_ms_ = 0.0;
    coordinator_.RefreshOutputs(output_flags);
    for (const auto& shard : shards_) {
        last_reaction_export_latency_ms_ +=
                shard->LastReactionExportLatencyMs();
        last_state_sync_latency_ms_ +=
                shard->LastStateSyncLatencyMs();
    }
}

void BatchSession::SetRuntimeOptions(
        const IpcBatchSolverRuntimeOptions& options) {
    coordinator_.SetRuntimeOptions(options);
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
    return coordinator_.IsValid();
}

}  // namespace gobot::libuipc_solver
