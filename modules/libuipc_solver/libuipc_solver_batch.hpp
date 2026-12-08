/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "gobot/physics/ipc_batch_solver_module_api.hpp"
#include "libuipc_solver_session.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct CUevent_st;

namespace gobot::libuipc_solver {

class BatchSession final {
public:
    BatchSession(const IpcSolverArtifactView& artifact,
                 const IpcBatchSolverModuleConfig& config);
    ~BatchSession();

    void SetExecutionContext(const IpcBatchSolverExecutionContext& context);
    void BindDeviceBuffers(const IpcBatchSolverModuleBuffers& buffers);
    void Step(std::uint32_t steps);
    void Reset();
    void CaptureCheckpoint();
    void RewindCheckpoint();
    void CommitCheckpoint();
    void Synchronize();
    void SetOutputFlags(std::uint32_t output_flags);
    void RefreshOutputs(std::uint32_t output_flags);
    void SetRuntimeOptions(const IpcBatchSolverRuntimeOptions& options);

    const uipc::core::SolverDiagnostics& LastSolverDiagnostics() const {
        return solver_diagnostics_;
    }
    std::size_t FailingShardIndex() const { return failing_shard_index_; }

    const std::vector<BodyRecord>& DeformableBodies() const {
        return deformable_bodies_;
    }
    const std::vector<BodyRecord>& AffineBodies() const {
        return affine_bodies_;
    }
    std::size_t EnvironmentCount() const { return environment_count_; }
    std::size_t ShardCount() const { return shards_.size(); }
    std::size_t DeformableVertexCountPerEnvironment() const {
        return deformable_vertex_count_per_environment_;
    }
    std::size_t StaticColliderCountPerEnvironment() const {
        return static_collider_count_per_environment_;
    }
    std::uint64_t Frame() const { return frame_; }
    double LastStepLatencyMs() const { return last_step_latency_ms_; }
    const std::string& LastStageProfileJson() const {
        return last_stage_profile_json_;
    }
    double LastCheckpointLatencyMs() const {
        return last_checkpoint_latency_ms_;
    }
    double LastTargetStagingLatencyMs() const {
        return last_target_staging_latency_ms_;
    }
    double LastIpcAdvanceLatencyMs() const {
        return last_ipc_advance_latency_ms_;
    }
    double LastReactionExportLatencyMs() const {
        return last_reaction_export_latency_ms_;
    }
    double LastStateSyncLatencyMs() const {
        return last_state_sync_latency_ms_;
    }
    std::uint32_t OutputFlags() const { return output_flags_; }
    std::uint64_t DeformableContactForceFrame() const;
    bool DeviceNativeCoupling() const;
    bool CudaStreamInterop() const { return cuda_stream_interop_; }
    std::size_t DeviceWorkspaceAllocationCount() const;
    const std::string& ContactConstitution() const {
        return contact_constitution_;
    }
    bool ExactContactWrench() const;
    bool CheckpointActive() const { return checkpoint_frame_.has_value(); }
    bool IsValid() const;

private:
    void UpdateSolverDiagnostics();

    std::size_t environment_count_{0};
    std::size_t environments_per_shard_{0};
    std::uint32_t device_index_{0};
    std::size_t deformable_vertex_count_per_environment_{0};
    std::size_t static_collider_count_per_environment_{0};
    std::string contact_constitution_;
    std::uint32_t output_flags_{IpcBatchSolverOutputAll};
    std::string workspace_suffix_;
    bool enable_stage_profiling_{false};
    std::string last_stage_profile_json_;
    WorkspaceLease workspace_lease_;
    std::vector<std::unique_ptr<Session>> shards_;
    std::vector<BodyRecord> deformable_bodies_;
    std::vector<BodyRecord> affine_bodies_;
    std::uint64_t frame_{0};
    double last_step_latency_ms_{0.0};
    double last_checkpoint_latency_ms_{0.0};
    double last_target_staging_latency_ms_{0.0};
    double last_ipc_advance_latency_ms_{0.0};
    double last_reaction_export_latency_ms_{0.0};
    double last_state_sync_latency_ms_{0.0};
    std::optional<std::uint64_t> checkpoint_frame_;
    uipc::core::SolverDiagnostics solver_diagnostics_;
    std::size_t failing_shard_index_{static_cast<std::size_t>(-1)};
    bool buffers_bound_{false};
    bool cuda_stream_interop_{false};
    CUevent_st* external_input_event_{nullptr};
};

}  // namespace gobot::libuipc_solver
