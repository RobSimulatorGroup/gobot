/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gobot/core/macros.hpp"
#include "gobot/physics/ipc_batch_solver_module_api.hpp"
#include "gobot/physics/ipc_solver.hpp"

namespace gobot {

struct IpcBatchSolverConfig {
    IpcSolverConfig solver;
    std::uint32_t environment_count{0};
    std::uint32_t environments_per_shard{0};
    bool external_affine_proxies{true};
    std::string contact_constitution{"ipc"};
    double al_ipc_mu_scale_fem{5.0e7};
    double al_ipc_mu_scale_abd{1.0e5};
    double al_ipc_toi_threshold{0.1};
    double al_ipc_alpha_lower_bound{1.0e-6};
    double al_ipc_decay_factor{0.3};
    std::uint32_t newton_max_iterations{16};
    std::uint32_t line_search_max_iterations{8};
    double linear_system_tolerance_rate{1.0e-3};
    bool strict_convergence{false};
    std::uint32_t output_flags{IpcBatchSolverOutputAll};
    bool enable_stage_profiling{false};
};

struct IpcBatchSolverDiagnostics {
    std::string provider_name;
    std::uint64_t frame{0};
    std::size_t environment_count{0};
    std::size_t shard_count{0};
    std::size_t deformable_body_count_per_environment{0};
    std::size_t deformable_vertex_count_per_environment{0};
    std::size_t affine_body_count_per_environment{0};
    std::size_t static_collider_count_per_environment{0};
    double last_step_latency_ms{0.0};
    double last_checkpoint_latency_ms{0.0};
    double last_target_staging_latency_ms{0.0};
    double last_ipc_advance_latency_ms{0.0};
    double last_reaction_export_latency_ms{0.0};
    double last_state_sync_latency_ms{0.0};
    std::string last_stage_profile_json;
    std::uint32_t output_flags{IpcBatchSolverOutputAll};
    std::uint64_t deformable_contact_force_frame{0};
    std::string contact_constitution{"ipc"};
    bool exact_contact_wrench{true};
    bool checkpoint_active{false};
    bool device_native_coupling{false};
    bool cuda_stream_interop{false};
    std::size_t device_workspace_allocation_count{0};
    IpcSolverPipelineStage solver_stage{IpcSolverPipelineStage::None};
    IpcSolverFailureKind solver_failure{IpcSolverFailureKind::None};
    std::uint32_t newton_iterations{0};
    std::uint32_t line_search_iterations_total{0};
    std::uint32_t line_search_iterations_max{0};
    std::uint32_t pcg_iterations_total{0};
    std::uint32_t pcg_iterations_max{0};
    std::uint32_t pcg_iterations_last{0};
    double pcg_relative_residual{0.0};
    double minimum_step_length{1.0};
    std::string solver_failure_message;
    std::size_t failing_shard_index{static_cast<std::size_t>(-1)};
    bool newton_converged{false};
    bool linear_system_converged{true};
    bool strict_convergence{false};
    bool recovered{false};
    bool valid{false};
    IpcBatchFailureScope failure_scope{IpcBatchFailureScope::None};
};

struct IpcBatchSolverShardDiagnosticsInfo {
    std::size_t shard_index{0};
    std::uint64_t frame{0};
    std::uint64_t deformable_contact_force_frame{0};
    IpcBatchShardStatus status{IpcBatchShardStatus::Healthy};
    IpcBatchFailureScope failure_scope{IpcBatchFailureScope::None};
    IpcSolverPipelineStage solver_stage{IpcSolverPipelineStage::None};
    IpcSolverFailureKind solver_failure{IpcSolverFailureKind::None};
    std::uint32_t newton_iterations{0};
    std::uint32_t line_search_iterations_total{0};
    std::uint32_t line_search_iterations_max{0};
    std::uint32_t pcg_iterations_total{0};
    std::uint32_t pcg_iterations_max{0};
    std::uint32_t pcg_iterations_last{0};
    double pcg_relative_residual{0.0};
    double minimum_step_length{1.0};
    std::string solver_failure_message;
    bool newton_converged{false};
    bool linear_system_converged{true};
    bool strict_convergence{false};
    bool recovered{false};
    bool outputs_exported{false};
    bool valid{false};
};

class GOBOT_EXPORT IpcBatchSolverSession final {
public:
    static std::unique_ptr<IpcBatchSolverSession> Create(
            const IpcSceneArtifact& artifact,
            const IpcBatchSolverConfig& config,
            const std::string& module_path = {},
            std::string* error = nullptr);

    static bool IsModuleAvailable(const std::string& module_path = {},
                                  std::string* error = nullptr);

    ~IpcBatchSolverSession();

    IpcBatchSolverSession(const IpcBatchSolverSession&) = delete;
    IpcBatchSolverSession& operator=(const IpcBatchSolverSession&) = delete;

    bool BindDeviceBuffers(const IpcBatchSolverModuleBuffers& buffers);
    bool SetExecutionContext(std::uintptr_t cuda_stream);
    bool Step(std::uint32_t steps = 1);
    bool ResetFull();
    bool ResetShards(const std::vector<std::size_t>& shard_indices);
    bool CaptureCheckpoint();
    bool RewindCheckpoint();
    bool CommitCheckpoint();
    bool Synchronize();
    bool SetOutputFlags(std::uint32_t output_flags);
    bool RefreshOutputs(std::uint32_t output_flags);
    bool SetRuntimeSolverOptions(
            const IpcBatchSolverRuntimeOptions& options);

    const std::vector<IpcSolverBodyInfo>& GetDeformableBodies() const;
    const std::vector<IpcSolverBodyInfo>& GetAffineBodies() const;
    const IpcBatchSolverDiagnostics& GetDiagnostics() const;
    bool GetShardDiagnostics(std::size_t shard_index,
                             IpcBatchSolverShardDiagnosticsInfo* out,
                             std::string* error = nullptr) const;
    bool GetAllShardDiagnostics(
            std::vector<IpcBatchSolverShardDiagnosticsInfo>* out,
            std::string* error = nullptr) const;
    const std::string& GetLastError() const;

private:
    class Impl;
    explicit IpcBatchSolverSession(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> impl_;
};

} // namespace gobot
