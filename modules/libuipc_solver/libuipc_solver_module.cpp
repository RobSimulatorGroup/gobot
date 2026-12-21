/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 *
 * This file is a Gobot adapter for libuipc. It was written independently
 * against libuipc's public C++ API at revision GOBOT_LIBUIPC_REVISION.
 */

#include "gobot/physics/ipc_solver_module_api.hpp"
#include "gobot/physics/ipc_batch_solver_module_api.hpp"
#include "libuipc_solver_batch.hpp"
#include "libuipc_solver_session.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

namespace gobot::libuipc_solver {
namespace {

using uipc::core::SolverDiagnostics;

Session* Cast(void* session) {
    if (session == nullptr) {
        throw std::runtime_error("libuipc solver session is null");
    }
    return static_cast<Session*>(session);
}

void* Create(const IpcSolverArtifactView* artifact,
             const IpcSolverModuleConfig* config,
             char* error,
             std::size_t error_size) {
    if (artifact == nullptr || config == nullptr || artifact->manifest == nullptr) {
        WriteError(error, error_size, "libuipc solver requires an artifact and configuration");
        return nullptr;
    }
    try {
        return new Session(*artifact, *config);
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return nullptr;
    }
}

void Destroy(void* session) {
    delete static_cast<Session*>(session);
}

bool Step(void* session, std::uint32_t steps, char* error, std::size_t error_size) {
    return Guard(error, error_size, [&] { Cast(session)->Step(steps); });
}

bool Reset(void* session, char* error, std::size_t error_size) {
    return Guard(error, error_size, [&] { Cast(session)->Reset(); });
}

std::size_t DeformableBodyCount(void* session) {
    try {
        return Cast(session)->DeformableBodies().size();
    } catch (...) {
        return 0;
    }
}

bool BodyInfo(const std::vector<BodyRecord>& bodies,
              std::size_t index,
              IpcSolverModuleBodyInfo* info,
              char* error,
              std::size_t error_size) {
    return Guard(error, error_size, [&] {
        if (info == nullptr || index >= bodies.size()) {
            throw std::runtime_error("libuipc body index is out of range");
        }
        const BodyRecord& body = bodies[index];
        *info = IpcSolverModuleBodyInfo{body.path.c_str(), body.offset, body.count};
    });
}

bool DeformableBodyInfo(void* session,
                        std::size_t index,
                        IpcSolverModuleBodyInfo* info,
                        char* error,
                        std::size_t error_size) {
    try {
        return BodyInfo(Cast(session)->DeformableBodies(), index, info, error, error_size);
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return false;
    }
}

bool CopyVector(const std::vector<double>& source,
                double* destination,
                std::size_t scalar_count,
                char* error,
                std::size_t error_size) {
    return Guard(error, error_size, [&] {
        if (scalar_count != source.size() ||
            (destination == nullptr && scalar_count != 0)) {
            throw std::runtime_error("libuipc state destination has the wrong size");
        }
        if (!source.empty()) {
            std::ranges::copy(source, destination);
        }
    });
}

bool CopyDeformablePositions(void* session,
                             double* destination,
                             std::size_t scalar_count,
                             char* error,
                             std::size_t error_size) {
    try {
        return CopyVector(Cast(session)->Positions(), destination, scalar_count, error, error_size);
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return false;
    }
}

bool CopyDeformableVelocities(void* session,
                              double* destination,
                              std::size_t scalar_count,
                              char* error,
                              std::size_t error_size) {
    try {
        return CopyVector(Cast(session)->Velocities(), destination, scalar_count, error, error_size);
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return false;
    }
}

bool CopyDeformableContactForces(void* session,
                                 double* destination,
                                 std::size_t scalar_count,
                                 char* error,
                                 std::size_t error_size) {
    try {
        return CopyVector(Cast(session)->ContactForces(), destination,
                          scalar_count, error, error_size);
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return false;
    }
}

std::size_t AffineBodyCount(void* session) {
    try {
        return Cast(session)->AffineBodies().size();
    } catch (...) {
        return 0;
    }
}

bool AffineBodyInfo(void* session,
                    std::size_t index,
                    IpcSolverModuleBodyInfo* info,
                    char* error,
                    std::size_t error_size) {
    try {
        return BodyInfo(Cast(session)->AffineBodies(), index, info, error, error_size);
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return false;
    }
}

bool CopyAffineTransforms(void* session,
                          double* destination,
                          std::size_t scalar_count,
                          char* error,
                          std::size_t error_size) {
    try {
        return CopyVector(Cast(session)->AffineTransforms(), destination,
                          scalar_count, error, error_size);
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return false;
    }
}

bool SetAffineTarget(void* session,
                     const char* path,
                     const double* transform,
                     char* error,
                     std::size_t error_size) {
    return Guard(error, error_size, [&] {
        if (path == nullptr || transform == nullptr) {
            throw std::runtime_error("libuipc affine target arguments are null");
        }
        Cast(session)->SetAffineTarget(path, transform);
    });
}

bool SetJointTarget(void* session,
                    const char* path,
                    double position,
                    char* error,
                    std::size_t error_size) {
    return Guard(error, error_size, [&] {
        if (path == nullptr) {
            throw std::runtime_error("libuipc joint target path is null");
        }
        Cast(session)->SetJointTarget(path, position);
    });
}

bool Diagnostics(void* session,
                 IpcSolverModuleDiagnostics* diagnostics,
                 char* error,
                 std::size_t error_size) {
    return Guard(error, error_size, [&] {
        if (diagnostics == nullptr) {
            throw std::runtime_error("libuipc diagnostics output is null");
        }
        Session* value = Cast(session);
        std::size_t vertex_count = 0;
        for (const BodyRecord& body : value->DeformableBodies()) {
            vertex_count += body.count;
        }
        *diagnostics = IpcSolverModuleDiagnostics{
                value->Frame(), value->DeformableBodies().size(), vertex_count,
                value->AffineBodies().size(), value->LastStepLatencyMs(), value->IsValid()};
    });
}

BatchSession* CastBatch(void* session) {
    if (session == nullptr) {
        throw std::runtime_error("libuipc batch solver session is null");
    }
    return static_cast<BatchSession*>(session);
}

void* BatchCreate(const IpcSolverArtifactView* artifact,
                  const IpcBatchSolverModuleConfig* config,
                  char* error,
                  std::size_t error_size) {
    if (artifact == nullptr || config == nullptr ||
        artifact->manifest == nullptr) {
        WriteError(error, error_size,
                   "libuipc batch solver requires an artifact and configuration");
        return nullptr;
    }
    try {
        return new BatchSession(*artifact, *config);
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return nullptr;
    }
}

void BatchDestroy(void* session) {
    delete static_cast<BatchSession*>(session);
}

bool BatchBindDeviceBuffers(void* session,
                            const IpcBatchSolverModuleBuffers* buffers,
                            char* error,
                            std::size_t error_size) {
    return Guard(error, error_size, [&] {
        if (buffers == nullptr) {
            throw std::runtime_error(
                    "libuipc batch device buffer table is null");
        }
        CastBatch(session)->BindDeviceBuffers(*buffers);
    });
}

bool BatchSetExecutionContext(
        void* session,
        const IpcBatchSolverExecutionContext* context,
        char* error,
        std::size_t error_size) {
    return Guard(error, error_size, [&] {
        if (context == nullptr) {
            throw std::runtime_error(
                    "libuipc batch execution context is null");
        }
        CastBatch(session)->SetExecutionContext(*context);
    });
}

bool BatchStep(void* session,
               std::uint32_t steps,
               char* error,
               std::size_t error_size) {
    return Guard(error, error_size,
                 [&] { CastBatch(session)->Step(steps); });
}

bool BatchResetFull(void* session, char* error, std::size_t error_size) {
    return Guard(error, error_size,
                 [&] { CastBatch(session)->Reset(); });
}

bool BatchResetShards(void* session,
                      const std::size_t* shard_indices,
                      std::size_t shard_index_count,
                      char* error,
                      std::size_t error_size) {
    return Guard(error, error_size, [&] {
        if (shard_index_count != 0 && shard_indices == nullptr) {
            throw std::runtime_error(
                    "libuipc batch reset shard indices pointer is null");
        }
        CastBatch(session)->ResetShards(
                std::span<const std::size_t>{shard_indices, shard_index_count});
    });
}

bool BatchCaptureCheckpoint(void* session,
                            char* error,
                            std::size_t error_size) {
    return Guard(error, error_size,
                 [&] { CastBatch(session)->CaptureCheckpoint(); });
}

bool BatchRewindCheckpoint(void* session,
                           char* error,
                           std::size_t error_size) {
    return Guard(error, error_size,
                 [&] { CastBatch(session)->RewindCheckpoint(); });
}

bool BatchCommitCheckpoint(void* session,
                           char* error,
                           std::size_t error_size) {
    return Guard(error, error_size,
                 [&] { CastBatch(session)->CommitCheckpoint(); });
}

bool BatchSynchronize(void* session, char* error, std::size_t error_size) {
    return Guard(error, error_size,
                 [&] { CastBatch(session)->Synchronize(); });
}

bool BatchSetOutputFlags(void* session,
                         std::uint32_t output_flags,
                         char* error,
                         std::size_t error_size) {
    return Guard(error, error_size, [&] {
        CastBatch(session)->SetOutputFlags(output_flags);
    });
}

bool BatchRefreshOutputs(void* session,
                         std::uint32_t output_flags,
                         char* error,
                         std::size_t error_size) {
    return Guard(error, error_size, [&] {
        CastBatch(session)->RefreshOutputs(output_flags);
    });
}

bool BatchSetRuntimeOptions(
        void* session,
        const IpcBatchSolverRuntimeOptions* options,
        char* error,
        std::size_t error_size) {
    return Guard(error, error_size, [&] {
        if (options == nullptr) {
            throw std::runtime_error(
                    "libuipc runtime solver options are null");
        }
        CastBatch(session)->SetRuntimeOptions(*options);
    });
}

std::size_t BatchDeformableBodyCount(void* session) {
    try {
        return CastBatch(session)->DeformableBodies().size();
    } catch (...) {
        return 0;
    }
}

bool BatchDeformableBodyInfo(void* session,
                             std::size_t index,
                             IpcSolverModuleBodyInfo* info,
                             char* error,
                             std::size_t error_size) {
    try {
        return BodyInfo(CastBatch(session)->DeformableBodies(), index, info,
                        error, error_size);
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return false;
    }
}

std::size_t BatchAffineBodyCount(void* session) {
    try {
        return CastBatch(session)->AffineBodies().size();
    } catch (...) {
        return 0;
    }
}

bool BatchAffineBodyInfo(void* session,
                         std::size_t index,
                         IpcSolverModuleBodyInfo* info,
                         char* error,
                         std::size_t error_size) {
    try {
        return BodyInfo(CastBatch(session)->AffineBodies(), index, info,
                        error, error_size);
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return false;
    }
}

bool BatchDiagnostics(void* session,
                      IpcBatchSolverModuleDiagnostics* diagnostics,
                      char* error,
                      std::size_t error_size) {
    return Guard(error, error_size, [&] {
        if (diagnostics == nullptr) {
            throw std::runtime_error(
                    "libuipc batch diagnostics output is null");
        }
        BatchSession* value = CastBatch(session);
        const IpcBatchShardDiagnostics& solver = value->LastSolverDiagnostics();
        IpcBatchSolverModuleDiagnostics result;
        result.frame = value->Frame();
        result.environment_count = value->EnvironmentCount();
        result.shard_count = value->ShardCount();
        result.deformable_body_count_per_environment =
                value->DeformableBodies().size();
        result.deformable_vertex_count_per_environment =
                value->DeformableVertexCountPerEnvironment();
        result.affine_body_count_per_environment =
                value->AffineBodies().size();
        result.static_collider_count_per_environment =
                value->StaticColliderCountPerEnvironment();
        result.last_step_latency_ms = value->LastStepLatencyMs();
        result.last_stage_profile_json = value->LastStageProfileJson().c_str();
        result.last_checkpoint_latency_ms = value->LastCheckpointLatencyMs();
        result.last_target_staging_latency_ms =
                value->LastTargetStagingLatencyMs();
        result.last_ipc_advance_latency_ms =
                value->LastIpcAdvanceLatencyMs();
        result.last_reaction_export_latency_ms =
                value->LastReactionExportLatencyMs();
        result.last_state_sync_latency_ms = value->LastStateSyncLatencyMs();
        result.output_flags = value->OutputFlags();
        result.deformable_contact_force_frame =
                value->DeformableContactForceFrame();
        result.contact_constitution = value->ContactConstitution().c_str();
        result.exact_contact_wrench = value->ExactContactWrench();
        result.checkpoint_active = value->CheckpointActive();
        result.device_native_coupling = value->DeviceNativeCoupling();
        result.cuda_stream_interop = value->CudaStreamInterop();
        result.device_workspace_allocation_count =
                value->DeviceWorkspaceAllocationCount();
        result.solver_stage = solver.stage;
        result.solver_failure = solver.failure_kind;
        result.newton_iterations = solver.newton_iterations;
        result.line_search_iterations_total =
                solver.line_search_iterations_total;
        result.line_search_iterations_max = solver.line_search_iterations_max;
        result.pcg_iterations_total = solver.pcg_iterations_total;
        result.pcg_iterations_max = solver.pcg_iterations_max;
        result.pcg_iterations_last = solver.pcg_iterations_last;
        result.pcg_relative_residual = solver.pcg_relative_residual;
        result.minimum_step_length = solver.minimum_step_length;
        result.solver_failure_message = solver.failure_message.c_str();
        result.failing_shard_index = value->FailingShardIndex();
        result.newton_converged = solver.newton_converged;
        result.linear_system_converged = solver.linear_system_converged;
        result.strict_convergence = solver.strict_mode;
        result.recovered = solver.recovered;
        result.valid = value->IsValid();
        result.failure_scope = value->FailureScope();
        *diagnostics = result;
    });
}

bool BatchShardDiagnostics(void* session,
                           std::size_t shard_index,
                           IpcBatchSolverShardDiagnostics* diagnostics,
                           char* error,
                           std::size_t error_size) {
    return Guard(error, error_size, [&] {
        CastBatch(session)->FillShardDiagnostics(shard_index, diagnostics);
    });
}

const IpcSolverModuleApi kApi{
        GOBOT_IPC_SOLVER_MODULE_ABI_VERSION,
        "libuipc",
        &Create,
        &Destroy,
        &Step,
        &Reset,
        &DeformableBodyCount,
        &DeformableBodyInfo,
        &CopyDeformablePositions,
        &CopyDeformableVelocities,
        &CopyDeformableContactForces,
        &AffineBodyCount,
        &AffineBodyInfo,
        &CopyAffineTransforms,
        &SetAffineTarget,
        &SetJointTarget,
        &Diagnostics};

const IpcBatchSolverModuleApi kBatchApi{
        GOBOT_IPC_BATCH_SOLVER_MODULE_ABI_VERSION,
        "libuipc-batch",
        &BatchCreate,
        &BatchDestroy,
        &BatchBindDeviceBuffers,
        &BatchSetExecutionContext,
        &BatchStep,
        &BatchResetFull,
        &BatchCaptureCheckpoint,
        &BatchRewindCheckpoint,
        &BatchCommitCheckpoint,
        &BatchSynchronize,
        &BatchSetOutputFlags,
        &BatchRefreshOutputs,
        &BatchSetRuntimeOptions,
        &BatchDeformableBodyCount,
        &BatchDeformableBodyInfo,
        &BatchAffineBodyCount,
        &BatchAffineBodyInfo,
        &BatchDiagnostics,
        &BatchResetShards,
        &BatchShardDiagnostics};

}  // namespace

extern "C" __attribute__((visibility("default")))
const IpcSolverModuleApi* gobot_ipc_solver_get_api() {
    return &kApi;
}

extern "C" __attribute__((visibility("default")))
const IpcBatchSolverModuleApi* gobot_ipc_solver_get_batch_api() {
    return &kBatchApi;
}

}  // namespace gobot::libuipc_solver
