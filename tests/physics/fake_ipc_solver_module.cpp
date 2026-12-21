/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/physics/ipc_solver_module_api.hpp"
#include "gobot/physics/ipc_batch_solver_module_api.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

namespace {

using gobot::IpcSolverArtifactView;
using gobot::IpcSolverModuleApi;
using gobot::IpcSolverModuleBodyInfo;
using gobot::IpcSolverModuleConfig;
using gobot::IpcSolverModuleDiagnostics;
using gobot::IpcBatchFailureScope;
using gobot::IpcBatchShardStatus;
using gobot::IpcBatchSolverModuleApi;
using gobot::IpcBatchSolverModuleBuffers;
using gobot::IpcBatchSolverModuleConfig;
using gobot::IpcBatchSolverModuleDiagnostics;
using gobot::IpcBatchSolverShardDiagnostics;

constexpr std::array<double, 16> kIdentity{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0};

struct Session {
    explicit Session(double activation_distance = 0.01)
        : contact_activation_distance(activation_distance) {
        positions[1] = activation_distance;
    }

    std::vector<double> positions{0.0, 0.0, 1.0, 1.0, 0.0, 1.0};
    std::vector<double> velocities{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::vector<double> contact_forces{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::vector<double> affine_transform{kIdentity.begin(), kIdentity.end()};
    double joint_target{0.0};
    double contact_activation_distance{0.01};
    std::uint64_t frame{0};
};

void WriteError(char* destination, std::size_t capacity, std::string_view message) {
    if (destination == nullptr || capacity == 0) {
        return;
    }
    const std::size_t size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), size);
    destination[size] = '\0';
}

Session* Cast(void* session, char* error, std::size_t error_size) {
    if (session == nullptr) {
        WriteError(error, error_size, "fake IPC session is null");
        return nullptr;
    }
    return static_cast<Session*>(session);
}

bool Copy(const std::vector<double>& source,
          double* destination,
          std::size_t scalar_count,
          char* error,
          std::size_t error_size) {
    if (scalar_count != source.size() ||
        (destination == nullptr && scalar_count != 0)) {
        WriteError(error, error_size, "fake IPC destination has the wrong size");
        return false;
    }
    if (!source.empty()) {
        std::copy(source.begin(), source.end(), destination);
    }
    return true;
}

void* Create(const IpcSolverArtifactView* artifact,
             const IpcSolverModuleConfig* config,
             char* error,
             std::size_t error_size) {
    if (artifact == nullptr || config == nullptr || artifact->manifest == nullptr ||
        (artifact->schema_version != 3 && artifact->schema_version != 4 &&
         artifact->schema_version != 5) ||
        artifact->format == nullptr ||
        std::string_view(artifact->format) != "gobot-ipc") {
        WriteError(error, error_size, "fake IPC module rejected the artifact");
        return nullptr;
    }
    if (!std::isfinite(config->contact_activation_distance) ||
        config->contact_activation_distance <= 0.0) {
        WriteError(error, error_size,
                   "fake IPC contact activation distance must be finite and positive");
        return nullptr;
    }
    return new Session(config->contact_activation_distance);
}

void Destroy(void* session) {
    delete static_cast<Session*>(session);
}

bool Step(void* session,
          std::uint32_t steps,
          char* error,
          std::size_t error_size) {
    Session* value = Cast(session, error, error_size);
    if (value == nullptr) {
        return false;
    }
    if (steps == 0) {
        WriteError(error, error_size, "fake IPC step count must be positive");
        return false;
    }
    value->frame += steps;
    for (std::size_t vertex = 0; vertex < 2; ++vertex) {
        value->positions[vertex * 3] += 0.25 * static_cast<double>(steps);
        value->velocities[vertex * 3] = 0.25;
        value->contact_forces[vertex * 3 + 2] =
                static_cast<double>((vertex + 1) * value->frame);
    }
    return true;
}

bool Reset(void* session, char* error, std::size_t error_size) {
    Session* value = Cast(session, error, error_size);
    if (value == nullptr) {
        return false;
    }
    *value = Session{value->contact_activation_distance};
    return true;
}

std::size_t DeformableBodyCount(void*) {
    return 1;
}

bool DeformableBodyInfo(void* session,
                        std::size_t index,
                        IpcSolverModuleBodyInfo* info,
                        char* error,
                        std::size_t error_size) {
    if (Cast(session, error, error_size) == nullptr || info == nullptr || index != 0) {
        WriteError(error, error_size, "fake deformable body index is out of range");
        return false;
    }
    *info = IpcSolverModuleBodyInfo{"/World/Soft", 0, 2};
    return true;
}

bool CopyPositions(void* session,
                   double* destination,
                   std::size_t scalar_count,
                   char* error,
                   std::size_t error_size) {
    Session* value = Cast(session, error, error_size);
    return value != nullptr && Copy(value->positions, destination, scalar_count, error, error_size);
}

bool CopyVelocities(void* session,
                    double* destination,
                    std::size_t scalar_count,
                    char* error,
                    std::size_t error_size) {
    Session* value = Cast(session, error, error_size);
    return value != nullptr && Copy(value->velocities, destination, scalar_count, error, error_size);
}

bool CopyContactForces(void* session,
                       double* destination,
                       std::size_t scalar_count,
                       char* error,
                       std::size_t error_size) {
    Session* value = Cast(session, error, error_size);
    return value != nullptr &&
           Copy(value->contact_forces, destination, scalar_count, error, error_size);
}

std::size_t AffineBodyCount(void*) {
    return 1;
}

bool AffineBodyInfo(void* session,
                    std::size_t index,
                    IpcSolverModuleBodyInfo* info,
                    char* error,
                    std::size_t error_size) {
    if (Cast(session, error, error_size) == nullptr || info == nullptr || index != 0) {
        WriteError(error, error_size, "fake affine body index is out of range");
        return false;
    }
    *info = IpcSolverModuleBodyInfo{"/World/Robot/Finger", 0, 1};
    return true;
}

bool CopyAffineTransforms(void* session,
                          double* destination,
                          std::size_t scalar_count,
                          char* error,
                          std::size_t error_size) {
    Session* value = Cast(session, error, error_size);
    return value != nullptr &&
           Copy(value->affine_transform, destination, scalar_count, error, error_size);
}

bool SetAffineTarget(void* session,
                     const char* path,
                     const double* transform,
                     char* error,
                     std::size_t error_size) {
    Session* value = Cast(session, error, error_size);
    if (value == nullptr || path == nullptr || transform == nullptr ||
        std::string_view(path) != "/World/Robot/Finger") {
        WriteError(error, error_size, "fake affine body path is unknown");
        return false;
    }
    std::copy_n(transform, 16, value->affine_transform.begin());
    return true;
}

bool SetJointTarget(void* session,
                    const char* path,
                    double position,
                    char* error,
                    std::size_t error_size) {
    Session* value = Cast(session, error, error_size);
    if (value == nullptr || path == nullptr || !std::isfinite(position) ||
        std::string_view(path) != "/World/Robot/FingerJoint") {
        WriteError(error, error_size, "fake joint path or target is invalid");
        return false;
    }
    value->joint_target = position;
    value->affine_transform[3] = position;
    return true;
}

bool Diagnostics(void* session,
                 IpcSolverModuleDiagnostics* diagnostics,
                 char* error,
                 std::size_t error_size) {
    Session* value = Cast(session, error, error_size);
    if (value == nullptr || diagnostics == nullptr) {
        WriteError(error, error_size, "fake diagnostics output is null");
        return false;
    }
    *diagnostics = IpcSolverModuleDiagnostics{
            value->frame, 1, 2, 1, 0.125, true};
    return true;
}

const IpcSolverModuleApi kApi{
        gobot::GOBOT_IPC_SOLVER_MODULE_ABI_VERSION,
        "fake-ipc",
        &Create,
        &Destroy,
        &Step,
        &Reset,
        &DeformableBodyCount,
        &DeformableBodyInfo,
        &CopyPositions,
        &CopyVelocities,
        &CopyContactForces,
        &AffineBodyCount,
        &AffineBodyInfo,
        &CopyAffineTransforms,
        &SetAffineTarget,
        &SetJointTarget,
        &Diagnostics};

struct BatchSession {
    std::uint32_t environment_count{0};
    std::uint32_t environments_per_shard{0};
    IpcBatchSolverModuleBuffers buffers{};
    std::uint64_t frame{0};
    std::vector<std::uint64_t> shard_frames;
    std::vector<std::uint64_t> shard_contact_force_frames;
    std::vector<std::uint64_t> checkpoint_shard_frames;
    std::vector<double> checkpoint_positions;
    std::vector<double> checkpoint_velocities;
    std::vector<double> checkpoint_contact_forces;
    std::vector<double> checkpoint_transforms;
    std::vector<double> checkpoint_wrenches;
    std::uint32_t output_flags{gobot::IpcBatchSolverOutputAll};
    gobot::IpcBatchSolverRuntimeOptions runtime_options{};
    std::uint64_t deformable_contact_force_frame{0};
    bool bound{false};
    bool checkpoint_active{false};
};

double* Data(const gobot::IpcSolverDeviceBufferView& view) {
    return static_cast<double*>(view.data);
}

void RecomputeBatchFrames(BatchSession* session) {
    session->frame = session->shard_frames.empty()
                             ? 0
                             : *std::max_element(session->shard_frames.begin(),
                                                 session->shard_frames.end());
    session->deformable_contact_force_frame =
            session->shard_contact_force_frames.empty()
                    ? 0
                    : *std::min_element(
                              session->shard_contact_force_frames.begin(),
                              session->shard_contact_force_frames.end());
}

void InitializeShardBuffers(BatchSession* session, std::size_t shard_index) {
    const std::size_t begin_env = shard_index * session->environments_per_shard;
    const std::size_t end_env = begin_env + session->environments_per_shard;
    double* positions = Data(session->buffers.deformable_positions);
    double* velocities = Data(session->buffers.deformable_velocities);
    double* contact_forces = Data(session->buffers.deformable_contact_forces);
    double* transforms = Data(session->buffers.affine_transforms);
    double* targets = Data(session->buffers.affine_targets);
    double* wrenches = Data(session->buffers.affine_contact_wrenches);
    for (std::size_t environment = begin_env; environment < end_env;
         ++environment) {
        const std::size_t vertex_offset = environment * 2 * 3;
        std::fill_n(positions + vertex_offset, 6, 0.0);
        positions[vertex_offset + 2] = 1.0;
        positions[vertex_offset + 5] = 1.0;
        std::fill_n(velocities + vertex_offset, 6, 0.0);
        std::fill_n(contact_forces + vertex_offset, 6, 0.0);
        std::copy_n(targets + environment * 16, 16,
                    transforms + environment * 16);
        std::fill_n(wrenches + environment * 6, 6, 0.0);
    }
    session->shard_frames[shard_index] = 0;
    session->shard_contact_force_frames[shard_index] = 0;
}

void InitializeBatchBuffers(BatchSession* session) {
    const std::size_t shard_count = session->shard_frames.size();
    for (std::size_t shard = 0; shard < shard_count; ++shard) {
        InitializeShardBuffers(session, shard);
    }
    RecomputeBatchFrames(session);
}

void* BatchCreate(const IpcSolverArtifactView* artifact,
                  const IpcBatchSolverModuleConfig* config,
                  char* error,
                  std::size_t error_size) {
    if (artifact == nullptr || config == nullptr || artifact->manifest == nullptr ||
        config->environment_count == 0 ||
        config->environments_per_shard == 0 ||
        config->environment_count % config->environments_per_shard != 0) {
        WriteError(error, error_size, "fake IPC batch module rejected its config");
        return nullptr;
    }
    auto session = std::make_unique<BatchSession>();
    session->environment_count = config->environment_count;
    session->environments_per_shard = config->environments_per_shard;
    const std::size_t shard_count =
            config->environment_count / config->environments_per_shard;
    session->shard_frames.assign(shard_count, 0);
    session->shard_contact_force_frames.assign(shard_count, 0);
    session->output_flags = config->output_flags;
    session->runtime_options = gobot::IpcBatchSolverRuntimeOptions{
            config->newton_max_iterations,
            config->line_search_max_iterations,
            config->linear_system_tolerance_rate,
            config->strict_convergence};
    return session.release();
}

void BatchDestroy(void* session) {
    delete static_cast<BatchSession*>(session);
}

bool BatchBind(void* opaque,
               const IpcBatchSolverModuleBuffers* buffers,
               char* error,
               std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || buffers == nullptr ||
        buffers->deformable_positions.data == nullptr ||
        buffers->deformable_external_forces.data == nullptr ||
        buffers->affine_targets.data == nullptr ||
        buffers->affine_target_twists.data == nullptr) {
        WriteError(error, error_size, "fake IPC batch buffers are invalid");
        return false;
    }
    session->buffers = *buffers;
    session->bound = true;
    InitializeBatchBuffers(session);
    return true;
}

bool BatchSetExecutionContext(
        void* opaque,
        const gobot::IpcBatchSolverExecutionContext* context,
        char* error,
        std::size_t error_size) {
    if (opaque == nullptr || context == nullptr) {
        WriteError(error, error_size,
                   "fake IPC batch execution context is invalid");
        return false;
    }
    return true;
}

bool BatchStep(void* opaque,
               std::uint32_t steps,
               char* error,
               std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || !session->bound || steps == 0) {
        WriteError(error, error_size, "fake IPC batch step is invalid");
        return false;
    }
    for (std::size_t shard = 0; shard < session->shard_frames.size(); ++shard) {
        session->shard_frames[shard] += steps;
        const std::uint64_t shard_frame = session->shard_frames[shard];
        const std::size_t begin_env = shard * session->environments_per_shard;
        const std::size_t end_env = begin_env + session->environments_per_shard;
        double* positions = Data(session->buffers.deformable_positions);
        double* velocities = Data(session->buffers.deformable_velocities);
        double* contact_forces =
                Data(session->buffers.deformable_contact_forces);
        double* transforms = Data(session->buffers.affine_transforms);
        double* targets = Data(session->buffers.affine_targets);
        double* wrenches = Data(session->buffers.affine_contact_wrenches);
        for (std::size_t environment = begin_env; environment < end_env;
             ++environment) {
            for (std::size_t vertex = 0; vertex < 2; ++vertex) {
                const std::size_t offset = (environment * 2 + vertex) * 3;
                positions[offset] += 0.25 * static_cast<double>(steps);
                velocities[offset] = 0.25;
                if ((session->output_flags &
                     gobot::IpcBatchSolverOutputDeformableContactForces) != 0) {
                    contact_forces[offset + 2] =
                            static_cast<double>((vertex + 1) * shard_frame);
                }
            }
            std::copy_n(targets + environment * 16, 16,
                        transforms + environment * 16);
            std::fill_n(wrenches + environment * 6, 6, 0.0);
            wrenches[environment * 6 + 2] = static_cast<double>(shard_frame);
        }
        if ((session->output_flags &
             gobot::IpcBatchSolverOutputDeformableContactForces) != 0) {
            session->shard_contact_force_frames[shard] = shard_frame;
        }
    }
    RecomputeBatchFrames(session);
    return true;
}

bool BatchReset(void* opaque, char* error, std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || !session->bound) {
        WriteError(error, error_size, "fake IPC batch reset is invalid");
        return false;
    }
    session->checkpoint_active = false;
    session->checkpoint_shard_frames.clear();
    InitializeBatchBuffers(session);
    return true;
}

bool BatchResetShards(void* opaque,
                      const std::size_t* shard_indices,
                      std::size_t shard_index_count,
                      char* error,
                      std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || !session->bound) {
        WriteError(error, error_size, "fake IPC batch shard reset is invalid");
        return false;
    }
    if (shard_index_count != 0 && shard_indices == nullptr) {
        WriteError(error, error_size,
                   "fake IPC batch reset shard indices pointer is null");
        return false;
    }
    const std::size_t shard_count = session->shard_frames.size();
    std::vector<bool> seen(shard_count, false);
    for (std::size_t i = 0; i < shard_index_count; ++i) {
        const std::size_t index = shard_indices[i];
        if (index >= shard_count) {
            WriteError(error, error_size,
                       "fake IPC batch reset shard index is out of range");
            return false;
        }
        if (seen[index]) {
            WriteError(error, error_size,
                       "fake IPC batch reset shard indices must be unique");
            return false;
        }
        seen[index] = true;
    }
    if (shard_index_count == 0) {
        return true;
    }
    if (shard_index_count == shard_count) {
        return BatchReset(opaque, error, error_size);
    }
    if (session->checkpoint_active) {
        WriteError(error, error_size,
                   "cannot partially reset shards while a batch checkpoint is "
                   "active");
        return false;
    }
    for (std::size_t i = 0; i < shard_index_count; ++i) {
        InitializeShardBuffers(session, shard_indices[i]);
    }
    RecomputeBatchFrames(session);
    return true;
}

bool BatchCaptureCheckpoint(void* opaque, char* error, std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || !session->bound || session->checkpoint_active) {
        WriteError(error, error_size,
                   "fake IPC batch checkpoint capture is invalid");
        return false;
    }
    const std::size_t environments = session->environment_count;
    session->checkpoint_shard_frames = session->shard_frames;
    session->checkpoint_positions.assign(
            Data(session->buffers.deformable_positions),
            Data(session->buffers.deformable_positions) + environments * 6);
    session->checkpoint_velocities.assign(
            Data(session->buffers.deformable_velocities),
            Data(session->buffers.deformable_velocities) + environments * 6);
    session->checkpoint_contact_forces.assign(
            Data(session->buffers.deformable_contact_forces),
            Data(session->buffers.deformable_contact_forces) + environments * 6);
    session->checkpoint_transforms.assign(
            Data(session->buffers.affine_transforms),
            Data(session->buffers.affine_transforms) + environments * 16);
    session->checkpoint_wrenches.assign(
            Data(session->buffers.affine_contact_wrenches),
            Data(session->buffers.affine_contact_wrenches) + environments * 6);
    session->checkpoint_active = true;
    return true;
}

bool BatchRewindCheckpoint(void* opaque, char* error, std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || !session->bound || !session->checkpoint_active) {
        WriteError(error, error_size,
                   "fake IPC batch checkpoint rewind is invalid");
        return false;
    }
    std::ranges::copy(session->checkpoint_positions,
                      Data(session->buffers.deformable_positions));
    std::ranges::copy(session->checkpoint_velocities,
                      Data(session->buffers.deformable_velocities));
    std::ranges::copy(session->checkpoint_contact_forces,
                      Data(session->buffers.deformable_contact_forces));
    std::ranges::copy(session->checkpoint_transforms,
                      Data(session->buffers.affine_transforms));
    std::ranges::copy(session->checkpoint_wrenches,
                      Data(session->buffers.affine_contact_wrenches));
    session->shard_frames = session->checkpoint_shard_frames;
    session->shard_contact_force_frames = session->checkpoint_shard_frames;
    RecomputeBatchFrames(session);
    return true;
}

bool BatchCommitCheckpoint(void* opaque, char* error, std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || !session->bound || !session->checkpoint_active) {
        WriteError(error, error_size,
                   "fake IPC batch checkpoint commit is invalid");
        return false;
    }
    session->checkpoint_active = false;
    session->checkpoint_shard_frames.clear();
    session->checkpoint_positions.clear();
    session->checkpoint_velocities.clear();
    session->checkpoint_contact_forces.clear();
    session->checkpoint_transforms.clear();
    session->checkpoint_wrenches.clear();
    return true;
}

bool BatchSynchronize(void* opaque, char* error, std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || !session->bound) {
        WriteError(error, error_size, "fake IPC batch sync is invalid");
        return false;
    }
    return true;
}

bool BatchSetOutputFlags(void* opaque,
                         std::uint32_t output_flags,
                         char* error,
                         std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr ||
        (output_flags & ~gobot::IpcBatchSolverOutputAll) != 0) {
        WriteError(error, error_size,
                   "fake IPC batch output flags are invalid");
        return false;
    }
    session->output_flags = output_flags;
    return true;
}

bool BatchRefreshOutputs(void* opaque,
                         std::uint32_t output_flags,
                         char* error,
                         std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || !session->bound || output_flags == 0 ||
        (output_flags & ~gobot::IpcBatchSolverOutputAll) != 0) {
        WriteError(error, error_size,
                   "fake IPC batch refresh flags are invalid");
        return false;
    }
    if ((output_flags &
         gobot::IpcBatchSolverOutputDeformableContactForces) != 0) {
        double* contact_forces =
                Data(session->buffers.deformable_contact_forces);
        for (std::size_t shard = 0; shard < session->shard_frames.size();
             ++shard) {
            const std::uint64_t shard_frame = session->shard_frames[shard];
            const std::size_t begin_env =
                    shard * session->environments_per_shard;
            const std::size_t end_env =
                    begin_env + session->environments_per_shard;
            for (std::size_t environment = begin_env; environment < end_env;
                 ++environment) {
                for (std::size_t vertex = 0; vertex < 2; ++vertex) {
                    const std::size_t offset =
                            (environment * 2 + vertex) * 3;
                    contact_forces[offset + 2] = static_cast<double>(
                            (vertex + 1) * shard_frame);
                }
            }
            session->shard_contact_force_frames[shard] = shard_frame;
        }
        RecomputeBatchFrames(session);
    }
    return true;
}

bool BatchSetRuntimeOptions(
        void* opaque,
        const gobot::IpcBatchSolverRuntimeOptions* options,
        char* error,
        std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || options == nullptr ||
        options->newton_max_iterations == 0 ||
        options->line_search_max_iterations == 0 ||
        !std::isfinite(options->linear_system_tolerance_rate) ||
        options->linear_system_tolerance_rate <= 0.0) {
        WriteError(error, error_size,
                   "fake IPC batch runtime options are invalid");
        return false;
    }
    session->runtime_options = *options;
    return true;
}

std::size_t BatchDeformableBodyCount(void*) { return 1; }

bool BatchDeformableBodyInfo(void* opaque,
                             std::size_t index,
                             IpcSolverModuleBodyInfo* info,
                             char* error,
                             std::size_t error_size) {
    if (opaque == nullptr || info == nullptr || index != 0) {
        WriteError(error, error_size,
                   "fake IPC batch deformable body index is invalid");
        return false;
    }
    *info = IpcSolverModuleBodyInfo{"/World/Soft", 0, 2};
    return true;
}

std::size_t BatchAffineBodyCount(void*) { return 1; }

bool BatchAffineBodyInfo(void* opaque,
                         std::size_t index,
                         IpcSolverModuleBodyInfo* info,
                         char* error,
                         std::size_t error_size) {
    if (opaque == nullptr || info == nullptr || index != 0) {
        WriteError(error, error_size,
                   "fake IPC batch affine body index is invalid");
        return false;
    }
    *info = IpcSolverModuleBodyInfo{"/World/Robot/Finger", 0, 1};
    return true;
}

bool BatchDiagnostics(void* opaque,
                      IpcBatchSolverModuleDiagnostics* diagnostics,
                      char* error,
                      std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || diagnostics == nullptr) {
        WriteError(error, error_size,
                   "fake IPC batch diagnostics output is invalid");
        return false;
    }
    IpcBatchSolverModuleDiagnostics result;
    result.frame = session->frame;
    result.environment_count = session->environment_count;
    result.shard_count =
            session->environment_count / session->environments_per_shard;
    result.deformable_body_count_per_environment = 1;
    result.deformable_vertex_count_per_environment = 2;
    result.affine_body_count_per_environment = 1;
    result.last_step_latency_ms = 0.25;
    result.last_checkpoint_latency_ms = 0.05;
    result.last_target_staging_latency_ms = 0.04;
    result.last_ipc_advance_latency_ms = 0.10;
    result.last_stage_profile_json = R"({"name":"test","duration":0.001})";
    result.last_reaction_export_latency_ms = 0.03;
    result.last_state_sync_latency_ms = 0.08;
    result.output_flags = session->output_flags;
    result.deformable_contact_force_frame =
            session->deformable_contact_force_frame;
    result.contact_constitution = "ipc";
    result.exact_contact_wrench = true;
    result.checkpoint_active = session->checkpoint_active;
    result.device_native_coupling = true;
    result.cuda_stream_interop = true;
    result.device_workspace_allocation_count = 3;
    result.newton_iterations = 4;
    result.line_search_iterations_total = 2;
    result.line_search_iterations_max = 1;
    result.pcg_iterations_total = 12;
    result.pcg_iterations_max = 3;
    result.pcg_iterations_last = 3;
    result.pcg_relative_residual = 5.0e-4;
    result.minimum_step_length = 0.5;
    result.newton_converged = true;
    result.linear_system_converged = true;
    result.strict_convergence = session->runtime_options.strict_convergence;
    result.valid = true;
    result.failure_scope = IpcBatchFailureScope::None;
    *diagnostics = result;
    return true;
}

bool BatchShardDiagnostics(void* opaque,
                           std::size_t shard_index,
                           IpcBatchSolverShardDiagnostics* diagnostics,
                           char* error,
                           std::size_t error_size) {
    auto* session = static_cast<BatchSession*>(opaque);
    if (session == nullptr || diagnostics == nullptr ||
        shard_index >= session->shard_frames.size()) {
        WriteError(error, error_size,
                   "fake IPC batch shard diagnostics request is invalid");
        return false;
    }
    IpcBatchSolverShardDiagnostics result;
    result.shard_index = shard_index;
    result.frame = session->shard_frames[shard_index];
    result.deformable_contact_force_frame =
            session->shard_contact_force_frames[shard_index];
    result.status = IpcBatchShardStatus::Healthy;
    result.failure_scope = IpcBatchFailureScope::None;
    result.newton_iterations = 4;
    result.line_search_iterations_total = 2;
    result.line_search_iterations_max = 1;
    result.pcg_iterations_total = 12;
    result.pcg_iterations_max = 3;
    result.pcg_iterations_last = 3;
    result.pcg_relative_residual = 5.0e-4;
    result.minimum_step_length = 0.5;
    result.solver_failure_message = "";
    result.newton_converged = true;
    result.linear_system_converged = true;
    result.strict_convergence = session->runtime_options.strict_convergence;
    result.recovered = false;
    result.outputs_exported = session->bound;
    result.valid = true;
    *diagnostics = result;
    return true;
}

const IpcBatchSolverModuleApi kBatchApi{
        gobot::GOBOT_IPC_BATCH_SOLVER_MODULE_ABI_VERSION,
        "fake-ipc-batch",
        &BatchCreate,
        &BatchDestroy,
        &BatchBind,
        &BatchSetExecutionContext,
        &BatchStep,
        &BatchReset,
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

} // namespace

extern "C" __attribute__((visibility("default")))
const gobot::IpcSolverModuleApi* gobot_ipc_solver_get_api() {
    return &kApi;
}

extern "C" __attribute__((visibility("default")))
const gobot::IpcBatchSolverModuleApi* gobot_ipc_solver_get_batch_api() {
    return &kBatchApi;
}
