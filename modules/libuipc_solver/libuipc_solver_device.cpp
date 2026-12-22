/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "libuipc_solver_session.hpp"

#include "device_coupling_workspace.hpp"
#include "gobot/physics/ipc_batch_shard_coordinator.hpp"

#include <uipc/backend/buffer_view.h>
#include <uipc/builtin/attribute_name.h>
#include <uipc/core/affine_body_state_accessor_feature.h>
#include <uipc/core/contact_system_feature.h>
#include <uipc/core/finite_element_external_force_accessor_feature.h>
#include <uipc/core/finite_element_state_accessor_feature.h>
#include <uipc/core/soft_position_constraint_accessor_feature.h>
#include <uipc/core/soft_transform_constraint_accessor_feature.h>
#include <uipc/core/world.h>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gobot::libuipc_solver {
namespace {

using uipc::IndexT;
using uipc::Matrix3x3;
using uipc::Matrix4x4;
using uipc::Vector3;
using uipc::geometry::SimplicialComplex;
using uipc::geometry::view;

uipc::backend::BufferView DeviceView(void* data,
                                     std::size_t element_count,
                                     std::size_t element_size) {
    return uipc::backend::BufferView{
            static_cast<uipc::backend::HandleT>(
                    reinterpret_cast<std::uintptr_t>(data)),
            0,
            element_count,
            element_size,
            element_size,
            "cuda"};
}

uipc::backend::BufferView DeviceView(
        const IpcSolverDeviceBufferView& buffer,
        std::size_t element_count,
        std::size_t element_size) {
    return DeviceView(buffer.data, element_count, element_size);
}

}  // namespace

void RequireCudaStatus(int result, std::string_view operation) {
    const auto status = static_cast<cudaError_t>(result);
    if (status != cudaSuccess) {
        throw IpcBatchShardStepException(
                IpcBatchFailureScope::BatchGlobal,
                std::string(operation) + ": " +
                        cudaGetErrorString(status));
    }
}

PinnedDoubleBuffer::~PinnedDoubleBuffer() {
    if (data_ != nullptr) {
        cudaFreeHost(data_);
    }
}

void PinnedDoubleBuffer::resize(std::size_t size) {
    if (size == size_) {
        return;
    }
    if (data_ != nullptr) {
        cudaFreeHost(data_);
        data_ = nullptr;
        size_ = 0;
    }
    if (size == 0) {
        return;
    }
    const cudaError_t result = cudaHostAlloc(
            reinterpret_cast<void**>(&data_), size * sizeof(double),
            cudaHostAllocPortable);
    if (result != cudaSuccess) {
        throw std::runtime_error(
                std::string("allocating pinned libuipc staging: ") +
                cudaGetErrorString(result));
    }
    size_ = size;
}

DeviceDoubleBuffer::~DeviceDoubleBuffer() {
    if (data_ != nullptr) {
        cudaSetDevice(static_cast<int>(device_index_));
        cudaFree(data_);
    }
}

void DeviceDoubleBuffer::resize(std::uint32_t device_index, std::size_t size) {
    if (size == size_ && (size == 0 || device_index_ == device_index)) {
        return;
    }
    if (data_ != nullptr) {
        cudaSetDevice(static_cast<int>(device_index_));
        cudaFree(data_);
        data_ = nullptr;
        size_ = 0;
    }
    device_index_ = device_index;
    if (size == 0) {
        return;
    }
    RequireCudaStatus(
            cudaSetDevice(static_cast<int>(device_index_)),
            "selecting CUDA device for checkpoint reaction buffer");
    RequireCudaStatus(
            cudaMalloc(reinterpret_cast<void**>(&data_),
                       size * sizeof(double)),
            "allocating libuipc checkpoint reaction buffer");
    size_ = size;
}

void Session::ActivateDevice() const {
    RequireCudaStatus(cudaSetDevice(static_cast<int>(device_index_)),
                "selecting the libuipc CUDA device");
}

std::size_t Session::DeviceWorkspaceAllocationCount() const {
    return device_native_coupling_enabled_ && device_workspace_ != nullptr
                   ? device_workspace_->allocation_count()
                   : 0;
}

void Session::BindDeviceBuffers(const IpcBatchSolverModuleBuffers& buffers) {
    if (!external_affine_proxies_) {
        throw std::runtime_error(
                "device buffers require external affine proxy mode");
    }
    ActivateDevice();
    device_buffers_ = buffers;
    InitializeDeviceCouplingWorkspace();
    if (device_native_coupling_enabled_) {
        UploadAffineTargetsAndTwists();
        if (!initial_affine_transforms_.empty()) {
            if (soft_transform_accessor_ == nullptr) {
                throw std::runtime_error(
                        "libuipc CUDA backend has no soft-transform device accessor");
            }
            soft_transform_accessor_->bind_aim_transforms(DeviceView(
                    device_workspace_->target_transforms(),
                    initial_affine_transforms_.size(), sizeof(Matrix4x4)));
        }
        if (!deformable_attachment_vertices_.empty()) {
            if (soft_position_accessor_ == nullptr) {
                throw std::runtime_error(
                        "libuipc CUDA backend has no soft-position device accessor");
            }
            soft_position_accessor_->bind_aim_positions(
                    DeviceView(device_workspace_->attachment_aim_positions(),
                               initial_fem_positions_.size(),
                               sizeof(Vector3)));
        }
    } else {
        UploadAffineTargetsAndTwistsHost();
    }
    if (external_force_accessor_ == nullptr) {
        throw std::runtime_error(
                "libuipc CUDA backend has no FEM external-force accessor");
    }
    device_workspace_->StageDeformableExternalForces(
            static_cast<const double*>(
                    buffers.deformable_external_forces.data));
    external_force_accessor_->bind_external_forces(DeviceView(
            device_workspace_->backend_deformable_external_forces(),
            initial_fem_positions_.size(), sizeof(Vector3)));
    device_buffers_bound_ = true;
    checkpoint_frame_.reset();
    checkpoint_affine_targets_.clear();
    checkpoint_attachment_targets_.clear();
    checkpoint_reactions_captured_ = false;
    restored_reactions_frame_.reset();
    deformable_contact_force_frame_ = 0;
    affine_contact_wrench_frame_ = 0;
    WriteDeviceState(IpcBatchSolverOutputAll);
}

void Session::StepDevice(std::uint32_t steps) {
    if (!device_buffers_bound_) {
        throw IpcBatchShardStepException(
                IpcBatchFailureScope::BatchGlobal,
                "libuipc batch device buffers are not bound");
    }
    if (steps == 0) {
        throw IpcBatchShardStepException(
                IpcBatchFailureScope::BatchGlobal,
                "libuipc step count must be positive");
    }
    if (!world_->is_valid()) {
        throw IpcBatchShardStepException(
                IpcBatchFailureScope::BatchGlobal,
                "libuipc batch world is invalid; rewind checkpoint or reset "
                "before stepping");
    }
    try {
        ActivateDevice();
        restored_reactions_frame_.reset();
        if (!checkpoint_frame_.has_value()) {
            checkpoint_reactions_captured_ = false;
        }
        const auto start = SteadyClock::now();
        last_target_staging_latency_ms_ = 0.0;
        last_ipc_advance_latency_ms_ = 0.0;
        last_reaction_export_latency_ms_ = 0.0;
        last_state_sync_latency_ms_ = 0.0;
        for (std::uint32_t index = 0; index < steps; ++index) {
            const auto staging_start = SteadyClock::now();
            device_workspace_->StageDeformableExternalForces(
                    static_cast<const double*>(
                            device_buffers_.deformable_external_forces.data));
            UploadAffineTargetsAndTwists();
            last_target_staging_latency_ms_ +=
                    ElapsedMilliseconds(staging_start);
            const auto advance_start = SteadyClock::now();
            world_->advance();
            last_ipc_advance_latency_ms_ +=
                    ElapsedMilliseconds(advance_start);
            if (!world_->is_valid()) {
                // Only on the failure path: verify CUDA context/device status
                // before classifying solver diagnostics as shard-local.
                const cudaError_t sync_error = cudaDeviceSynchronize();
                const cudaError_t last_error = cudaGetLastError();
                if (sync_error != cudaSuccess || last_error != cudaSuccess) {
                    const cudaError_t reported =
                            sync_error != cudaSuccess ? sync_error : last_error;
                    throw IpcBatchShardStepException(
                            IpcBatchFailureScope::BatchGlobal,
                            std::string("libuipc batch CUDA device failure "
                                        "while stepping: ") +
                                    cudaGetErrorString(reported));
                }
                const uipc::core::SolverDiagnostics diag =
                        GetSolverDiagnostics();
                const auto kind =
                        static_cast<IpcSolverFailureKind>(diag.failure_kind);
                const bool local_solver_failure =
                        IsIsolableSolverFailure(kind, diag.failure_message) &&
                        (!diag.newton_converged ||
                         !diag.linear_system_converged);
                throw IpcBatchShardStepException(
                        local_solver_failure
                                ? IpcBatchFailureScope::ShardLocal
                                : IpcBatchFailureScope::BatchGlobal,
                        "libuipc batch world became invalid while stepping");
            }
        }
        frame_ = world_->frame();
        WriteDeviceState(output_flags_);
        RequireCudaStatus(
                cudaGetLastError(),
                "verifying libuipc CUDA state after device state export");
        if (!world_->is_valid()) {
            throw IpcBatchShardStepException(
                    IpcBatchFailureScope::BatchGlobal,
                    "libuipc batch world became invalid during state export");
        }
        last_step_latency_ms_ = ElapsedMilliseconds(start);
    } catch (const IpcBatchShardStepException&) {
        throw;
    } catch (const std::exception& error) {
        const cudaError_t cuda_error = cudaGetLastError();
        if (cuda_error != cudaSuccess) {
            throw IpcBatchShardStepException(
                    IpcBatchFailureScope::BatchGlobal,
                    std::string(error.what()) + " (CUDA: " +
                            cudaGetErrorString(cuda_error) + ")");
        }
        throw IpcBatchShardStepException(
                IpcBatchFailureScope::BatchGlobal, error.what());
    } catch (...) {
        throw IpcBatchShardStepException(
                IpcBatchFailureScope::BatchGlobal,
                "unknown libuipc batch shard step failure");
    }
}

void Session::ResetDevice() {
    if (!device_buffers_bound_) {
        throw IpcBatchShardStepException(
                IpcBatchFailureScope::BatchGlobal,
                "libuipc batch device buffers are not bound");
    }
    auto throw_classified_recovery_failure =
            [this](const std::string& message) {
                const cudaError_t sync_error = cudaDeviceSynchronize();
                const cudaError_t last_error = cudaGetLastError();
                if (sync_error != cudaSuccess || last_error != cudaSuccess) {
                    const cudaError_t reported =
                            sync_error != cudaSuccess ? sync_error : last_error;
                    throw IpcBatchShardStepException(
                            IpcBatchFailureScope::BatchGlobal,
                            message + " (CUDA: " +
                                    cudaGetErrorString(reported) + ")");
                }
                std::string diag_message;
                try {
                    diag_message = GetSolverDiagnostics().failure_message;
                } catch (...) {
                    throw IpcBatchShardStepException(
                            IpcBatchFailureScope::BatchGlobal,
                            message + " (solver diagnostics unreadable)");
                }
                if (ContainsGlobalDeviceErrorMarker(diag_message)) {
                    throw IpcBatchShardStepException(
                            IpcBatchFailureScope::BatchGlobal,
                            message + ": " + diag_message);
                }
                throw IpcBatchShardStepException(
                        IpcBatchFailureScope::ShardLocal, message);
            };
    try {
        ActivateDevice();
        checkpoint_frame_.reset();
        checkpoint_affine_targets_.clear();
        checkpoint_attachment_targets_.clear();
        checkpoint_reactions_captured_ = false;
        restored_reactions_frame_.reset();
        if (!initial_state_dumped_ || !world_->recover(0)) {
            throw_classified_recovery_failure(
                    "libuipc batch solver could not recover its initial state");
        }
        if (!world_->is_valid()) {
            throw_classified_recovery_failure(
                    "libuipc batch solver remained invalid after recovering "
                    "its initial state");
        }
        for (const auto& target : external_affine_targets_) {
            target->value = target->initial;
        }
        attachment_target_transforms_ = initial_affine_transforms_;
        contact_forces_current_ = false;
        frame_ = world_->frame();
        if (frame_ != 0) {
            throw_classified_recovery_failure(
                    "libuipc batch solver recovered an invalid frame");
        }
        WriteDeviceState(IpcBatchSolverOutputAll);
        RequireCudaStatus(
                cudaGetLastError(),
                "verifying libuipc CUDA state after shard reset");
        if (!world_->is_valid()) {
            throw IpcBatchShardStepException(
                    IpcBatchFailureScope::BatchGlobal,
                    "libuipc batch world became invalid during reset state "
                    "export");
        }
    } catch (const IpcBatchShardStepException&) {
        throw;
    } catch (const std::exception& error) {
        const cudaError_t cuda_error = cudaGetLastError();
        if (cuda_error != cudaSuccess) {
            throw IpcBatchShardStepException(
                    IpcBatchFailureScope::BatchGlobal,
                    std::string("libuipc batch CUDA failure during shard "
                                "reset: ") +
                            error.what() + " (" +
                            cudaGetErrorString(cuda_error) + ")");
        }
        throw IpcBatchShardStepException(
                IpcBatchFailureScope::BatchGlobal, error.what());
    } catch (...) {
        throw IpcBatchShardStepException(
                IpcBatchFailureScope::BatchGlobal,
                "unknown libuipc batch shard reset failure");
    }
}

void Session::CaptureDeviceCheckpoint() {
    if (!device_buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    if (!world_->is_valid()) {
        throw std::runtime_error(
                "libuipc batch world is invalid; cannot capture checkpoint");
    }
    if (checkpoint_frame_.has_value()) {
        throw std::runtime_error(
                "libuipc batch checkpoint slot is already active");
    }
    ActivateDevice();
    world_->sync();
    if (!world_->dump_memory()) {
        throw std::runtime_error(
                "libuipc batch solver could not capture an in-memory checkpoint");
    }
    CaptureCheckpointReactions();
    checkpoint_frame_ = world_->frame();
    checkpoint_affine_targets_.clear();
    checkpoint_affine_targets_.reserve(external_affine_targets_.size());
    for (const auto& target : external_affine_targets_) {
        checkpoint_affine_targets_.push_back(target->value);
    }
    checkpoint_attachment_targets_ = attachment_target_transforms_;
}

void Session::RewindDeviceCheckpoint() {
    if (!checkpoint_frame_.has_value()) {
        throw std::runtime_error(
                "libuipc batch checkpoint slot is not active");
    }
    ActivateDevice();
    if (!world_->recover_memory(*checkpoint_frame_)) {
        throw std::runtime_error(
                "libuipc batch solver could not rewind its in-memory checkpoint");
    }
    if (!world_->is_valid()) {
        throw std::runtime_error(
                "libuipc batch world remained invalid after checkpoint rewind");
    }
    if (checkpoint_affine_targets_.size() !=
        external_affine_targets_.size()) {
        throw std::runtime_error(
                "libuipc batch checkpoint affine target layout changed");
    }
    for (std::size_t index = 0; index < external_affine_targets_.size();
         ++index) {
        external_affine_targets_[index]->value =
                checkpoint_affine_targets_[index];
    }
    attachment_target_transforms_ = checkpoint_attachment_targets_;
    frame_ = world_->frame();
    if (frame_ != *checkpoint_frame_) {
        throw std::runtime_error(
                "libuipc batch solver rewound to an unexpected frame");
    }
    if (frame_ != 0 && exact_contact_wrench_) {
        if (!checkpoint_reactions_captured_) {
            throw std::runtime_error(
                    "libuipc batch checkpoint is missing saved contact "
                    "reaction buffers");
        }
        restored_reactions_frame_ = frame_;
    } else {
        restored_reactions_frame_.reset();
    }
    try {
        WriteDeviceState(IpcBatchSolverOutputAll);
        RequireCudaStatus(
                cudaGetLastError(),
                "verifying libuipc CUDA state after checkpoint rewind");
        if (!world_->is_valid()) {
            throw std::runtime_error(
                    "libuipc batch world became invalid during checkpoint "
                    "rewind state export");
        }
    } catch (...) {
        restored_reactions_frame_.reset();
        throw;
    }
}

void Session::CommitDeviceCheckpoint() {
    if (!checkpoint_frame_.has_value()) {
        throw std::runtime_error(
                "libuipc batch checkpoint slot is not active");
    }
    checkpoint_frame_.reset();
    checkpoint_affine_targets_.clear();
    checkpoint_attachment_targets_.clear();
    // Preserve restored_reactions_frame_ and cached reaction buffers until the
    // next StepDevice() or ResetDevice() so lazy RefreshOutputs() or a follow-up
    // CaptureDeviceCheckpoint() at the rewound frame does not read cleared SDK
    // contact gradients.
}

void Session::SynchronizeDevice() {
    ActivateDevice();
    world_->sync();
}

void Session::SetOutputFlags(std::uint32_t output_flags) {
    ValidateOutputFlags(output_flags);
    output_flags_ = output_flags;
}

void Session::RefreshOutputs(std::uint32_t output_flags) {
    if (!device_buffers_bound_) {
        throw std::runtime_error(
                "libuipc batch device buffers are not bound");
    }
    ValidateOutputFlags(output_flags);
    if (output_flags == IpcBatchSolverOutputNone) {
        throw std::runtime_error(
                "libuipc batch refresh output flags are empty");
    }
    ActivateDevice();
    last_reaction_export_latency_ms_ = 0.0;
    last_state_sync_latency_ms_ = 0.0;
    WriteDeviceState(output_flags);
    RequireCudaStatus(
            cudaGetLastError(),
            "verifying libuipc CUDA state after refreshing outputs");
}

void Session::UploadAffineTargetsAndTwists() {
    if (!device_native_coupling_enabled_) {
        UploadAffineTargetsAndTwistsHost();
        return;
    }
    const std::size_t body_count = initial_affine_transforms_.size();
    if (body_count == 0) {
        return;
    }
    if (external_affine_targets_.size() != body_count ||
        device_workspace_ == nullptr) {
        throw std::runtime_error(
                "libuipc external affine target layout changed after initialization");
    }
    device_workspace_->StageTargets(
            static_cast<const double*>(device_buffers_.affine_targets.data),
            static_cast<const double*>(
                    device_buffers_.affine_target_twists.data));
    affine_accessor_->copy_velocity_from(
            DeviceView(device_workspace_->target_velocities(), body_count,
                       sizeof(Matrix4x4)),
            0, body_count);
}

void Session::UploadAffineTargetsAndTwistsHost() {
    const std::size_t body_count = initial_affine_transforms_.size();
    if (body_count == 0) {
        return;
    }
    if (external_affine_targets_.size() != body_count) {
        throw std::runtime_error(
                "libuipc external affine target layout changed after initialization");
    }
    target_row_major_.resize(body_count * 16);
    target_twists_.resize(body_count * 6);
    RequireCudaStatus(
            cudaMemcpy(target_row_major_.data(),
                       device_buffers_.affine_targets.data,
                       target_row_major_.size() * sizeof(double),
                       cudaMemcpyDeviceToHost),
            "copying MuJoCo affine targets to libuipc");
    RequireCudaStatus(
            cudaMemcpy(target_twists_.data(),
                       device_buffers_.affine_target_twists.data,
                       target_twists_.size() * sizeof(double),
                       cudaMemcpyDeviceToHost),
            "copying MuJoCo affine target twists to libuipc");
    affine_accessor_->copy_to(*affine_state_);
    auto velocities = affine_state_->instances().find<Matrix4x4>(
            uipc::builtin::velocity);
    if (velocities == nullptr || view(*velocities).size() != body_count) {
        throw std::runtime_error(
                "libuipc affine target velocity layout changed after initialization");
    }
    auto velocity_values = view(*velocities);
    for (std::size_t body = 0; body < body_count; ++body) {
        Matrix4x4 value;
        for (std::size_t index = 0; index < 16; ++index) {
            value(static_cast<Eigen::Index>(index / 4),
                  static_cast<Eigen::Index>(index % 4)) =
                    target_row_major_[body * 16 + index];
        }
        for (std::size_t index = 0; index < 6; ++index) {
            if (!std::isfinite(target_twists_[body * 6 + index])) {
                throw std::runtime_error(
                        "libuipc affine target twist contains a non-finite value");
            }
        }
        external_affine_targets_[body]->value = value;
        attachment_target_transforms_.at(body) = value;

        const Vector3 linear{
                target_twists_[body * 6],
                target_twists_[body * 6 + 1],
                target_twists_[body * 6 + 2]};
        const Vector3 angular{
                target_twists_[body * 6 + 3],
                target_twists_[body * 6 + 4],
                target_twists_[body * 6 + 5]};
        Matrix3x3 angular_cross;
        angular_cross << 0.0, -angular.z(), angular.y(),
                angular.z(), 0.0, -angular.x(),
                -angular.y(), angular.x(), 0.0;
        Matrix4x4 velocity = Matrix4x4::Zero();
        velocity.block<3, 3>(0, 0) =
                angular_cross * value.block<3, 3>(0, 0);
        velocity.block<3, 1>(0, 3) = linear;
        velocity_values[body] = velocity;
    }
    // Only velocities changed; a transform write invalidates SDK friction history.
    SimplicialComplex velocity_state = *affine_state_;
    velocity_state.instances().destroy(uipc::builtin::transform);
    affine_accessor_->copy_from(velocity_state);
}

void Session::ExportDeviceReactions(double* deformable_contact_forces_out,
                                    double* affine_contact_wrenches_out,
                                    bool export_deformable_contact,
                                    bool export_affine_wrench) {
    const std::size_t vertex_count = initial_fem_positions_.size();
    const std::size_t affine_count = initial_affine_transforms_.size();
    if (export_affine_wrench && affine_count != 0) {
        affine_accessor_->copy_transform_to(
                DeviceView(
                        device_workspace_->current_affine_transforms(),
                        affine_count, sizeof(Matrix4x4)),
                0, affine_count);
    }
    if (export_affine_wrench && !deformable_attachment_vertices_.empty()) {
        fem_accessor_->copy_position_to(
                DeviceView(
                        device_workspace_->current_deformable_positions(),
                        vertex_count, sizeof(Vector3)),
                0, vertex_count);
    }
    device_contact_gradient_views_.clear();
    for (const ContactGradientBuffer& buffer : contact_gradient_buffers_) {
        const auto view = contact_system_->contact_gradient_device_view(
                buffer.primitive_type);
        if (!view.supported ||
            view.vertex_indices.size() != view.gradients.size() ||
            view.vertex_indices.element_size() != sizeof(IndexT) ||
            view.vertex_indices.element_stride() != sizeof(IndexT) ||
            view.gradients.element_size() != sizeof(Vector3) ||
            view.gradients.element_stride() != sizeof(Vector3)) {
            throw std::runtime_error(
                    "libuipc contact-gradient device view has an invalid "
                    "layout");
        }
        const auto* indices = reinterpret_cast<const IndexT*>(
                                      view.vertex_indices.handle()) +
                              view.vertex_indices.offset();
        const auto* gradients =
                reinterpret_cast<const Vector3*>(view.gradients.handle()) +
                view.gradients.offset();
        device_contact_gradient_views_.push_back(DeviceContactGradientView{
                indices, gradients, view.gradients.size()});
    }
    device_workspace_->ExportReactions(
            device_contact_gradient_views_,
            inverse_time_step_squared_,
            deformable_contact_forces_out,
            affine_contact_wrenches_out,
            export_deformable_contact,
            export_affine_wrench);
}

void Session::CaptureCheckpointReactions() {
    const std::uint64_t current_frame = world_->frame();
    if (current_frame == 0 || !exact_contact_wrench_) {
        checkpoint_reactions_captured_ = false;
        return;
    }
    if (restored_reactions_frame_.has_value() &&
        *restored_reactions_frame_ == current_frame &&
        checkpoint_reactions_captured_) {
        // Re-capturing at a rewound frame before stepping: keep the already
        // saved checkpoint reaction buffers because SDK contact gradients were
        // cleared by recover_memory().
        return;
    }
    const std::size_t vertex_count = initial_fem_positions_.size();
    const std::size_t affine_count = initial_affine_transforms_.size();
    const std::size_t deformable_force_scalars = vertex_count * 3;
    const std::size_t affine_wrench_scalars = affine_count * 6;
    checkpoint_reactions_captured_ = false;
    if (device_workspace_ != nullptr) {
        checkpoint_deformable_contact_forces_.resize(
                device_index_, deformable_force_scalars);
        checkpoint_affine_contact_wrenches_.resize(
                device_index_, affine_wrench_scalars);
        const bool have_deformable_on_device =
                deformable_contact_force_frame_ == current_frame;
        const bool have_affine_on_device =
                affine_contact_wrench_frame_ == current_frame;
        if (have_deformable_on_device && deformable_force_scalars != 0) {
            RequireCudaStatus(
                    cudaMemcpy(checkpoint_deformable_contact_forces_.data(),
                               device_buffers_.deformable_contact_forces.data,
                               deformable_force_scalars * sizeof(double),
                               cudaMemcpyDeviceToDevice),
                    "capturing checkpoint deformable contact forces");
        }
        if (have_affine_on_device && affine_wrench_scalars != 0) {
            RequireCudaStatus(
                    cudaMemcpy(checkpoint_affine_contact_wrenches_.data(),
                               device_buffers_.affine_contact_wrenches.data,
                               affine_wrench_scalars * sizeof(double),
                               cudaMemcpyDeviceToDevice),
                    "capturing checkpoint affine contact wrenches");
        }
        if (!have_deformable_on_device || !have_affine_on_device) {
            ExportDeviceReactions(
                    checkpoint_deformable_contact_forces_.data(),
                    checkpoint_affine_contact_wrenches_.data(),
                    !have_deformable_on_device,
                    !have_affine_on_device);
            world_->sync();
            RequireCudaStatus(
                    cudaGetLastError(),
                    "verifying libuipc CUDA state after capturing checkpoint "
                    "reactions");
        }
    } else {
        if (!contact_forces_current_ ||
            contact_force_host_frame_ != current_frame) {
            if (!deformable_attachment_vertices_.empty()) {
                fem_accessor_->copy_to(*fem_state_);
            }
            if (affine_count != 0) {
                affine_accessor_->copy_to(*affine_state_);
            }
            world_->sync();
            RefreshContactForces();
            contact_force_host_frame_ = current_frame;
            contact_forces_current_ = true;
        }
        checkpoint_contact_forces_host_ = contact_forces_;
        checkpoint_affine_contact_wrenches_host_ = affine_contact_wrenches_;
    }
    checkpoint_reactions_captured_ = true;
}

void Session::RestoreCachedReactions(bool export_deformable_contact,
                                     bool export_affine_wrench) {
    if (!checkpoint_reactions_captured_) {
        throw std::runtime_error(
                "libuipc batch restored reaction cache is not populated");
    }
    const std::size_t deformable_force_scalars =
            initial_fem_positions_.size() * 3;
    const std::size_t affine_wrench_scalars =
            initial_affine_transforms_.size() * 6;
    if (device_workspace_ != nullptr) {
        if (export_deformable_contact && deformable_force_scalars != 0) {
            if (checkpoint_deformable_contact_forces_.size() !=
                deformable_force_scalars) {
                throw std::runtime_error(
                        "libuipc checkpoint deformable contact force layout "
                        "changed");
            }
            RequireCudaStatus(
                    cudaMemcpy(device_buffers_.deformable_contact_forces.data,
                               checkpoint_deformable_contact_forces_.data(),
                               deformable_force_scalars * sizeof(double),
                               cudaMemcpyDeviceToDevice),
                    "restoring checkpoint deformable contact forces");
        }
        if (export_affine_wrench && affine_wrench_scalars != 0) {
            if (checkpoint_affine_contact_wrenches_.size() !=
                affine_wrench_scalars) {
                throw std::runtime_error(
                        "libuipc checkpoint affine contact wrench layout "
                        "changed");
            }
            RequireCudaStatus(
                    cudaMemcpy(device_buffers_.affine_contact_wrenches.data,
                               checkpoint_affine_contact_wrenches_.data(),
                               affine_wrench_scalars * sizeof(double),
                               cudaMemcpyDeviceToDevice),
                    "restoring checkpoint affine contact wrenches");
        }
        return;
    }
    if (checkpoint_contact_forces_host_.size() != deformable_force_scalars ||
        checkpoint_affine_contact_wrenches_host_.size() !=
                affine_wrench_scalars) {
        throw std::runtime_error(
                "libuipc host checkpoint reaction layout changed");
    }
    contact_forces_ = checkpoint_contact_forces_host_;
    affine_contact_wrenches_ = checkpoint_affine_contact_wrenches_host_;
    contact_force_host_frame_ = frame_;
    contact_forces_current_ = true;
    if (export_deformable_contact && deformable_force_scalars != 0) {
        RequireCudaStatus(
                cudaMemcpy(device_buffers_.deformable_contact_forces.data,
                           contact_forces_.data(),
                           deformable_force_scalars * sizeof(double),
                           cudaMemcpyHostToDevice),
                "restoring host checkpoint deformable contact forces");
    }
    if (export_affine_wrench && affine_wrench_scalars != 0) {
        RequireCudaStatus(
                cudaMemcpy(device_buffers_.affine_contact_wrenches.data,
                           affine_contact_wrenches_.data(),
                           affine_wrench_scalars * sizeof(double),
                           cudaMemcpyHostToDevice),
                "restoring host checkpoint affine contact wrenches");
    }
}

void Session::WriteDeviceState(std::uint32_t output_flags) {
    ValidateOutputFlags(output_flags);
    const std::size_t vertex_count = initial_fem_positions_.size();
    const std::size_t affine_count = initial_affine_transforms_.size();
    const bool export_deformable_state = HasOutputFlag(
            output_flags, IpcBatchSolverOutputDeformableState);
    const bool export_affine_state = HasOutputFlag(
            output_flags, IpcBatchSolverOutputAffineState);
    bool outputs_synchronized = false;
    if (export_deformable_state || export_affine_state) {
        if (export_deformable_state) {
            auto* position_output = static_cast<double*>(
                    device_buffers_.deformable_positions.data);
            auto* velocity_output = static_cast<double*>(
                    device_buffers_.deformable_velocities.data);
            for (const DeformableContactRange& range :
                 deformable_contact_ranges_) {
                fem_accessor_->copy_position_to(
                        DeviceView(
                                position_output +
                                        range.output_offset * 3,
                                range.vertex_count, sizeof(Vector3)),
                        static_cast<IndexT>(
                                range.backend_vertex_offset),
                        range.vertex_count);
                fem_accessor_->copy_velocity_to(
                        DeviceView(
                                velocity_output +
                                        range.output_offset * 3,
                                range.vertex_count, sizeof(Vector3)),
                        static_cast<IndexT>(
                                range.backend_vertex_offset),
                        range.vertex_count);
            }
        }
        if (export_affine_state && affine_count != 0) {
            affine_accessor_->copy_transform_to(
                    DeviceView(device_buffers_.affine_transforms,
                               affine_count, sizeof(Matrix4x4)),
                    0, affine_count);
        }
    }

    const std::size_t deformable_force_scalars = vertex_count * 3;
    const std::size_t affine_wrench_scalars = affine_count * 6;
    const bool export_deformable_contact = HasOutputFlag(
            output_flags,
            IpcBatchSolverOutputDeformableContactForces);
    const bool export_affine_wrench = HasOutputFlag(
            output_flags,
            IpcBatchSolverOutputAffineContactWrenches);
    if (export_deformable_contact || export_affine_wrench) {
        const auto reaction_start = SteadyClock::now();
        if (frame_ != 0 && exact_contact_wrench_) {
            if (restored_reactions_frame_.has_value() &&
                *restored_reactions_frame_ == frame_) {
                RestoreCachedReactions(
                        export_deformable_contact, export_affine_wrench);
            } else if (device_workspace_ != nullptr) {
                ExportDeviceReactions(
                        static_cast<double*>(
                                device_buffers_.deformable_contact_forces.data),
                        static_cast<double*>(
                                device_buffers_.affine_contact_wrenches.data),
                        export_deformable_contact,
                        export_affine_wrench);
            } else {
                if (!contact_forces_current_ ||
                    contact_force_host_frame_ != frame_) {
                    if (!deformable_attachment_vertices_.empty()) {
                        fem_accessor_->copy_to(*fem_state_);
                    }
                    if (affine_count != 0) {
                        affine_accessor_->copy_to(*affine_state_);
                    }
                    const auto sync_start = SteadyClock::now();
                    world_->sync();
                    last_state_sync_latency_ms_ +=
                            ElapsedMilliseconds(sync_start);
                    outputs_synchronized = true;
                    RefreshContactForces();
                    contact_force_host_frame_ = frame_;
                    contact_forces_current_ = true;
                }
                if (export_deformable_contact &&
                    deformable_force_scalars != 0) {
                    RequireCudaStatus(
                            cudaMemcpy(
                                    device_buffers_.deformable_contact_forces.data,
                                    contact_forces_.data(),
                                    deformable_force_scalars * sizeof(double),
                                    cudaMemcpyHostToDevice),
                            "uploading batched deformable contact forces");
                }
                if (export_affine_wrench && affine_wrench_scalars != 0) {
                    RequireCudaStatus(
                            cudaMemcpy(
                                    device_buffers_.affine_contact_wrenches.data,
                                    affine_contact_wrenches_.data(),
                                    affine_wrench_scalars * sizeof(double),
                                    cudaMemcpyHostToDevice),
                            "uploading batched affine contact wrenches");
                }
            }
            if (export_deformable_contact) {
                deformable_contact_force_frame_ = frame_;
            }
            if (export_affine_wrench) {
                affine_contact_wrench_frame_ = frame_;
            }
        } else {
            if (export_deformable_contact) {
                if (deformable_force_scalars != 0) {
                    RequireCudaStatus(
                            cudaMemset(
                                    device_buffers_.deformable_contact_forces
                                            .data,
                                    0,
                                    deformable_force_scalars * sizeof(double)),
                            "clearing batched deformable contact forces");
                }
                deformable_contact_force_frame_ = frame_;
            }
            if (export_affine_wrench) {
                if (affine_wrench_scalars != 0) {
                    RequireCudaStatus(
                            cudaMemset(
                                    device_buffers_.affine_contact_wrenches
                                            .data,
                                    0,
                                    affine_wrench_scalars * sizeof(double)),
                            "clearing batched affine contact wrenches");
                }
                affine_contact_wrench_frame_ = frame_;
            }
            contact_force_host_frame_ = frame_;
            contact_forces_current_ = frame_ == 0;
        }
        last_reaction_export_latency_ms_ +=
                ElapsedMilliseconds(reaction_start);
    }
    if (!outputs_synchronized) {
        const auto sync_start = SteadyClock::now();
        world_->sync();
        last_state_sync_latency_ms_ += ElapsedMilliseconds(sync_start);
    }
}

void Session::InitializeDeviceCouplingWorkspace() {
    std::vector<DeviceDeformableLayoutRange> deformable_layout_ranges;
    deformable_layout_ranges.reserve(deformable_contact_ranges_.size());
    for (const DeformableContactRange& range :
         deformable_contact_ranges_) {
        deformable_layout_ranges.push_back(
                DeviceDeformableLayoutRange{
                        range.output_offset,
                        range.backend_vertex_offset,
                        range.vertex_count});
    }
    std::vector<DeviceDeformableContactRange> deformable_ranges;
    if (exact_contact_wrench_) {
        deformable_ranges.reserve(deformable_contact_ranges_.size());
        for (const DeformableContactRange& range :
             deformable_contact_ranges_) {
            deformable_ranges.push_back(DeviceDeformableContactRange{
                    range.output_offset, range.vertex_count,
                    static_cast<std::int32_t>(range.global_vertex_offset)});
        }
    }

    std::vector<DeviceAffineContactRange> affine_ranges;
    if (exact_contact_wrench_) {
        affine_ranges.reserve(affine_contact_ranges_.size());
        for (const AffineContactRange& range : affine_contact_ranges_) {
            DeviceAffineContactRange value;
            value.output_offset = range.output_offset;
            value.global_vertex_offset =
                    static_cast<std::int32_t>(range.global_vertex_offset);
            value.local_vertices.reserve(range.local_vertices.size() * 3);
            for (const Vector3& vertex : range.local_vertices) {
                value.local_vertices.push_back(vertex.x());
                value.local_vertices.push_back(vertex.y());
                value.local_vertices.push_back(vertex.z());
            }
            value.local_center_of_mass[0] =
                    range.local_center_of_mass.x();
            value.local_center_of_mass[1] =
                    range.local_center_of_mass.y();
            value.local_center_of_mass[2] =
                    range.local_center_of_mass.z();
            affine_ranges.push_back(std::move(value));
        }
    }

    std::vector<DeviceAttachmentVertex> attachment_vertices;
    attachment_vertices.reserve(deformable_attachment_vertices_.size());
    for (const DeformableAttachmentVertex& attachment :
         deformable_attachment_vertices_) {
        DeviceAttachmentVertex value;
        value.deformable_output_offset =
                attachment.deformable_output_offset;
        value.affine_output_offset = attachment.affine_output_offset;
        value.link_local_position[0] = attachment.link_local_position.x();
        value.link_local_position[1] = attachment.link_local_position.y();
        value.link_local_position[2] = attachment.link_local_position.z();
        value.link_local_center_of_mass[0] =
                attachment.link_local_center_of_mass.x();
        value.link_local_center_of_mass[1] =
                attachment.link_local_center_of_mass.y();
        value.link_local_center_of_mass[2] =
                attachment.link_local_center_of_mass.z();
        value.vertex_mass = attachment.vertex_mass;
        value.strength_rate = attachment.strength_rate;
        attachment_vertices.push_back(value);
    }

    device_workspace_ = std::make_unique<DeviceCouplingWorkspace>(
            device_index_, initial_fem_positions_.size(),
            initial_affine_transforms_.size(),
            std::move(deformable_layout_ranges),
            std::move(deformable_ranges), std::move(affine_ranges),
            std::move(attachment_vertices));
}

}  // namespace gobot::libuipc_solver
