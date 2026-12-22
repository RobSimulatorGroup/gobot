/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "gobot/physics/ipc_solver_module_api.hpp"
#include "gobot/physics/ipc_batch_solver_module_api.hpp"
#include "libuipc_solver_mesh.hpp"

#include <uipc/core/contact_element.h>
#include <uipc/core/solver_diagnostics_feature.h>
#include <uipc/geometry/simplicial_complex_slot.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace uipc::core {
class AffineBodyStateAccessorFeature;
class ContactSystemFeature;
class Engine;
class FiniteElementExternalForceAccessorFeature;
class FiniteElementStateAccessorFeature;
class Scene;
class SoftPositionConstraintAccessorFeature;
class SoftTransformConstraintAccessorFeature;
class SolverControlFeature;
class SolverDiagnosticsFeature;
class SubsceneElement;
class World;
}  // namespace uipc::core

namespace gobot::libuipc_solver {

struct DeviceContactGradientView;
class DeviceCouplingWorkspace;

using SteadyClock = std::chrono::steady_clock;

inline double ElapsedMilliseconds(SteadyClock::time_point start) {
    return std::chrono::duration<double, std::milli>(
                   SteadyClock::now() - start)
            .count();
}

inline bool HasOutputFlag(std::uint32_t flags,
                          IpcBatchSolverOutputFlag flag) {
    return (flags & static_cast<std::uint32_t>(flag)) != 0;
}

bool DeviceNativeCouplingEnabled();
void ValidateOutputFlags(std::uint32_t flags);
std::string MakeBatchWorkspaceSuffix();
void RequireCudaStatus(int result, std::string_view operation);
void WriteError(char* destination, std::size_t capacity, std::string_view message);

template <typename Function>
bool Guard(char* error, std::size_t error_size, Function&& function) {
    try {
        function();
        return true;
    } catch (const std::exception& exception) {
        WriteError(error, error_size, exception.what());
        return false;
    } catch (...) {
        WriteError(error, error_size, "libuipc solver raised an unknown exception");
        return false;
    }
}

class PinnedDoubleBuffer final {
public:
    PinnedDoubleBuffer() = default;
    ~PinnedDoubleBuffer();

    PinnedDoubleBuffer(const PinnedDoubleBuffer&) = delete;
    PinnedDoubleBuffer& operator=(const PinnedDoubleBuffer&) = delete;

    void resize(std::size_t size);

    double* data() { return data_; }
    const double* data() const { return data_; }
    std::size_t size() const { return size_; }
    double& operator[](std::size_t index) { return data_[index]; }
    const double& operator[](std::size_t index) const { return data_[index]; }

private:
    double* data_{nullptr};
    std::size_t size_{0};
};

class DeviceDoubleBuffer final {
public:
    DeviceDoubleBuffer() = default;
    ~DeviceDoubleBuffer();

    DeviceDoubleBuffer(const DeviceDoubleBuffer&) = delete;
    DeviceDoubleBuffer& operator=(const DeviceDoubleBuffer&) = delete;

    void resize(std::uint32_t device_index, std::size_t size);

    double* data() { return data_; }
    const double* data() const { return data_; }
    std::size_t size() const { return size_; }

private:
    double* data_{nullptr};
    std::size_t size_{0};
    std::uint32_t device_index_{0};
};

struct BodyRecord {
    std::string path;
    std::size_t offset{0};
    std::size_t count{0};
};

struct DeformableContactRange {
    std::size_t output_offset{0};
    std::size_t backend_vertex_offset{0};
    std::size_t vertex_count{0};
    uipc::S<uipc::geometry::SimplicialComplexSlot> geometry;
    uipc::IndexT global_vertex_offset{-1};
};

struct AffineContactRange {
    std::size_t output_offset{0};
    std::size_t vertex_count{0};
    uipc::S<uipc::geometry::SimplicialComplexSlot> geometry;
    uipc::IndexT global_vertex_offset{-1};
    std::vector<uipc::Vector3> local_vertices;
    uipc::Vector3 local_center_of_mass{uipc::Vector3::Zero()};
};

struct DeformableAttachmentSpec {
    std::string path;
    std::string deformable_path;
    std::string rigid_link_path;
    std::size_t proxy_index{0};
    double strength_rate{0.0};
    std::vector<uipc::IndexT> vertex_indices;
};

struct DeformableAttachmentAim {
    uipc::IndexT local_vertex{0};
    std::string rigid_link_path;
    std::size_t environment{0};
    std::size_t affine_output_offset{0};
    uipc::Vector3 link_local_position{uipc::Vector3::Zero()};
};

struct DeformableAttachmentVertex {
    std::size_t deformable_output_offset{0};
    std::string rigid_link_path;
    std::size_t environment{0};
    std::size_t affine_output_offset{0};
    uipc::Vector3 link_local_position{uipc::Vector3::Zero()};
    uipc::Vector3 link_local_center_of_mass{uipc::Vector3::Zero()};
    double vertex_mass{0.0};
    double strength_rate{0.0};
};

struct ContactGradientBuffer {
    std::string primitive_type;
    std::unique_ptr<uipc::geometry::Geometry> geometry;
};

struct ContactElementRecord {
    double friction{0.0};
    uipc::core::ContactElement element;
    std::uint32_t contact_type{0};
    std::uint32_t contact_affinity{0};
    bool always_enabled{false};
    bool deformable{false};
};

bool ContactMasksMatch(const ContactElementRecord& first,
                       const ContactElementRecord& second);

struct WorkspaceLease {
    std::filesystem::path path;
    bool owned{false};

    ~WorkspaceLease() {
        if (!owned) {
            return;
        }
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

struct AffineTarget {
    uipc::Matrix4x4 initial{uipc::Matrix4x4::Identity()};
    uipc::Matrix4x4 value{uipc::Matrix4x4::Identity()};
};

struct JointTarget {
    double initial{0.0};
    double value{0.0};
    std::string state_attribute;
    std::string aim_attribute;
    uipc::S<uipc::geometry::SimplicialComplexSlot> geometry;
};

class Session final {
public:
    Session(const IpcSolverArtifactView& artifact,
            const IpcSolverModuleConfig& config,
            std::size_t environment_count = 1,
            bool external_affine_proxies = false,
            std::string workspace_suffix = {},
            std::string contact_constitution = "ipc",
            double al_ipc_mu_scale_fem = 5.0e7,
            double al_ipc_mu_scale_abd = 1.0e5,
            double al_ipc_toi_threshold = 0.1,
            double al_ipc_alpha_lower_bound = 1.0e-6,
            double al_ipc_decay_factor = 0.3,
            std::uint32_t newton_max_iterations = 16,
            std::uint32_t line_search_max_iterations = 8,
            double linear_system_tolerance_rate = 1.0e-3,
            bool strict_convergence = false,
            std::uint32_t output_flags = IpcBatchSolverOutputAll);
    ~Session();

    void Step(std::uint32_t steps);
    void Reset();
    void SetAffineTarget(std::string_view path, const double* row_major);
    void SetJointTarget(std::string_view path, double position);

    const std::vector<BodyRecord>& DeformableBodies() const { return deformable_bodies_; }
    const std::vector<BodyRecord>& AffineBodies() const { return affine_bodies_; }
    const std::vector<double>& Positions() const { return positions_; }
    const std::vector<double>& Velocities() const { return velocities_; }
    const std::vector<double>& ContactForces() const { return contact_forces_; }
    const std::vector<double>& AffineTransforms() const { return affine_transforms_; }
    std::uint64_t Frame() const { return frame_; }
    double LastStepLatencyMs() const { return last_step_latency_ms_; }
    bool IsValid() const;
    std::size_t EnvironmentCount() const { return environment_count_; }
    const std::string& ContactConstitution() const { return contact_constitution_; }
    bool ExactContactWrench() const { return exact_contact_wrench_; }
    uipc::core::SolverDiagnostics GetSolverDiagnostics() const;
    void SetRuntimeOptions(const IpcBatchSolverRuntimeOptions& options);
    std::size_t StaticColliderCountPerEnvironment() const {
        return static_collider_count_per_environment_;
    }

    void BindDeviceBuffers(const IpcBatchSolverModuleBuffers& buffers);
    void StepDevice(std::uint32_t steps);
    void ResetDevice();
    void CaptureDeviceCheckpoint();
    void RewindDeviceCheckpoint();
    void CommitDeviceCheckpoint();
    bool CheckpointActive() const { return checkpoint_frame_.has_value(); }
    void SynchronizeDevice();
    void SetOutputFlags(std::uint32_t output_flags);
    void RefreshOutputs(std::uint32_t output_flags);

    std::uint32_t OutputFlags() const { return output_flags_; }
    std::uint64_t DeformableContactForceFrame() const {
        return deformable_contact_force_frame_;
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
    bool DeviceNativeCoupling() const {
        return device_native_coupling_enabled_;
    }
    std::size_t DeviceWorkspaceAllocationCount() const;

private:
    void ActivateDevice() const;
    void UploadAffineTargetsAndTwists();
    void UploadAffineTargetsAndTwistsHost();
    void ExportDeviceReactions(double* deformable_contact_forces_out,
                               double* affine_contact_wrenches_out,
                               bool export_deformable_contact,
                               bool export_affine_wrench);
    void CaptureCheckpointReactions();
    void RestoreCachedReactions(bool export_deformable_contact,
                                bool export_affine_wrench);
    void WriteDeviceState(std::uint32_t output_flags);
    void InitializeDeviceCouplingWorkspace();

    static void ValidateConfig(const IpcSolverModuleConfig& config);
    static std::string AffineEnvironmentKey(std::size_t environment,
                                            std::string_view path);
    static std::string ResolveWorkspace(const IpcSolverModuleConfig& config);
    static void ConfigureLibuipc(const IpcSolverModuleConfig& config);
    const IpcSolverArtifactBlobView& FindBlob(
            std::string_view id,
            std::string_view expected_encoding,
            std::string_view description) const;

    TriangleMeshData DecodeCollisionShape(const nlohmann::json& shape,
                                          std::string_view description) const;
    static nlohmann::json SelectExternalAffineRobots(const nlohmann::json& manifest);
    static std::vector<DeformableAttachmentSpec> ParseDeformableAttachments(
            const nlohmann::json& bodies,
            const nlohmann::json& couplings,
            const nlohmann::json& attachments);
    static std::vector<double> ComputeVertexMasses(const TetMeshData& mesh,
                                                   double density);
    static std::vector<double> ComputeVertexMasses(const TriangleMeshData& mesh,
                                                   double density,
                                                   double thickness);
    void BuildDeformables(
            const nlohmann::json& bodies,
            const std::vector<DeformableAttachmentSpec>& attachment_specs,
            const uipc::core::ContactElement& contact,
            const std::vector<uipc::core::SubsceneElement>& subscenes,
            const IpcSolverModuleConfig& config);
    void BuildAffineBodies(
            const nlohmann::json& robots,
            const uipc::core::ContactElement& contact,
            const IpcSolverModuleConfig& config,
            const std::vector<uipc::core::SubsceneElement>& subscenes);
    void BuildStaticColliders(
            const nlohmann::json& colliders,
            const uipc::core::ContactElement& deformable_contact,
            const IpcSolverModuleConfig& config,
            const std::vector<uipc::core::SubsceneElement>& subscenes);
    void BuildAffineEnvironment(
            const nlohmann::json& robots,
            const uipc::core::ContactElement& contact,
            const IpcSolverModuleConfig& config,
            const uipc::core::SubsceneElement& subscene,
            std::size_t environment,
            std::size_t* global_body_offset);
    void ValidateDeformableAttachmentMappings(
            const std::vector<DeformableAttachmentSpec>& attachment_specs);
    void ResolveDeformableBackendLayout();

    void InitializeAccessors();
    void InitializeContactForceExport(double fixed_time_step);
    std::optional<std::size_t> FindDeformableVertex(
            uipc::IndexT global_vertex) const;
    std::optional<std::pair<std::size_t, std::size_t>> FindAffineVertex(
            uipc::IndexT global_vertex) const;
    void RefreshContactForces();
    void AccumulateDeformableAttachmentWrenches();
    void Refresh(bool refresh_contact_forces);

    std::unordered_map<std::string, IpcSolverArtifactBlobView> blobs_;
    WorkspaceLease tactile_workspace_;
    std::unique_ptr<uipc::core::Engine> engine_;
    std::unique_ptr<uipc::core::World> world_;
    std::unique_ptr<uipc::core::Scene> scene_;
    std::shared_ptr<uipc::core::FiniteElementStateAccessorFeature> fem_accessor_;
    std::shared_ptr<uipc::core::FiniteElementExternalForceAccessorFeature>
            external_force_accessor_;
    std::shared_ptr<uipc::core::AffineBodyStateAccessorFeature> affine_accessor_;
    std::shared_ptr<uipc::core::ContactSystemFeature> contact_system_;
    std::shared_ptr<uipc::core::SoftPositionConstraintAccessorFeature>
            soft_position_accessor_;
    std::shared_ptr<uipc::core::SoftTransformConstraintAccessorFeature>
            soft_transform_accessor_;
    std::shared_ptr<uipc::core::SolverDiagnosticsFeature> solver_diagnostics_;
    std::shared_ptr<uipc::core::SolverControlFeature> solver_control_;
    std::unique_ptr<uipc::geometry::SimplicialComplex> fem_state_;
    std::unique_ptr<uipc::geometry::SimplicialComplex> affine_state_;
    std::vector<BodyRecord> deformable_bodies_;
    std::vector<DeformableContactRange> deformable_contact_ranges_;
    std::vector<std::vector<DeformableAttachmentAim>> attachment_aims_by_geometry_;
    std::vector<DeformableAttachmentVertex> deformable_attachment_vertices_;
    std::vector<AffineContactRange> affine_contact_ranges_;
    std::vector<BodyRecord> affine_bodies_;
    std::vector<std::vector<ContactElementRecord>>
            proxy_contact_elements_by_environment_;
    std::vector<ContactGradientBuffer> contact_gradient_buffers_;
    std::vector<DeviceContactGradientView> device_contact_gradient_views_;
    std::unordered_map<std::string, std::shared_ptr<AffineTarget>> affine_targets_;
    std::vector<std::shared_ptr<AffineTarget>> external_affine_targets_;
    std::unordered_map<std::string, std::shared_ptr<JointTarget>> joint_targets_;
    std::unordered_map<std::string, std::size_t> affine_output_offsets_;
    std::vector<uipc::Vector3> initial_fem_positions_;
    std::vector<uipc::Matrix4x4> initial_affine_transforms_;
    std::vector<uipc::Matrix4x4> attachment_target_transforms_;
    std::vector<double> positions_;
    std::vector<double> velocities_;
    std::vector<double> contact_forces_;
    std::vector<double> affine_contact_wrenches_;
    std::vector<double> affine_transforms_;
    PinnedDoubleBuffer target_row_major_;
    PinnedDoubleBuffer target_twists_;
    std::unique_ptr<DeviceCouplingWorkspace> device_workspace_;
    std::optional<std::uint64_t> checkpoint_frame_;
    std::vector<uipc::Matrix4x4> checkpoint_affine_targets_;
    std::vector<uipc::Matrix4x4> checkpoint_attachment_targets_;
    DeviceDoubleBuffer checkpoint_deformable_contact_forces_;
    DeviceDoubleBuffer checkpoint_affine_contact_wrenches_;
    std::vector<double> checkpoint_contact_forces_host_;
    std::vector<double> checkpoint_affine_contact_wrenches_host_;
    std::optional<std::uint64_t> restored_reactions_frame_;
    IpcBatchSolverModuleBuffers device_buffers_{};
    double inverse_time_step_squared_{0.0};
    std::uint64_t frame_{0};
    std::uint64_t contact_force_host_frame_{0};
    std::uint64_t deformable_contact_force_frame_{0};
    std::uint64_t affine_contact_wrench_frame_{0};
    double last_step_latency_ms_{0.0};
    double last_target_staging_latency_ms_{0.0};
    double last_ipc_advance_latency_ms_{0.0};
    double last_reaction_export_latency_ms_{0.0};
    double last_state_sync_latency_ms_{0.0};
    std::size_t environment_count_{1};
    std::size_t static_collider_count_per_environment_{0};
    std::uint32_t device_index_{0};
    bool external_affine_proxies_{false};
    std::string contact_constitution_{"ipc"};
    bool exact_contact_wrench_{true};
    bool device_native_coupling_enabled_{true};
    std::uint32_t output_flags_{IpcBatchSolverOutputAll};
    bool contact_forces_current_{true};
    bool checkpoint_reactions_captured_{false};
    bool device_buffers_bound_{false};
    bool initial_state_dumped_{false};
    bool has_tactile_{false};
    std::vector<std::vector<ContactElementRecord>> tactile_contact_elements_;
};

}  // namespace gobot::libuipc_solver
