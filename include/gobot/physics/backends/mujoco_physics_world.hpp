/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gobot/physics/physics_world.hpp"
#include "gobot/physics/joint_controller.hpp"

#ifdef GOBOT_HAS_MUJOCO
namespace gobot::mujoco_detail { class MuJoCoBatch; }
#endif

namespace gobot {

class GOBOT_EXPORT MuJoCoPhysicsWorld : public PhysicsWorld {
    GOBCLASS(MuJoCoPhysicsWorld, PhysicsWorld)

public:
    struct Diagnostics {
        RealType timestep{0.0};
        Vector3 gravity{Vector3::Zero()};
        PhysicsSolverType solver{PhysicsSolverType::ProjectedGaussSeidel};
        PhysicsIntegratorType integrator{PhysicsIntegratorType::Euler};
        PhysicsFrictionConeType cone{PhysicsFrictionConeType::Pyramidal};
        PhysicsJacobianType jacobian{PhysicsJacobianType::Dense};
        int iterations{0};
        int line_search_iterations{0};
        int no_slip_iterations{0};
        int convex_collision_iterations{0};
        RealType tolerance{0.0};
        RealType line_search_tolerance{0.0};
        RealType no_slip_tolerance{0.0};
        RealType convex_collision_tolerance{0.0};
        RealType impedance_ratio{0.0};
        bool enable_multiccd{true};
        bool disable_nativeccd{false};
        bool disable_gravity{false};
        bool enable_sleep{false};
        bool enable_contact_override{false};
        RealType override_margin{0.0};
        Vector2 override_solref{0.0, 0.0};
        std::vector<RealType> override_solimp;
        std::vector<RealType> override_friction;
        std::uint64_t arena_memory_bytes{0};
        int actuator_count{0};
        RealType first_position_actuator_stiffness{0.0};
        int first_position_actuator_control_limited{0};
        Vector2 first_position_actuator_control_range{0.0, 0.0};
        int first_position_actuator_force_limited{0};
        Vector2 first_position_actuator_force_range{0.0, 0.0};
        RealType first_position_actuator_control_value{0.0};
        RealType first_controllable_joint_damping{0.0};
        Vector3 first_collision_friction{0.0, 0.0, 0.0};
        int first_collision_contact_dimension{0};
        Vector2 first_collision_solref{0.0, 0.0};
        std::vector<RealType> first_collision_solimp;
    };

    MuJoCoPhysicsWorld();

    ~MuJoCoPhysicsWorld() override;

    static bool IsBackendAvailable();

    static std::string GetUnavailableReason();

    PhysicsBackendType GetBackendType() const override;

    bool IsAvailable() const override;

    const std::string& GetLastError() const override;

    PhysicsBackendCapabilities GetCapabilities() const override;

    const PhysicsSceneArtifact* GetSceneArtifact() const override;

    void SetSettings(const PhysicsWorldSettings& settings) override;

    bool Build(PhysicsSceneSnapshot scene_snapshot) override;

    bool BuildFromCompiledBundle(
            PhysicsSceneSnapshot scene_snapshot,
            const PhysicsBundleContract& contract,
            PhysicsBundleVerificationReport* out_report = nullptr) override;

    bool QueryGeneralizedState(PhysicsGeneralizedState* out_state,
                               std::size_t environment_index = 0) const override;

    bool RestoreCompatibleState(const PhysicsSceneState& previous_state) override;

    void Reset() override;

    PhysicsStepResult Step(RealType delta_time) override;

    bool ConfigureEnvironmentBatch(std::size_t environment_count) override;

    std::size_t GetEnvironmentCount() const override;

    const PhysicsSceneState* GetEnvironmentState(std::size_t environment_index) const override;

    bool ResetEnvironment(std::size_t environment_index) override;

    bool StepEnvironment(std::size_t environment_index, RealType delta_time) override;

    bool StepEnvironmentBatch(RealType delta_time,
                              std::uint64_t ticks = 1,
                              std::size_t worker_count = 0) override;

    Ref<PhysicsRuntimeCheckpoint> CaptureCheckpoint() const override;

    bool RestoreCheckpoint(
            const Ref<PhysicsRuntimeCheckpoint>& checkpoint,
            const std::vector<std::size_t>& environment_indices = {}) override;

    std::size_t ResolveEnvironmentBatchWorkerCount(std::size_t worker_count) const override;

    bool ResetJointState(const std::string& robot_name,
                         const std::string& joint_name,
                         RealType position,
                         RealType velocity = 0.0) override;

    bool ResetEnvironmentJointState(std::size_t environment_index,
                                    const std::string& robot_name,
                                    const std::string& joint_name,
                                    RealType position,
                                    RealType velocity = 0.0) override;

    bool ResetLinkState(const std::string& robot_name,
                        const std::string& link_name,
                        const Vector3& position,
                        const Quaternion& orientation = Quaternion::Identity(),
                        const Vector3& linear_velocity = Vector3::Zero(),
                        const Vector3& angular_velocity = Vector3::Zero()) override;

    bool ResetEnvironmentLinkState(std::size_t environment_index,
                                   const std::string& robot_name,
                                   const std::string& link_name,
                                   const Vector3& position,
                                   const Quaternion& orientation = Quaternion::Identity(),
                                   const Vector3& linear_velocity = Vector3::Zero(),
                                   const Vector3& angular_velocity = Vector3::Zero()) override;

    bool WriteEnvironmentLinkVelocity(std::size_t environment_index,
                                      const std::string& robot_name,
                                      const std::string& link_name,
                                      const Vector3& linear_velocity,
                                      const Vector3& angular_velocity) override;

    bool ResetEnvironmentRobotStates(const std::vector<PhysicsEnvironmentRobotResetState>& reset_states) override;

    bool SetEnvironmentJointControl(std::size_t environment_index,
                                    const std::string& robot_name,
                                    const std::string& joint_name,
                                    PhysicsJointControlMode control_mode,
                                    RealType target) override;

    bool SetJointCommand(const std::string& robot_name,
                         const std::string& joint_name,
                         const JointControllerCommand& command) override;

    bool SetEnvironmentJointCommand(std::size_t environment_index,
                                    const std::string& robot_name,
                                    const std::string& joint_name,
                                    const JointControllerCommand& command) override;

    bool SetJointGains(const std::string& robot_name,
                       const std::string& joint_name,
                       const JointControllerGains& gains) override;

    bool SetEnvironmentJointGains(std::size_t environment_index,
                                  const std::string& robot_name,
                                  const std::string& joint_name,
                                  const JointControllerGains& gains) override;

    bool ClearJointGains(const std::string& robot_name,
                         const std::string& joint_name) override;

    bool ClearEnvironmentJointGains(std::size_t environment_index,
                                    const std::string& robot_name,
                                    const std::string& joint_name) override;

    bool SetEnvironmentJointControls(const std::string& robot_name,
                                     const std::vector<std::string>& joint_names,
                                     PhysicsJointControlMode control_mode,
                                     const std::vector<RealType>& targets,
                                     std::size_t environment_count) override;

    bool StepRobotBatch(const PhysicsRobotBatchStepRequest& request,
                        PhysicsRobotBatchStepResult& result) override;

    bool SetLinkExternalForce(const std::string& robot_name,
                              const std::string& link_name,
                              const Vector3& point,
                              const Vector3& force) override;

    bool SetEnvironmentLinkExternalForce(std::size_t environment_index,
                                         const std::string& robot_name,
                                         const std::string& link_name,
                                         const Vector3& point,
                                         const Vector3& force) override;

    bool SetLinkSpringForce(const std::string& robot_name,
                            const std::string& link_name,
                            const Vector3& local_point,
                            const Vector3& target_point,
                            const Vector3& force_hint) override;

    bool SetEnvironmentLinkSpringForce(std::size_t environment_index,
                                       const std::string& robot_name,
                                       const std::string& link_name,
                                       const Vector3& local_point,
                                       const Vector3& target_point,
                                       const Vector3& force_hint) override;

    void ClearExternalForces() override;

    bool ClearEnvironmentExternalForces(std::size_t environment_index) override;

    DynamicAttachmentPoolCapacity GetDynamicAttachmentPoolCapacity() const override;

    std::uint64_t GetArenaMemoryBytes() const override;

    DynamicAttachmentHandle CreateDynamicAttachment(
            const DynamicAttachmentSpec& spec,
            std::size_t environment_index = 0,
            std::string* out_error = nullptr) override;

    bool RebindDynamicAttachment(
            DynamicAttachmentHandle handle,
            const DynamicAttachmentSpec& spec,
            std::size_t environment_index = 0,
            DynamicAttachmentHandle* out_new_handle = nullptr,
            std::string* out_error = nullptr) override;

    bool ReleaseDynamicAttachment(
            DynamicAttachmentHandle handle,
            std::size_t environment_index = 0,
            std::string* out_error = nullptr) override;

    bool UpdateDynamicAttachmentCompliance(
            DynamicAttachmentHandle handle,
            const DynamicAttachmentCompliance& compliance,
            std::size_t environment_index = 0,
            std::string* out_error = nullptr) override;

    void ClearDynamicAttachments(std::size_t environment_index = 0) override;

    const DynamicAttachmentState* GetDynamicAttachmentState(
            DynamicAttachmentHandle handle,
            std::size_t environment_index = 0) const override;

    AttachmentPadEngagementResult QueryAttachmentPadEngagement(
            const AttachmentPadRef& pad,
            const AttachmentPadContactOptions& options = {},
            std::size_t environment_index = 0) const override;

    DynamicAttachmentHandle AttachAttachmentPad(
            const AttachmentPadRef& pad,
            const AttachmentPadContactOptions& options = {},
            std::size_t environment_index = 0,
            AttachmentPadEngagementResult* out_engagement = nullptr,
            std::string* out_error = nullptr) override;

    bool ReleaseAttachmentPad(
            const AttachmentPadRef& pad,
            std::size_t environment_index = 0,
            std::string* out_error = nullptr) override;

    const AttachmentPadState* GetAttachmentPadState(
            const AttachmentPadRef& pad,
            std::size_t environment_index = 0) const override;

    AttachmentPadWrench QueryAttachmentPadWrench(
            const AttachmentPadRef& pad,
            const std::optional<Vector3d>& reference_point_world = std::nullopt,
            std::size_t environment_index = 0) const override;

    bool SetAttachmentPadObservationFault(
            const AttachmentPadRef& pad,
            bool faulted,
            AttachmentWrenchInvalidReason reason = AttachmentWrenchInvalidReason::MissingEqualityRows,
            std::size_t environment_index = 0,
            std::string* out_error = nullptr) override;

    PhysicsRaycastHit RaycastTerrain(const PhysicsRaycastQuery& query) const override;

    Diagnostics GetDiagnostics() const;

protected:
    bool ApplyDynamicAttachmentCreateWithHandle(
            DynamicAttachmentHandle handle,
            const DynamicAttachmentSpec& spec,
            std::size_t environment_index,
            std::string* out_error) override;

    bool ApplyDynamicAttachmentRebindWithHandle(
            DynamicAttachmentHandle old_handle,
            DynamicAttachmentHandle new_handle,
            const DynamicAttachmentSpec& spec,
            std::size_t environment_index,
            std::string* out_error) override;

    void ApplyDynamicAttachmentClearWithBarrier(
            std::size_t environment_index,
            std::uint64_t generation_barrier) override;

    PhysicsRaycastHit RaycastTerrainForSensor(const PhysicsRaycastQuery& query,
                                              std::size_t environment_index) const override;

private:
#ifdef GOBOT_HAS_MUJOCO
    struct RobotBatchLayout;

    void BuildJointBindings();

    void BuildSensorBindings();

    void BuildLinkBindings();

    void BuildShapeBindings();

    void BuildAttachmentPadBindings();

    std::string GetRobotPrefix(std::size_t robot_index) const;

    bool IsEnvironmentIndexValid(std::size_t environment_index) const;

    PhysicsSceneState& EnvironmentState(std::size_t environment_index);

    const PhysicsSceneState& EnvironmentState(std::size_t environment_index) const;

    void* ModelForEnvironment(std::size_t environment_index) const;

    void* DataForEnvironment(std::size_t environment_index) const;

    PhysicsStepResult StepEnvironmentTick(std::size_t environment_index, RealType delta_time);

    void ApplyControlsToMuJoCo(std::size_t environment_index, RealType delta_time);

    void ApplyControlsToMuJoCoInternal(std::size_t environment_index,
                                       RealType delta_time,
                                       bool advance_controller_state);

    void ApplyExternalForcesToMuJoCo(std::size_t environment_index);

    void FreeModel();

    void SyncStateFromMuJoCo(std::size_t environment_index, bool force_sensor_resample = false);

    void WriteStateToMuJoCoBuffers(std::size_t environment_index);

    void SyncStateToMuJoCo(std::size_t environment_index);

    void RestoreAuthoritativeInitialStateToMuJoCo(std::size_t environment_index);

    void SyncContactsFromMuJoCo(std::size_t environment_index);

    void SyncSensorsFromMuJoCo(std::size_t environment_index, bool force_sensor_resample = false);

    bool HasEnabledBatchSensors() const;

    bool HasAnySensorDueForEnvironment(std::size_t environment_index) const;

    void SyncSensorsForBatchTick(std::size_t environment_index);

    void SyncDynamicAttachmentsFromMuJoCo(std::size_t environment_index);

    void SyncAttachmentPadStatesFromMuJoCo(std::size_t environment_index);

    void EvaluateAttachmentPadsAfterStep(std::size_t environment_index, double sim_dt_s);

    void InitializeAttachmentPadStatesForEnvironment(std::size_t environment_index);

    void NotifyDynamicAttachmentReleasedOrCleared(std::size_t environment_index,
                                                  DynamicAttachmentHandle released_handle);

    void NotifyDynamicAttachmentRebound(std::size_t environment_index,
                                        DynamicAttachmentHandle old_handle,
                                        DynamicAttachmentHandle new_handle,
                                        const DynamicAttachmentSpec& spec,
                                        double attached_at_time_s);

    std::optional<std::size_t> FindAttachmentPadBindingIndex(const AttachmentPadRef& pad) const;

    bool ResolveDynamicAttachmentBodyId(const DynamicAttachmentBodyRef& ref,
                                        int* out_body_id,
                                        std::string* out_error) const;

    bool ValidateDynamicAttachmentSpec(const DynamicAttachmentSpec& spec,
                                       std::size_t environment_index,
                                       std::optional<std::uint32_t> ignore_slot_for_duplicate_id,
                                       int* out_body_a_id,
                                       int* out_body_b_id,
                                       std::string* out_error) const;

    bool WriteDynamicAttachmentSlot(std::size_t environment_index,
                                    std::uint32_t slot,
                                    DynamicAttachmentHandle handle,
                                    const DynamicAttachmentSpec& spec,
                                    int body_a_id,
                                    int body_b_id,
                                    std::string* out_error);

    void ResetDynamicAttachmentSlotInMuJoCo(std::size_t environment_index, std::uint32_t slot);

    void RestoreBaselineDynamicEqualities(std::size_t environment_index);

    void InitializeDynamicAttachmentStatesForEnvironment(std::size_t environment_index);

    std::uint64_t AllocateNextDynamicAttachmentGeneration(std::size_t environment_index,
                                                          std::uint32_t slot) const;

    void AdvanceDynamicAttachmentGenerationBarrier(std::size_t environment_index,
                                                   std::uint64_t min_barrier = 0);

    void MarkDynamicAttachmentsStepped(std::size_t environment_index);

    struct MuJoCoDynamicAttachmentSlot {
        bool active{false};
        bool pending_first_step{false};
        DynamicAttachmentType type{DynamicAttachmentType::Weld};
        DynamicAttachmentHandle handle;
        int body_a_id{-1};
        int body_b_id{-1};
        std::string attachment_id;
        DynamicAttachmentBodyRef body_a;
        DynamicAttachmentBodyRef body_b;
        double attached_at_time_s{0.0};
        DynamicAttachmentCompliance compliance;
    };

    PhysicsRaycastHit RaycastTerrainWithMuJoCo(const PhysicsRaycastQuery& query,
                                               std::size_t environment_index,
                                               bool use_authored_terrain_name = false) const;

    struct MuJoCoJointBinding {
        std::size_t robot_index{0};
        std::size_t joint_index{0};
        int mujoco_joint_id{-1};
        int motor_actuator_id{-1};
        int position_actuator_id{-1};
        int velocity_actuator_id{-1};
        std::vector<int> all_actuator_ids;
        bool position_actuator_is_standard{false};
        bool velocity_actuator_is_standard{false};
        bool supports_unified_torque_control{false};
        std::string unified_torque_control_error;
        RealType position_stiffness{0.0};
        RealType position_damping{0.0};
        RealType velocity_damping{0.0};
        RealType passive_damping{0.0};
        int qpos_address{-1};
        int dof_address{-1};
        int joint_type{-1};
        std::vector<JointController> controllers;
    };

    const MuJoCoJointBinding* FindJointBinding(const std::string& robot_name,
                                               const std::string& joint_name) const;

    bool ValidateUnifiedTorqueControlTopology(const std::string& robot_name,
                                              const std::string& joint_name,
                                              std::string* error) const;

    JointControllerGains ResolveEffectiveJointGains(const MuJoCoJointBinding& binding,
                                                    const PhysicsJointState& joint_state,
                                                    PhysicsJointControlMode effective_mode) const;

    void ResetJointControllerState(std::size_t environment_index,
                                   const std::string& robot_name,
                                   const std::string& joint_name);

    struct MuJoCoLinkBinding {
        std::size_t robot_index{0};
        std::size_t link_index{0};
        int body_id{-1};
    };

    struct MuJoCoShapeBinding {
        int geom_id{-1};
        std::string name;
        std::string scene_path;
        std::uint64_t stable_id{0};
    };

    struct MuJoCoSensorComponentBinding {
        int sensor_id{-1};
        std::size_t value_offset{0};
    };

    struct MuJoCoSensorBinding {
        std::size_t robot_index{0};
        std::size_t sensor_index{0};
        std::vector<MuJoCoSensorComponentBinding> components;
    };

    struct MuJoCoRaycastSensorBinding {
        bool is_loose{false};
        std::size_t robot_index{0};
        std::size_t sensor_index{0};
        int parent_body_id{-1};
        std::size_t parent_link_index{0};
    };

    struct MuJoCoAttachmentPadBinding {
        std::size_t pad_state_index{0};
        std::size_t robot_index{0};
        std::size_t pad_index{0};
        int host_body_id{-1};
        Vector3d pad_in_link_position{Vector3d::Zero()};
        Quaterniond pad_in_link_rotation{Quaterniond::Identity()};
        Vector3d pad_normal_local{0.0, 0.0, 1.0};
        std::vector<Vector3d> contact_point_offsets;
        AttachmentPadMechanism mechanism{AttachmentPadMechanism::Vacuum};
        DynamicAttachmentType constraint_type{DynamicAttachmentType::Weld};
        bool enabled{true};
        double engagement_distance{0.015};
        double max_alignment_angle_deg{25.0};
        std::uint32_t min_engaged_points{1};
        AttachmentPadOverloadLimits overload_limits;
        DynamicAttachmentCompliance compliance;
        std::string robot_name;
        std::string pad_name;
        std::string host_link_name;
    };

    struct MuJoCoAttachmentPadRuntimeSlot {
        bool attached{false};
        DynamicAttachmentHandle active_handle;
        DynamicAttachmentBodyRef attached_body;
        double attached_at_time_s{0.0};
        bool has_measured_pad_frame{false};
        Vector3d last_pad_origin_world{Vector3d::Zero()};
        Eigen::Matrix3d last_pad_rotation_world{Eigen::Matrix3d::Identity()};
        bool last_direct_contact_valid{false};
        std::uint32_t last_direct_contact_count{0};
        Vector3d last_direct_contact_force_world{Vector3d::Zero()};
        Vector3d last_direct_contact_torque_pad_origin_world{Vector3d::Zero()};
        AttachmentPadWrench wrench;
        AttachmentPadOverloadState overload;
    };

    struct MuJoCoRobotBinding {
        std::size_t robot_index{0};
        std::string prefix;
    };
#endif

    std::size_t ResolveBatchWorkerCount(std::size_t requested_workers,
                                        std::size_t environment_count) const;

    bool StepEnvironmentBatchInternal(RealType delta_time,
                                      std::uint64_t ticks,
                                      std::size_t worker_count);

    using BatchEnvironmentTask = std::function<void(std::size_t)>;

    bool RunEnvironmentBatchTask(std::size_t environment_count,
                                 std::size_t worker_count,
                                 BatchEnvironmentTask task);

    bool available_{false};
    mutable PhysicsSceneArtifact scene_artifact_;

#ifdef GOBOT_HAS_MUJOCO
    struct PendingArtifactState;
    mutable std::mutex artifact_mutex_;
    mutable bool artifact_xml_ready_{false};
    mutable std::unique_ptr<PendingArtifactState> pending_artifact_;
    void* model_{nullptr};
    std::unique_ptr<mujoco_detail::MuJoCoBatch> batch_runtime_;
    std::vector<PhysicsSceneState> environment_states_;
    std::vector<std::vector<PhysicsExternalForce>> env_external_forces_;
    std::vector<std::vector<PhysicsContactState>> env_contact_recycle_pools_;
    std::vector<MuJoCoRobotBinding> robot_bindings_;
    std::vector<MuJoCoJointBinding> joint_bindings_;
    std::vector<MuJoCoLinkBinding> link_bindings_;
    std::vector<int> body_id_to_link_binding_;
    std::vector<MuJoCoShapeBinding> shape_bindings_;
    std::vector<int> geom_id_to_shape_binding_;
    std::vector<std::string> terrain_geom_id_to_name_;
    std::vector<MuJoCoSensorBinding> sensor_bindings_;
    std::vector<MuJoCoRaycastSensorBinding> raycast_sensor_bindings_;
    std::unordered_map<std::string, int> link_body_id_lookup_;
    std::vector<MuJoCoAttachmentPadBinding> attachment_pad_bindings_;
    std::vector<std::vector<MuJoCoAttachmentPadRuntimeSlot>> env_attachment_pads_;
    DynamicAttachmentPoolCapacity dynamic_attachment_capacity_{};
    std::vector<int> dynamic_attachment_eq_ids_;
    std::vector<std::vector<MuJoCoDynamicAttachmentSlot>> env_dynamic_attachments_;
    std::vector<std::vector<std::uint64_t>> env_dynamic_attachment_generation_watermarks_;
    std::unique_ptr<RobotBatchLayout> robot_batch_layout_;
    bool has_bundle_initial_state_{false};
    std::vector<double> bundle_initial_qpos_;
    std::vector<double> bundle_initial_qvel_;
    std::vector<double> authoritative_initial_ctrl_;

#endif
};

} // namespace gobot
