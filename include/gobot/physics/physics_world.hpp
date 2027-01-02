/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/physics/physics_bundle_contract.hpp"
#include "gobot/physics/physics_types.hpp"

namespace gobot {

namespace detail {
struct PhysicsCommandDispatch;
}

class GOBOT_EXPORT PhysicsWorld : public RefCounted {
    GOBCLASS(PhysicsWorld, RefCounted)

public:
    ~PhysicsWorld() override = default;

    virtual PhysicsBackendType GetBackendType() const = 0;

    virtual bool IsAvailable() const = 0;

    virtual const std::string& GetLastError() const = 0;

    virtual PhysicsBackendCapabilities GetCapabilities() const;

    virtual PhysicsSolverDiagnostics GetSolverDiagnostics() const;

    const PhysicsWorldSettings& GetSettings() const;

    virtual void SetSettings(const PhysicsWorldSettings& settings);

    virtual bool Build(PhysicsSceneSnapshot scene_snapshot);

    virtual bool BuildFromCompiledBundle(
            PhysicsSceneSnapshot scene_snapshot,
            const PhysicsBundleContract& contract,
            PhysicsBundleVerificationReport* out_report = nullptr);

    // Preserves compatible mechanical state and joint control targets while resetting
    // the simulation and sensor sampling timeline to t = 0 and performing a fresh
    // initial sensor sample. Disabled, unbound, or channel-incompatible sensors remain
    // invalid. Unlike RestoreCheckpoint(), prior timestamps, sample counts, and noise
    // state are intentionally discarded.
    virtual bool RestoreCompatibleState(const PhysicsSceneState& previous_state);

    // Resets all configured environments in this world back to their authoritative
    // initial state, clearing external forces and runtime attachments across all environments.
    virtual void Reset();

    virtual PhysicsStepResult Step(RealType delta_time);

    virtual bool ConfigureEnvironmentBatch(std::size_t environment_count);

    virtual std::size_t GetEnvironmentCount() const;

    virtual const PhysicsSceneState* GetEnvironmentState(std::size_t environment_index) const;

    // Resets only `environment_index`, leaving all other environments completely untouched.
    virtual bool ResetEnvironment(std::size_t environment_index);

    virtual bool StepEnvironment(std::size_t environment_index, RealType delta_time);

    virtual bool StepEnvironmentBatch(RealType delta_time,
                                      std::uint64_t ticks = 1,
                                      std::size_t worker_count = 0);

    virtual Ref<PhysicsRuntimeCheckpoint> CaptureCheckpoint() const;

    virtual bool RestoreCheckpoint(
            const Ref<PhysicsRuntimeCheckpoint>& checkpoint,
            const std::vector<std::size_t>& environment_indices = {});

    virtual bool StepRobotBatch(const PhysicsRobotBatchStepRequest& request,
                                PhysicsRobotBatchStepResult& result);

    virtual std::size_t ResolveEnvironmentBatchWorkerCount(std::size_t worker_count) const;

    // Resets runtime joint motion, active command, controller state, and backend
    // actuation for this single joint (mode=Passive, target_position=position,
    // target_velocity=0, target_effort=0, compensate_bias=false; clearing stale
    // applied forces / actuator controls and restoring baseline actuator gains)
    // while preserving per-joint gain overrides until cleared or world reset.
    // Immediate post-reset effort/applied_effort match a freshly built/reset joint
    // in Passive mode at (position, velocity).
    virtual bool ResetJointState(const std::string& robot_name,
                                 const std::string& joint_name,
                                 RealType position,
                                 RealType velocity = 0.0);

    virtual bool ResetEnvironmentJointState(std::size_t environment_index,
                                            const std::string& robot_name,
                                            const std::string& joint_name,
                                            RealType position,
                                            RealType velocity = 0.0);

    virtual bool ResetLinkState(const std::string& robot_name,
                                const std::string& link_name,
                                const Vector3& position,
                                const Quaternion& orientation = Quaternion::Identity(),
                                const Vector3& linear_velocity = Vector3::Zero(),
                                const Vector3& angular_velocity = Vector3::Zero());

    virtual bool ResetEnvironmentLinkState(std::size_t environment_index,
                                           const std::string& robot_name,
                                           const std::string& link_name,
                                           const Vector3& position,
                                           const Quaternion& orientation = Quaternion::Identity(),
                                           const Vector3& linear_velocity = Vector3::Zero(),
                                           const Vector3& angular_velocity = Vector3::Zero());

    // Writes primary velocity state. Derived state is refreshed by the next forward or step.
    virtual bool WriteEnvironmentLinkVelocity(std::size_t environment_index,
                                              const std::string& robot_name,
                                              const std::string& link_name,
                                              const Vector3& linear_velocity,
                                              const Vector3& angular_velocity);

    virtual bool ResetEnvironmentRobotStates(const std::vector<PhysicsEnvironmentRobotResetState>& reset_states);

    virtual bool SetJointControl(const std::string& robot_name,
                         const std::string& joint_name,
                         PhysicsJointControlMode control_mode,
                         RealType target);

    virtual bool SetEnvironmentJointControl(std::size_t environment_index,
                                            const std::string& robot_name,
                                            const std::string& joint_name,
                                            PhysicsJointControlMode control_mode,
                                            RealType target);

    virtual bool SetJointCommand(const std::string& robot_name,
                                 const std::string& joint_name,
                                 const JointControllerCommand& command);

    virtual bool SetEnvironmentJointCommand(std::size_t environment_index,
                                            const std::string& robot_name,
                                            const std::string& joint_name,
                                            const JointControllerCommand& command);

    virtual bool SetJointGains(const std::string& robot_name,
                               const std::string& joint_name,
                               const JointControllerGains& gains);

    virtual bool SetEnvironmentJointGains(std::size_t environment_index,
                                          const std::string& robot_name,
                                          const std::string& joint_name,
                                          const JointControllerGains& gains);

    virtual bool ClearJointGains(const std::string& robot_name,
                                 const std::string& joint_name);

    virtual bool ClearEnvironmentJointGains(std::size_t environment_index,
                                            const std::string& robot_name,
                                            const std::string& joint_name);

    virtual bool SetEnvironmentJointControls(const std::string& robot_name,
                                             const std::vector<std::string>& joint_names,
                                             PhysicsJointControlMode control_mode,
                                             const std::vector<RealType>& targets,
                                             std::size_t environment_count);

    // Static or missing targets are rejected without changing pending forces.
    virtual bool SetLinkExternalForce(const std::string& robot_name,
                                      const std::string& link_name,
                                      const Vector3& point,
                                      const Vector3& force);

    virtual bool SetEnvironmentLinkExternalForce(std::size_t environment_index,
                                                 const std::string& robot_name,
                                                 const std::string& link_name,
                                                 const Vector3& point,
                                                 const Vector3& force);

    virtual bool SetLinkSpringForce(const std::string& robot_name,
                                    const std::string& link_name,
                                    const Vector3& local_point,
                                    const Vector3& target_point,
                                    const Vector3& force_hint);

    virtual bool SetEnvironmentLinkSpringForce(std::size_t environment_index,
                                               const std::string& robot_name,
                                               const std::string& link_name,
                                               const Vector3& local_point,
                                               const Vector3& target_point,
                                               const Vector3& force_hint);

    virtual bool SetDeformableExternalForces(std::uint64_t stable_id,
                                             const std::vector<Vector3>& forces);

    virtual void ClearDeformableExternalForces();

    virtual void ClearExternalForces();

    virtual bool ClearEnvironmentExternalForces(std::size_t environment_index);

    virtual DynamicAttachmentPoolCapacity GetDynamicAttachmentPoolCapacity() const;

    virtual std::uint64_t GetArenaMemoryBytes() const;

    virtual DynamicAttachmentHandle CreateDynamicAttachment(
            const DynamicAttachmentSpec& spec,
            std::size_t environment_index = 0,
            std::string* out_error = nullptr);

    virtual bool RebindDynamicAttachment(
            DynamicAttachmentHandle handle,
            const DynamicAttachmentSpec& spec,
            std::size_t environment_index = 0,
            DynamicAttachmentHandle* out_new_handle = nullptr,
            std::string* out_error = nullptr);

    virtual bool ReleaseDynamicAttachment(
            DynamicAttachmentHandle handle,
            std::size_t environment_index = 0,
            std::string* out_error = nullptr);

    virtual bool UpdateDynamicAttachmentCompliance(
            DynamicAttachmentHandle handle,
            const DynamicAttachmentCompliance& compliance,
            std::size_t environment_index = 0,
            std::string* out_error = nullptr);

    virtual void ClearDynamicAttachments(std::size_t environment_index = 0);

    virtual const DynamicAttachmentState* GetDynamicAttachmentState(
            DynamicAttachmentHandle handle,
            std::size_t environment_index = 0) const;

    virtual AttachmentPadEngagementResult QueryAttachmentPadEngagement(
            const AttachmentPadRef& pad,
            const AttachmentPadContactOptions& options = {},
            std::size_t environment_index = 0) const;

    virtual DynamicAttachmentHandle AttachAttachmentPad(
            const AttachmentPadRef& pad,
            const AttachmentPadContactOptions& options = {},
            std::size_t environment_index = 0,
            AttachmentPadEngagementResult* out_engagement = nullptr,
            std::string* out_error = nullptr);

    virtual bool ReleaseAttachmentPad(
            const AttachmentPadRef& pad,
            std::size_t environment_index = 0,
            std::string* out_error = nullptr);

    virtual const AttachmentPadState* GetAttachmentPadState(
            const AttachmentPadRef& pad,
            std::size_t environment_index = 0) const;

    virtual AttachmentPadWrench QueryAttachmentPadWrench(
            const AttachmentPadRef& pad,
            const std::optional<Vector3d>& reference_point_world = std::nullopt,
            std::size_t environment_index = 0) const;

    virtual bool SetAttachmentPadObservationFault(
            const AttachmentPadRef& pad,
            bool faulted,
            AttachmentWrenchInvalidReason reason = AttachmentWrenchInvalidReason::MissingEqualityRows,
            std::size_t environment_index = 0,
            std::string* out_error = nullptr);

    const PhysicsSceneSnapshot& GetSceneSnapshot() const;

    const PhysicsSceneTopology& GetSceneTopology() const;

    virtual const PhysicsSceneArtifact* GetSceneArtifact() const;

    virtual const PhysicsSceneState& GetSceneState() const;

    virtual bool QueryGeneralizedState(PhysicsGeneralizedState* out_state,
                                       std::size_t environment_index = 0) const;

    virtual PhysicsRaycastHit RaycastTerrain(const PhysicsRaycastQuery& query) const;

    PhysicsRaycastHit RaycastEnvironmentTerrain(const PhysicsRaycastQuery& query,
                                                std::size_t environment_index) const;

protected:
    friend struct detail::PhysicsCommandDispatch;

    virtual bool ApplyDynamicAttachmentCreateWithHandle(
            DynamicAttachmentHandle handle,
            const DynamicAttachmentSpec& spec,
            std::size_t environment_index,
            std::string* out_error);

    virtual bool ApplyDynamicAttachmentRebindWithHandle(
            DynamicAttachmentHandle old_handle,
            DynamicAttachmentHandle new_handle,
            const DynamicAttachmentSpec& spec,
            std::size_t environment_index,
            std::string* out_error);

    virtual void ApplyDynamicAttachmentClearWithBarrier(
            std::size_t environment_index,
            std::uint64_t generation_barrier);

    PhysicsRaycastHit RaycastTerrainFallback(const PhysicsRaycastQuery& query,
                                             bool include_terrain_name = true) const;

    virtual PhysicsRaycastHit RaycastTerrainForSensor(const PhysicsRaycastQuery& query,
                                                      std::size_t environment_index) const;

    void UpdateRaycastSensorState(PhysicsSensorState& sensor_state,
                                  const PhysicsSensorSnapshot& sensor_snapshot,
                                  const Affine3& parent_transform,
                                  RealType timestamp,
                                  std::size_t environment_index = 0,
                                  std::uint64_t sample_tick = 0,
                                  bool force_resample = false);

    bool ShouldSampleSensor(const PhysicsSensorState& sensor_state,
                            const PhysicsSensorSnapshot& sensor_snapshot,
                            RealType timestamp,
                            bool force_resample = false) const;

    void ApplySensorNoise(PhysicsSensorState& sensor_state,
                          const PhysicsSensorSnapshot& sensor_snapshot,
                          RealType timestamp,
                          std::size_t environment_index);

    void UpdateSensorGlobalTransformsAndRaycastSensors(PhysicsSceneState& scene_state,
                                                       RealType timestamp,
                                                       std::size_t environment_index = 0,
                                                       bool force_resample = false);

    bool SetLinkExternalForceIn(std::vector<PhysicsExternalForce>& target_forces,
                                const PhysicsSceneState& scene_state,
                                const std::string& robot_name,
                                const std::string& link_name,
                                const Vector3& point,
                                const Vector3& force);

    bool SetLinkSpringForceIn(std::vector<PhysicsExternalForce>& target_forces,
                              const PhysicsSceneState& scene_state,
                              const std::string& robot_name,
                              const std::string& link_name,
                              const Vector3& local_point,
                              const Vector3& target_point,
                              const Vector3& force_hint);

    PhysicsJointState* FindJointState(const std::string& robot_name,
                                      const std::string& joint_name);

    PhysicsJointState* FindJointStateIn(PhysicsSceneState& scene_state,
                                        const std::string& robot_name,
                                        const std::string& joint_name);

    PhysicsLinkState* FindMutableLinkState(const std::string& robot_name,
                                           const std::string& link_name);

    PhysicsLinkState* FindMutableLinkStateIn(PhysicsSceneState& scene_state,
                                             const std::string& robot_name,
                                             const std::string& link_name);

    bool ResetJointStateIn(PhysicsSceneState& scene_state,
                           const std::string& robot_name,
                           const std::string& joint_name,
                           RealType position,
                           RealType velocity);

    bool ResetLinkStateIn(PhysicsSceneState& scene_state,
                          const std::string& robot_name,
                          const std::string& link_name,
                          const Vector3& position,
                          const Quaternion& orientation,
                          const Vector3& linear_velocity,
                          const Vector3& angular_velocity);

    bool SetJointControlIn(PhysicsSceneState& scene_state,
                           const std::string& robot_name,
                           const std::string& joint_name,
                           PhysicsJointControlMode control_mode,
                           RealType target);

    bool SetJointCommandIn(PhysicsSceneState& scene_state,
                           const std::string& robot_name,
                           const std::string& joint_name,
                           const JointControllerCommand& command);

    bool SetJointGainsIn(PhysicsSceneState& scene_state,
                         const std::string& robot_name,
                         const std::string& joint_name,
                         const JointControllerGains& gains);

    bool ClearJointGainsIn(PhysicsSceneState& scene_state,
                           const std::string& robot_name,
                           const std::string& joint_name);

    void RestoreCompatibleMechanicalState(const PhysicsSceneState& previous_state);

    PhysicsSceneState MakeSceneStateFromSnapshot() const;

    PhysicsSceneTopology MakeSceneTopologyFromSnapshot() const;

    void ResetSceneStateFromSnapshot();

    void SetLastError(std::string error);

    std::string GetCheckpointCompatibilityKey() const;

    bool ValidateCheckpoint(
            const Ref<PhysicsRuntimeCheckpoint>& checkpoint,
            const std::vector<std::size_t>& environment_indices,
            std::vector<std::size_t>* resolved_indices,
            std::string* error) const;

    PhysicsWorldSettings settings_;
    PhysicsSceneSnapshot scene_snapshot_;
    PhysicsSceneTopology scene_topology_;
    PhysicsSceneState scene_state_;
    std::vector<PhysicsExternalForce> external_forces_;
    std::vector<PhysicsDeformableExternalForces> deformable_external_forces_;
    std::string last_error_;
};

} // namespace gobot
