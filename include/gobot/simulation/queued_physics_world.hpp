#pragma once

#include <optional>
#include "gobot/physics/physics_commands.hpp"
#include "gobot/physics/physics_world.hpp"
#include "gobot/simulation/simulation_state_frame.hpp"

namespace gobot {

// Main-thread endpoint. No backend pointers or worker-owned mutable state escape here.
class GOBOT_EXPORT QueuedPhysicsWorld final : public PhysicsWorld {
    GOBCLASS(QueuedPhysicsWorld, PhysicsWorld)
public:
    explicit QueuedPhysicsWorld(PhysicsBackendType backend, const PhysicsWorld& preview,
            std::shared_ptr<const SimulationStateFrame> initial_frame);
    PhysicsBackendType GetBackendType() const override { return backend_; }
    bool IsAvailable() const override { return active_; }
    const std::string& GetLastError() const override { return last_error_; }
    PhysicsBackendCapabilities GetCapabilities() const override;
    PhysicsSolverDiagnostics GetSolverDiagnostics() const override;
    const PhysicsSceneState& GetSceneState() const override { return frame_->state; }
    const PhysicsSceneState* GetEnvironmentState(std::size_t index) const override;
    const PhysicsSceneArtifact* GetSceneArtifact() const override;

    void Publish(std::shared_ptr<const SimulationStateFrame> frame);
    void SetBackendReady(PhysicsBackendCapabilities capabilities, std::optional<PhysicsSceneArtifact> artifact);
    bool IsBackendReady() const { return active_ && backend_ready_; }
    std::shared_ptr<const SimulationStateFrame> GetFrame() const { return frame_; }
    bool QueueCommands(PhysicsCommands commands);
    bool TakeCommands(PhysicsCommands* commands);
    void DiscardCommands();
    void Retire();
    std::size_t GetQueuedCommandCount() const { return commands_.size(); }
    static constexpr std::size_t MaxCommands = 16384;
    static constexpr std::size_t MaxCommandBytes = 64 * 1024 * 1024;

    bool SetEnvironmentJointControl(std::size_t environment, const std::string& robot,
            const std::string& joint, PhysicsJointControlMode mode, RealType target) override;
    bool SetJointControl(const std::string& robot, const std::string& joint,
            PhysicsJointControlMode mode, RealType target) override {
        return SetEnvironmentJointControl(0, robot, joint, mode, target);
    }
    bool SetEnvironmentJointCommand(std::size_t environment, const std::string& robot,
            const std::string& joint, const JointControllerCommand& command) override;
    bool SetJointCommand(const std::string& robot, const std::string& joint,
            const JointControllerCommand& command) override {
        return SetEnvironmentJointCommand(0, robot, joint, command);
    }
    bool SetEnvironmentJointGains(std::size_t environment, const std::string& robot,
            const std::string& joint, const JointControllerGains& gains) override;
    bool SetJointGains(const std::string& robot, const std::string& joint,
            const JointControllerGains& gains) override {
        return SetEnvironmentJointGains(0, robot, joint, gains);
    }
    bool ClearEnvironmentJointGains(std::size_t environment, const std::string& robot,
            const std::string& joint) override;
    bool ClearJointGains(const std::string& robot, const std::string& joint) override {
        return ClearEnvironmentJointGains(0, robot, joint);
    }
    bool ResetJointState(const std::string& robot, const std::string& joint,
            RealType position, RealType velocity) override;
    bool ResetEnvironmentJointState(std::size_t environment, const std::string& robot,
            const std::string& joint, RealType position, RealType velocity) override;
    bool ResetLinkState(const std::string& robot, const std::string& link, const Vector3& position,
            const Quaternion& orientation, const Vector3& linear_velocity, const Vector3& angular_velocity) override;
    bool ResetEnvironmentLinkState(std::size_t environment, const std::string& robot,
            const std::string& link, const Vector3& position, const Quaternion& orientation,
            const Vector3& linear_velocity, const Vector3& angular_velocity) override;
    bool SetLinkExternalForce(const std::string& robot, const std::string& link,
            const Vector3& point, const Vector3& force) override;
    bool SetLinkSpringForce(const std::string& robot, const std::string& link,
            const Vector3& local_point, const Vector3& target, const Vector3& force) override;
    bool SetDeformableExternalForces(std::uint64_t stable_id, const std::vector<Vector3>& forces) override;
    void ClearExternalForces() override;
    void ClearDeformableExternalForces() override;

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

    bool Build(PhysicsSceneSnapshot) override;
    bool RestoreCompatibleState(const PhysicsSceneState&) override;
    void Reset() override;
    bool ResetEnvironment(std::size_t) override;
    bool WriteEnvironmentLinkVelocity(std::size_t, const std::string&, const std::string&,
            const Vector3&, const Vector3&) override;
    PhysicsStepResult Step(RealType) override;
    Ref<PhysicsRuntimeCheckpoint> CaptureCheckpoint() const override;
    bool RestoreCheckpoint(const Ref<PhysicsRuntimeCheckpoint>&, const std::vector<std::size_t>&) override;

private:
    struct QueuedAttachmentSlot {
        DynamicAttachmentType type = DynamicAttachmentType::Weld;
        bool active = false;
        DynamicAttachmentHandle handle;
        std::string attachment_id;
    };

    bool Resolve(const std::string& robot, const std::string& member, bool joint,
            std::size_t* robot_index, std::size_t* member_index);
    bool ResolveBodyTarget(const DynamicAttachmentBodyRef& ref,
            PhysicsDynamicAttachmentBodyTarget* out_target, std::string* out_error);
    void SyncAttachmentMirrorFromFrame();
    bool RejectSynchronousOperation();
    PhysicsBackendType backend_;
    PhysicsBackendCapabilities capabilities_;
    std::optional<PhysicsSceneArtifact> artifact_;
    std::shared_ptr<const SimulationStateFrame> frame_;
    DynamicAttachmentPoolCapacity dynamic_attachment_capacity_{};
    std::uint64_t arena_memory_bytes_{0};
    std::vector<QueuedAttachmentSlot> attachment_slots_;
    bool has_pending_attachment_commands_ = false;
    PhysicsCommands commands_;
    std::size_t command_bytes_ = 0;
    std::string command_error_;
    bool active_ = true;
    bool backend_ready_ = false;
};

} // namespace gobot
