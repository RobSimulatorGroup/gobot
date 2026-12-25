#include "gobot/simulation/queued_physics_world.hpp"

#include <iterator>
#include <utility>

namespace gobot {

QueuedPhysicsWorld::QueuedPhysicsWorld(PhysicsBackendType backend, const PhysicsWorld& preview,
        std::shared_ptr<const SimulationStateFrame> initial_frame)
    : backend_(backend), frame_(std::move(initial_frame)) {
    settings_ = preview.GetSettings();
    scene_snapshot_ = preview.GetSceneSnapshot();
    scene_topology_ = preview.GetSceneTopology();
    if (!ResolveDynamicAttachmentPoolCapacity(scene_snapshot_, settings_, &dynamic_attachment_capacity_, nullptr)) {
        dynamic_attachment_capacity_ = preview.GetDynamicAttachmentPoolCapacity();
    }
    arena_memory_bytes_ = preview.GetArenaMemoryBytes();
    attachment_slots_.resize(dynamic_attachment_capacity_.TotalSlots());
    for (std::size_t i = 0; i < dynamic_attachment_capacity_.TotalSlots(); ++i) {
        attachment_slots_[i].type = i < dynamic_attachment_capacity_.weld_slots
                                            ? DynamicAttachmentType::Weld
                                            : DynamicAttachmentType::Connect;
    }
    SyncAttachmentMirrorFromFrame();
}

void QueuedPhysicsWorld::SetBackendReady(PhysicsBackendCapabilities capabilities,
        std::optional<PhysicsSceneArtifact> artifact) {
    capabilities_ = capabilities;
    artifact_ = std::move(artifact);
    backend_ready_ = true;
}

PhysicsBackendCapabilities QueuedPhysicsWorld::GetCapabilities() const {
    auto result = capabilities_;
    result.environment_batch = false;
    result.masked_reset = false;
    // Checkpoints are requested at the scheduler boundary, not synchronously through this endpoint.
    result.runtime_checkpoint = false;
    return result;
}

PhysicsSolverDiagnostics QueuedPhysicsWorld::GetSolverDiagnostics() const {
    return frame_->step.diagnostics;
}

const PhysicsSceneState* QueuedPhysicsWorld::GetEnvironmentState(std::size_t index) const {
    return index == 0 && active_ ? &frame_->state : nullptr;
}

const PhysicsSceneArtifact* QueuedPhysicsWorld::GetSceneArtifact() const {
    return artifact_ ? &*artifact_ : nullptr;
}

void QueuedPhysicsWorld::Publish(std::shared_ptr<const SimulationStateFrame> frame) {
    if (active_ && frame) {
        frame_ = std::move(frame);
        if (!has_pending_attachment_commands_) {
            SyncAttachmentMirrorFromFrame();
        }
    }
}

bool QueuedPhysicsWorld::QueueCommands(PhysicsCommands commands) {
    if (!active_) {
        last_error_ = "Simulation command endpoint belongs to a retired session.";
        return false;
    }
    if (!command_error_.empty()) {
        last_error_ = command_error_;
        return false;
    }
    const auto bytes = PhysicsCommandsBytes(commands);
    if (commands.size() > MaxCommands - commands_.size() || bytes > MaxCommandBytes - command_bytes_) {
        command_error_ = last_error_ = "Simulation command queue capacity exceeded; reset is required.";
        return false;
    }
    if (!ValidatePhysicsCommands(scene_snapshot_, commands, &last_error_)) return false;
    command_bytes_ += bytes;
    commands_.insert(commands_.end(), std::make_move_iterator(commands.begin()), std::make_move_iterator(commands.end()));
    last_error_.clear();
    return true;
}

bool QueuedPhysicsWorld::TakeCommands(PhysicsCommands* commands) {
    if (!command_error_.empty() || !active_) {
        last_error_ = command_error_.empty() ? "Simulation session is retired." : command_error_;
        return false;
    }
    *commands = std::move(commands_);
    commands_.clear();
    command_bytes_ = 0;
    has_pending_attachment_commands_ = false;
    return true;
}

void QueuedPhysicsWorld::DiscardCommands() {
    commands_.clear();
    command_bytes_ = 0;
    has_pending_attachment_commands_ = false;
    command_error_.clear();
    last_error_.clear();
    SyncAttachmentMirrorFromFrame();
}

void QueuedPhysicsWorld::Retire() {
    DiscardCommands();
    active_ = false;
}

bool QueuedPhysicsWorld::Resolve(const std::string& robot, const std::string& member, bool joint,
        std::size_t* robot_index, std::size_t* member_index) {
    for (std::size_t r = 0; r < scene_snapshot_.robots.size(); ++r) {
        const auto& candidate = scene_snapshot_.robots[r];
        if (candidate.name != robot) continue;
        const std::size_t count = joint ? candidate.joints.size() : candidate.links.size();
        for (std::size_t m = 0; m < count; ++m) {
            if ((joint ? candidate.joints[m].name : candidate.links[m].name) == member) {
                *robot_index = r;
                *member_index = m;
                return true;
            }
        }
    }
    last_error_ = "Simulation command refers to a missing robot member: " + robot + "::" + member;
    return false;
}

bool QueuedPhysicsWorld::SetEnvironmentJointControl(std::size_t environment, const std::string& robot,
        const std::string& joint, PhysicsJointControlMode mode, RealType target) {
    PhysicsJointCommand command;
    if (environment != 0) return RejectSynchronousOperation();
    if (!Resolve(robot, joint, true, &command.robot, &command.joint)) return false;
    command.mode = mode;
    command.target = target;
    return QueueCommands({command});
}

bool QueuedPhysicsWorld::SetEnvironmentJointCommand(std::size_t environment, const std::string& robot,
        const std::string& joint, const JointControllerCommand& command) {
    PhysicsJointCompositeCommand queued;
    if (environment != 0) return RejectSynchronousOperation();
    if (!Resolve(robot, joint, true, &queued.robot, &queued.joint)) return false;
    queued.command = command;
    return QueueCommands({queued});
}

bool QueuedPhysicsWorld::SetEnvironmentJointGains(std::size_t environment, const std::string& robot,
        const std::string& joint, const JointControllerGains& gains) {
    PhysicsJointGainsCommand queued;
    if (environment != 0) return RejectSynchronousOperation();
    if (!Resolve(robot, joint, true, &queued.robot, &queued.joint)) return false;
    queued.clear = false;
    queued.gains = gains;
    return QueueCommands({queued});
}

bool QueuedPhysicsWorld::ClearEnvironmentJointGains(std::size_t environment, const std::string& robot,
        const std::string& joint) {
    PhysicsJointGainsCommand queued;
    if (environment != 0) return RejectSynchronousOperation();
    if (!Resolve(robot, joint, true, &queued.robot, &queued.joint)) return false;
    queued.clear = true;
    return QueueCommands({queued});
}

bool QueuedPhysicsWorld::ResetJointState(const std::string& robot, const std::string& joint,
        RealType position, RealType velocity) {
    PhysicsJointResetCommand command;
    if (!Resolve(robot, joint, true, &command.robot, &command.joint)) return false;
    command.position = position;
    command.velocity = velocity;
    return QueueCommands({command});
}

bool QueuedPhysicsWorld::ResetEnvironmentJointState(std::size_t environment, const std::string& robot,
        const std::string& joint, RealType position, RealType velocity) {
    return environment == 0 ? ResetJointState(robot, joint, position, velocity) : RejectSynchronousOperation();
}

bool QueuedPhysicsWorld::ResetLinkState(const std::string& robot, const std::string& link,
        const Vector3& position, const Quaternion& orientation,
        const Vector3& linear_velocity, const Vector3& angular_velocity) {
    PhysicsLinkResetCommand command;
    if (!Resolve(robot, link, false, &command.robot, &command.link)) return false;
    command.position = position;
    command.orientation = orientation;
    command.linear_velocity = linear_velocity;
    command.angular_velocity = angular_velocity;
    return QueueCommands({command});
}

bool QueuedPhysicsWorld::ResetEnvironmentLinkState(std::size_t environment, const std::string& robot,
        const std::string& link, const Vector3& position, const Quaternion& orientation,
        const Vector3& linear_velocity, const Vector3& angular_velocity) {
    return environment == 0 ? ResetLinkState(robot, link, position, orientation, linear_velocity, angular_velocity)
                            : RejectSynchronousOperation();
}

bool QueuedPhysicsWorld::SetLinkExternalForce(const std::string& robot, const std::string& link,
        const Vector3& point, const Vector3& force) {
    PhysicsLinkForceCommand command;
    if (!Resolve(robot, link, false, &command.robot, &command.link)) return false;
    command.point = point;
    command.force = force;
    return QueueCommands({command});
}

bool QueuedPhysicsWorld::SetLinkSpringForce(const std::string& robot, const std::string& link,
        const Vector3& local_point, const Vector3& target, const Vector3& force) {
    PhysicsLinkForceCommand command;
    if (!Resolve(robot, link, false, &command.robot, &command.link)) return false;
    command.point = local_point;
    command.force = force;
    command.spring = true;
    command.target = target;
    return QueueCommands({command});
}

bool QueuedPhysicsWorld::SetDeformableExternalForces(std::uint64_t stable_id, const std::vector<Vector3>& forces) {
    return QueueCommands({PhysicsDeformableForceCommand{stable_id, forces}});
}

void QueuedPhysicsWorld::ClearExternalForces() { QueueCommands({PhysicsClearForcesCommand{false}}); }
void QueuedPhysicsWorld::ClearDeformableExternalForces() { QueueCommands({PhysicsClearForcesCommand{true}}); }

DynamicAttachmentPoolCapacity QueuedPhysicsWorld::GetDynamicAttachmentPoolCapacity() const {
    return dynamic_attachment_capacity_;
}

std::uint64_t QueuedPhysicsWorld::GetArenaMemoryBytes() const {
    return arena_memory_bytes_;
}

void QueuedPhysicsWorld::SyncAttachmentMirrorFromFrame() {
    for (std::size_t i = 0; i < attachment_slots_.size(); ++i) {
        attachment_slots_[i].active = false;
        attachment_slots_[i].handle = {};
        attachment_slots_[i].attachment_id.clear();
    }
    if (!frame_) return;
    const auto& published = frame_->state.dynamic_attachments;
    const std::size_t count = std::min(published.size(), attachment_slots_.size());
    for (std::size_t i = 0; i < count; ++i) {
        attachment_slots_[i].type = published[i].type;
        attachment_slots_[i].active = published[i].active;
        attachment_slots_[i].handle = published[i].handle;
        attachment_slots_[i].attachment_id = published[i].attachment_id;
    }
}

bool QueuedPhysicsWorld::ResolveBodyTarget(const DynamicAttachmentBodyRef& ref,
        PhysicsDynamicAttachmentBodyTarget* out_target, std::string* out_error) {
    if (ref.IsWorld()) {
        *out_target = {true, 0, 0};
        return true;
    }
    std::size_t robot_index = 0;
    std::size_t link_index = 0;
    if (!Resolve(ref.robot_name, ref.link_name, false, &robot_index, &link_index)) {
        if (out_error) *out_error = last_error_;
        return false;
    }
    if (scene_snapshot_.robots[robot_index].links[link_index].role == PhysicsLinkRole::VirtualRoot) {
        last_error_ = "Dynamic attachment cannot bind virtual root link: " + ref.robot_name + "::" + ref.link_name;
        if (out_error) *out_error = last_error_;
        return false;
    }
    *out_target = {false, robot_index, link_index};
    return true;
}

DynamicAttachmentHandle QueuedPhysicsWorld::CreateDynamicAttachment(
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::string* out_error) {
    if (environment_index != 0) {
        RejectSynchronousOperation();
        if (out_error) *out_error = last_error_;
        return {};
    }
    if (!spec.attachment_id.empty()) {
        for (const auto& slot : attachment_slots_) {
            if (slot.active && slot.attachment_id == spec.attachment_id) {
                last_error_ = "Duplicate active dynamic attachment_id: '" + spec.attachment_id + "'.";
                if (out_error) *out_error = last_error_;
                return {};
            }
        }
    }
    PhysicsCreateDynamicAttachmentCommand cmd;
    if (!ResolveBodyTarget(spec.body_a, &cmd.body_a, out_error) ||
        !ResolveBodyTarget(spec.body_b, &cmd.body_b, out_error)) {
        return {};
    }
    const std::size_t begin = spec.type == DynamicAttachmentType::Weld
                                      ? 0
                                      : dynamic_attachment_capacity_.weld_slots;
    const std::size_t end = spec.type == DynamicAttachmentType::Weld
                                    ? dynamic_attachment_capacity_.weld_slots
                                    : dynamic_attachment_capacity_.TotalSlots();
    std::size_t chosen = end;
    for (std::size_t i = begin; i < end; ++i) {
        if (!attachment_slots_[i].active) {
            chosen = i;
            break;
        }
    }
    if (chosen == end) {
        last_error_ = spec.type == DynamicAttachmentType::Weld
                              ? "Dynamic Weld attachment slot pool is exhausted (no runtime expansion allowed)."
                              : "Dynamic Connect attachment slot pool is exhausted (no runtime expansion allowed).";
        if (out_error) *out_error = last_error_;
        return {};
    }
    const DynamicAttachmentHandle handle{
            static_cast<std::uint32_t>(chosen),
            AllocateDynamicAttachmentGeneration()};
    cmd.handle = handle;
    cmd.attachment_id = spec.attachment_id;
    cmd.type = spec.type;
    cmd.capture_current_relative_pose = spec.capture_current_relative_pose;
    cmd.anchor_a_local = spec.anchor_a_local;
    cmd.anchor_b_local = spec.anchor_b_local;
    cmd.rel_quat_a_to_b = spec.rel_quat_a_to_b;
    cmd.compliance = spec.compliance;
    if (!QueueCommands({cmd})) {
        if (out_error) *out_error = last_error_;
        return {};
    }
    attachment_slots_[chosen].active = true;
    attachment_slots_[chosen].handle = handle;
    attachment_slots_[chosen].attachment_id = spec.attachment_id;
    has_pending_attachment_commands_ = true;
    if (out_error) out_error->clear();
    return handle;
}

bool QueuedPhysicsWorld::RebindDynamicAttachment(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        DynamicAttachmentHandle* out_new_handle,
        std::string* out_error) {
    if (out_new_handle) *out_new_handle = {};
    if (environment_index != 0) {
        RejectSynchronousOperation();
        if (out_error) *out_error = last_error_;
        return false;
    }
    if (!handle.IsValid() || handle.slot >= attachment_slots_.size() ||
        !attachment_slots_[handle.slot].active ||
        attachment_slots_[handle.slot].handle != handle) {
        last_error_ = "Stale or inactive dynamic attachment handle.";
        if (out_error) *out_error = last_error_;
        return false;
    }
    if (attachment_slots_[handle.slot].type != spec.type) {
        last_error_ = "Cannot rebind a dynamic attachment across Weld and Connect pools.";
        if (out_error) *out_error = last_error_;
        return false;
    }
    if (!spec.attachment_id.empty()) {
        for (std::size_t i = 0; i < attachment_slots_.size(); ++i) {
            if (i != handle.slot && attachment_slots_[i].active &&
                attachment_slots_[i].attachment_id == spec.attachment_id) {
                last_error_ = "Duplicate active dynamic attachment_id: '" + spec.attachment_id + "'.";
                if (out_error) *out_error = last_error_;
                return false;
            }
        }
    }
    PhysicsRebindDynamicAttachmentCommand cmd;
    if (!ResolveBodyTarget(spec.body_a, &cmd.body_a, out_error) ||
        !ResolveBodyTarget(spec.body_b, &cmd.body_b, out_error)) {
        return false;
    }
    const DynamicAttachmentHandle new_handle{handle.slot, AllocateDynamicAttachmentGeneration()};
    cmd.old_handle = handle;
    cmd.new_handle = new_handle;
    cmd.attachment_id = spec.attachment_id;
    cmd.type = spec.type;
    cmd.capture_current_relative_pose = spec.capture_current_relative_pose;
    cmd.anchor_a_local = spec.anchor_a_local;
    cmd.anchor_b_local = spec.anchor_b_local;
    cmd.rel_quat_a_to_b = spec.rel_quat_a_to_b;
    cmd.compliance = spec.compliance;
    if (!QueueCommands({cmd})) {
        if (out_error) *out_error = last_error_;
        return false;
    }
    attachment_slots_[handle.slot].handle = new_handle;
    attachment_slots_[handle.slot].attachment_id = spec.attachment_id;
    has_pending_attachment_commands_ = true;
    if (out_new_handle) *out_new_handle = new_handle;
    if (out_error) out_error->clear();
    return true;
}

bool QueuedPhysicsWorld::ReleaseDynamicAttachment(
        DynamicAttachmentHandle handle,
        std::size_t environment_index,
        std::string* out_error) {
    if (environment_index != 0) {
        RejectSynchronousOperation();
        if (out_error) *out_error = last_error_;
        return false;
    }
    if (!handle.IsValid() || handle.slot >= attachment_slots_.size() ||
        !attachment_slots_[handle.slot].active ||
        attachment_slots_[handle.slot].handle != handle) {
        last_error_ = "Stale or inactive dynamic attachment handle.";
        if (out_error) *out_error = last_error_;
        return false;
    }
    if (!QueueCommands({PhysicsReleaseDynamicAttachmentCommand{handle}})) {
        if (out_error) *out_error = last_error_;
        return false;
    }
    attachment_slots_[handle.slot].active = false;
    attachment_slots_[handle.slot].handle = {};
    attachment_slots_[handle.slot].attachment_id.clear();
    has_pending_attachment_commands_ = true;
    if (out_error) out_error->clear();
    return true;
}

bool QueuedPhysicsWorld::UpdateDynamicAttachmentCompliance(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentCompliance& compliance,
        std::size_t environment_index,
        std::string* out_error) {
    if (environment_index != 0) {
        RejectSynchronousOperation();
        if (out_error) *out_error = last_error_;
        return false;
    }
    if (!handle.IsValid() || handle.slot >= attachment_slots_.size() ||
        !attachment_slots_[handle.slot].active ||
        attachment_slots_[handle.slot].handle != handle) {
        last_error_ = "Stale or inactive dynamic attachment handle.";
        if (out_error) *out_error = last_error_;
        return false;
    }
    if (!ValidateDynamicAttachmentCompliance(compliance, attachment_slots_[handle.slot].type, &last_error_)) {
        if (out_error) *out_error = last_error_;
        return false;
    }
    if (!QueueCommands({PhysicsUpdateDynamicAttachmentComplianceCommand{handle, compliance}})) {
        if (out_error) *out_error = last_error_;
        return false;
    }
    has_pending_attachment_commands_ = true;
    if (out_error) out_error->clear();
    return true;
}

void QueuedPhysicsWorld::ClearDynamicAttachments(std::size_t environment_index) {
    if (environment_index != 0) {
        RejectSynchronousOperation();
        return;
    }
    if (QueueCommands({PhysicsClearDynamicAttachmentsCommand{AllocateDynamicAttachmentGeneration()}})) {
        for (auto& slot : attachment_slots_) {
            slot.active = false;
            slot.handle = {};
            slot.attachment_id.clear();
        }
        has_pending_attachment_commands_ = true;
    }
}

AttachmentPadEngagementResult QueuedPhysicsWorld::QueryAttachmentPadEngagement(
        const AttachmentPadRef& pad,
        const AttachmentPadContactOptions& options,
        std::size_t environment_index) const {
    GOB_UNUSED(options);
    GOB_UNUSED(environment_index);
    AttachmentPadEngagementResult result;
    result.pad = pad;
    result.eligible = false;
    result.reject_reason = AttachmentPadRejectReason::UnsupportedBackend;
    result.message = "This operation requires the SimulationServer asynchronous request API or a synchronous headless world.";
    return result;
}

DynamicAttachmentHandle QueuedPhysicsWorld::AttachAttachmentPad(
        const AttachmentPadRef& pad,
        const AttachmentPadContactOptions& options,
        std::size_t environment_index,
        AttachmentPadEngagementResult* out_engagement,
        std::string* out_error) {
    GOB_UNUSED(options);
    GOB_UNUSED(environment_index);
    RejectSynchronousOperation();
    if (out_error != nullptr) *out_error = last_error_;
    if (out_engagement != nullptr) {
        *out_engagement = {};
        out_engagement->pad = pad;
        out_engagement->eligible = false;
        out_engagement->reject_reason = AttachmentPadRejectReason::UnsupportedBackend;
        out_engagement->message = last_error_;
    }
    return {};
}

bool QueuedPhysicsWorld::ReleaseAttachmentPad(
        const AttachmentPadRef& pad,
        std::size_t environment_index,
        std::string* out_error) {
    GOB_UNUSED(pad);
    GOB_UNUSED(environment_index);
    RejectSynchronousOperation();
    if (out_error != nullptr) *out_error = last_error_;
    return false;
}

AttachmentPadWrench QueuedPhysicsWorld::QueryAttachmentPadWrench(
        const AttachmentPadRef& pad,
        const std::optional<Vector3d>& reference_point_world,
        std::size_t environment_index) const {
    GOB_UNUSED(pad);
    GOB_UNUSED(reference_point_world);
    GOB_UNUSED(environment_index);
    AttachmentPadWrench invalid;
    invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
    invalid.invalid_reason = AttachmentWrenchInvalidReason::MissingEqualityRows;
    return invalid;
}

bool QueuedPhysicsWorld::SetAttachmentPadObservationFault(
        const AttachmentPadRef& pad,
        bool faulted,
        AttachmentWrenchInvalidReason reason,
        std::size_t environment_index,
        std::string* out_error) {
    GOB_UNUSED(pad);
    GOB_UNUSED(faulted);
    GOB_UNUSED(reason);
    GOB_UNUSED(environment_index);
    RejectSynchronousOperation();
    if (out_error != nullptr) *out_error = last_error_;
    return false;
}

bool QueuedPhysicsWorld::RejectSynchronousOperation() {
    last_error_ = "This operation requires the SimulationServer asynchronous request API or a synchronous headless world.";
    return false;
}

bool QueuedPhysicsWorld::Build(PhysicsSceneSnapshot) { return RejectSynchronousOperation(); }
bool QueuedPhysicsWorld::RestoreCompatibleState(const PhysicsSceneState&) { return RejectSynchronousOperation(); }
void QueuedPhysicsWorld::Reset() { RejectSynchronousOperation(); }
bool QueuedPhysicsWorld::ResetEnvironment(std::size_t) { return RejectSynchronousOperation(); }
bool QueuedPhysicsWorld::WriteEnvironmentLinkVelocity(std::size_t, const std::string&, const std::string&,
        const Vector3&, const Vector3&) { return RejectSynchronousOperation(); }
PhysicsStepResult QueuedPhysicsWorld::Step(RealType) {
    RejectSynchronousOperation();
    return {.error = last_error_};
}
Ref<PhysicsRuntimeCheckpoint> QueuedPhysicsWorld::CaptureCheckpoint() const { return {}; }
bool QueuedPhysicsWorld::RestoreCheckpoint(const Ref<PhysicsRuntimeCheckpoint>&, const std::vector<std::size_t>&) {
    return RejectSynchronousOperation();
}

} // namespace gobot
