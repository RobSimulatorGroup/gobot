#pragma once

#include <variant>
#include "gobot/physics/physics_types.hpp"

namespace gobot {

class PhysicsWorld;

struct PhysicsJointCommand {
    std::size_t robot = 0;
    std::size_t joint = 0;
    PhysicsJointControlMode mode = PhysicsJointControlMode::Passive;
    RealType target = 0;
};

struct PhysicsJointCompositeCommand {
    std::size_t robot = 0;
    std::size_t joint = 0;
    JointControllerCommand command;
};

struct PhysicsJointGainsCommand {
    std::size_t robot = 0;
    std::size_t joint = 0;
    bool clear = false;
    JointControllerGains gains;
};

struct PhysicsJointResetCommand {
    std::size_t robot = 0;
    std::size_t joint = 0;
    RealType position = 0;
    RealType velocity = 0;
};

struct PhysicsLinkResetCommand {
    std::size_t robot = 0;
    std::size_t link = 0;
    Vector3 position = Vector3::Zero();
    Quaternion orientation = Quaternion::Identity();
    Vector3 linear_velocity = Vector3::Zero();
    Vector3 angular_velocity = Vector3::Zero();
};

struct PhysicsLinkForceCommand {
    std::size_t robot = 0;
    std::size_t link = 0;
    Vector3 point = Vector3::Zero();
    Vector3 force = Vector3::Zero();
    bool spring = false;
    Vector3 target = Vector3::Zero();
};

struct PhysicsDeformableForceCommand {
    std::uint64_t stable_id = 0;
    std::vector<Vector3> forces;
};

struct PhysicsClearForcesCommand {
    bool deformables_only = false;
};

struct PhysicsDynamicAttachmentBodyTarget {
    bool is_world = false;
    std::size_t robot = 0;
    std::size_t link = 0;

    bool operator==(const PhysicsDynamicAttachmentBodyTarget& other) const noexcept = default;
};

struct PhysicsCreateDynamicAttachmentCommand {
    DynamicAttachmentHandle handle;
    std::string attachment_id;
    DynamicAttachmentType type = DynamicAttachmentType::Weld;
    PhysicsDynamicAttachmentBodyTarget body_a;
    PhysicsDynamicAttachmentBodyTarget body_b;
    bool capture_current_relative_pose = true;
    Vector3d anchor_a_local = Vector3d::Zero();
    Vector3d anchor_b_local = Vector3d::Zero();
    Quaterniond rel_quat_a_to_b = Quaterniond::Identity();
    DynamicAttachmentCompliance compliance;
};

struct PhysicsRebindDynamicAttachmentCommand {
    DynamicAttachmentHandle old_handle;
    DynamicAttachmentHandle new_handle;
    std::string attachment_id;
    DynamicAttachmentType type = DynamicAttachmentType::Weld;
    PhysicsDynamicAttachmentBodyTarget body_a;
    PhysicsDynamicAttachmentBodyTarget body_b;
    bool capture_current_relative_pose = true;
    Vector3d anchor_a_local = Vector3d::Zero();
    Vector3d anchor_b_local = Vector3d::Zero();
    Quaterniond rel_quat_a_to_b = Quaterniond::Identity();
    DynamicAttachmentCompliance compliance;
};

struct PhysicsReleaseDynamicAttachmentCommand {
    DynamicAttachmentHandle handle;
};

struct PhysicsUpdateDynamicAttachmentComplianceCommand {
    DynamicAttachmentHandle handle;
    DynamicAttachmentCompliance compliance;
};

struct PhysicsClearDynamicAttachmentsCommand {
    // Optional generation barrier minted at enqueue time (0 => allocate barrier on apply).
    std::uint64_t generation_barrier = 0;
};

using PhysicsCommand = std::variant<PhysicsJointCommand, PhysicsJointCompositeCommand,
        PhysicsJointGainsCommand, PhysicsJointResetCommand,
        PhysicsLinkResetCommand, PhysicsLinkForceCommand, PhysicsDeformableForceCommand,
        PhysicsClearForcesCommand,
        PhysicsCreateDynamicAttachmentCommand, PhysicsRebindDynamicAttachmentCommand,
        PhysicsReleaseDynamicAttachmentCommand, PhysicsUpdateDynamicAttachmentComplianceCommand,
        PhysicsClearDynamicAttachmentsCommand>;
using PhysicsCommands = std::vector<PhysicsCommand>;

// Indices address the immutable compiled topology, never SceneTree objects.
GOBOT_EXPORT bool ValidatePhysicsLinkForceTarget(const PhysicsSceneSnapshot& snapshot,
        const std::string& robot, const std::string& link, std::string* error);
GOBOT_EXPORT bool ValidatePhysicsCommands(const PhysicsSceneSnapshot& snapshot,
        const PhysicsCommands& commands, std::string* error);
GOBOT_EXPORT bool ApplyPhysicsCommands(PhysicsWorld& world, const PhysicsCommands& commands,
        std::string* error);
GOBOT_EXPORT std::size_t PhysicsCommandsBytes(const PhysicsCommands& commands);

} // namespace gobot
