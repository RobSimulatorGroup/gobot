/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/robot_3d.hpp"

#include <utility>

#include "gobot/core/registration.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/rigid_body_3d.hpp"

namespace gobot {
namespace {

struct Robot3DModeUndoState final : NodePropertyUndoState {
    struct JointReferenceSnapshot {
        ObjectID joint_id;
        RealType motion_reference_position{0.0};
        bool has_authored_motion_reference{false};
        bool assembly_pose_valid{false};
    };
    std::vector<JointReferenceSnapshot> joints;
};

void CollectJointReferenceSnapshots(
        const Node* node,
        const Node* root_robot,
        std::vector<Robot3DModeUndoState::JointReferenceSnapshot>* out_snapshots) {
    if (node == nullptr || out_snapshots == nullptr) {
        return;
    }
    if (node != root_robot && Object::PointerCastTo<Robot3D>(node) != nullptr &&
        !Robot3D::IsMountedSubRobot(node)) {
        return;
    }
    if (const auto* joint = Object::PointerCastTo<Joint3D>(node)) {
        out_snapshots->push_back({
                joint->GetInstanceId(),
                joint->GetMotionReferencePosition(),
                joint->HasAuthoredMotionReference(),
                joint->HasCapturedAssemblyPose()});
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectJointReferenceSnapshots(node->GetChild(static_cast<int>(i)), root_robot, out_snapshots);
    }
}

bool HasLockedMotionJoint(const Node* node, const Node* root_robot) {
    if (node == nullptr) {
        return false;
    }
    if (node != root_robot && Object::PointerCastTo<Robot3D>(node) != nullptr &&
        !Robot3D::IsMountedSubRobot(node)) {
        return false;
    }
    if (const auto* joint = Object::PointerCastTo<Joint3D>(node);
        joint != nullptr && joint->IsMotionEditLocked()) {
        return true;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (HasLockedMotionJoint(node->GetChild(static_cast<int>(i)), root_robot)) {
            return true;
        }
    }
    return false;
}

} // namespace

void Robot3D::SetSourcePath(std::string source_path) {
    source_path_ = std::move(source_path);
}

const std::string& Robot3D::GetSourcePath() const {
    return source_path_;
}

void Robot3D::SetCollisionExclusions(std::vector<std::array<std::string, 2>> exclusions) {
    collision_exclusions_ = std::move(exclusions);
}

const std::vector<std::array<std::string, 2>>& Robot3D::GetCollisionExclusions() const {
    return collision_exclusions_;
}

void Robot3D::SetMode(RobotMode mode) {
    reenter_motion_after_bulk_restore_ = false;
    const Robot3D* owner = FindOwningRobot(this);
    if (owner != nullptr && owner != this) {
        mode_ = mode;
        SetJointMotionModeRecursive(this, owner->GetMode() == RobotMode::Motion);
        return;
    }
    if (mode_ == mode) {
        return;
    }

    if (mode == RobotMode::Motion) {
        SetJointMotionModeRecursive(this, true);
    } else {
        SetJointMotionModeRecursive(this, false);
    }
    mode_ = mode;
}

RobotMode Robot3D::GetMode() const {
    return mode_;
}

bool Robot3D::IsMountedSubRobot() const {
    return IsMountedSubRobot(this);
}

bool Robot3D::IsMountedSubRobot(const Node* node) {
    if (node == nullptr || Object::PointerCastTo<Robot3D>(node) == nullptr) {
        return false;
    }
    const Node* parent = node->GetParent();
    if (parent == nullptr || Object::PointerCastTo<Joint3D>(parent) == nullptr) {
        return false;
    }
    for (const Node* ancestor = parent->GetParent(); ancestor != nullptr; ancestor = ancestor->GetParent()) {
        if (Object::PointerCastTo<RigidBody3D>(ancestor) != nullptr) {
            return false;
        }
        if (Object::PointerCastTo<Robot3D>(ancestor) != nullptr) {
            return true;
        }
    }
    return false;
}

const Robot3D* Robot3D::FindOwningRobot(const Node* node) {
    for (const Node* ancestor = node; ancestor != nullptr; ancestor = ancestor->GetParent()) {
        if (Object::PointerCastTo<RigidBody3D>(ancestor) != nullptr) {
            return nullptr;
        }
        if (const auto* robot = Object::PointerCastTo<Robot3D>(ancestor)) {
            if (!robot->IsMountedSubRobot()) {
                return robot;
            }
        }
    }
    return nullptr;
}

Robot3D* Robot3D::FindOwningRobot(Node* node) {
    return const_cast<Robot3D*>(FindOwningRobot(static_cast<const Node*>(node)));
}

std::string Robot3D::GetMountedScopePrefix(const Node* node, const Robot3D* owning_robot) {
    if (node == nullptr || owning_robot == nullptr) {
        return {};
    }
    std::vector<std::string> mount_segments;
    const Node* current = node;
    for (; current != nullptr && current != owning_robot; current = current->GetParent()) {
        if (Object::PointerCastTo<RigidBody3D>(current) != nullptr) {
            return {};
        }
        if (const auto* sub_robot = Object::PointerCastTo<Robot3D>(current)) {
            if (!sub_robot->IsMountedSubRobot()) {
                return {};
            }
            const auto* mount_joint = Object::PointerCastTo<Joint3D>(sub_robot->GetParent());
            if (mount_joint == nullptr || mount_joint->GetName().empty()) {
                return {};
            }
            mount_segments.push_back(mount_joint->GetName());
        }
    }
    if (current != owning_robot) {
        return {};
    }
    std::string prefix;
    for (auto it = mount_segments.rbegin(); it != mount_segments.rend(); ++it) {
        prefix += *it;
        prefix.push_back('/');
    }
    return prefix;
}

bool Robot3D::HasArticulatedJoint(const Node* node, bool posed_only) {
    if (node == nullptr) {
        return false;
    }
    if (Object::PointerCastTo<Robot3D>(node) != nullptr && !IsMountedSubRobot(node)) {
        return false;
    }
    if (const auto* joint = Object::PointerCastTo<Joint3D>(node);
        joint != nullptr && (!posed_only || joint->IsMotionEditLocked() || joint->HasMotionOffset())) {
        return true;
    }
    for (std::size_t index = 0; index < node->GetChildCount(); ++index) {
        if (HasArticulatedJoint(node->GetChild(static_cast<int>(index)), posed_only)) {
            return true;
        }
    }
    return false;
}

void Robot3D::NotificationCallBack(NotificationType notification) {
    switch (notification) {
        case NotificationType::Parented:
        case NotificationType::Unparented: {
            const Robot3D* owner = FindOwningRobot(this);
            const bool should_enable =
                    owner != nullptr ? (owner->GetMode() == RobotMode::Motion)
                                     : (mode_ == RobotMode::Motion);
            SetJointMotionModeRecursive(this, should_enable);
            break;
        }
        default:
            break;
    }
}

bool Robot3D::CanEditChildren(const Node* child, std::string* out_reason) const {
    // Robot3D defines the articulation ownership boundary for its subtree, matching
    // Joint3D::SyncMotionModeFromAncestorRobot() and SetJointMotionModeRecursive().
    if (mode_ != RobotMode::Motion) {
        return true;
    }
    if (HasLockedMotionJoint(this, this)) {
        if (child != nullptr && !HasArticulatedJoint(child, false)) {
            return true;
        }
    } else if (child == nullptr || FindOwningRobot(child->GetParent()) == this ||
               !HasArticulatedJoint(child, true)) {
        // Unlocked Motion robot: allow edits, except bringing in a foreign subtree whose
        // joints are already posed. Attaching it would enable motion mode on those joints
        // and apply their offsets on top of the serialized assembly transforms.
        return true;
    }
    if (out_reason != nullptr) {
        *out_reason = "Cannot modify articulated hierarchy inside Robot3D '" + GetName() +
                      "' while Motion mode is active; switch Robot3D to Assembly mode first.";
    }
    return false;
}

std::unique_ptr<NodePropertyUndoState> Robot3D::CapturePropertyUndoState(
        const std::string& property_name) const {
    if (property_name == "mode") {
        auto state = std::make_unique<Robot3DModeUndoState>();
        CollectJointReferenceSnapshots(this, this, &state->joints);
        return state;
    }
    return Node3D::CapturePropertyUndoState(property_name);
}

void Robot3D::RestorePropertyUndoState(
        const std::string& property_name,
        const NodePropertyUndoState& state) {
    const auto* mode_state = dynamic_cast<const Robot3DModeUndoState*>(&state);
    if (mode_state == nullptr) {
        Node3D::RestorePropertyUndoState(property_name, state);
        return;
    }
    for (const auto& snapshot : mode_state->joints) {
        if (auto* joint = Object::PointerCastTo<Joint3D>(ObjectDB::GetInstance(snapshot.joint_id));
            joint != nullptr && !joint->IsDeletedInUndo() && FindOwningRobot(joint->GetParent()) == this) {
            joint->RestoreMotionReferenceState(
                    snapshot.motion_reference_position,
                    snapshot.has_authored_motion_reference,
                    snapshot.assembly_pose_valid);
        }
    }
}

void Robot3D::OnBeforeBulkPropertyRestore() {
    if (mode_ == RobotMode::Motion) {
        SetMode(RobotMode::Assembly);
        reenter_motion_after_bulk_restore_ = true;
    }
    Node3D::OnBeforeBulkPropertyRestore();
}

void Robot3D::OnAfterBulkPropertyRestore() {
    if (reenter_motion_after_bulk_restore_) {
        reenter_motion_after_bulk_restore_ = false;
        SetMode(RobotMode::Motion);
    }
    Node3D::OnAfterBulkPropertyRestore();
}

void Robot3D::SetJointMotionModeRecursive(Node* node, bool enabled) {
    if (!node) {
        return;
    }

    if (node != this && Object::PointerCastTo<Robot3D>(node) != nullptr &&
        !IsMountedSubRobot(node)) {
        return;
    }

    if (auto* joint = Object::PointerCastTo<Joint3D>(node)) {
        joint->SetMotionModeEnabled(enabled);
    }

    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        SetJointMotionModeRecursive(node->GetChild(static_cast<int>(i)), enabled);
    }
}

} // namespace gobot

GOBOT_REGISTRATION {

    QuickEnumeration_<RobotMode>("RobotMode");

    Class_<Robot3D>("Robot3D")
            .constructor()(CtorAsRawPtr)
            .property("collision_exclusions", &Robot3D::GetCollisionExclusions, &Robot3D::SetCollisionExclusions)
            .property("mode", &Robot3D::GetMode, &Robot3D::SetMode)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetRestorePriority(20)
                                .SetDeferredRestore(true)))
            .property("source_path", &Robot3D::GetSourcePath, &Robot3D::SetSourcePath);

};
