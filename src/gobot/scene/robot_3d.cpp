/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/robot_3d.hpp"

#include <utility>

#include "gobot/core/registration.hpp"
#include "gobot/scene/joint_3d.hpp"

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
    if (node != root_robot && Object::PointerCastTo<Robot3D>(node) != nullptr) {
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
    if (node != root_robot && Object::PointerCastTo<Robot3D>(node) != nullptr) {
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

bool SubtreeContainsJoint(const Node* node) {
    if (node == nullptr || Object::PointerCastTo<Robot3D>(node) != nullptr) {
        return false;
    }
    if (Object::PointerCastTo<Joint3D>(node) != nullptr) {
        return true;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (SubtreeContainsJoint(node->GetChild(static_cast<int>(i)))) {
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

bool Robot3D::CanEditChildren(const Node* child, std::string* out_reason) const {
    if (mode_ == RobotMode::Motion &&
        HasLockedMotionJoint(this, this) &&
        (child == nullptr || SubtreeContainsJoint(child))) {
        if (out_reason != nullptr) {
            *out_reason = "Cannot modify articulated hierarchy inside Robot3D '" + GetName() +
                          "' while Motion mode is active; switch Robot3D to Assembly mode first.";
        }
        return false;
    }
    // Robot3D defines the articulation ownership boundary for its subtree, matching
    // Joint3D::SyncMotionModeFromAncestorRobot() and SetJointMotionModeRecursive().
    return true;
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
            joint != nullptr && !joint->IsDeletedInUndo()) {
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

    if (node != this && Object::PointerCastTo<Robot3D>(node) != nullptr) {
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
