/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/joint_3d.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"
#include "gobot/core/constraint_impedance.hpp"
#include "gobot/scene/robot_3d.hpp"

namespace gobot {
namespace {

bool IsJointAssemblyTransformProperty(const std::string& property_name) {
    return property_name == "position" ||
           property_name == "rotation_degrees" ||
           property_name == "scale";
}

struct Joint3DPropertyUndoState final : NodePropertyUndoState {
    RealType joint_position{0.0};
    RealType initial_position{0.0};
    bool has_authored_initial_position{false};
    RealType motion_reference_position{0.0};
    bool has_authored_motion_reference{false};
    bool assembly_pose_valid{false};
};

} // namespace

void Joint3D::SetJointType(JointType joint_type) {
    joint_type_ = joint_type;
    const RealType clamped_position = ClampJointPosition(joint_position_);
    if (motion_mode_enabled_ && clamped_position != joint_position_) {
        has_authored_motion_reference_ = true;
    }
    joint_position_ = clamped_position;
    initial_position_ = ClampJointPosition(initial_position_);
    if (!motion_mode_enabled_ && !has_authored_motion_reference_) {
        motion_reference_position_ = joint_position_;
    }
    ApplyJointMotion();
}

JointType Joint3D::GetJointType() const {
    return joint_type_;
}

void Joint3D::SetParentLink(std::string parent_link) {
    parent_link_ = std::move(parent_link);
}

const std::string& Joint3D::GetParentLink() const {
    return parent_link_;
}

void Joint3D::SetChildLink(std::string child_link) {
    child_link_ = std::move(child_link);
}

const std::string& Joint3D::GetChildLink() const {
    return child_link_;
}

void Joint3D::SetAxis(const Vector3& axis) {
    if (!axis.allFinite() || axis.isZero(CMP_EPSILON)) {
        LOG_ERROR("Joint3D axis must be finite and non-zero.");
        return;
    }
    axis_ = axis.normalized();
    ApplyJointMotion();
}

const Vector3& Joint3D::GetAxis() const {
    return axis_;
}

void Joint3D::SetLowerLimit(RealType lower_limit) {
    if (!std::isfinite(lower_limit)) {
        LOG_ERROR("Joint3D lower_limit must be finite.");
        return;
    }
    lower_limit_ = lower_limit;
    const RealType clamped_position = ClampJointPosition(joint_position_);
    if (motion_mode_enabled_ && clamped_position != joint_position_) {
        has_authored_motion_reference_ = true;
    }
    joint_position_ = clamped_position;
    initial_position_ = ClampJointPosition(initial_position_);
    if (!motion_mode_enabled_ && !has_authored_motion_reference_) {
        motion_reference_position_ = joint_position_;
    }
    ApplyJointMotion();
}

RealType Joint3D::GetLowerLimit() const {
    return lower_limit_;
}

void Joint3D::SetUpperLimit(RealType upper_limit) {
    if (!std::isfinite(upper_limit)) {
        LOG_ERROR("Joint3D upper_limit must be finite.");
        return;
    }
    upper_limit_ = upper_limit;
    const RealType clamped_position = ClampJointPosition(joint_position_);
    if (motion_mode_enabled_ && clamped_position != joint_position_) {
        has_authored_motion_reference_ = true;
    }
    joint_position_ = clamped_position;
    initial_position_ = ClampJointPosition(initial_position_);
    if (!motion_mode_enabled_ && !has_authored_motion_reference_) {
        motion_reference_position_ = joint_position_;
    }
    ApplyJointMotion();
}

RealType Joint3D::GetUpperLimit() const {
    return upper_limit_;
}

void Joint3D::SetEffortLimit(RealType effort_limit) {
    if (effort_limit < 0) {
        LOG_ERROR("Joint3D effort limit cannot be negative.");
        return;
    }
    effort_limit_ = effort_limit;
}

RealType Joint3D::GetEffortLimit() const {
    return effort_limit_;
}

void Joint3D::SetVelocityLimit(RealType velocity_limit) {
    if (velocity_limit < 0) {
        LOG_ERROR("Joint3D velocity limit cannot be negative.");
        return;
    }
    velocity_limit_ = velocity_limit;
}

RealType Joint3D::GetVelocityLimit() const {
    return velocity_limit_;
}

void Joint3D::SetDamping(RealType damping) {
    if (damping < 0) {
        LOG_ERROR("Joint3D damping cannot be negative.");
        return;
    }
    damping_ = damping;
}

RealType Joint3D::GetDamping() const {
    return damping_;
}

void Joint3D::SetArmature(RealType armature) {
    if (armature < 0) {
        LOG_ERROR("Joint3D armature cannot be negative.");
        return;
    }
    armature_ = armature;
}

RealType Joint3D::GetArmature() const {
    return armature_;
}

void Joint3D::SetFrictionLoss(RealType friction_loss) {
    if (friction_loss < 0) {
        LOG_ERROR("Joint3D friction loss cannot be negative.");
        return;
    }
    friction_loss_ = friction_loss;
}

RealType Joint3D::GetFrictionLoss() const {
    return friction_loss_;
}

void Joint3D::SetLimitStiffness(RealType value) {
    if (!std::isfinite(value) || value < 0) {
        LOG_ERROR("Joint3D limit_stiffness must be finite and non-negative.");
        return;
    }
    limit_stiffness_ = value;
}

RealType Joint3D::GetLimitStiffness() const { return limit_stiffness_; }

void Joint3D::SetLimitDamping(RealType value) {
    if (!std::isfinite(value) || value < 0) {
        LOG_ERROR("Joint3D limit_damping must be finite and non-negative.");
        return;
    }
    limit_damping_ = value;
}

RealType Joint3D::GetLimitDamping() const { return limit_damping_; }

void Joint3D::SetLimitCompliance(RealType value) {
    if (!std::isfinite(value) || value < 0) {
        LOG_ERROR("Joint3D limit_compliance must be finite and non-negative.");
        return;
    }
    limit_compliance_ = value;
}

RealType Joint3D::GetLimitCompliance() const { return limit_compliance_; }

void Joint3D::SetLimitDampingRatio(RealType value) {
    if (!std::isfinite(value) || value < 0) {
        LOG_ERROR("Joint3D limit_damping_ratio must be finite and non-negative.");
        return;
    }
    limit_damping_ratio_ = value;
}

RealType Joint3D::GetLimitDampingRatio() const { return limit_damping_ratio_; }

void Joint3D::SetLimitImpedance(const std::vector<RealType>& value) {
    if (!IsValidConstraintImpedance(value)) {
        LOG_ERROR("Invalid joint limit impedance curve.");
        return;
    }
    limit_impedance_ = value;
}

const std::vector<RealType>& Joint3D::GetLimitImpedance() const { return limit_impedance_; }

void Joint3D::SetActuatorConfig(const Ref<JointActuatorConfig>& config) {
    actuator_config_ = config;
}

const Ref<JointActuatorConfig>& Joint3D::GetActuatorConfig() const {
    return actuator_config_;
}

void Joint3D::SetMimicJoint(std::string mimic_joint) {
    mimic_joint_ = std::move(mimic_joint);
}

const std::string& Joint3D::GetMimicJoint() const {
    return mimic_joint_;
}

void Joint3D::SetMimicMultiplier(RealType multiplier) {
    if (!std::isfinite(multiplier)) {
        LOG_ERROR("Joint3D mimic_multiplier must be finite.");
        return;
    }
    mimic_multiplier_ = multiplier;
}

RealType Joint3D::GetMimicMultiplier() const {
    return mimic_multiplier_;
}

void Joint3D::SetMimicOffset(RealType offset) {
    if (!std::isfinite(offset)) {
        LOG_ERROR("Joint3D mimic_offset must be finite.");
        return;
    }
    mimic_offset_ = offset;
}

RealType Joint3D::GetMimicOffset() const {
    return mimic_offset_;
}

void Joint3D::SetMimicStiffness(RealType value) {
    if (!std::isfinite(value) || value < 0) {
        LOG_ERROR("Joint3D mimic_stiffness must be finite and non-negative.");
        return;
    }
    mimic_stiffness_ = value;
}

RealType Joint3D::GetMimicStiffness() const { return mimic_stiffness_; }

void Joint3D::SetMimicDamping(RealType value) {
    if (!std::isfinite(value) || value < 0) {
        LOG_ERROR("Joint3D mimic_damping must be finite and non-negative.");
        return;
    }
    mimic_damping_ = value;
}

RealType Joint3D::GetMimicDamping() const { return mimic_damping_; }

void Joint3D::SetMimicCompliance(RealType value) {
    if (!std::isfinite(value) || value < 0) {
        LOG_ERROR("Joint3D mimic_compliance must be finite and non-negative.");
        return;
    }
    mimic_compliance_ = value;
}

RealType Joint3D::GetMimicCompliance() const { return mimic_compliance_; }

void Joint3D::SetMimicDampingRatio(RealType value) {
    if (!std::isfinite(value) || value < 0) {
        LOG_ERROR("Joint3D mimic_damping_ratio must be finite and non-negative.");
        return;
    }
    mimic_damping_ratio_ = value;
}

RealType Joint3D::GetMimicDampingRatio() const { return mimic_damping_ratio_; }

void Joint3D::SetMimicImpedance(const std::vector<RealType>& value) {
    if (!IsValidConstraintImpedance(value)) {
        LOG_ERROR("Invalid joint mimic impedance curve.");
        return;
    }
    mimic_impedance_ = value;
}

const std::vector<RealType>& Joint3D::GetMimicImpedance() const { return mimic_impedance_; }

RealType Joint3D::ClampJointPosition(RealType joint_position) const {
    if (HasJointPositionLimits()) {
        return std::clamp(joint_position, lower_limit_, upper_limit_);
    }

    return joint_position;
}

Affine3 Joint3D::GetJointMotionTransform(RealType joint_position) const {
    Affine3 motion = Affine3::Identity();
    if (joint_type_ == JointType::Revolute || joint_type_ == JointType::Continuous) {
        motion.linear() = AngleAxis(joint_position, axis_).toRotationMatrix();
    } else if (joint_type_ == JointType::Prismatic) {
        motion.translation() = axis_ * joint_position;
    }

    return motion;
}

Affine3 Joint3D::GetCurrentMotionDelta() const {
    const Affine3 reference_motion = GetJointMotionTransform(motion_reference_position_);
    const Affine3 current_motion = GetJointMotionTransform(joint_position_);
    return current_motion * reference_motion.inverse();
}

bool Joint3D::HasMotionOffset() const {
    return !GetCurrentMotionDelta().isApprox(Affine3::Identity(), CMP_EPSILON);
}

void Joint3D::ApplyJointMotion() {
    if (!motion_mode_enabled_) {
        return;
    }

    if (!assembly_pose_valid_) {
        if (!HasMotionOffset()) {
            return;
        }
        CaptureAssemblyPose();
    }

    const Affine3 motion_delta = GetCurrentMotionDelta();
    child_assembly_transforms_.erase(
            std::remove_if(
                    child_assembly_transforms_.begin(),
                    child_assembly_transforms_.end(),
                    [this, &motion_delta](const ChildAssemblyTransform& entry) {
                        auto* child = Object::PointerCastTo<Node3D>(ObjectDB::GetInstance(entry.child_id));
                        if (child == nullptr || child->GetParent() != this) {
                            return true;
                        }
                        child->SetTransform(motion_delta * entry.transform);
                        return false;
                    }),
            child_assembly_transforms_.end());
}

void Joint3D::SetJointPosition(RealType joint_position) {
    if (!std::isfinite(joint_position)) {
        LOG_ERROR("Joint3D joint_position must be finite.");
        return;
    }
    const RealType clamped_position = ClampJointPosition(joint_position);
    joint_position_ = clamped_position;
    if (motion_mode_enabled_) {
        has_authored_motion_reference_ = true;
    } else if (!has_authored_motion_reference_) {
        motion_reference_position_ = clamped_position;
    }
    ApplyJointMotion();
}

RealType Joint3D::GetJointPosition() const {
    return joint_position_;
}

void Joint3D::SetJointReferencePosition(RealType reference_position) {
    if (!std::isfinite(reference_position)) {
        LOG_ERROR("Joint3D joint_reference_position must be finite.");
        return;
    }
    joint_reference_position_ = reference_position;
}

RealType Joint3D::GetJointReferencePosition() const {
    return joint_reference_position_;
}

void Joint3D::SetMotionReferencePosition(RealType reference_position) {
    if (!std::isfinite(reference_position)) {
        LOG_ERROR("Joint3D motion_reference_position must be finite.");
        return;
    }
    motion_reference_position_ = reference_position;
    has_authored_motion_reference_ = true;
    ApplyJointMotion();
}

RealType Joint3D::GetMotionReferencePosition() const {
    return motion_reference_position_;
}

bool Joint3D::HasAuthoredMotionReference() const {
    return has_authored_motion_reference_;
}

bool Joint3D::HasCapturedAssemblyPose() const {
    return assembly_pose_valid_;
}

void Joint3D::RestoreMotionReferenceState(
        RealType reference_position,
        bool has_authored,
        bool assembly_pose_valid) {
    if (!std::isfinite(reference_position)) {
        return;
    }
    if (!assembly_pose_valid) {
        if (assembly_pose_valid_) {
            RestoreAssemblyPose();
            assembly_pose_valid_ = false;
            child_assembly_transforms_.clear();
        }
    } else if (motion_mode_enabled_ && !assembly_pose_valid_) {
        CaptureAssemblyPose();
    }
    motion_reference_position_ = reference_position;
    has_authored_motion_reference_ = has_authored;
    ApplyJointMotion();
}

void Joint3D::SetInitialPosition(RealType initial_position) {
    if (!std::isfinite(initial_position)) {
        LOG_ERROR("Joint3D initial_position must be finite.");
        return;
    }
    initial_position_ = ClampJointPosition(initial_position);
    has_authored_initial_position_ = true;
}

RealType Joint3D::GetInitialPosition() const {
    return initial_position_;
}

bool Joint3D::HasAuthoredInitialPosition() const {
    return has_authored_initial_position_;
}

void Joint3D::SetInitialVelocity(RealType initial_velocity) {
    if (!std::isfinite(initial_velocity)) {
        LOG_ERROR("Joint3D initial_velocity must be finite.");
        return;
    }
    initial_velocity_ = initial_velocity;
}

RealType Joint3D::GetInitialVelocity() const {
    return initial_velocity_;
}

void Joint3D::ResetJointPosition() {
    SetJointPosition(0.0);
}

bool Joint3D::HasJointPositionLimits() const {
    return (joint_type_ == JointType::Revolute || joint_type_ == JointType::Prismatic) &&
           lower_limit_ < upper_limit_;
}

void Joint3D::CaptureAssemblyPose() {
    if (!has_authored_motion_reference_) {
        motion_reference_position_ = joint_position_;
    }
    child_assembly_transforms_.clear();
    child_assembly_transforms_.reserve(GetChildCount());

    for (std::size_t i = 0; i < GetChildCount(); ++i) {
        auto* child_node_3d = Object::PointerCastTo<Node3D>(GetChild(static_cast<int>(i)));
        if (child_node_3d) {
            child_assembly_transforms_.push_back(
                    {child_node_3d->GetInstanceId(), child_node_3d->GetTransform()});
        }
    }

    assembly_pose_valid_ = true;
}

void Joint3D::RestoreAssemblyPose() {
    if (!assembly_pose_valid_) {
        return;
    }

    child_assembly_transforms_.erase(
            std::remove_if(
                    child_assembly_transforms_.begin(),
                    child_assembly_transforms_.end(),
                    [this](const ChildAssemblyTransform& entry) {
                        auto* child = Object::PointerCastTo<Node3D>(ObjectDB::GetInstance(entry.child_id));
                        if (child == nullptr || child->GetParent() != this) {
                            return true;
                        }
                        child->SetTransform(entry.transform);
                        return false;
                    }),
            child_assembly_transforms_.end());
}

bool Joint3D::GetAssemblyChildTransform(const Node3D* child, Affine3* transform) const {
    if (!assembly_pose_valid_ || child == nullptr || transform == nullptr || child->GetParent() != this) {
        return false;
    }

    const ObjectID child_id = child->GetInstanceId();
    const auto child_transform = std::find_if(
            child_assembly_transforms_.begin(),
            child_assembly_transforms_.end(),
            [child_id](const ChildAssemblyTransform& entry) { return entry.child_id == child_id; });
    if (child_transform == child_assembly_transforms_.end()) {
        return false;
    }

    *transform = child_transform->transform;
    return true;
}

void Joint3D::SetMotionModeEnabled(bool enabled) {
    if (enabled) {
        if (motion_mode_enabled_ && assembly_pose_valid_) {
            return;
        }
        CaptureAssemblyPose();
        motion_mode_enabled_ = true;
        ApplyJointMotion();
        return;
    }

    if (!motion_mode_enabled_ && !assembly_pose_valid_) {
        return;
    }
    RestoreAssemblyPose();
    motion_mode_enabled_ = false;
    assembly_pose_valid_ = false;
    child_assembly_transforms_.clear();
}

bool Joint3D::IsMotionModeEnabled() const {
    return motion_mode_enabled_;
}

bool Joint3D::IsMotionEditLocked() const {
    return motion_mode_enabled_ && assembly_pose_valid_;
}

void Joint3D::SyncMotionModeFromAncestorRobot() {
    const Robot3D* owning_robot = Robot3D::FindOwningRobot(GetParent());

    const bool should_enable = owning_robot != nullptr && owning_robot->GetMode() == RobotMode::Motion;
    if (!should_enable) {
        SetMotionModeEnabled(false);
        return;
    }
    if (motion_mode_enabled_) {
        return;
    }

    motion_mode_enabled_ = true;
    if (!GetCurrentMotionDelta().isApprox(Affine3::Identity(), CMP_EPSILON)) {
        CaptureAssemblyPose();
        ApplyJointMotion();
    }
}

void Joint3D::SetDriveMode(JointDriveMode drive_mode) {
    drive_mode_ = drive_mode;
}

JointDriveMode Joint3D::GetDriveMode() const {
    return drive_mode_;
}

void Joint3D::SetDriveStiffness(RealType stiffness) {
    if (stiffness < 0.0) {
        LOG_ERROR("Joint3D drive stiffness cannot be negative.");
        return;
    }
    drive_stiffness_ = stiffness;
}

RealType Joint3D::GetDriveStiffness() const {
    return drive_stiffness_;
}

void Joint3D::SetDriveDamping(RealType damping) {
    if (damping < 0.0) {
        LOG_ERROR("Joint3D drive damping cannot be negative.");
        return;
    }
    drive_damping_ = damping;
}

RealType Joint3D::GetDriveDamping() const {
    return drive_damping_;
}

void Joint3D::SetControlLowerLimit(RealType lower_limit) {
    control_lower_limit_ = lower_limit;
}

RealType Joint3D::GetControlLowerLimit() const {
    return control_lower_limit_;
}

void Joint3D::SetControlUpperLimit(RealType upper_limit) {
    control_upper_limit_ = upper_limit;
}

RealType Joint3D::GetControlUpperLimit() const {
    return control_upper_limit_;
}

void Joint3D::SetForceLowerLimit(RealType lower_limit) {
    force_lower_limit_ = lower_limit;
}

RealType Joint3D::GetForceLowerLimit() const {
    return force_lower_limit_;
}

void Joint3D::SetForceUpperLimit(RealType upper_limit) {
    force_upper_limit_ = upper_limit;
}

RealType Joint3D::GetForceUpperLimit() const {
    return force_upper_limit_;
}

void Joint3D::SetGear(const std::vector<RealType>& gear) {
    gear_ = gear;
}

const std::vector<RealType>& Joint3D::GetGear() const {
    return gear_;
}

void Joint3D::SetAffineActuatorEnabled(bool enabled) {
    affine_actuator_enabled_ = enabled;
}

bool Joint3D::IsAffineActuatorEnabled() const {
    return affine_actuator_enabled_;
}

void Joint3D::SetAffineActuatorControlGain(RealType gain) {
    affine_actuator_control_gain_ = gain;
}

RealType Joint3D::GetAffineActuatorControlGain() const {
    return affine_actuator_control_gain_;
}

void Joint3D::SetAffineActuatorForceOffset(RealType offset) {
    affine_actuator_force_offset_ = offset;
}

RealType Joint3D::GetAffineActuatorForceOffset() const {
    return affine_actuator_force_offset_;
}

void Joint3D::SetAffineActuatorPositionGain(RealType gain) {
    affine_actuator_position_gain_ = gain;
}

RealType Joint3D::GetAffineActuatorPositionGain() const {
    return affine_actuator_position_gain_;
}

void Joint3D::SetAffineActuatorVelocityGain(RealType gain) {
    affine_actuator_velocity_gain_ = gain;
}

RealType Joint3D::GetAffineActuatorVelocityGain() const {
    return affine_actuator_velocity_gain_;
}

void Joint3D::SetAffineActuatorInheritRange(RealType inherit_range) {
    affine_actuator_inherit_range_ = inherit_range;
}

RealType Joint3D::GetAffineActuatorInheritRange() const {
    return affine_actuator_inherit_range_;
}

bool Joint3D::HasDrive() const {
    return drive_mode_ != JointDriveMode::Passive;
}

PropertySerializationAction Joint3D::ResolveSerializedProperty(
        const std::string& property_name,
        Variant* out_value) const {
    if (property_name == "motion_reference_position") {
        if (out_value != nullptr) {
            *out_value = Variant(motion_reference_position_);
        }
        return PropertySerializationAction::Override;
    }
    if (property_name == "joint_reference_position" &&
        joint_reference_position_ == static_cast<RealType>(0.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "initial_position" &&
        !has_authored_initial_position_ &&
        joint_position_ != static_cast<RealType>(0.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "initial_velocity" &&
        initial_velocity_ == static_cast<RealType>(0.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "mimic_joint" && mimic_joint_.empty()) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "mimic_multiplier" &&
        mimic_multiplier_ == static_cast<RealType>(1.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "mimic_offset" &&
        mimic_offset_ == static_cast<RealType>(0.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "mimic_stiffness" &&
        mimic_stiffness_ == static_cast<RealType>(0.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "mimic_damping" &&
        mimic_damping_ == static_cast<RealType>(0.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "mimic_compliance" &&
        mimic_compliance_ == static_cast<RealType>(0.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "mimic_damping_ratio" &&
        mimic_damping_ratio_ == static_cast<RealType>(1.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "mimic_impedance") {
        static const std::vector<RealType> kDefaultMimicImpedance{
                static_cast<RealType>(0.9),
                static_cast<RealType>(0.95),
                static_cast<RealType>(0.001),
                static_cast<RealType>(0.5),
                static_cast<RealType>(2.0)};
        if (mimic_impedance_ == kDefaultMimicImpedance) {
            return PropertySerializationAction::Skip;
        }
    }
    return Node3D::ResolveSerializedProperty(property_name, out_value);
}

PropertySerializationAction Joint3D::ResolveChildSerializedProperty(
        const Node* child,
        const std::string& property_name,
        Variant* out_value) const {
    if (!motion_mode_enabled_ ||
        (property_name != "position" &&
         property_name != "rotation_degrees" &&
         property_name != "scale")) {
        return Node3D::ResolveChildSerializedProperty(child, property_name, out_value);
    }

    const auto* child_node_3d = Object::PointerCastTo<Node3D>(child);
    Affine3 assembly_transform = Affine3::Identity();
    if (child_node_3d == nullptr || !GetAssemblyChildTransform(child_node_3d, &assembly_transform)) {
        return Node3D::ResolveChildSerializedProperty(child, property_name, out_value);
    }

    if (out_value != nullptr) {
        if (property_name == "position") {
            *out_value = Variant(Vector3(assembly_transform.translation()));
        } else if (property_name == "rotation_degrees") {
            const Vector3 euler = assembly_transform.GetEulerAngle(child_node_3d->GetEulerOrder());
            *out_value = Variant(Vector3{
                    RAD_TO_DEG(euler.x()),
                    RAD_TO_DEG(euler.y()),
                    RAD_TO_DEG(euler.z())});
        } else if (property_name == "scale") {
            *out_value = Variant(assembly_transform.GetScale());
        }
    }
    return PropertySerializationAction::Override;
}

bool Joint3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }

    if (property_name == "axis") {
        bool ok = false;
        const Vector3 axis = value.convert<Vector3>(&ok);
        if (!ok || !axis.allFinite() || axis.isZero(CMP_EPSILON)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(Vector3(axis.normalized()));
        }
        return true;
    }

    if (property_name == "effort_limit" ||
        property_name == "velocity_limit" ||
        property_name == "damping" ||
        property_name == "armature" ||
        property_name == "friction_loss" ||
        property_name == "limit_stiffness" ||
        property_name == "limit_damping" ||
        property_name == "limit_compliance" ||
        property_name == "limit_damping_ratio" ||
        property_name == "mimic_stiffness" ||
        property_name == "mimic_damping" ||
        property_name == "mimic_compliance" ||
        property_name == "mimic_damping_ratio" ||
        property_name == "drive_stiffness" ||
        property_name == "drive_damping") {
        bool ok = false;
        const RealType number = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(number) || number < 0.0) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(number);
        }
        return true;
    }

    if (property_name == "limit_impedance" ||
        property_name == "mimic_impedance") {
        bool ok = false;
        const auto impedance = value.convert<std::vector<RealType>>(&ok);
        if (!ok || !IsValidConstraintImpedance(impedance)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(impedance);
        }
        return true;
    }

    if (property_name == "lower_limit" ||
        property_name == "upper_limit" ||
        property_name == "joint_reference_position" ||
        property_name == "initial_velocity" ||
        property_name == "motion_reference_position" ||
        property_name == "mimic_multiplier" ||
        property_name == "mimic_offset") {
        bool ok = false;
        const RealType number = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(number)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(number);
        }
        return true;
    }

    if (property_name == "joint_position" ||
        property_name == "initial_position") {
        bool ok = false;
        const RealType position = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(position)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(ClampJointPosition(position));
        }
        return true;
    }

    return Node3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

bool Joint3D::CanEditProperty(
        const std::string& property_name,
        std::string* out_reason) const {
    if (IsMotionEditLocked() && IsJointAssemblyTransformProperty(property_name)) {
        if (out_reason != nullptr) {
            *out_reason = "Cannot edit assembly transform property '" + property_name +
                          "' on Joint3D '" + GetName() +
                          "' while Motion mode is active; switch Robot3D to Assembly mode first.";
        }
        return false;
    }
    return Node3D::CanEditProperty(property_name, out_reason);
}

bool Joint3D::CanEditChildProperty(
        const Node* child,
        const std::string& property_name,
        std::string* out_reason) const {
    if (IsMotionEditLocked() &&
        child != nullptr &&
        Object::PointerCastTo<Node3D>(child) != nullptr &&
        IsJointAssemblyTransformProperty(property_name)) {
        if (out_reason != nullptr) {
            *out_reason = "Cannot edit assembly transform property '" + property_name +
                          "' on child '" + child->GetName() +
                          "' driven by Joint3D '" + GetName() +
                          "' while Motion mode is active; switch Robot3D to Assembly mode first.";
        }
        return false;
    }
    return Node3D::CanEditChildProperty(child, property_name, out_reason);
}

bool Joint3D::CanEditChildren(const Node* child, std::string* out_reason) const {
    if (IsMotionEditLocked()) {
        if (out_reason != nullptr) {
            *out_reason = "Cannot modify children of Joint3D '" + GetName() +
                          "' while Motion mode is active; switch Robot3D to Assembly mode first.";
        }
        return false;
    }
    return Node3D::CanEditChildren(child, out_reason);
}

void Joint3D::NotificationCallBack(NotificationType notification) {
    switch (notification) {
        case NotificationType::Parented:
        case NotificationType::Unparented:
            SyncMotionModeFromAncestorRobot();
            break;
        default:
            break;
    }
}

void Joint3D::AddChildNotify(Node* child) {
    Node3D::AddChildNotify(child);
    if (!assembly_pose_valid_) {
        return;
    }
    auto* child_3d = Object::PointerCastTo<Node3D>(child);
    if (child_3d == nullptr) {
        return;
    }
    const ObjectID child_id = child_3d->GetInstanceId();
    const Affine3 assembly_transform =
            motion_mode_enabled_
                    ? (GetCurrentMotionDelta().inverse() * child_3d->GetTransform())
                    : child_3d->GetTransform();
    const auto it = std::find_if(
            child_assembly_transforms_.begin(),
            child_assembly_transforms_.end(),
            [child_id](const ChildAssemblyTransform& entry) { return entry.child_id == child_id; });
    if (it != child_assembly_transforms_.end()) {
        it->transform = assembly_transform;
    } else {
        child_assembly_transforms_.push_back({child_id, assembly_transform});
    }
}

void Joint3D::RemoveChildNotify(Node* child) {
    Node3D::RemoveChildNotify(child);
    if (child == nullptr || child_assembly_transforms_.empty()) {
        return;
    }
    const ObjectID child_id = child->GetInstanceId();
    child_assembly_transforms_.erase(
            std::remove_if(
                    child_assembly_transforms_.begin(),
                    child_assembly_transforms_.end(),
                    [child_id](const ChildAssemblyTransform& entry) { return entry.child_id == child_id; }),
            child_assembly_transforms_.end());
}

std::unique_ptr<NodePropertyUndoState> Joint3D::CapturePropertyUndoState(
        const std::string& property_name) const {
    if (property_name == "joint_position" ||
        property_name == "initial_position" ||
        property_name == "motion_reference_position" ||
        property_name == "lower_limit" ||
        property_name == "upper_limit" ||
        property_name == "joint_type" ||
        property_name == "axis") {
        auto state = std::make_unique<Joint3DPropertyUndoState>();
        state->joint_position = joint_position_;
        state->initial_position = initial_position_;
        state->has_authored_initial_position = has_authored_initial_position_;
        state->motion_reference_position = motion_reference_position_;
        state->has_authored_motion_reference = has_authored_motion_reference_;
        state->assembly_pose_valid = assembly_pose_valid_;
        return state;
    }
    return Node3D::CapturePropertyUndoState(property_name);
}

void Joint3D::RestorePropertyUndoState(
        const std::string& property_name,
        const NodePropertyUndoState& state) {
    const auto* joint_state = dynamic_cast<const Joint3DPropertyUndoState*>(&state);
    if (joint_state == nullptr) {
        Node3D::RestorePropertyUndoState(property_name, state);
        return;
    }
    if (!joint_state->assembly_pose_valid) {
        if (assembly_pose_valid_) {
            RestoreAssemblyPose();
            assembly_pose_valid_ = false;
            child_assembly_transforms_.clear();
        }
    } else if (motion_mode_enabled_ && !assembly_pose_valid_) {
        CaptureAssemblyPose();
    }
    if (Node::FindOwningSceneInstance(this) == nullptr) {
        joint_position_ = ClampJointPosition(joint_state->joint_position);
        initial_position_ = ClampJointPosition(joint_state->initial_position);
        has_authored_initial_position_ = joint_state->has_authored_initial_position;
    }
    motion_reference_position_ = joint_state->motion_reference_position;
    has_authored_motion_reference_ = joint_state->has_authored_motion_reference;
    ApplyJointMotion();
}

void Joint3D::OnBeforeBulkPropertyRestore() {
    has_authored_motion_reference_ = true;
    Node3D::OnBeforeBulkPropertyRestore();
}

void Joint3D::OnPropertyRestoredAsUnauthoredDefault(const std::string& property_name) {
    if (property_name == "initial_position") {
        has_authored_initial_position_ = false;
    }
    Node3D::OnPropertyRestoredAsUnauthoredDefault(property_name);
}

void Joint3D::OnSceneInstantiated() {
    has_authored_motion_reference_ = true;
    Node3D::OnSceneInstantiated();
}

} // namespace gobot

GOBOT_REGISTRATION {

    USING_ENUM_BITWISE_OPERATORS;

    QuickEnumeration_<JointType>("JointType");
    QuickEnumeration_<JointDriveMode>("JointDriveMode");

    const auto non_fixed_joint = PropertyCondition::NotEquals("joint_type", JointType::Fixed);
    const auto single_dof_joint = PropertyCondition::In(
            "joint_type", {JointType::Revolute, JointType::Continuous, JointType::Prismatic});
    const auto limited_joint = PropertyCondition::In(
            "joint_type", {JointType::Revolute, JointType::Prismatic});
    const auto axis_joint = PropertyCondition::In(
            "joint_type", {JointType::Revolute, JointType::Continuous, JointType::Prismatic, JointType::Planar});
    const auto angular_joint = PropertyCondition::In(
            "joint_type", {JointType::Revolute, JointType::Continuous});
    const auto prismatic_joint = PropertyCondition::Equals("joint_type", JointType::Prismatic);
    const auto active_drive = PropertyCondition::NotEquals("drive_mode", JointDriveMode::Passive);
    const auto affine_enabled = PropertyCondition::Equals("affine_actuator_enabled", true);

    const PropertyUnitRule angular_pos_unit{{angular_joint}, "deg", true};
    const PropertyUnitRule prismatic_pos_unit{{prismatic_joint}, "m", false};
    const PropertyUnitRule angular_vel_unit{{angular_joint}, "deg/s", true};
    const PropertyUnitRule prismatic_vel_unit{{prismatic_joint}, "m/s", false};
    const PropertyUnitRule angular_effort_unit{{angular_joint}, "Nm", false};
    const PropertyUnitRule prismatic_effort_unit{{prismatic_joint}, "N", false};

    Class_<Joint3D>("Joint3D")
            .constructor()(CtorAsRawPtr)
            .property("joint_type", &Joint3D::GetJointType, &Joint3D::SetJointType)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Kinematics")
                                .SetRestorePriority(10)))
            .property("parent_link", &Joint3D::GetParentLink, &Joint3D::SetParentLink)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Kinematics")))
            .property("child_link", &Joint3D::GetChildLink, &Joint3D::SetChildLink)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Kinematics")))
            .property("axis", &Joint3D::GetAxis, &Joint3D::SetAxis)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Kinematics")
                                .AddVisibleWhen(axis_joint)))
            .property("joint_reference_position",
                      &Joint3D::GetJointReferencePosition,
                      &Joint3D::SetJointReferencePosition)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Kinematics")
                                .SetRestorePriority(35)
                                .AddVisibleWhen(single_dof_joint)
                                .AddUnitRule(angular_pos_unit)
                                .AddUnitRule(prismatic_pos_unit)))
            .property("joint_position", &Joint3D::GetJointPosition, &Joint3D::SetJointPosition)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Kinematics")
                                .SetRestorePriority(40)
                                .SetDeferredRestore(true)
                                .SetDependsOn({"joint_type", "lower_limit", "upper_limit"})
                                .AddVisibleWhen(single_dof_joint)
                                .AddUnitRule(angular_pos_unit)
                                .AddUnitRule(prismatic_pos_unit)))
            .property("motion_reference_position",
                      &Joint3D::GetMotionReferencePosition,
                      &Joint3D::SetMotionReferencePosition)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetUsageFlags(PropertyUsageFlags::Storage)
                                .SetRestorePriority(45)
                                .SetInstanceOverridable(false)))
            .property("initial_position", &Joint3D::GetInitialPosition, &Joint3D::SetInitialPosition)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Kinematics")
                                .SetRestorePriority(40)
                                .SetDependsOn({"joint_type", "lower_limit", "upper_limit"})
                                .AddVisibleWhen(single_dof_joint)
                                .AddUnitRule(angular_pos_unit)
                                .AddUnitRule(prismatic_pos_unit)))
            .property("initial_velocity", &Joint3D::GetInitialVelocity, &Joint3D::SetInitialVelocity)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Kinematics")
                                .SetRestorePriority(40)
                                .AddVisibleWhen(single_dof_joint)
                                .AddUnitRule(angular_vel_unit)
                                .AddUnitRule(prismatic_vel_unit)))
            .property("lower_limit", &Joint3D::GetLowerLimit, &Joint3D::SetLowerLimit)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Limits")
                                .SetRestorePriority(30)
                                .AddVisibleWhen(limited_joint)
                                .AddUnitRule(angular_pos_unit)
                                .AddUnitRule(prismatic_pos_unit)))
            .property("upper_limit", &Joint3D::GetUpperLimit, &Joint3D::SetUpperLimit)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Limits")
                                .SetRestorePriority(30)
                                .AddVisibleWhen(limited_joint)
                                .AddUnitRule(angular_pos_unit)
                                .AddUnitRule(prismatic_pos_unit)))
            .property("effort_limit", &Joint3D::GetEffortLimit, &Joint3D::SetEffortLimit)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Limits")
                                .SetRestorePriority(30)
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(non_fixed_joint)
                                .AddUnitRule(angular_effort_unit)
                                .AddUnitRule(prismatic_effort_unit)))
            .property("velocity_limit", &Joint3D::GetVelocityLimit, &Joint3D::SetVelocityLimit)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Limits")
                                .SetRestorePriority(30)
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(non_fixed_joint)
                                .AddUnitRule(angular_vel_unit)
                                .AddUnitRule(prismatic_vel_unit)))
            .property("damping", &Joint3D::GetDamping, &Joint3D::SetDamping)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Dynamics")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(non_fixed_joint)))
            .property("armature", &Joint3D::GetArmature, &Joint3D::SetArmature)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Dynamics")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(non_fixed_joint)))
            .property("friction_loss", &Joint3D::GetFrictionLoss, &Joint3D::SetFrictionLoss)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Dynamics")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(non_fixed_joint)))
            .property("limit_stiffness", &Joint3D::GetLimitStiffness, &Joint3D::SetLimitStiffness)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Limits")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(limited_joint)))
            .property("limit_damping", &Joint3D::GetLimitDamping, &Joint3D::SetLimitDamping)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Limits")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(limited_joint)))
            .property("limit_compliance", &Joint3D::GetLimitCompliance, &Joint3D::SetLimitCompliance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Limits")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(limited_joint)))
            .property("limit_damping_ratio", &Joint3D::GetLimitDampingRatio, &Joint3D::SetLimitDampingRatio)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Limits")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(limited_joint)))
            .property("limit_impedance", &Joint3D::GetLimitImpedance, &Joint3D::SetLimitImpedance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Limits")
                                .AddVisibleWhen(limited_joint)
                                .SetFixedContainerSize(5, {"min", "max", "width", "midpoint", "power"})))
            .property("actuator_config", &Joint3D::GetActuatorConfig, &Joint3D::SetActuatorConfig)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Drive")
                                .AddVisibleWhen(non_fixed_joint)))
            .property("drive_mode", &Joint3D::GetDriveMode, &Joint3D::SetDriveMode)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Drive")
                                .AddVisibleWhen(non_fixed_joint)))
            .property("drive_stiffness", &Joint3D::GetDriveStiffness, &Joint3D::SetDriveStiffness)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Drive")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .SetVisibleWhen({non_fixed_joint, active_drive})))
            .property("drive_damping", &Joint3D::GetDriveDamping, &Joint3D::SetDriveDamping)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Drive")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .SetVisibleWhen({non_fixed_joint, active_drive})))
            .property("control_lower_limit", &Joint3D::GetControlLowerLimit, &Joint3D::SetControlLowerLimit)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Drive")
                                .SetVisibleWhen({non_fixed_joint, active_drive})))
            .property("control_upper_limit", &Joint3D::GetControlUpperLimit, &Joint3D::SetControlUpperLimit)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Drive")
                                .SetVisibleWhen({non_fixed_joint, active_drive})))
            .property("force_lower_limit", &Joint3D::GetForceLowerLimit, &Joint3D::SetForceLowerLimit)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Drive")
                                .SetVisibleWhen({non_fixed_joint, active_drive})))
            .property("force_upper_limit", &Joint3D::GetForceUpperLimit, &Joint3D::SetForceUpperLimit)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Drive")
                                .SetVisibleWhen({non_fixed_joint, active_drive})))
            .property("gear", &Joint3D::GetGear, &Joint3D::SetGear)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Drive")
                                .SetVisibleWhen({non_fixed_joint, active_drive})))
            .property("affine_actuator_enabled", &Joint3D::IsAffineActuatorEnabled,
                      &Joint3D::SetAffineActuatorEnabled)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Affine Actuator", false)
                                .AddVisibleWhen(non_fixed_joint)))
            .property("affine_actuator_control_gain", &Joint3D::GetAffineActuatorControlGain,
                      &Joint3D::SetAffineActuatorControlGain)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Affine Actuator", false)
                                .SetVisibleWhen({non_fixed_joint, affine_enabled})))
            .property("affine_actuator_force_offset", &Joint3D::GetAffineActuatorForceOffset,
                      &Joint3D::SetAffineActuatorForceOffset)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Affine Actuator", false)
                                .SetVisibleWhen({non_fixed_joint, affine_enabled})))
            .property("affine_actuator_position_gain", &Joint3D::GetAffineActuatorPositionGain,
                      &Joint3D::SetAffineActuatorPositionGain)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Affine Actuator", false)
                                .SetVisibleWhen({non_fixed_joint, affine_enabled})))
            .property("affine_actuator_velocity_gain", &Joint3D::GetAffineActuatorVelocityGain,
                      &Joint3D::SetAffineActuatorVelocityGain)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Affine Actuator", false)
                                .SetVisibleWhen({non_fixed_joint, affine_enabled})))
            .property("affine_actuator_inherit_range", &Joint3D::GetAffineActuatorInheritRange,
                      &Joint3D::SetAffineActuatorInheritRange)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Affine Actuator", false)
                                .SetVisibleWhen({non_fixed_joint, affine_enabled})))
            .property("mimic_joint", &Joint3D::GetMimicJoint, &Joint3D::SetMimicJoint)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Mimic", false)
                                .AddVisibleWhen(single_dof_joint)))
            .property("mimic_multiplier", &Joint3D::GetMimicMultiplier, &Joint3D::SetMimicMultiplier)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Mimic", false)
                                .AddVisibleWhen(single_dof_joint)))
            .property("mimic_offset", &Joint3D::GetMimicOffset, &Joint3D::SetMimicOffset)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Mimic", false)
                                .AddVisibleWhen(single_dof_joint)))
            .property("mimic_stiffness", &Joint3D::GetMimicStiffness, &Joint3D::SetMimicStiffness)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Mimic", false)
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(single_dof_joint)))
            .property("mimic_damping", &Joint3D::GetMimicDamping, &Joint3D::SetMimicDamping)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Mimic", false)
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(single_dof_joint)))
            .property("mimic_compliance", &Joint3D::GetMimicCompliance, &Joint3D::SetMimicCompliance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Mimic", false)
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(single_dof_joint)))
            .property("mimic_damping_ratio", &Joint3D::GetMimicDampingRatio, &Joint3D::SetMimicDampingRatio)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Mimic", false)
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(single_dof_joint)))
            .property("mimic_impedance", &Joint3D::GetMimicImpedance, &Joint3D::SetMimicImpedance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Mimic", false)
                                .AddVisibleWhen(single_dof_joint)
                                .SetFixedContainerSize(5, {"min", "max", "width", "midpoint", "power"})));

};
