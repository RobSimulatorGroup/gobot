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

namespace gobot {

void Joint3D::SetJointType(JointType joint_type) {
    joint_type_ = joint_type;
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
    if (axis.isZero(CMP_EPSILON)) {
        LOG_ERROR("Joint3D axis cannot be zero.");
        return;
    }
    axis_ = axis.normalized();
}

const Vector3& Joint3D::GetAxis() const {
    return axis_;
}

void Joint3D::SetLowerLimit(RealType lower_limit) {
    lower_limit_ = lower_limit;
    SetJointPosition(joint_position_);
}

RealType Joint3D::GetLowerLimit() const {
    return lower_limit_;
}

void Joint3D::SetUpperLimit(RealType upper_limit) {
    upper_limit_ = upper_limit;
    SetJointPosition(joint_position_);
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

void Joint3D::ApplyJointMotion() {
    if (!motion_mode_enabled_) {
        return;
    }

    if (!assembly_pose_valid_) {
        CaptureAssemblyPose();
    }

    SetTransform(assembly_transform_);

    const Affine3 reference_motion = GetJointMotionTransform(motion_reference_position_);
    const Affine3 current_motion = GetJointMotionTransform(joint_position_);
    const Affine3 motion_delta = current_motion * reference_motion.inverse();
    for (const auto& [child, child_assembly_transform] : child_assembly_transforms_) {
        if (child) {
            child->SetTransform(motion_delta * child_assembly_transform);
        }
    }
}

void Joint3D::SetJointPosition(RealType joint_position) {
    const RealType clamped_position = ClampJointPosition(joint_position);
    joint_position_ = clamped_position;
    ApplyJointMotion();
}

RealType Joint3D::GetJointPosition() const {
    return joint_position_;
}

void Joint3D::SetInitialPosition(RealType initial_position) {
    initial_position_ = ClampJointPosition(initial_position);
}

RealType Joint3D::GetInitialPosition() const {
    return initial_position_;
}

void Joint3D::ResetJointPosition() {
    joint_position_ = 0.0;
}

bool Joint3D::HasJointPositionLimits() const {
    return (joint_type_ == JointType::Revolute || joint_type_ == JointType::Prismatic) &&
           lower_limit_ < upper_limit_;
}

void Joint3D::CaptureAssemblyPose() {
    assembly_transform_ = GetTransform();
    motion_reference_position_ = joint_position_;
    child_assembly_transforms_.clear();
    child_assembly_transforms_.reserve(GetChildCount());

    for (std::size_t i = 0; i < GetChildCount(); ++i) {
        auto* child_node_3d = Object::PointerCastTo<Node3D>(GetChild(static_cast<int>(i)));
        if (child_node_3d) {
            child_assembly_transforms_.emplace_back(child_node_3d, child_node_3d->GetTransform());
        }
    }

    assembly_pose_valid_ = true;
}

void Joint3D::RestoreAssemblyPose() {
    if (!assembly_pose_valid_) {
        return;
    }

    SetTransform(assembly_transform_);
    for (const auto& [child, child_assembly_transform] : child_assembly_transforms_) {
        if (child) {
            child->SetTransform(child_assembly_transform);
        }
    }
}

bool Joint3D::GetAssemblyChildTransform(const Node3D* child, Affine3* transform) const {
    if (!assembly_pose_valid_ || child == nullptr || transform == nullptr) {
        return false;
    }

    const auto child_transform = std::find_if(
            child_assembly_transforms_.begin(),
            child_assembly_transforms_.end(),
            [child](const auto& entry) { return entry.first == child; });
    if (child_transform == child_assembly_transforms_.end()) {
        return false;
    }

    *transform = child_transform->second;
    return true;
}

void Joint3D::SetMotionModeEnabled(bool enabled) {
    if (motion_mode_enabled_ == enabled) {
        return;
    }

    if (enabled) {
        CaptureAssemblyPose();
        motion_mode_enabled_ = true;
        ApplyJointMotion();
    } else {
        RestoreAssemblyPose();
        motion_mode_enabled_ = false;
    }
}

bool Joint3D::IsMotionModeEnabled() const {
    return motion_mode_enabled_;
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

    if (property_name == "limit_impedance") {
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

    if (property_name == "joint_position" || property_name == "initial_position") {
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

} // namespace gobot

GOBOT_REGISTRATION {

    QuickEnumeration_<JointType>("JointType");
    QuickEnumeration_<JointDriveMode>("JointDriveMode");

    Class_<Joint3D>("Joint3D")
            .constructor()(CtorAsRawPtr)
            .property("joint_type", &Joint3D::GetJointType, &Joint3D::SetJointType)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(10)))
            .property("parent_link", &Joint3D::GetParentLink, &Joint3D::SetParentLink)
            .property("child_link", &Joint3D::GetChildLink, &Joint3D::SetChildLink)
            .property("axis", &Joint3D::GetAxis, &Joint3D::SetAxis)
            .property("joint_position", &Joint3D::GetJointPosition, &Joint3D::SetJointPosition)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(40)))
            .property("initial_position", &Joint3D::GetInitialPosition, &Joint3D::SetInitialPosition)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(40)))
            .property("lower_limit", &Joint3D::GetLowerLimit, &Joint3D::SetLowerLimit)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(30)))
            .property("upper_limit", &Joint3D::GetUpperLimit, &Joint3D::SetUpperLimit)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(30)))
            .property("effort_limit", &Joint3D::GetEffortLimit, &Joint3D::SetEffortLimit)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(30)))
            .property("velocity_limit", &Joint3D::GetVelocityLimit, &Joint3D::SetVelocityLimit)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(30)))
            .property("damping", &Joint3D::GetDamping, &Joint3D::SetDamping)
            .property("armature", &Joint3D::GetArmature, &Joint3D::SetArmature)
            .property("friction_loss", &Joint3D::GetFrictionLoss, &Joint3D::SetFrictionLoss)
            .property("limit_stiffness", &Joint3D::GetLimitStiffness, &Joint3D::SetLimitStiffness)
            .property("limit_damping", &Joint3D::GetLimitDamping, &Joint3D::SetLimitDamping)
            .property("limit_compliance", &Joint3D::GetLimitCompliance, &Joint3D::SetLimitCompliance)
            .property("limit_damping_ratio", &Joint3D::GetLimitDampingRatio, &Joint3D::SetLimitDampingRatio)
            .property("limit_impedance", &Joint3D::GetLimitImpedance, &Joint3D::SetLimitImpedance)
            .property("actuator_config", &Joint3D::GetActuatorConfig, &Joint3D::SetActuatorConfig)
            .property("drive_mode", &Joint3D::GetDriveMode, &Joint3D::SetDriveMode)
            .property("drive_stiffness", &Joint3D::GetDriveStiffness, &Joint3D::SetDriveStiffness)
            .property("drive_damping", &Joint3D::GetDriveDamping, &Joint3D::SetDriveDamping)
            .property("control_lower_limit", &Joint3D::GetControlLowerLimit, &Joint3D::SetControlLowerLimit)
            .property("control_upper_limit", &Joint3D::GetControlUpperLimit, &Joint3D::SetControlUpperLimit)
            .property("force_lower_limit", &Joint3D::GetForceLowerLimit, &Joint3D::SetForceLowerLimit)
            .property("force_upper_limit", &Joint3D::GetForceUpperLimit, &Joint3D::SetForceUpperLimit)
            .property("gear", &Joint3D::GetGear, &Joint3D::SetGear)
            .property("affine_actuator_enabled", &Joint3D::IsAffineActuatorEnabled,
                      &Joint3D::SetAffineActuatorEnabled)
            .property("affine_actuator_control_gain", &Joint3D::GetAffineActuatorControlGain,
                      &Joint3D::SetAffineActuatorControlGain)
            .property("affine_actuator_force_offset", &Joint3D::GetAffineActuatorForceOffset,
                      &Joint3D::SetAffineActuatorForceOffset)
            .property("affine_actuator_position_gain", &Joint3D::GetAffineActuatorPositionGain,
                      &Joint3D::SetAffineActuatorPositionGain)
            .property("affine_actuator_velocity_gain", &Joint3D::GetAffineActuatorVelocityGain,
                      &Joint3D::SetAffineActuatorVelocityGain)
            .property("affine_actuator_inherit_range", &Joint3D::GetAffineActuatorInheritRange,
                      &Joint3D::SetAffineActuatorInheritRange);

};
