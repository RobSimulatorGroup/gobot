/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <utility>
#include <vector>

#include "gobot/core/math/geometry.hpp"
#include "gobot/core/robotics_types.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/joint_actuator_config.hpp"

namespace gobot {

class Robot3D;

class GOBOT_EXPORT Joint3D : public Node3D {
    GOBCLASS(Joint3D, Node3D)

public:
    Joint3D() = default;

    void SetJointType(JointType joint_type);

    JointType GetJointType() const;

    void SetParentLink(std::string parent_link);

    const std::string& GetParentLink() const;

    void SetChildLink(std::string child_link);

    const std::string& GetChildLink() const;

    void SetAxis(const Vector3& axis);

    const Vector3& GetAxis() const;

    void SetLowerLimit(RealType lower_limit);

    RealType GetLowerLimit() const;

    void SetUpperLimit(RealType upper_limit);

    RealType GetUpperLimit() const;

    void SetEffortLimit(RealType effort_limit);

    RealType GetEffortLimit() const;

    void SetVelocityLimit(RealType velocity_limit);

    RealType GetVelocityLimit() const;

    void SetDamping(RealType damping);

    RealType GetDamping() const;

    void SetArmature(RealType armature);

    RealType GetArmature() const;

    void SetFrictionLoss(RealType friction_loss);

    RealType GetFrictionLoss() const;

    // Nonzero stiffness/damping selects a direct spring response at the limit.
    // Otherwise compliance is the squared relaxation time (0 uses backend default).
    void SetLimitStiffness(RealType value);
    RealType GetLimitStiffness() const;
    void SetLimitDamping(RealType value);
    RealType GetLimitDamping() const;
    void SetLimitCompliance(RealType value);
    RealType GetLimitCompliance() const;
    void SetLimitDampingRatio(RealType value);
    RealType GetLimitDampingRatio() const;
    void SetLimitImpedance(const std::vector<RealType>& value);
    const std::vector<RealType>& GetLimitImpedance() const;

    void SetActuatorConfig(const Ref<JointActuatorConfig>& config);

    const Ref<JointActuatorConfig>& GetActuatorConfig() const;

    void SetJointPosition(RealType joint_position);

    RealType GetJointPosition() const;

    // Generalized coordinate value at which the authored child link transform
    // represents zero joint displacement (MuJoCo joint ref / qpos0).
    void SetJointReferencePosition(RealType reference_position);

    RealType GetJointReferencePosition() const;

    void SetMotionReferencePosition(RealType reference_position);

    RealType GetMotionReferencePosition() const;

    bool HasAuthoredMotionReference() const;

    bool HasCapturedAssemblyPose() const;

    void RestoreMotionReferenceState(
            RealType reference_position,
            bool has_authored,
            bool assembly_pose_valid);

    void SetInitialPosition(RealType initial_position);

    RealType GetInitialPosition() const;

    bool HasAuthoredInitialPosition() const;

    void SetInitialVelocity(RealType initial_velocity);

    RealType GetInitialVelocity() const;

    void ResetJointPosition();

    bool HasJointPositionLimits() const;

    void CaptureAssemblyPose();

    void RestoreAssemblyPose();

    bool GetAssemblyChildTransform(const Node3D* child, Affine3* transform) const;

    void SetMotionModeEnabled(bool enabled);

    bool IsMotionModeEnabled() const;

    bool IsMotionEditLocked() const;

    void SetDriveMode(JointDriveMode drive_mode);

    JointDriveMode GetDriveMode() const;

    void SetDriveStiffness(RealType stiffness);

    RealType GetDriveStiffness() const;

    void SetDriveDamping(RealType damping);

    RealType GetDriveDamping() const;

    void SetControlLowerLimit(RealType lower_limit);

    RealType GetControlLowerLimit() const;

    void SetControlUpperLimit(RealType upper_limit);

    RealType GetControlUpperLimit() const;

    void SetForceLowerLimit(RealType lower_limit);

    RealType GetForceLowerLimit() const;

    void SetForceUpperLimit(RealType upper_limit);

    RealType GetForceUpperLimit() const;

    void SetGear(const std::vector<RealType>& gear);

    const std::vector<RealType>& GetGear() const;

    void SetAffineActuatorEnabled(bool enabled);

    bool IsAffineActuatorEnabled() const;

    void SetAffineActuatorControlGain(RealType gain);

    RealType GetAffineActuatorControlGain() const;

    void SetAffineActuatorForceOffset(RealType offset);

    RealType GetAffineActuatorForceOffset() const;

    void SetAffineActuatorPositionGain(RealType gain);

    RealType GetAffineActuatorPositionGain() const;

    void SetAffineActuatorVelocityGain(RealType gain);

    RealType GetAffineActuatorVelocityGain() const;

    void SetAffineActuatorInheritRange(RealType inherit_range);

    RealType GetAffineActuatorInheritRange() const;

    void SetMimicJoint(std::string mimic_joint);

    const std::string& GetMimicJoint() const;

    void SetMimicMultiplier(RealType multiplier);

    RealType GetMimicMultiplier() const;

    void SetMimicOffset(RealType offset);

    RealType GetMimicOffset() const;

    // Nonzero stiffness/damping selects a direct spring response on the mimic equality.
    // Otherwise compliance is the squared relaxation time (0 uses backend default 0.02 s).
    void SetMimicStiffness(RealType value);
    RealType GetMimicStiffness() const;
    void SetMimicDamping(RealType value);
    RealType GetMimicDamping() const;
    void SetMimicCompliance(RealType value);
    RealType GetMimicCompliance() const;
    void SetMimicDampingRatio(RealType value);
    RealType GetMimicDampingRatio() const;
    void SetMimicImpedance(const std::vector<RealType>& value);
    const std::vector<RealType>& GetMimicImpedance() const;

    bool HasDrive() const;

    PropertySerializationAction ResolveSerializedProperty(
            const std::string& property_name,
            Variant* out_value) const override;

    PropertySerializationAction ResolveChildSerializedProperty(
            const Node* child,
            const std::string& property_name,
            Variant* out_value) const override;

    bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

    bool CanEditProperty(
            const std::string& property_name,
            std::string* out_reason = nullptr) const override;

    bool CanEditChildProperty(
            const Node* child,
            const std::string& property_name,
            std::string* out_reason = nullptr) const override;

    bool CanEditChildren(
            const Node* child = nullptr,
            std::string* out_reason = nullptr) const override;

    [[nodiscard]] std::unique_ptr<NodePropertyUndoState> CapturePropertyUndoState(
            const std::string& property_name) const override;

    void RestorePropertyUndoState(
            const std::string& property_name,
            const NodePropertyUndoState& state) override;

    void OnBeforeBulkPropertyRestore() override;

    void OnPropertyRestoredAsUnauthoredDefault(const std::string& property_name) override;

    void OnSceneInstantiated() override;

protected:
    void NotificationCallBack(NotificationType notification);

    void AddChildNotify(Node* child) override;

    void RemoveChildNotify(Node* child) override;

private:
    friend class Robot3D;

    struct ChildAssemblyTransform {
        ObjectID child_id;
        Affine3 transform{Affine3::Identity()};
    };

    RealType ClampJointPosition(RealType joint_position) const;

    Affine3 GetJointMotionTransform(RealType joint_position) const;

    Affine3 GetCurrentMotionDelta() const;

    bool HasMotionOffset() const;

    void ApplyJointMotion();

    void SyncMotionModeFromAncestorRobot();

    JointType joint_type_{JointType::Fixed};
    std::string parent_link_;
    std::string child_link_;
    Vector3 axis_{Vector3::UnitX()};
    RealType lower_limit_{0.0};
    RealType upper_limit_{0.0};
    RealType effort_limit_{0.0};
    RealType velocity_limit_{0.0};
    RealType damping_{0.0};
    RealType armature_{0.0};
    RealType friction_loss_{0.0};
    RealType limit_stiffness_{0.0};
    RealType limit_damping_{0.0};
    RealType limit_compliance_{0.0};
    RealType limit_damping_ratio_{1.0};
    std::vector<RealType> limit_impedance_{0.9, 0.95, 0.001, 0.5, 2.0};
    Ref<JointActuatorConfig> actuator_config_{nullptr};
    RealType joint_position_{0.0};
    RealType joint_reference_position_{0.0};
    RealType initial_position_{0.0};
    bool has_authored_initial_position_{false};
    RealType initial_velocity_{0.0};
    RealType motion_reference_position_{0.0};
    bool has_authored_motion_reference_{false};
    // A Joint3D only captures and writes its direct children's local transforms (never its own),
    // so adjacent Joint3D chains (e.g. multi-joint MJCF bodies) never overwrite each other.
    std::vector<ChildAssemblyTransform> child_assembly_transforms_;
    bool assembly_pose_valid_{false};
    bool motion_mode_enabled_{false};
    JointDriveMode drive_mode_{JointDriveMode::Passive};
    RealType drive_stiffness_{0.0};
    RealType drive_damping_{0.0};
    RealType control_lower_limit_{0.0};
    RealType control_upper_limit_{0.0};
    RealType force_lower_limit_{0.0};
    RealType force_upper_limit_{0.0};
    std::vector<RealType> gear_{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool affine_actuator_enabled_{false};
    RealType affine_actuator_control_gain_{0.0};
    RealType affine_actuator_force_offset_{0.0};
    RealType affine_actuator_position_gain_{0.0};
    RealType affine_actuator_velocity_gain_{0.0};
    RealType affine_actuator_inherit_range_{0.0};
    std::string mimic_joint_;
    RealType mimic_multiplier_{1.0};
    RealType mimic_offset_{0.0};
    RealType mimic_stiffness_{0.0};
    RealType mimic_damping_{0.0};
    RealType mimic_compliance_{0.0};
    RealType mimic_damping_ratio_{1.0};
    std::vector<RealType> mimic_impedance_{0.9, 0.95, 0.001, 0.5, 2.0};
};

}
