/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

#include "gobot/core/robotics_types.hpp"
#include "gobot/scene/node_3d.hpp"

namespace gobot {

// Declarative rigid-body attachment pad mounted under a physical Link3D.
// Describes installation pose (Node3D transform), pad face normal, contact zone /
// multi-element offsets, physical holding limits, and dynamic constraint compliance.
// Runtime engagement, wrench decomposition, and overload evaluation live in the physics layer;
// high-level grasp intent and safety arbitration remain outside this node.
class GOBOT_EXPORT AttachmentPad3D : public Node3D {
    GOBCLASS(AttachmentPad3D, Node3D)

public:
    AttachmentPad3D() = default;

    void SetEnabled(bool enabled);
    [[nodiscard]] bool IsEnabled() const;

    void SetMechanism(AttachmentPadMechanism mechanism);
    [[nodiscard]] AttachmentPadMechanism GetMechanism() const;

    void SetConstraintType(AttachmentPadConstraintType constraint_type);
    [[nodiscard]] AttachmentPadConstraintType GetConstraintType() const;

    void SetPadNormal(const Vector3& pad_normal);
    [[nodiscard]] const Vector3& GetPadNormal() const;

    void SetPadRadius(RealType pad_radius);
    [[nodiscard]] RealType GetPadRadius() const;

    void SetContactPointOffsets(const std::vector<Vector3>& offsets);
    [[nodiscard]] const std::vector<Vector3>& GetContactPointOffsets() const;

    void SetEngagementDistance(RealType distance);
    [[nodiscard]] RealType GetEngagementDistance() const;

    void SetMaxAlignmentAngleDeg(RealType angle_deg);
    [[nodiscard]] RealType GetMaxAlignmentAngleDeg() const;

    void SetMinEngagedPoints(std::uint32_t min_points);
    [[nodiscard]] std::uint32_t GetMinEngagedPoints() const;

    void SetMaxNormalTensionN(RealType max_tension_n);
    [[nodiscard]] RealType GetMaxNormalTensionN() const;

    void SetMaxTangentialShearN(RealType max_shear_n);
    [[nodiscard]] RealType GetMaxTangentialShearN() const;

    // Optional combined total force magnitude limit ||F|| (N), including compressive normal force.
    // 0.0 disables the total-force limit while keeping per-component limits active.
    void SetMaxTotalForceN(RealType max_total_force_n);
    [[nodiscard]] RealType GetMaxTotalForceN() const;

    void SetMaxPeelMomentNm(RealType max_peel_nm);
    [[nodiscard]] RealType GetMaxPeelMomentNm() const;

    void SetMaxTwistMomentNm(RealType max_twist_nm);
    [[nodiscard]] RealType GetMaxTwistMomentNm() const;

    // Optional combined total torque magnitude limit ||tau|| (N*m) about the pad reference point.
    // 0.0 disables the total-torque limit while keeping per-component limits active.
    void SetMaxTotalTorqueNm(RealType max_total_torque_nm);
    [[nodiscard]] RealType GetMaxTotalTorqueNm() const;

    void SetOverloadBreakTimeS(RealType break_time_s);
    [[nodiscard]] RealType GetOverloadBreakTimeS() const;

    void SetConstraintTimeConstant(RealType time_constant);
    [[nodiscard]] RealType GetConstraintTimeConstant() const;

    void SetConstraintDampingRatio(RealType damping_ratio);
    [[nodiscard]] RealType GetConstraintDampingRatio() const;

    void SetConstraintImpedance(const std::vector<RealType>& impedance);
    [[nodiscard]] const std::vector<RealType>& GetConstraintImpedance() const;

    void SetConstraintTorqueScale(RealType torque_scale);
    [[nodiscard]] RealType GetConstraintTorqueScale() const;

    void SetVisualizeDebug(bool visualize_debug);
    [[nodiscard]] bool ShouldVisualizeDebug() const;

    bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

private:
    bool enabled_{true};
    AttachmentPadMechanism mechanism_{AttachmentPadMechanism::Vacuum};
    AttachmentPadConstraintType constraint_type_{AttachmentPadConstraintType::Weld};
    Vector3 pad_normal_{0.0, 0.0, 1.0};
    RealType pad_radius_{0.025};
    std::vector<Vector3> contact_point_offsets_{Vector3::Zero()};
    RealType engagement_distance_{0.015};
    RealType max_alignment_angle_deg_{25.0};
    std::uint32_t min_engaged_points_{1};
    RealType max_normal_tension_n_{80.0};
    RealType max_tangential_shear_n_{40.0};
    RealType max_total_force_n_{0.0};
    RealType max_peel_moment_nm_{4.0};
    RealType max_twist_moment_nm_{4.0};
    RealType max_total_torque_nm_{0.0};
    RealType overload_break_time_s_{0.05};
    RealType constraint_time_constant_{0.008};
    RealType constraint_damping_ratio_{1.0};
    std::vector<RealType> constraint_impedance_{0.9, 0.95, 0.001, 0.5, 2.0};
    RealType constraint_torque_scale_{1.0};
    bool visualize_debug_{true};
};

} // namespace gobot
