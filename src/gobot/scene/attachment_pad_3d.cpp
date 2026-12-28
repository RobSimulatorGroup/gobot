/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/attachment_pad_3d.hpp"

#include <cmath>
#include <optional>

#include "gobot/core/constraint_impedance.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"

namespace gobot {

void AttachmentPad3D::SetEnabled(bool enabled) {
    enabled_ = enabled;
}

bool AttachmentPad3D::IsEnabled() const {
    return enabled_;
}

void AttachmentPad3D::SetMechanism(AttachmentPadMechanism mechanism) {
    mechanism_ = mechanism;
}

AttachmentPadMechanism AttachmentPad3D::GetMechanism() const {
    return mechanism_;
}

void AttachmentPad3D::SetConstraintType(AttachmentPadConstraintType constraint_type) {
    constraint_type_ = constraint_type;
}

AttachmentPadConstraintType AttachmentPad3D::GetConstraintType() const {
    return constraint_type_;
}

void AttachmentPad3D::SetPadNormal(const Vector3& pad_normal) {
    if (!pad_normal.allFinite() || pad_normal.squaredNorm() <= CMP_EPSILON2) {
        LOG_ERROR("AttachmentPad3D pad_normal must be finite and non-zero.");
        return;
    }
    pad_normal_ = pad_normal.normalized();
}

const Vector3& AttachmentPad3D::GetPadNormal() const {
    return pad_normal_;
}

void AttachmentPad3D::SetPadRadius(RealType pad_radius) {
    if (!std::isfinite(pad_radius) || pad_radius <= 0.0) {
        LOG_ERROR("AttachmentPad3D pad_radius must be finite and positive.");
        return;
    }
    pad_radius_ = pad_radius;
}

RealType AttachmentPad3D::GetPadRadius() const {
    return pad_radius_;
}

void AttachmentPad3D::SetContactPointOffsets(const std::vector<Vector3>& offsets) {
    if (offsets.empty()) {
        LOG_ERROR("AttachmentPad3D contact_point_offsets cannot be empty.");
        return;
    }
    for (const Vector3& offset : offsets) {
        if (!offset.allFinite()) {
            LOG_ERROR("AttachmentPad3D contact_point_offsets must contain only finite vectors.");
            return;
        }
    }
    contact_point_offsets_ = offsets;
}

const std::vector<Vector3>& AttachmentPad3D::GetContactPointOffsets() const {
    return contact_point_offsets_;
}

void AttachmentPad3D::SetEngagementDistance(RealType distance) {
    if (!std::isfinite(distance) || distance <= 0.0) {
        LOG_ERROR("AttachmentPad3D engagement_distance must be finite and positive.");
        return;
    }
    engagement_distance_ = distance;
}

RealType AttachmentPad3D::GetEngagementDistance() const {
    return engagement_distance_;
}

void AttachmentPad3D::SetMaxAlignmentAngleDeg(RealType angle_deg) {
    if (!std::isfinite(angle_deg) || angle_deg <= 0.0 || angle_deg > 90.0) {
        LOG_ERROR("AttachmentPad3D max_alignment_angle_deg must be in (0, 90].");
        return;
    }
    max_alignment_angle_deg_ = angle_deg;
}

RealType AttachmentPad3D::GetMaxAlignmentAngleDeg() const {
    return max_alignment_angle_deg_;
}

void AttachmentPad3D::SetMinEngagedPoints(std::uint32_t min_points) {
    if (min_points == 0) {
        LOG_ERROR("AttachmentPad3D min_engaged_points must be at least 1.");
        return;
    }
    min_engaged_points_ = min_points;
}

std::uint32_t AttachmentPad3D::GetMinEngagedPoints() const {
    return min_engaged_points_;
}

void AttachmentPad3D::SetMaxNormalTensionN(RealType max_tension_n) {
    if (!std::isfinite(max_tension_n) || max_tension_n <= 0.0) {
        LOG_ERROR("AttachmentPad3D max_normal_tension_n must be finite and positive.");
        return;
    }
    max_normal_tension_n_ = max_tension_n;
}

RealType AttachmentPad3D::GetMaxNormalTensionN() const {
    return max_normal_tension_n_;
}

void AttachmentPad3D::SetMaxTangentialShearN(RealType max_shear_n) {
    if (!std::isfinite(max_shear_n) || max_shear_n <= 0.0) {
        LOG_ERROR("AttachmentPad3D max_tangential_shear_n must be finite and positive.");
        return;
    }
    max_tangential_shear_n_ = max_shear_n;
}

RealType AttachmentPad3D::GetMaxTangentialShearN() const {
    return max_tangential_shear_n_;
}

void AttachmentPad3D::SetMaxTotalForceN(RealType max_total_force_n) {
    if (!std::isfinite(max_total_force_n) || max_total_force_n < 0.0) {
        LOG_ERROR("AttachmentPad3D max_total_force_n must be finite and non-negative (0 disables).");
        return;
    }
    max_total_force_n_ = max_total_force_n;
}

RealType AttachmentPad3D::GetMaxTotalForceN() const {
    return max_total_force_n_;
}

void AttachmentPad3D::SetMaxPeelMomentNm(RealType max_peel_nm) {
    if (!std::isfinite(max_peel_nm) || max_peel_nm <= 0.0) {
        LOG_ERROR("AttachmentPad3D max_peel_moment_nm must be finite and positive.");
        return;
    }
    max_peel_moment_nm_ = max_peel_nm;
}

RealType AttachmentPad3D::GetMaxPeelMomentNm() const {
    return max_peel_moment_nm_;
}

void AttachmentPad3D::SetMaxTwistMomentNm(RealType max_twist_nm) {
    if (!std::isfinite(max_twist_nm) || max_twist_nm <= 0.0) {
        LOG_ERROR("AttachmentPad3D max_twist_moment_nm must be finite and positive.");
        return;
    }
    max_twist_moment_nm_ = max_twist_nm;
}

RealType AttachmentPad3D::GetMaxTwistMomentNm() const {
    return max_twist_moment_nm_;
}

void AttachmentPad3D::SetMaxTotalTorqueNm(RealType max_total_torque_nm) {
    if (!std::isfinite(max_total_torque_nm) || max_total_torque_nm < 0.0) {
        LOG_ERROR("AttachmentPad3D max_total_torque_nm must be finite and non-negative (0 disables).");
        return;
    }
    max_total_torque_nm_ = max_total_torque_nm;
}

RealType AttachmentPad3D::GetMaxTotalTorqueNm() const {
    return max_total_torque_nm_;
}

void AttachmentPad3D::SetOverloadBreakTimeS(RealType break_time_s) {
    if (!std::isfinite(break_time_s) || break_time_s < 0.0) {
        LOG_ERROR("AttachmentPad3D overload_break_time_s must be finite and non-negative.");
        return;
    }
    overload_break_time_s_ = break_time_s;
}

RealType AttachmentPad3D::GetOverloadBreakTimeS() const {
    return overload_break_time_s_;
}

void AttachmentPad3D::SetConstraintTimeConstant(RealType time_constant) {
    if (!std::isfinite(time_constant) || time_constant <= 0.0) {
        LOG_ERROR("AttachmentPad3D constraint_time_constant must be finite and positive.");
        return;
    }
    constraint_time_constant_ = time_constant;
}

RealType AttachmentPad3D::GetConstraintTimeConstant() const {
    return constraint_time_constant_;
}

void AttachmentPad3D::SetConstraintDampingRatio(RealType damping_ratio) {
    if (!std::isfinite(damping_ratio) || damping_ratio <= 0.0) {
        LOG_ERROR("AttachmentPad3D constraint_damping_ratio must be finite and positive.");
        return;
    }
    constraint_damping_ratio_ = damping_ratio;
}

RealType AttachmentPad3D::GetConstraintDampingRatio() const {
    return constraint_damping_ratio_;
}

void AttachmentPad3D::SetConstraintImpedance(const std::vector<RealType>& impedance) {
    if (!IsValidConstraintImpedance(impedance)) {
        LOG_ERROR("AttachmentPad3D constraint_impedance must be a valid 5-element MuJoCo solimp curve.");
        return;
    }
    constraint_impedance_ = impedance;
}

const std::vector<RealType>& AttachmentPad3D::GetConstraintImpedance() const {
    return constraint_impedance_;
}

void AttachmentPad3D::SetConstraintTorqueScale(RealType torque_scale) {
    if (!std::isfinite(torque_scale) || torque_scale <= 0.0) {
        LOG_ERROR("AttachmentPad3D constraint_torque_scale must be finite and positive.");
        return;
    }
    constraint_torque_scale_ = torque_scale;
}

RealType AttachmentPad3D::GetConstraintTorqueScale() const {
    return constraint_torque_scale_;
}

void AttachmentPad3D::SetVisualizeDebug(bool visualize_debug) {
    visualize_debug_ = visualize_debug;
}

bool AttachmentPad3D::ShouldVisualizeDebug() const {
    return visualize_debug_;
}

bool AttachmentPad3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }

    if (property_name == "pad_normal") {
        bool ok = false;
        const Vector3 normal = value.convert<Vector3>(&ok);
        if (!ok || !normal.allFinite() || normal.squaredNorm() <= CMP_EPSILON2) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(Vector3(normal.normalized()));
        }
        return true;
    }

    if (property_name == "pad_radius" ||
        property_name == "engagement_distance" ||
        property_name == "max_normal_tension_n" ||
        property_name == "max_tangential_shear_n" ||
        property_name == "max_peel_moment_nm" ||
        property_name == "max_twist_moment_nm" ||
        property_name == "constraint_time_constant" ||
        property_name == "constraint_damping_ratio" ||
        property_name == "constraint_torque_scale") {
        bool ok = false;
        const RealType number = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(number) || number <= 0.0) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(number);
        }
        return true;
    }

    if (property_name == "overload_break_time_s" ||
        property_name == "max_total_force_n" ||
        property_name == "max_total_torque_nm") {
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

    if (property_name == "max_alignment_angle_deg") {
        bool ok = false;
        const RealType angle = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(angle) || angle <= 0.0 || angle > 90.0) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(angle);
        }
        return true;
    }

    if (property_name == "min_engaged_points") {
        bool ok = false;
        const auto count = value.convert<std::uint32_t>(&ok);
        if (!ok || count == 0) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(count);
        }
        return true;
    }

    if (property_name == "contact_point_offsets") {
        bool ok = false;
        const auto offsets = value.convert<std::vector<Vector3>>(&ok);
        if (!ok || offsets.empty()) {
            return false;
        }
        for (const Vector3& offset : offsets) {
            if (!offset.allFinite()) {
                return false;
            }
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(offsets);
        }
        return true;
    }

    if (property_name == "constraint_impedance") {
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

    return Node3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

} // namespace gobot

GOBOT_REGISTRATION {

    gobot::QuickEnumeration_<gobot::AttachmentPadMechanism>("AttachmentPadMechanism");
    gobot::QuickEnumeration_<gobot::AttachmentPadConstraintType>("AttachmentPadConstraintType");

    Class_<gobot::AttachmentPad3D>("AttachmentPad3D")
            .constructor()(CtorAsRawPtr)
            .property("enabled",
                      &gobot::AttachmentPad3D::IsEnabled,
                      &gobot::AttachmentPad3D::SetEnabled)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Attachment")))
            .property("mechanism",
                      &gobot::AttachmentPad3D::GetMechanism,
                      &gobot::AttachmentPad3D::SetMechanism)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Attachment")))
            .property("constraint_type",
                      &gobot::AttachmentPad3D::GetConstraintType,
                      &gobot::AttachmentPad3D::SetConstraintType)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Attachment")))
            .property("pad_normal",
                      &gobot::AttachmentPad3D::GetPadNormal,
                      &gobot::AttachmentPad3D::SetPadNormal)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Geometry")))
            .property("pad_radius",
                      &gobot::AttachmentPad3D::GetPadRadius,
                      &gobot::AttachmentPad3D::SetPadRadius)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Geometry")
                                .SetUnit("m")
                                .SetRange(1.0e-4, std::nullopt, 0.001, false, true)))
            .property("contact_point_offsets",
                      &gobot::AttachmentPad3D::GetContactPointOffsets,
                      &gobot::AttachmentPad3D::SetContactPointOffsets)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Geometry").SetUnit("m")))
            .property("engagement_distance",
                      &gobot::AttachmentPad3D::GetEngagementDistance,
                      &gobot::AttachmentPad3D::SetEngagementDistance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Geometry")
                                .SetUnit("m")
                                .SetRange(1.0e-4, std::nullopt, 0.001, false, true)))
            .property("max_alignment_angle_deg",
                      &gobot::AttachmentPad3D::GetMaxAlignmentAngleDeg,
                      &gobot::AttachmentPad3D::SetMaxAlignmentAngleDeg)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Geometry")
                                .SetUnit("deg")
                                .SetRange(0.1, 90.0, 0.5, true, true)))
            .property("min_engaged_points",
                      &gobot::AttachmentPad3D::GetMinEngagedPoints,
                      &gobot::AttachmentPad3D::SetMinEngagedPoints)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Geometry")
                                .SetRange(1.0, std::nullopt, 1.0, false, true)))
            .property("max_normal_tension_n",
                      &gobot::AttachmentPad3D::GetMaxNormalTensionN,
                      &gobot::AttachmentPad3D::SetMaxNormalTensionN)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Holding Limits")
                                .SetUnit("N")
                                .SetRange(1.0e-3, std::nullopt, 0.5, false, true)))
            .property("max_tangential_shear_n",
                      &gobot::AttachmentPad3D::GetMaxTangentialShearN,
                      &gobot::AttachmentPad3D::SetMaxTangentialShearN)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Holding Limits")
                                .SetUnit("N")
                                .SetRange(1.0e-3, std::nullopt, 0.5, false, true)))
            .property("max_total_force_n",
                      &gobot::AttachmentPad3D::GetMaxTotalForceN,
                      &gobot::AttachmentPad3D::SetMaxTotalForceN)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Holding Limits")
                                .SetUnit("N")
                                .SetRange(0.0, std::nullopt, 0.5, false, true)))
            .property("max_peel_moment_nm",
                      &gobot::AttachmentPad3D::GetMaxPeelMomentNm,
                      &gobot::AttachmentPad3D::SetMaxPeelMomentNm)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Holding Limits")
                                .SetUnit("N*m")
                                .SetRange(1.0e-3, std::nullopt, 0.1, false, true)))
            .property("max_twist_moment_nm",
                      &gobot::AttachmentPad3D::GetMaxTwistMomentNm,
                      &gobot::AttachmentPad3D::SetMaxTwistMomentNm)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Holding Limits")
                                .SetUnit("N*m")
                                .SetRange(1.0e-3, std::nullopt, 0.1, false, true)))
            .property("max_total_torque_nm",
                      &gobot::AttachmentPad3D::GetMaxTotalTorqueNm,
                      &gobot::AttachmentPad3D::SetMaxTotalTorqueNm)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Holding Limits")
                                .SetUnit("N*m")
                                .SetRange(0.0, std::nullopt, 0.1, false, true)))
            .property("overload_break_time_s",
                      &gobot::AttachmentPad3D::GetOverloadBreakTimeS,
                      &gobot::AttachmentPad3D::SetOverloadBreakTimeS)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Holding Limits")
                                .SetUnit("s")
                                .SetRange(0.0, std::nullopt, 0.005, false, true)))
            .property("constraint_time_constant",
                      &gobot::AttachmentPad3D::GetConstraintTimeConstant,
                      &gobot::AttachmentPad3D::SetConstraintTimeConstant)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Compliance", false)
                                .SetUnit("s")
                                .SetRange(1.0e-4, std::nullopt, 0.001, false, true)))
            .property("constraint_damping_ratio",
                      &gobot::AttachmentPad3D::GetConstraintDampingRatio,
                      &gobot::AttachmentPad3D::SetConstraintDampingRatio)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Compliance", false)
                                .SetRange(1.0e-4, std::nullopt, 0.05, false, true)))
            .property("constraint_impedance",
                      &gobot::AttachmentPad3D::GetConstraintImpedance,
                      &gobot::AttachmentPad3D::SetConstraintImpedance)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Compliance", false)))
            .property("constraint_torque_scale",
                      &gobot::AttachmentPad3D::GetConstraintTorqueScale,
                      &gobot::AttachmentPad3D::SetConstraintTorqueScale)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Compliance", false)
                                .SetRange(1.0e-4, std::nullopt, 0.05, false, true)
                                .AddVisibleWhen(PropertyCondition::Equals(
                                        "constraint_type", AttachmentPadConstraintType::Weld))))
            .property("visualize_debug",
                      &gobot::AttachmentPad3D::ShouldVisualizeDebug,
                      &gobot::AttachmentPad3D::SetVisualizeDebug)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Debug", false)));

};
