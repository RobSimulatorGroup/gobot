/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/link_3d.hpp"

#include <cmath>

#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"

namespace gobot {

void Link3D::SetMass(RealType mass) {
    if (mass < 0) {
        LOG_ERROR("Link3D mass cannot be negative.");
        return;
    }
    mass_ = mass;
}

RealType Link3D::GetMass() const {
    return mass_;
}

void Link3D::SetCenterOfMass(const Vector3& center_of_mass) {
    center_of_mass_ = center_of_mass;
}

const Vector3& Link3D::GetCenterOfMass() const {
    return center_of_mass_;
}

void Link3D::SetInertiaOrientation(const Quaternion& inertia_orientation) {
    if (inertia_orientation.norm() <= CMP_EPSILON) {
        inertia_orientation_ = Quaternion::Identity();
        return;
    }
    inertia_orientation_ = inertia_orientation.normalized();
}

const Quaternion& Link3D::GetInertiaOrientation() const {
    return inertia_orientation_;
}

void Link3D::SetInertiaDiagonal(const Vector3& inertia_diagonal) {
    if ((inertia_diagonal.array() < 0).any()) {
        LOG_ERROR("Link3D inertia diagonal cannot be negative.");
        return;
    }
    inertia_diagonal_ = inertia_diagonal;
}

const Vector3& Link3D::GetInertiaDiagonal() const {
    return inertia_diagonal_;
}

void Link3D::SetInertiaOffDiagonal(const Vector3& inertia_off_diagonal) {
    inertia_off_diagonal_ = inertia_off_diagonal;
}

const Vector3& Link3D::GetInertiaOffDiagonal() const {
    return inertia_off_diagonal_;
}

void Link3D::SetHasInertial(bool has_inertial) {
    has_inertial_ = has_inertial;
}

bool Link3D::HasInertial() const {
    return has_inertial_;
}

void Link3D::SetGravityCompensation(RealType gravity_compensation) {
    if (!std::isfinite(gravity_compensation) || gravity_compensation < 0.0) {
        LOG_ERROR("Link3D gravity_compensation must be finite and non-negative.");
        return;
    }
    gravity_compensation_ = gravity_compensation;
}

RealType Link3D::GetGravityCompensation() const {
    return gravity_compensation_;
}

void Link3D::SetInitialLinearVelocity(const Vector3& linear_velocity) {
    if (!linear_velocity.allFinite()) {
        LOG_ERROR("Link3D initial_linear_velocity must be finite.");
        return;
    }
    initial_linear_velocity_ = linear_velocity;
}

const Vector3& Link3D::GetInitialLinearVelocity() const {
    return initial_linear_velocity_;
}

void Link3D::SetInitialAngularVelocity(const Vector3& angular_velocity) {
    if (!angular_velocity.allFinite()) {
        LOG_ERROR("Link3D initial_angular_velocity must be finite.");
        return;
    }
    initial_angular_velocity_ = angular_velocity;
}

const Vector3& Link3D::GetInitialAngularVelocity() const {
    return initial_angular_velocity_;
}

void Link3D::SetRole(LinkRole role) {
    role_ = role;
}

LinkRole Link3D::GetRole() const {
    return role_;
}

bool Link3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }

    if (property_name == "mass") {
        bool ok = false;
        const RealType mass = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(mass) || mass < 0.0) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(mass);
        }
        return true;
    }

    if (property_name == "gravity_compensation") {
        bool ok = false;
        const RealType gravcomp = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(gravcomp) || gravcomp < 0.0) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(gravcomp);
        }
        return true;
    }

    if (property_name == "inertia_diagonal") {
        bool ok = false;
        const Vector3 diag = value.convert<Vector3>(&ok);
        if (!ok || !diag.allFinite() || (diag.array() < 0.0).any()) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(diag);
        }
        return true;
    }

    if (property_name == "inertia_orientation") {
        bool ok = false;
        const Quaternion quat = value.convert<Quaternion>(&ok);
        if (!ok || !quat.coeffs().allFinite()) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            const Quaternion normalized =
                    quat.norm() <= CMP_EPSILON ? Quaternion(Quaternion::Identity())
                                               : Quaternion(quat.normalized());
            *out_accepted_value = Variant(normalized);
        }
        return true;
    }

    if (property_name == "initial_linear_velocity" ||
        property_name == "initial_angular_velocity") {
        bool ok = false;
        const Vector3 velocity = value.convert<Vector3>(&ok);
        if (!ok || !velocity.allFinite()) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(velocity);
        }
        return true;
    }

    return Node3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

PropertySerializationAction Link3D::ResolveSerializedProperty(
        const std::string& property_name,
        Variant* out_value) const {
    if (property_name == "gravity_compensation" &&
        gravity_compensation_ == static_cast<RealType>(0.0)) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "initial_linear_velocity" &&
        initial_linear_velocity_ == Vector3::Zero()) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "initial_angular_velocity" &&
        initial_angular_velocity_ == Vector3::Zero()) {
        return PropertySerializationAction::Skip;
    }
    return Node3D::ResolveSerializedProperty(property_name, out_value);
}

} // namespace gobot

GOBOT_REGISTRATION {

    QuickEnumeration_<LinkRole>("LinkRole");

    Class_<Link3D>("Link3D")
            .constructor()(CtorAsRawPtr)
            .property("has_inertial", &Link3D::HasInertial, &Link3D::SetHasInertial)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Inertial")))
            .property("mass", &Link3D::GetMass, &Link3D::SetMass)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Inertial")
                                .SetUnit("kg")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(PropertyCondition::Equals("has_inertial", true))))
            .property("center_of_mass", &Link3D::GetCenterOfMass, &Link3D::SetCenterOfMass)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Inertial")
                                .SetUnit("m")
                                .AddVisibleWhen(PropertyCondition::Equals("has_inertial", true))))
            .property("inertia_orientation", &Link3D::GetInertiaOrientation, &Link3D::SetInertiaOrientation)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Inertial")
                                .AddVisibleWhen(PropertyCondition::Equals("has_inertial", true))))
            .property("inertia_diagonal", &Link3D::GetInertiaDiagonal, &Link3D::SetInertiaDiagonal)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Inertial")
                                .AddVisibleWhen(PropertyCondition::Equals("has_inertial", true))))
            .property("inertia_off_diagonal", &Link3D::GetInertiaOffDiagonal, &Link3D::SetInertiaOffDiagonal)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Inertial")
                                .AddVisibleWhen(PropertyCondition::Equals("has_inertial", true))))
            .property("gravity_compensation", &Link3D::GetGravityCompensation, &Link3D::SetGravityCompensation)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Inertial")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)))
            .property("initial_linear_velocity",
                      &Link3D::GetInitialLinearVelocity,
                      &Link3D::SetInitialLinearVelocity)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Initial State")
                                .SetUnit("m/s")))
            .property("initial_angular_velocity",
                      &Link3D::GetInitialAngularVelocity,
                      &Link3D::SetInitialAngularVelocity)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Initial State")
                                .SetUnit("rad/s")))
            .property("role", &Link3D::GetRole, &Link3D::SetRole)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Semantics")));

};
