/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/math/geometry.hpp"
#include "gobot/scene/node_3d.hpp"

namespace gobot {

enum class LinkRole {
    Physical,
    VirtualRoot,
};

class GOBOT_EXPORT Link3D : public Node3D {
    GOBCLASS(Link3D, Node3D)

public:
    Link3D() = default;

    void SetMass(RealType mass);

    RealType GetMass() const;

    void SetCenterOfMass(const Vector3& center_of_mass);

    const Vector3& GetCenterOfMass() const;

    void SetInertiaOrientation(const Quaternion& inertia_orientation);

    const Quaternion& GetInertiaOrientation() const;

    void SetInertiaDiagonal(const Vector3& inertia_diagonal);

    const Vector3& GetInertiaDiagonal() const;

    void SetInertiaOffDiagonal(const Vector3& inertia_off_diagonal);

    const Vector3& GetInertiaOffDiagonal() const;

    void SetHasInertial(bool has_inertial);

    bool HasInertial() const;

    void SetGravityCompensation(RealType gravity_compensation);

    RealType GetGravityCompensation() const;

    void SetInitialLinearVelocity(const Vector3& linear_velocity);

    const Vector3& GetInitialLinearVelocity() const;

    void SetInitialAngularVelocity(const Vector3& angular_velocity);

    const Vector3& GetInitialAngularVelocity() const;

    void SetRole(LinkRole role);

    LinkRole GetRole() const;

    bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

    PropertySerializationAction ResolveSerializedProperty(
            const std::string& property_name,
            Variant* out_value) const override;

private:
    bool has_inertial_{false};
    RealType mass_{0.0};
    Vector3 center_of_mass_{Vector3::Zero()};
    Quaternion inertia_orientation_{Quaternion::Identity()};
    Vector3 inertia_diagonal_{Vector3::Zero()};
    Vector3 inertia_off_diagonal_{Vector3::Zero()};
    RealType gravity_compensation_{0.0};
    Vector3 initial_linear_velocity_{Vector3::Zero()};
    Vector3 initial_angular_velocity_{Vector3::Zero()};
    LinkRole role_{LinkRole::Physical};
};

}
