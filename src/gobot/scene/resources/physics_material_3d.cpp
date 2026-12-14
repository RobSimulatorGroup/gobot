/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/resources/physics_material_3d.hpp"

#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"
#include "gobot/core/constraint_impedance.hpp"

namespace gobot {

#define GOBOT_PHYSICS_MATERIAL_PROPERTY(Name, member)          \
    void PhysicsMaterial3D::Set##Name(RealType value) {        \
        if (member != value) {                                 \
            member = value;                                   \
            MarkChanged();                                    \
        }                                                      \
    }                                                          \
    RealType PhysicsMaterial3D::Get##Name() const { return member; }

GOBOT_PHYSICS_MATERIAL_PROPERTY(SlidingFriction, sliding_friction_)
GOBOT_PHYSICS_MATERIAL_PROPERTY(TorsionalFriction, torsional_friction_)
GOBOT_PHYSICS_MATERIAL_PROPERTY(RollingFriction, rolling_friction_)
GOBOT_PHYSICS_MATERIAL_PROPERTY(Restitution, restitution_)
GOBOT_PHYSICS_MATERIAL_PROPERTY(ContactCompliance, contact_compliance_)
GOBOT_PHYSICS_MATERIAL_PROPERTY(ContactDamping, contact_damping_)

#undef GOBOT_PHYSICS_MATERIAL_PROPERTY

void PhysicsMaterial3D::SetContactImpedance(const std::vector<RealType>& value) {
    if (!IsValidConstraintImpedance(value)) {
        LOG_ERROR("Invalid contact impedance curve.");
        return;
    }
    if (contact_impedance_ != value) {
        contact_impedance_ = value;
        MarkChanged();
    }
}

const std::vector<RealType>& PhysicsMaterial3D::GetContactImpedance() const {
    return contact_impedance_;
}

void PhysicsMaterial3D::SetContactPriority(int value) {
    if (contact_priority_ != value) {
        contact_priority_ = value;
        MarkChanged();
    }
}

int PhysicsMaterial3D::GetContactPriority() const {
    return contact_priority_;
}

void PhysicsMaterial3D::SetContactFrictionMode(const std::string& value) {
    if (value != "auto" && value != "frictionless" && value != "sliding" &&
        value != "sliding_torsional" && value != "sliding_torsional_rolling") {
        LOG_ERROR("Unsupported contact friction mode '{}'.", value);
        return;
    }
    if (contact_friction_mode_ != value) {
        contact_friction_mode_ = value;
        MarkChanged();
    }
}

const std::string& PhysicsMaterial3D::GetContactFrictionMode() const {
    return contact_friction_mode_;
}

bool PhysicsMaterial3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }
    if (property_name == "contact_impedance") {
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
    if (property_name == "contact_friction_mode") {
        bool ok = false;
        const std::string mode = value.convert<std::string>(&ok);
        if (!ok ||
            (mode != "auto" && mode != "frictionless" && mode != "sliding" &&
             mode != "sliding_torsional" && mode != "sliding_torsional_rolling")) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(mode);
        }
        return true;
    }
    return Resource::ValidatePropertyValue(property_name, value, out_accepted_value);
}

} // namespace gobot

GOBOT_REGISTRATION {
    Class_<gobot::PhysicsMaterial3D>("PhysicsMaterial3D")(RuntimeOwnedPropertySetters())
            .constructor()(CtorAsRawPtr)
            .property("sliding_friction",
                      &gobot::PhysicsMaterial3D::GetSlidingFriction,
                      &gobot::PhysicsMaterial3D::SetSlidingFriction)
            .property("torsional_friction",
                      &gobot::PhysicsMaterial3D::GetTorsionalFriction,
                      &gobot::PhysicsMaterial3D::SetTorsionalFriction)
            .property("rolling_friction",
                      &gobot::PhysicsMaterial3D::GetRollingFriction,
                      &gobot::PhysicsMaterial3D::SetRollingFriction)
            .property("restitution",
                      &gobot::PhysicsMaterial3D::GetRestitution,
                      &gobot::PhysicsMaterial3D::SetRestitution)
            .property("contact_compliance",
                      &gobot::PhysicsMaterial3D::GetContactCompliance,
                      &gobot::PhysicsMaterial3D::SetContactCompliance)
            .property("contact_damping",
                      &gobot::PhysicsMaterial3D::GetContactDamping,
                      &gobot::PhysicsMaterial3D::SetContactDamping)
            .property("contact_impedance",
                      &gobot::PhysicsMaterial3D::GetContactImpedance,
                      &gobot::PhysicsMaterial3D::SetContactImpedance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetFixedContainerSize(5, {"min", "max", "width", "midpoint", "power"})))
            .property("contact_priority",
                      &gobot::PhysicsMaterial3D::GetContactPriority,
                      &gobot::PhysicsMaterial3D::SetContactPriority)
            .property("contact_friction_mode",
                      &gobot::PhysicsMaterial3D::GetContactFrictionMode,
                      &gobot::PhysicsMaterial3D::SetContactFrictionMode);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::PhysicsMaterial3D>, gobot::Ref<gobot::Resource>>();
}
