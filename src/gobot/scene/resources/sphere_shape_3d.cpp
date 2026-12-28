/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/resources/sphere_shape_3d.hpp"

#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"

#include <cmath>

namespace gobot {

SphereShape3D::SphereShape3D() = default;

void SphereShape3D::SetRadius(RealType radius) {
    if (radius < static_cast<RealType>(0.0)) {
        LOG_ERROR("SphereShape3D radius cannot be negative.");
        return;
    }
    radius_ = radius;
}

RealType SphereShape3D::GetRadius() const {
    return radius_;
}

bool SphereShape3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }
    if (property_name == "radius") {
        bool ok = false;
        const RealType number = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(number) || number < static_cast<RealType>(0.0)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(number);
        }
        return true;
    }
    return Shape3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

} // namespace gobot

GOBOT_REGISTRATION {
    Class_<SphereShape3D>("SphereShape3D")(RuntimeOwnedPropertySetters())
            .constructor()(CtorAsRawPtr)
            .property("radius", &SphereShape3D::GetRadius, &SphereShape3D::SetRadius);

    gobot::Type::register_wrapper_converter_for_base_classes<Ref<SphereShape3D>, Ref<Shape3D>>();

};
