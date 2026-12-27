/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/resources/capsule_shape_3d.hpp"

#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"

#include <cmath>

namespace gobot {

CapsuleShape3D::CapsuleShape3D() = default;

void CapsuleShape3D::SetRadius(RealType radius) {
    if (radius < static_cast<RealType>(0.0)) {
        LOG_ERROR("CapsuleShape3D radius cannot be negative.");
        return;
    }
    radius_ = radius;
}

RealType CapsuleShape3D::GetRadius() const {
    return radius_;
}

void CapsuleShape3D::SetHeight(RealType height) {
    if (height < static_cast<RealType>(0.0)) {
        LOG_ERROR("CapsuleShape3D height cannot be negative.");
        return;
    }
    height_ = height;
}

RealType CapsuleShape3D::GetHeight() const {
    return height_;
}

bool CapsuleShape3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }
    if (property_name == "radius" || property_name == "height") {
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
    Class_<gobot::CapsuleShape3D>("CapsuleShape3D")(RuntimeOwnedPropertySetters())
            .constructor()(CtorAsRawPtr)
            .property("height", &gobot::CapsuleShape3D::GetHeight, &gobot::CapsuleShape3D::SetHeight)
            .property("radius", &gobot::CapsuleShape3D::GetRadius, &gobot::CapsuleShape3D::SetRadius);

    gobot::Type::register_wrapper_converter_for_base_classes<gobot::Ref<gobot::CapsuleShape3D>, gobot::Ref<gobot::Shape3D>>();
};
