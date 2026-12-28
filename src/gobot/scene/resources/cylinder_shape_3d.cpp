/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-1-13
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/resources/cylinder_shape_3d.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"

#include <cmath>


namespace gobot {

CylinderShape3D::CylinderShape3D() {

}

void CylinderShape3D::SetRadius(RealType radius) {
    if (radius < static_cast<RealType>(0.0)) {
        LOG_ERROR("CylinderShape3D radius cannot be negative.");
        return;
    }
    radius_ = radius;
}

RealType CylinderShape3D::GetRadius() const {
    return radius_;
}

void CylinderShape3D::SetHeight(RealType height) {
    if (height < static_cast<RealType>(0.0)) {
        LOG_ERROR("CylinderShape3D height cannot be negative.");
        return;
    }
    height_ = height;
}

RealType CylinderShape3D::GetHeight() const {
    return height_;
}

bool CylinderShape3D::ValidatePropertyValue(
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

}

GOBOT_REGISTRATION {
    Class_<CylinderShape3D>("CylinderShape3D")(RuntimeOwnedPropertySetters())
            .constructor()(CtorAsRawPtr)
            .property("height", &CylinderShape3D::GetHeight, &CylinderShape3D::SetHeight)
            .property("radius", &CylinderShape3D::GetRadius, &CylinderShape3D::SetRadius);

    gobot::Type::register_wrapper_converter_for_base_classes<Ref<CylinderShape3D>, Ref<Shape3D>>();

};
