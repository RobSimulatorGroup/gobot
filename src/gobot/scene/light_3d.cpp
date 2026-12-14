/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/light_3d.hpp"

#include "gobot/core/registration.hpp"

#include <algorithm>
#include <cmath>

namespace gobot {

void Light3D::SetEnabled(bool enabled) { enabled_ = enabled; }
bool Light3D::IsEnabled() const { return enabled_; }

void Light3D::SetColor(const Color& color) { color_ = color; }
Color Light3D::GetColor() const { return color_; }

void Light3D::SetIntensity(RealType intensity) { intensity_ = std::max<RealType>(0.0, intensity); }
RealType Light3D::GetIntensity() const { return intensity_; }

void Light3D::SetShadowEnabled(bool enabled) { shadow_enabled_ = enabled; }
bool Light3D::IsShadowEnabled() const { return shadow_enabled_; }

void Light3D::SetShadowBias(RealType bias) { shadow_bias_ = std::max<RealType>(0.0, bias); }
RealType Light3D::GetShadowBias() const { return shadow_bias_; }

void Light3D::SetShadowNormalBias(RealType bias) {
    shadow_normal_bias_ = std::max<RealType>(0.0, bias);
}
RealType Light3D::GetShadowNormalBias() const { return shadow_normal_bias_; }

bool Light3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }

    if (property_name == "intensity" ||
        property_name == "shadow_bias" ||
        property_name == "shadow_normal_bias") {
        bool ok = false;
        const RealType number = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(number)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(std::max<RealType>(0.0, number));
        }
        return true;
    }

    return Node3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

void PointLight3D::SetRange(RealType range) { range_ = std::max<RealType>(0.001, range); }
RealType PointLight3D::GetRange() const { return range_; }

bool PointLight3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }

    if (property_name == "range") {
        bool ok = false;
        const RealType range = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(range)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(std::max<RealType>(0.001, range));
        }
        return true;
    }

    return Light3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

void SpotLight3D::SetInnerAngle(RealType degrees) {
    inner_angle_ = std::clamp(degrees, static_cast<RealType>(0.0), outer_angle_);
}
RealType SpotLight3D::GetInnerAngle() const { return inner_angle_; }

void SpotLight3D::SetOuterAngle(RealType degrees) {
    outer_angle_ = std::clamp(degrees, static_cast<RealType>(0.1), static_cast<RealType>(89.9));
    inner_angle_ = std::min(inner_angle_, outer_angle_);
}
RealType SpotLight3D::GetOuterAngle() const { return outer_angle_; }

bool SpotLight3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }

    if (property_name == "inner_angle") {
        bool ok = false;
        const RealType degrees = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(degrees)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(std::clamp(degrees, static_cast<RealType>(0.0), outer_angle_));
        }
        return true;
    }

    if (property_name == "outer_angle") {
        bool ok = false;
        const RealType degrees = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(degrees)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(
                    std::clamp(degrees, static_cast<RealType>(0.1), static_cast<RealType>(89.9)));
        }
        return true;
    }

    return PointLight3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

} // namespace gobot

GOBOT_REGISTRATION {
    Class_<gobot::Light3D>("Light3D")
            .constructor()(CtorAsRawPtr)
            .property("enabled", &gobot::Light3D::IsEnabled, &gobot::Light3D::SetEnabled)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Light")))
            .property("color", &gobot::Light3D::GetColor, &gobot::Light3D::SetColor)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Light")))
            .property("intensity", &gobot::Light3D::GetIntensity, &gobot::Light3D::SetIntensity)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Light")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)))
            .property("shadow_enabled", &gobot::Light3D::IsShadowEnabled, &gobot::Light3D::SetShadowEnabled)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Shadow")))
            .property("shadow_bias", &gobot::Light3D::GetShadowBias, &gobot::Light3D::SetShadowBias)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Shadow")
                                .AddVisibleWhen(PropertyCondition::Equals("shadow_enabled", true))))
            .property("shadow_normal_bias", &gobot::Light3D::GetShadowNormalBias, &gobot::Light3D::SetShadowNormalBias)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Shadow")
                                .AddVisibleWhen(PropertyCondition::Equals("shadow_enabled", true))));

    Class_<gobot::DirectionalLight3D>("DirectionalLight3D")
            .constructor()(CtorAsRawPtr);

    Class_<gobot::PointLight3D>("PointLight3D")
            .constructor()(CtorAsRawPtr)
            .property("range", &gobot::PointLight3D::GetRange, &gobot::PointLight3D::SetRange)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Attenuation")
                                .SetUnit("m")
                                .SetRange(0.001, std::nullopt, 0.0, false, true)));

    Class_<gobot::SpotLight3D>("SpotLight3D")
            .constructor()(CtorAsRawPtr)
            .property("inner_angle", &gobot::SpotLight3D::GetInnerAngle, &gobot::SpotLight3D::SetInnerAngle)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Cone")
                                .SetUnit("deg")
                                .SetRange(0.0, 89.9, 0.5, true, true)
                                .SetRestorePriority(30)
                                .SetDependsOn({"outer_angle"})))
            .property("outer_angle", &gobot::SpotLight3D::GetOuterAngle, &gobot::SpotLight3D::SetOuterAngle)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Cone")
                                .SetUnit("deg")
                                .SetRange(0.1, 89.9, 0.5, true, true)
                                .SetRestorePriority(20)));
}
