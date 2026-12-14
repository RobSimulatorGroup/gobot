/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/sensor_3d.hpp"

#include <algorithm>
#include <cmath>

#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"

namespace gobot {

void Sensor3D::SetEnabled(bool enabled) {
    enabled_ = enabled;
}

bool Sensor3D::IsEnabled() const {
    return enabled_;
}

void Sensor3D::SetSensorPeriod(RealType sensor_period) {
    if (sensor_period < 0.0) {
        LOG_ERROR("Sensor3D sensor_period cannot be negative.");
        return;
    }
    sensor_period_ = sensor_period;
}

RealType Sensor3D::GetSensorPeriod() const {
    return sensor_period_;
}

void Sensor3D::SetNoiseStddev(RealType noise_stddev) {
    if (noise_stddev < 0.0) {
        LOG_ERROR("Sensor3D noise_stddev cannot be negative.");
        return;
    }
    noise_stddev_ = noise_stddev;
}

RealType Sensor3D::GetNoiseStddev() const {
    return noise_stddev_;
}

void Sensor3D::SetNoiseModel(const Ref<SensorNoiseModel>& noise_model) {
    noise_model_ = noise_model;
}

const Ref<SensorNoiseModel>& Sensor3D::GetNoiseModel() const {
    return noise_model_;
}

void Sensor3D::SetVisualizeDebug(bool visualize_debug) {
    visualize_debug_ = visualize_debug;
}

bool Sensor3D::ShouldVisualizeDebug() const {
    return visualize_debug_;
}

void Sensor3D::SetDebugMarkerRadius(RealType debug_marker_radius) {
    if (debug_marker_radius < 0.0) {
        LOG_ERROR("Sensor3D debug_marker_radius cannot be negative.");
        return;
    }
    debug_marker_radius_ = debug_marker_radius;
}

RealType Sensor3D::GetDebugMarkerRadius() const {
    return debug_marker_radius_;
}

bool Sensor3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }

    if (property_name == "sensor_period" ||
        property_name == "noise_stddev" ||
        property_name == "debug_marker_radius") {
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

    return Node3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

void ContactSensor3D::SetRadius(RealType radius) {
    if (radius < 0.0) {
        LOG_ERROR("ContactSensor3D radius cannot be negative.");
        return;
    }
    radius_ = radius;
}

RealType ContactSensor3D::GetRadius() const {
    return radius_;
}

void ContactSensor3D::SetMinThreshold(RealType min_threshold) {
    min_threshold_ = min_threshold;
}

RealType ContactSensor3D::GetMinThreshold() const {
    return min_threshold_;
}

void ContactSensor3D::SetMaxThreshold(RealType max_threshold) {
    max_threshold_ = max_threshold;
}

RealType ContactSensor3D::GetMaxThreshold() const {
    return max_threshold_;
}

bool ContactSensor3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }

    if (property_name == "radius") {
        bool ok = false;
        const RealType radius = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(radius) || radius < 0.0) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(radius);
        }
        return true;
    }

    return Sensor3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

void RayCastSensor3D::SetSampleOffsets(const std::vector<Vector3>& sample_offsets) {
    sample_offsets_ = sample_offsets;
}

const std::vector<Vector3>& RayCastSensor3D::GetSampleOffsets() const {
    return sample_offsets_;
}

void RayCastSensor3D::SetRayDirection(const Vector3& ray_direction) {
    if (ray_direction.squaredNorm() <= CMP_EPSILON2) {
        LOG_ERROR("RayCastSensor3D ray_direction cannot be zero.");
        return;
    }
    ray_direction_ = ray_direction.normalized();
}

const Vector3& RayCastSensor3D::GetRayDirection() const {
    return ray_direction_;
}

void RayCastSensor3D::SetRayDirectionWorldSpace(bool ray_direction_world_space) {
    ray_direction_world_space_ = ray_direction_world_space;
}

bool RayCastSensor3D::IsRayDirectionWorldSpace() const {
    return ray_direction_world_space_;
}

void RayCastSensor3D::SetMaxDistance(RealType max_distance) {
    if (max_distance <= 0.0) {
        LOG_ERROR("RayCastSensor3D max_distance must be positive.");
        return;
    }
    max_distance_ = max_distance;
}

RealType RayCastSensor3D::GetMaxDistance() const {
    return max_distance_;
}

void RayCastSensor3D::SetPatternMode(RayPatternMode pattern_mode) {
    pattern_mode_ = pattern_mode;
}

RayPatternMode RayCastSensor3D::GetPatternMode() const {
    return pattern_mode_;
}

void RayCastSensor3D::SetGridSize(const Vector2& grid_size) {
    if (grid_size.x() <= 0.0 || grid_size.y() <= 0.0) {
        LOG_ERROR("RayCastSensor3D grid_size components must be positive.");
        return;
    }
    grid_size_ = grid_size;
}

const Vector2& RayCastSensor3D::GetGridSize() const {
    return grid_size_;
}

void RayCastSensor3D::SetGridResolution(RealType grid_resolution) {
    if (grid_resolution <= 0.0) {
        LOG_ERROR("RayCastSensor3D grid_resolution must be positive.");
        return;
    }
    grid_resolution_ = grid_resolution;
}

RealType RayCastSensor3D::GetGridResolution() const {
    return grid_resolution_;
}

void RayCastSensor3D::SetRayAlignment(RayAlignmentMode ray_alignment) {
    ray_alignment_ = ray_alignment;
}

RayAlignmentMode RayCastSensor3D::GetRayAlignment() const {
    return ray_alignment_;
}

std::vector<Vector3> RayCastSensor3D::GetResolvedSampleOffsets() const {
    if (pattern_mode_ != RayPatternMode::Grid) {
        return sample_offsets_;
    }

    const int x_count = std::max(1, static_cast<int>(std::floor(grid_size_.x() / grid_resolution_ + 0.5)) + 1);
    const int y_count = std::max(1, static_cast<int>(std::floor(grid_size_.y() / grid_resolution_ + 0.5)) + 1);
    std::vector<Vector3> offsets;
    offsets.reserve(static_cast<std::size_t>(x_count * y_count));
    for (int y_index = 0; y_index < y_count; ++y_index) {
        const RealType y = y_count == 1
                ? 0.0
                : -grid_size_.y() * 0.5 + grid_resolution_ * static_cast<RealType>(y_index);
        for (int x_index = 0; x_index < x_count; ++x_index) {
            const RealType x = x_count == 1
                    ? 0.0
                    : -grid_size_.x() * 0.5 + grid_resolution_ * static_cast<RealType>(x_index);
            offsets.emplace_back(x, y, 0.0);
        }
    }
    return offsets;
}

bool RayCastSensor3D::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }

    if (property_name == "ray_direction") {
        bool ok = false;
        const Vector3 direction = value.convert<Vector3>(&ok);
        if (!ok || !direction.allFinite() || direction.squaredNorm() <= CMP_EPSILON2) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(Vector3(direction.normalized()));
        }
        return true;
    }

    if (property_name == "max_distance" || property_name == "grid_resolution") {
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

    if (property_name == "grid_size") {
        bool ok = false;
        const Vector2 size = value.convert<Vector2>(&ok);
        if (!ok || !size.allFinite() || size.x() <= 0.0 || size.y() <= 0.0) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(size);
        }
        return true;
    }

    if (property_name == "sample_offsets") {
        bool ok = false;
        const auto offsets = value.convert<std::vector<Vector3>>(&ok);
        if (!ok) {
            return false;
        }
        for (const auto& offset : offsets) {
            if (!offset.allFinite()) {
                return false;
            }
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(offsets);
        }
        return true;
    }

    return Sensor3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

void TerrainHeightSensor3D::SetReductionMode(RayReductionMode reduction_mode) {
    reduction_mode_ = reduction_mode;
}

RayReductionMode TerrainHeightSensor3D::GetReductionMode() const {
    return reduction_mode_;
}

HeightScanner3D::HeightScanner3D() {
    SetReductionMode(RayReductionMode::None);
}

} // namespace gobot

GOBOT_REGISTRATION {

    gobot::QuickEnumeration_<gobot::RayReductionMode>("RayReductionMode");
    gobot::QuickEnumeration_<gobot::RayPatternMode>("RayPatternMode");
    gobot::QuickEnumeration_<gobot::RayAlignmentMode>("RayAlignmentMode");

    Class_<Sensor3D>("Sensor3D")
            .constructor()(CtorAsRawPtr)
            .property("enabled", &Sensor3D::IsEnabled, &Sensor3D::SetEnabled)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Sampling")))
            .property("sensor_period", &Sensor3D::GetSensorPeriod, &Sensor3D::SetSensorPeriod)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Sampling")
                                .SetUnit("s")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)))
            .property("noise_stddev", &Sensor3D::GetNoiseStddev, &Sensor3D::SetNoiseStddev)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Noise")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)))
            .property("noise_model", &Sensor3D::GetNoiseModel, &Sensor3D::SetNoiseModel)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Noise")))
            .property("visualize_debug", &Sensor3D::ShouldVisualizeDebug, &Sensor3D::SetVisualizeDebug)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Debug", false)))
            .property("debug_marker_radius", &Sensor3D::GetDebugMarkerRadius, &Sensor3D::SetDebugMarkerRadius)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Debug", false)
                                .SetUnit("m")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(PropertyCondition::Equals("visualize_debug", true))));

    Class_<IMUSensor3D>("IMUSensor3D")
            .constructor()(CtorAsRawPtr);

    Class_<AngularMomentumSensor3D>("AngularMomentumSensor3D")
            .constructor()(CtorAsRawPtr);

    Class_<ContactSensor3D>("ContactSensor3D")
            .constructor()(CtorAsRawPtr)
            .property("radius", &ContactSensor3D::GetRadius, &ContactSensor3D::SetRadius)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Contact")
                                .SetUnit("m")
                                .SetRange(0.0, std::nullopt, 0.0, false, true)))
            .property("min_threshold", &ContactSensor3D::GetMinThreshold, &ContactSensor3D::SetMinThreshold)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Contact").SetUnit("N")))
            .property("max_threshold", &ContactSensor3D::GetMaxThreshold, &ContactSensor3D::SetMaxThreshold)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Contact").SetUnit("N")));

    Class_<RayCastSensor3D>("RayCastSensor3D")
            .constructor()(CtorAsRawPtr)
            .property("pattern_mode", &RayCastSensor3D::GetPatternMode,
                      &RayCastSensor3D::SetPatternMode)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Pattern")))
            .property("sample_offsets", &RayCastSensor3D::GetSampleOffsets,
                      &RayCastSensor3D::SetSampleOffsets)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Pattern")
                                .SetUnit("m")
                                .AddVisibleWhen(PropertyCondition::Equals("pattern_mode", RayPatternMode::Custom))))
            .property("grid_size", &RayCastSensor3D::GetGridSize,
                      &RayCastSensor3D::SetGridSize)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Pattern")
                                .SetUnit("m")
                                .SetRange(1.0e-4, std::nullopt, 0.05, false, true)
                                .AddVisibleWhen(PropertyCondition::Equals("pattern_mode", RayPatternMode::Grid))))
            .property("grid_resolution", &RayCastSensor3D::GetGridResolution,
                      &RayCastSensor3D::SetGridResolution)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Pattern")
                                .SetUnit("m")
                                .SetRange(1.0e-4, std::nullopt, 0.0, false, true)
                                .AddVisibleWhen(PropertyCondition::Equals("pattern_mode", RayPatternMode::Grid))))
            .property("ray_direction", &RayCastSensor3D::GetRayDirection,
                      &RayCastSensor3D::SetRayDirection)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Ray")))
            .property("ray_direction_world_space", &RayCastSensor3D::IsRayDirectionWorldSpace,
                      &RayCastSensor3D::SetRayDirectionWorldSpace)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Ray")))
            .property("max_distance", &RayCastSensor3D::GetMaxDistance,
                      &RayCastSensor3D::SetMaxDistance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Ray")
                                .SetUnit("m")
                                .SetRange(1.0e-4, std::nullopt, 0.0, false, true)))
            .property("ray_alignment", &RayCastSensor3D::GetRayAlignment,
                      &RayCastSensor3D::SetRayAlignment)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Ray")));

    Class_<TerrainHeightSensor3D>("TerrainHeightSensor3D")
            .constructor()(CtorAsRawPtr)
            .property("reduction_mode", &TerrainHeightSensor3D::GetReductionMode,
                      &TerrainHeightSensor3D::SetReductionMode);

    Class_<HeightScanner3D>("HeightScanner3D")
            .constructor()(CtorAsRawPtr);

};
