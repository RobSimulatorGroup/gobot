/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <vector>

#include "gobot/core/robotics_types.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/sensor_noise_model.hpp"

namespace gobot {

class GOBOT_EXPORT Sensor3D : public Node3D {
    GOBCLASS(Sensor3D, Node3D)

public:
    Sensor3D() = default;

    void SetEnabled(bool enabled);

    bool IsEnabled() const;

    void SetSensorPeriod(RealType sensor_period);

    RealType GetSensorPeriod() const;

    void SetNoiseStddev(RealType noise_stddev);

    RealType GetNoiseStddev() const;

    void SetNoiseModel(const Ref<SensorNoiseModel>& noise_model);

    const Ref<SensorNoiseModel>& GetNoiseModel() const;

    void SetVisualizeDebug(bool visualize_debug);

    bool ShouldVisualizeDebug() const;

    void SetDebugMarkerRadius(RealType debug_marker_radius);

    RealType GetDebugMarkerRadius() const;

    bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

private:
    bool enabled_{true};
    RealType sensor_period_{0.0};
    RealType noise_stddev_{0.0};
    Ref<SensorNoiseModel> noise_model_{nullptr};
    bool visualize_debug_{true};
    RealType debug_marker_radius_{0.0};
};

class GOBOT_EXPORT IMUSensor3D : public Sensor3D {
    GOBCLASS(IMUSensor3D, Sensor3D)

public:
    IMUSensor3D() = default;
};

class GOBOT_EXPORT AngularMomentumSensor3D : public Sensor3D {
    GOBCLASS(AngularMomentumSensor3D, Sensor3D)

public:
    AngularMomentumSensor3D() = default;
};

class GOBOT_EXPORT ContactSensor3D : public Sensor3D {
    GOBCLASS(ContactSensor3D, Sensor3D)

public:
    ContactSensor3D() = default;

    void SetRadius(RealType radius);

    RealType GetRadius() const;

    void SetMinThreshold(RealType min_threshold);

    RealType GetMinThreshold() const;

    void SetMaxThreshold(RealType max_threshold);

    RealType GetMaxThreshold() const;

    bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

private:
    RealType radius_{0.02};
    RealType min_threshold_{0.0};
    RealType max_threshold_{0.0};
};

class GOBOT_EXPORT RayCastSensor3D : public Sensor3D {
    GOBCLASS(RayCastSensor3D, Sensor3D)

public:
    RayCastSensor3D() = default;

    void SetSampleOffsets(const std::vector<Vector3>& sample_offsets);

    const std::vector<Vector3>& GetSampleOffsets() const;

    void SetRayDirection(const Vector3& ray_direction);

    const Vector3& GetRayDirection() const;

    void SetRayDirectionWorldSpace(bool ray_direction_world_space);

    bool IsRayDirectionWorldSpace() const;

    void SetMaxDistance(RealType max_distance);

    RealType GetMaxDistance() const;

    void SetPatternMode(RayPatternMode pattern_mode);

    RayPatternMode GetPatternMode() const;

    void SetGridSize(const Vector2& grid_size);

    const Vector2& GetGridSize() const;

    void SetGridResolution(RealType grid_resolution);

    RealType GetGridResolution() const;

    void SetRayAlignment(RayAlignmentMode ray_alignment);

    RayAlignmentMode GetRayAlignment() const;

    std::vector<Vector3> GetResolvedSampleOffsets() const;

    bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

protected:
    std::vector<Vector3> sample_offsets_{Vector3::Zero()};
    Vector3 ray_direction_{0.0, 0.0, -1.0};
    bool ray_direction_world_space_{true};
    RealType max_distance_{3.0};
    RayPatternMode pattern_mode_{RayPatternMode::Custom};
    Vector2 grid_size_{1.0, 1.0};
    RealType grid_resolution_{0.1};
    RayAlignmentMode ray_alignment_{RayAlignmentMode::World};
};

class GOBOT_EXPORT TerrainHeightSensor3D : public RayCastSensor3D {
    GOBCLASS(TerrainHeightSensor3D, RayCastSensor3D)

public:
    TerrainHeightSensor3D() = default;

    void SetReductionMode(RayReductionMode reduction_mode);

    RayReductionMode GetReductionMode() const;

private:
    RayReductionMode reduction_mode_{RayReductionMode::Min};
};

class GOBOT_EXPORT HeightScanner3D : public TerrainHeightSensor3D {
    GOBCLASS(HeightScanner3D, TerrainHeightSensor3D)

public:
    HeightScanner3D();
};

} // namespace gobot
