/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "gobot/physics/physics_types.hpp"

namespace gobot {

inline bool IsRaycastPhysicsSensorType(PhysicsSensorType type) noexcept {
    return type == PhysicsSensorType::RayCast ||
           type == PhysicsSensorType::TerrainHeight ||
           type == PhysicsSensorType::HeightScanner;
}

inline bool IsFixedDimensionPhysicsSensorType(PhysicsSensorType type) noexcept {
    return type == PhysicsSensorType::IMU ||
           type == PhysicsSensorType::AngularMomentum ||
           type == PhysicsSensorType::Contact;
}

// Single authoritative fixed-dimension sensor channel-name contract shared by
// PhysicsSceneCompiler, ReadOnlySceneDescriptor validation, and SceneBundleRuntime.
inline std::vector<std::string> GetFixedSensorChannelNames(PhysicsSensorType type) {
    switch (type) {
        case PhysicsSensorType::IMU:
            return {
                    "orientation_w", "orientation_x", "orientation_y", "orientation_z",
                    "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
                    "linear_velocity_x", "linear_velocity_y", "linear_velocity_z",
                    "linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z"};
        case PhysicsSensorType::AngularMomentum:
            return {"angular_momentum_x", "angular_momentum_y", "angular_momentum_z"};
        case PhysicsSensorType::Contact:
            return {"contact_strength"};
        case PhysicsSensorType::RayCast:
        case PhysicsSensorType::TerrainHeight:
        case PhysicsSensorType::HeightScanner:
        case PhysicsSensorType::Unknown:
            return {};
    }
    return {};
}

inline std::vector<std::string> ResolvePhysicsSensorChannelNames(
        PhysicsSensorType type,
        std::size_t sample_offset_count,
        RayReductionMode reduction_mode) {
    std::vector<std::string> channels = GetFixedSensorChannelNames(type);
    if (type == PhysicsSensorType::RayCast || type == PhysicsSensorType::HeightScanner) {
        channels.reserve(sample_offset_count);
        for (std::size_t index = 0; index < sample_offset_count; ++index) {
            channels.push_back("distance_" + std::to_string(index));
        }
    } else if (type == PhysicsSensorType::TerrainHeight) {
        if (reduction_mode == RayReductionMode::None) {
            channels.reserve(sample_offset_count);
            for (std::size_t index = 0; index < sample_offset_count; ++index) {
                channels.push_back("height_" + std::to_string(index));
            }
        } else {
            channels.push_back("height");
        }
    }
    return channels;
}

inline std::vector<std::string> ResolvePhysicsSensorChannelNames(
        const PhysicsSensorSnapshot& snapshot) {
    return ResolvePhysicsSensorChannelNames(
            snapshot.type, snapshot.sample_offsets.size(), snapshot.reduction_mode);
}

inline Matrix3 GetPhysicsRayAlignmentMatrix(const Affine3& transform, RayAlignmentMode alignment) {
    switch (alignment) {
        case RayAlignmentMode::World:
            return Matrix3::Identity();
        case RayAlignmentMode::Base:
            return transform.linear();
        case RayAlignmentMode::Yaw: {
            Vector3 x_axis = transform.linear() * Vector3::UnitX();
            x_axis.z() = 0.0;
            if (x_axis.head<2>().norm() < 0.1) {
                const Vector3 y_axis = transform.linear() * Vector3::UnitY();
                x_axis = Vector3(y_axis.y(), -y_axis.x(), 0.0);
            }
            const RealType norm = std::max(x_axis.head<2>().norm(), static_cast<RealType>(1.0e-6));
            x_axis /= norm;
            Matrix3 yaw = Matrix3::Zero();
            yaw(0, 0) = x_axis.x();
            yaw(1, 0) = x_axis.y();
            yaw(0, 1) = -x_axis.y();
            yaw(1, 1) = x_axis.x();
            yaw(2, 2) = 1.0;
            return yaw;
        }
    }
    return Matrix3::Identity();
}

inline Vector3 ResolvePhysicsRayDirection(const PhysicsSensorSnapshot& sensor,
                                          const Matrix3& alignment,
                                          const Affine3& sensor_transform) {
    Vector3 direction = sensor.ray_direction;
    if (sensor.ray_alignment == RayAlignmentMode::Base) {
        direction = sensor_transform.linear() * direction;
    } else if (sensor.ray_alignment == RayAlignmentMode::Yaw) {
        direction = alignment * direction;
    } else if (!sensor.ray_direction_world_space) {
        direction = sensor_transform.linear() * direction;
    }

    if (direction.squaredNorm() <= CMP_EPSILON2) {
        return Vector3{0.0, 0.0, -1.0};
    }
    return direction.normalized();
}

inline RealType ReducePhysicsRayValues(const std::vector<RealType>& values,
                                       RayReductionMode reduction_mode) {
    if (values.empty()) {
        return 0.0;
    }
    switch (reduction_mode) {
        case RayReductionMode::Min:
            return *std::min_element(values.begin(), values.end());
        case RayReductionMode::Max:
            return *std::max_element(values.begin(), values.end());
        case RayReductionMode::Mean: {
            RealType sum = 0.0;
            for (RealType value : values) {
                sum += value;
            }
            return sum / static_cast<RealType>(values.size());
        }
        case RayReductionMode::None:
            return values.front();
    }
    return values.front();
}

} // namespace gobot
