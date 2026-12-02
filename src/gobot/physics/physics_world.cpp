/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/physics/physics_world.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <thread>
#include <unordered_set>
#include <utility>

#include "gobot/core/registration.hpp"
#include "gobot/core/robotics_types.hpp"
#include "gobot/physics/physics_commands.hpp"
#include "gobot/physics/physics_sensor_utils.hpp"

namespace gobot {
namespace {

PhysicsJointControlMode JointDriveModeToControlMode(int drive_mode) {
    switch (static_cast<JointDriveMode>(drive_mode)) {
        case JointDriveMode::Position:
            return PhysicsJointControlMode::Position;
        case JointDriveMode::Velocity:
            return PhysicsJointControlMode::Velocity;
        case JointDriveMode::Motor:
            return PhysicsJointControlMode::Effort;
        case JointDriveMode::Passive:
            return PhysicsJointControlMode::Passive;
    }

    return PhysicsJointControlMode::Passive;
}

const PhysicsRobotState* FindRobotState(const PhysicsSceneState& state, const std::string& robot_name) {
    for (const PhysicsRobotState& robot_state : state.robots) {
        if (robot_state.name == robot_name) {
            return &robot_state;
        }
    }

    return nullptr;
}

const PhysicsLinkState* FindLinkState(const PhysicsRobotState& robot_state, const std::string& link_name) {
    for (const PhysicsLinkState& link_state : robot_state.links) {
        if (link_state.link_name == link_name) {
            return &link_state;
        }
    }

    return nullptr;
}

const PhysicsJointState* FindPreviousJointState(const PhysicsRobotState& robot_state, const std::string& joint_name) {
    for (const PhysicsJointState& joint_state : robot_state.joints) {
        if (joint_state.joint_name == joint_name) {
            return &joint_state;
        }
    }

    return nullptr;
}

const PhysicsSensorState* FindPreviousSensorState(const PhysicsRobotState& robot_state,
                                                  const std::string& sensor_name,
                                                  const std::string& link_name) {
    for (const PhysicsSensorState& sensor_state : robot_state.sensors) {
        if (sensor_state.sensor_name == sensor_name && sensor_state.link_name == link_name) {
            return &sensor_state;
        }
    }

    return nullptr;
}

std::uint64_t MixNoiseKey(std::uint64_t value) {
    value += UINT64_C(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27U)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31U);
}

std::uint64_t SensorNoiseKey(const PhysicsSensorSnapshot& sensor_snapshot,
                             std::size_t environment_index,
                             std::uint64_t sample_index,
                             std::size_t channel_index,
                             std::uint64_t stream) {
    std::uint64_t key = sensor_snapshot.stable_id;
    if (key == 0) {
        key = UINT64_C(14695981039346656037);
        for (const unsigned char value : sensor_snapshot.scene_path) {
            key ^= value;
            key *= UINT64_C(1099511628211);
        }
    }
    key = MixNoiseKey(key ^ static_cast<std::uint64_t>(sensor_snapshot.noise_seed_offset));
    key = MixNoiseKey(key ^ static_cast<std::uint64_t>(environment_index));
    key = MixNoiseKey(key ^ sample_index);
    key = MixNoiseKey(key ^ static_cast<std::uint64_t>(channel_index));
    return MixNoiseKey(key ^ stream);
}

RealType NormalNoiseSample(std::uint64_t key) {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    constexpr double kInverseMantissaRange = 1.0 / 9007199254740993.0;
    const double u1 = static_cast<double>((MixNoiseKey(key) >> 11U) + 1U) *
                      kInverseMantissaRange;
    const double u2 = static_cast<double>((MixNoiseKey(key ^ UINT64_C(0xd1b54a32d192ed03)) >> 11U) + 1U) *
                      kInverseMantissaRange;
    return static_cast<RealType>(std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2));
}

PhysicsSensorState MakeSensorStateFromSnapshot(const PhysicsSensorSnapshot& sensor_snapshot,
                                               const std::string& robot_name = {}) {
    PhysicsSensorState sensor_state;
    sensor_state.robot_name = robot_name;
    sensor_state.link_name = sensor_snapshot.link_name;
    sensor_state.sensor_name = sensor_snapshot.name;
    sensor_state.type = sensor_snapshot.type;
    sensor_state.enabled = sensor_snapshot.enabled;
    sensor_state.visualize_debug = sensor_snapshot.visualize_debug;
    sensor_state.visible = sensor_snapshot.visible;
    sensor_state.debug_marker_radius = sensor_snapshot.debug_marker_radius;
    sensor_state.global_transform = sensor_snapshot.global_transform;
    sensor_state.channel_names = sensor_snapshot.channel_names;
    sensor_state.values.assign(sensor_state.channel_names.size(), 0.0);
    if (sensor_snapshot.type == PhysicsSensorType::IMU && sensor_state.values.size() >= 4) {
        const Quaternion orientation(sensor_snapshot.global_transform.linear());
        sensor_state.values[0] = orientation.w();
        sensor_state.values[1] = orientation.x();
        sensor_state.values[2] = orientation.y();
        sensor_state.values[3] = orientation.z();
    }
    return sensor_state;
}

bool IsRaycastSensorType(PhysicsSensorType type) {
    return type == PhysicsSensorType::RayCast ||
           type == PhysicsSensorType::TerrainHeight ||
           type == PhysicsSensorType::HeightScanner;
}

bool IsTerrainHeightSensorType(PhysicsSensorType type) {
    return type == PhysicsSensorType::TerrainHeight ||
           type == PhysicsSensorType::HeightScanner;
}

bool IsVerticalTerrainHeightRay(const PhysicsRaycastQuery& query);

struct InternalTerrainRaycastHit {
    bool hit{false};
    Vector3 point{Vector3::Zero()};
    Vector3 normal{Vector3::UnitZ()};
    RealType distance{0.0};
    const std::string* terrain_name{nullptr};
};

bool PointInXYBounds(const Vector3& point,
                     const Vector2& xy_min,
                     const Vector2& xy_max,
                     RealType margin = CMP_EPSILON) {
    return point.x() >= xy_min.x() - margin &&
           point.x() <= xy_max.x() + margin &&
           point.y() >= xy_min.y() - margin &&
           point.y() <= xy_max.y() + margin;
}

void ExpandXYBounds(const Vector3& point, Vector2* xy_min, Vector2* xy_max, bool* initialized) {
    if (xy_min == nullptr || xy_max == nullptr || initialized == nullptr) {
        return;
    }
    const Vector2 xy{point.x(), point.y()};
    if (!*initialized) {
        *xy_min = xy;
        *xy_max = xy;
        *initialized = true;
        return;
    }
    xy_min->x() = std::min(xy_min->x(), xy.x());
    xy_min->y() = std::min(xy_min->y(), xy.y());
    xy_max->x() = std::max(xy_max->x(), xy.x());
    xy_max->y() = std::max(xy_max->y(), xy.y());
}

void SetBoxXYBounds(PhysicsTerrainBoxSnapshot* box) {
    if (box == nullptr) {
        return;
    }
    const Vector3 half = box->size.cwiseMax(Vector3::Zero()) * 0.5;
    bool initialized = false;
    for (int x_sign : {-1, 1}) {
        for (int y_sign : {-1, 1}) {
            for (int z_sign : {-1, 1}) {
                ExpandXYBounds(box->global_transform *
                                       Vector3(static_cast<RealType>(x_sign) * half.x(),
                                               static_cast<RealType>(y_sign) * half.y(),
                                               static_cast<RealType>(z_sign) * half.z()),
                               &box->xy_min,
                               &box->xy_max,
                               &initialized);
            }
        }
    }
    box->has_xy_bounds = initialized;
}

void SetHeightFieldXYBounds(PhysicsTerrainHeightFieldSnapshot* heightfield) {
    if (heightfield == nullptr) {
        return;
    }
    const RealType half_x = heightfield->size.x() * 0.5;
    const RealType half_y = heightfield->size.y() * 0.5;
    bool initialized = false;
    for (int x_sign : {-1, 1}) {
        for (int y_sign : {-1, 1}) {
            ExpandXYBounds(heightfield->global_transform *
                                   Vector3(static_cast<RealType>(x_sign) * half_x,
                                           static_cast<RealType>(y_sign) * half_y,
                                           0.0),
                           &heightfield->xy_min,
                           &heightfield->xy_max,
                           &initialized);
        }
    }
    heightfield->has_xy_bounds = initialized;
}

void SetMeshPatchXYBounds(PhysicsTerrainMeshPatchSnapshot* mesh_patch) {
    if (mesh_patch == nullptr) {
        return;
    }
    bool initialized = false;
    for (const Vector3& vertex : mesh_patch->vertices) {
        ExpandXYBounds(mesh_patch->global_transform * vertex,
                       &mesh_patch->xy_min,
                       &mesh_patch->xy_max,
                       &initialized);
    }
    mesh_patch->has_xy_bounds = initialized;
}

std::optional<RealType> QueryTerrainBoxHeight(const PhysicsTerrainBoxSnapshot& box, const Vector3& world_position) {
    if (box.has_xy_bounds && !PointInXYBounds(world_position, box.xy_min, box.xy_max)) {
        return std::nullopt;
    }
    const Vector3 half = box.size.cwiseMax(Vector3::Zero()) * 0.5;
    if (half.x() <= CMP_EPSILON || half.y() <= CMP_EPSILON || half.z() <= CMP_EPSILON) {
        return std::nullopt;
    }

    const Affine3 inverse = box.global_transform.inverse();
    const Vector3 local = inverse * world_position;
    if (std::abs(local.x()) > half.x() + CMP_EPSILON ||
        std::abs(local.y()) > half.y() + CMP_EPSILON) {
        return std::nullopt;
    }

    const Vector3 top = box.global_transform * Vector3(local.x(), local.y(), half.z());
    return top.z();
}

std::optional<InternalTerrainRaycastHit> RaycastTerrainBox(const PhysicsTerrainBoxSnapshot& box,
                                                           const std::string& terrain_name,
                                                           const PhysicsRaycastQuery& query) {
    if (IsVerticalTerrainHeightRay(query) &&
        box.has_xy_bounds &&
        !PointInXYBounds(query.origin, box.xy_min, box.xy_max)) {
        return std::nullopt;
    }
    const Vector3 half = box.size.cwiseMax(Vector3::Zero()) * 0.5;
    if (half.x() <= CMP_EPSILON || half.y() <= CMP_EPSILON || half.z() <= CMP_EPSILON) {
        return std::nullopt;
    }

    const Affine3 inverse = box.global_transform.inverse();
    const Vector3 origin = inverse * query.origin;
    const Vector3 direction = inverse.linear() * query.direction;
    RealType t_min = 0.0;
    RealType t_max = query.max_distance;
    int hit_axis = -1;
    RealType hit_sign = 1.0;

    for (int axis = 0; axis < 3; ++axis) {
        const RealType min_value = -half[axis];
        const RealType max_value = half[axis];
        if (std::abs(direction[axis]) <= CMP_EPSILON) {
            if (origin[axis] < min_value || origin[axis] > max_value) {
                return std::nullopt;
            }
            continue;
        }

        RealType t0 = (min_value - origin[axis]) / direction[axis];
        RealType t1 = (max_value - origin[axis]) / direction[axis];
        RealType sign = -1.0;
        if (t0 > t1) {
            std::swap(t0, t1);
            sign = 1.0;
        }
        if (t0 > t_min) {
            t_min = t0;
            hit_axis = axis;
            hit_sign = sign;
        }
        t_max = std::min(t_max, t1);
        if (t_min > t_max) {
            return std::nullopt;
        }
    }

    const RealType distance = t_min >= 0.0 ? t_min : t_max;
    if (distance < 0.0 || distance > query.max_distance) {
        return std::nullopt;
    }

    Vector3 local_normal = Vector3::Zero();
    if (hit_axis >= 0) {
        local_normal[hit_axis] = hit_sign;
    } else {
        local_normal.z() = 1.0;
    }

    InternalTerrainRaycastHit hit;
    hit.hit = true;
    hit.point = box.global_transform * (origin + direction * distance);
    hit.normal = (box.global_transform.linear() * local_normal).normalized();
    hit.distance = distance;
    hit.terrain_name = &terrain_name;
    return hit;
}

struct LocalHeightFieldHit {
    RealType t{0.0};
    Vector3 local_point{Vector3::Zero()};
    Vector3 local_normal{Vector3::UnitZ()};
};

std::optional<LocalHeightFieldHit> IntersectRayWithHeightFieldTriangle(
        const Vector3& origin,
        const Vector3& direction,
        RealType max_t,
        const Vector3& a,
        const Vector3& b,
        const Vector3& c) {
    const Vector3 edge1 = b - a;
    const Vector3 edge2 = c - a;
    const Vector3 pvec = direction.cross(edge2);
    const RealType det = edge1.dot(pvec);
    if (std::abs(det) <= CMP_EPSILON2) {
        return std::nullopt;
    }

    const RealType inv_det = 1.0 / det;
    const Vector3 tvec = origin - a;
    const RealType u = tvec.dot(pvec) * inv_det;
    if (u < -1.0e-5 || u > 1.0 + 1.0e-5) {
        return std::nullopt;
    }

    const Vector3 qvec = tvec.cross(edge1);
    const RealType v = direction.dot(qvec) * inv_det;
    if (v < -1.0e-5 || u + v > 1.0 + 1.0e-5) {
        return std::nullopt;
    }

    const RealType t = edge2.dot(qvec) * inv_det;
    if (t < -1.0e-5 || t > max_t + 1.0e-5) {
        return std::nullopt;
    }

    Vector3 normal = edge1.cross(edge2);
    if (normal.squaredNorm() <= CMP_EPSILON2) {
        normal = Vector3::UnitZ();
    } else {
        normal.normalize();
        if (normal.z() < 0.0) {
            normal = -normal;
        }
    }

    LocalHeightFieldHit hit;
    hit.t = std::clamp(t, RealType{0.0}, max_t);
    hit.local_point = origin + direction * hit.t;
    hit.local_normal = normal;
    return hit;
}

std::optional<InternalTerrainRaycastHit> IntersectWorldRayWithHeightField(
        const PhysicsTerrainHeightFieldSnapshot& heightfield,
        const std::string& terrain_name,
        const Vector3& world_origin,
        const Vector3& world_direction,
        RealType max_distance) {
    if (heightfield.rows < 2 ||
        heightfield.cols < 2 ||
        heightfield.size.x() <= CMP_EPSILON ||
        heightfield.size.y() <= CMP_EPSILON ||
        heightfield.heights.size() < static_cast<std::size_t>(heightfield.rows * heightfield.cols)) {
        return std::nullopt;
    }
    if (world_direction.squaredNorm() <= CMP_EPSILON2 || max_distance <= 0.0) {
        return std::nullopt;
    }

    const Vector3 unit_world_dir = world_direction.normalized();
    const Matrix3 linear = heightfield.global_transform.linear();
    if (std::abs(linear.determinant()) <= CMP_EPSILON2) {
        return std::nullopt;
    }

    const Affine3 inverse = heightfield.global_transform.inverse();
    const Vector3 local_origin = inverse * world_origin;
    const Vector3 local_direction = inverse.linear() * unit_world_dir;

    const RealType half_x = heightfield.size.x() * 0.5;
    const RealType half_y = heightfield.size.y() * 0.5;
    const auto [min_it, max_it] =
            std::minmax_element(heightfield.heights.begin(),
                                heightfield.heights.begin() +
                                        static_cast<std::ptrdiff_t>(heightfield.rows * heightfield.cols));
    const RealType z_min = *min_it + heightfield.z_offset - 1.0e-4;
    const RealType z_max = *max_it + heightfield.z_offset + 1.0e-4;

    const RealType pad = static_cast<RealType>(1.0e-4);
    const Vector3 box_min{-half_x - pad, -half_y - pad, z_min};
    const Vector3 box_max{half_x + pad, half_y + pad, z_max};
    RealType t_enter = 0.0;
    RealType t_exit = max_distance;
    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(local_direction[axis]) <= CMP_EPSILON) {
            if (local_origin[axis] < box_min[axis] || local_origin[axis] > box_max[axis]) {
                return std::nullopt;
            }
            continue;
        }
        RealType t0 = (box_min[axis] - local_origin[axis]) / local_direction[axis];
        RealType t1 = (box_max[axis] - local_origin[axis]) / local_direction[axis];
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        t_enter = std::max(t_enter, t0);
        t_exit = std::min(t_exit, t1);
        if (t_enter > t_exit) {
            return std::nullopt;
        }
    }

    const Vector3 p_enter = local_origin + local_direction * t_enter;
    const Vector3 p_exit = local_origin + local_direction * t_exit;
    const RealType x_lo = std::min(p_enter.x(), p_exit.x());
    const RealType x_hi = std::max(p_enter.x(), p_exit.x());
    const RealType y_lo = std::min(p_enter.y(), p_exit.y());
    const RealType y_hi = std::max(p_enter.y(), p_exit.y());

    const RealType cell_x = heightfield.size.x() / static_cast<RealType>(heightfield.cols - 1);
    const RealType cell_y = heightfield.size.y() / static_cast<RealType>(heightfield.rows - 1);
    const int c_min = std::clamp(
            static_cast<int>(std::floor((x_lo + half_x) / cell_x)) - 1, 0, heightfield.cols - 2);
    const int c_max = std::clamp(
            static_cast<int>(std::ceil((x_hi + half_x) / cell_x)), 0, heightfield.cols - 2);
    const int r_min = std::clamp(
            static_cast<int>(std::floor((half_y - y_hi) / cell_y)) - 1, 0, heightfield.rows - 2);
    const int r_max = std::clamp(
            static_cast<int>(std::ceil((half_y - y_lo) / cell_y)), 0, heightfield.rows - 2);

    auto vertex_at = [&](int row, int col) {
        const std::size_t index = static_cast<std::size_t>(row * heightfield.cols + col);
        const RealType x = -half_x + static_cast<RealType>(col) * cell_x;
        const RealType y = half_y - static_cast<RealType>(row) * cell_y;
        const RealType z = heightfield.z_offset + heightfield.heights[index];
        return Vector3{x, y, z};
    };

    std::optional<LocalHeightFieldHit> best;
    for (int row = r_min; row <= r_max; ++row) {
        for (int col = c_min; col <= c_max; ++col) {
            const Vector3 v00 = vertex_at(row, col);
            const Vector3 v10 = vertex_at(row, col + 1);
            const Vector3 v01 = vertex_at(row + 1, col);
            const Vector3 v11 = vertex_at(row + 1, col + 1);

            const RealType search_limit = best.has_value() ? best->t : max_distance;
            if (const auto hit1 = IntersectRayWithHeightFieldTriangle(
                        local_origin, local_direction, search_limit, v00, v01, v10)) {
                if (!best.has_value() || hit1->t < best->t) {
                    best = hit1;
                }
            }
            const RealType search_limit2 = best.has_value() ? best->t : max_distance;
            if (const auto hit2 = IntersectRayWithHeightFieldTriangle(
                        local_origin, local_direction, search_limit2, v01, v11, v10)) {
                if (!best.has_value() || hit2->t < best->t) {
                    best = hit2;
                }
            }
        }
    }

    if (!best.has_value()) {
        return std::nullopt;
    }

    Vector3 world_normal = inverse.linear().transpose() * best->local_normal;
    if (world_normal.squaredNorm() <= CMP_EPSILON2) {
        world_normal = Vector3::UnitZ();
    } else {
        world_normal.normalize();
        if (world_normal.z() < 0.0) {
            world_normal = -world_normal;
        }
    }

    InternalTerrainRaycastHit result;
    result.hit = true;
    result.point = heightfield.global_transform * best->local_point;
    result.normal = world_normal;
    result.distance = best->t;
    result.terrain_name = &terrain_name;
    return result;
}

std::optional<InternalTerrainRaycastHit> QueryTerrainHeightFieldVerticalSurface(
        const PhysicsTerrainHeightFieldSnapshot& heightfield,
        const Vector3& world_position) {
    if (heightfield.has_xy_bounds && !PointInXYBounds(world_position, heightfield.xy_min, heightfield.xy_max)) {
        return std::nullopt;
    }
    if (heightfield.rows < 2 ||
        heightfield.cols < 2 ||
        heightfield.size.x() <= CMP_EPSILON ||
        heightfield.size.y() <= CMP_EPSILON ||
        heightfield.heights.size() < static_cast<std::size_t>(heightfield.rows * heightfield.cols)) {
        return std::nullopt;
    }

    const RealType half_x = heightfield.size.x() * 0.5;
    const RealType half_y = heightfield.size.y() * 0.5;
    const auto [min_it, max_it] =
            std::minmax_element(heightfield.heights.begin(),
                                heightfield.heights.begin() +
                                        static_cast<std::ptrdiff_t>(heightfield.rows * heightfield.cols));
    const RealType local_z_min = *min_it + heightfield.z_offset;
    const RealType local_z_max = *max_it + heightfield.z_offset;

    RealType world_z_min = std::numeric_limits<RealType>::infinity();
    RealType world_z_max = -std::numeric_limits<RealType>::infinity();
    for (int x_sign : {-1, 1}) {
        for (int y_sign : {-1, 1}) {
            for (RealType z_val : {local_z_min, local_z_max}) {
                const Vector3 corner = heightfield.global_transform *
                                       Vector3(static_cast<RealType>(x_sign) * half_x,
                                               static_cast<RealType>(y_sign) * half_y,
                                               z_val);
                world_z_min = std::min(world_z_min, corner.z());
                world_z_max = std::max(world_z_max, corner.z());
            }
        }
    }

    static const std::string kEmptyName;
    const RealType ray_top = world_z_max + 1.0;
    const RealType ray_span = (world_z_max - world_z_min) + 2.0;
    return IntersectWorldRayWithHeightField(
            heightfield,
            kEmptyName,
            Vector3(world_position.x(), world_position.y(), ray_top),
            Vector3(0.0, 0.0, -1.0),
            ray_span);
}

std::optional<RealType> QueryTerrainHeightFieldHeight(const PhysicsTerrainHeightFieldSnapshot& heightfield,
                                                      const Vector3& world_position) {
    const auto hit = QueryTerrainHeightFieldVerticalSurface(heightfield, world_position);
    if (!hit.has_value()) {
        return std::nullopt;
    }
    return hit->point.z();
}

std::optional<Vector3> QueryTerrainHeightFieldNormal(const PhysicsTerrainHeightFieldSnapshot& heightfield,
                                                     const Vector3& world_position) {
    const auto hit = QueryTerrainHeightFieldVerticalSurface(heightfield, world_position);
    if (!hit.has_value()) {
        return std::nullopt;
    }
    return hit->normal;
}

bool IsVerticalTerrainHeightRay(const PhysicsRaycastQuery& query) {
    return std::abs(query.direction.x()) <= CMP_EPSILON &&
           std::abs(query.direction.y()) <= CMP_EPSILON &&
           std::abs(query.direction.z()) > CMP_EPSILON;
}

std::optional<InternalTerrainRaycastHit> RaycastTerrainHeightField(const PhysicsTerrainHeightFieldSnapshot& heightfield,
                                                                   const std::string& terrain_name,
                                                                   const PhysicsRaycastQuery& query) {
    if (IsVerticalTerrainHeightRay(query) &&
        heightfield.has_xy_bounds &&
        !PointInXYBounds(query.origin, heightfield.xy_min, heightfield.xy_max)) {
        return std::nullopt;
    }
    return IntersectWorldRayWithHeightField(
            heightfield, terrain_name, query.origin, query.direction, query.max_distance);
}

std::optional<RealType> IntersectVerticalRayWithTriangle(const Vector3& world_position,
                                                         const Vector3& a,
                                                         const Vector3& b,
                                                         const Vector3& c) {
    const Vector2 p{world_position.x(), world_position.y()};
    const Vector2 a2{a.x(), a.y()};
    const Vector2 b2{b.x(), b.y()};
    const Vector2 c2{c.x(), c.y()};
    const Vector2 v0 = b2 - a2;
    const Vector2 v1 = c2 - a2;
    const Vector2 v2 = p - a2;
    const RealType denominator = v0.x() * v1.y() - v1.x() * v0.y();
    if (std::abs(denominator) <= CMP_EPSILON) {
        return std::nullopt;
    }

    const RealType inv_denominator = 1.0 / denominator;
    const RealType u = (v2.x() * v1.y() - v1.x() * v2.y()) * inv_denominator;
    const RealType v = (v0.x() * v2.y() - v2.x() * v0.y()) * inv_denominator;
    const RealType w = 1.0 - u - v;
    if (u < -CMP_EPSILON || v < -CMP_EPSILON || w < -CMP_EPSILON) {
        return std::nullopt;
    }

    return w * a.z() + u * b.z() + v * c.z();
}

std::optional<InternalTerrainRaycastHit> RaycastTriangle(const Vector3& origin,
                                                         const Vector3& direction,
                                                         RealType max_distance,
                                                         const Vector3& a,
                                                         const Vector3& b,
                                                         const Vector3& c) {
    const Vector3 edge1 = b - a;
    const Vector3 edge2 = c - a;
    const Vector3 pvec = direction.cross(edge2);
    const RealType determinant = edge1.dot(pvec);
    if (std::abs(determinant) <= CMP_EPSILON) {
        return std::nullopt;
    }

    const RealType inv_det = 1.0 / determinant;
    const Vector3 tvec = origin - a;
    const RealType u = tvec.dot(pvec) * inv_det;
    if (u < -CMP_EPSILON || u > 1.0 + CMP_EPSILON) {
        return std::nullopt;
    }

    const Vector3 qvec = tvec.cross(edge1);
    const RealType v = direction.dot(qvec) * inv_det;
    if (v < -CMP_EPSILON || u + v > 1.0 + CMP_EPSILON) {
        return std::nullopt;
    }

    const RealType distance = edge2.dot(qvec) * inv_det;
    if (distance < 0.0 || distance > max_distance) {
        return std::nullopt;
    }

    InternalTerrainRaycastHit hit;
    hit.hit = true;
    hit.point = origin + direction * distance;
    Vector3 normal = edge1.cross(edge2);
    if (normal.squaredNorm() <= CMP_EPSILON2) {
        normal = Vector3::UnitZ();
    } else {
        normal.normalize();
        if (normal.dot(direction) > 0.0) {
            normal = -normal;
        }
    }
    hit.normal = normal;
    hit.distance = distance;
    return hit;
}

std::optional<RealType> QueryTerrainMeshPatchHeight(const PhysicsTerrainMeshPatchSnapshot& mesh_patch,
                                                    const Vector3& world_position) {
    if (mesh_patch.has_xy_bounds && !PointInXYBounds(world_position, mesh_patch.xy_min, mesh_patch.xy_max)) {
        return std::nullopt;
    }
    if (mesh_patch.vertices.empty() || mesh_patch.indices.size() < 3) {
        return std::nullopt;
    }

    std::optional<RealType> height;
    for (std::size_t index = 0; index + 2 < mesh_patch.indices.size(); index += 3) {
        const std::uint32_t i0 = mesh_patch.indices[index + 0];
        const std::uint32_t i1 = mesh_patch.indices[index + 1];
        const std::uint32_t i2 = mesh_patch.indices[index + 2];
        if (i0 >= mesh_patch.vertices.size() ||
            i1 >= mesh_patch.vertices.size() ||
            i2 >= mesh_patch.vertices.size()) {
            continue;
        }

        const Vector3 a = mesh_patch.global_transform * mesh_patch.vertices[i0];
        const Vector3 b = mesh_patch.global_transform * mesh_patch.vertices[i1];
        const Vector3 c = mesh_patch.global_transform * mesh_patch.vertices[i2];
        const std::optional<RealType> candidate = IntersectVerticalRayWithTriangle(world_position, a, b, c);
        if (!candidate.has_value()) {
            continue;
        }
        height = height.has_value()
                         ? std::optional<RealType>(std::max(height.value(), candidate.value()))
                         : candidate;
    }

    return height;
}

std::optional<InternalTerrainRaycastHit> RaycastTerrainMeshPatch(const PhysicsTerrainMeshPatchSnapshot& mesh_patch,
                                                                 const std::string& terrain_name,
                                                                 const PhysicsRaycastQuery& query) {
    if (IsVerticalTerrainHeightRay(query) &&
        mesh_patch.has_xy_bounds &&
        !PointInXYBounds(query.origin, mesh_patch.xy_min, mesh_patch.xy_max)) {
        return std::nullopt;
    }
    if (mesh_patch.vertices.empty() || mesh_patch.indices.size() < 3) {
        return std::nullopt;
    }

    std::optional<InternalTerrainRaycastHit> best;
    for (std::size_t index = 0; index + 2 < mesh_patch.indices.size(); index += 3) {
        const std::uint32_t i0 = mesh_patch.indices[index + 0];
        const std::uint32_t i1 = mesh_patch.indices[index + 1];
        const std::uint32_t i2 = mesh_patch.indices[index + 2];
        if (i0 >= mesh_patch.vertices.size() ||
            i1 >= mesh_patch.vertices.size() ||
            i2 >= mesh_patch.vertices.size()) {
            continue;
        }

        const Vector3 a = mesh_patch.global_transform * mesh_patch.vertices[i0];
        const Vector3 b = mesh_patch.global_transform * mesh_patch.vertices[i1];
        const Vector3 c = mesh_patch.global_transform * mesh_patch.vertices[i2];
        std::optional<InternalTerrainRaycastHit> candidate =
                RaycastTriangle(query.origin, query.direction, query.max_distance, a, b, c);
        if (!candidate.has_value()) {
            continue;
        }
        candidate->terrain_name = &terrain_name;
        if (!best.has_value() || candidate->distance < best->distance) {
            best = candidate;
        }
    }

    return best;
}

RealType QueryTerrainHeight(const PhysicsSceneSnapshot& snapshot, const Vector3& world_position) {
    RealType height = -std::numeric_limits<RealType>::infinity();
    for (const PhysicsTerrainSnapshot& terrain : snapshot.terrains) {
        for (const PhysicsTerrainBoxSnapshot& box : terrain.boxes) {
            if (const std::optional<RealType> candidate = QueryTerrainBoxHeight(box, world_position)) {
                height = std::max(height, candidate.value());
            }
        }
        for (const PhysicsTerrainHeightFieldSnapshot& heightfield : terrain.heightfields) {
            if (const std::optional<RealType> candidate = QueryTerrainHeightFieldHeight(heightfield, world_position)) {
                height = std::max(height, candidate.value());
            }
        }
        for (const PhysicsTerrainMeshPatchSnapshot& mesh_patch : terrain.mesh_patches) {
            if (const std::optional<RealType> candidate = QueryTerrainMeshPatchHeight(mesh_patch, world_position)) {
                height = std::max(height, candidate.value());
            }
        }
    }

    return std::isfinite(height) ? height : 0.0;
}

} // namespace

const PhysicsWorldSettings& PhysicsWorld::GetSettings() const {
    return settings_;
}

PhysicsBackendCapabilities PhysicsWorld::GetCapabilities() const {
    PhysicsBackendCapabilities capabilities;
    capabilities.runtime_checkpoint = true;
    capabilities.sensor_batch = true;
    return capabilities;
}

PhysicsSolverDiagnostics PhysicsWorld::GetSolverDiagnostics() const {
    return {};
}

void PhysicsWorld::SetSettings(const PhysicsWorldSettings& settings) {
    settings_ = settings;
}

bool PhysicsWorld::Build(PhysicsSceneSnapshot scene_snapshot) {
    scene_snapshot_ = std::move(scene_snapshot);
    scene_topology_ = MakeSceneTopologyFromSnapshot();
    ResetSceneStateFromSnapshot();
    last_error_.clear();
    return true;
}

bool PhysicsWorld::RestoreCompatibleState(const PhysicsSceneState& previous_state) {
    for (PhysicsRobotState& robot_state : scene_state_.robots) {
        const PhysicsRobotState* previous_robot_state = FindRobotState(previous_state, robot_state.name);
        if (previous_robot_state == nullptr) {
            continue;
        }

        for (PhysicsLinkState& link_state : robot_state.links) {
            const PhysicsLinkState* previous_link_state = FindLinkState(*previous_robot_state, link_state.link_name);
            if (previous_link_state == nullptr || previous_link_state->role != link_state.role) {
                continue;
            }

            link_state.global_transform = previous_link_state->global_transform;
            link_state.linear_velocity = previous_link_state->linear_velocity;
            link_state.angular_velocity = previous_link_state->angular_velocity;
        }

        for (PhysicsJointState& joint_state : robot_state.joints) {
            const PhysicsJointState* previous_joint_state =
                    FindPreviousJointState(*previous_robot_state, joint_state.joint_name);
            if (previous_joint_state == nullptr || previous_joint_state->joint_type != joint_state.joint_type) {
                continue;
            }

            joint_state.position = previous_joint_state->position;
            joint_state.velocity = previous_joint_state->velocity;
            joint_state.effort = previous_joint_state->effort;
            joint_state.control_mode = previous_joint_state->control_mode;
            joint_state.target_position = previous_joint_state->target_position;
            joint_state.target_velocity = previous_joint_state->target_velocity;
            joint_state.target_effort = previous_joint_state->target_effort;
        }

        for (PhysicsSensorState& sensor_state : robot_state.sensors) {
            const PhysicsSensorState* previous_sensor_state =
                    FindPreviousSensorState(*previous_robot_state,
                                            sensor_state.sensor_name,
                                            sensor_state.link_name);
            if (previous_sensor_state == nullptr || previous_sensor_state->type != sensor_state.type) {
                continue;
            }

            sensor_state.values = previous_sensor_state->values;
            sensor_state.noise_bias = previous_sensor_state->noise_bias;
            sensor_state.noise_random_walk = previous_sensor_state->noise_random_walk;
            sensor_state.timestamp = previous_sensor_state->timestamp;
            sensor_state.sample_count = previous_sensor_state->sample_count;
        }
    }

    for (PhysicsDeformableState& deformable_state : scene_state_.deformables) {
        const auto previous = std::find_if(
                previous_state.deformables.begin(),
                previous_state.deformables.end(),
                [&deformable_state](const PhysicsDeformableState& candidate) {
                    return candidate.stable_id == deformable_state.stable_id;
                });
        if (previous == previous_state.deformables.end() ||
            previous->local_vertices.size() != deformable_state.local_vertices.size()) {
            continue;
        }
        deformable_state = *previous;
    }

    UpdateSensorGlobalTransformsAndRaycastSensors(scene_state_, 0.0);
    last_error_.clear();
    return true;
}

void PhysicsWorld::Reset() {
    ResetSceneStateFromSnapshot();
    ClearExternalForces();
}

PhysicsStepResult PhysicsWorld::Step(RealType delta_time) {
    if (!std::isfinite(delta_time) || delta_time < 0.0) {
        SetLastError("Physics step duration must be finite and nonnegative.");
        return {.error = last_error_};
    }
    UpdateSensorGlobalTransformsAndRaycastSensors(scene_state_, 0.0);
    last_error_.clear();
    return {.completed = true, .advanced_time = delta_time};
}

bool PhysicsWorld::ConfigureEnvironmentBatch(std::size_t environment_count) {
    if (environment_count == 0) {
        SetLastError("Physics environment batch size must be greater than zero.");
        return false;
    }

    if (environment_count != 1) {
        SetLastError("This physics backend does not support batched environments.");
        return false;
    }

    last_error_.clear();
    return true;
}

std::size_t PhysicsWorld::GetEnvironmentCount() const {
    return 1;
}

const PhysicsSceneState* PhysicsWorld::GetEnvironmentState(std::size_t environment_index) const {
    if (environment_index != 0) {
        return nullptr;
    }

    return &scene_state_;
}

bool PhysicsWorld::ResetEnvironment(std::size_t environment_index) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    Reset();
    last_error_.clear();
    return true;
}

bool PhysicsWorld::StepEnvironment(std::size_t environment_index, RealType delta_time) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    const PhysicsStepResult result = Step(delta_time);
    if (!result.completed) {
        SetLastError(result.error);
    }
    return result.completed;
}

bool PhysicsWorld::StepEnvironmentBatch(RealType delta_time, std::uint64_t ticks, std::size_t worker_count) {
    GOB_UNUSED(worker_count);
    const std::size_t environment_count = GetEnvironmentCount();
    for (std::uint64_t tick = 0; tick < ticks; ++tick) {
        for (std::size_t environment_index = 0; environment_index < environment_count; ++environment_index) {
            if (!StepEnvironment(environment_index, delta_time)) {
                return false;
            }
        }
    }
    last_error_.clear();
    return true;
}

std::string PhysicsWorld::GetCheckpointCompatibilityKey() const {
    std::uint64_t digest = 14695981039346656037ULL;
    const auto append = [&digest](std::string_view value) {
        for (const unsigned char byte : value) {
            digest ^= byte;
            digest *= 1099511628211ULL;
        }
        digest ^= 0xffU;
        digest *= 1099511628211ULL;
    };
    const auto append_integer = [&append](auto value) {
        append(fmt::format("{}", value));
    };
    const auto append_real = [&append](RealType value) {
        append(fmt::format("{:.17g}", value));
    };
    const auto append_material = [&append_real](const PhysicsMaterialSnapshot& material) {
        append_real(material.sliding_friction);
        append_real(material.torsional_friction);
        append_real(material.rolling_friction);
        append_real(material.restitution);
        append_real(material.contact_compliance);
        append_real(material.contact_damping);
    };
    const auto append_shape = [&](const PhysicsShapeSnapshot& shape) {
        append(shape.scene_path);
        append_integer(shape.stable_id);
        append_integer(static_cast<int>(shape.type));
        append_material(shape.material);
        append_integer(shape.collision_layer);
        append_integer(shape.collision_mask);
        append_real(shape.contact_offset);
        append_real(shape.rest_offset);
        append_integer(shape.disabled);
    };
    const auto append_sensor = [&](const PhysicsSensorSnapshot& sensor) {
        append(sensor.scene_path);
        append_integer(sensor.stable_id);
        append_integer(static_cast<int>(sensor.type));
        append_real(sensor.sensor_period);
        append_real(sensor.noise_stddev);
        append_integer(sensor.has_noise_model);
        append_real(sensor.noise_bias_mean);
        append_real(sensor.noise_bias_stddev);
        append_real(sensor.noise_random_walk_stddev);
        append_real(sensor.noise_quantization_step);
        append_real(sensor.noise_clip_min);
        append_real(sensor.noise_clip_max);
        append_integer(sensor.noise_seed_offset);
    };

    append("gobot.physics-checkpoint-contract.v2");
    const PhysicsSceneArtifact* artifact = GetSceneArtifact();
    append(artifact != nullptr ? artifact->content_digest : std::string_view{});
    append_real(settings_.default_joint_gains.position_stiffness);
    append_real(settings_.default_joint_gains.velocity_damping);
    append_real(settings_.default_joint_gains.integral_gain);
    append_real(settings_.default_joint_gains.integral_limit);
    for (const PhysicsRobotSnapshot& robot : scene_snapshot_.robots) {
        append(robot.scene_path);
        append_integer(robot.stable_id);
        append_integer(robot.standalone_rigid_body);
        for (const PhysicsLinkSnapshot& link : robot.links) {
            append(link.scene_path);
            append_integer(link.stable_id);
            append_real(link.mass);
            append_real(link.center_of_mass.x());
            append_real(link.center_of_mass.y());
            append_real(link.center_of_mass.z());
            for (const PhysicsShapeSnapshot& shape : link.collision_shapes) {
                append_shape(shape);
            }
        }
        for (const PhysicsJointSnapshot& joint : robot.joints) {
            append(joint.scene_path);
            append_integer(joint.stable_id);
            append_integer(joint.actuator_model.command_delay_steps);
            append_real(joint.actuator_model.command_deadband);
            append_real(joint.actuator_model.command_slew_rate);
            append_real(joint.actuator_model.strength_scale);
            append_real(joint.actuator_model.motor_velocity_limit);
            append_real(joint.actuator_model.motor_stall_effort);
        }
        for (const PhysicsSensorSnapshot& sensor : robot.sensors) {
            append_sensor(sensor);
        }
    }
    for (const PhysicsShapeSnapshot& shape : scene_snapshot_.loose_collision_shapes) {
        append_shape(shape);
    }
    for (const PhysicsSensorSnapshot& sensor : scene_snapshot_.loose_sensors) {
        append_sensor(sensor);
    }
    for (const PhysicsTerrainSnapshot& terrain : scene_snapshot_.terrains) {
        append(terrain.scene_path);
        append_integer(terrain.stable_id);
        append_material(terrain.material);
        append_integer(terrain.collision_layer);
        append_integer(terrain.collision_mask);
        append_real(terrain.contact_offset);
        append_real(terrain.rest_offset);
    }
    for (const PhysicsDeformableSnapshot& deformable : scene_snapshot_.deformables) {
        append(deformable.scene_path);
        append_integer(deformable.stable_id);
        append_integer(deformable.model);
        append_real(deformable.density);
        append_real(deformable.young_modulus);
        append_real(deformable.poisson_ratio);
        append_real(deformable.damping);
        append_real(deformable.thickness);
        append_real(deformable.bending_stiffness);
        append_material(deformable.material);
        append_integer(deformable.kinematic);
        append_integer(deformable.collision_layer);
        append_integer(deformable.collision_mask);
        append_integer(deformable.self_collision_enabled);
    }
    for (const PhysicsCouplingSnapshot& coupling : scene_snapshot_.couplings) {
        append(coupling.scene_path);
        append_integer(coupling.stable_id);
        append_integer(coupling.enabled);
        append(coupling.rigid_link_path);
        append_integer(coupling.mode);
        append_real(coupling.force_scale);
        append_real(coupling.torque_scale);
    }
    return fmt::format("fnv1a64:{:016x}", digest);
}

bool PhysicsWorld::ValidateCheckpoint(
        const Ref<PhysicsRuntimeCheckpoint>& checkpoint,
        const std::vector<std::size_t>& environment_indices,
        std::vector<std::size_t>* resolved_indices,
        std::string* error) const {
    if (!checkpoint.IsValid()) {
        *error = "Runtime checkpoint is null.";
        return false;
    }
    if (checkpoint->schema_version_ != 2) {
        *error = fmt::format(
                "Runtime checkpoint schema {} is unsupported; expected 2.",
                checkpoint->schema_version_);
        return false;
    }
    if (checkpoint->backend_ != GetBackendType()) {
        *error = "Runtime checkpoint belongs to a different physics backend.";
        return false;
    }
    const std::size_t environment_count = GetEnvironmentCount();
    if (checkpoint->environment_count_ != environment_count ||
        checkpoint->scene_states_.size() != environment_count) {
        *error = fmt::format(
                "Runtime checkpoint has {} environment(s), but this world has {}.",
                checkpoint->environment_count_,
                environment_count);
        return false;
    }
    const RealType dt_tolerance = std::numeric_limits<RealType>::epsilon() *
                                  std::max<RealType>(1.0, std::abs(settings_.fixed_time_step));
    if (!std::isfinite(checkpoint->fixed_time_step_) ||
        std::abs(checkpoint->fixed_time_step_ - settings_.fixed_time_step) > dt_tolerance) {
        *error = "Runtime checkpoint fixed dt does not match this world.";
        return false;
    }
    if (checkpoint->artifact_digest_ != GetCheckpointCompatibilityKey()) {
        *error = "Runtime checkpoint artifact digest does not match this world.";
        return false;
    }

    resolved_indices->clear();
    if (environment_indices.empty()) {
        resolved_indices->resize(environment_count);
        std::iota(resolved_indices->begin(), resolved_indices->end(), std::size_t{0});
        return true;
    }
    std::unordered_set<std::size_t> unique_indices;
    for (const std::size_t environment_index : environment_indices) {
        if (environment_index >= environment_count) {
            *error = fmt::format(
                    "Runtime checkpoint environment index {} is out of range.",
                    environment_index);
            return false;
        }
        if (!unique_indices.insert(environment_index).second) {
            *error = fmt::format(
                    "Runtime checkpoint environment index {} is duplicated.",
                    environment_index);
            return false;
        }
        resolved_indices->push_back(environment_index);
    }
    return true;
}

Ref<PhysicsRuntimeCheckpoint> PhysicsWorld::CaptureCheckpoint() const {
    const std::size_t environment_count = GetEnvironmentCount();
    if (environment_count == 0) {
        return {};
    }
    Ref<PhysicsRuntimeCheckpoint> checkpoint = MakeRef<PhysicsRuntimeCheckpoint>();
    checkpoint->backend_ = GetBackendType();
    checkpoint->artifact_digest_ = GetCheckpointCompatibilityKey();
    checkpoint->environment_count_ = environment_count;
    checkpoint->fixed_time_step_ = settings_.fixed_time_step;
    checkpoint->external_forces_ = external_forces_;
    checkpoint->deformable_external_forces_ = deformable_external_forces_;
    checkpoint->scene_states_.reserve(environment_count);
    for (std::size_t environment_index = 0; environment_index < environment_count;
         ++environment_index) {
        const PhysicsSceneState* state = GetEnvironmentState(environment_index);
        if (state == nullptr) {
            return {};
        }
        checkpoint->scene_states_.push_back(*state);
    }
    return checkpoint;
}

bool PhysicsWorld::RestoreCheckpoint(
        const Ref<PhysicsRuntimeCheckpoint>& checkpoint,
        const std::vector<std::size_t>& environment_indices) {
    std::vector<std::size_t> resolved_indices;
    std::string error;
    if (!ValidateCheckpoint(checkpoint, environment_indices, &resolved_indices, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    if (resolved_indices.size() != 1 || resolved_indices.front() != 0) {
        SetLastError("This physics backend only supports restoring environment 0.");
        return false;
    }
    scene_state_ = checkpoint->scene_states_.front();
    external_forces_ = checkpoint->external_forces_;
    deformable_external_forces_ = checkpoint->deformable_external_forces_;
    last_error_.clear();
    return true;
}

bool PhysicsWorld::StepRobotBatch(const PhysicsRobotBatchStepRequest& request,
                                  PhysicsRobotBatchStepResult& result) {
    GOB_UNUSED(request);
    GOB_UNUSED(result);
    SetLastError("The active physics backend does not provide typed batch robot state extraction.");
    return false;
}

std::size_t PhysicsWorld::ResolveEnvironmentBatchWorkerCount(std::size_t worker_count) const {
    const std::size_t environment_count = GetEnvironmentCount();
    if (environment_count == 0) {
        return 0;
    }
    if (worker_count == 0) {
        worker_count = static_cast<std::size_t>(std::thread::hardware_concurrency());
    }
    if (worker_count == 0) {
        worker_count = 1;
    }
    return std::min(environment_count, worker_count);
}

bool PhysicsWorld::ResetJointState(const std::string& robot_name,
                                   const std::string& joint_name,
                                   RealType position,
                                   RealType velocity) {
    return ResetJointStateIn(scene_state_, robot_name, joint_name, position, velocity);
}

bool PhysicsWorld::ResetEnvironmentJointState(std::size_t environment_index,
                                              const std::string& robot_name,
                                              const std::string& joint_name,
                                              RealType position,
                                              RealType velocity) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    return ResetJointState(robot_name, joint_name, position, velocity);
}

bool PhysicsWorld::ResetLinkState(const std::string& robot_name,
                                  const std::string& link_name,
                                  const Vector3& position,
                                  const Quaternion& orientation,
                                  const Vector3& linear_velocity,
                                  const Vector3& angular_velocity) {
    const bool reset = ResetLinkStateIn(scene_state_,
                                        robot_name,
                                        link_name,
                                        position,
                                        orientation,
                                        linear_velocity,
                                        angular_velocity);
    if (reset) {
        UpdateSensorGlobalTransformsAndRaycastSensors(scene_state_, 0.0);
    }
    return reset;
}

bool PhysicsWorld::ResetEnvironmentLinkState(std::size_t environment_index,
                                             const std::string& robot_name,
                                             const std::string& link_name,
                                             const Vector3& position,
                                             const Quaternion& orientation,
                                             const Vector3& linear_velocity,
                                             const Vector3& angular_velocity) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    return ResetLinkState(robot_name, link_name, position, orientation, linear_velocity, angular_velocity);
}

bool PhysicsWorld::WriteEnvironmentLinkVelocity(std::size_t environment_index,
                                                const std::string& robot_name,
                                                const std::string& link_name,
                                                const Vector3& linear_velocity,
                                                const Vector3& angular_velocity) {
    const PhysicsSceneState* state = GetEnvironmentState(environment_index);
    if (state == nullptr) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    for (const PhysicsRobotState& robot : state->robots) {
        if (robot.name != robot_name) {
            continue;
        }
        for (const PhysicsLinkState& link : robot.links) {
            if (link.link_name != link_name) {
                continue;
            }
            return ResetEnvironmentLinkState(environment_index,
                                             robot_name,
                                             link_name,
                                             link.global_transform.translation(),
                                             link.global_transform.GetQuaternion(),
                                             linear_velocity,
                                             angular_velocity);
        }
    }

    SetLastError(fmt::format("Cannot set velocity for missing link '{}::{}'.", robot_name, link_name));
    return false;
}

bool PhysicsWorld::ResetEnvironmentRobotStates(const std::vector<PhysicsEnvironmentRobotResetState>& reset_states) {
    for (const PhysicsEnvironmentRobotResetState& reset_state : reset_states) {
        if (reset_state.joint_positions.size() != reset_state.joint_names.size() ||
            reset_state.joint_velocities.size() != reset_state.joint_names.size()) {
            SetLastError(fmt::format("Expected {} joint reset value(s) for robot '{}', got {} position(s) and {} velocity value(s).",
                                     reset_state.joint_names.size(),
                                     reset_state.robot_name,
                                     reset_state.joint_positions.size(),
                                     reset_state.joint_velocities.size()));
            return false;
        }
        if (!reset_state.joint_position_targets.empty() &&
            reset_state.joint_position_targets.size() != reset_state.joint_names.size()) {
            SetLastError(fmt::format("Expected {} joint target value(s) for robot '{}', got {}.",
                                     reset_state.joint_names.size(),
                                     reset_state.robot_name,
                                     reset_state.joint_position_targets.size()));
            return false;
        }
        if (!ResetEnvironment(reset_state.environment_index)) {
            return false;
        }
        if (!ResetEnvironmentLinkState(reset_state.environment_index,
                                       reset_state.robot_name,
                                       reset_state.base_link_name,
                                       reset_state.base_position,
                                       reset_state.base_orientation,
                                       reset_state.base_linear_velocity,
                                       reset_state.base_angular_velocity)) {
            return false;
        }
        for (std::size_t joint_index = 0; joint_index < reset_state.joint_names.size(); ++joint_index) {
            if (!ResetEnvironmentJointState(reset_state.environment_index,
                                            reset_state.robot_name,
                                            reset_state.joint_names[joint_index],
                                            reset_state.joint_positions[joint_index],
                                            reset_state.joint_velocities[joint_index])) {
                return false;
            }
        }
        for (std::size_t joint_index = 0; joint_index < reset_state.joint_position_targets.size(); ++joint_index) {
            if (!SetEnvironmentJointControl(reset_state.environment_index,
                                            reset_state.robot_name,
                                            reset_state.joint_names[joint_index],
                                            PhysicsJointControlMode::Position,
                                            reset_state.joint_position_targets[joint_index])) {
                return false;
            }
        }
    }

    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetJointControl(const std::string& robot_name,
                                   const std::string& joint_name,
                                   PhysicsJointControlMode control_mode,
                                   RealType target) {
    return SetJointControlIn(scene_state_, robot_name, joint_name, control_mode, target);
}

bool PhysicsWorld::SetEnvironmentJointControl(std::size_t environment_index,
                                              const std::string& robot_name,
                                              const std::string& joint_name,
                                              PhysicsJointControlMode control_mode,
                                              RealType target) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    return SetJointControl(robot_name, joint_name, control_mode, target);
}

bool PhysicsWorld::SetEnvironmentJointControls(const std::string& robot_name,
                                               const std::vector<std::string>& joint_names,
                                               PhysicsJointControlMode control_mode,
                                               const std::vector<RealType>& targets,
                                               std::size_t environment_count) {
    if (environment_count != GetEnvironmentCount()) {
        SetLastError(fmt::format("Expected targets for {} environment(s), got {}.",
                                 GetEnvironmentCount(),
                                 environment_count));
        return false;
    }
    if (targets.size() != environment_count * joint_names.size()) {
        SetLastError(fmt::format("Expected {} batched joint target value(s), got {}.",
                                 environment_count * joint_names.size(),
                                 targets.size()));
        return false;
    }
    if (joint_names.empty()) {
        last_error_.clear();
        return true;
    }

    for (std::size_t environment_index = 0; environment_index < environment_count; ++environment_index) {
        const std::size_t row_offset = environment_index * joint_names.size();
        for (std::size_t joint_index = 0; joint_index < joint_names.size(); ++joint_index) {
            if (!SetEnvironmentJointControl(environment_index,
                                            robot_name,
                                            joint_names[joint_index],
                                            control_mode,
                                            targets[row_offset + joint_index])) {
                return false;
            }
        }
    }

    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetLinkExternalForce(const std::string& robot_name,
                                        const std::string& link_name,
                                        const Vector3& point,
                                        const Vector3& force) {
    if (!ValidatePhysicsLinkForceTarget(scene_snapshot_, robot_name, link_name, &last_error_)) {
        return false;
    }
    if (FindMutableLinkState(robot_name, link_name) == nullptr) {
        SetLastError(fmt::format("Cannot apply external force to missing link '{}::{}'.",
                                 robot_name,
                                 link_name));
        return false;
    }

    for (PhysicsExternalForce& external_force : external_forces_) {
        if (external_force.robot_name == robot_name && external_force.link_name == link_name) {
            external_force.point = point;
            external_force.local_point = Vector3::Zero();
            external_force.target_point = point;
            external_force.force = force;
            external_force.use_spring = false;
            last_error_.clear();
            return true;
        }
    }

    PhysicsExternalForce external_force;
    external_force.robot_name = robot_name;
    external_force.link_name = link_name;
    external_force.point = point;
    external_force.local_point = Vector3::Zero();
    external_force.target_point = point;
    external_force.force = force;
    external_force.use_spring = false;
    external_forces_.push_back(external_force);
    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetLinkSpringForce(const std::string& robot_name,
                                      const std::string& link_name,
                                      const Vector3& local_point,
                                      const Vector3& target_point,
                                      const Vector3& force_hint) {
    if (!ValidatePhysicsLinkForceTarget(scene_snapshot_, robot_name, link_name, &last_error_)) {
        return false;
    }
    PhysicsLinkState* link_state = FindMutableLinkState(robot_name, link_name);
    if (link_state == nullptr) {
        SetLastError(fmt::format("Cannot apply external force to missing link '{}::{}'.",
                                 robot_name,
                                 link_name));
        return false;
    }

    const Vector3 point = link_state->global_transform * local_point;
    for (PhysicsExternalForce& external_force : external_forces_) {
        if (external_force.robot_name == robot_name && external_force.link_name == link_name) {
            external_force.point = point;
            external_force.local_point = local_point;
            external_force.target_point = target_point;
            external_force.force = force_hint;
            external_force.use_spring = true;
            last_error_.clear();
            return true;
        }
    }

    PhysicsExternalForce external_force;
    external_force.robot_name = robot_name;
    external_force.link_name = link_name;
    external_force.point = point;
    external_force.local_point = local_point;
    external_force.target_point = target_point;
    external_force.force = force_hint;
    external_force.use_spring = true;
    external_forces_.push_back(external_force);
    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetDeformableExternalForces(
        std::uint64_t stable_id,
        const std::vector<Vector3>& forces) {
    const auto deformable = std::find_if(
            scene_snapshot_.deformables.begin(),
            scene_snapshot_.deformables.end(),
            [stable_id](const PhysicsDeformableSnapshot& candidate) {
                return candidate.stable_id == stable_id;
            });
    if (deformable == scene_snapshot_.deformables.end()) {
        SetLastError(fmt::format(
                "Cannot apply external forces to missing deformable stable ID {}.",
                stable_id));
        return false;
    }
    if (forces.size() != deformable->vertices.size()) {
        SetLastError(fmt::format(
                "Deformable stable ID {} expects {} nodal force(s), got {}.",
                stable_id,
                deformable->vertices.size(),
                forces.size()));
        return false;
    }
    if (!std::ranges::all_of(forces, [](const Vector3& force) { return force.allFinite(); })) {
        SetLastError("Deformable external forces must be finite.");
        return false;
    }

    const auto existing = std::find_if(
            deformable_external_forces_.begin(),
            deformable_external_forces_.end(),
            [stable_id](const PhysicsDeformableExternalForces& candidate) {
                return candidate.stable_id == stable_id;
            });
    if (existing != deformable_external_forces_.end()) {
        existing->forces = forces;
    } else {
        deformable_external_forces_.push_back({stable_id, forces});
    }
    last_error_.clear();
    return true;
}

void PhysicsWorld::ClearDeformableExternalForces() {
    deformable_external_forces_.clear();
}

void PhysicsWorld::ClearExternalForces() {
    external_forces_.clear();
    ClearDeformableExternalForces();
}

const PhysicsSceneSnapshot& PhysicsWorld::GetSceneSnapshot() const {
    return scene_snapshot_;
}

const PhysicsSceneTopology& PhysicsWorld::GetSceneTopology() const {
    return scene_topology_;
}

const PhysicsSceneArtifact* PhysicsWorld::GetSceneArtifact() const {
    return nullptr;
}

const PhysicsSceneState& PhysicsWorld::GetSceneState() const {
    return scene_state_;
}

PhysicsRaycastHit PhysicsWorld::RaycastTerrainFallback(const PhysicsRaycastQuery& query,
                                                       bool include_terrain_name) const {
    PhysicsRaycastHit result;
    result.origin = query.origin;

    Vector3 direction = query.direction;
    if (direction.squaredNorm() <= CMP_EPSILON2 || query.max_distance <= 0.0) {
        result.point = query.origin;
        result.distance = 0.0;
        return result;
    }
    direction.normalize();

    PhysicsRaycastQuery normalized_query;
    normalized_query.origin = query.origin;
    normalized_query.direction = direction;
    normalized_query.max_distance = query.max_distance;

    result.point = query.origin + direction * query.max_distance;
    result.distance = query.max_distance;

    std::optional<InternalTerrainRaycastHit> best;
    for (const PhysicsTerrainSnapshot& terrain : scene_snapshot_.terrains) {
        for (const PhysicsTerrainBoxSnapshot& box : terrain.boxes) {
            std::optional<InternalTerrainRaycastHit> candidate =
                    RaycastTerrainBox(box, terrain.name, normalized_query);
            if (candidate.has_value() && (!best.has_value() || candidate->distance < best->distance)) {
                best = candidate;
            }
        }
        for (const PhysicsTerrainHeightFieldSnapshot& heightfield : terrain.heightfields) {
            std::optional<InternalTerrainRaycastHit> candidate =
                    RaycastTerrainHeightField(heightfield, terrain.name, normalized_query);
            if (candidate.has_value() && (!best.has_value() || candidate->distance < best->distance)) {
                best = candidate;
            }
        }
        for (const PhysicsTerrainMeshPatchSnapshot& mesh_patch : terrain.mesh_patches) {
            std::optional<InternalTerrainRaycastHit> candidate =
                    RaycastTerrainMeshPatch(mesh_patch, terrain.name, normalized_query);
            if (candidate.has_value() && (!best.has_value() || candidate->distance < best->distance)) {
                best = candidate;
            }
        }
    }

    if (best.has_value()) {
        result.hit = true;
        result.point = best->point;
        result.normal = best->normal;
        result.distance = best->distance;
        if (include_terrain_name && best->terrain_name != nullptr) {
            result.terrain_name = *best->terrain_name;
        }
    }
    return result;
}

PhysicsRaycastHit PhysicsWorld::RaycastTerrain(const PhysicsRaycastQuery& query) const {
    return RaycastTerrainFallback(query);
}

PhysicsRaycastHit PhysicsWorld::RaycastEnvironmentTerrain(const PhysicsRaycastQuery& query,
                                                          std::size_t environment_index) const {
    return RaycastTerrainForSensor(query, environment_index);
}

PhysicsRaycastHit PhysicsWorld::RaycastTerrainForSensor(const PhysicsRaycastQuery& query,
                                                        std::size_t environment_index) const {
    GOB_UNUSED(environment_index);
    return RaycastTerrainFallback(query, false);
}

void PhysicsWorld::UpdateRaycastSensorState(PhysicsSensorState& sensor_state,
                                            const PhysicsSensorSnapshot& sensor_snapshot,
                                            const Affine3& parent_transform,
                                            RealType timestamp,
                                            std::size_t environment_index) {
    sensor_state.global_transform = parent_transform * sensor_snapshot.local_transform;

    if (!IsRaycastSensorType(sensor_state.type) || !sensor_state.enabled) {
        return;
    }
    if (!ShouldSampleSensor(sensor_state, sensor_snapshot, timestamp)) {
        return;
    }

    const bool reduce_values = IsTerrainHeightSensorType(sensor_state.type) &&
                               sensor_snapshot.reduction_mode != RayReductionMode::None;
    const std::size_t value_count = reduce_values ? 1 : sensor_snapshot.sample_offsets.size();
    if (sensor_state.values.size() != value_count) {
        sensor_state.values.assign(value_count, 0.0);
    }
    if (sensor_state.hits.size() != sensor_snapshot.sample_offsets.size()) {
        sensor_state.hits.assign(sensor_snapshot.sample_offsets.size(), {});
    }
    const Matrix3 alignment_matrix =
            GetPhysicsRayAlignmentMatrix(sensor_state.global_transform, sensor_snapshot.ray_alignment);
    const Vector3 ray_direction =
            ResolvePhysicsRayDirection(sensor_snapshot, alignment_matrix, sensor_state.global_transform);
    const bool terrain_height_sensor = sensor_state.type == PhysicsSensorType::TerrainHeight;
    bool any_hit = false;
    std::vector<RealType> per_ray_values;
    if (reduce_values) {
        per_ray_values.reserve(sensor_snapshot.sample_offsets.size());
    }
    for (std::size_t sample_index = 0; sample_index < sensor_snapshot.sample_offsets.size(); ++sample_index) {
        const Vector3 origin = sensor_state.global_transform.translation() +
                               alignment_matrix * sensor_snapshot.sample_offsets[sample_index];
        const PhysicsRaycastHit hit = RaycastTerrainForSensor({
                origin,
                ray_direction,
                sensor_snapshot.max_distance
        }, environment_index);
        any_hit = any_hit || hit.hit;
        RealType value = hit.distance;
        if (terrain_height_sensor) {
            value = hit.hit
                            ? (hit.normal.z() < 0.0 ? 0.0 : origin.z() - hit.point.z())
                            : sensor_snapshot.max_distance;
        } else if (sensor_state.type == PhysicsSensorType::HeightScanner) {
            value = hit.hit ? origin.z() - hit.point.z() : sensor_snapshot.max_distance;
        }
        if (!reduce_values) {
            sensor_state.values[sample_index] = value;
        } else {
            per_ray_values.push_back(value);
        }
        PhysicsSensorRaycastHit sensor_hit;
        sensor_hit.hit = hit.hit;
        sensor_hit.origin = hit.origin;
        sensor_hit.point = hit.point;
        sensor_hit.normal = hit.normal;
        sensor_hit.distance = hit.distance;
        sensor_hit.terrain_name = hit.terrain_name;
        sensor_state.hits[sample_index] = std::move(sensor_hit);
    }
    if (terrain_height_sensor && !any_hit) {
        const RealType fallback = std::clamp(
                sensor_state.global_transform.translation().z(),
                static_cast<RealType>(0.0),
                sensor_snapshot.max_distance);
        if (reduce_values) {
            std::fill(per_ray_values.begin(), per_ray_values.end(), fallback);
        } else {
            std::fill(sensor_state.values.begin(), sensor_state.values.end(), fallback);
        }
    }
    if (reduce_values) {
        sensor_state.values[0] = ReducePhysicsRayValues(per_ray_values, sensor_snapshot.reduction_mode);
    }
    ApplySensorNoise(sensor_state, sensor_snapshot, timestamp, environment_index);
    sensor_state.timestamp = timestamp;
}

bool PhysicsWorld::ShouldSampleSensor(const PhysicsSensorState& sensor_state,
                                      const PhysicsSensorSnapshot& sensor_snapshot,
                                      RealType timestamp) const {
    if (sensor_snapshot.sensor_period <= 0.0 || sensor_state.sample_count == 0) {
        return true;
    }
    const auto current_bucket = static_cast<std::int64_t>(
            std::floor((timestamp + CMP_EPSILON) / sensor_snapshot.sensor_period));
    const auto previous_bucket = static_cast<std::int64_t>(
            std::floor((sensor_state.timestamp + CMP_EPSILON) / sensor_snapshot.sensor_period));
    return current_bucket > previous_bucket;
}

void PhysicsWorld::ApplySensorNoise(PhysicsSensorState& sensor_state,
                                    const PhysicsSensorSnapshot& sensor_snapshot,
                                    RealType timestamp,
                                    std::size_t environment_index) {
    const std::size_t value_count = sensor_state.values.size();
    if (sensor_state.noise_bias.size() != value_count ||
        sensor_state.noise_random_walk.size() != value_count) {
        sensor_state.noise_bias.assign(value_count, 0.0);
        sensor_state.noise_random_walk.assign(value_count, 0.0);
        sensor_state.sample_count = 0;
    }

    const RealType white_stddev = std::max<RealType>(0.0, sensor_snapshot.noise_stddev);
    const RealType bias_mean = sensor_snapshot.has_noise_model
                                       ? sensor_snapshot.noise_bias_mean
                                       : 0.0;
    const RealType bias_stddev = sensor_snapshot.has_noise_model
                                         ? std::max<RealType>(0.0, sensor_snapshot.noise_bias_stddev)
                                         : 0.0;
    const RealType walk_stddev = sensor_snapshot.has_noise_model
                                         ? std::max<RealType>(0.0, sensor_snapshot.noise_random_walk_stddev)
                                         : 0.0;
    const RealType quantization = sensor_snapshot.has_noise_model
                                          ? std::max<RealType>(0.0, sensor_snapshot.noise_quantization_step)
                                          : 0.0;
    const RealType clip_min = sensor_snapshot.has_noise_model
                                      ? sensor_snapshot.noise_clip_min
                                      : -std::numeric_limits<RealType>::infinity();
    const RealType clip_max = sensor_snapshot.has_noise_model
                                      ? sensor_snapshot.noise_clip_max
                                      : std::numeric_limits<RealType>::infinity();
    RealType elapsed = timestamp - sensor_state.timestamp;
    if (sensor_state.sample_count == 0) {
        elapsed = 0.0;
    } else if (!std::isfinite(elapsed) || elapsed <= 0.0) {
        elapsed = sensor_snapshot.sensor_period > 0.0
                          ? sensor_snapshot.sensor_period
                          : settings_.fixed_time_step;
    }
    const RealType walk_scale = walk_stddev * std::sqrt(std::max<RealType>(0.0, elapsed));

    for (std::size_t channel_index = 0; channel_index < value_count; ++channel_index) {
        if (sensor_state.sample_count == 0) {
            sensor_state.noise_bias[channel_index] =
                    bias_mean + bias_stddev * NormalNoiseSample(SensorNoiseKey(
                                                sensor_snapshot,
                                                environment_index,
                                                0,
                                                channel_index,
                                                0));
        }
        if (walk_scale > 0.0) {
            sensor_state.noise_random_walk[channel_index] +=
                    walk_scale * NormalNoiseSample(SensorNoiseKey(
                                         sensor_snapshot,
                                         environment_index,
                                         sensor_state.sample_count,
                                         channel_index,
                                         1));
        }
        const RealType white_noise = white_stddev > 0.0
                                             ? white_stddev * NormalNoiseSample(SensorNoiseKey(
                                                                       sensor_snapshot,
                                                                       environment_index,
                                                                       sensor_state.sample_count,
                                                                       channel_index,
                                                                       2))
                                             : 0.0;
        RealType value = sensor_state.values[channel_index] +
                         sensor_state.noise_bias[channel_index] +
                         sensor_state.noise_random_walk[channel_index] +
                         white_noise;
        if (quantization > 0.0) {
            value = std::round(value / quantization) * quantization;
        }
        sensor_state.values[channel_index] = std::clamp(value, clip_min, clip_max);
    }
    ++sensor_state.sample_count;
}

void PhysicsWorld::UpdateSensorGlobalTransformsAndRaycastSensors(PhysicsSceneState& scene_state,
                                                                 RealType timestamp,
                                                                 std::size_t environment_index) {
    for (std::size_t robot_index = 0; robot_index < scene_state.robots.size(); ++robot_index) {
        if (robot_index >= scene_snapshot_.robots.size()) {
            continue;
        }

        PhysicsRobotState& robot_state = scene_state.robots[robot_index];
        const PhysicsRobotSnapshot& robot_snapshot = scene_snapshot_.robots[robot_index];
        for (std::size_t sensor_index = 0; sensor_index < robot_state.sensors.size(); ++sensor_index) {
            if (sensor_index >= robot_snapshot.sensors.size()) {
                continue;
            }

            PhysicsSensorState& sensor_state = robot_state.sensors[sensor_index];
            const PhysicsSensorSnapshot& sensor_snapshot = robot_snapshot.sensors[sensor_index];
            const PhysicsLinkState* link_state = FindLinkState(robot_state, sensor_snapshot.link_name);
            const Affine3 link_transform = link_state != nullptr
                                                   ? link_state->global_transform
                                                   : Affine3::Identity();
            UpdateRaycastSensorState(sensor_state, sensor_snapshot, link_transform, timestamp, environment_index);
        }
    }
    for (std::size_t sensor_index = 0; sensor_index < scene_state.loose_sensors.size(); ++sensor_index) {
        if (sensor_index >= scene_snapshot_.loose_sensors.size()) {
            continue;
        }
        UpdateRaycastSensorState(scene_state.loose_sensors[sensor_index],
                                 scene_snapshot_.loose_sensors[sensor_index],
                                 Affine3::Identity(),
                                 timestamp,
                                 environment_index);
    }
}

PhysicsJointState* PhysicsWorld::FindJointState(const std::string& robot_name,
                                                const std::string& joint_name) {
    return FindJointStateIn(scene_state_, robot_name, joint_name);
}

PhysicsJointState* PhysicsWorld::FindJointStateIn(PhysicsSceneState& scene_state,
                                                  const std::string& robot_name,
                                                  const std::string& joint_name) {
    for (PhysicsRobotState& robot_state : scene_state.robots) {
        if (robot_state.name != robot_name) {
            continue;
        }

        for (PhysicsJointState& joint_state : robot_state.joints) {
            if (joint_state.joint_name == joint_name) {
                return &joint_state;
            }
        }
    }

    return nullptr;
}

PhysicsLinkState* PhysicsWorld::FindMutableLinkState(const std::string& robot_name,
                                                     const std::string& link_name) {
    return FindMutableLinkStateIn(scene_state_, robot_name, link_name);
}

PhysicsLinkState* PhysicsWorld::FindMutableLinkStateIn(PhysicsSceneState& scene_state,
                                                       const std::string& robot_name,
                                                       const std::string& link_name) {
    for (PhysicsRobotState& robot_state : scene_state.robots) {
        if (robot_state.name != robot_name) {
            continue;
        }

        for (PhysicsLinkState& link_state : robot_state.links) {
            if (link_state.link_name == link_name) {
                return &link_state;
            }
        }
    }

    return nullptr;
}

bool PhysicsWorld::ResetJointStateIn(PhysicsSceneState& scene_state,
                                     const std::string& robot_name,
                                     const std::string& joint_name,
                                     RealType position,
                                     RealType velocity) {
    PhysicsJointState* joint_state = FindJointStateIn(scene_state, robot_name, joint_name);
    if (!joint_state) {
        SetLastError(fmt::format("Cannot reset state for missing joint '{}::{}'.", robot_name, joint_name));
        return false;
    }

    joint_state->position = position;
    joint_state->velocity = velocity;
    joint_state->effort = 0.0;
    joint_state->control_mode = PhysicsJointControlMode::Passive;
    joint_state->target_position = position;
    joint_state->target_velocity = 0.0;
    joint_state->target_effort = 0.0;
    last_error_.clear();
    return true;
}

bool PhysicsWorld::ResetLinkStateIn(PhysicsSceneState& scene_state,
                                    const std::string& robot_name,
                                    const std::string& link_name,
                                    const Vector3& position,
                                    const Quaternion& orientation,
                                    const Vector3& linear_velocity,
                                    const Vector3& angular_velocity) {
    PhysicsLinkState* link_state = FindMutableLinkStateIn(scene_state, robot_name, link_name);
    if (!link_state) {
        SetLastError(fmt::format("Cannot reset state for missing link '{}::{}'.", robot_name, link_name));
        return false;
    }

    Quaternion normalized_orientation = orientation;
    if (normalized_orientation.norm() <= CMP_EPSILON) {
        normalized_orientation = Quaternion::Identity();
    } else {
        normalized_orientation.normalize();
    }

    link_state->global_transform.translation() = position;
    link_state->global_transform.linear() = normalized_orientation.toRotationMatrix();
    link_state->linear_velocity = linear_velocity;
    link_state->angular_velocity = angular_velocity;
    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetJointControlIn(PhysicsSceneState& scene_state,
                                     const std::string& robot_name,
                                     const std::string& joint_name,
                                     PhysicsJointControlMode control_mode,
                                     RealType target) {
    PhysicsJointState* joint_state = FindJointStateIn(scene_state, robot_name, joint_name);
    if (!joint_state) {
        SetLastError(fmt::format("Cannot set control for missing joint '{}::{}'.", robot_name, joint_name));
        return false;
    }

    joint_state->control_mode = control_mode;
    switch (control_mode) {
        case PhysicsJointControlMode::Passive:
            joint_state->target_position = joint_state->position;
            joint_state->target_velocity = 0.0;
            joint_state->target_effort = 0.0;
            break;
        case PhysicsJointControlMode::Position:
            joint_state->target_position = target;
            break;
        case PhysicsJointControlMode::Velocity:
            joint_state->target_velocity = target;
            break;
        case PhysicsJointControlMode::Effort:
            joint_state->target_effort = target;
            break;
    }

    last_error_.clear();
    return true;
}

PhysicsSceneState PhysicsWorld::MakeSceneStateFromSnapshot() const {
    PhysicsSceneState scene_state;
    scene_state.robots.reserve(scene_snapshot_.robots.size());

    for (const PhysicsRobotSnapshot& robot_snapshot : scene_snapshot_.robots) {
        PhysicsRobotState robot_state;
        robot_state.name = robot_snapshot.name;
        robot_state.links.reserve(robot_snapshot.links.size());
        robot_state.joints.reserve(robot_snapshot.joints.size());

        for (const PhysicsLinkSnapshot& link_snapshot : robot_snapshot.links) {
            PhysicsLinkState link_state;
            link_state.robot_name = robot_snapshot.name;
            link_state.link_name = link_snapshot.name;
            link_state.role = link_snapshot.role;
            link_state.global_transform = link_snapshot.global_transform;
            robot_state.links.emplace_back(std::move(link_state));
            ++scene_state.total_link_count;
        }

        for (const PhysicsJointSnapshot& joint_snapshot : robot_snapshot.joints) {
            PhysicsJointState joint_state;
            joint_state.robot_name = robot_snapshot.name;
            joint_state.joint_name = joint_snapshot.name;
            joint_state.joint_type = joint_snapshot.joint_type;
            joint_state.position = joint_snapshot.joint_position;
            joint_state.target_position = joint_snapshot.joint_position;
            joint_state.control_mode = JointDriveModeToControlMode(joint_snapshot.drive_mode);
            robot_state.joints.emplace_back(std::move(joint_state));
            ++scene_state.total_joint_count;
        }

        for (const PhysicsSensorSnapshot& sensor_snapshot : robot_snapshot.sensors) {
            robot_state.sensors.emplace_back(MakeSensorStateFromSnapshot(sensor_snapshot, robot_snapshot.name));
            ++scene_state.total_sensor_count;
        }

        scene_state.robots.emplace_back(std::move(robot_state));
    }

    for (const PhysicsSensorSnapshot& sensor_snapshot : scene_snapshot_.loose_sensors) {
        scene_state.loose_sensors.emplace_back(MakeSensorStateFromSnapshot(sensor_snapshot));
        ++scene_state.total_sensor_count;
    }

    scene_state.deformables.reserve(scene_snapshot_.deformables.size());
    for (const PhysicsDeformableSnapshot& deformable_snapshot : scene_snapshot_.deformables) {
        PhysicsDeformableState deformable_state;
        deformable_state.stable_id = deformable_snapshot.stable_id;
        deformable_state.local_vertices = deformable_snapshot.vertices;
        deformable_state.local_velocities.assign(
                deformable_snapshot.vertices.size(), Vector3::Zero());
        scene_state.deformables.emplace_back(std::move(deformable_state));
        ++scene_state.total_deformable_count;
    }

    return scene_state;
}

PhysicsSceneTopology PhysicsWorld::MakeSceneTopologyFromSnapshot() const {
    PhysicsSceneTopology topology;
    topology.robots.reserve(scene_snapshot_.robots.size());

    for (std::size_t robot_index = 0; robot_index < scene_snapshot_.robots.size(); ++robot_index) {
        const PhysicsRobotSnapshot& robot_snapshot = scene_snapshot_.robots[robot_index];
        PhysicsRobotTopology robot_topology;
        robot_topology.index = robot_index;
        robot_topology.name = robot_snapshot.name;
        robot_topology.links.reserve(robot_snapshot.links.size());
        robot_topology.joints.reserve(robot_snapshot.joints.size());

        for (std::size_t link_index = 0; link_index < robot_snapshot.links.size(); ++link_index) {
            const PhysicsLinkSnapshot& link_snapshot = robot_snapshot.links[link_index];
            PhysicsLinkTopology link_topology;
            link_topology.index = link_index;
            link_topology.scene_index = topology.total_link_count++;
            link_topology.name = link_snapshot.name;
            link_topology.role = link_snapshot.role;
            robot_topology.links.emplace_back(std::move(link_topology));
        }

        const auto find_link_index = [&](const std::string& name) {
            if (name.empty()) {
                return kInvalidPhysicsTopologyIndex;
            }
            for (std::size_t link_index = 0; link_index < robot_topology.links.size(); ++link_index) {
                if (robot_topology.links[link_index].name == name) {
                    return link_index;
                }
            }
            return kInvalidPhysicsTopologyIndex;
        };

        for (std::size_t joint_index = 0; joint_index < robot_snapshot.joints.size(); ++joint_index) {
            const PhysicsJointSnapshot& joint_snapshot = robot_snapshot.joints[joint_index];
            PhysicsJointTopology joint_topology;
            joint_topology.index = joint_index;
            joint_topology.scene_index = topology.total_joint_count++;
            joint_topology.name = joint_snapshot.name;
            joint_topology.joint_type = joint_snapshot.joint_type;
            joint_topology.parent_link = joint_snapshot.parent_link;
            joint_topology.child_link = joint_snapshot.child_link;
            joint_topology.parent_link_index = find_link_index(joint_snapshot.parent_link);
            joint_topology.child_link_index = find_link_index(joint_snapshot.child_link);

            if (joint_topology.parent_link_index != kInvalidPhysicsTopologyIndex) {
                robot_topology.links[joint_topology.parent_link_index]
                        .outgoing_joint_indices.push_back(joint_index);
            }
            if (joint_topology.child_link_index != kInvalidPhysicsTopologyIndex) {
                robot_topology.links[joint_topology.child_link_index]
                        .incoming_joint_indices.push_back(joint_index);
            }
            robot_topology.joints.emplace_back(std::move(joint_topology));
        }

        topology.robots.emplace_back(std::move(robot_topology));
    }

    return topology;
}

void PhysicsWorld::ResetSceneStateFromSnapshot() {
    scene_state_ = MakeSceneStateFromSnapshot();
    UpdateSensorGlobalTransformsAndRaycastSensors(scene_state_, 0.0);
}

void PhysicsWorld::SetLastError(std::string error) {
    last_error_ = std::move(error);
}

} // namespace gobot

GOBOT_REGISTRATION {

    QuickEnumeration_<PhysicsBackendType>("PhysicsBackendType");
    QuickEnumeration_<PhysicsShapeType>("PhysicsShapeType");
    QuickEnumeration_<PhysicsSensorType>("PhysicsSensorType");
    QuickEnumeration_<PhysicsJointControlMode>("PhysicsJointControlMode");
    QuickEnumeration_<PhysicsSolverType>("PhysicsSolverType");
    QuickEnumeration_<PhysicsIntegratorType>("PhysicsIntegratorType");
    QuickEnumeration_<PhysicsFrictionConeType>("PhysicsFrictionConeType");
    QuickEnumeration_<PhysicsJacobianType>("PhysicsJacobianType");
    QuickEnumeration_<SuperDexExecutionMode>("SuperDexExecutionMode");
    QuickEnumeration_<SuperDexLinearSolver>("SuperDexLinearSolver");
    QuickEnumeration_<PhysicsSolverConvergenceStatus>("PhysicsSolverConvergenceStatus");

    Class_<PhysicsBackendInfo>("PhysicsBackendInfo")
            .constructor()
            .property("type", &PhysicsBackendInfo::type)
            .property("name", &PhysicsBackendInfo::name)
            .property("available", &PhysicsBackendInfo::available)
            .property("cpu", &PhysicsBackendInfo::cpu)
            .property("gpu", &PhysicsBackendInfo::gpu)
            .property("robotics_focused", &PhysicsBackendInfo::robotics_focused)
            .property("status", &PhysicsBackendInfo::status);

    Class_<MuJoCoSolverSettings>("MuJoCoSolverSettings")
            .constructor()
            .property("solver", &MuJoCoSolverSettings::solver)
            .property("integrator", &MuJoCoSolverSettings::integrator)
            .property("cone", &MuJoCoSolverSettings::cone)
            .property("jacobian", &MuJoCoSolverSettings::jacobian)
            .property("iterations", &MuJoCoSolverSettings::iterations)
            .property("line_search_iterations", &MuJoCoSolverSettings::line_search_iterations)
            .property("no_slip_iterations", &MuJoCoSolverSettings::no_slip_iterations)
            .property("convex_collision_iterations", &MuJoCoSolverSettings::convex_collision_iterations)
            .property("tolerance", &MuJoCoSolverSettings::tolerance)
            .property("line_search_tolerance", &MuJoCoSolverSettings::line_search_tolerance)
            .property("no_slip_tolerance", &MuJoCoSolverSettings::no_slip_tolerance)
            .property("convex_collision_tolerance", &MuJoCoSolverSettings::convex_collision_tolerance)
            .property("impedance_ratio", &MuJoCoSolverSettings::impedance_ratio);

    Class_<PhysicsWorldSettings>("PhysicsWorldSettings")
            .constructor()
            .property("gravity", &PhysicsWorldSettings::gravity)
            .property("fixed_time_step", &PhysicsWorldSettings::fixed_time_step)
            .property("default_joint_gains", &PhysicsWorldSettings::default_joint_gains)
            .property("mujoco_solver", &PhysicsWorldSettings::mujoco_solver)
            .property("superdex_solver", &PhysicsWorldSettings::superdex_solver)
            .property("debug_draw_contacts", &PhysicsWorldSettings::debug_draw_contacts)
            .property("debug_draw_contact_forces", &PhysicsWorldSettings::debug_draw_contact_forces)
            .property("debug_contact_force_scale", &PhysicsWorldSettings::debug_contact_force_scale)
            .property("debug_contact_force_max_length", &PhysicsWorldSettings::debug_contact_force_max_length);

    Class_<SuperDexSolverSettings>("SuperDexSolverSettings")
            .constructor()
            .property("execution_mode", &SuperDexSolverSettings::execution_mode)
            .property("linear_solver", &SuperDexSolverSettings::linear_solver)
            .property("newton_iterations", &SuperDexSolverSettings::newton_iterations)
            .property("line_search_iterations", &SuperDexSolverSettings::line_search_iterations)
            .property("linear_iterations", &SuperDexSolverSettings::linear_iterations)
            .property("substeps", &SuperDexSolverSettings::substeps)
            .property("record_deformable_contact_forces",
                      &SuperDexSolverSettings::record_deformable_contact_forces)
            .property("record_solver_timings",
                      &SuperDexSolverSettings::record_solver_timings);

    Class_<PhysicsWorld>("PhysicsWorld")
            .method("is_available", &PhysicsWorld::IsAvailable)
            .method("get_last_error", &PhysicsWorld::GetLastError)
            .method("reset", &PhysicsWorld::Reset)
            .method("step", &PhysicsWorld::Step)
            .method("reset_link_state", &PhysicsWorld::ResetLinkState)
            .method("set_joint_control", &PhysicsWorld::SetJointControl);

    gobot::Type::register_wrapper_converter_for_base_classes<Ref<PhysicsWorld>, Ref<RefCounted>>();

};
