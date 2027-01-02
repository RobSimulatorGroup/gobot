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
#include <optional>

#include "gobot/physics/physics_sensor_utils.hpp"
#include "physics_world_internal.hpp"

namespace gobot {
namespace {

using physics_detail::FindLinkState;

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
                                            std::size_t environment_index,
                                            std::uint64_t sample_tick,
                                            bool force_resample) {
    sensor_state.global_transform = parent_transform * sensor_snapshot.local_transform;

    if (!IsRaycastSensorType(sensor_state.type) || !sensor_state.enabled) {
        return;
    }
    if (sensor_snapshot.sample_offsets.empty()) {
        return;
    }
    const bool reduce_values = IsTerrainHeightSensorType(sensor_state.type) &&
                               sensor_snapshot.reduction_mode != RayReductionMode::None;
    const std::size_t value_count = reduce_values ? 1 : sensor_snapshot.sample_offsets.size();
    if (value_count == 0) {
        return;
    }
    if (!ShouldSampleSensor(sensor_state, sensor_snapshot, timestamp, force_resample)) {
        return;
    }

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
    sensor_state.sample_time_s = timestamp;
    sensor_state.sample_tick = sample_tick;
    sensor_state.valid = true;
    sensor_state.timing_domain = PhysicsSensorTimingDomain::CurrentState;
    sensor_state.state_time_s = timestamp;
    sensor_state.dynamics_interval_start_time_s = timestamp;
    sensor_state.dynamics_interval_end_time_s = timestamp;
}

bool PhysicsWorld::ShouldSampleSensor(const PhysicsSensorState& sensor_state,
                                      const PhysicsSensorSnapshot& sensor_snapshot,
                                      RealType timestamp,
                                      bool force_resample) const {
    if (!std::isfinite(timestamp)) {
        return false;
    }
    if (sensor_state.sample_count == 0 || force_resample) {
        return true;
    }
    if (timestamp <= sensor_state.timestamp) {
        return false;
    }
    if (sensor_snapshot.sensor_period <= 0.0) {
        return true;
    }
    const RealType period = sensor_snapshot.sensor_period;
    const RealType scale = std::max<RealType>(
            period,
            std::max(std::abs(timestamp), std::abs(sensor_state.timestamp)));
    const RealType eps = std::min<RealType>(
            period * static_cast<RealType>(1.0e-6),
            std::max<RealType>(static_cast<RealType>(1.0e-12),
                               scale * static_cast<RealType>(1.0e-9)));
    const RealType current_bucket = std::floor((timestamp + eps) / period);
    const RealType previous_bucket = std::floor((sensor_state.timestamp + eps) / period);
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
    RealType elapsed = 0.0;
    if (sensor_state.sample_count > 0 &&
        std::isfinite(timestamp) &&
        std::isfinite(sensor_state.timestamp)) {
        elapsed = std::max<RealType>(0.0, timestamp - sensor_state.timestamp);
    }
    const RealType walk_scale = walk_stddev * std::sqrt(elapsed);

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
                                                                 std::size_t environment_index,
                                                                 bool force_resample) {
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
            UpdateRaycastSensorState(sensor_state,
                                     sensor_snapshot,
                                     link_transform,
                                     timestamp,
                                     environment_index,
                                     scene_state.physics_tick,
                                     force_resample);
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
                                 environment_index,
                                 scene_state.physics_tick,
                                 force_resample);
    }
}

} // namespace gobot
