#pragma once

#include "planning_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace gobot::planning {

struct LinkSphere {
    int body_id = -1;
    int shape_id = -1;       // source WorldShape index (-1 if user-provided custom sphere)
    int ref_shape_id = -1;   // any WorldShape index on same body_id for fast frame reuse (-1 if none)
    std::string link_key;    // canonical "robot::link" or "::attached_obj"
    std::string shape_name;  // diagnostic display label
    Vec3 local_center = Vec3::Zero();       // center in body_id frame
    Vec3 ref_shape_center = Vec3::Zero();   // center in ref_shape_id frame (valid when ref_shape_id >= 0)
    double radius = 0.0;
    double body_reach_radius = 0.0;         // ||local_center||_2 for exact kinematic-chain Lipschitz bound
    int layer = 1;
    int mask = 1;
};

struct CustomLinkSpheres {
    std::vector<std::pair<Vec3, double>> spheres;
    int layer = 1;
    int mask = 1;
};

namespace esdf_detail {

constexpr int64_t kMaxVoxelCount = 100'000'000LL;  // ~400 MB float safety cap

// Generate conservative enclosing spheres in shape-local coordinates for any supported CollisionShape.
std::vector<std::pair<Vec3, double>> generate_shape_sphere_cover(
    const CollisionShape& sh, int max_spheres = 12);

}  // namespace esdf_detail

// Immutable 3D Euclidean Signed Distance Field on a uniform axis-aligned voxel grid.
// Voxel (ix, iy, iz) spans [origin + (ix, iy, iz) * resolution, origin + (ix+1, iy+1, iz+1) * resolution]
// with voxel center at origin + (ix + 0.5, iy + 0.5, iz + 0.5) * resolution.
// Positive distances lie in free space; negative distances lie inside obstacles.
struct VoxelESDF {
    Vec3 origin = Vec3::Zero();
    double resolution = 0.05;
    double inv_resolution = 20.0;
    int nx = 0;
    int ny = 0;
    int nz = 0;
    int collision_layer = 1;
    int collision_mask = 1;
    bool is_empty = true;          // true when built from empty occupancy/point cloud (distance = +inf)
    double lipschitz_bound = 1.0;  // certified global Lipschitz constant |f(p1)-f(p0)| <= L * ||p1-p0||
    bool from_occupancy = false;
    double inflation_radius = 0.0;
    double max_distance = std::numeric_limits<double>::infinity();
    double min_value = std::numeric_limits<double>::infinity();
    std::vector<float> sdf;        // C-order [ix * ny * nz + iy * nz + iz]

    bool valid() const {
        return resolution > 0.0 && nx > 0 && ny > 0 && nz > 0 &&
               sdf.size() == static_cast<size_t>(static_cast<int64_t>(nx) * ny * nz);
    }

    Vec3 bounds_min() const { return origin; }
    Vec3 bounds_max() const {
        return origin + Vec3(static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)) * resolution;
    }

    inline double at_grid(int ix, int iy, int iz) const {
        const size_t idx = static_cast<size_t>((static_cast<int64_t>(ix) * ny + iy) * nz + iz);
        return static_cast<double>(sdf[idx]);
    }

    // Bound the gradient norm of the trilinear interpolant and its exterior extension.
    void finalize_lipschitz();

    // Apply inflation and truncation after interpolation and exterior extension.
    double query(const Vec3& p, Vec3* grad = nullptr, bool fallback_zero_grad = false) const;

    // Lower bound on free-space clearance to the occupied cubes or the supplied field's zero set.
    double collision_distance(const Vec3& p, Vec3* grad = nullptr, bool fallback_zero_grad = false) const;

private:
    double truncate(double value, Vec3* grad) const;
    double interpolate(const Vec3& p, Vec3* out_grad, bool fallback_zero_grad) const;

public:
    // Build a signed 3D ESDF from a binary occupancy grid [nx, ny, nz] (non-zero = occupied).
    // Free voxel center:     sdf =  d_out - 0.5 * resolution - inflation_radius
    // Occupied voxel center: sdf = -(d_in - 0.5 * resolution) - inflation_radius
    // Treats the exterior of the grid as free space so boundary occupied voxels have exact face depth -0.5*h.
    static std::shared_ptr<VoxelESDF> from_occupancy_grid(
        const uint8_t* occupied, int nx, int ny, int nz,
        const Vec3& origin, double resolution,
        double max_distance = std::numeric_limits<double>::infinity(),
        double inflation_radius = 0.0,
        int collision_layer = 1, int collision_mask = 1);

    // Voxelize a 3D point cloud and build its center-sampled distance field [num_points, 3].
    static std::shared_ptr<VoxelESDF> from_point_cloud(
        const double* points_xyz, int64_t num_points, double resolution,
        const std::optional<Vec3>& origin_opt = std::nullopt,
        const std::optional<std::array<int, 3>>& shape_opt = std::nullopt,
        double padding = 0.2,
        double point_radius = 0.0,
        double max_distance = std::numeric_limits<double>::infinity(),
        int collision_layer = 1, int collision_mask = 1);

    // Build an immutable VoxelESDF directly from a precomputed signed distance array [nx, ny, nz].
    static std::shared_ptr<VoxelESDF> from_esdf_array(
        const double* values, int nx, int ny, int nz,
        const Vec3& origin, double resolution,
        int collision_layer = 1, int collision_mask = 1);
};

std::size_t gobot_planning_voxel_esdf_size() noexcept;
std::size_t gobot_planning_voxel_esdf_align() noexcept;

}  // namespace gobot::planning
