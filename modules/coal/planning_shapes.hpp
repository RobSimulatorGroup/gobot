#pragma once

#include "planning_types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gobot::planning {

std::shared_ptr<CollisionShape> make_box_shape(const std::string& label, const Vec3& size);
std::shared_ptr<CollisionShape> make_sphere_shape(const std::string& label, double radius);
std::shared_ptr<CollisionShape> make_cylinder_shape(const std::string& label, double radius, double height);
std::shared_ptr<CollisionShape> make_capsule_shape(const std::string& label, double radius, double height);
std::shared_ptr<CollisionShape> make_plane_shape(const std::string& label);

// Build a mesh CollisionShape matching Python world.py:_prepare_mesh_spec semantics:
// - builds exact BVHModel<OBBRSS> as `original`
// - SVD degeneracy check: collinear -> throws, coplanar -> exact 2D convex hull,
//   full-rank 3D -> exact 3D convex hull (never silently falls back to a bloated OBB).
std::shared_ptr<CollisionShape> make_mesh_shape(const std::string& label,
                                                const std::vector<Vec3>& vertices,
                                                const std::vector<uint32_t>& indices_in);

}  // namespace gobot::planning
