/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/core/constraint_impedance.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <Eigen/SVD>
#include <fmt/format.h>

#include "gobot/core/registration.hpp"
#include "gobot/core/math/mesh_validation.hpp"
#include "gobot/scene/attachment_pad_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/deformable_body_3d.hpp"
#include "gobot/scene/deformable_attachment_3d.hpp"
#include "gobot/scene/tactile_sensor_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/physics_coupling.hpp"
#include "gobot/scene/physics_settings.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/capsule_shape_3d.hpp"
#include "gobot/scene/resources/convex_mesh_shape_3d.hpp"
#include "gobot/scene/resources/triangle_mesh_shape_3d.hpp"
#include "gobot/scene/resources/cylinder_shape_3d.hpp"
#include "gobot/scene/resources/sphere_shape_3d.hpp"
#include "gobot/scene/resources/plane_shape_3d.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_identity.hpp"
#include "gobot/scene/sensor_3d.hpp"
#include "gobot/scene/terrain_3d.hpp"

namespace gobot {
namespace {

struct CaptureError : std::runtime_error {
    std::string path;
    CaptureError(std::string path, std::string message)
        : std::runtime_error(std::move(message)), path(std::move(path)) {}
};

const Node* ResolveNodePath(const Node& source, const NodePath& path) {
    if (path.IsEmpty() || path.GetSubNameCount() != 0) {
        return nullptr;
    }
    const Node* current = &source;
    std::size_t name_index = 0;
    const std::vector<std::string> names = path.GetNames();
    if (path.IsAbsolute()) {
        while (current->GetParent() != nullptr) {
            current = current->GetParent();
        }
        if (!names.empty() && names.front() == current->GetName()) {
            name_index = 1;
        }
    }
    for (; name_index < names.size(); ++name_index) {
        const std::string& name = names[name_index];
        if (name == ".") {
            continue;
        }
        if (name == "..") {
            current = current->GetParent();
            if (current == nullptr) {
                return nullptr;
            }
            continue;
        }
        const Node* child = nullptr;
        for (std::size_t index = 0; index < current->GetChildCount(); ++index) {
            const Node* candidate = current->GetChild(static_cast<int>(index));
            if (candidate->GetName() == name) {
                child = candidate;
                break;
            }
        }
        if (child == nullptr) {
            return nullptr;
        }
        current = child;
    }
    return current;
}

PhysicsMaterialSnapshot CapturePhysicsMaterial(const Ref<PhysicsMaterial3D>& material) {
    PhysicsMaterialSnapshot snapshot;
    if (!material.IsValid()) {
        return snapshot;
    }
    snapshot.sliding_friction = material->GetSlidingFriction();
    snapshot.torsional_friction = material->GetTorsionalFriction();
    snapshot.rolling_friction = material->GetRollingFriction();
    snapshot.restitution = material->GetRestitution();
    snapshot.contact_compliance = material->GetContactCompliance();
    snapshot.contact_damping = material->GetContactDamping();
    snapshot.contact_friction_mode = material->GetContactFrictionMode();
    snapshot.contact_priority = material->GetContactPriority();
    snapshot.contact_impedance = material->GetContactImpedance();
    return snapshot;
}

Affine3 ResolveNodeGlobalTransform(const Node3D* node, const Affine3& parent_global_transform) {
    if (node == nullptr) {
        return parent_global_transform;
    }
    return node->IsInsideTree() ? node->GetGlobalTransform() : parent_global_transform * node->GetTransform();
}

// Absorb only float32 serialization / chaining rounding noise on rigid-body frames
// (1 ULP of float32 scale = 1.192e-7 => |M^T M - I| ~ 2.38e-7, |det(M) - 1| ~ 3.58e-7)
// via exact SO(3) polar projection (SVD). Already-exact double SO(3) matrices (<= 1e-14)
// pass through unchanged; genuine non-unit scales (> 1e-5, e.g. Terrain3D, DeformableBody3D,
// or user-authored scaling/mirroring) are left untouched so scalable nodes keep their scale
// and rigid-body validators fail closed.
constexpr double kExactRigidOrthoTolerance = 1.0e-14;
constexpr double kNearUnitRigidOrthoTolerance = 1.0e-5;

bool PreserveArbitraryScaleForCompile(const Node* node) {
    return Object::PointerCastTo<Terrain3D>(node) != nullptr ||
           Object::PointerCastTo<DeformableBody3D>(node) != nullptr;
}

Affine3 CanonicalizeNearUnitRigidTransform(const Affine3& transform) {
    // Only canonicalize in double-precision builds: a float32 Matrix3f cannot represent SO(3)
    // tighter than ~FLT_EPSILON (1.19e-7), so clean unit-scale rotated chains naturally have
    // |M^T M - I| ~ 1e-7..1e-6 >> 1e-14, and casting a double polar projection back to float32
    // cannot eliminate float32 quantization—it only perturbs clean f32 kinematic chains by 1-3 ULP.
    if constexpr (sizeof(RealType) < sizeof(double)) {
        return transform;
    }
    const Eigen::Matrix3d linear = transform.linear().cast<double>();
    if (!linear.allFinite()) {
        return transform;
    }
    const double det = linear.determinant();
    if (!std::isfinite(det) || det <= 0.0) {
        return transform;
    }
    const double ortho_err =
            (linear.transpose() * linear - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
    const double det_err = std::abs(det - 1.0);
    if (!std::isfinite(ortho_err) || !std::isfinite(det_err)) {
        return transform;
    }
    if (ortho_err <= kExactRigidOrthoTolerance && det_err <= kExactRigidOrthoTolerance) {
        return transform;
    }
    if (ortho_err > kNearUnitRigidOrthoTolerance || det_err > kNearUnitRigidOrthoTolerance) {
        return transform;
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(linear, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d rotation = svd.matrixU() * svd.matrixV().transpose();
    if (rotation.determinant() < 0.0) {
        Eigen::Matrix3d u = svd.matrixU();
        u.col(2) *= -1.0;
        rotation = u * svd.matrixV().transpose();
    }
    if (!rotation.allFinite()) {
        return transform;
    }
    Affine3 canonical = transform;
    canonical.linear() = rotation.cast<RealType>();
    return canonical;
}

// Physics compilation must always use authored assembly transforms, never
// RobotMode::Motion editor preview deltas baked into live Node3D transforms.
Affine3 ResolveNodeLocalTransformForCompile(const Node3D* node) {
    if (node == nullptr) {
        return Affine3::Identity();
    }
    if (const auto* parent_joint = Object::PointerCastTo<Joint3D>(node->GetParent());
        parent_joint != nullptr && parent_joint->IsMotionModeEnabled()) {
        Affine3 assembly_local = Affine3::Identity();
        if (parent_joint->GetAssemblyChildTransform(node, &assembly_local)) {
            return assembly_local;
        }
    }
    return node->GetTransform();
}

Affine3 ResolveParentGlobalTransformForCompile(const Node* node) {
    if (node == nullptr || !node->IsInsideTree()) {
        return Affine3::Identity();
    }
    std::vector<const Node3D*> ancestors;
    for (const Node* cursor = node->GetParent(); cursor != nullptr; cursor = cursor->GetParent()) {
        if (const auto* node_3d = Object::PointerCastTo<Node3D>(cursor)) {
            ancestors.push_back(node_3d);
        }
    }
    Affine3 transform = Affine3::Identity();
    for (auto it = ancestors.rbegin(); it != ancestors.rend(); ++it) {
        const Node3D* ancestor = *it;
        const bool preserve_scale = PreserveArbitraryScaleForCompile(ancestor);
        const Affine3 local = preserve_scale
                ? ResolveNodeLocalTransformForCompile(ancestor)
                : CanonicalizeNearUnitRigidTransform(ResolveNodeLocalTransformForCompile(ancestor));
        transform = transform * local;
        if (!preserve_scale) {
            transform = CanonicalizeNearUnitRigidTransform(transform);
        }
    }
    return transform;
}

bool HasVisualMeshDescendant(const Node* node, const Node* root_node) {
    if (node == nullptr) {
        return false;
    }
    if (node != root_node && Object::PointerCastTo<Link3D>(node) != nullptr) {
        return false;
    }
    if (const auto* mesh_instance = Object::PointerCastTo<MeshInstance3D>(node)) {
        return mesh_instance->GetMesh().IsValid();
    }
    for (std::size_t index = 0; index < node->GetChildCount(); ++index) {
        if (HasVisualMeshDescendant(node->GetChild(static_cast<int>(index)), root_node)) {
            return true;
        }
    }
    return false;
}

bool HasCollisionShapeDescendant(const Node* node, const Node* root_node) {
    if (node == nullptr) {
        return false;
    }
    if (node != root_node && Object::PointerCastTo<Link3D>(node) != nullptr) {
        return false;
    }
    if (Object::PointerCastTo<CollisionShape3D>(node) != nullptr) {
        return true;
    }
    for (std::size_t index = 0; index < node->GetChildCount(); ++index) {
        if (HasCollisionShapeDescendant(node->GetChild(static_cast<int>(index)), root_node)) {
            return true;
        }
    }
    return false;
}

bool IsImplicitVirtualRootLink(const Link3D* link,
                               std::string_view scoped_link_name,
                               const std::vector<PhysicsJointSnapshot>& joints,
                               std::size_t joint_begin = 0) {
    if (link == nullptr || link->GetRole() == LinkRole::VirtualRoot) {
        return link != nullptr;
    }

    const bool has_inertial = link->HasInertial() ||
                              link->GetMass() > 0.0 ||
                              !link->GetInertiaDiagonal().isZero(CMP_EPSILON) ||
                              !link->GetInertiaOffDiagonal().isZero(CMP_EPSILON);
    if (has_inertial) {
        return false;
    }
    for (std::size_t idx = joint_begin; idx < joints.size(); ++idx) {
        if (joints[idx].child_link == scoped_link_name) {
            return false;
        }
    }
    if (HasCollisionShapeDescendant(link, link)) {
        return false;
    }
    return !HasVisualMeshDescendant(link, link);
}

std::string ScopeIdentifier(const std::string& scope_prefix, const std::string& name) {
    if (name.empty() || scope_prefix.empty()) {
        return name;
    }
    return scope_prefix + name;
}

void ExpandXYBounds(const Vector3& point, Vector2* xy_min, Vector2* xy_max, bool* initialized) {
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
    const RealType half_x = heightfield->size.x() * 0.5;
    const RealType half_y = heightfield->size.y() * 0.5;
    RealType z_min = heightfield->z_offset;
    RealType z_max = heightfield->z_offset;
    if (!heightfield->heights.empty()) {
        const auto [min_it, max_it] =
                std::minmax_element(heightfield->heights.begin(), heightfield->heights.end());
        z_min = *min_it + heightfield->z_offset;
        z_max = *max_it + heightfield->z_offset;
    }
    bool initialized = false;
    for (int x_sign : {-1, 1}) {
        for (int y_sign : {-1, 1}) {
            for (RealType z_value : {z_min, z_max}) {
                ExpandXYBounds(heightfield->global_transform *
                                       Vector3(static_cast<RealType>(x_sign) * half_x,
                                               static_cast<RealType>(y_sign) * half_y,
                                               z_value),
                               &heightfield->xy_min,
                               &heightfield->xy_max,
                               &initialized);
            }
        }
    }
    heightfield->has_xy_bounds = initialized;
}

void SetMeshPatchXYBounds(PhysicsTerrainMeshPatchSnapshot* mesh_patch) {
    bool initialized = false;
    for (const Vector3& vertex : mesh_patch->vertices) {
        ExpandXYBounds(mesh_patch->global_transform * vertex,
                       &mesh_patch->xy_min,
                       &mesh_patch->xy_max,
                       &initialized);
    }
    mesh_patch->has_xy_bounds = initialized;
}

PhysicsShapeSnapshot CaptureShapeSnapshot(const CollisionShape3D* collision_shape,
                                          const Affine3& global_transform) {
    PhysicsShapeSnapshot snapshot;
    snapshot.name = collision_shape->GetName();
    snapshot.scene_path = CanonicalScenePath(collision_shape);
    snapshot.global_transform = global_transform;
    snapshot.disabled = collision_shape->IsDisabled();
    snapshot.material = CapturePhysicsMaterial(collision_shape->GetPhysicsMaterial());
    snapshot.collision_layer = collision_shape->GetCollisionLayer();
    snapshot.collision_mask = collision_shape->GetCollisionMask();
    snapshot.contact_offset = collision_shape->GetContactOffset();
    snapshot.rest_offset = collision_shape->GetRestOffset();

    const Ref<Shape3D>& shape = collision_shape->GetShape();
    if (!shape.IsValid()) {
        return snapshot;
    }
    if (dynamic_pointer_cast<PlaneShape3D>(shape).IsValid()) {
        snapshot.type = PhysicsShapeType::Plane;
    } else if (const auto box = dynamic_pointer_cast<BoxShape3D>(shape)) {
        snapshot.type = PhysicsShapeType::Box;
        snapshot.box_size = box->GetSize();
    } else if (const auto sphere = dynamic_pointer_cast<SphereShape3D>(shape)) {
        snapshot.type = PhysicsShapeType::Sphere;
        snapshot.radius = sphere->GetRadius();
    } else if (const auto capsule = dynamic_pointer_cast<CapsuleShape3D>(shape)) {
        snapshot.type = PhysicsShapeType::Capsule;
        snapshot.radius = capsule->GetRadius();
        snapshot.height = capsule->GetHeight();
    } else if (const auto cylinder = dynamic_pointer_cast<CylinderShape3D>(shape)) {
        snapshot.type = PhysicsShapeType::Cylinder;
        snapshot.radius = cylinder->GetRadius();
        snapshot.height = cylinder->GetHeight();
    } else if (dynamic_pointer_cast<ConvexMeshShape3D>(shape).IsValid() ||
               dynamic_pointer_cast<TriangleMeshShape3D>(shape).IsValid()) {
        const auto convex = dynamic_pointer_cast<ConvexMeshShape3D>(shape);
        snapshot.convex = convex.IsValid();
        const Ref<Mesh>& mesh = snapshot.convex ? convex->GetMesh() :
                dynamic_pointer_cast<TriangleMeshShape3D>(shape)->GetMesh();
        const std::shared_ptr<const MeshGeometry> geometry =
                mesh.IsValid() ? mesh->GetGeometry() : nullptr;
        if (!geometry) {
            return snapshot;
        }

        snapshot.type = PhysicsShapeType::Mesh;
        for (const MeshSurfaceGeometry& surface : geometry->surfaces) {
            if (surface.vertices.empty()) continue;
            if (snapshot.vertices.size() + surface.vertices.size() >
                std::numeric_limits<std::uint32_t>::max()) {
                throw CaptureError(snapshot.scene_path, "collision mesh has too many vertices");
            }
            const auto vertex_offset = static_cast<std::uint32_t>(snapshot.vertices.size());
            if ((surface.indices.empty() ? surface.vertices.size() : surface.indices.size()) % 3 != 0) {
                throw CaptureError(snapshot.scene_path, "collision mesh must contain complete triangles");
            }
            snapshot.vertices.insert(snapshot.vertices.end(), surface.vertices.begin(), surface.vertices.end());
            if (surface.indices.empty()) {
                for (std::uint32_t index = 0; index < surface.vertices.size(); ++index)
                    snapshot.indices.push_back(vertex_offset + index);
            } else {
                for (const auto index : surface.indices) {
                    if (index >= surface.vertices.size())
                        throw CaptureError(snapshot.scene_path, "collision mesh has an out-of-range index");
                    snapshot.indices.push_back(vertex_offset + index);
                }
            }
        }
        std::string error;
        if (!ValidateTriangleMesh(snapshot.vertices, snapshot.indices, &error, false))
            throw CaptureError(snapshot.scene_path, std::move(error));
    }
    return snapshot;
}

std::vector<std::string> ChannelNamesForSensorType(PhysicsSensorType type) {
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

PhysicsSensorSnapshot CaptureSensorSnapshot(const Sensor3D* sensor,
                                            const std::string& link_name,
                                            const Affine3& global_transform) {
    PhysicsSensorSnapshot snapshot;
    snapshot.name = sensor->GetName();
    snapshot.scene_path = CanonicalScenePath(sensor);
    snapshot.link_name = link_name;
    snapshot.global_transform = global_transform;
    snapshot.local_transform = CanonicalizeNearUnitRigidTransform(ResolveNodeLocalTransformForCompile(sensor));
    snapshot.enabled = sensor->IsEnabled();
    snapshot.sensor_period = sensor->GetSensorPeriod();
    snapshot.noise_stddev = sensor->GetNoiseStddev();
    if (const Ref<SensorNoiseModel>& noise_model = sensor->GetNoiseModel();
        noise_model.IsValid()) {
        snapshot.has_noise_model = true;
        snapshot.noise_stddev = noise_model->GetWhiteNoiseStddev();
        snapshot.noise_bias_mean = noise_model->GetBiasMean();
        snapshot.noise_bias_stddev = noise_model->GetBiasStddev();
        snapshot.noise_random_walk_stddev = noise_model->GetRandomWalkStddev();
        snapshot.noise_quantization_step = noise_model->GetQuantizationStep();
        snapshot.noise_clip_min = noise_model->GetClipMin();
        snapshot.noise_clip_max = noise_model->GetClipMax();
        snapshot.noise_seed_offset = noise_model->GetSeedOffset();
    }
    snapshot.visualize_debug = sensor->ShouldVisualizeDebug();
    snapshot.visible = sensor->IsInsideTree() ? sensor->IsVisibleInTree() : sensor->IsVisible();
    snapshot.debug_marker_radius = sensor->GetDebugMarkerRadius();

    if (Object::PointerCastTo<IMUSensor3D>(sensor) != nullptr) {
        snapshot.type = PhysicsSensorType::IMU;
    } else if (Object::PointerCastTo<AngularMomentumSensor3D>(sensor) != nullptr) {
        snapshot.type = PhysicsSensorType::AngularMomentum;
    } else if (const auto* contact_sensor = Object::PointerCastTo<ContactSensor3D>(sensor)) {
        snapshot.type = PhysicsSensorType::Contact;
        snapshot.radius = contact_sensor->GetRadius();
        snapshot.min_threshold = contact_sensor->GetMinThreshold();
        snapshot.max_threshold = contact_sensor->GetMaxThreshold();
    } else if (const auto* height_scanner = Object::PointerCastTo<HeightScanner3D>(sensor)) {
        snapshot.type = PhysicsSensorType::HeightScanner;
        snapshot.sample_offsets = height_scanner->GetResolvedSampleOffsets();
        snapshot.ray_direction = height_scanner->GetRayDirection();
        snapshot.ray_direction_world_space = height_scanner->IsRayDirectionWorldSpace();
        snapshot.max_distance = height_scanner->GetMaxDistance();
        snapshot.reduction_mode = height_scanner->GetReductionMode();
        snapshot.pattern_mode = height_scanner->GetPatternMode();
        snapshot.grid_size = height_scanner->GetGridSize();
        snapshot.grid_resolution = height_scanner->GetGridResolution();
        snapshot.ray_alignment = height_scanner->GetRayAlignment();
    } else if (const auto* terrain_height = Object::PointerCastTo<TerrainHeightSensor3D>(sensor)) {
        snapshot.type = PhysicsSensorType::TerrainHeight;
        snapshot.sample_offsets = terrain_height->GetResolvedSampleOffsets();
        snapshot.ray_direction = terrain_height->GetRayDirection();
        snapshot.ray_direction_world_space = terrain_height->IsRayDirectionWorldSpace();
        snapshot.max_distance = terrain_height->GetMaxDistance();
        snapshot.reduction_mode = terrain_height->GetReductionMode();
        snapshot.pattern_mode = terrain_height->GetPatternMode();
        snapshot.grid_size = terrain_height->GetGridSize();
        snapshot.grid_resolution = terrain_height->GetGridResolution();
        snapshot.ray_alignment = terrain_height->GetRayAlignment();
    } else if (const auto* raycast = Object::PointerCastTo<RayCastSensor3D>(sensor)) {
        snapshot.type = PhysicsSensorType::RayCast;
        snapshot.sample_offsets = raycast->GetResolvedSampleOffsets();
        snapshot.ray_direction = raycast->GetRayDirection();
        snapshot.ray_direction_world_space = raycast->IsRayDirectionWorldSpace();
        snapshot.max_distance = raycast->GetMaxDistance();
        snapshot.pattern_mode = raycast->GetPatternMode();
        snapshot.grid_size = raycast->GetGridSize();
        snapshot.grid_resolution = raycast->GetGridResolution();
        snapshot.ray_alignment = raycast->GetRayAlignment();
    }

    if (const auto* tactile = Object::PointerCastTo<TactileSensor3D>(sensor)) {
        PhysicsTactileSnapshot data;
        data.collision_layer = tactile->GetCollisionLayer();
        data.collision_mask = tactile->GetCollisionMask();
        if (const auto& mesh = tactile->GetGelMesh(); mesh.IsValid()) {
            data.gel_vertices = mesh->GetVertices();
            data.gel_tetrahedra = mesh->GetTetrahedra();
            data.gel_surface_triangles = mesh->GetResolvedSurfaceTriangles();
        }
        if (const auto& config = tactile->GetConfig(); config.IsValid()) {
            data.parameters = config->GetParameters();
            if (config->GetOpticalCalibration().IsValid())
                data.optical_calibration = config->GetOpticalCalibration()->GetData();
        }
        for (const Node* ancestor = sensor->GetParent(); ancestor; ancestor = ancestor->GetParent()) {
            if (const auto* link = Object::PointerCastTo<Link3D>(ancestor)) {
                data.attachment_link_path = CanonicalScenePath(link);
                break;
            }
        }
        snapshot.tactile = std::move(data);
    }

    snapshot.channel_names = ChannelNamesForSensorType(snapshot.type);
    if (snapshot.type == PhysicsSensorType::RayCast || snapshot.type == PhysicsSensorType::HeightScanner) {
        for (std::size_t index = 0; index < snapshot.sample_offsets.size(); ++index) {
            snapshot.channel_names.push_back(fmt::format("distance_{}", index));
        }
    } else if (snapshot.type == PhysicsSensorType::TerrainHeight) {
        if (snapshot.reduction_mode == RayReductionMode::None) {
            for (std::size_t index = 0; index < snapshot.sample_offsets.size(); ++index) {
                snapshot.channel_names.push_back(fmt::format("height_{}", index));
            }
        } else {
            snapshot.channel_names.push_back("height");
        }
    }
    return snapshot;
}

PhysicsAttachmentPadSnapshot CaptureAttachmentPadSnapshot(
        const AttachmentPad3D* pad,
        const std::string& robot_name,
        const std::string& link_name,
        const Affine3& local_in_link_transform,
        const Affine3& global_transform) {
    PhysicsAttachmentPadSnapshot snapshot;
    snapshot.name = pad->GetName();
    snapshot.scene_path = CanonicalScenePath(pad);
    snapshot.robot_name = robot_name;
    snapshot.link_name = link_name;
    snapshot.local_transform = local_in_link_transform;
    snapshot.global_transform = global_transform;
    snapshot.enabled = pad->IsEnabled();
    snapshot.mechanism = pad->GetMechanism();
    snapshot.constraint_type = pad->GetConstraintType() == AttachmentPadConstraintType::Connect
                                       ? DynamicAttachmentType::Connect
                                       : DynamicAttachmentType::Weld;
    snapshot.pad_normal = pad->GetPadNormal().cast<double>();
    if (snapshot.pad_normal.allFinite() && snapshot.pad_normal.squaredNorm() > 1.0e-18) {
        snapshot.pad_normal.normalize();
    }
    snapshot.pad_radius = static_cast<double>(pad->GetPadRadius());
    snapshot.contact_point_offsets.clear();
    snapshot.contact_point_offsets.reserve(pad->GetContactPointOffsets().size());
    for (const Vector3& offset : pad->GetContactPointOffsets()) {
        snapshot.contact_point_offsets.push_back(offset.cast<double>());
    }
    snapshot.engagement_distance = static_cast<double>(pad->GetEngagementDistance());
    snapshot.max_alignment_angle_deg = static_cast<double>(pad->GetMaxAlignmentAngleDeg());
    snapshot.min_engaged_points = pad->GetMinEngagedPoints();
    snapshot.max_normal_tension_n = static_cast<double>(pad->GetMaxNormalTensionN());
    snapshot.max_tangential_shear_n = static_cast<double>(pad->GetMaxTangentialShearN());
    snapshot.max_total_force_n = static_cast<double>(pad->GetMaxTotalForceN());
    snapshot.max_peel_moment_nm = static_cast<double>(pad->GetMaxPeelMomentNm());
    snapshot.max_twist_moment_nm = static_cast<double>(pad->GetMaxTwistMomentNm());
    snapshot.max_total_torque_nm = static_cast<double>(pad->GetMaxTotalTorqueNm());
    snapshot.overload_break_time_s = static_cast<double>(pad->GetOverloadBreakTimeS());
    snapshot.compliance.solref = {
            static_cast<double>(pad->GetConstraintTimeConstant()),
            static_cast<double>(pad->GetConstraintDampingRatio())};
    const auto& imp = pad->GetConstraintImpedance();
    if (imp.size() == 5) {
        for (std::size_t k = 0; k < 5; ++k) {
            snapshot.compliance.solimp[k] = static_cast<double>(imp[k]);
        }
    }
    snapshot.compliance.torquescale = static_cast<double>(pad->GetConstraintTorqueScale());
    snapshot.visualize_debug = pad->ShouldVisualizeDebug();
    return snapshot;
}

PhysicsTerrainSnapshot CaptureTerrainSnapshot(const Terrain3D* terrain,
                                              const Affine3& global_transform) {
    PhysicsTerrainSnapshot snapshot;
    snapshot.name = terrain->GetName();
    snapshot.scene_path = CanonicalScenePath(terrain);
    snapshot.surface_color = terrain->GetSurfaceColor();
    snapshot.material = CapturePhysicsMaterial(terrain->GetPhysicsMaterial());
    snapshot.collision_layer = terrain->GetCollisionLayer();
    snapshot.collision_mask = terrain->GetCollisionMask();
    snapshot.contact_offset = terrain->GetContactOffset();
    snapshot.rest_offset = terrain->GetRestOffset();
    snapshot.spawn_origins = terrain->GetSpawnOrigins();

    for (const TerrainBox& box : terrain->GetBoxes()) {
        Affine3 local = Affine3::Identity();
        local.translation() = box.center;
        local.SetEulerAngle({DEG_TO_RAD(box.rotation_degrees.x()),
                             DEG_TO_RAD(box.rotation_degrees.y()),
                             DEG_TO_RAD(box.rotation_degrees.z())},
                            EulerOrder::SXYZ);
        PhysicsTerrainBoxSnapshot box_snapshot;
        box_snapshot.global_transform = global_transform * local;
        box_snapshot.size = box.size;
        SetBoxXYBounds(&box_snapshot);
        snapshot.boxes.push_back(std::move(box_snapshot));
    }
    for (const TerrainHeightField& heightfield : terrain->GetHeightFields()) {
        Affine3 local = Affine3::Identity();
        local.translation() = heightfield.center;
        PhysicsTerrainHeightFieldSnapshot heightfield_snapshot;
        heightfield_snapshot.global_transform = global_transform * local;
        heightfield_snapshot.size = heightfield.size;
        heightfield_snapshot.rows = heightfield.rows;
        heightfield_snapshot.cols = heightfield.cols;
        heightfield_snapshot.heights = heightfield.heights;
        heightfield_snapshot.normalized_elevation = heightfield.normalized_elevation;
        heightfield_snapshot.base_thickness = heightfield.base_thickness;
        heightfield_snapshot.z_offset = heightfield.z_offset;
        SetHeightFieldXYBounds(&heightfield_snapshot);
        snapshot.heightfields.push_back(std::move(heightfield_snapshot));
    }
    for (const TerrainMeshPatch& mesh_patch : terrain->GetMeshPatches()) {
        Affine3 local = Affine3::Identity();
        local.translation() = mesh_patch.center;
        local.SetEulerAngle({DEG_TO_RAD(mesh_patch.rotation_degrees.x()),
                             DEG_TO_RAD(mesh_patch.rotation_degrees.y()),
                             DEG_TO_RAD(mesh_patch.rotation_degrees.z())},
                            EulerOrder::SXYZ);
        PhysicsTerrainMeshPatchSnapshot mesh_patch_snapshot;
        mesh_patch_snapshot.global_transform = global_transform * local;
        mesh_patch_snapshot.vertices = mesh_patch.vertices;
        mesh_patch_snapshot.indices = mesh_patch.indices;
        mesh_patch_snapshot.color = mesh_patch.color;
        SetMeshPatchXYBounds(&mesh_patch_snapshot);
        snapshot.mesh_patches.push_back(std::move(mesh_patch_snapshot));
    }
    return snapshot;
}

void CaptureAuxiliaryNode(const Node* node, PhysicsSceneSnapshot* snapshot,
                          PhysicsSceneBindings* bindings, const Affine3& global_transform) {
    if (const auto* terrain = Object::PointerCastTo<Terrain3D>(node)) {
        PhysicsTerrainSnapshot terrain_snapshot = CaptureTerrainSnapshot(terrain, global_transform);
        ++snapshot->total_terrain_count;
        snapshot->total_collision_shape_count += terrain_snapshot.boxes.size() +
                                                 terrain_snapshot.heightfields.size() +
                                                 terrain_snapshot.mesh_patches.size();
        snapshot->terrains.push_back(std::move(terrain_snapshot));

    } else if (const auto* deformable = Object::PointerCastTo<DeformableBody3D>(node)) {
        PhysicsDeformableSnapshot deformable_snapshot;
        deformable_snapshot.name = deformable->GetName();
        deformable_snapshot.scene_path = CanonicalScenePath(deformable);
        deformable_snapshot.global_transform = global_transform;
        deformable_snapshot.model = static_cast<int>(deformable->GetModel());
        if (deformable->GetModel() == DeformableBodyModel::ThinShell) {
            if (const Ref<SurfaceMesh>& mesh = deformable->GetSurfaceMesh();
                mesh.IsValid()) {
                deformable_snapshot.vertices = mesh->GetVertices();
                deformable_snapshot.surface_triangles = mesh->GetTriangles();
            }
        } else if (const Ref<TetrahedralMesh>& mesh = deformable->GetMesh();
                   mesh.IsValid()) {
            deformable_snapshot.vertices = mesh->GetVertices();
            deformable_snapshot.tetrahedra = mesh->GetTetrahedra();
            deformable_snapshot.surface_triangles = mesh->GetResolvedSurfaceTriangles();
        }
        deformable_snapshot.density = deformable->GetDensity();
        deformable_snapshot.young_modulus = deformable->GetYoungModulus();
        deformable_snapshot.poisson_ratio = deformable->GetPoissonRatio();
        deformable_snapshot.damping = deformable->GetDamping();
        deformable_snapshot.thickness = deformable->GetThickness();
        deformable_snapshot.bending_stiffness = deformable->GetBendingStiffness();
        deformable_snapshot.material = CapturePhysicsMaterial(deformable->GetPhysicsMaterial());
        deformable_snapshot.kinematic = deformable->IsKinematic();
        deformable_snapshot.collision_layer = deformable->GetCollisionLayer();
        deformable_snapshot.collision_mask = deformable->GetCollisionMask();
        deformable_snapshot.self_collision_enabled = deformable->IsSelfCollisionEnabled();
        snapshot->deformables.push_back(std::move(deformable_snapshot));
        bindings->deformable_ids.push_back(deformable->GetInstanceId());
        ++snapshot->total_deformable_count;
    } else if (const auto* coupling = Object::PointerCastTo<PhysicsCoupling>(node)) {
        PhysicsCouplingSnapshot coupling_snapshot;
        coupling_snapshot.name = coupling->GetName();
        coupling_snapshot.scene_path = CanonicalScenePath(coupling);
        coupling_snapshot.enabled = coupling->IsEnabled();
        const Node* target = ResolveNodePath(*coupling, coupling->GetTargetBodyPath());
        coupling_snapshot.rigid_link_path = Object::PointerCastTo<Link3D>(target) != nullptr
                ? CanonicalScenePath(target)
                : std::string{};
        coupling_snapshot.mode = static_cast<int>(coupling->GetMode());
        coupling_snapshot.force_scale = coupling->GetForceScale();
        coupling_snapshot.torque_scale = coupling->GetTorqueScale();
        snapshot->couplings.push_back(std::move(coupling_snapshot));
        ++snapshot->total_coupling_count;
    } else if (const auto* attachment = Object::PointerCastTo<DeformableAttachment3D>(node)) {
        PhysicsDeformableAttachmentSnapshot value;
        value.scene_path = CanonicalScenePath(attachment);
        value.enabled = attachment->IsEnabled();
        if (const auto* body = Object::PointerCastTo<DeformableBody3D>(
                ResolveNodePath(*attachment, attachment->GetDeformableBodyPath()))) {
            value.deformable_body_path = CanonicalScenePath(body);
        }
        if (const auto* link = Object::PointerCastTo<Link3D>(
                ResolveNodePath(*attachment, attachment->GetRigidLinkPath()))) {
            value.rigid_link_path = CanonicalScenePath(link);
        }
        value.vertex_indices = attachment->GetVertexIndices();
        value.strength_rate = attachment->GetStrengthRate();
        snapshot->deformable_attachments.push_back(std::move(value));
    } else if (const auto* physics_settings = Object::PointerCastTo<PhysicsSettings>(node)) {
        PhysicsSettingsSnapshot settings_snapshot;
        settings_snapshot.name = physics_settings->GetName();
        settings_snapshot.scene_path = CanonicalScenePath(physics_settings);
        settings_snapshot.enabled = physics_settings->IsEnabled();
        PhysicsWorldSettings& ws = settings_snapshot.settings;
        ws.gravity = physics_settings->GetGravity();
        ws.fixed_time_step = physics_settings->GetFixedTimeStep();
        ws.mujoco_solver.solver = physics_settings->GetSolver();
        ws.mujoco_solver.integrator = physics_settings->GetIntegrator();
        ws.mujoco_solver.cone = physics_settings->GetCone();
        ws.mujoco_solver.jacobian = physics_settings->GetJacobian();
        ws.mujoco_solver.iterations = physics_settings->GetIterations();
        ws.mujoco_solver.line_search_iterations = physics_settings->GetLineSearchIterations();
        ws.mujoco_solver.no_slip_iterations = physics_settings->GetNoSlipIterations();
        ws.mujoco_solver.convex_collision_iterations =
                physics_settings->GetConvexCollisionIterations();
        ws.mujoco_solver.tolerance = physics_settings->GetTolerance();
        ws.mujoco_solver.line_search_tolerance = physics_settings->GetLineSearchTolerance();
        ws.mujoco_solver.no_slip_tolerance = physics_settings->GetNoSlipTolerance();
        ws.mujoco_solver.convex_collision_tolerance =
                physics_settings->GetConvexCollisionTolerance();
        ws.mujoco_solver.impedance_ratio = physics_settings->GetImpedanceRatio();
        ws.mujoco_solver.enable_multiccd = physics_settings->GetEnableMultiCcd();
        ws.mujoco_solver.disable_nativeccd = physics_settings->GetDisableNativeCcd();
        ws.mujoco_solver.disable_gravity = physics_settings->GetDisableGravity();
        ws.mujoco_solver.enable_sleep = physics_settings->GetEnableSleep();
        ws.mujoco_solver.enable_contact_override = physics_settings->GetEnableContactOverride();
        ws.mujoco_solver.override_margin = physics_settings->GetOverrideMargin();
        ws.mujoco_solver.override_solref = physics_settings->GetOverrideSolref();
        ws.mujoco_solver.override_solimp = physics_settings->GetOverrideSolimp();
        ws.mujoco_solver.override_friction = physics_settings->GetOverrideFriction();
        ws.mujoco_solver.memory_size_mb = physics_settings->GetMemorySizeMb();
        ws.dynamic_attachment_pool.mode = physics_settings->GetDynamicAttachmentPoolMode();
        ws.dynamic_attachment_pool.weld_slot_capacity =
                static_cast<std::size_t>(std::max(0, physics_settings->GetWeldSlotCapacity()));
        ws.dynamic_attachment_pool.connect_slot_capacity =
                static_cast<std::size_t>(std::max(0, physics_settings->GetConnectSlotCapacity()));
        snapshot->physics_settings.push_back(std::move(settings_snapshot));
    }

}

void CollectSceneNodes(const Node* node, PhysicsSceneSnapshot* snapshot,
                       PhysicsSceneBindings* bindings, const Affine3& parent_global_transform);

void CollectRobotNodes(const Node* node,
                       PhysicsRobotSnapshot* robot_snapshot,
                       PhysicsRobotSceneBinding* scene_binding,
                       PhysicsSceneSnapshot* scene_snapshot,
                       PhysicsSceneBindings* scene_bindings,
                       const Affine3& parent_global_transform,
                       std::optional<std::size_t> parent_link_index = std::nullopt,
                       std::optional<std::size_t> parent_joint_index = std::nullopt,
                       const std::string& scope_prefix = {}) {
    if (node->GetInstanceId() != scene_binding->robot_id &&
        Object::PointerCastTo<RigidBody3D>(node) != nullptr) {
        CollectSceneNodes(node, scene_snapshot, scene_bindings, parent_global_transform);
        return;
    }

    const Node3D* node_3d = Object::PointerCastTo<Node3D>(node);
    const bool preserve_scale = PreserveArbitraryScaleForCompile(node);
    const Affine3 raw_local_transform = ResolveNodeLocalTransformForCompile(node_3d);
    const Affine3 local_transform = preserve_scale
            ? raw_local_transform
            : CanonicalizeNearUnitRigidTransform(raw_local_transform);
    const Affine3 raw_global_transform =
            node_3d != nullptr ? parent_global_transform * local_transform : parent_global_transform;
    const Affine3 global_transform = preserve_scale
            ? raw_global_transform
            : CanonicalizeNearUnitRigidTransform(raw_global_transform);

    if (const auto* sub_robot = Object::PointerCastTo<Robot3D>(node);
        sub_robot != nullptr && node->GetInstanceId() != scene_binding->robot_id) {
        if (!sub_robot->IsMountedSubRobot() || !parent_joint_index.has_value()) {
            CollectSceneNodes(node, scene_snapshot, scene_bindings, parent_global_transform);
            return;
        }

        const std::size_t mount_joint_idx = *parent_joint_index;
        const std::string sub_robot_path = CanonicalScenePath(sub_robot);
        const auto* mount_joint_node = Object::PointerCastTo<Joint3D>(sub_robot->GetParent());
        if (mount_joint_node == nullptr) {
            throw CaptureError(sub_robot_path, "Mounted Robot3D parent must be a Joint3D.");
        }

        // Reject mounting multiple Robot3D children or mixing a direct Link3D child
        // with a mounted Robot3D under the same mount Joint3D.
        std::size_t mounted_sub_robot_siblings = 0;
        bool has_direct_link_sibling = false;
        for (std::size_t idx = 0; idx < mount_joint_node->GetChildCount(); ++idx) {
            const Node* sibling = mount_joint_node->GetChild(static_cast<int>(idx));
            if (Object::PointerCastTo<Robot3D>(sibling) != nullptr) {
                ++mounted_sub_robot_siblings;
            } else if (Object::PointerCastTo<Link3D>(sibling) != nullptr) {
                has_direct_link_sibling = true;
            }
        }
        if (mounted_sub_robot_siblings > 1 || has_direct_link_sibling) {
            throw CaptureError(
                    CanonicalScenePath(mount_joint_node),
                    fmt::format("Mount Joint3D '{}' must have at most one mounted Robot3D child "
                                "and cannot mix a mounted Robot3D with a direct Link3D child.",
                                mount_joint_node->GetName()));
        }

        if (robot_snapshot->joints[mount_joint_idx].parent_link.empty()) {
            if (!parent_link_index.has_value()) {
                throw CaptureError(
                        CanonicalScenePath(mount_joint_node),
                        fmt::format("Mount Joint3D '{}' mounting Robot3D '{}' requires an authored "
                                    "or enclosing parent Link3D.",
                                    mount_joint_node->GetName(),
                                    sub_robot->GetName()));
            }
            robot_snapshot->joints[mount_joint_idx].parent_link =
                    robot_snapshot->links[*parent_link_index].name;
        }

        if (robot_snapshot->joints[mount_joint_idx].name.empty()) {
            throw CaptureError(
                    CanonicalScenePath(mount_joint_node),
                    fmt::format("Mount Joint3D mounting Robot3D '{}' must have a non-empty name.",
                                sub_robot->GetName()));
        }

        const std::string sub_scope = robot_snapshot->joints[mount_joint_idx].name + "/";
        const std::size_t link_begin = robot_snapshot->links.size();
        const std::size_t joint_begin = robot_snapshot->joints.size();

        for (std::size_t index = 0; index < sub_robot->GetChildCount(); ++index) {
            CollectRobotNodes(sub_robot->GetChild(static_cast<int>(index)),
                              robot_snapshot,
                              scene_binding,
                              scene_snapshot,
                              scene_bindings,
                              global_transform,
                              std::nullopt,
                              std::nullopt,
                              sub_scope);
        }

        const std::size_t link_end = robot_snapshot->links.size();
        const std::size_t joint_end = robot_snapshot->joints.size();
        if (link_begin == link_end) {
            throw CaptureError(
                    sub_robot_path,
                    fmt::format("Mounted Robot3D '{}' contains no Link3D nodes.",
                                sub_robot->GetName()));
        }

        // Classify implicit VirtualRoot links within the mounted sub-robot's immediate scope.
        // Links belonging to deeper nested mounted sub-robots (containing a further '/') were
        // already resolved when those inner mounts finished.
        const auto is_direct_sub_scope = [&](const std::string& name) {
            return name.size() > sub_scope.size() &&
                   name.compare(0, sub_scope.size(), sub_scope) == 0 &&
                   name.find('/', sub_scope.size()) == std::string::npos;
        };
        for (std::size_t idx = link_begin; idx < link_end; ++idx) {
            if (!is_direct_sub_scope(robot_snapshot->links[idx].name)) {
                continue;
            }
            const auto* link_node = Object::PointerCastTo<Link3D>(
                    ObjectDB::GetInstance(scene_binding->link_ids[idx]));
            if (IsImplicitVirtualRootLink(link_node,
                                          robot_snapshot->links[idx].name,
                                          robot_snapshot->joints,
                                          joint_begin)) {
                robot_snapshot->links[idx].role = PhysicsLinkRole::VirtualRoot;
            }
        }

        std::unordered_set<std::string> sub_virtual_root_names;
        std::unordered_set<std::string> sub_child_link_names;
        for (std::size_t idx = link_begin; idx < link_end; ++idx) {
            if (!is_direct_sub_scope(robot_snapshot->links[idx].name)) {
                continue;
            }
            if (robot_snapshot->links[idx].role == PhysicsLinkRole::VirtualRoot) {
                sub_virtual_root_names.insert(robot_snapshot->links[idx].name);
            }
        }
        for (std::size_t idx = joint_begin; idx < joint_end; ++idx) {
            const PhysicsJointSnapshot& sub_joint = robot_snapshot->joints[idx];
            if (!sub_joint.child_link.empty()) {
                sub_child_link_names.insert(sub_joint.child_link);
            }
            if (is_direct_sub_scope(sub_joint.name) &&
                static_cast<JointType>(sub_joint.joint_type) == JointType::Floating &&
                (sub_joint.parent_link.empty() ||
                 sub_virtual_root_names.contains(sub_joint.parent_link))) {
                throw CaptureError(
                        sub_joint.scene_path,
                        fmt::format("Cannot mount Robot3D '{}' because it has root Floating joint '{}'; "
                                    "remove or replace the Floating joint before mounting onto a Joint3D.",
                                    sub_robot->GetName(),
                                    sub_joint.name));
            }
        }

        std::vector<std::size_t> physical_root_indices;
        std::vector<std::size_t> virtual_root_indices;
        for (std::size_t idx = link_begin; idx < link_end; ++idx) {
            if (!is_direct_sub_scope(robot_snapshot->links[idx].name)) {
                continue;
            }
            if (sub_child_link_names.contains(robot_snapshot->links[idx].name)) {
                continue;
            }
            if (robot_snapshot->links[idx].role == PhysicsLinkRole::VirtualRoot) {
                virtual_root_indices.push_back(idx);
            } else {
                physical_root_indices.push_back(idx);
            }
        }

        const std::string outer_parent_link = robot_snapshot->joints[mount_joint_idx].parent_link;
        const bool mount_is_fixed =
                static_cast<JointType>(robot_snapshot->joints[mount_joint_idx].joint_type) ==
                JointType::Fixed;
        const std::string authored_child_link = mount_joint_node->GetChildLink();

        if (!virtual_root_indices.empty() && physical_root_indices.empty()) {
            // Sub-robot starts from a VirtualRoot (e.g. URDF/MJCF world dummy link).
            if (virtual_root_indices.size() > 1) {
                throw CaptureError(
                        sub_robot_path,
                        fmt::format("Mounted Robot3D '{}' has {} unattached VirtualRoot links; "
                                    "expected a single root link.",
                                    sub_robot->GetName(),
                                    virtual_root_indices.size()));
            }
            const std::string& vr_name = robot_snapshot->links[virtual_root_indices.front()].name;
            std::vector<std::size_t> vr_child_joints;
            for (std::size_t idx = joint_begin; idx < joint_end; ++idx) {
                if (robot_snapshot->joints[idx].parent_link == vr_name) {
                    vr_child_joints.push_back(idx);
                }
            }
            if (vr_child_joints.empty()) {
                throw CaptureError(
                        sub_robot_path,
                        fmt::format("Mounted Robot3D '{}' contains only VirtualRoot '{}' with no physical links.",
                                    sub_robot->GetName(),
                                    vr_name));
            }
            if (mount_is_fixed) {
                for (std::size_t j_idx : vr_child_joints) {
                    robot_snapshot->joints[j_idx].parent_link = outer_parent_link;
                }
                robot_snapshot->joints[mount_joint_idx].child_link = vr_name;
                robot_snapshot->joints[mount_joint_idx].structural_child_link_paths = {
                        robot_snapshot->links[virtual_root_indices.front()].scene_path};
            } else {
                if (vr_child_joints.size() != 1 ||
                    static_cast<JointType>(robot_snapshot->joints[vr_child_joints.front()].joint_type) !=
                            JointType::Fixed) {
                    throw CaptureError(
                            CanonicalScenePath(mount_joint_node),
                            fmt::format("Movable mount Joint3D '{}' cannot mount Robot3D '{}' whose "
                                        "VirtualRoot '{}' has movable or multiple outgoing joints.",
                                        mount_joint_node->GetName(),
                                        sub_robot->GetName(),
                                        vr_name));
                }
                const std::size_t dummy_idx = vr_child_joints.front();
                const std::string target_link = robot_snapshot->joints[dummy_idx].child_link;
                robot_snapshot->joints[mount_joint_idx].child_link = target_link;
                for (std::size_t idx = link_begin; idx < link_end; ++idx) {
                    if (robot_snapshot->links[idx].name == target_link) {
                        robot_snapshot->joints[mount_joint_idx].structural_child_link_paths = {
                                robot_snapshot->links[idx].scene_path};
                        break;
                    }
                }
                robot_snapshot->joints.erase(
                        robot_snapshot->joints.begin() + static_cast<std::ptrdiff_t>(dummy_idx));
                scene_binding->joint_ids.erase(
                        scene_binding->joint_ids.begin() + static_cast<std::ptrdiff_t>(dummy_idx));
            }
        } else {
            if (!virtual_root_indices.empty()) {
                throw CaptureError(
                        sub_robot_path,
                        fmt::format("Mounted Robot3D '{}' mixes unattached VirtualRoot and physical root links.",
                                    sub_robot->GetName()));
            }
            std::optional<std::size_t> resolved_root_idx;
            if (!authored_child_link.empty()) {
                const std::string scoped_authored = ScopeIdentifier(sub_scope, authored_child_link);
                for (std::size_t idx : physical_root_indices) {
                    if (robot_snapshot->links[idx].name == scoped_authored ||
                        robot_snapshot->links[idx].name == authored_child_link) {
                        resolved_root_idx = idx;
                        break;
                    }
                }
                if (!resolved_root_idx.has_value()) {
                    throw CaptureError(
                            CanonicalScenePath(mount_joint_node),
                            fmt::format("Mount Joint3D '{}' specifies child_link '{}', which is not a "
                                        "root physical Link3D of mounted Robot3D '{}'.",
                                        mount_joint_node->GetName(),
                                        authored_child_link,
                                        sub_robot->GetName()));
                }
                if (physical_root_indices.size() > 1) {
                    throw CaptureError(
                            sub_robot_path,
                            fmt::format("Mounted Robot3D '{}' has {} unattached root Link3D nodes; "
                                        "a mounted articulation must have a single root Link3D.",
                                        sub_robot->GetName(),
                                        physical_root_indices.size()));
                }
            } else {
                if (physical_root_indices.size() != 1) {
                    throw CaptureError(
                            sub_robot_path,
                            fmt::format("Mounted Robot3D '{}' has {} unattached root Link3D nodes; "
                                        "a mounted articulation must have a single root Link3D.",
                                        sub_robot->GetName(),
                                        physical_root_indices.size()));
                }
                resolved_root_idx = physical_root_indices.front();
            }

            robot_snapshot->joints[mount_joint_idx].child_link =
                    robot_snapshot->links[*resolved_root_idx].name;
            robot_snapshot->joints[mount_joint_idx].structural_child_link_paths = {
                    robot_snapshot->links[*resolved_root_idx].scene_path};
        }

        // Scope and merge collision_exclusions declared on the mounted sub-robot.
        for (const auto& pair : sub_robot->GetCollisionExclusions()) {
            robot_snapshot->collision_exclusions.push_back(
                    {ScopeIdentifier(sub_scope, pair[0]), ScopeIdentifier(sub_scope, pair[1])});
        }
        return;
    }

    std::optional<std::size_t> link_index = parent_link_index;
    std::optional<std::size_t> joint_index = std::nullopt;

    if (const auto* link = Object::PointerCastTo<Link3D>(node)) {
        PhysicsLinkSnapshot snapshot;
        snapshot.name = ScopeIdentifier(scope_prefix, link->GetName());
        snapshot.scene_path = CanonicalScenePath(link);
        snapshot.role = link->GetRole() == LinkRole::VirtualRoot
                                ? PhysicsLinkRole::VirtualRoot
                                : PhysicsLinkRole::Physical;
        snapshot.authored_role = static_cast<PhysicsLinkRole>(link->GetRole());
        snapshot.has_inertial = link->HasInertial();
        snapshot.local_transform = local_transform;
        snapshot.global_transform = global_transform;
        snapshot.mass = link->GetMass();
        snapshot.center_of_mass = link->GetCenterOfMass();
        snapshot.inertia_orientation = link->GetInertiaOrientation();
        snapshot.inertia_diagonal = link->GetInertiaDiagonal();
        snapshot.inertia_off_diagonal = link->GetInertiaOffDiagonal();
        snapshot.gravity_compensation = link->GetGravityCompensation();
        snapshot.initial_linear_velocity = link->GetInitialLinearVelocity();
        snapshot.initial_angular_velocity = link->GetInitialAngularVelocity();
        link_index = robot_snapshot->links.size();
        robot_snapshot->links.push_back(std::move(snapshot));
        scene_binding->link_ids.push_back(link->GetInstanceId());
    } else if (const auto* joint = Object::PointerCastTo<Joint3D>(node)) {
        PhysicsJointSnapshot snapshot;
        snapshot.name = ScopeIdentifier(scope_prefix, joint->GetName());
        snapshot.scene_path = CanonicalScenePath(joint);
        snapshot.parent_link = ScopeIdentifier(scope_prefix, joint->GetParentLink());
        snapshot.child_link = ScopeIdentifier(scope_prefix, joint->GetChildLink());
        snapshot.local_transform = local_transform;
        if (const auto* parent = Object::PointerCastTo<Link3D>(joint->GetParent())) {
            snapshot.structural_parent_link_path = CanonicalScenePath(parent);
        }
        for (std::size_t index = 0; index < joint->GetChildCount(); ++index) {
            if (const auto* child = Object::PointerCastTo<Link3D>(joint->GetChild(static_cast<int>(index))))
                snapshot.structural_child_link_paths.push_back(CanonicalScenePath(child));
        }
        snapshot.global_transform = global_transform;
        snapshot.axis = joint->GetAxis();
        snapshot.lower_limit = joint->GetLowerLimit();
        snapshot.upper_limit = joint->GetUpperLimit();
        snapshot.effort_limit = joint->GetEffortLimit();
        snapshot.velocity_limit = joint->GetVelocityLimit();
        snapshot.damping = joint->GetDamping();
        snapshot.armature = joint->GetArmature();
        snapshot.friction_loss = joint->GetFrictionLoss();
        snapshot.limit_stiffness = joint->GetLimitStiffness();
        snapshot.limit_damping = joint->GetLimitDamping();
        snapshot.limit_compliance = joint->GetLimitCompliance();
        snapshot.limit_damping_ratio = joint->GetLimitDampingRatio();
        snapshot.limit_impedance = joint->GetLimitImpedance();
        if (const Ref<JointActuatorConfig>& config = joint->GetActuatorConfig();
            config.IsValid()) {
            snapshot.actuator_model.command_delay_steps = config->GetCommandDelaySteps();
            snapshot.actuator_model.command_deadband = config->GetCommandDeadband();
            snapshot.actuator_model.command_slew_rate = config->GetCommandSlewRate();
            snapshot.actuator_model.strength_scale = config->GetStrengthScale();
            snapshot.actuator_model.motor_velocity_limit = config->GetMotorVelocityLimit();
            snapshot.actuator_model.motor_stall_effort = config->GetMotorStallEffort();
        }
        snapshot.joint_position = joint->GetJointPosition();
        snapshot.joint_reference_position = joint->GetJointReferencePosition();
        snapshot.initial_position = joint->GetInitialPosition();
        snapshot.has_authored_initial_position = joint->HasAuthoredInitialPosition();
        snapshot.initial_velocity = joint->GetInitialVelocity();
        snapshot.drive_mode = static_cast<int>(joint->GetDriveMode());
        snapshot.drive_stiffness = joint->GetDriveStiffness();
        snapshot.drive_damping = joint->GetDriveDamping();
        snapshot.control_lower_limit = joint->GetControlLowerLimit();
        snapshot.control_upper_limit = joint->GetControlUpperLimit();
        snapshot.force_lower_limit = joint->GetForceLowerLimit();
        snapshot.force_upper_limit = joint->GetForceUpperLimit();
        snapshot.gear = joint->GetGear();
        snapshot.affine_actuator_enabled = joint->IsAffineActuatorEnabled();
        snapshot.affine_actuator_control_gain = joint->GetAffineActuatorControlGain();
        snapshot.affine_actuator_force_offset = joint->GetAffineActuatorForceOffset();
        snapshot.affine_actuator_position_gain = joint->GetAffineActuatorPositionGain();
        snapshot.affine_actuator_velocity_gain = joint->GetAffineActuatorVelocityGain();
        snapshot.affine_actuator_inherit_range = joint->GetAffineActuatorInheritRange();
        snapshot.mimic_joint = ScopeIdentifier(scope_prefix, joint->GetMimicJoint());
        snapshot.mimic_multiplier = joint->GetMimicMultiplier();
        snapshot.mimic_offset = joint->GetMimicOffset();
        snapshot.mimic_stiffness = joint->GetMimicStiffness();
        snapshot.mimic_damping = joint->GetMimicDamping();
        snapshot.mimic_compliance = joint->GetMimicCompliance();
        snapshot.mimic_damping_ratio = joint->GetMimicDampingRatio();
        snapshot.mimic_impedance = joint->GetMimicImpedance();
        snapshot.joint_type = static_cast<int>(joint->GetJointType());
        joint_index = robot_snapshot->joints.size();
        robot_snapshot->joints.push_back(std::move(snapshot));
        scene_binding->joint_ids.push_back(joint->GetInstanceId());
    } else if (const auto* collision_shape = Object::PointerCastTo<CollisionShape3D>(node)) {
        PhysicsShapeSnapshot snapshot = CaptureShapeSnapshot(collision_shape, global_transform);
        if (link_index.has_value()) {
            snapshot.name = ScopeIdentifier(scope_prefix, snapshot.name);
            robot_snapshot->links[*link_index].collision_shapes.push_back(std::move(snapshot));
        } else {
            scene_snapshot->loose_collision_shapes.push_back(std::move(snapshot));
            ++scene_snapshot->total_collision_shape_count;
        }
    } else if (const auto* sensor = Object::PointerCastTo<Sensor3D>(node)) {
        const std::string link_name = link_index.has_value()
                                              ? robot_snapshot->links[*link_index].name
                                              : std::string{};
        auto value = CaptureSensorSnapshot(sensor, link_name, global_transform);
        value.name = ScopeIdentifier(scope_prefix, value.name);
        value.scene_order = scene_snapshot->total_sensor_count++;
        robot_snapshot->sensors.push_back(std::move(value));
    } else if (const auto* pad = Object::PointerCastTo<AttachmentPad3D>(node)) {
        const std::string link_name = link_index.has_value()
                                              ? robot_snapshot->links[*link_index].name
                                              : std::string{};
        const Affine3 pad_in_link = link_index.has_value()
                                            ? robot_snapshot->links[*link_index].global_transform.inverse() *
                                                      global_transform
                                            : local_transform;
        auto value = CaptureAttachmentPadSnapshot(
                pad, robot_snapshot->name, link_name, pad_in_link, global_transform);
        value.name = ScopeIdentifier(scope_prefix, value.name);
        robot_snapshot->attachment_pads.push_back(std::move(value));
        ++scene_snapshot->total_attachment_pad_count;
    }

    CaptureAuxiliaryNode(node, scene_snapshot, scene_bindings, global_transform);

    for (std::size_t index = 0; index < node->GetChildCount(); ++index) {
        CollectRobotNodes(node->GetChild(static_cast<int>(index)),
                          robot_snapshot,
                          scene_binding,
                          scene_snapshot,
                          scene_bindings,
                          global_transform,
                          link_index,
                          joint_index,
                          scope_prefix);
    }
}

void CollectSceneNodes(const Node* node,
                       PhysicsSceneSnapshot* snapshot,
                       PhysicsSceneBindings* bindings,
                       const Affine3& parent_global_transform) {
    const Node3D* node_3d = Object::PointerCastTo<Node3D>(node);
    const bool preserve_scale = PreserveArbitraryScaleForCompile(node);
    const Affine3 raw_local_transform = ResolveNodeLocalTransformForCompile(node_3d);
    const Affine3 local_transform = preserve_scale
            ? raw_local_transform
            : CanonicalizeNearUnitRigidTransform(raw_local_transform);
    const Affine3 raw_global_transform =
            node_3d != nullptr ? parent_global_transform * local_transform : parent_global_transform;
    const Affine3 global_transform = preserve_scale
            ? raw_global_transform
            : CanonicalizeNearUnitRigidTransform(raw_global_transform);

    if (const auto* rigid_body = Object::PointerCastTo<RigidBody3D>(node)) {
        PhysicsRobotSnapshot rigid_snapshot;
        rigid_snapshot.name = rigid_body->GetName();
        rigid_snapshot.scene_path = CanonicalScenePath(rigid_body);
        rigid_snapshot.standalone_rigid_body = true;
        rigid_snapshot.global_transform = global_transform;
        PhysicsRobotSceneBinding scene_binding;
        scene_binding.robot_id = rigid_body->GetInstanceId();
        const auto owner_index = snapshot->robots.size();
        snapshot->robots.emplace_back();
        bindings->robots.emplace_back();
        CollectRobotNodes(node,
                          &rigid_snapshot,
                          &scene_binding,
                          snapshot,
                          bindings,
                          parent_global_transform);
        snapshot->total_link_count += rigid_snapshot.links.size();
        snapshot->total_joint_count += rigid_snapshot.joints.size();
        for (const PhysicsLinkSnapshot& link : rigid_snapshot.links) {
            snapshot->total_collision_shape_count += link.collision_shapes.size();
        }
        snapshot->robots[owner_index] = std::move(rigid_snapshot);
        bindings->robots[owner_index] = std::move(scene_binding);
        return;
    }

    if (const auto* robot = Object::PointerCastTo<Robot3D>(node)) {
        PhysicsRobotSnapshot robot_snapshot;
        robot_snapshot.name = robot->GetName();
        robot_snapshot.collision_exclusions = robot->GetCollisionExclusions();
        robot_snapshot.scene_path = CanonicalScenePath(robot);
        robot_snapshot.global_transform = global_transform;
        PhysicsRobotSceneBinding scene_binding;
        scene_binding.robot_id = robot->GetInstanceId();
        const auto owner_index = snapshot->robots.size();
        snapshot->robots.emplace_back();
        bindings->robots.emplace_back();
        CollectRobotNodes(node,
                          &robot_snapshot,
                          &scene_binding,
                          snapshot,
                          bindings,
                          parent_global_transform);
        for (std::size_t index = 0; index < robot_snapshot.links.size(); ++index) {
            const auto* link = Object::PointerCastTo<Link3D>(
                    ObjectDB::GetInstance(scene_binding.link_ids[index]));
            if (IsImplicitVirtualRootLink(link,
                                          robot_snapshot.links[index].name,
                                          robot_snapshot.joints)) {
                robot_snapshot.links[index].role = PhysicsLinkRole::VirtualRoot;
            }
        }
        snapshot->total_link_count += robot_snapshot.links.size();
        snapshot->total_joint_count += robot_snapshot.joints.size();
        for (const PhysicsLinkSnapshot& link : robot_snapshot.links) {
            snapshot->total_collision_shape_count += link.collision_shapes.size();
        }
        snapshot->robots[owner_index] = std::move(robot_snapshot);
        bindings->robots[owner_index] = std::move(scene_binding);
        return;
    }

    if (const auto* collision_shape = Object::PointerCastTo<CollisionShape3D>(node)) {
        snapshot->loose_collision_shapes.push_back(CaptureShapeSnapshot(collision_shape, global_transform));
        ++snapshot->total_collision_shape_count;
    } else if (const auto* sensor = Object::PointerCastTo<Sensor3D>(node)) {
        snapshot->loose_sensors.push_back(CaptureSensorSnapshot(sensor, {}, global_transform));
        snapshot->loose_sensors.back().scene_order = snapshot->total_sensor_count++;
    } else if (const auto* pad = Object::PointerCastTo<AttachmentPad3D>(node)) {
        snapshot->loose_attachment_pads.push_back(
                CaptureAttachmentPadSnapshot(pad, {}, {}, local_transform, global_transform));
        ++snapshot->total_attachment_pad_count;
    }
    CaptureAuxiliaryNode(node, snapshot, bindings, global_transform);

    for (std::size_t index = 0; index < node->GetChildCount(); ++index) {
        CollectSceneNodes(node->GetChild(static_cast<int>(index)), snapshot, bindings, global_transform);
    }
}

void AssignStableIds(PhysicsSceneSnapshot* snapshot, const Node* scene_root) {
    std::unordered_map<std::string, const Node*> path_to_node;
    if (scene_root != nullptr) {
        auto index_nodes = [&](const Node* node, auto&& self_ref) -> void {
            if (node == nullptr) {
                return;
            }
            path_to_node.emplace(CanonicalScenePath(node), node);
            for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
                self_ref(node->GetChild(static_cast<int>(i)), self_ref);
            }
        };
        index_nodes(scene_root, index_nodes);
    }

    struct Entry {
        std::string_view path;
        std::uint64_t* id;
    };
    std::vector<Entry> entries;
    for (PhysicsRobotSnapshot& robot : snapshot->robots) {
        if (!robot.standalone_rigid_body) {
            entries.push_back({robot.scene_path, &robot.stable_id});
        }
        for (PhysicsLinkSnapshot& link : robot.links) {
            entries.push_back({link.scene_path, &link.stable_id});
            for (PhysicsShapeSnapshot& shape : link.collision_shapes) {
                entries.push_back({shape.scene_path, &shape.stable_id});
            }
        }
        for (PhysicsJointSnapshot& joint : robot.joints) {
            entries.push_back({joint.scene_path, &joint.stable_id});
        }
        for (PhysicsSensorSnapshot& sensor : robot.sensors) {
            entries.push_back({sensor.scene_path, &sensor.stable_id});
        }
        for (PhysicsAttachmentPadSnapshot& pad : robot.attachment_pads) {
            entries.push_back({pad.scene_path, &pad.stable_id});
        }
    }
    for (PhysicsShapeSnapshot& shape : snapshot->loose_collision_shapes) {
        entries.push_back({shape.scene_path, &shape.stable_id});
    }
    for (PhysicsSensorSnapshot& sensor : snapshot->loose_sensors) {
        entries.push_back({sensor.scene_path, &sensor.stable_id});
    }
    for (PhysicsAttachmentPadSnapshot& pad : snapshot->loose_attachment_pads) {
        entries.push_back({pad.scene_path, &pad.stable_id});
    }
    for (PhysicsTerrainSnapshot& terrain : snapshot->terrains) {
        entries.push_back({terrain.scene_path, &terrain.stable_id});
    }
    for (PhysicsDeformableSnapshot& deformable : snapshot->deformables) {
        entries.push_back({deformable.scene_path, &deformable.stable_id});
    }
    for (PhysicsCouplingSnapshot& coupling : snapshot->couplings) {
        entries.push_back({coupling.scene_path, &coupling.stable_id});
    }
    for (auto& attachment : snapshot->deformable_attachments) {
        entries.push_back({attachment.scene_path, &attachment.stable_id});
    }
    for (const Entry& entry : entries) {
        const auto it = path_to_node.find(std::string(entry.path));
        if (it != path_to_node.end()) {
            *entry.id = ResolveNodeStableIdentity(it->second, scene_root).stable_id;
        } else {
            *entry.id = HashStableIdentityFnv1a64(entry.path);
        }
    }
    for (PhysicsRobotSnapshot& robot : snapshot->robots) {
        if (robot.standalone_rigid_body && robot.links.size() == 1) {
            robot.stable_id = robot.links.front().stable_id;
        }
    }
}

void AddDiagnostic(CompiledPhysicsScene* compiled_scene,
                   PhysicsSceneCompileSeverity severity,
                   std::string path,
                   std::string message) {
    compiled_scene->diagnostics.push_back({severity, std::move(path), std::move(message)});
}

bool ValidateContactParameters(const PhysicsMaterialSnapshot& material,
                               RealType contact_offset,
                               RealType rest_offset,
                               std::string_view path,
                               CompiledPhysicsScene* compiled_scene) {
    const std::array<RealType, 6> values{
            material.sliding_friction,
            material.torsional_friction,
            material.rolling_friction,
            material.restitution,
            material.contact_compliance,
            material.contact_damping};
    const bool valid_material = std::ranges::all_of(values, [](RealType value) {
        return std::isfinite(value) && value >= 0.0;
    });
    if (!valid_material || !IsValidConstraintImpedance(material.contact_impedance) ||
        material.restitution > 1.0 ||
        !std::isfinite(contact_offset) || contact_offset < 0.0 ||
        !std::isfinite(rest_offset) || rest_offset > contact_offset) {
        AddDiagnostic(compiled_scene,
                      PhysicsSceneCompileSeverity::Error,
                      std::string(path),
                      "Physics material values must be finite and non-negative, restitution "
                      "must be in [0, 1], and rest_offset must not exceed contact_offset.");
        return false;
    }
    return true;
}

bool InsertUnique(const std::string& name,
                  const std::string& kind,
                  const std::string& path,
                  std::unordered_set<std::string>* names,
                  CompiledPhysicsScene* compiled_scene) {
    if (names->insert(name).second) {
        return true;
    }
    AddDiagnostic(compiled_scene,
                  PhysicsSceneCompileSeverity::Error,
                  path,
                  fmt::format("Duplicate {} name '{}'. Runtime names must be unique within their owner.", kind, name));
    return false;
}

bool ValidateSensorNoise(const PhysicsSensorSnapshot& sensor,
                         CompiledPhysicsScene* compiled_scene) {
    bool valid = std::isfinite(sensor.noise_stddev) && sensor.noise_stddev >= 0.0;
    if (sensor.has_noise_model) {
        const std::array<RealType, 3> non_negative_values{
                sensor.noise_bias_stddev,
                sensor.noise_random_walk_stddev,
                sensor.noise_quantization_step};
        valid = valid && std::ranges::all_of(non_negative_values, [](RealType value) {
            return std::isfinite(value) && value >= 0.0;
        }) && std::isfinite(sensor.noise_bias_mean) &&
                !std::isnan(sensor.noise_clip_min) &&
                !std::isnan(sensor.noise_clip_max) &&
                sensor.noise_clip_min <= sensor.noise_clip_max;
    }
    if (!valid) {
        AddDiagnostic(compiled_scene,
                      PhysicsSceneCompileSeverity::Error,
                      sensor.scene_path,
                      "SensorNoiseModel standard deviations and quantization must be "
                      "finite and non-negative, with an ordered clip range.");
    }
    return valid;
}

bool ValidateCompiledScene(CompiledPhysicsScene* compiled_scene) {
    bool valid = true;
    std::unordered_set<std::string> stable_paths;
    std::unordered_set<std::uint64_t> stable_ids;
    const auto validate_identity = [&](const std::string& path,
                                       std::uint64_t stable_id,
                                       std::string_view kind) {
        if (path.empty() || stable_id == 0) {
            AddDiagnostic(compiled_scene,
                          PhysicsSceneCompileSeverity::Error,
                          path,
                          fmt::format("{} requires a canonical scene path and non-zero stable id.",
                                      kind));
            valid = false;
            return;
        }
        if (!stable_paths.insert(path).second) {
            AddDiagnostic(compiled_scene,
                          PhysicsSceneCompileSeverity::Error,
                          path,
                          "Duplicate canonical scene path; physics node names must be unique "
                          "within their parent.");
            valid = false;
        }
        if (!stable_ids.insert(stable_id).second) {
            AddDiagnostic(compiled_scene,
                          PhysicsSceneCompileSeverity::Error,
                          path,
                          "Duplicate physics stable id; canonical scene paths must be unique.");
            valid = false;
        }
    };

    for (const PhysicsRobotSnapshot& robot : compiled_scene->snapshot.robots) {
        if (robot.standalone_rigid_body) {
            if (robot.links.size() != 1 || !robot.joints.empty() ||
                robot.scene_path.empty() || robot.name.empty() ||
                robot.links.empty() ||
                robot.scene_path != robot.links.front().scene_path ||
                robot.name != robot.links.front().name ||
                robot.stable_id != robot.links.front().stable_id) {
                AddDiagnostic(
                        compiled_scene,
                        PhysicsSceneCompileSeverity::Error,
                        robot.scene_path,
                        "RigidBody3D must compile as exactly one free physical link.");
                valid = false;
            }
        } else {
            validate_identity(robot.scene_path, robot.stable_id, "Robot3D");
        }
        for (const PhysicsLinkSnapshot& link : robot.links) {
            validate_identity(
                    link.scene_path, link.stable_id,
                    robot.standalone_rigid_body ? "RigidBody3D" : "Link3D");
            for (const PhysicsShapeSnapshot& shape : link.collision_shapes) {
                validate_identity(shape.scene_path, shape.stable_id, "CollisionShape3D");
            }
        }
        for (const PhysicsJointSnapshot& joint : robot.joints) {
            validate_identity(joint.scene_path, joint.stable_id, "Joint3D");
        }
        for (const PhysicsSensorSnapshot& sensor : robot.sensors) {
            validate_identity(sensor.scene_path, sensor.stable_id, "Sensor3D");
        }
        for (const PhysicsAttachmentPadSnapshot& pad : robot.attachment_pads) {
            validate_identity(pad.scene_path, pad.stable_id, "AttachmentPad3D");
        }
    }
    for (const PhysicsShapeSnapshot& shape : compiled_scene->snapshot.loose_collision_shapes) {
        validate_identity(shape.scene_path, shape.stable_id, "CollisionShape3D");
    }
    for (const PhysicsSensorSnapshot& sensor : compiled_scene->snapshot.loose_sensors) {
        validate_identity(sensor.scene_path, sensor.stable_id, "Sensor3D");
    }
    for (const PhysicsAttachmentPadSnapshot& pad : compiled_scene->snapshot.loose_attachment_pads) {
        validate_identity(pad.scene_path, pad.stable_id, "AttachmentPad3D");
    }
    for (const PhysicsTerrainSnapshot& terrain : compiled_scene->snapshot.terrains) {
        validate_identity(terrain.scene_path, terrain.stable_id, "Terrain3D");
    }
    for (const PhysicsDeformableSnapshot& deformable : compiled_scene->snapshot.deformables) {
        validate_identity(deformable.scene_path, deformable.stable_id, "DeformableBody3D");
    }
    for (const PhysicsCouplingSnapshot& coupling : compiled_scene->snapshot.couplings) {
        validate_identity(coupling.scene_path, coupling.stable_id, "PhysicsCoupling");
    }

    for (const auto& attachment : compiled_scene->snapshot.deformable_attachments) {
        validate_identity(attachment.scene_path, attachment.stable_id, "DeformableAttachment3D");
    }

    std::unordered_set<std::string> robot_names;
    for (const PhysicsRobotSnapshot& robot : compiled_scene->snapshot.robots) {
        const std::string robot_path = fmt::format("/robots/{}", robot.name);
        valid = InsertUnique(robot.name, "robot", robot_path, &robot_names, compiled_scene) && valid;

        std::unordered_set<std::string> link_names;
        std::unordered_set<std::string> shape_names;
        for (const PhysicsLinkSnapshot& link : robot.links) {
            valid = InsertUnique(link.name,
                                 "link",
                                 fmt::format("{}/links/{}", robot_path, link.name),
                                 &link_names,
                                 compiled_scene) && valid;
            if (!std::isfinite(link.gravity_compensation) || link.gravity_compensation < 0.0) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              link.scene_path,
                              "Link3D gravity_compensation must be finite and non-negative.");
                valid = false;
            }
            if (!link.initial_linear_velocity.allFinite() || !link.initial_angular_velocity.allFinite()) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              link.scene_path,
                              "Link3D initial_linear_velocity and initial_angular_velocity must be finite.");
                valid = false;
            }
            for (const PhysicsShapeSnapshot& shape : link.collision_shapes) {
                valid = ValidateContactParameters(shape.material,
                                                  shape.contact_offset,
                                                  shape.rest_offset,
                                                  shape.scene_path,
                                                  compiled_scene) && valid;
                if (shape.name.empty()) {
                    continue;
                }
                valid = InsertUnique(shape.name,
                                     "collision shape",
                                     fmt::format("{}/links/{}/collision_shapes/{}",
                                                 robot_path,
                                                 link.name,
                                                 shape.name),
                                     &shape_names,
                                     compiled_scene) && valid;
            }
        }

        std::unordered_set<std::string> joint_names;
        std::unordered_map<std::string, const PhysicsJointSnapshot*> joints_by_name;
        for (const PhysicsJointSnapshot& joint : robot.joints) {
            const std::string joint_path = fmt::format("{}/joints/{}", robot_path, joint.name);
            valid = InsertUnique(joint.name, "joint", joint_path, &joint_names, compiled_scene) && valid;
            joints_by_name.emplace(joint.name, &joint);
            const std::array<RealType, 5> actuator_values{
                    joint.actuator_model.command_deadband,
                    joint.actuator_model.command_slew_rate,
                    joint.actuator_model.strength_scale,
                    joint.actuator_model.motor_velocity_limit,
                    joint.actuator_model.motor_stall_effort};
            if (!std::ranges::all_of(actuator_values, [](RealType value) {
                    return std::isfinite(value) && value >= 0.0;
                })) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              joint.scene_path,
                              "JointActuatorConfig values must be finite and non-negative.");
                valid = false;
            }
            if (!std::isfinite(joint.joint_reference_position)) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              joint.scene_path,
                              "Joint3D joint_reference_position must be finite.");
                valid = false;
            }
            if (!std::isfinite(joint.initial_position) || !std::isfinite(joint.initial_velocity)) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              joint.scene_path,
                              "Joint3D initial_position and initial_velocity must be finite.");
                valid = false;
            }
            const std::array<RealType, 4> mimic_response{
                    joint.mimic_stiffness,
                    joint.mimic_damping,
                    joint.mimic_compliance,
                    joint.mimic_damping_ratio};
            if (!IsValidConstraintImpedance(joint.mimic_impedance) ||
                !std::ranges::all_of(mimic_response, [](RealType value) {
                    return std::isfinite(value) && value >= 0.0;
                }) ||
                (!joint.mimic_joint.empty() &&
                 joint.mimic_stiffness == 0.0 && joint.mimic_damping == 0.0 &&
                 joint.mimic_damping_ratio <= 0.0)) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              joint.scene_path,
                              "Joint3D mimic constraint response and impedance curve must be valid.");
                valid = false;
            }
            if (!joint.parent_link.empty() && !link_names.contains(joint.parent_link)) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Warning,
                              joint_path,
                              fmt::format("Parent link '{}' is not authored in this robot.", joint.parent_link));
            }
            if (!joint.child_link.empty() && !link_names.contains(joint.child_link)) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Warning,
                              joint_path,
                              fmt::format("Child link '{}' is not authored in this robot.", joint.child_link));
            }
        }

        const auto is_single_dof = [](int raw_type) {
            const auto type = static_cast<JointType>(raw_type);
            return type == JointType::Revolute ||
                   type == JointType::Continuous ||
                   type == JointType::Prismatic;
        };
        for (const PhysicsJointSnapshot& joint : robot.joints) {
            if (joint.mimic_joint.empty()) {
                continue;
            }
            if (!std::isfinite(joint.mimic_multiplier) || !std::isfinite(joint.mimic_offset)) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              joint.scene_path,
                              "Joint3D mimic_multiplier and mimic_offset must be finite.");
                valid = false;
                continue;
            }
            if (!is_single_dof(joint.joint_type)) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              joint.scene_path,
                              fmt::format("Joint '{}' cannot use mimic_joint because it is not a 1-DoF Revolute/Continuous/Prismatic joint.",
                                          joint.name));
                valid = false;
                continue;
            }
            if (joint.mimic_joint == joint.name) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              joint.scene_path,
                              fmt::format("Joint '{}' cannot mimic itself.", joint.name));
                valid = false;
                continue;
            }
            const auto master_it = joints_by_name.find(joint.mimic_joint);
            if (master_it == joints_by_name.end()) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              joint.scene_path,
                              fmt::format("Mimic target joint '{}' is not authored in robot '{}'.",
                                          joint.mimic_joint, robot.name));
                valid = false;
                continue;
            }
            if (!is_single_dof(master_it->second->joint_type)) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              joint.scene_path,
                              fmt::format("Mimic target joint '{}' must be a 1-DoF Revolute/Continuous/Prismatic joint.",
                                          joint.mimic_joint));
                valid = false;
                continue;
            }
            // Detect mimic cycles (A -> B -> ... -> A).
            std::unordered_set<std::string> visited{joint.name};
            const PhysicsJointSnapshot* cursor = master_it->second;
            while (cursor != nullptr && !cursor->mimic_joint.empty()) {
                if (!visited.insert(cursor->name).second) {
                    AddDiagnostic(compiled_scene,
                                  PhysicsSceneCompileSeverity::Error,
                                  joint.scene_path,
                                  fmt::format("Cyclic mimic_joint chain involving '{}'.", joint.name));
                    valid = false;
                    break;
                }
                const auto next_it = joints_by_name.find(cursor->mimic_joint);
                cursor = next_it != joints_by_name.end() ? next_it->second : nullptr;
            }
        }

        std::unordered_set<std::string> sensor_names;
        for (const PhysicsSensorSnapshot& sensor : robot.sensors) {
            const std::string sensor_path = fmt::format("{}/sensors/{}", robot_path, sensor.name);
            valid = InsertUnique(sensor.name, "sensor", sensor_path, &sensor_names, compiled_scene) && valid;
            valid = ValidateSensorNoise(sensor, compiled_scene) && valid;
            if (!sensor.link_name.empty() && !link_names.contains(sensor.link_name)) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              sensor_path,
                              fmt::format("Sensor link '{}' is not authored in this robot.", sensor.link_name));
                valid = false;
            }
        }

        for (const auto& pair : robot.collision_exclusions) {
            if (pair[0].empty() || pair[1].empty() || pair[0] == pair[1] ||
                !link_names.contains(pair[0]) || !link_names.contains(pair[1])) {
                AddDiagnostic(
                        compiled_scene,
                        PhysicsSceneCompileSeverity::Warning,
                        fmt::format("{}/collision_exclusions", robot_path),
                        fmt::format("Collision exclusion pair ('{}', '{}') references an unknown or identical link in robot '{}'.",
                                    pair[0],
                                    pair[1],
                                    robot.name));
            }
        }

        std::unordered_map<std::string, const PhysicsLinkSnapshot*> links_by_name;
        links_by_name.reserve(robot.links.size());
        for (const PhysicsLinkSnapshot& link : robot.links) {
            links_by_name.emplace(link.name, &link);
        }

        std::unordered_set<std::string> pad_names;
        for (const PhysicsAttachmentPadSnapshot& pad : robot.attachment_pads) {
            const std::string pad_path = pad.scene_path.empty()
                                                 ? fmt::format("{}/attachment_pads/{}", robot_path, pad.name)
                                                 : pad.scene_path;
            valid = InsertUnique(pad.name, "attachment pad", pad_path, &pad_names, compiled_scene) && valid;
            if (pad.link_name.empty()) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              pad_path,
                              fmt::format("AttachmentPad3D '{}' must be mounted under a physical Link3D.",
                                          pad.name));
                valid = false;
            } else {
                const auto link_it = links_by_name.find(pad.link_name);
                if (link_it == links_by_name.end()) {
                    AddDiagnostic(compiled_scene,
                                  PhysicsSceneCompileSeverity::Error,
                                  pad_path,
                                  fmt::format("AttachmentPad3D '{}' parent link '{}' is not authored in robot '{}'.",
                                              pad.name, pad.link_name, robot.name));
                    valid = false;
                } else if (link_it->second->role == PhysicsLinkRole::VirtualRoot) {
                    AddDiagnostic(compiled_scene,
                                  PhysicsSceneCompileSeverity::Error,
                                  pad_path,
                                  fmt::format("AttachmentPad3D '{}' cannot be mounted on VirtualRoot link '{}'.",
                                              pad.name, pad.link_name));
                    valid = false;
                }
            }
            if (!pad.pad_normal.allFinite() || pad.pad_normal.squaredNorm() <= 1.0e-18) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              pad_path,
                              "AttachmentPad3D pad_normal must be finite and non-zero.");
                valid = false;
            }
            if (!std::isfinite(pad.pad_radius) || pad.pad_radius <= 0.0 ||
                !std::isfinite(pad.engagement_distance) || pad.engagement_distance <= 0.0 ||
                !std::isfinite(pad.max_alignment_angle_deg) || pad.max_alignment_angle_deg <= 0.0 ||
                pad.max_alignment_angle_deg > 90.0) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              pad_path,
                              "AttachmentPad3D geometry parameters (pad_radius, engagement_distance, max_alignment_angle_deg) must be finite and in valid range.");
                valid = false;
            }
            if (pad.contact_point_offsets.empty() ||
                !std::ranges::all_of(pad.contact_point_offsets,
                                     [](const Vector3d& v) { return v.allFinite(); })) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              pad_path,
                              "AttachmentPad3D contact_point_offsets must be non-empty and finite.");
                valid = false;
            } else if (pad.min_engaged_points == 0 ||
                       pad.min_engaged_points > pad.contact_point_offsets.size()) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              pad_path,
                              fmt::format("AttachmentPad3D '{}' min_engaged_points ({}) must be in [1, {}].",
                                          pad.name, pad.min_engaged_points, pad.contact_point_offsets.size()));
                valid = false;
            }
            if (!std::isfinite(pad.max_normal_tension_n) || pad.max_normal_tension_n <= 0.0 ||
                !std::isfinite(pad.max_tangential_shear_n) || pad.max_tangential_shear_n <= 0.0 ||
                !std::isfinite(pad.max_total_force_n) || pad.max_total_force_n < 0.0 ||
                !std::isfinite(pad.max_peel_moment_nm) || pad.max_peel_moment_nm <= 0.0 ||
                !std::isfinite(pad.max_twist_moment_nm) || pad.max_twist_moment_nm <= 0.0 ||
                !std::isfinite(pad.max_total_torque_nm) || pad.max_total_torque_nm < 0.0 ||
                !std::isfinite(pad.overload_break_time_s) || pad.overload_break_time_s < 0.0) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              pad_path,
                              "AttachmentPad3D component holding limits must be positive, optional total limits and overload_break_time_s must be finite and non-negative.");
                valid = false;
            }
            std::string comp_err;
            if (!ValidateDynamicAttachmentCompliance(pad.compliance, pad.constraint_type, &comp_err)) {
                AddDiagnostic(compiled_scene,
                              PhysicsSceneCompileSeverity::Error,
                              pad_path,
                              comp_err.empty() ? "AttachmentPad3D constraint compliance parameters are invalid."
                                               : comp_err);
                valid = false;
            }
        }
    }

    for (const PhysicsAttachmentPadSnapshot& pad : compiled_scene->snapshot.loose_attachment_pads) {
        AddDiagnostic(compiled_scene,
                      PhysicsSceneCompileSeverity::Error,
                      pad.scene_path,
                      fmt::format("AttachmentPad3D '{}' must be mounted under a Link3D inside a Robot3D or RigidBody3D.",
                                  pad.name));
        valid = false;
    }

    for (const PhysicsShapeSnapshot& shape : compiled_scene->snapshot.loose_collision_shapes) {
        valid = ValidateContactParameters(shape.material,
                                          shape.contact_offset,
                                          shape.rest_offset,
                                          shape.scene_path,
                                          compiled_scene) && valid;
    }
    for (const PhysicsSensorSnapshot& sensor : compiled_scene->snapshot.loose_sensors) {
        valid = ValidateSensorNoise(sensor, compiled_scene) && valid;
    }
    for (const PhysicsTerrainSnapshot& terrain : compiled_scene->snapshot.terrains) {
        valid = ValidateContactParameters(terrain.material,
                                          terrain.contact_offset,
                                          terrain.rest_offset,
                                          terrain.scene_path,
                                          compiled_scene) && valid;
    }
    std::unordered_set<std::string> coupled_links;
    for (const PhysicsCouplingSnapshot& coupling : compiled_scene->snapshot.couplings) {
        if (!coupling.enabled) {
            continue;
        }
        if (coupling.rigid_link_path.empty() || !std::isfinite(coupling.force_scale) ||
            coupling.force_scale < 0.0 || !std::isfinite(coupling.torque_scale) ||
            coupling.torque_scale < 0.0) {
            AddDiagnostic(compiled_scene,
                          PhysicsSceneCompileSeverity::Error,
                          coupling.scene_path,
                          "Enabled PhysicsCoupling requires a valid rigid body path and finite, "
                          "non-negative force scales.");
            valid = false;
        } else if (!coupled_links.insert(coupling.rigid_link_path).second) {
            AddDiagnostic(compiled_scene,
                          PhysicsSceneCompileSeverity::Error,
                          coupling.scene_path,
                          "Multiple enabled PhysicsCoupling nodes target the same rigid body.");
            valid = false;
        }
    }

    compiled_scene->snapshot.authored_world_settings.reset();
    compiled_scene->snapshot.authored_world_settings_path.clear();
    std::vector<const PhysicsSettingsSnapshot*> enabled_physics_settings;
    for (const PhysicsSettingsSnapshot& entry : compiled_scene->snapshot.physics_settings) {
        if (entry.enabled) {
            enabled_physics_settings.push_back(&entry);
        }
    }
    if (enabled_physics_settings.size() > 1) {
        std::string paths;
        for (std::size_t i = 0; i < enabled_physics_settings.size(); ++i) {
            if (i > 0) paths += ", ";
            paths += enabled_physics_settings[i]->scene_path;
        }
        AddDiagnostic(compiled_scene,
                      PhysicsSceneCompileSeverity::Error,
                      enabled_physics_settings[1]->scene_path,
                      fmt::format("Scene contains {} enabled PhysicsSettings nodes ({}); "
                                  "at most one enabled PhysicsSettings node is permitted per physics world.",
                                  enabled_physics_settings.size(),
                                  paths));
        valid = false;
    } else if (enabled_physics_settings.size() == 1) {
        const PhysicsSettingsSnapshot& active = *enabled_physics_settings.front();
        std::string settings_error;
        if (!ValidatePhysicsWorldSettings(active.settings, &settings_error)) {
            AddDiagnostic(compiled_scene,
                          PhysicsSceneCompileSeverity::Error,
                          active.scene_path,
                          fmt::format("Invalid PhysicsSettings '{}': {}", active.scene_path, settings_error));
            valid = false;
        } else {
            compiled_scene->snapshot.authored_world_settings = active.settings;
            compiled_scene->snapshot.authored_world_settings_path = active.scene_path;
        }
    }

    if (compiled_scene->snapshot.robots.size() != compiled_scene->bindings.robots.size()) {
        AddDiagnostic(compiled_scene,
                      PhysicsSceneCompileSeverity::Error,
                      "/bindings",
                      "Physics snapshot and scene binding robot counts differ.");
        valid = false;
    }
    return valid;
}

} // namespace

std::uint64_t PhysicsSceneCompiler::GetSensorPreviewFingerprint(const Node* scene_root) {
    std::uint64_t hash = scene_root == nullptr ? 0 : std::uint64_t(scene_root->GetInstanceId());
    const auto scalar = [&](auto value) {
        hash ^= std::hash<decltype(value)>{}(value) + UINT64_C(0x9e3779b97f4a7c15) + (hash << 6) + (hash >> 2);
    };
    const auto matrix = [&](const auto& value) {
        for (Eigen::Index i = 0; i < value.size(); ++i) {
            scalar(value.data()[i]);
        }
    };
    const auto visit = [&](const auto& self, const Node* node, const Affine3& parent, bool parent_visible) -> void {
        if (node == nullptr) {
            return;
        }
        const auto* node3d = Object::PointerCastTo<Node3D>(node);
        const Affine3 transform = ResolveNodeGlobalTransform(node3d, parent);
        const bool visible = parent_visible && (node3d == nullptr || node3d->IsVisible());
        if (const auto* sensor = Object::PointerCastTo<Sensor3D>(node)) {
            scalar(std::uint64_t(node->GetInstanceId()));
            matrix(transform.matrix());
            scalar(visible);
            scalar(sensor->IsEnabled());
            scalar(sensor->ShouldVisualizeDebug());
            scalar(sensor->GetDebugMarkerRadius());
            scalar(sensor->GetNoiseStddev());
            scalar(sensor->GetSensorPeriod());
            const auto& noise = sensor->GetNoiseModel();
            scalar(noise.IsValid() ? std::uint64_t(noise->GetInstanceId()) : 0);
            scalar(noise.IsValid() ? noise->GetRevision() : 0);
            if (const auto* ray = Object::PointerCastTo<RayCastSensor3D>(sensor)) {
                scalar(ray->GetPatternMode());
                matrix(ray->GetGridSize());
                scalar(ray->GetGridResolution());
                scalar(ray->GetRayAlignment());
                matrix(ray->GetRayDirection());
                scalar(ray->IsRayDirectionWorldSpace());
                scalar(ray->GetMaxDistance());
                scalar(ray->GetSampleOffsets().size());
                for (const auto& offset : ray->GetSampleOffsets()) {
                    matrix(offset);
                }
                if (const auto* height = Object::PointerCastTo<TerrainHeightSensor3D>(ray)) {
                    scalar(height->GetReductionMode());
                }
            }
        } else if (const auto* terrain = Object::PointerCastTo<Terrain3D>(node)) {
            scalar(std::uint64_t(node->GetInstanceId()));
            matrix(transform.matrix());
            scalar(terrain->GetGeometryRevision());
            scalar(terrain->GetCollisionLayer());
            scalar(terrain->GetCollisionMask());
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self(self, node->GetChild(static_cast<int>(i)), transform, visible);
        }
    };
    visit(visit, scene_root, Affine3::Identity(), true);
    return hash;
}

PhysicsSceneSnapshot PhysicsSceneCompiler::CaptureSensorPreview(const Node* scene_root) {
    PhysicsSceneSnapshot snapshot;
    const auto visit = [&](const auto& self, const Node* node, const Affine3& parent, bool parent_visible) -> void {
        if (node == nullptr) {
            return;
        }
        const auto* node3d = Object::PointerCastTo<Node3D>(node);
        const Affine3 transform = ResolveNodeGlobalTransform(node3d, parent);
        const bool visible = parent_visible && (node3d == nullptr || node3d->IsVisible());
        if (const auto* sensor = Object::PointerCastTo<RayCastSensor3D>(node)) {
            if (visible && sensor->IsEnabled() && sensor->ShouldVisualizeDebug()) {
                snapshot.loose_sensors.push_back(CaptureSensorSnapshot(sensor, {}, transform));
            }
        } else if (const auto* terrain = Object::PointerCastTo<Terrain3D>(node)) {
            snapshot.terrains.push_back(CaptureTerrainSnapshot(terrain, transform));
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self(self, node->GetChild(static_cast<int>(i)), transform, visible);
        }
    };
    visit(visit, scene_root, Affine3::Identity(), true);
    snapshot.total_sensor_count = snapshot.loose_sensors.size();
    snapshot.total_terrain_count = snapshot.terrains.size();
    AssignStableIds(&snapshot, scene_root);
    return snapshot;
}

bool PhysicsSceneCompiler::Compile(const Node* scene_root,
                                   CompiledPhysicsScene* compiled_scene,
                                   std::string* error) {
    if (compiled_scene == nullptr) {
        if (error != nullptr) {
            *error = "Cannot compile a physics scene into a null output.";
        }
        return false;
    }

    *compiled_scene = {};
    if (scene_root == nullptr || scene_root->IsDeletedInUndo()) {
        if (error != nullptr) {
            *error = scene_root == nullptr
                    ? "Cannot compile a physics scene from a null scene root."
                    : "Cannot compile a physics scene from a deleted-in-undo scene root.";
        }
        return false;
    }

    compiled_scene->bindings.scene_root_id = scene_root->GetInstanceId();
    compiled_scene->snapshot.scene_name = scene_root->GetName();
    try {
        const Affine3 initial_parent_transform = ResolveParentGlobalTransformForCompile(scene_root);
        CollectSceneNodes(scene_root, &compiled_scene->snapshot,
                          &compiled_scene->bindings, initial_parent_transform);
    } catch (const CaptureError& failure) {
        AddDiagnostic(compiled_scene, PhysicsSceneCompileSeverity::Error, failure.path, failure.what());
        if (error) *error = failure.path + ": " + failure.what();
        return false;
    }
    // Resolve attachment frames from captured transforms, including detached scenes.
    const auto resolve_tactile = [&](PhysicsSensorSnapshot& sensor) {
        if (!sensor.tactile || sensor.tactile->attachment_link_path.empty()) return;
        for (const auto& robot : compiled_scene->snapshot.robots) {
            for (const auto& link : robot.links) {
                if (link.scene_path == sensor.tactile->attachment_link_path) {
                    sensor.tactile->attachment_transform = link.global_transform.inverse() * sensor.global_transform;
                    return;
                }
            }
        }
    };
    for (auto& robot : compiled_scene->snapshot.robots)
        for (auto& sensor : robot.sensors) resolve_tactile(sensor);
    for (auto& sensor : compiled_scene->snapshot.loose_sensors) resolve_tactile(sensor);

    compiled_scene->snapshot.required_dynamic_weld_slots = 0;
    compiled_scene->snapshot.required_dynamic_connect_slots = 0;
    for (const auto& robot : compiled_scene->snapshot.robots) {
        for (const auto& pad : robot.attachment_pads) {
            if (!pad.enabled) continue;
            if (pad.constraint_type == DynamicAttachmentType::Connect) {
                ++compiled_scene->snapshot.required_dynamic_connect_slots;
            } else {
                ++compiled_scene->snapshot.required_dynamic_weld_slots;
            }
        }
    }
    AssignStableIds(&compiled_scene->snapshot, scene_root);
    if (!ValidateCompiledScene(compiled_scene)) {
        if (error != nullptr) {
            const auto diagnostic = std::find_if(
                    compiled_scene->diagnostics.begin(),
                    compiled_scene->diagnostics.end(),
                    [](const PhysicsSceneCompileDiagnostic& candidate) {
                        return candidate.severity == PhysicsSceneCompileSeverity::Error;
                    });
            *error = diagnostic != compiled_scene->diagnostics.end()
                             ? fmt::format("{}: {}", diagnostic->path, diagnostic->message)
                             : "Physics scene compilation failed validation.";
        }
        return false;
    }

    if (error != nullptr) {
        error->clear();
    }
    return true;
}

} // namespace gobot
