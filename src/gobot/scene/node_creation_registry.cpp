/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/node_creation_registry.hpp"

#include <algorithm>
#include <utility>

#include "gobot/scene/attachment_pad_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/deformable_attachment_3d.hpp"
#include "gobot/scene/deformable_body_3d.hpp"
#include "gobot/scene/environment_3d.hpp"
#include "gobot/scene/gaussian_splat_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/light_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/physics_coupling.hpp"
#include "gobot/scene/physics_settings.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/sensor_3d.hpp"
#include "gobot/scene/tactile_sensor_3d.hpp"
#include "gobot/scene/terrain_3d.hpp"
#include "gobot/scene/velocity_command_debug_3d.hpp"

namespace gobot {

namespace {

std::vector<NodeCreationEntry>& MutableNodeTypes() {
    static std::vector<NodeCreationEntry> node_types;
    return node_types;
}

bool& BuiltInsRegistered() {
    static bool registered = false;
    return registered;
}

template <typename T>
Node* CreateNodeInstance() {
    return Object::New<T>();
}

template <typename T>
Node* CreateMeshInstanceWithMesh(std::string name) {
    auto* node = Object::New<MeshInstance3D>();
    node->SetName(std::move(name));
    node->SetMesh(MakeRef<T>());
    return node;
}

} // namespace

bool NodeCreationRegistry::RegisterNodeType(NodeCreationEntry entry) {
    if (entry.id.empty() || !entry.create) {
        return false;
    }

    auto& node_types = MutableNodeTypes();
    const auto existing = std::find_if(node_types.begin(), node_types.end(),
                                       [&entry](const NodeCreationEntry& item) {
                                           return item.id == entry.id;
                                       });
    if (existing != node_types.end()) {
        *existing = std::move(entry);
        return true;
    }

    node_types.push_back(std::move(entry));
    return true;
}

const std::vector<NodeCreationEntry>& NodeCreationRegistry::GetNodeTypes() {
    EnsureBuiltInNodeTypesRegistered();
    return MutableNodeTypes();
}

const NodeCreationEntry* NodeCreationRegistry::FindNodeType(const std::string& id) {
    const auto& node_types = GetNodeTypes();
    const auto iter = std::find_if(node_types.begin(), node_types.end(),
                                   [&id](const NodeCreationEntry& item) {
                                       return item.id == id;
                                   });
    return iter == node_types.end() ? nullptr : &(*iter);
}

Node* NodeCreationRegistry::CreateNode(const std::string& id) {
    const auto* entry = FindNodeType(id);
    return entry == nullptr ? nullptr : entry->create();
}

void NodeCreationRegistry::EnsureBuiltInNodeTypesRegistered() {
    if (BuiltInsRegistered()) {
        return;
    }

    BuiltInsRegistered() = true;

    RegisterNodeType({
        "Node",
        "Node",
        "",
        "Base scene node for hierarchy and lifecycle.",
        []() -> Node* { return CreateNodeInstance<Node>(); }
    });

    RegisterNodeType({
        "Node3D",
        "Node3D",
        "Node",
        "3D scene node with local transform, global transform, and visibility.",
        []() -> Node* { return CreateNodeInstance<Node3D>(); }
    });

    RegisterNodeType({
        "PhysicsCoupling",
        "Physics Coupling",
        "Node",
        "Explicit rigid-body interface between rigid and deformable physics solvers.",
        []() -> Node* { return CreateNodeInstance<PhysicsCoupling>(); }
    });

    RegisterNodeType({
        "PhysicsSettings",
        "Physics Settings",
        "Node",
        "Scene-level physics world configuration (gravity, time step, solver, flags, dynamic attachment pool).",
        []() -> Node* { return CreateNodeInstance<PhysicsSettings>(); }
    });

    RegisterNodeType({
        "DeformableAttachment3D",
        "Deformable Attachment",
        "Node",
        "Finite-element vertex attachment to a rigid Link3D.",
        []() -> Node* { return CreateNodeInstance<DeformableAttachment3D>(); }
    });

    RegisterNodeType({
        "AttachmentPad3D",
        "AttachmentPad3D",
        "Node3D",
        "Declarative rigid-body attachment pad (vacuum, magnetic) mounted on a Link3D.",
        []() -> Node* { return CreateNodeInstance<AttachmentPad3D>(); }
    });

    RegisterNodeType({
        "Camera3D",
        "Camera3D",
        "Node3D",
        "Pinhole perspective camera used by viewports and render products.",
        []() -> Node* { return CreateNodeInstance<Camera3D>(); }
    });

    RegisterNodeType({
        "MeshInstance3D",
        "MeshInstance3D",
        "Node3D",
        "3D node that renders a mesh resource.",
        []() -> Node* { return CreateNodeInstance<MeshInstance3D>(); }
    });

    RegisterNodeType({
        "GaussianSplat3D",
        "Gaussian Splat Environment",
        "Node3D",
        "Inference-only 3D Gaussian environment background.",
        []() -> Node* { return CreateNodeInstance<GaussianSplat3D>(); }
    });

    RegisterNodeType({
        "Environment3D",
        "Environment3D",
        "Node3D",
        "Scene environment colors, HDR lighting, ambient intensity, and exposure.",
        []() -> Node* { return CreateNodeInstance<Environment3D>(); }
    });

    RegisterNodeType({
        "Light3D",
        "Light3D",
        "Node3D",
        "Base node for authored scene lights.",
        []() -> Node* { return CreateNodeInstance<Light3D>(); }
    });

    RegisterNodeType({
        "DirectionalLight3D",
        "Directional Light",
        "Light3D",
        "Infinite directional light.",
        []() -> Node* { return CreateNodeInstance<DirectionalLight3D>(); }
    });

    RegisterNodeType({
        "PointLight3D",
        "Point Light",
        "Light3D",
        "Finite-range omnidirectional point light.",
        []() -> Node* { return CreateNodeInstance<PointLight3D>(); }
    });

    RegisterNodeType({
        "SpotLight3D",
        "Spot Light",
        "PointLight3D",
        "Finite-range conical spot light.",
        []() -> Node* { return CreateNodeInstance<SpotLight3D>(); }
    });

    RegisterNodeType({
        "CollisionShape3D",
        "CollisionShape3D",
        "Node3D",
        "3D node that provides collision geometry for physics and collision queries.",
        []() -> Node* { return CreateNodeInstance<CollisionShape3D>(); }
    });

    RegisterNodeType({
        "Terrain3D",
        "Terrain3D",
        "Node3D",
        "3D terrain node with primitive and heightfield collision surfaces.",
        []() -> Node* { return CreateNodeInstance<Terrain3D>(); }
    });

    RegisterNodeType({
        "Robot3D",
        "Robot3D",
        "Node3D",
        "Root node for an imported or authored robot model.",
        []() -> Node* { return CreateNodeInstance<Robot3D>(); }
    });

    RegisterNodeType({
        "Link3D",
        "Link3D",
        "Node3D",
        "Robot link node with inertial metadata and visual/collision children.",
        []() -> Node* { return CreateNodeInstance<Link3D>(); }
    });

    RegisterNodeType({
        "RigidBody3D",
        "Rigid Body",
        "Link3D",
        "Standalone free rigid body with inertial, visual, and collision children.",
        []() -> Node* { return CreateNodeInstance<RigidBody3D>(); }
    });

    RegisterNodeType({
        "Joint3D",
        "Joint3D",
        "Node3D",
        "Robot joint node that connects parent and child links.",
        []() -> Node* { return CreateNodeInstance<Joint3D>(); }
    });

    RegisterNodeType({
        "Sensor3D",
        "Sensor3D",
        "Node3D",
        "Base 3D sensor node with backend-neutral sampling properties.",
        []() -> Node* { return CreateNodeInstance<Sensor3D>(); }
    });

    RegisterNodeType({
        "DeformableBody3D",
        "Deformable Body",
        "Node3D",
        "Tetrahedral deformable body authored for device-native IPC simulation.",
        []() -> Node* { return CreateNodeInstance<DeformableBody3D>(); }
    });

    RegisterNodeType({
        "TactileSensor3D",
        "Tactile Sensor",
        "Sensor3D",
        "Deformable gel tactile sensor with explicit image and marker configuration.",
        []() -> Node* { return CreateNodeInstance<TactileSensor3D>(); }
    });

    RegisterNodeType({
        "VelocityCommandDebug3D",
        "Velocity Command Debug",
        "Node3D",
        "3D debug node for commanded and measured velocity-control state.",
        []() -> Node* { return CreateNodeInstance<VelocityCommandDebug3D>(); }
    });

    RegisterNodeType({
        "IMUSensor3D",
        "IMU Sensor",
        "Sensor3D",
        "3D inertial sensor node for orientation, angular velocity, linear velocity, and linear acceleration.",
        []() -> Node* { return CreateNodeInstance<IMUSensor3D>(); }
    });

    RegisterNodeType({
        "AngularMomentumSensor3D",
        "Angular Momentum Sensor",
        "Sensor3D",
        "3D sensor node for subtree angular momentum.",
        []() -> Node* { return CreateNodeInstance<AngularMomentumSensor3D>(); }
    });

    RegisterNodeType({
        "ContactSensor3D",
        "Contact Sensor",
        "Sensor3D",
        "3D contact sensor node for contact force or touch intensity.",
        []() -> Node* { return CreateNodeInstance<ContactSensor3D>(); }
    });

    RegisterNodeType({
        "RayCastSensor3D",
        "RayCast Sensor",
        "Sensor3D",
        "3D raycast sensor with authored ray sample offsets and direction.",
        []() -> Node* { return CreateNodeInstance<RayCastSensor3D>(); }
    });

    RegisterNodeType({
        "TerrainHeightSensor3D",
        "Terrain Height Sensor",
        "RayCastSensor3D",
        "3D terrain raycast sensor that reports vertical clearance from each sample frame to the terrain hit point.",
        []() -> Node* { return CreateNodeInstance<TerrainHeightSensor3D>(); }
    });

    RegisterNodeType({
        "HeightScanner3D",
        "Height Scanner",
        "TerrainHeightSensor3D",
        "Compatibility terrain height scanner. Prefer TerrainHeightSensor3D for new scenes.",
        []() -> Node* { return CreateNodeInstance<HeightScanner3D>(); }
    });

    RegisterNodeType({
        "BoxMeshInstance3D",
        "Box Mesh",
        "MeshInstance3D",
        "MeshInstance3D preset with a BoxMesh resource assigned.",
        []() -> Node* { return CreateMeshInstanceWithMesh<BoxMesh>("Box"); }
    });

    RegisterNodeType({
        "CylinderMeshInstance3D",
        "Cylinder Mesh",
        "MeshInstance3D",
        "MeshInstance3D preset with a CylinderMesh resource assigned.",
        []() -> Node* { return CreateMeshInstanceWithMesh<CylinderMesh>("Cylinder"); }
    });

    RegisterNodeType({
        "SphereMeshInstance3D",
        "Sphere Mesh",
        "MeshInstance3D",
        "MeshInstance3D preset with a SphereMesh resource assigned.",
        []() -> Node* { return CreateMeshInstanceWithMesh<SphereMesh>("Sphere"); }
    });

}

} // namespace gobot
