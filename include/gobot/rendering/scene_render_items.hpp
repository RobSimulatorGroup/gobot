/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/camera_types.hpp"
#include "gobot/core/color.hpp"
#include "gobot/core/io/image.hpp"
#include "gobot/core/math/geometry.hpp"
#include "gobot/core/math/aabb.hpp"
#include "gobot/core/math/matrix.hpp"
#include "gobot/core/object_id.hpp"
#include "gobot/physics/physics_types.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/mesh.hpp"
#include "gobot/scene/resources/gaussian_splat.hpp"
#include "gobot/scene/resources/shape_3d.hpp"
#include "gobot/scene/resources/texture.hpp"

#include "gobot_export.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gobot {

class Camera3D;
class Node;
class Node3D;
class Terrain3D;

struct RenderImageSnapshot {
    ObjectID image_id;
    std::uint64_t revision = 0;
    std::shared_ptr<const ImageStorageData> storage;

    [[nodiscard]] bool IsValid() const {
        return image_id.IsValid() && storage != nullptr && storage->width > 0 && storage->height > 0;
    }
};

struct RenderTextureSnapshot {
    ObjectID texture_id;
    std::uint64_t revision = 0;
    RenderImageSnapshot image;
    TextureFilter min_filter = TextureFilter::Linear;
    TextureFilter mag_filter = TextureFilter::Linear;
    TextureWrap wrap_u = TextureWrap::Repeat;
    TextureWrap wrap_v = TextureWrap::Repeat;

    [[nodiscard]] bool IsValid() const { return texture_id.IsValid() && image.IsValid(); }
};

struct RenderMaterialSnapshot {
    ObjectID material_id;
    std::uint64_t revision = 0;
    Color albedo{0.66f, 0.78f, 0.95f, 1.0f};
    RealType metallic = 0.0;
    RealType roughness = 0.5;
    RealType specular = 0.5;
    RenderTextureSnapshot albedo_texture;
    RenderTextureSnapshot metallic_roughness_texture;
    RenderTextureSnapshot normal_texture;
    RealType normal_scale = 1.0;
    RenderTextureSnapshot occlusion_texture;
    RealType occlusion_strength = 1.0;
    Color emissive{0.0f, 0.0f, 0.0f, 1.0f};
    RenderTextureSnapshot emissive_texture;
    AlphaMode alpha_mode = AlphaMode::Opaque;
    RealType alpha_cutoff = 0.5;
    bool double_sided = false;
};

struct VisualMeshRenderItem {
    ObjectID object_id;
    std::uint32_t instance_id = 0;
    std::uint32_t semantic_id = 0;
    std::string instance_path;
    std::string semantic_label;
    ObjectID mesh_id;
    std::uint64_t mesh_revision = 0;
    std::uint64_t mesh_topology_revision = 0;
    std::size_t surface_index = 0;
    std::shared_ptr<const MeshGeometry> geometry;
    Matrix4 model = Matrix4::Identity();
    AABB world_bounds;
    RenderMaterialSnapshot material;
    bool visible_in_rgb = true;
    bool cast_shadow = true;

    [[nodiscard]] const MeshSurfaceGeometry* GetSurface() const {
        return geometry != nullptr && surface_index < geometry->surfaces.size()
                       ? &geometry->surfaces[surface_index]
                       : nullptr;
    }
};

struct GaussianSplatRenderItem {
    ObjectID object_id;
    ObjectID resource_id;
    std::uint64_t resource_revision = 0;
    std::string source_path;
    Matrix4 model = Matrix4::Identity();
    AABB world_bounds;
    std::shared_ptr<const GaussianSplatData> data;

    [[nodiscard]] bool IsValid() const {
        return object_id.IsValid() && resource_id.IsValid() && data != nullptr && data->IsValid();
    }
};

struct CollisionDebugRenderItem {
    Ref<Shape3D> shape;
    Affine3 transform = Affine3::Identity();
};

struct SceneRenderItems {
    std::vector<VisualMeshRenderItem> visual_meshes;
    std::vector<GaussianSplatRenderItem> gaussian_splats;
    std::vector<CollisionDebugRenderItem> collision_shapes;
    std::map<std::uint32_t, std::string> instance_paths;
    std::map<std::uint32_t, std::string> semantic_labels;
};

struct RenderCameraSnapshot {
    Matrix4 view = Matrix4::Identity();
    Matrix4 projection = Matrix4::Identity();
    Matrix4 view_projection = Matrix4::Identity();
    Vector3 world_position = Vector3::Zero();
    RealType z_near = 0.05;
    RealType z_far = 4000.0;
};

enum class RenderViewMode {
    Viewport,
    Minimal
};

struct RenderEnvironmentSnapshot {
    Color clear_color{0.075f, 0.08f, 0.09f, 1.0f};
    Color sky_color{0.58f, 0.67f, 0.78f, 1.0f};
    Color ground_color{0.09f, 0.095f, 0.105f, 1.0f};
    Color directional_light_color{1.0f, 0.96f, 0.9f, 1.0f};
    Vector3 directional_light_direction{0.35, 0.45, 0.82};
    RealType directional_light_intensity = 1.4;
    RealType ambient_intensity = 0.38;
    RealType exposure = 0.9;
    RenderTextureSnapshot environment_texture;
    Matrix3 environment_rotation = Matrix3::Identity();
    RealType environment_intensity = 1.0;
};

enum class RenderLightType {
    Directional,
    Point,
    Spot
};

struct RenderLightSnapshot {
    ObjectID light_id;
    RenderLightType type = RenderLightType::Directional;
    Vector3 position = Vector3::Zero();
    Vector3 direction = Vector3::UnitZ();
    Color color{1.0f, 1.0f, 1.0f, 1.0f};
    RealType intensity = 1.0;
    RealType range = 0.0;
    RealType inner_angle = 0.0;
    RealType outer_angle = 0.0;
    bool shadow_enabled = false;
    RealType shadow_bias = 0.002;
    RealType shadow_normal_bias = 0.01;
};

struct SceneRenderFingerprints {
    std::uint64_t topology = 0;
    std::uint64_t geometry = 0;
    std::uint64_t transforms = 0;
    std::uint64_t materials = 0;
    std::uint64_t camera = 0;
    std::uint64_t lighting = 0;
    std::uint64_t combined = 0;
};

// Immutable camera-independent input shared by all views of an authored scene.
// Backends must not traverse or retain the authored Scene tree.
struct RenderSceneSnapshot {
    std::vector<VisualMeshRenderItem> visual_meshes;
    std::vector<GaussianSplatRenderItem> gaussian_splats;
    std::string gaussian_splat_error;
    RenderEnvironmentSnapshot environment;
    std::vector<RenderLightSnapshot> lights;
    std::map<std::uint32_t, std::string> instance_paths;
    std::map<std::uint32_t, std::string> semantic_labels;
    SceneRenderFingerprints fingerprints;
};

struct RenderViewSnapshot {
    RenderCameraSnapshot camera;
    RenderViewMode mode = RenderViewMode::Viewport;
    std::uint64_t fingerprint = 0;
};

// Compatibility snapshot for callers that still request a scene and camera in
// one object. New render paths should pass RenderSceneSnapshot and
// RenderViewSnapshot independently.
struct SceneRenderSnapshot {
    std::vector<VisualMeshRenderItem> visual_meshes;
    std::vector<GaussianSplatRenderItem> gaussian_splats;
    std::string gaussian_splat_error;
    RenderCameraSnapshot camera;
    RenderEnvironmentSnapshot environment;
    std::vector<RenderLightSnapshot> lights;
    std::map<std::uint32_t, std::string> instance_paths;
    std::map<std::uint32_t, std::string> semantic_labels;
    SceneRenderFingerprints fingerprints;
};

struct GOBOT_EXPORT CapturedCameraPose {
    ObjectID camera_id;
    std::string name;
    std::string scene_path;
    std::string frame_id;
    bool orthographic = false;
    double ortho_size = 2.0;
    CameraIntrinsics intrinsics;
    CameraExtrinsics extrinsics;
    double stereo_baseline_m = 0.0;

    [[nodiscard]] CameraIntrinsics ComputeIntrinsicsForResolution(int width, int height) const;
    [[nodiscard]] Matrix4 ComputeProjectionForResolution(int width, int height) const;
    [[nodiscard]] CameraExtrinsics ComputeStereoEyeExtrinsics(
            StereoEye eye,
            double baseline_override_m = -1.0) const;
};

// Immutable single-snapshot bundle sharing one RenderSceneSnapshot, all captured
// Camera3D poses, and the matching frozen PhysicsSceneState (link poses, joint states,
// dynamic attachments, and AttachmentPad3D wrenches/overload states) for synchronized
// multi-camera and physics/tactile observations decoupled from live stepping.
struct GOBOT_EXPORT ObservationSceneSnapshot {
    RenderSceneSnapshot render_scene;
    std::vector<CapturedCameraPose> cameras;
    std::shared_ptr<const PhysicsSceneState> physics_state;
    double simulation_time = 0.0;
    std::uint64_t simulation_tick = 0;
    std::uint64_t simulation_epoch = 0;
    std::uint64_t environment_epoch = 0;
    std::uint32_t environment_id = 0;
    bool has_simulation_state = false;

    [[nodiscard]] const CapturedCameraPose* FindCameraById(ObjectID id) const;
    [[nodiscard]] const CapturedCameraPose* FindCameraByPath(std::string_view path) const;
    [[nodiscard]] const CapturedCameraPose* FindCameraByName(std::string_view name) const;
    [[nodiscard]] const PhysicsSceneState* GetPhysicsState() const { return physics_state.get(); }
    [[nodiscard]] const AttachmentPadState* FindAttachmentPad(const AttachmentPadRef& pad) const;
    [[nodiscard]] const AttachmentPadState* FindAttachmentPad(
            std::string_view robot_name,
            std::string_view pad_name) const;
    [[nodiscard]] const DynamicAttachmentState* FindDynamicAttachment(
            DynamicAttachmentHandle handle) const;
    [[nodiscard]] const DynamicAttachmentState* FindDynamicAttachmentById(
            std::string_view attachment_id) const;
    [[nodiscard]] const PhysicsLinkState* FindLinkState(
            std::string_view robot_name,
            std::string_view link_name) const;
};

GOBOT_EXPORT SceneRenderItems CollectSceneRenderItems(const Node* scene_root);
GOBOT_EXPORT RenderSceneSnapshot CaptureRenderSceneSnapshot(const Node* scene_root);
GOBOT_EXPORT ObservationSceneSnapshot CaptureObservationSnapshot(
        const Node* scene_root,
        double simulation_time = 0.0,
        std::uint64_t simulation_tick = 0,
        std::uint64_t simulation_epoch = 0,
        std::uint32_t environment_id = 0,
        bool has_simulation_state = false,
        std::uint64_t environment_epoch = 0);
GOBOT_EXPORT ObservationSceneSnapshot CaptureObservationSnapshotWithOverrides(
        const Node* scene_root,
        const std::unordered_map<const Node3D*, Affine3>& world_transform_overrides,
        double simulation_time = 0.0,
        std::uint64_t simulation_tick = 0,
        std::uint64_t simulation_epoch = 0,
        std::uint32_t environment_id = 0,
        bool has_simulation_state = false,
        std::uint64_t environment_epoch = 0,
        std::shared_ptr<const PhysicsSceneState> physics_state = nullptr);
GOBOT_EXPORT RenderViewSnapshot CaptureRenderViewSnapshot(const Camera3D& camera,
                                                          RenderViewMode mode = RenderViewMode::Viewport);
GOBOT_EXPORT RenderViewSnapshot CaptureRenderViewSnapshot(const Camera3D& camera,
                                                          int width,
                                                          int height,
                                                          RenderViewMode mode = RenderViewMode::Viewport);
GOBOT_EXPORT RenderViewSnapshot CaptureRenderViewSnapshot(const CameraIntrinsics& intrinsics,
                                                          const CameraExtrinsics& extrinsics,
                                                          RenderViewMode mode = RenderViewMode::Viewport);
GOBOT_EXPORT RenderViewSnapshot CaptureRenderViewSnapshot(const CapturedCameraPose& camera_pose,
                                                          int width = 0,
                                                          int height = 0,
                                                          RenderViewMode mode = RenderViewMode::Viewport);
GOBOT_EXPORT SceneRenderSnapshot CaptureSceneRenderSnapshot(const Node* scene_root,
                                                             const Camera3D& camera);

}
