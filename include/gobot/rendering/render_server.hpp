/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-23
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/object.hpp"
#include "gobot/core/color.hpp"
#include "gobot/core/math/matrix.hpp"
#include "gobot/core/rid.hpp"
#include "render_types.hpp"
#include "rendering_server_globals.hpp"
#include "renderer_viewport.hpp"
#include "scene_render_items.hpp"

#include <cstdint>
#include <vector>

namespace gobot {

#define RS RenderServer

class Camera3D;
class Node;
class PhysicsWorld;
struct PhysicsSceneState;
struct PhysicsWorldSettings;
class PhysicsDebugPreview;
struct DebugArrow;

class GOBOT_EXPORT RenderServer : public Object {
    GOBCLASS(RenderServer, Object)
public:
    RenderServer(RendererType p_renderer_type = RendererType::OpenGL46);

    ~RenderServer() override;

    RendererType GetRendererType();

    static RenderServer* GetInstance();

    // viewport
    RID ViewportCreate() {
        RID viewport = RSG::viewport->ViewportAllocate();
        RSG::viewport->ViewportInitialize(viewport);
        return viewport;
    }

    void ViewportSetSize(const RID& p_rid, int width, int height) {
        RSG::viewport->ViewportSetSize(p_rid, width, height);
    }

    void ViewportSetOutputMask(const RID& p_rid, std::uint32_t output_mask) {
        RSG::viewport->ViewportSetOutputMask(p_rid, output_mask);
    }

    void* GetRenderTargetColorTextureNativeHandle(const RID& p_view_port);

    std::vector<std::uint8_t> ReadViewportRgbPixels(const RID& p_view_port, bool p_flip_y = true);

    bool ReadViewportOutput(const RID& viewport,
                            RenderOutputType output,
                            void* destination,
                            std::size_t destination_size,
                            bool flip_y = true);

    // shader
    RID ShaderCreate(ShaderType p_shader_type) {
        RID shader = RSG::material_storage->ShaderAllocate();
        RSG::material_storage->ShaderInitialize(shader, p_shader_type);
        return shader;
    }

    // p_name and p_path is for error debug print.
    void ShaderSetCode(RID p_shader, const std::string &p_code, const std::string& p_name = "", const std::string& p_path = "") {
        RSG::material_storage->ShaderSetCode(p_shader, p_code, p_name, p_path);
    }

    std::string ShaderGetCode(RID p_shader) {
        return RSG::material_storage->ShaderGetCode(p_shader);
    }

    // shader program
    RID ShaderProgramCreate() {
        RID shader = RSG::material_storage->ShaderProgramAllocate();
        RSG::material_storage->ShaderProgramInitialize(shader);
        return shader;
    }

    void ShaderProgramSetRasterizerShader(RID p_shader_program,
                                          RID p_vs_shader,
                                          RID p_fs_shader,
                                          RID p_geometry_shader = {},
                                          RID p_tess_control_shader = {},
                                          RID p_tess_evaluation_shader = {},
                                          const std::string& p_name = "") {
        RSG::material_storage->ShaderProgramSetRasterizerShader(p_shader_program,
                                                                p_vs_shader,
                                                                p_fs_shader,
                                                                p_geometry_shader,
                                                                p_tess_control_shader,
                                                                p_tess_evaluation_shader,
                                                                p_name);
    }

    void ShaderProgramSetComputeShader(RID p_shader_program, RID p_comp_shader, const std::string& p_name = "") {
        RSG::material_storage->ShaderProgramSetComputeShader(p_shader_program,
                                                             p_comp_shader,
                                                             p_name);
    }

    RID ShaderProgramCreate(RID p_compute_shader) {
        RID shader = RSG::material_storage->ShaderProgramAllocate();
        RSG::material_storage->ShaderProgramInitialize(shader);
        return shader;
    }

    RID MaterialCreate() {
        RID material = RSG::material_storage->MaterialAllocate();
        RSG::material_storage->MaterialInitialize(material);
        return material;
    }

    RID MeshCreate();

    RID TextureCreate();

    void Texture2DInitialize(const RID& texture, const Ref<Image>& image);

    void TextureSetData(const RID& texture, const Ref<Image>& image);

    static bool HasInstance();

    void MeshSetBox(const RID& mesh, const Vector3& size);

    void MeshSetSurface(const RID& mesh,
                        const std::vector<Vector3>& vertices,
                        const std::vector<uint32_t>& indices,
                        const std::vector<Vector3>& normals,
                        const std::vector<Color>& colors = {});

    void MeshSetCylinder(const RID& mesh, RealType radius, RealType height, int radial_segments);

    void MeshSetSphere(const RID& mesh, RealType radius, int radial_segments, int rings);

    void RenderSceneToViewport(const RID& viewport, const Node* scene_root, const Camera3D* camera);

    void RenderSnapshotsToViewport(const RID& viewport,
                                   const RenderSceneSnapshot& scene,
                                   const RenderViewSnapshot& view);

    bool PrewarmSceneSnapshot(const RenderSceneSnapshot& scene,
                              std::size_t* item_cursor,
                              double budget_ms,
                              std::size_t max_items_per_call = 0);

    std::size_t ReleaseSceneSnapshotResources(const RenderSceneSnapshot& scene);

    void RenderOverlayMeshesToViewport(const RID& viewport,
                                       const Camera3D* camera,
                                       const std::vector<VisualMeshRenderItem>& items,
                                       const OverlayMeshPassOptions& options = {});

    void SetSceneRendererSettings(const SceneRendererSettings& settings);

    [[nodiscard]] SceneRendererSettings GetSceneRendererSettings() const;

    [[nodiscard]] SceneRendererCapabilities GetSceneRendererCapabilities() const;

    [[nodiscard]] SceneRendererStats GetSceneRendererStats() const;

    bool CaptureCudaRenderProduct(const RenderSceneSnapshot& scene,
                                  const RenderViewSnapshot& view,
                                  int width,
                                  int height,
                                  std::uint32_t output_mask,
                                  std::uint32_t mode,
                                  RendererRenderProductFrame* frame,
                                  std::string* error);

    void RenderEditorDebugToViewport(const RID& viewport,
                                     const Camera3D* camera,
                                     const Node* scene_root,
                                     const PhysicsSceneState* physics_state = nullptr,
                                     const PhysicsWorldSettings* physics_settings = nullptr,
                                     bool show_collision_shapes = true);

    void RenderDebugArrowsToViewport(const RID& viewport,
                                     const Camera3D* camera,
                                     const std::vector<DebugArrow>& arrows);

    void RenderDebugPrimitivesToViewport(const RID& viewport,
                                         const Camera3D* camera,
                                         const DebugPrimitivesData& primitives);

    void Free(const RID& rid);

private:
    static RenderServer* s_singleton;

    RendererType renderer_type_;
    std::unique_ptr<PhysicsDebugPreview> debug_preview_;

};

}
