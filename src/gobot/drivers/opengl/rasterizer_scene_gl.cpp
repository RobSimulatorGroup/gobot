/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/drivers/opengl/rasterizer_scene_gl.hpp"

#include "gobot/core/profile.hpp"
#include "gobot/drivers/opengl/texture_storage.hpp"
#include "gobot/error_macros.hpp"
#include "gobot/log.hpp"
#include "gobot/rendering/gpu_numeric_guard.hpp"
#include "glsl_shader_hpp/default_mesh_frag.hpp"
#include "glsl_shader_hpp/default_mesh_vert.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace gobot::opengl {

struct LuisaRendererLifetime {
    void* library = nullptr;
    void* renderer = nullptr;
    const LuisaRendererModuleApi* api = nullptr;

    ~LuisaRendererLifetime() {
        if (renderer != nullptr && api != nullptr && api->destroy != nullptr) {
            api->destroy(renderer);
        }
        if (library != nullptr) {
            dlclose(library);
        }
    }
};

namespace {

void LuisaModuleAnchor() {}

void UploadAffineMatrix4(GLint location, const Matrix4& value) {
    const Eigen::Matrix4f float_value = rendering::NarrowGpuAffineMatrix4(value);
    glUniformMatrix4fv(location, 1, GL_FALSE, float_value.data());
}

void UploadProjectiveMatrix4(GLint location, const Matrix4& value) {
    const Eigen::Matrix4f float_value = rendering::NarrowGpuProjectiveMatrix4(value);
    glUniformMatrix4fv(location, 1, GL_FALSE, float_value.data());
}

void UploadMatrix3(GLint location, const Eigen::Matrix3f& float_value) {
    glUniformMatrix3fv(location, 1, GL_FALSE, float_value.data());
}

void UploadDirectionMatrix3(GLint location, const Matrix3& value) {
    const Eigen::Matrix3f float_value = rendering::NarrowGpuDirectionMatrix3(value);
    glUniformMatrix3fv(location, 1, GL_FALSE, float_value.data());
}

void AddModuleCandidateDirectory(std::vector<std::filesystem::path>* candidates,
                                 const std::filesystem::path& directory) {
    if (!directory.empty()) {
        candidates->emplace_back(directory / "libgobot_luisa_renderer.so");
    }
}

GLuint CompileShader(GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint status = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &status);
    if (status == GL_FALSE) {
        GLsizei log_length = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &log_length);
        std::string log(static_cast<std::size_t>(std::max(log_length, GLsizei{1})), '\0');
        glGetShaderInfoLog(shader, log_length, &log_length, log.data());
        LOG_ERROR("Default mesh shader compilation failed: {}", log);
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

std::size_t CombineHash(std::size_t seed, std::uint64_t value) {
    return seed ^ (std::hash<std::uint64_t>{}(value) + 0x9e3779b97f4a7c15ULL + (seed << 6U) + (seed >> 2U));
}

GLenum ToGLWrap(TextureWrap wrap) {
    switch (wrap) {
        case TextureWrap::ClampToEdge:
            return GL_CLAMP_TO_EDGE;
        case TextureWrap::MirroredRepeat:
            return GL_MIRRORED_REPEAT;
        case TextureWrap::Repeat:
        default:
            return GL_REPEAT;
    }
}

bool ResolveImageFormat(ImageFormat format, GLenum* internal_format, GLenum* pixel_format, GLenum* pixel_type) {
    switch (format) {
        case ImageFormat::L8:
        case ImageFormat::R8:
            *internal_format = GL_R8;
            *pixel_format = GL_RED;
            *pixel_type = GL_UNSIGNED_BYTE;
            return true;
        case ImageFormat::LA8:
        case ImageFormat::RG8:
            *internal_format = GL_RG8;
            *pixel_format = GL_RG;
            *pixel_type = GL_UNSIGNED_BYTE;
            return true;
        case ImageFormat::RGB8:
            *internal_format = GL_RGB8;
            *pixel_format = GL_RGB;
            *pixel_type = GL_UNSIGNED_BYTE;
            return true;
        case ImageFormat::RGBA8:
            *internal_format = GL_RGBA8;
            *pixel_format = GL_RGBA;
            *pixel_type = GL_UNSIGNED_BYTE;
            return true;
        case ImageFormat::RF:
            *internal_format = GL_R32F;
            *pixel_format = GL_RED;
            *pixel_type = GL_FLOAT;
            return true;
        case ImageFormat::RGF:
            *internal_format = GL_RG32F;
            *pixel_format = GL_RG;
            *pixel_type = GL_FLOAT;
            return true;
        case ImageFormat::RGBF:
            *internal_format = GL_RGB32F;
            *pixel_format = GL_RGB;
            *pixel_type = GL_FLOAT;
            return true;
        case ImageFormat::RGBAF:
            *internal_format = GL_RGBA32F;
            *pixel_format = GL_RGBA;
            *pixel_type = GL_FLOAT;
            return true;
        case ImageFormat::RH:
            *internal_format = GL_R16F;
            *pixel_format = GL_RED;
            *pixel_type = GL_HALF_FLOAT;
            return true;
        case ImageFormat::RGH:
            *internal_format = GL_RG16F;
            *pixel_format = GL_RG;
            *pixel_type = GL_HALF_FLOAT;
            return true;
        case ImageFormat::RGBH:
            *internal_format = GL_RGB16F;
            *pixel_format = GL_RGB;
            *pixel_type = GL_HALF_FLOAT;
            return true;
        case ImageFormat::RGBAH:
            *internal_format = GL_RGBA16F;
            *pixel_format = GL_RGBA;
            *pixel_type = GL_HALF_FLOAT;
            return true;
        default:
            return false;
    }
}

void PackPositionVector3(const std::vector<Vector3>& source, std::vector<float>* destination) {
    destination->reserve(source.size() * 3);
    for (const Vector3& value : source) {
        const Eigen::Vector3f safe = rendering::NarrowGpuPosition3(value);
        destination->push_back(safe.x());
        destination->push_back(safe.y());
        destination->push_back(safe.z());
    }
}

void PackNormalVector3(const std::vector<Vector3>& source, std::vector<float>* destination) {
    destination->reserve(source.size() * 3);
    for (const Vector3& value : source) {
        const Eigen::Vector3f safe = rendering::NarrowGpuVertexNormal(value);
        destination->push_back(safe.x());
        destination->push_back(safe.y());
        destination->push_back(safe.z());
    }
}

} // namespace

std::size_t GLRasterizerScene::MeshCacheKeyHash::operator()(const MeshCacheKey& key) const {
    std::size_t hash = CombineHash(0, key.mesh_id);
    return CombineHash(hash, key.surface_index);
}

std::size_t GLRasterizerScene::TextureCacheKeyHash::operator()(const TextureCacheKey& key) const {
    return CombineHash(0, key.texture_id);
}

void GLRasterizerScene::DestroyMeshEntry(MeshCacheEntry& entry) {
    if (entry.vao != 0) {
        glDeleteVertexArrays(1, &entry.vao);
    }
    const std::array<GLuint, 6> buffers = {
            entry.vertex_buffer,
            entry.normal_buffer,
            entry.color_buffer,
            entry.tangent_buffer,
            entry.uv_buffer,
            entry.index_buffer};
    for (const GLuint buffer : buffers) {
        if (buffer != 0) {
            glDeleteBuffers(1, &buffer);
        }
    }
    entry = {};
}

GLRasterizerScene::GLRasterizerScene() = default;

SceneRendererCapabilities GLRasterizerScene::GetCapabilities() const {
    auto* self = const_cast<GLRasterizerScene*>(this);
    if (self->TryLoadLuisaModule() && self->luisa_api_->capabilities != nullptr) {
        SceneRendererCapabilities capabilities = self->luisa_api_->capabilities(nullptr);
        capabilities.raster_frustum_culling = true;
        capabilities.raster_directional_shadows = true;
        capabilities.raster_fxaa = true;
        capabilities.cuda_render_products = capabilities.cuda_render_products &&
                                            self->luisa_api_->capture_render_product != nullptr &&
                                            self->luisa_api_->release_render_product != nullptr &&
                                            self->luisa_api_->readback_render_product != nullptr;
        capabilities.gaussian_splatting = capabilities.gaussian_splatting &&
                                          self->luisa_api_->render_gaussian_background != nullptr;
        capabilities.gaussian_splat_cuda = capabilities.gaussian_splatting;
        if (self->luisa_create_attempted_ && self->luisa_renderer_ == nullptr) {
            capabilities.ray_tracing_available = false;
            capabilities.realtime = false;
            capabilities.progressive = false;
            capabilities.cuda_render_products = false;
            capabilities.gaussian_splatting = false;
            capabilities.gaussian_splat_cuda = false;
            capabilities.status = self->luisa_status_;
        }
        return capabilities;
    }
    SceneRendererCapabilities fallback;
    fallback.backend_name = "OpenGL 4.6";
    fallback.raster_frustum_culling = true;
    fallback.raster_directional_shadows = true;
    fallback.raster_fxaa = true;
    fallback.status = luisa_status_.empty()
                              ? "Optional LuisaCompute renderer module is not available."
                              : luisa_status_;
    return fallback;
}

SceneRendererStats GLRasterizerScene::GetStats() const {
    auto result = stats_;
    result.resources = resource_stats_;
    result.resources.mesh_entries = mesh_cache_.size();
    result.resources.texture_entries = texture_cache_.size();
    for (const auto& [key, entry] : mesh_cache_) {
        result.resources.resident_bytes += entry.resident_bytes;
    }
    for (const auto& [key, entry] : texture_cache_) {
        result.resources.resident_bytes += entry.resident_bytes;
    }
    if (luisa_renderer_ != nullptr && luisa_api_ != nullptr && luisa_api_->resource_stats != nullptr) {
        const auto luisa = luisa_api_->resource_stats(luisa_renderer_);
        result.resources.mesh_entries += luisa.mesh_entries;
        result.resources.texture_entries += luisa.texture_entries;
        result.resources.resident_bytes += luisa.resident_bytes;
        result.resources.uploaded_bytes += luisa.uploaded_bytes;
        result.resources.geometry_uploads += luisa.geometry_uploads;
        result.resources.index_uploads += luisa.index_uploads;
        result.resources.image_uploads += luisa.image_uploads;
        result.resources.upload_ms += luisa.upload_ms;
    }
    return result;
}

bool GLRasterizerScene::CaptureCudaRenderProduct(const RenderSceneSnapshot& scene,
                                                 const RenderViewSnapshot& view,
                                                 int width,
                                                 int height,
                                                 std::uint32_t output_mask,
                                                 std::uint32_t mode,
                                                 RendererRenderProductFrame* frame,
                                                 std::string* error) {
    if (frame == nullptr) {
        if (error != nullptr) {
            *error = "CUDA render-product destination is null";
        }
        return false;
    }
    if (!EnsureLuisaRenderer() || luisa_api_ == nullptr ||
        luisa_api_->capture_render_product == nullptr ||
        luisa_api_->release_render_product == nullptr ||
        luisa_api_->readback_render_product == nullptr) {
        if (error != nullptr) {
            *error = luisa_status_.empty()
                             ? "Luisa CUDA render-product API is unavailable"
                             : luisa_status_;
        }
        return false;
    }

    const LuisaRenderProductRequest request{width, height, output_mask, mode};
    LuisaRenderProductFrame module_frame;
    std::array<char, 1024> module_error{};
    const LuisaRendererResult result = luisa_api_->capture_render_product(
            luisa_renderer_,
            &scene,
            &view,
            &request,
            &module_frame,
            module_error.data(),
            module_error.size());
    if (result != LuisaRendererResult::Success || module_frame.frame == nullptr) {
        if (error != nullptr) {
            *error = module_error[0] != '\0'
                             ? module_error.data()
                             : "Luisa CUDA render-product capture failed";
        }
        if (result == LuisaRendererResult::FatalError) {
            luisa_status_ = error != nullptr ? *error : "Luisa CUDA render-product fatal error";
        }
        return false;
    }

    const LuisaRendererModuleApi* api = luisa_api_;
    void* renderer = luisa_renderer_;
    void* handle = module_frame.frame;
    const std::shared_ptr<LuisaRendererLifetime> lifetime = luisa_lifetime_;
    auto owner = std::shared_ptr<void>(handle, [api, renderer, lifetime](void* product_frame) {
        api->release_render_product(renderer, product_frame);
    });
    frame->owner = owner;
    frame->device_id = module_frame.device_id;
    for (std::size_t index = 0; index < frame->buffers.size(); ++index) {
        frame->buffers[index] = {
                module_frame.buffers[index].device_pointer,
                module_frame.buffers[index].allocation_size,
                module_frame.buffers[index].pixel_stride_bytes};
    }
    frame->copy_to_host = [api, renderer, handle, owner](std::uint32_t output,
                                                         void* destination,
                                                         std::size_t destination_size) {
        std::array<char, 1024> readback_error{};
        return api->readback_render_product(renderer,
                                            handle,
                                            output,
                                            destination,
                                            destination_size,
                                            readback_error.data(),
                                            readback_error.size());
    };
    return true;
}

void GLRasterizerScene::SetSettings(const SceneRendererSettings& settings) {
    const SceneRendererMode previous_mode = settings_.mode;
    settings_ = settings;
    settings_.target_fps = std::clamp(settings_.target_fps, 1, 240);
    settings_.samples_per_frame = std::clamp(settings_.samples_per_frame, 1, 1024);
    settings_.max_accumulated_samples = std::max(settings_.max_accumulated_samples, 1);
    settings_.max_bounces = std::clamp(settings_.max_bounces, 1, 32);
    settings_.raster.shadow_distance = std::clamp<RealType>(
            settings_.raster.shadow_distance, 1.0, 10000.0);
    if (settings_.mode != SceneRendererMode::Raster) {
        EnsureLuisaRenderer();
    }
    if (previous_mode != settings_.mode && luisa_api_ != nullptr &&
        luisa_api_->reset_accumulation != nullptr) {
        luisa_api_->reset_accumulation(luisa_renderer_);
    }
}

GLRasterizerScene::~GLRasterizerScene() {
    UnloadLuisaModule();
    DestroyPassResources();
    for (auto& [key, entry] : mesh_cache_) {
        DestroyMeshEntry(entry);
    }
    for (auto& [key, entry] : texture_cache_) {
        if (entry.texture != 0) {
            glDeleteTextures(1, &entry.texture);
        }
    }
    if (default_program_ != 0) {
        glDeleteProgram(default_program_);
    }
}

void GLRasterizerScene::RenderScene(const RID& render_target,
                                    const RenderSceneSnapshot& scene,
                                    const RenderViewSnapshot& view) {
    GOBOT_PROFILE_ZONE("OpenGL::RenderScene");
    auto* rt = TextureStorage::GetInstance()->GetRenderTarget(render_target);
    ERR_FAIL_COND(rt == nullptr);
    if (rt->fbo == 0 || rt->size.x() <= 0 || rt->size.y() <= 0) {
        return;
    }

    EnsureDefaultProgram();
    if (default_program_ == 0) {
        return;
    }

    ++frame_index_;
    last_scene_environment_ = scene.environment;
    last_scene_lights_ = scene.lights;
    const RenderDrawLists draw_lists = BuildRenderDrawLists(
            scene, view, settings_.raster.frustum_culling);
    stats_.visible_items = draw_lists.visible_count;
    stats_.culled_items = draw_lists.culled_count;
    stats_.draw_calls = 0;
    stats_.shadow_draw_calls = 0;
    stats_.shadow_ms = 0.0;
    stats_.post_process_ms = 0.0;
    stats_.gaussian_splat_ms = 0.0;
    stats_.gaussian_count = 0;
    if (view.mode == RenderViewMode::Viewport &&
        settings_.mode != SceneRendererMode::Raster && EnsureLuisaRenderer()) {
        RenderDepthPrepass(*rt, scene, view, draw_lists);
        if (RenderWithLuisa(*rt, scene, view)) {
            PruneCaches();
            return;
        }
    }
    stats_.active_mode = SceneRendererMode::Raster;
    stats_.accumulated_samples = 0;
    stats_.status = settings_.mode == SceneRendererMode::Raster
                            ? "OpenGL raster"
                            : "OpenGL raster fallback: " +
                                      (luisa_status_.empty()
                                               ? std::string{"LuisaCompute renderer unavailable."}
                                               : luisa_status_);
    const auto raster_start = std::chrono::steady_clock::now();
    const auto shadow_start = std::chrono::steady_clock::now();
    RenderDirectionalShadow(scene, view, draw_lists);
    stats_.shadow_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - shadow_start).count();

    const bool apply_fxaa = view.mode == RenderViewMode::Viewport &&
                            rt->output_mask == RenderOutputBit(RenderOutputType::Rgb) &&
                            settings_.raster.anti_aliasing == RasterAntiAliasingMode::Fxaa &&
                            EnsureFxaaPassResources(rt->size.x(), rt->size.y(), rt->depth);
    glBindFramebuffer(GL_FRAMEBUFFER, apply_fxaa ? fxaa_pass_.framebuffer : rt->fbo);
    glViewport(0, 0, rt->size.x(), rt->size.y());
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glFrontFace(GL_CCW);
    const Color clear_color = rendering::SanitizeGpuColor(scene.environment.clear_color);
    glClear(GL_DEPTH_BUFFER_BIT);
    if (RenderOutputMaskContains(rt->output_mask, RenderOutputType::Rgb)) {
        const std::array<float, 4> value = {
                clear_color.red(), clear_color.green(), clear_color.blue(), clear_color.alpha()};
        glClearBufferfv(GL_COLOR, static_cast<GLint>(RenderOutputType::Rgb), value.data());
    }
    if (RenderOutputMaskContains(rt->output_mask, RenderOutputType::LinearDepth)) {
        const std::array<float, 4> value = {
                std::numeric_limits<float>::infinity(), 0.0f, 0.0f, 0.0f};
        glClearBufferfv(GL_COLOR, static_cast<GLint>(RenderOutputType::LinearDepth), value.data());
    }
    if (RenderOutputMaskContains(rt->output_mask, RenderOutputType::WorldNormal)) {
        const std::array<float, 4> value{};
        glClearBufferfv(GL_COLOR, static_cast<GLint>(RenderOutputType::WorldNormal), value.data());
    }
    const std::array<std::uint32_t, 4> zero_ids{};
    if (RenderOutputMaskContains(rt->output_mask, RenderOutputType::InstanceId)) {
        glClearBufferuiv(GL_COLOR, static_cast<GLint>(RenderOutputType::InstanceId), zero_ids.data());
    }
    if (RenderOutputMaskContains(rt->output_mask, RenderOutputType::SemanticId)) {
        glClearBufferuiv(GL_COLOR, static_cast<GLint>(RenderOutputType::SemanticId), zero_ids.data());
    }

    if (!scene.gaussian_splats.empty() &&
        RenderOutputMaskContains(rt->output_mask, RenderOutputType::Rgb)) {
        const GLuint gaussian_target = apply_fxaa ? fxaa_pass_.color_texture : rt->color;
        if (!RenderGaussianBackground(
                    gaussian_target, rt->size.x(), rt->size.y(), scene, view)) {
            stats_.status = "OpenGL raster without Gaussian background: " + luisa_status_;
        }
    }

    glUseProgram(default_program_);
    UploadFrameUniforms(scene, view);
    UploadShadowUniforms();
    for (const PreparedRenderItem& prepared : draw_lists.opaque) {
        glColorMaski(0, prepared.item->visible_in_rgb, prepared.item->visible_in_rgb,
                    prepared.item->visible_in_rgb, prepared.item->visible_in_rgb);
        stats_.draw_calls += DrawVisualItem(*prepared.item) ? 1u : 0u;
    }
    for (const PreparedRenderItem& prepared : draw_lists.alpha_masked) {
        glColorMaski(0, prepared.item->visible_in_rgb, prepared.item->visible_in_rgb,
                    prepared.item->visible_in_rgb, prepared.item->visible_in_rgb);
        stats_.draw_calls += DrawVisualItem(*prepared.item) ? 1u : 0u;
    }
    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    if (RenderOutputMaskContains(rt->output_mask, RenderOutputType::Rgb)) {
        ConfigureDrawBuffers(*rt, true);
        for (const PreparedRenderItem& prepared : draw_lists.transparent) {
            glColorMaski(0, prepared.item->visible_in_rgb, prepared.item->visible_in_rgb,
                        prepared.item->visible_in_rgb, prepared.item->visible_in_rgb);
            stats_.draw_calls += DrawVisualItem(*prepared.item) ? 1u : 0u;
        }
        glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        ConfigureDrawBuffers(*rt, false);
    }

    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glBindVertexArray(0);
    glUseProgram(0);
    if (apply_fxaa) {
        const auto post_start = std::chrono::steady_clock::now();
        ApplyFxaa(*rt);
        stats_.post_process_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - post_start).count();
    }
    stats_.render_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - raster_start).count();
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    PruneCaches();
}

void GLRasterizerScene::RenderOverlayMeshes(const RID& render_target,
                                            const RenderViewSnapshot& view,
                                            const std::vector<VisualMeshRenderItem>& items,
                                            const OverlayMeshPassOptions& options) {
    GOBOT_PROFILE_ZONE("OpenGL::RenderOverlayMeshes");
    if (items.empty()) {
        return;
    }

    auto* rt = TextureStorage::GetInstance()->GetRenderTarget(render_target);
    ERR_FAIL_COND(rt == nullptr);
    if (rt->fbo == 0 || rt->size.x() <= 0 || rt->size.y() <= 0 ||
        !RenderOutputMaskContains(rt->output_mask, RenderOutputType::Rgb)) {
        return;
    }

    EnsureDefaultProgram();
    if (default_program_ == 0) {
        return;
    }

    struct OverlayPrepared {
        const VisualMeshRenderItem* item = nullptr;
        RealType camera_depth = 0.0;
    };
    std::vector<OverlayPrepared> draw_items;
    draw_items.reserve(items.size());
    const RenderFrustum frustum = RenderFrustum::FromViewProjection(view.camera.view_projection);
    for (const VisualMeshRenderItem& item : items) {
        if (!item.visible_in_rgb) {
            continue;
        }
        if (options.frustum_culling && item.world_bounds.IsValid() &&
            !frustum.Intersects(item.world_bounds)) {
            continue;
        }
        const Vector3 center = item.world_bounds.IsValid()
                                       ? item.world_bounds.GetCenter()
                                       : item.model.template block<3, 1>(0, 3);
        const Vector4 view_center = view.camera.view * Vector4{center.x(), center.y(), center.z(), 1.0};
        draw_items.push_back({&item, std::max<RealType>(0.0, -view_center.z())});
    }
    if (draw_items.empty()) {
        return;
    }

    if (options.sort_back_to_front) {
        std::stable_sort(draw_items.begin(), draw_items.end(),
                         [](const OverlayPrepared& a, const OverlayPrepared& b) {
                             return a.camera_depth > b.camera_depth;
                         });
    }

    RenderSceneSnapshot lighting_scene;
    lighting_scene.environment = last_scene_environment_;
    lighting_scene.lights = last_scene_lights_;

    glBindFramebuffer(GL_FRAMEBUFFER, rt->fbo);
    glViewport(0, 0, rt->size.x(), rt->size.y());
    ConfigureDrawBuffers(*rt, true);
    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    if (options.depth_test) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
    } else {
        glDisable(GL_DEPTH_TEST);
    }
    glFrontFace(GL_CCW);

    glUseProgram(default_program_);
    UploadFrameUniforms(lighting_scene, view);
    glUniform1i(default_uniforms_.has_shadow_map, 0);
    glUniform1i(default_uniforms_.shadow_light_index, -1);

    for (const OverlayPrepared& prepared : draw_items) {
        const VisualMeshRenderItem& item = *prepared.item;
        MeshCacheEntry* mesh = GetOrCreateMesh(item);
        if (mesh == nullptr || mesh->index_count <= 0) {
            continue;
        }
        const RenderMaterialSnapshot& material = item.material;
        const AlphaMode alpha_mode = material.alpha_mode;
        if (alpha_mode == AlphaMode::Blend) {
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        } else {
            glDisable(GL_BLEND);
        }
        glDepthMask(options.depth_write ? GL_TRUE : GL_FALSE);
        if (material.double_sided) {
            glDisable(GL_CULL_FACE);
        } else {
            glEnable(GL_CULL_FACE);
            glCullFace(GL_BACK);
        }

        const Eigen::Matrix3f normal_matrix = rendering::ComputeSafeNormalMatrix3(item.model);
        UploadAffineMatrix4(default_uniforms_.model, item.model);
        UploadMatrix3(default_uniforms_.normal_matrix, normal_matrix);
        glUniform1ui(default_uniforms_.instance_id, 0u);
        glUniform1ui(default_uniforms_.semantic_id, 0u);
        const Color safe_albedo = rendering::SanitizeGpuColor(material.albedo);
        const Color safe_emissive = rendering::SanitizeGpuColor(material.emissive);
        glUniform4f(default_uniforms_.color,
                    safe_albedo.red(),
                    safe_albedo.green(),
                    safe_albedo.blue(),
                    safe_albedo.alpha());
        glUniform1f(default_uniforms_.metallic, rendering::NarrowGpuUnitScalar(material.metallic, 0.0f));
        glUniform1f(default_uniforms_.roughness, rendering::NarrowGpuUnitScalar(material.roughness, 0.5f));
        glUniform1f(default_uniforms_.specular, rendering::NarrowGpuUnitScalar(material.specular, 0.5f));
        glUniform1f(default_uniforms_.normal_scale, rendering::NarrowGpuNormalScale(material.normal_scale));
        glUniform1f(default_uniforms_.occlusion_strength,
                    rendering::NarrowGpuUnitScalar(material.occlusion_strength, 1.0f));
        glUniform3f(default_uniforms_.emissive,
                    safe_emissive.red(),
                    safe_emissive.green(),
                    safe_emissive.blue());
        glUniform1i(default_uniforms_.alpha_mode, static_cast<int>(alpha_mode));
        glUniform1f(default_uniforms_.alpha_cutoff,
                    rendering::NarrowGpuUnitScalar(material.alpha_cutoff, 0.5f));

        const std::array<RenderTextureSnapshot, 5> textures = {
                material.albedo_texture,
                material.metallic_roughness_texture,
                material.normal_texture,
                material.occlusion_texture,
                material.emissive_texture};
        std::array<GLuint, 5> handles{};
        for (std::size_t i = 0; i < textures.size(); ++i) {
            handles[i] = GetOrCreateTexture(textures[i]);
            glBindTextureUnit(static_cast<GLuint>(i), handles[i]);
        }
        glUniform1i(default_uniforms_.has_albedo_texture, handles[0] != 0);
        glUniform1i(default_uniforms_.has_metallic_roughness_texture, handles[1] != 0);
        glUniform1i(default_uniforms_.has_normal_texture, handles[2] != 0);
        glUniform1i(default_uniforms_.has_occlusion_texture, handles[3] != 0);
        glUniform1i(default_uniforms_.has_emissive_texture, handles[4] != 0);

        glBindVertexArray(mesh->vao);
        glDrawElements(GL_TRIANGLES, mesh->index_count, GL_UNSIGNED_INT, nullptr);
    }

    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    ConfigureDrawBuffers(*rt, false);
    glBindVertexArray(0);
    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

bool GLRasterizerScene::TryLoadLuisaModule() {
    if (luisa_api_ != nullptr) {
        return true;
    }
    if (luisa_load_attempted_) {
        return false;
    }
    luisa_load_attempted_ = true;
    luisa_lifetime_ = std::make_shared<LuisaRendererLifetime>();

    std::vector<std::filesystem::path> candidates;
    const char* explicit_path = std::getenv("GOBOT_LUISA_RENDERER_LIBRARY");
    const bool has_explicit_path = (explicit_path != nullptr && explicit_path[0] != '\0');
    if (has_explicit_path) {
        candidates.emplace_back(explicit_path);
    } else {
        candidates.emplace_back("libgobot_luisa_renderer.so");
        candidates.emplace_back(std::filesystem::current_path() / "libgobot_luisa_renderer.so");
        candidates.emplace_back(std::filesystem::current_path() / "build" / "libgobot_luisa_renderer.so");
        Dl_info module_info{};
        if (dladdr(reinterpret_cast<void*>(&LuisaModuleAnchor), &module_info) != 0 &&
            module_info.dli_fname != nullptr) {
            AddModuleCandidateDirectory(&candidates,
                                        std::filesystem::path(module_info.dli_fname).parent_path());
        }
        std::error_code executable_error;
        const std::filesystem::path executable = std::filesystem::read_symlink(
                "/proc/self/exe", executable_error);
        if (!executable_error) {
            AddModuleCandidateDirectory(&candidates, executable.parent_path());
        }
    }

    for (const std::filesystem::path& candidate : candidates) {
        luisa_module_library_ = dlopen(candidate.string().c_str(), RTLD_NOW | RTLD_LOCAL);
        if (luisa_module_library_ != nullptr) {
            luisa_lifetime_->library = luisa_module_library_;
            break;
        }
    }
    if (luisa_module_library_ == nullptr) {
        luisa_status_ = has_explicit_path
                ? "LuisaCompute module specified by GOBOT_LUISA_RENDERER_LIBRARY could not be loaded."
                : "LuisaCompute module not found; configure GOB_BUILD_LUISA_RENDERER=ON or set GOBOT_LUISA_RENDERER_LIBRARY.";
        return false;
    }

    auto get_api = reinterpret_cast<GetLuisaRendererModuleApi>(
            dlsym(luisa_module_library_, "gobot_luisa_renderer_get_api"));
    if (get_api == nullptr) {
        luisa_status_ = "LuisaCompute module is missing gobot_luisa_renderer_get_api.";
        UnloadLuisaModule();
        luisa_load_attempted_ = true;
        return false;
    }
    luisa_api_ = get_api();
    if (luisa_api_ == nullptr || luisa_api_->abi_version != GOBOT_LUISA_RENDERER_ABI_VERSION ||
        luisa_api_->data_layout != LuisaRendererDataLayout() ||
        luisa_api_->create == nullptr || luisa_api_->destroy == nullptr || luisa_api_->render == nullptr) {
        luisa_status_ = "LuisaCompute module ABI/data layout does not match this Gobot build.";
        UnloadLuisaModule();
        luisa_load_attempted_ = true;
        return false;
    }
    luisa_lifetime_->api = luisa_api_;

    luisa_status_ = "LuisaCompute CUDA renderer module available.";
    return true;
}

bool GLRasterizerScene::EnsureLuisaRenderer() {
    if (luisa_renderer_ != nullptr) {
        return true;
    }
    if (luisa_create_attempted_) {
        return false;
    }
    if (!TryLoadLuisaModule()) {
        return false;
    }
    luisa_create_attempted_ = true;
    Dl_info module_info{};
    std::filesystem::path module_directory = std::filesystem::current_path();
    if (dladdr(reinterpret_cast<void*>(luisa_api_->render), &module_info) != 0 &&
        module_info.dli_fname != nullptr) {
        module_directory = std::filesystem::path(module_info.dli_fname).parent_path();
    }
    std::array<char, 1024> error{};
    luisa_renderer_ = luisa_api_->create(
            module_directory.string().c_str(), error.data(), error.size());
    if (luisa_renderer_ == nullptr) {
        luisa_status_ = error[0] != '\0'
                                ? error.data()
                                : "LuisaCompute CUDA device initialization failed.";
        return false;
    }
    luisa_lifetime_->renderer = luisa_renderer_;
    luisa_status_ = "LuisaCompute CUDA renderer loaded.";
    return true;
}

void GLRasterizerScene::UnloadLuisaModule() {
    luisa_renderer_ = nullptr;
    luisa_api_ = nullptr;
    luisa_module_library_ = nullptr;
    luisa_lifetime_.reset();
}

bool GLRasterizerScene::RenderWithLuisa(const RenderTarget& target,
                                        const RenderSceneSnapshot& scene,
                                        const RenderViewSnapshot& view) {
    if (luisa_api_ == nullptr || luisa_renderer_ == nullptr) {
        return false;
    }
    const LuisaRendererTarget render_target{
            target.color,
            target.depth,
            target.size.x(),
            target.size.y()};
    std::array<char, 1024> error{};
    const LuisaRendererResult result = luisa_api_->render(
            luisa_renderer_,
            &render_target,
            &scene,
            &view,
            &settings_,
            &stats_,
            error.data(),
            error.size());
    if (result == LuisaRendererResult::Success) {
        return true;
    }
    luisa_status_ = error[0] != '\0' ? error.data() : "LuisaCompute renderer failed; using raster fallback.";
    stats_.status = luisa_status_;
    if (result == LuisaRendererResult::FatalError) {
        UnloadLuisaModule();
        luisa_load_attempted_ = true;
    }
    return false;
}

bool GLRasterizerScene::RenderGaussianBackground(GLuint color_texture,
                                                 int width,
                                                 int height,
                                                 const RenderSceneSnapshot& scene,
                                                 const RenderViewSnapshot& view) {
    if (settings_.mode != SceneRendererMode::Raster) {
        luisa_status_ = "Gaussian Splatting is supported only in Raster viewport mode.";
        return false;
    }
    if (!EnsureLuisaRenderer() || luisa_api_->render_gaussian_background == nullptr) {
        if (luisa_status_.empty()) {
            luisa_status_ = "Gaussian Splatting CUDA support is unavailable.";
        }
        return false;
    }
    const LuisaRendererTarget target{color_texture, 0u, width, height};
    std::array<char, 1024> error{};
    const LuisaRendererResult result = luisa_api_->render_gaussian_background(
            luisa_renderer_, &target, &scene, &view, &stats_, error.data(), error.size());
    if (result == LuisaRendererResult::Success) {
        return true;
    }
    luisa_status_ = error[0] != '\0' ? error.data() : "Gaussian Splatting render failed.";
    if (result == LuisaRendererResult::FatalError) {
        UnloadLuisaModule();
        luisa_load_attempted_ = true;
    }
    return false;
}

void GLRasterizerScene::RenderDepthPrepass(const RenderTarget& target,
                                           const RenderSceneSnapshot& scene,
                                           const RenderViewSnapshot& view,
                                           const RenderDrawLists& draw_lists) {
    (void)scene;
    if (!EnsureShadowProgram()) {
        return;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, target.fbo);
    glViewport(0, 0, target.size.x(), target.size.y());
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glFrontFace(GL_CCW);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glClear(GL_DEPTH_BUFFER_BIT);
    glUseProgram(shadow_pass_.program);
    UploadProjectiveMatrix4(shadow_pass_.light_view_projection, view.camera.view_projection);
    for (const PreparedRenderItem& prepared : draw_lists.opaque) {
        DrawShadowItem(*prepared.item, false);
    }
    for (const PreparedRenderItem& prepared : draw_lists.alpha_masked) {
        DrawShadowItem(*prepared.item, true);
    }
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glBindVertexArray(0);
    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void GLRasterizerScene::EnsureDefaultProgram() {
    if (default_program_ != 0) {
        return;
    }

    const GLuint vs = CompileShader(GL_VERTEX_SHADER, DEFAULT_MESH_VERT);
    const GLuint fs = CompileShader(GL_FRAGMENT_SHADER, DEFAULT_MESH_FRAG);
    if (vs == 0 || fs == 0) {
        if (vs != 0) {
            glDeleteShader(vs);
        }
        if (fs != 0) {
            glDeleteShader(fs);
        }
        return;
    }

    default_program_ = glCreateProgram();
    glAttachShader(default_program_, vs);
    glAttachShader(default_program_, fs);
    glLinkProgram(default_program_);
    glDeleteShader(vs);
    glDeleteShader(fs);

    GLint status = GL_FALSE;
    glGetProgramiv(default_program_, GL_LINK_STATUS, &status);
    if (status == GL_FALSE) {
        GLsizei log_length = 0;
        glGetProgramiv(default_program_, GL_INFO_LOG_LENGTH, &log_length);
        std::string log(static_cast<std::size_t>(std::max(log_length, GLsizei{1})), '\0');
        glGetProgramInfoLog(default_program_, log_length, &log_length, log.data());
        LOG_ERROR("Default mesh program link failed: {}", log);
        glDeleteProgram(default_program_);
        default_program_ = 0;
        return;
    }

    default_uniforms_.model = glGetUniformLocation(default_program_, "u_model");
    default_uniforms_.normal_matrix = glGetUniformLocation(default_program_, "u_normal_matrix");
    default_uniforms_.view_projection = glGetUniformLocation(default_program_, "u_view_projection");
    default_uniforms_.view = glGetUniformLocation(default_program_, "u_view");
    default_uniforms_.color = glGetUniformLocation(default_program_, "u_color");
    default_uniforms_.camera_position = glGetUniformLocation(default_program_, "u_camera_position");
    default_uniforms_.instance_id = glGetUniformLocation(default_program_, "u_instance_id");
    default_uniforms_.semantic_id = glGetUniformLocation(default_program_, "u_semantic_id");
    default_uniforms_.metallic = glGetUniformLocation(default_program_, "u_metallic");
    default_uniforms_.roughness = glGetUniformLocation(default_program_, "u_roughness");
    default_uniforms_.specular = glGetUniformLocation(default_program_, "u_specular");
    default_uniforms_.light_direction = glGetUniformLocation(default_program_, "u_light_direction");
    default_uniforms_.light_color = glGetUniformLocation(default_program_, "u_light_color");
    default_uniforms_.light_intensity = glGetUniformLocation(default_program_, "u_light_intensity");
    default_uniforms_.sky_color = glGetUniformLocation(default_program_, "u_sky_color");
    default_uniforms_.ground_color = glGetUniformLocation(default_program_, "u_ground_color");
    default_uniforms_.ambient_intensity = glGetUniformLocation(default_program_, "u_ambient_intensity");
    default_uniforms_.exposure = glGetUniformLocation(default_program_, "u_exposure");
    default_uniforms_.normal_scale = glGetUniformLocation(default_program_, "u_normal_scale");
    default_uniforms_.occlusion_strength = glGetUniformLocation(default_program_, "u_occlusion_strength");
    default_uniforms_.emissive = glGetUniformLocation(default_program_, "u_emissive");
    default_uniforms_.alpha_mode = glGetUniformLocation(default_program_, "u_alpha_mode");
    default_uniforms_.alpha_cutoff = glGetUniformLocation(default_program_, "u_alpha_cutoff");
    default_uniforms_.has_albedo_texture = glGetUniformLocation(default_program_, "u_has_albedo_texture");
    default_uniforms_.has_metallic_roughness_texture =
            glGetUniformLocation(default_program_, "u_has_metallic_roughness_texture");
    default_uniforms_.has_normal_texture = glGetUniformLocation(default_program_, "u_has_normal_texture");
    default_uniforms_.has_occlusion_texture = glGetUniformLocation(default_program_, "u_has_occlusion_texture");
    default_uniforms_.has_emissive_texture = glGetUniformLocation(default_program_, "u_has_emissive_texture");
    default_uniforms_.has_environment_texture =
            glGetUniformLocation(default_program_, "u_has_environment_texture");
    default_uniforms_.environment_rotation =
            glGetUniformLocation(default_program_, "u_environment_rotation");
    default_uniforms_.environment_intensity =
            glGetUniformLocation(default_program_, "u_environment_intensity");
    default_uniforms_.has_shadow_map = glGetUniformLocation(default_program_, "u_has_shadow_map");
    default_uniforms_.shadow_view_projection =
            glGetUniformLocation(default_program_, "u_shadow_view_projection");
    default_uniforms_.shadow_light_index = glGetUniformLocation(default_program_, "u_shadow_light_index");
    default_uniforms_.shadow_bias = glGetUniformLocation(default_program_, "u_shadow_bias");
    default_uniforms_.shadow_normal_bias = glGetUniformLocation(default_program_, "u_shadow_normal_bias");
    default_uniforms_.shadow_texel_size = glGetUniformLocation(default_program_, "u_shadow_texel_size");
    default_uniforms_.shadow_filter_radius =
            glGetUniformLocation(default_program_, "u_shadow_filter_radius");
    default_uniforms_.light_count = glGetUniformLocation(default_program_, "u_light_count");
    for (std::size_t i = 0; i < default_uniforms_.light_position_type.size(); ++i) {
        const std::string index = std::to_string(i);
        default_uniforms_.light_position_type[i] =
                glGetUniformLocation(default_program_, ("u_light_position_type[" + index + "]").c_str());
        default_uniforms_.light_direction_range[i] =
                glGetUniformLocation(default_program_, ("u_light_direction_range[" + index + "]").c_str());
        default_uniforms_.light_color_intensity[i] =
                glGetUniformLocation(default_program_, ("u_light_color_intensity[" + index + "]").c_str());
        default_uniforms_.light_spot_cosines[i] =
                glGetUniformLocation(default_program_, ("u_light_spot_cosines[" + index + "]").c_str());
    }

    glUseProgram(default_program_);
    glUniform1i(glGetUniformLocation(default_program_, "u_albedo_texture"), 0);
    glUniform1i(glGetUniformLocation(default_program_, "u_metallic_roughness_texture"), 1);
    glUniform1i(glGetUniformLocation(default_program_, "u_normal_texture"), 2);
    glUniform1i(glGetUniformLocation(default_program_, "u_occlusion_texture"), 3);
    glUniform1i(glGetUniformLocation(default_program_, "u_emissive_texture"), 4);
    glUniform1i(glGetUniformLocation(default_program_, "u_environment_texture"), 5);
    glUniform1i(glGetUniformLocation(default_program_, "u_shadow_map"), 6);
    glUseProgram(0);
}

void GLRasterizerScene::UploadFrameUniforms(const RenderSceneSnapshot& scene,
                                            const RenderViewSnapshot& view) {
    const RenderCameraSnapshot& camera = view.camera;
    const RenderEnvironmentSnapshot& environment = scene.environment;
    UploadProjectiveMatrix4(default_uniforms_.view_projection, camera.view_projection);
    UploadAffineMatrix4(default_uniforms_.view, camera.view);
    const Eigen::Vector3f camera_pos = rendering::NarrowGpuPosition3(camera.world_position);
    glUniform3f(default_uniforms_.camera_position,
                camera_pos.x(),
                camera_pos.y(),
                camera_pos.z());
    const Eigen::Vector3f dir_light_dir = rendering::NarrowGpuDirection3(
            environment.directional_light_direction);
    glUniform3f(default_uniforms_.light_direction,
                dir_light_dir.x(),
                dir_light_dir.y(),
                dir_light_dir.z());
    const Color dir_light_color = rendering::SanitizeGpuColor(environment.directional_light_color);
    glUniform3f(default_uniforms_.light_color,
                dir_light_color.red(),
                dir_light_color.green(),
                dir_light_color.blue());
    glUniform1f(default_uniforms_.light_intensity,
                rendering::NarrowGpuPhotometricScalar(environment.directional_light_intensity, 0.0f, 0.0f));
    const Color sky_color = rendering::SanitizeGpuColor(environment.sky_color);
    glUniform3f(default_uniforms_.sky_color,
                sky_color.red(),
                sky_color.green(),
                sky_color.blue());
    const Color ground_color = rendering::SanitizeGpuColor(environment.ground_color);
    glUniform3f(default_uniforms_.ground_color,
                ground_color.red(),
                ground_color.green(),
                ground_color.blue());
    glUniform1f(default_uniforms_.ambient_intensity,
                rendering::NarrowGpuPhotometricScalar(environment.ambient_intensity, 0.0f, 0.0f));
    glUniform1f(default_uniforms_.exposure,
                rendering::NarrowGpuPhotometricScalar(environment.exposure, 0.0f, 1.0f));
    UploadDirectionMatrix3(default_uniforms_.environment_rotation,
                           environment.environment_rotation);
    glUniform1f(default_uniforms_.environment_intensity,
                rendering::NarrowGpuPhotometricScalar(environment.environment_intensity, 0.0f, 0.0f));
    const GLuint environment_texture = GetOrCreateTexture(environment.environment_texture, false);
    glBindTextureUnit(5, environment_texture);
    glUniform1i(default_uniforms_.has_environment_texture, environment_texture != 0);

    const std::size_t light_count = std::min(scene.lights.size(), default_uniforms_.light_position_type.size());
    glUniform1i(default_uniforms_.light_count, static_cast<GLint>(light_count));
    for (std::size_t i = 0; i < light_count; ++i) {
        const RenderLightSnapshot& light = scene.lights[i];
        const Eigen::Vector3f light_pos = rendering::NarrowGpuPosition3(light.position);
        const Eigen::Vector3f light_dir = rendering::NarrowGpuDirection3(light.direction);
        const Color light_color = rendering::SanitizeGpuColor(light.color);
        glUniform4f(default_uniforms_.light_position_type[i],
                    light_pos.x(),
                    light_pos.y(),
                    light_pos.z(),
                    static_cast<float>(light.type));
        glUniform4f(default_uniforms_.light_direction_range[i],
                    light_dir.x(),
                    light_dir.y(),
                    light_dir.z(),
                    rendering::NarrowGpuPositiveDistance(light.range, 1.0e-3f, 10.0f));
        glUniform4f(default_uniforms_.light_color_intensity[i],
                    light_color.red(),
                    light_color.green(),
                    light_color.blue(),
                    rendering::NarrowGpuPhotometricScalar(light.intensity, 0.0f, 0.0f));
        const auto [inner_cos, outer_cos] = rendering::NarrowGpuSpotCosines(
                light.inner_angle, light.outer_angle);
        glUniform2f(default_uniforms_.light_spot_cosines[i], inner_cos, outer_cos);
    }
}

GLRasterizerScene::MeshCacheEntry* GLRasterizerScene::GetOrCreateMesh(const VisualMeshRenderItem& item) {
    const MeshSurfaceGeometry* surface = item.GetSurface();
    if (surface == nullptr || surface->vertices.empty() || surface->indices.empty()) {
        return nullptr;
    }
    const MeshCacheKey key{item.mesh_id.operator std::uint64_t(), item.surface_index};
    auto [it, inserted] = mesh_cache_.try_emplace(key);
    MeshCacheEntry& entry = it->second;
    entry.last_used_frame = frame_index_;
    if (!inserted && entry.geometry_revision == item.mesh_revision) {
        return &entry;
    }

    const auto upload_start = std::chrono::steady_clock::now();
    const bool resize_vertices = inserted || entry.vertex_count != surface->vertices.size();
    const bool update_indices = inserted || entry.topology_revision != item.mesh_topology_revision;

    std::vector<float> vertices;
    std::vector<float> normals;
    PackPositionVector3(surface->vertices, &vertices);
    PackNormalVector3(surface->normals, &normals);

    std::vector<float> colors;
    colors.reserve(surface->vertices.size() * 4);
    for (std::size_t i = 0; i < surface->vertices.size(); ++i) {
        const Color color = rendering::SanitizeGpuColor(
                surface->colors.size() == surface->vertices.size()
                        ? surface->colors[i]
                        : Color{1.0f, 1.0f, 1.0f, 1.0f});
        colors.insert(colors.end(), {color.red(), color.green(), color.blue(), color.alpha()});
    }

    std::vector<float> tangents;
    tangents.reserve(surface->vertices.size() * 4);
    for (std::size_t i = 0; i < surface->vertices.size(); ++i) {
        const Vector4 tangent = surface->tangents.size() == surface->vertices.size()
                                        ? surface->tangents[i]
                                        : Vector4{1.0, 0.0, 0.0, 1.0};
        const Eigen::Vector4f safe_tangent = rendering::NarrowGpuVertexTangent(tangent);
        tangents.insert(tangents.end(),
                        {safe_tangent.x(), safe_tangent.y(), safe_tangent.z(), safe_tangent.w()});
    }

    std::vector<float> uv;
    uv.reserve(surface->vertices.size() * 2);
    for (std::size_t i = 0; i < surface->vertices.size(); ++i) {
        const Vector2 value = surface->uv0.size() == surface->vertices.size()
                                      ? surface->uv0[i]
                                      : Vector2::Zero();
        const Eigen::Vector2f safe_uv = rendering::NarrowGpuUv2(value);
        uv.insert(uv.end(), {safe_uv.x(), safe_uv.y()});
    }

    if (inserted) {
        glCreateVertexArrays(1, &entry.vao);
        glCreateBuffers(1, &entry.vertex_buffer);
        glCreateBuffers(1, &entry.normal_buffer);
        glCreateBuffers(1, &entry.color_buffer);
        glCreateBuffers(1, &entry.tangent_buffer);
        glCreateBuffers(1, &entry.uv_buffer);
        glCreateBuffers(1, &entry.index_buffer);
    }
    const auto upload = [&](GLuint buffer, const std::vector<float>& values) {
        const auto bytes = values.size() * sizeof(float);
        // Ordered GL updates preserve earlier draws that still reference this allocation.
        if (resize_vertices) {
            glNamedBufferData(buffer, bytes, values.data(), GL_DYNAMIC_DRAW);
        } else {
            glNamedBufferSubData(buffer, 0, bytes, values.data());
        }
        resource_stats_.uploaded_bytes += bytes;
    };
    upload(entry.vertex_buffer, vertices);
    upload(entry.normal_buffer, normals);
    upload(entry.color_buffer, colors);
    upload(entry.tangent_buffer, tangents);
    upload(entry.uv_buffer, uv);
    ++resource_stats_.geometry_uploads;
    if (update_indices) {
        const auto bytes = surface->indices.size() * sizeof(std::uint32_t);
        glNamedBufferData(entry.index_buffer, bytes, surface->indices.data(), GL_STATIC_DRAW);
        resource_stats_.uploaded_bytes += bytes;
        ++resource_stats_.index_uploads;
    }

    const std::array<std::pair<GLuint, GLuint>, 5> attributes = {
            std::pair{entry.vertex_buffer, 3U},
            std::pair{entry.normal_buffer, 3U},
            std::pair{entry.color_buffer, 4U},
            std::pair{entry.tangent_buffer, 4U},
            std::pair{entry.uv_buffer, 2U}};
    for (GLuint location = 0; location < attributes.size(); ++location) {
        const auto [buffer, components] = attributes[location];
        glVertexArrayVertexBuffer(entry.vao, location, buffer, 0, components * sizeof(float));
        glEnableVertexArrayAttrib(entry.vao, location);
        glVertexArrayAttribFormat(entry.vao, location, components, GL_FLOAT, GL_FALSE, 0);
        glVertexArrayAttribBinding(entry.vao, location, location);
    }
    glVertexArrayElementBuffer(entry.vao, entry.index_buffer);
    entry.index_count = static_cast<GLsizei>(surface->indices.size());
    entry.vertex_count = surface->vertices.size();
    entry.geometry_revision = item.mesh_revision;
    entry.topology_revision = item.mesh_topology_revision;
    entry.resident_bytes = (vertices.size() + normals.size() + colors.size() + tangents.size() + uv.size()) *
                                  sizeof(float) + surface->indices.size() * sizeof(std::uint32_t);
    resource_stats_.upload_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - upload_start).count();
    return &entry;
}

GLuint GLRasterizerScene::GetOrCreateTexture(const RenderTextureSnapshot& texture,
                                             bool generate_mipmaps) {
    if (!texture.IsValid()) {
        return 0;
    }
    const TextureCacheKey key{texture.texture_id.operator std::uint64_t()};
    auto [it, inserted] = texture_cache_.try_emplace(key);
    TextureCacheEntry& entry = it->second;
    entry.last_used_frame = frame_index_;
    const ImageStorageData& image = *texture.image.storage;
    const int max_dim = std::max(image.width, image.height);
    const GLsizei desired_levels = (generate_mipmaps && max_dim > 1)
                                           ? static_cast<GLsizei>(std::floor(std::log2(max_dim))) + 1
                                           : 1;
    const bool image_changed = inserted || entry.image_id != texture.image.image_id ||
                               entry.image_revision != texture.image.revision;
    if (!image_changed && entry.texture_revision == texture.revision &&
        entry.mipmap_levels == desired_levels) {
        return entry.texture;
    }

    const auto upload_start = std::chrono::steady_clock::now();

    GLenum internal_format = 0;
    GLenum pixel_format = 0;
    GLenum pixel_type = 0;
    if (image.data.empty() ||
        !ResolveImageFormat(image.format, &internal_format, &pixel_format, &pixel_type)) {
        LOG_WARN("OpenGL PBR texture format '{}' is not supported.", Image::GetFormatName(image.format));
        if (entry.texture != 0) {
            glDeleteTextures(1, &entry.texture);
        }
        texture_cache_.erase(it);
        return 0;
    }

    const bool storage_recreated = inserted || entry.width != image.width || entry.height != image.height ||
                                   entry.internal_format != internal_format ||
                                   entry.mipmap_levels != desired_levels;
    if (storage_recreated) {
        if (entry.texture != 0) {
            glDeleteTextures(1, &entry.texture);
        }
        glCreateTextures(GL_TEXTURE_2D, 1, &entry.texture);
        glTextureStorage2D(entry.texture, desired_levels, internal_format, image.width, image.height);
    }
    if (image_changed || storage_recreated) {
        GLint old_unpack_alignment = 0;
        glGetIntegerv(GL_UNPACK_ALIGNMENT, &old_unpack_alignment);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTextureSubImage2D(entry.texture,
                            0,
                            0,
                            0,
                            image.width,
                            image.height,
                            pixel_format,
                            pixel_type,
                            image.data.data());
        glPixelStorei(GL_UNPACK_ALIGNMENT, old_unpack_alignment);
        if (desired_levels > 1) {
            glGenerateTextureMipmap(entry.texture);
        }
        entry.resident_bytes = Image::GetImageDataSize(image.width, image.height, image.format, false);
        resource_stats_.uploaded_bytes += entry.resident_bytes;
        ++resource_stats_.image_uploads;
    }
    const GLint min_filter = texture.min_filter == TextureFilter::Nearest
                                     ? (desired_levels > 1 ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST)
                                     : (desired_levels > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
    glTextureParameteri(entry.texture, GL_TEXTURE_MIN_FILTER, min_filter);
    glTextureParameteri(entry.texture,
                        GL_TEXTURE_MAG_FILTER,
                        texture.mag_filter == TextureFilter::Nearest ? GL_NEAREST : GL_LINEAR);
    glTextureParameteri(entry.texture, GL_TEXTURE_WRAP_S, ToGLWrap(texture.wrap_u));
    glTextureParameteri(entry.texture, GL_TEXTURE_WRAP_T, ToGLWrap(texture.wrap_v));
    entry.image_id = texture.image.image_id;
    entry.image_revision = texture.image.revision;
    entry.texture_revision = texture.revision;
    entry.width = image.width;
    entry.height = image.height;
    entry.mipmap_levels = desired_levels;
    entry.internal_format = internal_format;
    resource_stats_.upload_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - upload_start).count();
    return entry.texture;
}

bool GLRasterizerScene::DrawVisualItem(const VisualMeshRenderItem& item) {
    MeshCacheEntry* mesh = GetOrCreateMesh(item);
    if (mesh == nullptr || mesh->index_count <= 0) {
        return false;
    }

    const RenderMaterialSnapshot& material = item.material;
    const AlphaMode alpha_mode = item.visible_in_rgb
                                         ? material.alpha_mode
                                         : AlphaMode::Opaque;
    if (alpha_mode == AlphaMode::Blend) {
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDepthMask(GL_FALSE);
    } else {
        glDisable(GL_BLEND);
        glDepthMask(GL_TRUE);
    }
    if (material.double_sided) {
        glDisable(GL_CULL_FACE);
    } else {
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);
    }

    const Eigen::Matrix3f normal_matrix = rendering::ComputeSafeNormalMatrix3(item.model);
    UploadAffineMatrix4(default_uniforms_.model, item.model);
    UploadMatrix3(default_uniforms_.normal_matrix, normal_matrix);
    glUniform1ui(default_uniforms_.instance_id, item.instance_id);
    glUniform1ui(default_uniforms_.semantic_id, item.semantic_id);
    const Color safe_albedo = rendering::SanitizeGpuColor(material.albedo);
    const Color safe_emissive = rendering::SanitizeGpuColor(material.emissive);
    glUniform4f(default_uniforms_.color,
                safe_albedo.red(),
                safe_albedo.green(),
                safe_albedo.blue(),
                safe_albedo.alpha());
    glUniform1f(default_uniforms_.metallic, rendering::NarrowGpuUnitScalar(material.metallic, 0.0f));
    glUniform1f(default_uniforms_.roughness, rendering::NarrowGpuUnitScalar(material.roughness, 0.5f));
    glUniform1f(default_uniforms_.specular, rendering::NarrowGpuUnitScalar(material.specular, 0.5f));
    glUniform1f(default_uniforms_.normal_scale, rendering::NarrowGpuNormalScale(material.normal_scale));
    glUniform1f(default_uniforms_.occlusion_strength,
                rendering::NarrowGpuUnitScalar(material.occlusion_strength, 1.0f));
    glUniform3f(default_uniforms_.emissive,
                safe_emissive.red(),
                safe_emissive.green(),
                safe_emissive.blue());
    glUniform1i(default_uniforms_.alpha_mode, static_cast<int>(alpha_mode));
    glUniform1f(default_uniforms_.alpha_cutoff,
                rendering::NarrowGpuUnitScalar(material.alpha_cutoff, 0.5f));

    const std::array<RenderTextureSnapshot, 5> textures = {
            material.albedo_texture,
            material.metallic_roughness_texture,
            material.normal_texture,
            material.occlusion_texture,
            material.emissive_texture};
    std::array<GLuint, 5> handles{};
    for (std::size_t i = 0; i < textures.size(); ++i) {
        handles[i] = GetOrCreateTexture(textures[i]);
        glBindTextureUnit(static_cast<GLuint>(i), handles[i]);
    }
    glUniform1i(default_uniforms_.has_albedo_texture, handles[0] != 0);
    glUniform1i(default_uniforms_.has_metallic_roughness_texture, handles[1] != 0);
    glUniform1i(default_uniforms_.has_normal_texture, handles[2] != 0);
    glUniform1i(default_uniforms_.has_occlusion_texture, handles[3] != 0);
    glUniform1i(default_uniforms_.has_emissive_texture, handles[4] != 0);

    glBindVertexArray(mesh->vao);
    glDrawElements(GL_TRIANGLES, mesh->index_count, GL_UNSIGNED_INT, nullptr);
    return true;
}

void GLRasterizerScene::PruneCaches() {
    constexpr std::uint64_t keep_frames = kCacheKeepFrames;
    for (auto it = mesh_cache_.begin(); it != mesh_cache_.end();) {
        if (it->second.last_used_frame + keep_frames < frame_index_) {
            DestroyMeshEntry(it->second);
            it = mesh_cache_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = texture_cache_.begin(); it != texture_cache_.end();) {
        if (it->second.last_used_frame + keep_frames < frame_index_) {
            if (it->second.texture != 0) {
                glDeleteTextures(1, &it->second.texture);
            }
            it = texture_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

bool GLRasterizerScene::PrewarmSceneSnapshot(const RenderSceneSnapshot& scene,
                                             std::size_t* item_cursor,
                                             double budget_ms,
                                             std::size_t max_items_per_call) {
    std::size_t local_cursor = 0;
    std::size_t& cursor = (item_cursor != nullptr) ? *item_cursor : local_cursor;
    const std::size_t total = scene.visual_meshes.size();
    if (cursor >= total) {
        return true;
    }

    // Keep earlier slices of a multi-frame prewarm alive across main-viewport frames.
    for (std::size_t i = 0; i < cursor; ++i) {
        const VisualMeshRenderItem& prev = scene.visual_meshes[i];
        const MeshCacheKey mkey{prev.mesh_id.operator std::uint64_t(), prev.surface_index};
        if (auto mit = mesh_cache_.find(mkey); mit != mesh_cache_.end()) {
            mit->second.last_used_frame = frame_index_;
        }
        const std::array<const RenderTextureSnapshot*, 5> prev_textures = {
                &prev.material.albedo_texture,
                &prev.material.metallic_roughness_texture,
                &prev.material.normal_texture,
                &prev.material.occlusion_texture,
                &prev.material.emissive_texture};
        for (const RenderTextureSnapshot* tex : prev_textures) {
            if (tex != nullptr && tex->IsValid()) {
                const TextureCacheKey tkey{tex->texture_id.operator std::uint64_t()};
                if (auto tit = texture_cache_.find(tkey); tit != texture_cache_.end()) {
                    tit->second.last_used_frame = frame_index_;
                }
            }
        }
    }

    const auto start = std::chrono::steady_clock::now();
    std::size_t uploaded_items = 0;
    while (cursor < total) {
        const VisualMeshRenderItem& item = scene.visual_meshes[cursor];
        (void)GetOrCreateMesh(item);
        const std::array<const RenderTextureSnapshot*, 5> textures = {
                &item.material.albedo_texture,
                &item.material.metallic_roughness_texture,
                &item.material.normal_texture,
                &item.material.occlusion_texture,
                &item.material.emissive_texture};
        for (const RenderTextureSnapshot* tex : textures) {
            if (tex != nullptr && tex->IsValid()) {
                (void)GetOrCreateTexture(*tex);
            }
        }
        ++cursor;
        ++uploaded_items;

        if (max_items_per_call > 0 && uploaded_items >= max_items_per_call) {
            break;
        }
        if (budget_ms > 0.0) {
            const double elapsed = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - start)
                                           .count();
            if (elapsed >= budget_ms) {
                break;
            }
        }
    }
    return cursor >= total;
}

std::size_t GLRasterizerScene::ReleaseSceneSnapshotResources(const RenderSceneSnapshot& scene) {
    std::size_t released = 0;
    if (scene.environment.environment_texture.IsValid()) {
        const TextureCacheKey env_key{scene.environment.environment_texture.texture_id.operator std::uint64_t()};
        if (auto tit = texture_cache_.find(env_key); tit != texture_cache_.end()) {
            if (tit->second.texture != 0) {
                glDeleteTextures(1, &tit->second.texture);
            }
            texture_cache_.erase(tit);
            ++released;
        }
    }
    for (const VisualMeshRenderItem& item : scene.visual_meshes) {
        const MeshCacheKey mkey{item.mesh_id.operator std::uint64_t(), item.surface_index};
        if (auto mit = mesh_cache_.find(mkey); mit != mesh_cache_.end()) {
            DestroyMeshEntry(mit->second);
            mesh_cache_.erase(mit);
            ++released;
        }
        const std::array<const RenderTextureSnapshot*, 5> textures = {
                &item.material.albedo_texture,
                &item.material.metallic_roughness_texture,
                &item.material.normal_texture,
                &item.material.occlusion_texture,
                &item.material.emissive_texture};
        for (const RenderTextureSnapshot* tex : textures) {
            if (tex != nullptr && tex->IsValid()) {
                const TextureCacheKey tkey{tex->texture_id.operator std::uint64_t()};
                if (auto tit = texture_cache_.find(tkey); tit != texture_cache_.end()) {
                    if (tit->second.texture != 0) {
                        glDeleteTextures(1, &tit->second.texture);
                    }
                    texture_cache_.erase(tit);
                    ++released;
                }
            }
        }
    }
    return released;
}

} // namespace gobot::opengl
