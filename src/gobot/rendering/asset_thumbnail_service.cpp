/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/rendering/asset_thumbnail_service.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/image.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/rendering/rendering_server_globals.hpp"
#include "gobot/rendering/scene_render_items.hpp"
#include "gobot/rendering/texture_storage.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/mesh.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"

namespace gobot {
namespace {

bool IsRenderableAssetKind(AssetFileKind kind) noexcept {
    switch (kind) {
        case AssetFileKind::SceneJscn:
        case AssetFileKind::ResourceJres:
        case AssetFileKind::UrdfModel:
        case AssetFileKind::MjcfModel:
        case AssetFileKind::Mesh:
        case AssetFileKind::ImageTexture:
            return true;
        case AssetFileKind::Unknown:
        case AssetFileKind::PythonScript:
        case AssetFileKind::Shader:
        case AssetFileKind::Other:
            return false;
    }
    return false;
}

void ApplyStudioLightingPreset(const ThumbnailRenderConfig& config, RenderSceneSnapshot& scene) {
    scene.lights.clear();
    if (config.lighting_background_preset == "studio_high_contrast_v1") {
        scene.environment.clear_color = Color(0.08f, 0.09f, 0.11f, 1.0f);
        scene.environment.sky_color = Color(0.50f, 0.58f, 0.70f, 1.0f);
        scene.environment.ground_color = Color(0.07f, 0.08f, 0.09f, 1.0f);
        scene.environment.ambient_intensity = 0.30;
        scene.environment.exposure = 1.0;
    } else {
        // Default neutral 3-point robotics studio preset ("studio_3pt_neutral_v1")
        scene.environment.clear_color = Color(0.14f, 0.16f, 0.19f, 1.0f);
        scene.environment.sky_color = Color(0.66f, 0.73f, 0.82f, 1.0f);
        scene.environment.ground_color = Color(0.16f, 0.18f, 0.20f, 1.0f);
        scene.environment.ambient_intensity = 0.45;
        scene.environment.exposure = 0.98;
    }

    // Key light (upper front-right)
    scene.environment.directional_light_color = Color(1.0f, 0.97f, 0.92f, 1.0f);
    scene.environment.directional_light_direction = Vector3(0.45, -0.55, 0.70).normalized();
    scene.environment.directional_light_intensity = 1.55;

    RenderLightSnapshot key_light;
    key_light.type = RenderLightType::Directional;
    key_light.direction = Vector3(-0.45, 0.55, -0.70).normalized();
    key_light.color = Color(1.0f, 0.97f, 0.92f, 1.0f);
    key_light.intensity = 1.50;
    scene.lights.push_back(key_light);

    // Cool fill light (opposite side)
    RenderLightSnapshot fill_light;
    fill_light.type = RenderLightType::Directional;
    fill_light.direction = Vector3(0.65, 0.35, -0.35).normalized();
    fill_light.color = Color(0.76f, 0.86f, 1.0f, 1.0f);
    fill_light.intensity = 0.65;
    scene.lights.push_back(fill_light);

    // Subtle rim light (back-top separation)
    RenderLightSnapshot rim_light;
    rim_light.type = RenderLightType::Directional;
    rim_light.direction = Vector3(0.20, -0.80, -0.45).normalized();
    rim_light.color = Color(0.95f, 0.97f, 1.0f, 1.0f);
    rim_light.intensity = 0.55;
    scene.lights.push_back(rim_light);
}

RenderViewSnapshot BuildAutoFramedStudioCamera(
        const RenderSceneSnapshot& scene,
        const ThumbnailRenderConfig& config) {
    bool has_bounds = false;
    Vector3 bmin = Vector3::Constant(std::numeric_limits<RealType>::max());
    Vector3 bmax = Vector3::Constant(std::numeric_limits<RealType>::lowest());

    for (const VisualMeshRenderItem& item : scene.visual_meshes) {
        if (!item.visible_in_rgb || !item.world_bounds.IsValid()) continue;
        const Vector3 mn = item.world_bounds.GetMin();
        const Vector3 mx = item.world_bounds.GetMax();
        if (!mn.allFinite() || !mx.allFinite()) continue;
        bmin = bmin.cwiseMin(mn);
        bmax = bmax.cwiseMax(mx);
        has_bounds = true;
    }

    Vector3 center = Vector3::Zero();
    RealType radius = static_cast<RealType>(0.5);
    if (has_bounds) {
        center = static_cast<RealType>(0.5) * (bmin + bmax);
        const Vector3 extent = bmax - bmin;
        radius = std::max<RealType>(static_cast<RealType>(0.05),
                                    static_cast<RealType>(0.5) * extent.norm());
    }

    // 3/4 isometric robotics studio angle (Z-up right-handed world frame).
    constexpr double kPi = 3.14159265358979323846;
    const double az_rad = 38.0 * kPi / 180.0;
    const double el_rad = 24.0 * kPi / 180.0;
    const double fov_deg = 38.0;
    const double half_fov_rad = 0.5 * fov_deg * kPi / 180.0;

    const Vector3 view_dir(
            static_cast<RealType>(std::cos(el_rad) * std::cos(az_rad)),
            static_cast<RealType>(-std::cos(el_rad) * std::sin(az_rad)),
            static_cast<RealType>(std::sin(el_rad)));
    const RealType distance =
            static_cast<RealType>((static_cast<double>(radius) / std::sin(half_fov_rad)) * 1.18);
    const Vector3 eye = center + view_dir.normalized() * distance;

    const RealType z_near = std::max<RealType>(static_cast<RealType>(0.002),
                                               distance * static_cast<RealType>(0.01));
    const RealType z_far = std::max<RealType>(static_cast<RealType>(20.0),
                                              distance * static_cast<RealType>(20.0));

    Camera3D cam;
    const int res = static_cast<int>(config.ClampedResolutionPx());
    cam.SetResolution(res, res);
    cam.SetPerspective(static_cast<RealType>(fov_deg), z_near, z_far);
    cam.SetViewMatrix(eye, center, Vector3(0.0, 0.0, 1.0));

    RenderViewSnapshot view = CaptureRenderViewSnapshot(cam, RenderViewMode::Viewport);
    return view;
}

bool ResampleImageToThumbnail(
        const Ref<Image>& src,
        int target_px,
        ThumbnailPixelBuffer* out_pixels) {
    if (!src.IsValid() || target_px <= 0 || out_pixels == nullptr) return false;
    const int sw = src->GetWidth();
    const int sh = src->GetHeight();
    if (sw <= 0 || sh <= 0) return false;
    const ImageFormat fmt = src->GetFormat();
    int src_channels = 0;
    if (fmt == ImageFormat::RGB8) src_channels = 3;
    else if (fmt == ImageFormat::RGBA8) src_channels = 4;
    else return false;

    const auto& data = src->GetDataRef();
    if (data.size() < static_cast<std::size_t>(sw) * static_cast<std::size_t>(sh) *
                              static_cast<std::size_t>(src_channels)) {
        return false;
    }

    out_pixels->width = target_px;
    out_pixels->height = target_px;
    out_pixels->channels = 3;
    out_pixels->pixels.resize(static_cast<std::size_t>(target_px) * static_cast<std::size_t>(target_px) * 3u);
    for (int y = 0; y < target_px; ++y) {
        const int sy = std::clamp((y * sh) / target_px, 0, sh - 1);
        for (int x = 0; x < target_px; ++x) {
            const int sx = std::clamp((x * sw) / target_px, 0, sw - 1);
            const std::size_t sidx = (static_cast<std::size_t>(sy) * static_cast<std::size_t>(sw) +
                                      static_cast<std::size_t>(sx)) *
                                     static_cast<std::size_t>(src_channels);
            const std::size_t didx = (static_cast<std::size_t>(y) * static_cast<std::size_t>(target_px) +
                                      static_cast<std::size_t>(x)) *
                                     3u;
            out_pixels->pixels[didx + 0u] = data[sidx + 0u];
            out_pixels->pixels[didx + 1u] = data[sidx + 1u];
            out_pixels->pixels[didx + 2u] = data[sidx + 2u];
        }
    }
    return true;
}

template <typename QueueT, typename ItemT>
void InsertByPriority(QueueT& queue, ItemT item) {
    if (item.priority == ThumbnailPriority::Visible) {
        auto pos = queue.begin();
        while (pos != queue.end() && pos->priority == ThumbnailPriority::Visible) {
            ++pos;
        }
        queue.insert(pos, std::move(item));
    } else {
        queue.push_back(std::move(item));
    }
}

} // namespace

AssetThumbnailService::AssetThumbnailService(AssetThumbnailServiceOptions options)
        : options_(std::move(options)), cache_worker_(options_.disk_cache_options) {}

AssetThumbnailService::~AssetThumbnailService() {
    ReleaseGpuResources();
}

void AssetThumbnailService::ReleaseGpuResources() {
    if (offscreen_viewport_.IsValid() && RenderServer::HasInstance()) {
        RenderServer::GetInstance()->Free(offscreen_viewport_);
    }
    offscreen_viewport_ = RID{};
    offscreen_viewport_size_ = 0;

    if (RSG::texture_storage != nullptr) {
        for (const auto& entry : gpu_lru_list_) {
            if (entry.texture_rid.IsValid() && RSG::texture_storage->OwnsTexture(entry.texture_rid)) {
                RSG::texture_storage->TextureFree(entry.texture_rid);
            }
        }
    }
    gpu_lru_list_.clear();
    gpu_lru_map_.clear();
    gpu_cache_bytes_ = 0;
}

void AssetThumbnailService::SetProjectRoot(std::string project_root) {
    if (project_root_ == project_root) {
        return;
    }
    project_root_ = std::move(project_root);
    ++active_epoch_;
    CancelOffscreenRequests(active_epoch_);
    path_records_.clear();
}

void AssetThumbnailService::SetRenderConfig(ThumbnailRenderConfig config) {
    if (options_.render_config == config) {
        return;
    }
    options_.render_config = std::move(config);
    ++active_epoch_;
    CancelOffscreenRequests(active_epoch_);
    path_records_.clear();
}

void AssetThumbnailService::SetGpuCacheBudgetBytes(std::size_t max_bytes) {
    options_.max_gpu_cache_bytes = max_bytes;
    EvictGpuCacheToBudget();
}

void AssetThumbnailService::SetMainThreadFrameBudgetMs(double budget_ms) {
    options_.main_thread_frame_budget_ms = std::max(0.0, budget_ms);
}

void AssetThumbnailService::InvalidateAsset(const std::string& res_path) {
    const std::string norm = ProjectAssetIndex::NormalizeResPath(res_path);
    std::uint64_t& gen = asset_generations_[norm];
    gen = std::max<std::uint64_t>(gen, 1u) + 1u;
    path_records_.erase(norm);
    cache_worker_.InvalidateAsset(norm, gen);
    for (auto it = pending_uploads_.begin(); it != pending_uploads_.end();) {
        if (it->res_path == norm) {
            it = pending_uploads_.erase(it);
            ++cancelled_main_thread_jobs_;
        } else {
            ++it;
        }
    }
    for (auto it = pending_renders_.begin(); it != pending_renders_.end();) {
        if (it->res_path == norm) {
            it = pending_renders_.erase(it);
            ++cancelled_main_thread_jobs_;
        } else {
            ++it;
        }
    }
}

void AssetThumbnailService::CancelOffscreenRequests(std::uint64_t min_valid_epoch) {
    if (min_valid_epoch > active_epoch_) {
        active_epoch_ = min_valid_epoch;
    }
    cache_worker_.CancelStaleRequests(min_valid_epoch);

    for (auto it = pending_uploads_.begin(); it != pending_uploads_.end();) {
        if (it->request_epoch < min_valid_epoch) {
            if (auto rec = path_records_.find(it->res_path);
                rec != path_records_.end() && rec->second.state == AssetThumbnailState::Pending &&
                rec->second.last_requested_epoch < min_valid_epoch) {
                rec->second.state = AssetThumbnailState::NotRequested;
            }
            it = pending_uploads_.erase(it);
            ++cancelled_main_thread_jobs_;
        } else {
            ++it;
        }
    }
    for (auto it = pending_renders_.begin(); it != pending_renders_.end();) {
        if (it->request_epoch < min_valid_epoch) {
            if (auto rec = path_records_.find(it->res_path);
                rec != path_records_.end() && rec->second.state == AssetThumbnailState::Pending &&
                rec->second.last_requested_epoch < min_valid_epoch) {
                rec->second.state = AssetThumbnailState::NotRequested;
            }
            it = pending_renders_.erase(it);
            ++cancelled_main_thread_jobs_;
        } else {
            ++it;
        }
    }
    for (auto& [path, rec] : path_records_) {
        if (rec.state == AssetThumbnailState::Pending && rec.last_requested_epoch < min_valid_epoch) {
            rec.state = AssetThumbnailState::NotRequested;
        }
    }
}

void AssetThumbnailService::TouchGpuLru(const std::string& cache_key) {
    const auto it = gpu_lru_map_.find(cache_key);
    if (it != gpu_lru_map_.end() && it->second != gpu_lru_list_.begin()) {
        gpu_lru_list_.splice(gpu_lru_list_.begin(), gpu_lru_list_, it->second);
    }
}

AssetThumbnailView AssetThumbnailService::RequestOrGet(
        const std::string& res_path,
        AssetFileKind file_kind,
        ThumbnailPriority priority) {
    AssetThumbnailView view;
    const std::string norm = ProjectAssetIndex::NormalizeResPath(res_path);
    if (norm.empty() || project_root_.empty()) {
        view.state = AssetThumbnailState::Failed;
        view.error = "Project root or asset path is empty.";
        return view;
    }

    if (!IsRenderableAssetKind(file_kind)) {
        auto& rec = path_records_[norm];
        if (rec.state != AssetThumbnailState::FallbackBadge) {
            rec.state = AssetThumbnailState::FallbackBadge;
            ++fallback_badge_results_;
        }
        view.state = AssetThumbnailState::FallbackBadge;
        return view;
    }

    auto& rec = path_records_[norm];
    if (rec.state == AssetThumbnailState::Ready && !rec.active_cache_key.empty()) {
        const auto gpu_it = gpu_lru_map_.find(rec.active_cache_key);
        if (gpu_it != gpu_lru_map_.end()) {
            TouchGpuLru(rec.active_cache_key);
            const GpuCacheEntry& entry = *gpu_it->second;
            view.state = AssetThumbnailState::Ready;
            view.texture_rid = entry.texture_rid;
            view.native_handle = entry.native_handle;
            view.width = entry.width;
            view.height = entry.height;
            view.cache_key = entry.cache_key;
            return view;
        }
        // Evicted from GPU VRAM LRU -> re-request (will quickly hit content-addressed disk cache!).
        rec.state = AssetThumbnailState::NotRequested;
    }

    if (rec.state == AssetThumbnailState::FallbackBadge) {
        view.state = AssetThumbnailState::FallbackBadge;
        return view;
    }

    if (rec.state == AssetThumbnailState::Pending) {
        rec.last_requested_epoch = std::max(rec.last_requested_epoch, active_epoch_);
        // Promote Prefetch -> Visible if newly scrolled into viewport.
        if (priority == ThumbnailPriority::Visible && rec.last_priority != ThumbnailPriority::Visible) {
            rec.last_priority = ThumbnailPriority::Visible;
            ThumbnailLookupRequest req;
            req.project_root = project_root_;
            req.res_path = norm;
            req.file_kind = file_kind;
            req.render_config = options_.render_config;
            req.priority = priority;
            req.request_epoch = active_epoch_;
            req.asset_generation = rec.asset_generation;
            req.request_seq = rec.active_request_seq;
            cache_worker_.RequestLookup(std::move(req));
        }
        view.state = AssetThumbnailState::Pending;
        return view;
    }

    std::uint64_t& current_gen = asset_generations_[norm];
    if (current_gen == 0) {
        current_gen = 1u;
    }
    const std::uint64_t req_seq = ++next_request_seq_;

    rec.state = AssetThumbnailState::Pending;
    rec.last_requested_epoch = active_epoch_;
    rec.asset_generation = current_gen;
    rec.active_request_seq = req_seq;
    rec.last_priority = priority;
    rec.error.clear();

    ThumbnailLookupRequest req;
    req.project_root = project_root_;
    req.res_path = norm;
    req.file_kind = file_kind;
    req.render_config = options_.render_config;
    req.priority = priority;
    req.request_epoch = active_epoch_;
    req.asset_generation = current_gen;
    req.request_seq = req_seq;
    cache_worker_.RequestLookup(std::move(req));

    view.state = AssetThumbnailState::Pending;
    return view;
}

bool AssetThumbnailService::EnsureOffscreenViewport(int resolution_px) {
    if (!RenderServer::HasInstance() || RSG::texture_storage == nullptr) {
        return false;
    }
    RenderServer* rs = RenderServer::GetInstance();
    if (!offscreen_viewport_.IsValid()) {
        offscreen_viewport_ = rs->ViewportCreate();
        if (!offscreen_viewport_.IsValid()) {
            return false;
        }
        rs->ViewportSetOutputMask(offscreen_viewport_, RenderOutputBit(RenderOutputType::Rgb));
        offscreen_viewport_size_ = 0;
    }
    if (offscreen_viewport_size_ != resolution_px) {
        rs->ViewportSetSize(offscreen_viewport_, resolution_px, resolution_px);
        offscreen_viewport_size_ = resolution_px;
    }
    return true;
}

bool AssetThumbnailService::HasRealGpuViewport(int resolution_px) {
    if (!EnsureOffscreenViewport(resolution_px)) {
        return false;
    }
    return RenderServer::GetInstance()->GetRenderTargetColorTextureNativeHandle(offscreen_viewport_) != nullptr;
}

bool AssetThumbnailService::UploadPixelsToGpuCache(
        const std::string& cache_key,
        const ThumbnailPixelBuffer& pixels,
        std::string* out_error) {
    if (!pixels.IsValid()) {
        if (out_error) *out_error = "Invalid pixel buffer for GPU thumbnail upload.";
        return false;
    }
    if (RSG::texture_storage == nullptr) {
        if (out_error) *out_error = "RendererTextureStorage is unavailable.";
        return false;
    }

    // Already resident in GPU LRU cache? Just touch recency.
    if (const auto existing = gpu_lru_map_.find(cache_key); existing != gpu_lru_map_.end()) {
        TouchGpuLru(cache_key);
        return true;
    }

    const ImageFormat fmt = (pixels.channels == 4) ? ImageFormat::RGBA8 : ImageFormat::RGB8;
    Ref<Image> img = MakeRef<Image>(pixels.width, pixels.height, false, fmt, pixels.pixels);
    const RID tex = RSG::texture_storage->TextureAllocate();
    if (!tex.IsValid()) {
        if (out_error) *out_error = "TextureAllocate failed for thumbnail.";
        return false;
    }
    RSG::texture_storage->Texture2DInitialize(tex, img);
    RSG::texture_storage->TextureSetLinearFilter(tex, true);
    void* handle = RSG::texture_storage->GetTextureNativeHandle(tex);

    GpuCacheEntry entry;
    entry.cache_key = cache_key;
    entry.texture_rid = tex;
    entry.native_handle = handle;
    entry.width = pixels.width;
    entry.height = pixels.height;
    entry.byte_size = pixels.ByteSize();

    gpu_lru_list_.push_front(std::move(entry));
    gpu_lru_map_[cache_key] = gpu_lru_list_.begin();
    gpu_cache_bytes_ += pixels.ByteSize();
    ++gpu_uploads_completed_;

    EvictGpuCacheToBudget();
    return true;
}

void AssetThumbnailService::EvictGpuCacheToBudget() {
    if (options_.max_gpu_cache_bytes == 0 && options_.max_gpu_cache_entries == 0) {
        return;
    }
    while (!gpu_lru_list_.empty() &&
           ((options_.max_gpu_cache_bytes > 0 && gpu_cache_bytes_ > options_.max_gpu_cache_bytes) ||
            (options_.max_gpu_cache_entries > 0 && gpu_lru_list_.size() > options_.max_gpu_cache_entries))) {
        const GpuCacheEntry victim = gpu_lru_list_.back();
        gpu_lru_map_.erase(victim.cache_key);
        gpu_cache_bytes_ = (gpu_cache_bytes_ >= victim.byte_size)
                                   ? (gpu_cache_bytes_ - victim.byte_size)
                                   : 0;
        if (RSG::texture_storage != nullptr &&
            victim.texture_rid.IsValid() &&
            RSG::texture_storage->OwnsTexture(victim.texture_rid)) {
            RSG::texture_storage->TextureFree(victim.texture_rid);
        }
        gpu_lru_list_.pop_back();
        ++gpu_cache_evictions_;
    }
}

bool AssetThumbnailService::RenderAssetOffscreenGpu(
        const PendingRenderItem& item,
        ThumbnailPixelBuffer* out_pixels,
        bool* out_use_fallback_badge,
        std::string* out_error) {
    *out_use_fallback_badge = false;
    const int res_px = static_cast<int>(item.render_config.ClampedResolutionPx());

    if (pixel_renderer_override_) {
        return pixel_renderer_override_(
                item.project_root, item.res_path, item.file_kind, item.render_config, out_pixels, out_error);
    }

    // Image textures can be resampled purely on CPU without touching the 3D offscreen viewport.
    if (item.file_kind == AssetFileKind::ImageTexture) {
        ProjectSettings local_settings(/*register_singleton=*/false);
        local_settings.SetProjectPath(item.project_root);
        const std::string abs_path = local_settings.GlobalizePath(item.res_path);
        Ref<Image> img = Image::LoadFromFile(abs_path);
        if (!img.IsValid() || !ResampleImageToThumbnail(img, res_px, out_pixels)) {
            *out_use_fallback_badge = true;
            return false;
        }
        return true;
    }

    if (!HasRealGpuViewport(res_px)) {
        // CPU-only / stub rasterizer: cleanly fall back to category badge without polluting disk cache!
        *out_use_fallback_badge = true;
        return false;
    }

    ProjectSettings local_settings(/*register_singleton=*/false);
    local_settings.SetProjectPath(item.project_root);
    ProjectSettings::Scope settings_scope(&local_settings);

    Node* temp_root = nullptr;
    struct TempNodeGuard {
        Node*& ptr;
        ~TempNodeGuard() {
            if (ptr != nullptr) {
                Object::Delete(ptr);
                ptr = nullptr;
            }
        }
    } temp_guard{temp_root};

    if (item.file_kind == AssetFileKind::SceneJscn ||
        item.file_kind == AssetFileKind::UrdfModel ||
        item.file_kind == AssetFileKind::MjcfModel) {
        Ref<Resource> res = ResourceLoader::Load(
                item.res_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore);
        Ref<PackedScene> packed = dynamic_pointer_cast<PackedScene>(res);
        if (!packed.IsValid()) {
            *out_use_fallback_badge = true;
            if (out_error) *out_error = "Could not load scene asset for thumbnail: " + item.res_path;
            return false;
        }
        temp_root = packed->InstantiateDeferred(nullptr);
        if (temp_root == nullptr) {
            *out_use_fallback_badge = true;
            if (out_error) *out_error = "Could not instantiate scene asset for thumbnail: " + item.res_path;
            return false;
        }
        if (auto* root3d = Object::PointerCastTo<Node3D>(temp_root)) {
            root3d->SetTransform(Affine3::Identity());
        }
    } else if (item.file_kind == AssetFileKind::Mesh) {
        Ref<Resource> res = ResourceLoader::Load(
                item.res_path, "Mesh", ResourceFormatLoader::CacheMode::Ignore);
        Ref<Mesh> mesh = dynamic_pointer_cast<Mesh>(res);
        if (!mesh.IsValid()) {
            *out_use_fallback_badge = true;
            return false;
        }
        auto* mi = Object::New<MeshInstance3D>();
        mi->SetName("ThumbnailMesh");
        mi->SetMesh(mesh);
        temp_root = mi;
    } else if (item.file_kind == AssetFileKind::ResourceJres) {
        Ref<Resource> res = ResourceLoader::Load(
                item.res_path, "Material", ResourceFormatLoader::CacheMode::Ignore);
        Ref<Material> mat = dynamic_pointer_cast<Material>(res);
        if (!mat.IsValid()) {
            *out_use_fallback_badge = true;
            return false;
        }
        auto sphere = MakeRef<SphereMesh>();
        sphere->SetRadius(static_cast<RealType>(0.5));
        sphere->SetMaterial(mat);
        auto* mi = Object::New<MeshInstance3D>();
        mi->SetName("ThumbnailMaterialSphere");
        mi->SetMesh(sphere);
        temp_root = mi;
    } else {
        *out_use_fallback_badge = true;
        return false;
    }

    RenderSceneSnapshot scene_snapshot = CaptureRenderSceneSnapshot(temp_root);

    // If a valid .jscn (e.g. camera/pad-only sensor assembly) contains no visual meshes, synthesize
    // a compact studio indicator block so its thumbnail stays visually distinct from blank space.
    if (scene_snapshot.visual_meshes.empty()) {
        auto box = MakeRef<BoxMesh>();
        box->SetSize(Vector3(0.25, 0.25, 0.25));
        auto mat = MakeRef<PBRMaterial3D>();
        mat->SetAlbedo(Color(0.28f, 0.68f, 0.88f, 1.0f));
        box->SetMaterial(mat);
        auto* fallback_mi = Object::New<MeshInstance3D>();
        fallback_mi->SetMesh(box);
        scene_snapshot = CaptureRenderSceneSnapshot(fallback_mi);
        Object::Delete(fallback_mi);
    }

    ApplyStudioLightingPreset(item.render_config, scene_snapshot);
    const RenderViewSnapshot view_snapshot = BuildAutoFramedStudioCamera(scene_snapshot, item.render_config);

    RenderServer* rs = RenderServer::GetInstance();
    rs->RenderSnapshotsToViewport(offscreen_viewport_, scene_snapshot, view_snapshot);
    std::vector<std::uint8_t> rgb = rs->ReadViewportRgbPixels(offscreen_viewport_, /*p_flip_y=*/true);
    const std::size_t expected_bytes =
            static_cast<std::size_t>(res_px) * static_cast<std::size_t>(res_px) * 3u;
    if (rgb.size() != expected_bytes) {
        *out_use_fallback_badge = true;
        if (out_error) *out_error = "Offscreen thumbnail readback returned unexpected byte size.";
        return false;
    }

    out_pixels->width = res_px;
    out_pixels->height = res_px;
    out_pixels->channels = 3;
    out_pixels->pixels = std::move(rgb);
    return true;
}

std::size_t AssetThumbnailService::TickMainThread(double override_budget_ms) {
    const auto tick_start = std::chrono::steady_clock::now();
    const double budget_ms =
            (override_budget_ms >= 0.0) ? override_budget_ms : options_.main_thread_frame_budget_ms;

    // Step 1: Drain completed pure-CPU worker lookups into prioritized main-thread queues.
    auto matches_pending_record = [&](const std::string& path,
                                      std::uint64_t epoch,
                                      std::uint64_t generation,
                                      std::uint64_t seq,
                                      std::unordered_map<std::string, PathRecord>::iterator* out_it) -> bool {
        if (epoch < active_epoch_) {
            return false;
        }
        auto it = path_records_.find(path);
        if (it == path_records_.end()) {
            return false;
        }
        if (it->second.state != AssetThumbnailState::Pending ||
            it->second.asset_generation != generation ||
            it->second.active_request_seq != seq) {
            return false;
        }
        if (out_it != nullptr) {
            *out_it = it;
        }
        return true;
    };

    const auto events = cache_worker_.PollCompletedEvents(128);
    for (auto& ev : events) {
        if (ev.kind == ThumbnailCacheEventKind::DiskStoreCompleted) {
            continue;
        }
        std::unordered_map<std::string, PathRecord>::iterator rec_it;
        if (!matches_pending_record(
                    ev.res_path, ev.request_epoch, ev.asset_generation, ev.request_seq, &rec_it)) {
            ++cancelled_main_thread_jobs_;
            continue;
        }
        if (ev.kind == ThumbnailCacheEventKind::DiskCacheHit) {
            PendingUploadItem u;
            u.res_path = std::move(ev.res_path);
            u.cache_key = std::move(ev.cache_key);
            u.priority = ev.priority;
            u.request_epoch = ev.request_epoch;
            u.asset_generation = ev.asset_generation;
            u.request_seq = ev.request_seq;
            u.pixels = std::move(ev.pixels);
            InsertByPriority(pending_uploads_, std::move(u));
        } else if (ev.kind == ThumbnailCacheEventKind::DiskCacheMiss) {
            // Check if another path already uploaded the exact same content-addressed cache_key!
            if (gpu_lru_map_.find(ev.cache_key) != gpu_lru_map_.end()) {
                TouchGpuLru(ev.cache_key);
                rec_it->second.state = AssetThumbnailState::Ready;
                rec_it->second.active_cache_key = ev.cache_key;
                continue;
            }
            PendingRenderItem r;
            r.project_root = std::move(ev.project_root);
            r.res_path = std::move(ev.res_path);
            r.file_kind = ev.file_kind;
            r.cache_key = std::move(ev.cache_key);
            r.render_config = std::move(ev.render_config);
            r.priority = ev.priority;
            r.request_epoch = ev.request_epoch;
            r.asset_generation = ev.asset_generation;
            r.request_seq = ev.request_seq;
            InsertByPriority(pending_renders_, std::move(r));
        } else {
            rec_it->second.state = AssetThumbnailState::Failed;
            rec_it->second.error = std::move(ev.error);
        }
    }

    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - tick_start)
                .count();
    };

    std::size_t processed = 0;

    // Step 2: Frame-budgeted GPU uploads from fast disk cache hits.
    std::size_t uploads_done = 0;
    while (!pending_uploads_.empty() && uploads_done < options_.max_gpu_uploads_per_tick) {
        if (processed > 0 && budget_ms > 0.0 && elapsed_ms() >= budget_ms) {
            break;
        }
        PendingUploadItem u = std::move(pending_uploads_.front());
        pending_uploads_.pop_front();
        std::unordered_map<std::string, PathRecord>::iterator rec_it;
        if (!matches_pending_record(
                    u.res_path, u.request_epoch, u.asset_generation, u.request_seq, &rec_it)) {
            ++cancelled_main_thread_jobs_;
            continue;
        }

        std::string upload_err;
        if (UploadPixelsToGpuCache(u.cache_key, u.pixels, &upload_err)) {
            rec_it->second.state = AssetThumbnailState::Ready;
            rec_it->second.active_cache_key = u.cache_key;
            rec_it->second.error.clear();
        } else {
            rec_it->second.state = AssetThumbnailState::FallbackBadge;
            rec_it->second.error = std::move(upload_err);
            ++fallback_badge_results_;
        }
        ++uploads_done;
        ++processed;
    }

    // Step 3: Frame-budgeted offscreen GPU studio renders for disk cache misses.
    std::size_t renders_done = 0;
    while (!pending_renders_.empty() && renders_done < options_.max_gpu_renders_per_tick) {
        if (processed > 0 && budget_ms > 0.0 && elapsed_ms() >= budget_ms) {
            break;
        }
        PendingRenderItem r = std::move(pending_renders_.front());
        pending_renders_.pop_front();
        std::unordered_map<std::string, PathRecord>::iterator rec_it;
        if (!matches_pending_record(
                    r.res_path, r.request_epoch, r.asset_generation, r.request_seq, &rec_it)) {
            ++cancelled_main_thread_jobs_;
            continue;
        }

        ThumbnailPixelBuffer rendered;
        bool use_fallback = false;
        std::string render_err;
        const bool rendered_ok = RenderAssetOffscreenGpu(r, &rendered, &use_fallback, &render_err);

        // Re-validate generation/sequence after render in case InvalidateAsset() was invoked re-entrantly.
        if (!matches_pending_record(
                    r.res_path, r.request_epoch, r.asset_generation, r.request_seq, &rec_it)) {
            ++cancelled_main_thread_jobs_;
            ++renders_done;
            ++processed;
            continue;
        }

        if (rendered_ok) {
            ++gpu_renders_completed_;
            std::string upload_err;
            if (UploadPixelsToGpuCache(r.cache_key, rendered, &upload_err)) {
                rec_it->second.state = AssetThumbnailState::Ready;
                rec_it->second.active_cache_key = r.cache_key;
                rec_it->second.error.clear();
            } else {
                rec_it->second.state = AssetThumbnailState::FallbackBadge;
                rec_it->second.error = std::move(upload_err);
                ++fallback_badge_results_;
            }
            // Offload PNG encoding + atomic disk write back to worker thread.
            cache_worker_.EnqueueDiskStore(r.cache_key, std::move(rendered));
        } else if (use_fallback) {
            rec_it->second.state = AssetThumbnailState::FallbackBadge;
            rec_it->second.error = std::move(render_err);
            ++fallback_badge_results_;
        } else {
            rec_it->second.state = AssetThumbnailState::Failed;
            rec_it->second.error = std::move(render_err);
        }
        ++renders_done;
        ++processed;
    }

    last_tick_duration_ms_ = elapsed_ms();
    return processed;
}

void AssetThumbnailService::SetPixelRendererOverrideForTesting(PixelRendererOverride override_fn) {
    pixel_renderer_override_ = std::move(override_fn);
}

void AssetThumbnailService::SetLookupStartHookForTesting(
        AssetThumbnailCacheWorker::LookupStartHook hook) {
    cache_worker_.SetLookupStartHookForTesting(std::move(hook));
}

bool AssetThumbnailService::WaitForWorkerIdleForTesting(std::chrono::milliseconds timeout) {
    return cache_worker_.WaitForIdleForTesting(timeout);
}

ThumbnailDiskCacheStats AssetThumbnailService::GetDiskCacheStats() const {
    return cache_worker_.GetDiskCacheStats();
}

AssetThumbnailServiceStats AssetThumbnailService::GetStats() const {
    AssetThumbnailServiceStats st;
    st.gpu_cache_entry_count = gpu_lru_list_.size();
    st.gpu_cache_bytes = gpu_cache_bytes_;
    st.gpu_cache_evictions = gpu_cache_evictions_;
    st.gpu_renders_completed = gpu_renders_completed_;
    st.gpu_uploads_completed = gpu_uploads_completed_;
    st.fallback_badge_results = fallback_badge_results_;
    st.cancelled_main_thread_jobs = cancelled_main_thread_jobs_;
    st.pending_render_queue_size = pending_renders_.size();
    st.pending_upload_queue_size = pending_uploads_.size();
    st.last_tick_duration_ms = last_tick_duration_ms_;
    st.worker_stats = cache_worker_.GetStats();
    return st;
}

} // namespace gobot
