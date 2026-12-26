/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/rendering/asset_thumbnail_service.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <thread>
#include <utility>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/image.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/rendering/rendering_server_globals.hpp"
#include "gobot/rendering/scene_render_items.hpp"
#include "gobot/rendering/texture_storage.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/mesh.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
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
    scene.environment.environment_texture = {};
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

    return CaptureRenderViewSnapshot(cam, RenderViewMode::Viewport);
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

template <typename QueueT>
void PromoteQueuedItemToVisible(QueueT& queue, const std::string& res_path) {
    for (auto it = queue.begin(); it != queue.end(); ++it) {
        if (it->res_path == res_path && it->priority != ThumbnailPriority::Visible) {
            auto moved = std::move(*it);
            moved.priority = ThumbnailPriority::Visible;
            queue.erase(it);
            InsertByPriority(queue, std::move(moved));
            return;
        }
    }
}

// Pure-CPU scene/mesh/material/image preparation executed off the main thread under
// ProjectSettings::Scope + ResourceCache::ScopedBypass (zero OpenGL calls, zero shared mutable
// ResourceCache entries). Produces either a resampled ThumbnailPixelBuffer (for ImageTexture) or
// an immutable RenderSceneSnapshot + auto-framed RenderViewSnapshot ready for incremental GPU upload.
bool PrepareAssetCpuIsolated(
        const std::string& project_root,
        const std::string& res_path,
        AssetFileKind file_kind,
        const ThumbnailRenderConfig& render_config,
        ThumbnailPixelBuffer* out_pixels,
        RenderSceneSnapshot* out_scene,
        RenderViewSnapshot* out_view,
        bool* out_use_fallback_badge,
        std::string* out_error) {
    *out_use_fallback_badge = false;
    const int res_px = static_cast<int>(render_config.ClampedResolutionPx());

    ProjectSettings local_settings(/*register_singleton=*/false);
    local_settings.SetProjectPath(project_root);
    ProjectSettings::Scope settings_scope(&local_settings);
    ResourceCache::ScopedBypass bypass_cache;

    if (file_kind == AssetFileKind::ImageTexture) {
        const std::string abs_path = local_settings.GlobalizePath(res_path);
        Ref<Image> img = Image::LoadFromFile(abs_path);
        if (!img.IsValid() || !ResampleImageToThumbnail(img, res_px, out_pixels)) {
            *out_use_fallback_badge = true;
            if (out_error) *out_error = "Could not load or resample image thumbnail: " + res_path;
            return false;
        }
        return true;
    }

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

    if (file_kind == AssetFileKind::SceneJscn ||
        file_kind == AssetFileKind::UrdfModel ||
        file_kind == AssetFileKind::MjcfModel) {
        Ref<Resource> res = ResourceLoader::Load(
                res_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore);
        Ref<PackedScene> packed = dynamic_pointer_cast<PackedScene>(res);
        if (!packed.IsValid()) {
            *out_use_fallback_badge = true;
            if (out_error) *out_error = "Could not load scene asset for thumbnail: " + res_path;
            return false;
        }
        temp_root = packed->InstantiateDeferred(nullptr);
        if (temp_root == nullptr) {
            *out_use_fallback_badge = true;
            if (out_error) *out_error = "Could not instantiate scene asset for thumbnail: " + res_path;
            return false;
        }
        if (auto* root3d = Object::PointerCastTo<Node3D>(temp_root)) {
            root3d->SetTransform(Affine3::Identity());
        }
    } else if (file_kind == AssetFileKind::Mesh) {
        Ref<Resource> res = ResourceLoader::Load(
                res_path, "Mesh", ResourceFormatLoader::CacheMode::Ignore);
        Ref<Mesh> mesh = dynamic_pointer_cast<Mesh>(res);
        if (!mesh.IsValid()) {
            *out_use_fallback_badge = true;
            return false;
        }
        auto* mi = Object::New<MeshInstance3D>();
        mi->SetName("ThumbnailMesh");
        mi->SetMesh(mesh);
        temp_root = mi;
    } else if (file_kind == AssetFileKind::ResourceJres) {
        Ref<Resource> res = ResourceLoader::Load(
                res_path, "Material", ResourceFormatLoader::CacheMode::Ignore);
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

    ApplyStudioLightingPreset(render_config, scene_snapshot);
    RenderViewSnapshot view_snapshot = BuildAutoFramedStudioCamera(scene_snapshot, render_config);

    *out_scene = std::move(scene_snapshot);
    *out_view = std::move(view_snapshot);
    return true;
}

} // namespace

// Dedicated pure-CPU background worker that parses scenes/meshes/materials/images off the main thread
// without head-of-line blocking fast disk cache lookups or PNG persistence on AssetThumbnailCacheWorker.
class AssetThumbnailService::ScenePrepWorker {
public:
    struct Request {
        std::string project_root;
        std::string res_path;
        AssetFileKind file_kind{AssetFileKind::Unknown};
        std::string cache_key;
        ThumbnailRenderConfig render_config;
        ThumbnailPriority priority{ThumbnailPriority::Visible};
        std::uint64_t project_epoch{0};
        std::uint64_t request_epoch{0};
        std::uint64_t asset_generation{0};
        std::uint64_t request_seq{0};
    };

    struct Result {
        std::string res_path;
        std::string cache_key;
        ThumbnailRenderConfig render_config;
        ThumbnailPriority priority{ThumbnailPriority::Visible};
        std::uint64_t project_epoch{0};
        std::uint64_t request_epoch{0};
        std::uint64_t asset_generation{0};
        std::uint64_t request_seq{0};
        bool ok{false};
        bool use_fallback_badge{false};
        bool has_pixels{false};
        bool has_scene{false};
        ThumbnailPixelBuffer pixels;
        RenderSceneSnapshot scene_snapshot;
        RenderViewSnapshot view_snapshot;
        double cpu_prep_ms{0.0};
        std::string error;
    };

    explicit ScenePrepWorker(std::size_t max_in_flight_results)
            : max_in_flight_results_(std::max<std::size_t>(1u, max_in_flight_results)) {
        worker_ = std::thread(&ScenePrepWorker::WorkerLoop, this);
    }

    ~ScenePrepWorker() {
        Stop();
    }

    void Stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            queue_.clear();
            completed_.clear();
            downstream_held_scenes_ = 0;
            prep_start_hook_ = nullptr;
        }
        cv_.notify_all();
        idle_cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    void Enqueue(Request req) {
        req.res_path = ProjectAssetIndex::NormalizeResPath(req.res_path);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stop_ || IsStaleLocked(req.res_path, req.project_epoch, req.request_epoch, req.asset_generation)) {
                ++cancelled_count_;
                return;
            }
            for (auto it = queue_.begin(); it != queue_.end(); ++it) {
                if (it->res_path == req.res_path && it->project_epoch == req.project_epoch) {
                    const bool newer_or_equal =
                            (req.asset_generation > it->asset_generation) ||
                            (req.asset_generation == it->asset_generation &&
                             (req.request_seq > it->request_seq ||
                              (req.request_seq == it->request_seq && req.request_epoch >= it->request_epoch)));
                    if (newer_or_equal) {
                        const bool promote = (req.priority == ThumbnailPriority::Visible &&
                                              it->priority != ThumbnailPriority::Visible);
                        *it = std::move(req);
                        if (promote) {
                            Request moved = std::move(*it);
                            queue_.erase(it);
                            InsertByPriority(queue_, std::move(moved));
                        }
                    } else {
                        ++cancelled_count_;
                    }
                    return;
                }
            }
            InsertByPriority(queue_, std::move(req));
        }
        cv_.notify_one();
    }

    void PromoteToVisible(const std::string& res_path) {
        const std::string norm = ProjectAssetIndex::NormalizeResPath(res_path);
        std::lock_guard<std::mutex> lock(mutex_);
        PromoteQueuedItemToVisible(queue_, norm);
        PromoteQueuedItemToVisible(completed_, norm);
    }

    void InvalidateAsset(const std::string& res_path, std::uint64_t min_valid_generation) {
        const std::string norm = ProjectAssetIndex::NormalizeResPath(res_path);
        bool freed_completed = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto& min_gen = min_asset_generations_[norm];
            if (min_valid_generation > min_gen) {
                min_gen = min_valid_generation;
            }
            for (auto it = queue_.begin(); it != queue_.end();) {
                if (it->res_path == norm && it->asset_generation < min_gen) {
                    it = queue_.erase(it);
                    ++cancelled_count_;
                } else {
                    ++it;
                }
            }
            for (auto it = completed_.begin(); it != completed_.end();) {
                if (it->res_path == norm && it->asset_generation < min_gen) {
                    it = completed_.erase(it);
                    ++cancelled_count_;
                    freed_completed = true;
                } else {
                    ++it;
                }
            }
        }
        if (freed_completed) {
            cv_.notify_one();
        }
    }

    void CancelStaleRequests(std::uint64_t min_valid_epoch) {
        bool freed_completed = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (min_valid_epoch > min_valid_epoch_) {
                min_valid_epoch_ = min_valid_epoch;
            }
            for (auto it = queue_.begin(); it != queue_.end();) {
                if (it->request_epoch < min_valid_epoch_) {
                    it = queue_.erase(it);
                    ++cancelled_count_;
                } else {
                    ++it;
                }
            }
            for (auto it = completed_.begin(); it != completed_.end();) {
                if (it->request_epoch < min_valid_epoch_) {
                    it = completed_.erase(it);
                    ++cancelled_count_;
                    freed_completed = true;
                } else {
                    ++it;
                }
            }
        }
        if (freed_completed) {
            cv_.notify_one();
        }
    }

    void CancelStaleProjectEpoch(std::uint64_t min_valid_project_epoch) {
        bool freed_completed = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (min_valid_project_epoch > min_valid_project_epoch_) {
                min_valid_project_epoch_ = min_valid_project_epoch;
            }
            for (auto it = queue_.begin(); it != queue_.end();) {
                if (it->project_epoch < min_valid_project_epoch_) {
                    it = queue_.erase(it);
                    ++cancelled_count_;
                } else {
                    ++it;
                }
            }
            for (auto it = completed_.begin(); it != completed_.end();) {
                if (it->project_epoch < min_valid_project_epoch_) {
                    it = completed_.erase(it);
                    ++cancelled_count_;
                    freed_completed = true;
                } else {
                    ++it;
                }
            }
        }
        if (freed_completed) {
            cv_.notify_one();
        }
    }

    void SetDownstreamHeldSceneCount(std::size_t count) {
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            downstream_held_scenes_ = count;
            UpdatePeakLocked();
            should_notify = !stop_ && !queue_.empty() &&
                            TotalInFlightLocked() < max_in_flight_results_;
        }
        if (should_notify) {
            cv_.notify_one();
        }
    }

    std::vector<Result> PollCompleted(
            std::size_t max_results,
            std::size_t max_scene_results,
            std::size_t current_downstream_held) {
        std::vector<Result> out;
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            downstream_held_scenes_ = current_downstream_held;
            std::size_t scenes_popped = 0;
            for (auto it = completed_.begin();
                 it != completed_.end() && out.size() < max_results;) {
                if (IsStaleLocked(it->res_path, it->project_epoch, it->request_epoch, it->asset_generation)) {
                    it = completed_.erase(it);
                    ++cancelled_count_;
                    continue;
                }
                if (it->ok && it->has_scene) {
                    if (scenes_popped >= max_scene_results) {
                        ++it;
                        continue;
                    }
                    ++scenes_popped;
                    // Atomically transfer ownership of this prepared scene to the main thread so
                    // WorkerLoop never observes an artificial dip in TotalInFlightLocked().
                    ++downstream_held_scenes_;
                }
                out.push_back(std::move(*it));
                it = completed_.erase(it);
            }
            UpdatePeakLocked();
            should_notify = !stop_ && !queue_.empty() &&
                            TotalInFlightLocked() < max_in_flight_results_;
        }
        if (should_notify) {
            cv_.notify_one();
        }
        return out;
    }

    void SetPrepStartHookForTesting(std::function<void(const std::string&)> hook) {
        std::lock_guard<std::mutex> lock(mutex_);
        prep_start_hook_ = std::move(hook);
    }

    [[nodiscard]] bool IsIdle() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return !busy_ && queue_.empty();
    }

    [[nodiscard]] bool IsIdleOrBackpressured() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return (!busy_ && queue_.empty()) ||
               (!busy_ && TotalInFlightLocked() >= max_in_flight_results_) ||
               stop_;
    }

    bool WaitForIdle(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        return idle_cv_.wait_for(lock, timeout, [this]() {
            return (!busy_ && queue_.empty()) ||
                   (!busy_ && TotalInFlightLocked() >= max_in_flight_results_) ||
                   stop_;
        });
    }

    [[nodiscard]] std::size_t PendingQueueSize() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

    [[nodiscard]] std::size_t CurrentInFlightPreparedScenes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return TotalInFlightLocked();
    }

    [[nodiscard]] std::size_t PeakInFlightPreparedScenes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return peak_in_flight_prepared_scenes_;
    }

    [[nodiscard]] std::uint64_t CancelledCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return cancelled_count_;
    }

private:
    [[nodiscard]] std::size_t TotalInFlightLocked() const noexcept {
        return completed_.size() + downstream_held_scenes_;
    }

    void UpdatePeakLocked() noexcept {
        const std::size_t current = TotalInFlightLocked();
        if (current > peak_in_flight_prepared_scenes_) {
            peak_in_flight_prepared_scenes_ = current;
        }
    }

    [[nodiscard]] bool IsStaleLocked(
            const std::string& res_path,
            std::uint64_t project_epoch,
            std::uint64_t request_epoch,
            std::uint64_t asset_generation) const {
        if (project_epoch < min_valid_project_epoch_ || request_epoch < min_valid_epoch_) {
            return true;
        }
        const auto it = min_asset_generations_.find(res_path);
        return it != min_asset_generations_.end() && asset_generation < it->second;
    }

    void WorkerLoop() {
        for (;;) {
            Request req;
            std::function<void(const std::string&)> hook;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this]() {
                    return stop_ || (!queue_.empty() && TotalInFlightLocked() < max_in_flight_results_);
                });
                if (stop_) {
                    return;
                }
                req = std::move(queue_.front());
                queue_.pop_front();
                if (IsStaleLocked(req.res_path, req.project_epoch, req.request_epoch, req.asset_generation)) {
                    ++cancelled_count_;
                    if (queue_.empty()) {
                        idle_cv_.notify_all();
                    }
                    continue;
                }
                busy_ = true;
                hook = prep_start_hook_;
            }

            if (hook) {
                hook(req.res_path);
            }

            // Re-check staleness after test hook before spending CPU parsing meshes/scenes.
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (stop_ || IsStaleLocked(req.res_path, req.project_epoch, req.request_epoch, req.asset_generation)) {
                    ++cancelled_count_;
                    busy_ = false;
                    idle_cv_.notify_all();
                    continue;
                }
            }

            Result res;
            res.res_path = req.res_path;
            res.cache_key = req.cache_key;
            res.render_config = req.render_config;
            res.priority = req.priority;
            res.project_epoch = req.project_epoch;
            res.request_epoch = req.request_epoch;
            res.asset_generation = req.asset_generation;
            res.request_seq = req.request_seq;

            const auto t0 = std::chrono::steady_clock::now();
            const bool prepared = PrepareAssetCpuIsolated(
                    req.project_root,
                    req.res_path,
                    req.file_kind,
                    req.render_config,
                    &res.pixels,
                    &res.scene_snapshot,
                    &res.view_snapshot,
                    &res.use_fallback_badge,
                    &res.error);
            res.cpu_prep_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
            res.ok = prepared;
            if (prepared) {
                if (req.file_kind == AssetFileKind::ImageTexture) {
                    res.has_pixels = res.pixels.IsValid();
                } else {
                    res.has_scene = true;
                }
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (stop_ || IsStaleLocked(req.res_path, req.project_epoch, req.request_epoch, req.asset_generation)) {
                    ++cancelled_count_;
                } else {
                    InsertByPriority(completed_, std::move(res));
                    UpdatePeakLocked();
                }
                busy_ = false;
            }
            idle_cv_.notify_all();
        }
    }

    std::size_t max_in_flight_results_{4u};
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    bool stop_{false};
    bool busy_{false};
    std::size_t downstream_held_scenes_{0};
    std::size_t peak_in_flight_prepared_scenes_{0};
    std::uint64_t min_valid_epoch_{0};
    std::uint64_t min_valid_project_epoch_{0};
    std::unordered_map<std::string, std::uint64_t> min_asset_generations_;
    std::function<void(const std::string&)> prep_start_hook_;
    std::deque<Request> queue_;
    std::deque<Result> completed_;
    std::uint64_t cancelled_count_{0};
    std::thread worker_;
};

AssetThumbnailService::AssetThumbnailService(AssetThumbnailServiceOptions options)
        : options_(std::move(options)),
          prep_worker_(std::make_unique<ScenePrepWorker>(options_.max_in_flight_prep_results)),
          cache_worker_(options_.disk_cache_options),
          use_async_prep_for_misses_(options_.enable_async_scene_prep) {
    cache_worker_.SetDiskCacheMissHandler([this](const ThumbnailCacheEvent& ev) -> bool {
        if (!use_async_prep_for_misses_.load(std::memory_order_acquire)) {
            return false;
        }
        // If another path already uploaded the exact same content-addressed key to GPU LRU,
        // let the main thread resolve it directly without re-parsing on the prep worker.
        {
            std::lock_guard<std::mutex> lock(resident_gpu_keys_mutex_);
            if (resident_gpu_keys_.find(ev.cache_key) != resident_gpu_keys_.end()) {
                return false;
            }
        }
        if (ev.file_kind != AssetFileKind::ImageTexture &&
            !has_real_gpu_viewport_cached_.load(std::memory_order_acquire)) {
            return false;
        }
        ScenePrepWorker::Request req;
        req.project_root = ev.project_root;
        req.res_path = ev.res_path;
        req.file_kind = ev.file_kind;
        req.cache_key = ev.cache_key;
        req.render_config = ev.render_config;
        req.priority = ev.priority;
        req.project_epoch = ev.project_epoch;
        req.request_epoch = ev.request_epoch;
        req.asset_generation = ev.asset_generation;
        req.request_seq = ev.request_seq;
        prep_worker_->Enqueue(std::move(req));
        return true;
    });
}

AssetThumbnailService::~AssetThumbnailService() {
    Shutdown();
}

void AssetThumbnailService::Shutdown() {
    // Stop cache worker FIRST so no miss callback can enqueue into prep_worker_ during teardown,
    // then join prep_worker_, and finally release all GPU resources on the main thread.
    cache_worker_.Stop();
    if (prep_worker_) {
        prep_worker_->Stop();
    }
    ReleaseGpuResources();
}

void AssetThumbnailService::ReleaseActiveStagedSceneGpuResources() {
    if (!active_staged_scene_.has_value()) {
        return;
    }
    if (active_staged_scene_->has_uploaded_gpu_resources && RenderServer::HasInstance()) {
        RenderServer::GetInstance()->ReleaseSceneSnapshotResources(active_staged_scene_->scene_snapshot);
        ++transient_gpu_snapshots_released_;
    }
    active_staged_scene_.reset();
}

void AssetThumbnailService::SyncPrepWorkerBackpressure() {
    if (prep_worker_) {
        prep_worker_->SetDownstreamHeldSceneCount(MainThreadHeldPreparedSceneCount());
    }
}

void AssetThumbnailService::ReleaseGpuResources() {
    ++project_epoch_;
    ++active_epoch_;
    cache_worker_.CancelStaleProjectEpoch(project_epoch_);
    if (prep_worker_) {
        prep_worker_->CancelStaleProjectEpoch(project_epoch_);
    }

    ReleaseActiveStagedSceneGpuResources();
    pending_uploads_.clear();
    pending_renders_.clear();
    pending_prepared_scenes_.clear();
    path_records_.clear();
    SyncPrepWorkerBackpressure();

    if (offscreen_viewport_.IsValid() && RenderServer::HasInstance()) {
        RenderServer::GetInstance()->Free(offscreen_viewport_);
    }
    offscreen_viewport_ = RID{};
    offscreen_viewport_size_ = 0;
    has_real_gpu_viewport_cached_.store(false, std::memory_order_release);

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
    {
        std::lock_guard<std::mutex> lock(resident_gpu_keys_mutex_);
        resident_gpu_keys_.clear();
    }
}

void AssetThumbnailService::SetProjectRoot(std::string project_root) {
    if (project_root_ == project_root) {
        return;
    }
    project_root_ = std::move(project_root);
    ++project_epoch_;
    ++active_epoch_;
    cache_worker_.CancelStaleProjectEpoch(project_epoch_);
    if (prep_worker_) {
        prep_worker_->CancelStaleProjectEpoch(project_epoch_);
    }
    ReleaseActiveStagedSceneGpuResources();
    cancelled_main_thread_jobs_ +=
            pending_uploads_.size() + pending_renders_.size() + pending_prepared_scenes_.size();
    pending_uploads_.clear();
    pending_renders_.clear();
    pending_prepared_scenes_.clear();
    path_records_.clear();
    SyncPrepWorkerBackpressure();
}

void AssetThumbnailService::SetRenderConfig(ThumbnailRenderConfig config) {
    if (options_.render_config == config) {
        return;
    }
    options_.render_config = std::move(config);
    ++project_epoch_;
    ++active_epoch_;
    cache_worker_.CancelStaleProjectEpoch(project_epoch_);
    if (prep_worker_) {
        prep_worker_->CancelStaleProjectEpoch(project_epoch_);
    }
    ReleaseActiveStagedSceneGpuResources();
    cancelled_main_thread_jobs_ +=
            pending_uploads_.size() + pending_renders_.size() + pending_prepared_scenes_.size();
    pending_uploads_.clear();
    pending_renders_.clear();
    pending_prepared_scenes_.clear();
    path_records_.clear();
    SyncPrepWorkerBackpressure();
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
    if (prep_worker_) {
        prep_worker_->InvalidateAsset(norm, gen);
    }
    if (active_staged_scene_.has_value() && active_staged_scene_->res_path == norm) {
        ReleaseActiveStagedSceneGpuResources();
        ++cancelled_main_thread_jobs_;
    }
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
    for (auto it = pending_prepared_scenes_.begin(); it != pending_prepared_scenes_.end();) {
        if (it->res_path == norm) {
            it = pending_prepared_scenes_.erase(it);
            ++cancelled_main_thread_jobs_;
        } else {
            ++it;
        }
    }
    SyncPrepWorkerBackpressure();
}

void AssetThumbnailService::CancelOffscreenRequests(std::uint64_t min_valid_epoch) {
    if (min_valid_epoch > active_epoch_) {
        active_epoch_ = min_valid_epoch;
    }
    cache_worker_.CancelStaleRequests(min_valid_epoch);
    if (prep_worker_) {
        prep_worker_->CancelStaleRequests(min_valid_epoch);
    }

    if (active_staged_scene_.has_value() && active_staged_scene_->request_epoch < min_valid_epoch) {
        if (auto rec = path_records_.find(active_staged_scene_->res_path);
            rec != path_records_.end() && rec->second.state == AssetThumbnailState::Pending &&
            rec->second.last_requested_epoch < min_valid_epoch) {
            rec->second.state = AssetThumbnailState::NotRequested;
        }
        ReleaseActiveStagedSceneGpuResources();
        ++cancelled_main_thread_jobs_;
    }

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
    for (auto it = pending_prepared_scenes_.begin(); it != pending_prepared_scenes_.end();) {
        if (it->request_epoch < min_valid_epoch) {
            if (auto rec = path_records_.find(it->res_path);
                rec != path_records_.end() && rec->second.state == AssetThumbnailState::Pending &&
                rec->second.last_requested_epoch < min_valid_epoch) {
                rec->second.state = AssetThumbnailState::NotRequested;
            }
            it = pending_prepared_scenes_.erase(it);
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
    SyncPrepWorkerBackpressure();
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

    // Probe real GPU offscreen viewport capability on the main thread once so background cache misses
    // know whether off-thread scene prep can be rendered on GPU (without touching GL from workers).
    if (!pixel_renderer_override_ && file_kind != AssetFileKind::ImageTexture) {
        const int res_px = static_cast<int>(options_.render_config.ClampedResolutionPx());
        has_real_gpu_viewport_cached_.store(HasRealGpuViewport(res_px), std::memory_order_release);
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
        // Promote Prefetch -> Visible across all queues if newly scrolled into viewport.
        if (priority == ThumbnailPriority::Visible && rec.last_priority != ThumbnailPriority::Visible) {
            rec.last_priority = ThumbnailPriority::Visible;
            ThumbnailLookupRequest req;
            req.project_root = project_root_;
            req.res_path = norm;
            req.file_kind = file_kind;
            req.render_config = options_.render_config;
            req.priority = priority;
            req.project_epoch = rec.project_epoch;
            req.request_epoch = active_epoch_;
            req.asset_generation = rec.asset_generation;
            req.request_seq = rec.active_request_seq;
            cache_worker_.RequestLookup(std::move(req));
            if (prep_worker_) {
                prep_worker_->PromoteToVisible(norm);
            }
            PromoteQueuedItemToVisible(pending_uploads_, norm);
            PromoteQueuedItemToVisible(pending_prepared_scenes_, norm);
            PromoteQueuedItemToVisible(pending_renders_, norm);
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
    rec.project_epoch = project_epoch_;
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
    req.project_epoch = project_epoch_;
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

    const auto t0 = std::chrono::steady_clock::now();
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
    const double up_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
    last_thumb_tex_upload_ms_ = up_ms;
    max_thumb_tex_upload_ms_ = std::max(max_thumb_tex_upload_ms_, up_ms);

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
    {
        std::lock_guard<std::mutex> lock(resident_gpu_keys_mutex_);
        resident_gpu_keys_.insert(cache_key);
    }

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
        {
            std::lock_guard<std::mutex> lock(resident_gpu_keys_mutex_);
            resident_gpu_keys_.erase(victim.cache_key);
        }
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

    if (item.file_kind != AssetFileKind::ImageTexture && !HasRealGpuViewport(res_px)) {
        // CPU-only / stub rasterizer: cleanly fall back to category badge without polluting disk cache.
        *out_use_fallback_badge = true;
        return false;
    }

    RenderSceneSnapshot scene_snapshot;
    RenderViewSnapshot view_snapshot;
    const auto t_cpu0 = std::chrono::steady_clock::now();
    const bool prepared = PrepareAssetCpuIsolated(
            item.project_root,
            item.res_path,
            item.file_kind,
            item.render_config,
            out_pixels,
            &scene_snapshot,
            &view_snapshot,
            out_use_fallback_badge,
            out_error);
    const double cpu_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_cpu0)
                                  .count();
    last_cpu_prep_ms_ = cpu_ms;
    max_cpu_prep_ms_ = std::max(max_cpu_prep_ms_, cpu_ms);
    total_cpu_prep_ms_ += cpu_ms;
    ++cpu_prep_completed_;
    if (!prepared) {
        return false;
    }
    if (item.file_kind == AssetFileKind::ImageTexture) {
        return true;
    }

    RenderServer* rs = RenderServer::GetInstance();
    const auto t_r0 = std::chrono::steady_clock::now();
    rs->RenderSnapshotsToViewport(offscreen_viewport_, scene_snapshot, view_snapshot);
    std::vector<std::uint8_t> rgb = rs->ReadViewportRgbPixels(offscreen_viewport_, /*p_flip_y=*/true);
    const double r_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_r0)
                                .count();
    last_offscreen_render_ms_ = r_ms;
    max_offscreen_render_ms_ = std::max(max_offscreen_render_ms_, r_ms);
    total_offscreen_render_ms_ += r_ms;
    rs->ReleaseSceneSnapshotResources(scene_snapshot);
    ++transient_gpu_snapshots_released_;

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

    auto matches_pending_record = [&](const std::string& path,
                                      std::uint64_t proj_epoch,
                                      std::uint64_t epoch,
                                      std::uint64_t generation,
                                      std::uint64_t seq,
                                      std::unordered_map<std::string, PathRecord>::iterator* out_it) -> bool {
        if (proj_epoch != project_epoch_ || epoch < active_epoch_) {
            return false;
        }
        auto it = path_records_.find(path);
        if (it == path_records_.end()) {
            return false;
        }
        if (it->second.state != AssetThumbnailState::Pending ||
            it->second.project_epoch != proj_epoch ||
            it->second.asset_generation != generation ||
            it->second.active_request_seq != seq) {
            return false;
        }
        if (out_it != nullptr) {
            *out_it = it;
        }
        return true;
    };

    // Step 1: Drain completed cache-worker lookups (disk hits, errors, or non-async-prep misses).
    const auto events = cache_worker_.PollCompletedEvents(128);
    for (auto& ev : events) {
        if (ev.kind == ThumbnailCacheEventKind::DiskStoreCompleted) {
            continue;
        }
        std::unordered_map<std::string, PathRecord>::iterator rec_it;
        if (!matches_pending_record(
                    ev.res_path, ev.project_epoch, ev.request_epoch,
                    ev.asset_generation, ev.request_seq, &rec_it)) {
            ++cancelled_main_thread_jobs_;
            continue;
        }
        if (ev.kind == ThumbnailCacheEventKind::DiskCacheHit) {
            PendingUploadItem u;
            u.res_path = std::move(ev.res_path);
            u.cache_key = std::move(ev.cache_key);
            u.priority = ev.priority;
            u.project_epoch = ev.project_epoch;
            u.request_epoch = ev.request_epoch;
            u.asset_generation = ev.asset_generation;
            u.request_seq = ev.request_seq;
            u.store_to_disk = false;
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
            if (!pixel_renderer_override_ && options_.enable_async_scene_prep) {
                const int res_px = static_cast<int>(ev.render_config.ClampedResolutionPx());
                if (ev.file_kind != AssetFileKind::ImageTexture && !HasRealGpuViewport(res_px)) {
                    rec_it->second.state = AssetThumbnailState::FallbackBadge;
                    rec_it->second.error.clear();
                    ++fallback_badge_results_;
                    continue;
                }
                has_real_gpu_viewport_cached_.store(true, std::memory_order_release);
                ScenePrepWorker::Request preq;
                preq.project_root = std::move(ev.project_root);
                preq.res_path = std::move(ev.res_path);
                preq.file_kind = ev.file_kind;
                preq.cache_key = std::move(ev.cache_key);
                preq.render_config = std::move(ev.render_config);
                preq.priority = ev.priority;
                preq.project_epoch = ev.project_epoch;
                preq.request_epoch = ev.request_epoch;
                preq.asset_generation = ev.asset_generation;
                preq.request_seq = ev.request_seq;
                prep_worker_->Enqueue(std::move(preq));
                continue;
            }
            PendingRenderItem r;
            r.project_root = std::move(ev.project_root);
            r.res_path = std::move(ev.res_path);
            r.file_kind = ev.file_kind;
            r.cache_key = std::move(ev.cache_key);
            r.render_config = std::move(ev.render_config);
            r.priority = ev.priority;
            r.project_epoch = ev.project_epoch;
            r.request_epoch = ev.request_epoch;
            r.asset_generation = ev.asset_generation;
            r.request_seq = ev.request_seq;
            InsertByPriority(pending_renders_, std::move(r));
        } else {
            rec_it->second.state = AssetThumbnailState::Failed;
            rec_it->second.error = std::move(ev.error);
        }
    }

    // Step 2: Drain completed off-thread CPU scene/image preparations under unified pipeline backpressure
    // covering worker completed queue + main-thread pending_prepared_scenes_ + active_staged_scene_.
    if (prep_worker_) {
        const std::size_t max_in_flight = std::max<std::size_t>(1u, options_.max_in_flight_prep_results);
        const std::size_t held_scenes = MainThreadHeldPreparedSceneCount();
        const std::size_t scene_room = (held_scenes < max_in_flight) ? (max_in_flight - held_scenes) : 0u;
        const auto prepared_results = prep_worker_->PollCompleted(16u, scene_room, held_scenes);
        for (auto& res : prepared_results) {
            std::unordered_map<std::string, PathRecord>::iterator rec_it;
            if (!matches_pending_record(
                        res.res_path, res.project_epoch, res.request_epoch,
                        res.asset_generation, res.request_seq, &rec_it)) {
                ++stale_prep_results_discarded_;
                ++cancelled_main_thread_jobs_;
                continue;
            }
            ++cpu_prep_completed_;
            last_cpu_prep_ms_ = res.cpu_prep_ms;
            max_cpu_prep_ms_ = std::max(max_cpu_prep_ms_, res.cpu_prep_ms);
            total_cpu_prep_ms_ += res.cpu_prep_ms;

            if (res.ok && res.has_pixels) {
                PendingUploadItem u;
                u.res_path = std::move(res.res_path);
                u.cache_key = std::move(res.cache_key);
                u.priority = res.priority;
                u.project_epoch = res.project_epoch;
                u.request_epoch = res.request_epoch;
                u.asset_generation = res.asset_generation;
                u.request_seq = res.request_seq;
                u.store_to_disk = true;
                u.pixels = std::move(res.pixels);
                InsertByPriority(pending_uploads_, std::move(u));
            } else if (res.ok && res.has_scene) {
                PreparedSceneItem p;
                p.res_path = std::move(res.res_path);
                p.cache_key = std::move(res.cache_key);
                p.render_config = std::move(res.render_config);
                p.priority = res.priority;
                p.project_epoch = res.project_epoch;
                p.request_epoch = res.request_epoch;
                p.asset_generation = res.asset_generation;
                p.request_seq = res.request_seq;
                p.scene_snapshot = std::move(res.scene_snapshot);
                p.view_snapshot = std::move(res.view_snapshot);
                InsertByPriority(pending_prepared_scenes_, std::move(p));
            } else if (res.use_fallback_badge) {
                rec_it->second.state = AssetThumbnailState::FallbackBadge;
                rec_it->second.error = std::move(res.error);
                ++fallback_badge_results_;
            } else {
                rec_it->second.state = AssetThumbnailState::Failed;
                rec_it->second.error = std::move(res.error);
            }
        }
        // Reconcile downstream count in case any polled scene was discarded as stale.
        SyncPrepWorkerBackpressure();
    }

    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - tick_start)
                .count();
    };

    std::size_t processed = 0;

    // Step 3: Frame-budgeted 2D GPU uploads from fast disk cache hits and resampled images.
    std::size_t uploads_done = 0;
    while (!pending_uploads_.empty() && uploads_done < options_.max_gpu_uploads_per_tick) {
        if (processed > 0 && budget_ms > 0.0 && elapsed_ms() >= budget_ms) {
            break;
        }
        PendingUploadItem u = std::move(pending_uploads_.front());
        pending_uploads_.pop_front();
        std::unordered_map<std::string, PathRecord>::iterator rec_it;
        if (!matches_pending_record(
                    u.res_path, u.project_epoch, u.request_epoch,
                    u.asset_generation, u.request_seq, &rec_it)) {
            ++cancelled_main_thread_jobs_;
            continue;
        }

        std::string upload_err;
        if (UploadPixelsToGpuCache(u.cache_key, u.pixels, &upload_err)) {
            rec_it->second.state = AssetThumbnailState::Ready;
            rec_it->second.active_cache_key = u.cache_key;
            rec_it->second.error.clear();
            if (u.store_to_disk) {
                cache_worker_.EnqueueDiskStore(u.cache_key, std::move(u.pixels));
            }
        } else {
            rec_it->second.state = AssetThumbnailState::FallbackBadge;
            rec_it->second.error = std::move(upload_err);
            ++fallback_badge_results_;
        }
        ++uploads_done;
        ++processed;
    }

    // Step 4: Frame-budgeted incremental GPU pre-upload + fast offscreen studio render for prepared scenes.
    std::size_t renders_done = 0;
    while (renders_done < options_.max_gpu_renders_per_tick) {
        if (processed > 0 && budget_ms > 0.0 && elapsed_ms() >= budget_ms) {
            break;
        }

        if (active_staged_scene_.has_value()) {
            std::unordered_map<std::string, PathRecord>::iterator stale_check_it;
            if (!matches_pending_record(
                        active_staged_scene_->res_path,
                        active_staged_scene_->project_epoch,
                        active_staged_scene_->request_epoch,
                        active_staged_scene_->asset_generation,
                        active_staged_scene_->request_seq,
                        &stale_check_it)) {
                ReleaseActiveStagedSceneGpuResources();
                ++stale_prep_results_discarded_;
                ++cancelled_main_thread_jobs_;
            }
        }

        if (!active_staged_scene_.has_value()) {
            while (!pending_prepared_scenes_.empty()) {
                PreparedSceneItem candidate = std::move(pending_prepared_scenes_.front());
                pending_prepared_scenes_.pop_front();
                std::unordered_map<std::string, PathRecord>::iterator rec_it;
                if (!matches_pending_record(
                            candidate.res_path, candidate.project_epoch, candidate.request_epoch,
                            candidate.asset_generation, candidate.request_seq, &rec_it)) {
                    ++stale_prep_results_discarded_;
                    ++cancelled_main_thread_jobs_;
                    continue;
                }
                if (gpu_lru_map_.find(candidate.cache_key) != gpu_lru_map_.end()) {
                    TouchGpuLru(candidate.cache_key);
                    rec_it->second.state = AssetThumbnailState::Ready;
                    rec_it->second.active_cache_key = candidate.cache_key;
                    ++processed;
                    continue;
                }
                active_staged_scene_ = std::move(candidate);
                break;
            }
        }

        if (!active_staged_scene_.has_value()) {
            break;
        }

        PreparedSceneItem& active = *active_staged_scene_;
        const int res_px = static_cast<int>(active.render_config.ClampedResolutionPx());
        if (!HasRealGpuViewport(res_px)) {
            std::unordered_map<std::string, PathRecord>::iterator rec_it;
            if (matches_pending_record(
                        active.res_path, active.project_epoch, active.request_epoch,
                        active.asset_generation, active.request_seq, &rec_it)) {
                rec_it->second.state = AssetThumbnailState::FallbackBadge;
                rec_it->second.error.clear();
                ++fallback_badge_results_;
            }
            ReleaseActiveStagedSceneGpuResources();
            ++processed;
            continue;
        }

        RenderServer* rs = RenderServer::GetInstance();
        if (!active.prewarm_complete) {
            const double remaining_budget_ms =
                    (budget_ms > 0.0) ? std::max(0.05, budget_ms - elapsed_ms()) : 0.0;
            const auto t_up0 = std::chrono::steady_clock::now();
            const std::size_t before_cursor = active.prewarm_cursor;
            const bool done = rs->PrewarmSceneSnapshot(
                    active.scene_snapshot,
                    &active.prewarm_cursor,
                    remaining_budget_ms,
                    options_.max_prewarm_items_per_tick);
            const double up_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - t_up0)
                                         .count();
            if (active.prewarm_cursor > before_cursor) {
                active.has_uploaded_gpu_resources = true;
            }
            ++gpu_prewarm_slices_;
            last_gpu_upload_ms_ = up_ms;
            max_gpu_upload_ms_ = std::max(max_gpu_upload_ms_, up_ms);
            total_gpu_upload_ms_ += up_ms;
            active.prewarm_complete = done;

            if (!done || (budget_ms > 0.0 && elapsed_ms() >= budget_ms)) {
                ++processed;
                break;
            }
        }

        // All meshes/textures are now GPU-resident; perform fast offscreen draw + readback.
        const auto t_r0 = std::chrono::steady_clock::now();
        rs->RenderSnapshotsToViewport(offscreen_viewport_, active.scene_snapshot, active.view_snapshot);
        std::vector<std::uint8_t> rgb = rs->ReadViewportRgbPixels(offscreen_viewport_, /*p_flip_y=*/true);
        const double r_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_r0)
                                    .count();
        last_offscreen_render_ms_ = r_ms;
        max_offscreen_render_ms_ = std::max(max_offscreen_render_ms_, r_ms);
        total_offscreen_render_ms_ += r_ms;

        // Immediately release transient GPU mesh/texture entries so VRAM never accumulates.
        active.has_uploaded_gpu_resources = true;
        const std::string res_path = active.res_path;
        const std::string cache_key = active.cache_key;
        const std::uint64_t item_proj_epoch = active.project_epoch;
        const std::uint64_t item_req_epoch = active.request_epoch;
        const std::uint64_t item_gen = active.asset_generation;
        const std::uint64_t item_seq = active.request_seq;
        ReleaseActiveStagedSceneGpuResources();

        std::unordered_map<std::string, PathRecord>::iterator rec_it;
        if (!matches_pending_record(
                    res_path, item_proj_epoch, item_req_epoch, item_gen, item_seq, &rec_it)) {
            ++cancelled_main_thread_jobs_;
            ++renders_done;
            ++processed;
            continue;
        }

        const std::size_t expected_bytes =
                static_cast<std::size_t>(res_px) * static_cast<std::size_t>(res_px) * 3u;
        if (rgb.size() == expected_bytes) {
            ThumbnailPixelBuffer rendered;
            rendered.width = res_px;
            rendered.height = res_px;
            rendered.channels = 3;
            rendered.pixels = std::move(rgb);

            ++gpu_renders_completed_;
            std::string upload_err;
            if (UploadPixelsToGpuCache(cache_key, rendered, &upload_err)) {
                rec_it->second.state = AssetThumbnailState::Ready;
                rec_it->second.active_cache_key = cache_key;
                rec_it->second.error.clear();
            } else {
                rec_it->second.state = AssetThumbnailState::FallbackBadge;
                rec_it->second.error = std::move(upload_err);
                ++fallback_badge_results_;
            }
            cache_worker_.EnqueueDiskStore(cache_key, std::move(rendered));
        } else {
            rec_it->second.state = AssetThumbnailState::FallbackBadge;
            rec_it->second.error = "Offscreen thumbnail readback returned unexpected byte size.";
            ++fallback_badge_results_;
        }
        ++renders_done;
        ++processed;
    }

    // Reconcile unified backpressure after Step 4 so any freed prepared-scene slot immediately
    // wakes ScenePrepWorker to prepare the next queued asset.
    SyncPrepWorkerBackpressure();

    // Step 5: Legacy synchronous main-thread render queue (used when PixelRendererOverride is set
    // or when options_.enable_async_scene_prep is explicitly disabled).
    while (!pending_renders_.empty() && renders_done < options_.max_gpu_renders_per_tick) {
        if (processed > 0 && budget_ms > 0.0 && elapsed_ms() >= budget_ms) {
            break;
        }
        PendingRenderItem r = std::move(pending_renders_.front());
        pending_renders_.pop_front();
        std::unordered_map<std::string, PathRecord>::iterator rec_it;
        if (!matches_pending_record(
                    r.res_path, r.project_epoch, r.request_epoch,
                    r.asset_generation, r.request_seq, &rec_it)) {
            ++cancelled_main_thread_jobs_;
            continue;
        }

        ThumbnailPixelBuffer rendered;
        bool use_fallback = false;
        std::string render_err;
        const bool rendered_ok = RenderAssetOffscreenGpu(r, &rendered, &use_fallback, &render_err);

        // Re-validate generation/sequence after render in case InvalidateAsset() was invoked re-entrantly.
        if (!matches_pending_record(
                    r.res_path, r.project_epoch, r.request_epoch,
                    r.asset_generation, r.request_seq, &rec_it)) {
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
    max_tick_duration_ms_ = std::max(max_tick_duration_ms_, last_tick_duration_ms_);
    return processed;
}

void AssetThumbnailService::SetPixelRendererOverrideForTesting(PixelRendererOverride override_fn) {
    pixel_renderer_override_ = std::move(override_fn);
    use_async_prep_for_misses_.store(
            !static_cast<bool>(pixel_renderer_override_) && options_.enable_async_scene_prep,
            std::memory_order_release);
}

void AssetThumbnailService::SetLookupStartHookForTesting(
        AssetThumbnailCacheWorker::LookupStartHook hook) {
    cache_worker_.SetLookupStartHookForTesting(std::move(hook));
}

void AssetThumbnailService::SetPrepStartHookForTesting(std::function<void(const std::string&)> hook) {
    if (prep_worker_) {
        prep_worker_->SetPrepStartHookForTesting(std::move(hook));
    }
}

bool AssetThumbnailService::WaitForWorkerIdleForTesting(std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return cache_worker_.IsIdle() && (!prep_worker_ || prep_worker_->IsIdleOrBackpressured());
        }
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        if (!cache_worker_.WaitForIdleForTesting(rem)) {
            return false;
        }
        if (prep_worker_) {
            const auto now2 = std::chrono::steady_clock::now();
            const auto rem2 = (now2 < deadline)
                                      ? std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now2)
                                      : std::chrono::milliseconds(0);
            if (!prep_worker_->WaitForIdle(rem2)) {
                return false;
            }
        }
        if (cache_worker_.IsIdle() && (!prep_worker_ || prep_worker_->IsIdleOrBackpressured())) {
            return true;
        }
    }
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
    st.max_tick_duration_ms = max_tick_duration_ms_;

    st.cpu_prep_completed = cpu_prep_completed_;
    st.cpu_prep_cancelled = prep_worker_ ? prep_worker_->CancelledCount() : 0u;
    st.stale_prep_results_discarded = stale_prep_results_discarded_;
    st.gpu_prewarm_slices = gpu_prewarm_slices_;
    st.transient_gpu_snapshots_released = transient_gpu_snapshots_released_;
    st.pending_prep_queue_size = prep_worker_ ? prep_worker_->PendingQueueSize() : 0u;
    st.pending_prepared_scenes_size = pending_prepared_scenes_.size();
    st.active_staged_gpu_snapshots = active_staged_scene_.has_value() ? 1u : 0u;
    st.current_in_flight_prepared_scenes =
            prep_worker_ ? prep_worker_->CurrentInFlightPreparedScenes() : MainThreadHeldPreparedSceneCount();
    st.peak_in_flight_prepared_scenes =
            prep_worker_ ? prep_worker_->PeakInFlightPreparedScenes() : MainThreadHeldPreparedSceneCount();

    st.last_cpu_prep_ms = last_cpu_prep_ms_;
    st.max_cpu_prep_ms = max_cpu_prep_ms_;
    st.total_cpu_prep_ms = total_cpu_prep_ms_;
    st.last_gpu_upload_ms = last_gpu_upload_ms_;
    st.max_gpu_upload_ms = max_gpu_upload_ms_;
    st.total_gpu_upload_ms = total_gpu_upload_ms_;
    st.last_offscreen_render_ms = last_offscreen_render_ms_;
    st.max_offscreen_render_ms = max_offscreen_render_ms_;
    st.total_offscreen_render_ms = total_offscreen_render_ms_;
    st.last_thumb_tex_upload_ms = last_thumb_tex_upload_ms_;
    st.max_thumb_tex_upload_ms = max_thumb_tex_upload_ms_;

    st.worker_stats = cache_worker_.GetStats();
    return st;
}

} // namespace gobot
