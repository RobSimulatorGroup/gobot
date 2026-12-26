/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gobot/core/rid.hpp"
#include "gobot/rendering/scene_render_items.hpp"
#include "gobot/scene/asset_thumbnail_cache.hpp"
#include "gobot_export.h"

namespace gobot {

struct GOBOT_EXPORT AssetThumbnailServiceOptions {
    ThumbnailRenderConfig render_config;
    ThumbnailDiskCacheOptions disk_cache_options;

    // UI main-thread time budget per TickMainThread() call (default <= 2 ms, configurable).
    double main_thread_frame_budget_ms{2.0};
    std::size_t max_gpu_renders_per_tick{1};
    std::size_t max_gpu_uploads_per_tick{8};

    // Bounded GPU texture cache (default 256 MiB, configurable) with LRU TextureFree eviction.
    std::size_t max_gpu_cache_bytes{256u * 1024u * 1024u};
    std::size_t max_gpu_cache_entries{2048u};

    // Async background CPU scene/mesh/material preparation and incremental GPU pre-upload.
    bool enable_async_scene_prep{true};
    std::size_t max_in_flight_prep_results{4u};
    // 0 = driven by main_thread_frame_budget_ms; > 0 = explicit upper cap of mesh items per prewarm slice.
    std::size_t max_prewarm_items_per_tick{0u};
};

enum class AssetThumbnailState : std::uint8_t {
    NotRequested = 0,
    Pending = 1,
    Ready = 2,
    FallbackBadge = 3,
    Failed = 4,
};

struct GOBOT_EXPORT AssetThumbnailView {
    AssetThumbnailState state{AssetThumbnailState::NotRequested};
    RID texture_rid;
    void* native_handle{nullptr};  // Safe to cast to ImTextureID when HasGpuTexture() is true
    int width{0};
    int height{0};
    std::string cache_key;
    std::string error;

    [[nodiscard]] bool HasGpuTexture() const noexcept {
        return state == AssetThumbnailState::Ready && texture_rid.IsValid() && native_handle != nullptr;
    }
};

struct GOBOT_EXPORT AssetThumbnailServiceStats {
    std::size_t gpu_cache_entry_count{0};
    std::size_t gpu_cache_bytes{0};
    std::uint64_t gpu_cache_evictions{0};
    std::uint64_t gpu_renders_completed{0};
    std::uint64_t gpu_uploads_completed{0};
    std::uint64_t fallback_badge_results{0};
    std::uint64_t cancelled_main_thread_jobs{0};
    std::size_t pending_render_queue_size{0};
    std::size_t pending_upload_queue_size{0};
    double last_tick_duration_ms{0.0};
    double max_tick_duration_ms{0.0};

    // S2.4.6f phase-split performance & async lifecycle counters.
    std::uint64_t cpu_prep_completed{0};
    std::uint64_t cpu_prep_cancelled{0};
    std::uint64_t stale_prep_results_discarded{0};
    std::uint64_t gpu_prewarm_slices{0};
    std::uint64_t transient_gpu_snapshots_released{0};
    std::size_t pending_prep_queue_size{0};
    std::size_t pending_prepared_scenes_size{0};
    std::size_t active_staged_gpu_snapshots{0};
    std::size_t current_in_flight_prepared_scenes{0};
    std::size_t peak_in_flight_prepared_scenes{0};

    double last_cpu_prep_ms{0.0};
    double max_cpu_prep_ms{0.0};
    double total_cpu_prep_ms{0.0};

    double last_gpu_upload_ms{0.0};
    double max_gpu_upload_ms{0.0};
    double total_gpu_upload_ms{0.0};

    double last_offscreen_render_ms{0.0};
    double max_offscreen_render_ms{0.0};
    double total_offscreen_render_ms{0.0};

    double last_thumb_tex_upload_ms{0.0};
    double max_thumb_tex_upload_ms{0.0};

    ThumbnailCacheWorkerStats worker_stats;
};

// Main-thread coordinator pairing the pure-CPU AssetThumbnailCacheWorker with a single reusable
// offscreen studio viewport, frame-budgeted GPU uploads/renders, and byte-bounded GPU LRU eviction.
// All public methods MUST be called on the RenderServer / Editor main thread.
class GOBOT_EXPORT AssetThumbnailService {
public:
    using PixelRendererOverride = std::function<bool(
            const std::string& project_root,
            const std::string& res_path,
            AssetFileKind file_kind,
            const ThumbnailRenderConfig& config,
            ThumbnailPixelBuffer* out_pixels,
            std::string* out_error)>;

    explicit AssetThumbnailService(AssetThumbnailServiceOptions options = {});
    ~AssetThumbnailService();

    AssetThumbnailService(const AssetThumbnailService&) = delete;
    AssetThumbnailService& operator=(const AssetThumbnailService&) = delete;

    void SetProjectRoot(std::string project_root);
    [[nodiscard]] const std::string& GetProjectRoot() const noexcept { return project_root_; }

    void SetRenderConfig(ThumbnailRenderConfig config);
    [[nodiscard]] const ThumbnailRenderConfig& GetRenderConfig() const noexcept {
        return options_.render_config;
    }

    void SetGpuCacheBudgetBytes(std::size_t max_bytes);
    void SetMainThreadFrameBudgetMs(double budget_ms);
    [[nodiscard]] const AssetThumbnailServiceOptions& GetOptions() const noexcept { return options_; }
    [[nodiscard]] const std::string& GetCacheRootDir() const noexcept {
        return cache_worker_.GetCacheRootDir();
    }

    // Advances the active scheduling epoch monotonically (typically per viewport scroll/filter frame) so
    // scrolled-away requests can be cancelled via CancelOffscreenRequests() without ever rewinding below
    // previously cancelled epochs.
    void SetActiveEpoch(std::uint64_t epoch) noexcept {
        if (epoch > active_epoch_) {
            active_epoch_ = epoch;
        }
    }
    [[nodiscard]] std::uint64_t GetActiveEpoch() const noexcept { return active_epoch_; }

    // On-demand request for a visible or prefetched asset. Returns current view immediately without
    // blocking; call TickMainThread() each frame to drain cache hits and render misses within budget.
    AssetThumbnailView RequestOrGet(
            const std::string& res_path,
            AssetFileKind file_kind,
            ThumbnailPriority priority = ThumbnailPriority::Visible);

    // Forces re-hashing and cache check on next RequestOrGet (e.g., after saving/editing an asset).
    void InvalidateAsset(const std::string& res_path);

    // Cancels stale background lookups and pending main-thread upload/render work older than min_epoch.
    void CancelOffscreenRequests(std::uint64_t min_valid_epoch);

    // Executes bounded GPU texture uploads and offscreen studio renders on the main thread.
    // Returns number of main-thread upload/render items processed during this tick.
    std::size_t TickMainThread(double override_budget_ms = -1.0);

    // Test-only override to exercise scheduling, frame budget, disk persistence, and GPU LRU
    // deterministically without requiring a real OpenGL context.
    void SetPixelRendererOverrideForTesting(PixelRendererOverride override_fn);
    void SetLookupStartHookForTesting(AssetThumbnailCacheWorker::LookupStartHook hook);
    void SetPrepStartHookForTesting(std::function<void(const std::string&)> hook);

    bool WaitForWorkerIdleForTesting(std::chrono::milliseconds timeout = std::chrono::milliseconds(15000));
    [[nodiscard]] AssetThumbnailServiceStats GetStats() const;
    [[nodiscard]] ThumbnailDiskCacheStats GetDiskCacheStats() const;

    // Releases GPU viewport, staged prewarm meshes/textures, and cached GPU textures explicitly.
    void ReleaseGpuResources();

    // Stops and joins all background workers cleanly before releasing GPU resources.
    // Invoked automatically in destructor; safe to call explicitly prior to engine shutdown.
    void Shutdown();

private:
    class ScenePrepWorker;

    struct GpuCacheEntry {
        std::string cache_key;
        RID texture_rid;
        void* native_handle{nullptr};
        int width{0};
        int height{0};
        std::size_t byte_size{0};
    };

    struct PathRecord {
        AssetThumbnailState state{AssetThumbnailState::NotRequested};
        std::string active_cache_key;
        std::uint64_t project_epoch{0};
        std::uint64_t last_requested_epoch{0};
        std::uint64_t asset_generation{0};
        std::uint64_t active_request_seq{0};
        ThumbnailPriority last_priority{ThumbnailPriority::Prefetch};
        std::string error;
    };

    struct PendingUploadItem {
        std::string res_path;
        std::string cache_key;
        ThumbnailPriority priority{ThumbnailPriority::Visible};
        std::uint64_t project_epoch{0};
        std::uint64_t request_epoch{0};
        std::uint64_t asset_generation{0};
        std::uint64_t request_seq{0};
        bool store_to_disk{false};
        ThumbnailPixelBuffer pixels;
    };

    struct PendingRenderItem {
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

    struct PreparedSceneItem {
        std::string res_path;
        std::string cache_key;
        ThumbnailRenderConfig render_config;
        ThumbnailPriority priority{ThumbnailPriority::Visible};
        std::uint64_t project_epoch{0};
        std::uint64_t request_epoch{0};
        std::uint64_t asset_generation{0};
        std::uint64_t request_seq{0};
        RenderSceneSnapshot scene_snapshot;
        RenderViewSnapshot view_snapshot;
        std::size_t prewarm_cursor{0};
        bool prewarm_complete{false};
        bool has_uploaded_gpu_resources{false};
    };

    bool EnsureOffscreenViewport(int resolution_px);
    bool HasRealGpuViewport(int resolution_px);
    bool RenderAssetOffscreenGpu(
            const PendingRenderItem& item,
            ThumbnailPixelBuffer* out_pixels,
            bool* out_use_fallback_badge,
            std::string* out_error);
    bool UploadPixelsToGpuCache(
            const std::string& cache_key,
            const ThumbnailPixelBuffer& pixels,
            std::string* out_error);
    void EvictGpuCacheToBudget();
    void TouchGpuLru(const std::string& cache_key);
    void ReleaseActiveStagedSceneGpuResources();
    void SyncPrepWorkerBackpressure();
    [[nodiscard]] std::size_t MainThreadHeldPreparedSceneCount() const noexcept {
        return pending_prepared_scenes_.size() + (active_staged_scene_.has_value() ? 1u : 0u);
    }

    AssetThumbnailServiceOptions options_;
    std::unique_ptr<ScenePrepWorker> prep_worker_;
    AssetThumbnailCacheWorker cache_worker_;
    std::string project_root_;
    std::uint64_t project_epoch_{1};
    std::uint64_t active_epoch_{1};

    std::atomic<bool> has_real_gpu_viewport_cached_{false};
    std::atomic<bool> use_async_prep_for_misses_{true};
    mutable std::mutex resident_gpu_keys_mutex_;
    std::unordered_set<std::string> resident_gpu_keys_;

    // Single reusable offscreen viewport RID owned on main thread.
    RID offscreen_viewport_;
    int offscreen_viewport_size_{0};

    // GPU texture LRU cache keyed by content-addressed cache_key.
    // Front = most recently used, back = least recently used.
    std::list<GpuCacheEntry> gpu_lru_list_;
    std::unordered_map<std::string, std::list<GpuCacheEntry>::iterator> gpu_lru_map_;
    std::size_t gpu_cache_bytes_{0};

    std::unordered_map<std::string, PathRecord> path_records_;
    std::unordered_map<std::string, std::uint64_t> asset_generations_;
    std::uint64_t next_request_seq_{0};
    std::deque<PendingUploadItem> pending_uploads_;
    std::deque<PendingRenderItem> pending_renders_;
    std::deque<PreparedSceneItem> pending_prepared_scenes_;
    std::optional<PreparedSceneItem> active_staged_scene_;

    std::uint64_t gpu_cache_evictions_{0};
    std::uint64_t gpu_renders_completed_{0};
    std::uint64_t gpu_uploads_completed_{0};
    std::uint64_t fallback_badge_results_{0};
    std::uint64_t cancelled_main_thread_jobs_{0};
    std::uint64_t cpu_prep_completed_{0};
    std::uint64_t stale_prep_results_discarded_{0};
    std::uint64_t gpu_prewarm_slices_{0};
    std::uint64_t transient_gpu_snapshots_released_{0};

    double last_tick_duration_ms_{0.0};
    double max_tick_duration_ms_{0.0};
    double last_cpu_prep_ms_{0.0};
    double max_cpu_prep_ms_{0.0};
    double total_cpu_prep_ms_{0.0};
    double last_gpu_upload_ms_{0.0};
    double max_gpu_upload_ms_{0.0};
    double total_gpu_upload_ms_{0.0};
    double last_offscreen_render_ms_{0.0};
    double max_offscreen_render_ms_{0.0};
    double total_offscreen_render_ms_{0.0};
    double last_thumb_tex_upload_ms_{0.0};
    double max_thumb_tex_upload_ms_{0.0};

    PixelRendererOverride pixel_renderer_override_;
};

} // namespace gobot
