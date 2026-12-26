/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gobot/scene/asset_index.hpp"
#include "gobot_export.h"

namespace gobot {

// Explicit render configuration included in every thumbnail cache key so upgrading renderer
// version, resolution, framing, lighting/background, or material mode automatically misses
// stale cached images without manual cache wipes.
struct GOBOT_EXPORT ThumbnailRenderConfig {
    std::uint32_t renderer_version{1};
    std::uint32_t resolution_px{192};
    std::string camera_framing_policy{"iso_3_4_aabb_v1"};
    std::string lighting_background_preset{"studio_3pt_neutral_v1"};
    std::string material_render_mode{"pbr_lit_v1"};

    [[nodiscard]] std::uint32_t ClampedResolutionPx() const noexcept;
    [[nodiscard]] std::string CanonicalDigestInput() const;

    bool operator==(const ThumbnailRenderConfig& other) const = default;
    bool operator!=(const ThumbnailRenderConfig& other) const = default;
};

struct GOBOT_EXPORT ThumbnailPixelBuffer {
    int width{0};
    int height{0};
    int channels{3};  // 3 = RGB8, 4 = RGBA8
    std::vector<std::uint8_t> pixels;

    [[nodiscard]] bool IsValid() const noexcept {
        return width > 0 && height > 0 && (channels == 3 || channels == 4) &&
               pixels.size() == static_cast<std::size_t>(width) *
                                        static_cast<std::size_t>(height) *
                                        static_cast<std::size_t>(channels);
    }

    [[nodiscard]] std::size_t ByteSize() const noexcept { return pixels.size(); }
};

struct GOBOT_EXPORT ThumbnailDiskCacheOptions {
    // Empty => resolve user cache directory (GOBOT_THUMBNAIL_CACHE_DIR, else ~/.gobot/cache/thumbnails/v1
    // or %LOCALAPPDATA%/gobot/cache/thumbnails/v1). Never writes into source project directories.
    std::string cache_root_dir;
    std::size_t max_disk_bytes{256u * 1024u * 1024u};
    std::size_t max_disk_entries{4096u};

    // Target watermark ratio when batch-evicting after crossing budget limits (clamped to (0.1, 1.0]).
    double eviction_target_ratio{0.9};

    // Periodic disk-index reconciliation cadence to absorb external deletions / multi-process writes.
    std::size_t reconcile_write_interval{2048u};
    std::uint64_t reconcile_interval_ms{30000u};
};

struct GOBOT_EXPORT ThumbnailDiskCacheStats {
    std::size_t indexed_entries{0};
    std::uint64_t indexed_bytes{0};
    std::uint64_t full_scans{0};
    std::uint64_t evictions{0};
    std::uint64_t writes{0};
    std::uint64_t hits{0};
    std::uint64_t misses{0};
};

enum class ThumbnailPriority : std::uint8_t {
    Visible = 0,   // Currently visible in viewport (scheduled first)
    Prefetch = 1,  // Background prefetch
};

struct GOBOT_EXPORT ThumbnailLookupRequest {
    std::string project_root;
    std::string res_path;
    AssetFileKind file_kind{AssetFileKind::Unknown};
    ThumbnailRenderConfig render_config;
    ThumbnailPriority priority{ThumbnailPriority::Visible};
    std::uint64_t project_epoch{0};
    std::uint64_t request_epoch{1};
    std::uint64_t asset_generation{0};
    std::uint64_t request_seq{0};
};

enum class ThumbnailCacheEventKind : std::uint8_t {
    DiskCacheHit = 0,
    DiskCacheMiss = 1,
    Failed = 2,
    DiskStoreCompleted = 3,
};

struct GOBOT_EXPORT ThumbnailCacheEvent {
    ThumbnailCacheEventKind kind{ThumbnailCacheEventKind::Failed};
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
    std::size_t dependency_count{0};
    ThumbnailPixelBuffer pixels;  // Populated on DiskCacheHit
    bool ok{false};
    std::string error;
};

struct GOBOT_EXPORT ThumbnailCacheWorkerStats {
    std::uint64_t cache_hits{0};
    std::uint64_t cache_misses{0};
    std::uint64_t disk_stores{0};
    std::uint64_t cancelled_requests{0};
    std::uint64_t failed_requests{0};
    std::size_t queued_lookups{0};
    std::size_t queued_stores{0};
};

GOBOT_EXPORT bool EncodeThumbnailPng(
        const ThumbnailPixelBuffer& buffer,
        std::vector<std::uint8_t>* out_png_bytes,
        std::string* out_error = nullptr);

GOBOT_EXPORT bool DecodeThumbnailPng(
        std::span<const std::uint8_t> png_bytes,
        ThumbnailPixelBuffer* out_buffer,
        std::string* out_error = nullptr);

// Resolves default user-level regenerable thumbnail cache root (never inside source projects).
GOBOT_EXPORT std::string ResolveDefaultThumbnailCacheDir();

// Computes content-addressed cache keys combining ThumbnailRenderConfig and transitive asset
// dependency SHA-256 digests with per-(path, mtime, size) memoization. Pure CPU / thread-safe.
class GOBOT_EXPORT AssetThumbnailKeyEngine {
public:
    bool ComputeCacheKey(
            const std::string& project_root,
            const std::string& res_path,
            AssetFileKind file_kind,
            const ThumbnailRenderConfig& render_config,
            std::string* out_cache_key,
            std::size_t* out_dependency_count = nullptr,
            std::string* out_error = nullptr);

    void ClearMemoizationCache();

private:
    struct FileHashMemo {
        std::uint64_t size_bytes{0};
        std::int64_t mtime_ns{0};
        std::string sha256_hex;
    };

    bool HashFileMemoized(const std::string& abs_path, std::string* out_sha256, std::string* out_error);

    std::mutex memo_mutex_;
    std::unordered_map<std::string, FileHashMemo> file_hash_memo_;
};

// Regenerable content-addressed PNG disk cache with atomic writes (tmp + rename), strict cache-file
// ownership (<root>/<2-hex>/<64-hex>.png, no symlinks), incremental LRU index, watermark batch eviction,
// and periodic reconciliation. Operates strictly inside cache_root_dir and never writes to source assets.
class GOBOT_EXPORT AssetThumbnailDiskCache {
public:
    explicit AssetThumbnailDiskCache(ThumbnailDiskCacheOptions options = {});

    [[nodiscard]] const std::string& GetCacheRootDir() const noexcept { return cache_root_dir_; }
    [[nodiscard]] const ThumbnailDiskCacheOptions& GetOptions() const noexcept { return options_; }

    // Canonical 64-character lowercase hexadecimal SHA-256 cache key check.
    [[nodiscard]] static bool IsValidCacheKey(std::string_view cache_key) noexcept;

    // Single source-of-truth ownership check shared by ClearAll(), automatic LRU, and EnforceBudget():
    // verifies exact <cache_root>/<2-hex>/<64-hex>.png layout, shard prefix match, non-symlink shard dir,
    // and non-symlink regular file.
    [[nodiscard]] bool IsOwnedCacheEntryPath(
            const std::filesystem::path& file_path,
            std::string* out_cache_key = nullptr) const;

    [[nodiscard]] std::string GetEntryFilePath(std::string_view cache_key) const;

    bool TryLoad(std::string_view cache_key,
                 ThumbnailPixelBuffer* out_buffer,
                 std::string* out_error = nullptr);

    bool StoreAtomic(std::string_view cache_key,
                     const ThumbnailPixelBuffer& buffer,
                     std::string* out_error = nullptr);

    std::size_t EnforceBudget();

    void ReconcileIndex();

    void ClearAll();

    [[nodiscard]] ThumbnailDiskCacheStats GetStats() const;

private:
    struct DiskIndexEntry {
        std::string cache_key;
        std::filesystem::path file_path;
        std::uint64_t size_bytes{0};
        std::int64_t mtime_ns{0};
    };

    bool IsOwnedCacheEntryPathLocked(
            const std::filesystem::path& file_path,
            std::string* out_cache_key = nullptr) const;
    std::vector<DiskIndexEntry> EnumerateOwnedDiskEntriesLocked() const;
    void RebuildIndexFromDiskLocked();
    void EnsureIndexInitializedLocked();
    void MaybePeriodicReconcileLocked();
    void UpsertIndexEntryLocked(
            const std::string& cache_key,
            const std::filesystem::path& file_path,
            std::uint64_t size_bytes,
            std::int64_t mtime_ns);
    void EraseIndexEntryLocked(const std::string& cache_key);
    std::size_t EvictToLimitsLocked(
            std::size_t target_bytes,
            std::size_t target_entries,
            const std::string& protected_key);

    ThumbnailDiskCacheOptions options_;
    std::string cache_root_dir_;
    std::filesystem::path cache_root_path_;
    mutable std::mutex io_mutex_;

    // Most recently used at front, least recently used at back.
    std::list<DiskIndexEntry> lru_list_;
    std::unordered_map<std::string, std::list<DiskIndexEntry>::iterator> lru_map_;
    std::uint64_t indexed_bytes_{0};
    bool index_initialized_{false};
    std::uint64_t writes_since_reconcile_{0};
    std::chrono::steady_clock::time_point last_reconcile_time_{};
    ThumbnailDiskCacheStats stats_;
};

// Background pure-CPU worker that schedules thumbnail cache-key computation, disk PNG lookups,
// atomic PNG persistence, priority ordering (Visible before Prefetch), stale-epoch cancellation,
// and per-asset generation invalidation.
class GOBOT_EXPORT AssetThumbnailCacheWorker {
public:
    using LookupStartHook = std::function<void(const ThumbnailLookupRequest&)>;
    // Optional callback invoked on the cache worker thread when a lookup misses disk cache.
    // Returning true signals the miss was handed off (e.g., directly to an async scene prep worker)
    // and suppresses queueing a redundant DiskCacheMiss event back to the main thread.
    using DiskCacheMissHandler = std::function<bool(const ThumbnailCacheEvent&)>;

    explicit AssetThumbnailCacheWorker(ThumbnailDiskCacheOptions cache_options = {});
    ~AssetThumbnailCacheWorker();

    AssetThumbnailCacheWorker(const AssetThumbnailCacheWorker&) = delete;
    AssetThumbnailCacheWorker& operator=(const AssetThumbnailCacheWorker&) = delete;

    [[nodiscard]] const std::string& GetCacheRootDir() const noexcept {
        return disk_cache_.GetCacheRootDir();
    }

    void RequestLookup(ThumbnailLookupRequest request);
    void CancelRequest(const std::string& res_path);
    void InvalidateAsset(const std::string& res_path, std::uint64_t min_valid_generation);
    void CancelStaleRequests(std::uint64_t min_valid_epoch);
    void CancelStaleProjectEpoch(std::uint64_t min_valid_project_epoch);
    void EnqueueDiskStore(std::string cache_key, ThumbnailPixelBuffer pixels);
    void SetDiskCacheMissHandler(DiskCacheMissHandler handler);
    void Stop();

    std::vector<ThumbnailCacheEvent> PollCompletedEvents(std::size_t max_events = 64);
    [[nodiscard]] ThumbnailCacheWorkerStats GetStats() const;
    [[nodiscard]] ThumbnailDiskCacheStats GetDiskCacheStats() const;
    [[nodiscard]] bool IsIdle() const;
    void SetLookupStartHookForTesting(LookupStartHook hook);
    bool WaitForIdleForTesting(std::chrono::milliseconds timeout = std::chrono::milliseconds(15000));

private:
    struct PendingStoreJob {
        std::string cache_key;
        ThumbnailPixelBuffer pixels;
    };

    [[nodiscard]] bool IsAssetGenerationStaleLocked(
            const std::string& res_path, std::uint64_t generation) const;
    [[nodiscard]] bool IsRequestStaleLocked(
            const std::string& res_path,
            std::uint64_t project_epoch,
            std::uint64_t request_epoch,
            std::uint64_t asset_generation) const;
    void WorkerLoop();

    AssetThumbnailKeyEngine key_engine_;
    AssetThumbnailDiskCache disk_cache_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    bool stop_{false};
    bool worker_busy_{false};
    std::uint64_t min_valid_epoch_{0};
    std::uint64_t min_valid_project_epoch_{0};
    std::unordered_map<std::string, std::uint64_t> min_asset_generations_;
    LookupStartHook lookup_start_hook_;
    DiskCacheMissHandler disk_cache_miss_handler_;
    std::deque<ThumbnailLookupRequest> lookup_queue_;
    std::deque<PendingStoreJob> store_queue_;
    std::deque<ThumbnailCacheEvent> completed_events_;
    ThumbnailCacheWorkerStats stats_;
    std::thread worker_;
};

} // namespace gobot
