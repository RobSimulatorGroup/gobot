/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <glad/glad.h>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_format_mesh.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/rendering/asset_thumbnail_service.hpp"
#include "gobot/rendering/headless_render_context.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"

namespace {

using namespace gobot;

struct TempThumbProject {
    std::filesystem::path project_root;
    std::filesystem::path cache_root;

    explicit TempThumbProject(const std::string& name) {
        const auto base = std::filesystem::temp_directory_path() / name;
        std::error_code ec;
        std::filesystem::remove_all(base, ec);
        project_root = base / "project";
        cache_root = base / "cache";
        std::filesystem::create_directories(project_root, ec);
        std::filesystem::create_directories(cache_root, ec);
        EXPECT_FALSE(ec);
    }

    ~TempThumbProject() {
        std::error_code ec;
        std::filesystem::remove_all(project_root.parent_path(), ec);
    }

    std::filesystem::path WriteFile(const std::string& rel, const std::string& content) const {
        const std::filesystem::path full = project_root / rel;
        std::filesystem::create_directories(full.parent_path());
        std::ofstream ofs(full, std::ios::binary | std::ios::trunc);
        EXPECT_TRUE(ofs.is_open()) << "Failed to write " << full;
        ofs << content;
        ofs.flush();
        return full;
    }

    std::set<std::string> ListFiles(const std::filesystem::path& dir) const {
        std::set<std::string> out;
        std::error_code ec;
        if (!std::filesystem::exists(dir, ec)) return out;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(dir, ec)) {
            if (entry.is_regular_file(ec)) {
                out.insert(entry.path().lexically_relative(dir).generic_string());
            }
        }
        return out;
    }
};

std::string MakeSimpleSceneJson(const std::string& name) {
    return std::string(R"JSON({
  "__META_TYPE__": "SCENE",
  "__VERSION__": 1,
  "__EXT_RESOURCES__": [],
  "__NODES__": [
    {"name": ")JSON") + name + R"JSON(", "type": "Node3D", "parent": -1, "properties": {}}
  ]
})JSON";
}

TEST(TestAssetThumbnailService, GracefulNoGpuFallbackNeverPollutesDiskCacheOrSourceProject) {
    TempThumbProject dirs("gobot_s246b2_no_gpu_fallback");
    dirs.WriteFile("scenes/a.jscn", MakeSimpleSceneJson("SceneA"));
    dirs.WriteFile("scripts/run.py", "print('ok')\n");
    const auto project_before = dirs.ListFiles(dirs.project_root);

    RenderServer render_server;  // Uses TestRasterizer stub in unit tests
    AssetThumbnailServiceOptions opts;
    opts.disk_cache_options.cache_root_dir = dirs.cache_root.string();
    opts.render_config.resolution_px = 64;

    AssetThumbnailService service(opts);
    service.SetProjectRoot(dirs.project_root.string());

    // Non-renderable script immediately returns FallbackBadge
    const auto py_view = service.RequestOrGet("res://scripts/run.py", AssetFileKind::PythonScript);
    EXPECT_EQ(py_view.state, AssetThumbnailState::FallbackBadge);

    // Scene on stub rasterizer falls back cleanly without writing bogus zero PNGs to cache
    const auto sc_pending = service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    EXPECT_EQ(sc_pending.state, AssetThumbnailState::Pending);
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    service.TickMainThread();

    const auto sc_after = service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    EXPECT_EQ(sc_after.state, AssetThumbnailState::FallbackBadge);
    EXPECT_TRUE(dirs.ListFiles(dirs.cache_root).empty());
    EXPECT_EQ(dirs.ListFiles(dirs.project_root), project_before);
}

TEST(TestAssetThumbnailService, EnforcesFrameBudgetGpuLruByteCapAndDiskHitReload) {
    TempThumbProject dirs("gobot_s246b2_gpu_lru_and_budget");
    dirs.WriteFile("scenes/a.jscn", MakeSimpleSceneJson("A"));
    dirs.WriteFile("scenes/b.jscn", MakeSimpleSceneJson("B"));
    dirs.WriteFile("scenes/c.jscn", MakeSimpleSceneJson("C"));
    dirs.WriteFile("scenes/d.jscn", MakeSimpleSceneJson("D"));

    RenderServer render_server;
    constexpr std::size_t kRes = 64u;
    constexpr std::size_t kThumbBytes = kRes * kRes * 3u;

    AssetThumbnailServiceOptions opts;
    opts.disk_cache_options.cache_root_dir = dirs.cache_root.string();
    opts.render_config.resolution_px = static_cast<std::uint32_t>(kRes);
    opts.main_thread_frame_budget_ms = 2.0;
    opts.max_gpu_renders_per_tick = 1u;
    opts.max_gpu_cache_bytes = 2u * kThumbBytes;  // Fits at most 2 textures in GPU VRAM!

    AssetThumbnailService service(opts);
    service.SetProjectRoot(dirs.project_root.string());
    service.SetPixelRendererOverrideForTesting(
            [](const std::string&,
               const std::string& res_path,
               AssetFileKind,
               const ThumbnailRenderConfig& cfg,
               ThumbnailPixelBuffer* out_pixels,
               std::string*) -> bool {
                const int px = static_cast<int>(cfg.ClampedResolutionPx());
                out_pixels->width = px;
                out_pixels->height = px;
                out_pixels->channels = 3;
                out_pixels->pixels.assign(
                        static_cast<std::size_t>(px) * static_cast<std::size_t>(px) * 3u,
                        static_cast<std::uint8_t>(res_path.back()));
                return true;
            });

    // Request 4 assets on demand
    for (const char* p : {"res://scenes/a.jscn", "res://scenes/b.jscn",
                          "res://scenes/c.jscn", "res://scenes/d.jscn"}) {
        EXPECT_EQ(service.RequestOrGet(p, AssetFileKind::SceneJscn).state, AssetThumbnailState::Pending);
    }
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());

    // Bounded main-thread scheduling: each TickMainThread renders at most 1 asset!
    EXPECT_EQ(service.TickMainThread(), 1u);
    EXPECT_EQ(service.GetStats().gpu_renders_completed, 1u);
    EXPECT_EQ(service.TickMainThread(), 1u);
    EXPECT_EQ(service.GetStats().gpu_renders_completed, 2u);
    EXPECT_EQ(service.TickMainThread(), 1u);
    EXPECT_EQ(service.GetStats().gpu_renders_completed, 3u);
    EXPECT_EQ(service.TickMainThread(), 1u);
    EXPECT_EQ(service.GetStats().gpu_renders_completed, 4u);

    // Wait for background PNG disk stores to finish
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    service.TickMainThread();

    const auto st = service.GetStats();
    EXPECT_LE(st.gpu_cache_bytes, 2u * kThumbBytes);
    EXPECT_LE(st.gpu_cache_entry_count, 2u);
    EXPECT_GE(st.gpu_cache_evictions, 2u);
    EXPECT_EQ(st.worker_stats.disk_stores, 4u);

    // Re-requesting evicted "a.jscn" MUST reload from disk cache without re-rendering!
    const auto a_again = service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    EXPECT_EQ(a_again.state, AssetThumbnailState::Pending);
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    EXPECT_GE(service.TickMainThread(), 1u);
    const auto st2 = service.GetStats();
    EXPECT_EQ(st2.gpu_renders_completed, 4u);  // Zero extra GPU renders!
    EXPECT_EQ(st2.worker_stats.cache_hits, 1u);
    EXPECT_EQ(service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn).state,
              AssetThumbnailState::Ready);

    // Shrinking GPU budget dynamically immediately evicts LRU entries.
    service.SetGpuCacheBudgetBytes(kThumbBytes);
    EXPECT_EQ(service.GetStats().gpu_cache_entry_count, 1u);
    EXPECT_LE(service.GetStats().gpu_cache_bytes, kThumbBytes);
}

TEST(TestAssetThumbnailService, EnforcesSingleTickCountAndTimeBudgetLimitsIndependently) {
    TempThumbProject dirs("gobot_s246b2_single_tick_limits");
    const std::array<std::string, 5> paths = {
            "res://scenes/a.jscn",
            "res://scenes/b.jscn",
            "res://scenes/c.jscn",
            "res://scenes/d.jscn",
            "res://scenes/e.jscn",
    };
    dirs.WriteFile("scenes/a.jscn", MakeSimpleSceneJson("A"));
    dirs.WriteFile("scenes/b.jscn", MakeSimpleSceneJson("B"));
    dirs.WriteFile("scenes/c.jscn", MakeSimpleSceneJson("C"));
    dirs.WriteFile("scenes/d.jscn", MakeSimpleSceneJson("D"));
    dirs.WriteFile("scenes/e.jscn", MakeSimpleSceneJson("E"));

    RenderServer render_server;

    // Part 1: Deterministic per-tick task count cap (time budget disabled -> zero wall-clock dependency).
    {
        AssetThumbnailServiceOptions opts;
        opts.disk_cache_options.cache_root_dir = (dirs.cache_root / "count_cap").string();
        opts.render_config.resolution_px = 32;
        opts.main_thread_frame_budget_ms = 0.0;
        opts.max_gpu_renders_per_tick = 2u;

        AssetThumbnailService service(opts);
        service.SetProjectRoot(dirs.project_root.string());
        service.SetPixelRendererOverrideForTesting(
                [](const std::string&, const std::string&, AssetFileKind,
                   const ThumbnailRenderConfig& cfg, ThumbnailPixelBuffer* out, std::string*) {
                    const int px = static_cast<int>(cfg.ClampedResolutionPx());
                    out->width = px;
                    out->height = px;
                    out->channels = 3;
                    out->pixels.assign(static_cast<std::size_t>(px) * static_cast<std::size_t>(px) * 3u, 64u);
                    return true;
                });

        for (const std::string& p : paths) {
            EXPECT_EQ(service.RequestOrGet(p, AssetFileKind::SceneJscn).state,
                      AssetThumbnailState::Pending);
        }
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());

        EXPECT_EQ(service.TickMainThread(), 2u);
        EXPECT_EQ(service.GetStats().gpu_renders_completed, 2u);
        EXPECT_EQ(service.GetStats().pending_render_queue_size, 3u);

        EXPECT_EQ(service.TickMainThread(), 2u);
        EXPECT_EQ(service.GetStats().gpu_renders_completed, 4u);
        EXPECT_EQ(service.GetStats().pending_render_queue_size, 1u);

        EXPECT_EQ(service.TickMainThread(), 1u);
        EXPECT_EQ(service.GetStats().gpu_renders_completed, 5u);
        EXPECT_EQ(service.GetStats().pending_render_queue_size, 0u);

        for (const std::string& p : paths) {
            EXPECT_EQ(service.RequestOrGet(p, AssetFileKind::SceneJscn).state,
                      AssetThumbnailState::Ready);
        }
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    }

    // Part 2: Wall-clock frame budget cutoff + forward-progress guarantee when a single render
    // exceeds main_thread_frame_budget_ms while max_gpu_renders_per_tick > 1.
    {
        AssetThumbnailServiceOptions opts;
        opts.disk_cache_options.cache_root_dir = (dirs.cache_root / "time_budget").string();
        opts.render_config.resolution_px = 32;
        opts.main_thread_frame_budget_ms = 0.5;
        opts.max_gpu_renders_per_tick = 4u;

        AssetThumbnailService service(opts);
        service.SetProjectRoot(dirs.project_root.string());
        service.SetPixelRendererOverrideForTesting(
                [](const std::string&, const std::string&, AssetFileKind,
                   const ThumbnailRenderConfig& cfg, ThumbnailPixelBuffer* out, std::string*) {
                    const auto start = std::chrono::steady_clock::now();
                    while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(2)) {
                        // Controlled deterministic work exceeding the 0.5 ms tick budget.
                    }
                    const int px = static_cast<int>(cfg.ClampedResolutionPx());
                    out->width = px;
                    out->height = px;
                    out->channels = 3;
                    out->pixels.assign(static_cast<std::size_t>(px) * static_cast<std::size_t>(px) * 3u, 96u);
                    return true;
                });

        for (std::size_t i = 0; i < 3u; ++i) {
            EXPECT_EQ(service.RequestOrGet(paths[i], AssetFileKind::SceneJscn).state,
                      AssetThumbnailState::Pending);
        }
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());

        // Each tick must make forward progress (1 render) and then yield due to the 0.5 ms budget.
        EXPECT_EQ(service.TickMainThread(), 1u);
        EXPECT_EQ(service.GetStats().pending_render_queue_size, 2u);
        EXPECT_EQ(service.TickMainThread(), 1u);
        EXPECT_EQ(service.GetStats().pending_render_queue_size, 1u);
        EXPECT_EQ(service.TickMainThread(), 1u);
        EXPECT_EQ(service.GetStats().pending_render_queue_size, 0u);

        for (std::size_t i = 0; i < 3u; ++i) {
            EXPECT_EQ(service.RequestOrGet(paths[i], AssetFileKind::SceneJscn).state,
                      AssetThumbnailState::Ready);
        }
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    }
}

TEST(TestAssetThumbnailService, CancelsOffscreenRequestsAndRebuildsOnRenderConfigChange) {
    TempThumbProject dirs("gobot_s246b2_cancel_and_config");
    dirs.WriteFile("scenes/a.jscn", MakeSimpleSceneJson("A"));
    dirs.WriteFile("scenes/b.jscn", MakeSimpleSceneJson("B"));

    RenderServer render_server;
    AssetThumbnailServiceOptions opts;
    opts.disk_cache_options.cache_root_dir = dirs.cache_root.string();
    opts.render_config.resolution_px = 64;

    AssetThumbnailService service(opts);
    service.SetProjectRoot(dirs.project_root.string());
    service.SetPixelRendererOverrideForTesting(
            [](const std::string&, const std::string&, AssetFileKind,
               const ThumbnailRenderConfig& cfg, ThumbnailPixelBuffer* out, std::string*) {
                const int px = static_cast<int>(cfg.ClampedResolutionPx());
                out->width = px;
                out->height = px;
                out->channels = 3;
                out->pixels.assign(static_cast<std::size_t>(px) * static_cast<std::size_t>(px) * 3u, 128u);
                return true;
            });

    // Path A: Cancel while completed miss sits in worker queue -> cancelled in worker before main thread!
    const std::uint64_t e0 = service.GetActiveEpoch();
    service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    service.CancelOffscreenRequests(e0 + 1);
    service.TickMainThread();
    EXPECT_EQ(service.GetStats().gpu_renders_completed, 0u);
    EXPECT_GE(service.GetStats().worker_stats.cancelled_requests, 1u);

    // Path B: Cancel while queued in main-thread pending_renders_ (max_gpu_renders_per_tick=1) ->
    // 1st renders, 2nd stays in pending_renders_ and is dropped when epoch advances!
    service.SetActiveEpoch(e0 + 1);
    service.RequestOrGet("res://scenes/b.jscn", AssetFileKind::SceneJscn);
    service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    ASSERT_EQ(service.TickMainThread(), 1u);
    EXPECT_EQ(service.GetStats().pending_render_queue_size, 1u);
    service.CancelOffscreenRequests(e0 + 2);
    EXPECT_GE(service.GetStats().cancelled_main_thread_jobs, 1u);
    EXPECT_EQ(service.GetStats().pending_render_queue_size, 0u);
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());

    const auto b_v1 = service.RequestOrGet("res://scenes/b.jscn", AssetFileKind::SceneJscn);
    ASSERT_EQ(b_v1.state, AssetThumbnailState::Ready);

    // Upgrading lighting preset invalidates cache key and forces a fresh render
    auto cfg2 = service.GetRenderConfig();
    cfg2.lighting_background_preset = "studio_high_contrast_v1";
    service.SetRenderConfig(cfg2);

    service.RequestOrGet("res://scenes/b.jscn", AssetFileKind::SceneJscn);
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    service.TickMainThread();
    const auto b_v2 = service.RequestOrGet("res://scenes/b.jscn", AssetFileKind::SceneJscn);
    ASSERT_EQ(b_v2.state, AssetThumbnailState::Ready);
    EXPECT_NE(b_v2.cache_key, b_v1.cache_key);
    EXPECT_EQ(service.GetStats().gpu_renders_completed, 2u);
}

TEST(TestAssetThumbnailService, SameEpochInvalidateAndRerequestDiscardsStaleInFlightAndMidRenderResults) {
    TempThumbProject dirs("gobot_s246b2_generation_invalidation");
    dirs.WriteFile("scenes/a.jscn", MakeSimpleSceneJson("VersionOne"));

    RenderServer render_server;
    AssetThumbnailServiceOptions opts;
    opts.disk_cache_options.cache_root_dir = dirs.cache_root.string();
    opts.render_config.resolution_px = 32;
    opts.max_gpu_renders_per_tick = 1;

    AssetThumbnailService service(opts);
    service.SetProjectRoot(dirs.project_root.string());
    const std::uint64_t pinned_epoch = service.GetActiveEpoch();

    // Compute ground-truth content-addressed keys for VersionOne, VersionTwo, VersionThree, VersionFour.
    AssetThumbnailKeyEngine key_checker;
    std::string key_v1;
    ASSERT_TRUE(key_checker.ComputeCacheKey(
            dirs.project_root.string(), "res://scenes/a.jscn",
            AssetFileKind::SceneJscn, opts.render_config, &key_v1));

    // Scenario 1: Old lookup is actively running in worker when InvalidateAsset(A) + RequestOrGet(A)
    // occur within the SAME epoch!
    std::promise<void> old_lookup_entered;
    std::promise<void> release_old_lookup;
    auto old_entered_future = old_lookup_entered.get_future();
    std::shared_future<void> release_future = release_old_lookup.get_future().share();
    std::atomic<int> hook_calls{0};

    service.SetLookupStartHookForTesting([&](const ThumbnailLookupRequest& req) {
        if (req.res_path == "res://scenes/a.jscn" && hook_calls.fetch_add(1) == 0) {
            old_lookup_entered.set_value();
            release_future.wait();
        }
    });

    std::atomic<int> render_invocations{0};
    service.SetPixelRendererOverrideForTesting(
            [&](const std::string&, const std::string&, AssetFileKind,
                const ThumbnailRenderConfig& cfg, ThumbnailPixelBuffer* out, std::string*) {
                ++render_invocations;
                const int px = static_cast<int>(cfg.ClampedResolutionPx());
                out->width = px;
                out->height = px;
                out->channels = 3;
                out->pixels.assign(static_cast<std::size_t>(px) * static_cast<std::size_t>(px) * 3u, 77u);
                return true;
            });

    ASSERT_EQ(service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn).state,
              AssetThumbnailState::Pending);
    ASSERT_EQ(old_entered_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    // Mutate asset on disk, invalidate, and re-request in the EXACT SAME epoch!
    EXPECT_EQ(service.GetActiveEpoch(), pinned_epoch);
    dirs.WriteFile("scenes/a.jscn", MakeSimpleSceneJson("VersionTwo_Modified"));
    key_checker.ClearMemoizationCache();
    std::string key_v2;
    ASSERT_TRUE(key_checker.ComputeCacheKey(
            dirs.project_root.string(), "res://scenes/a.jscn",
            AssetFileKind::SceneJscn, opts.render_config, &key_v2));
    ASSERT_NE(key_v2, key_v1);

    service.InvalidateAsset("res://scenes/a.jscn");
    ASSERT_EQ(service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn).state,
              AssetThumbnailState::Pending);

    // Allow the stale gen-1 lookup to finish; worker MUST discard gen-1 and emit only gen-2!
    release_old_lookup.set_value();
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    service.SetLookupStartHookForTesting(nullptr);

    ASSERT_EQ(service.TickMainThread(), 1u);
    const auto view_v2 = service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    ASSERT_EQ(view_v2.state, AssetThumbnailState::Ready);
    EXPECT_EQ(view_v2.cache_key, key_v2) << "Stale gen-1 lookup leaked into gen-2 request!";
    EXPECT_EQ(render_invocations.load(), 1);
    EXPECT_GE(service.GetStats().worker_stats.cancelled_requests, 1u);

    // Scenario 2: InvalidateAsset(A) + re-request in same epoch while old miss sits in pending_renders_!
    dirs.WriteFile("scenes/b.jscn", MakeSimpleSceneJson("FillerB"));
    dirs.WriteFile("scenes/a.jscn", MakeSimpleSceneJson("VersionThree_Queued"));
    key_checker.ClearMemoizationCache();
    std::string key_v3;
    ASSERT_TRUE(key_checker.ComputeCacheKey(
            dirs.project_root.string(), "res://scenes/a.jscn",
            AssetFileKind::SceneJscn, opts.render_config, &key_v3));

    service.InvalidateAsset("res://scenes/a.jscn");
    service.RequestOrGet("res://scenes/b.jscn", AssetFileKind::SceneJscn);
    service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    // First tick renders b.jscn; a.jscn (v3) remains queued in pending_renders_.
    ASSERT_EQ(service.TickMainThread(), 1u);
    ASSERT_EQ(service.GetStats().pending_render_queue_size, 1u);

    dirs.WriteFile("scenes/a.jscn", MakeSimpleSceneJson("VersionFour_ReplacesQueued"));
    key_checker.ClearMemoizationCache();
    std::string key_v4;
    ASSERT_TRUE(key_checker.ComputeCacheKey(
            dirs.project_root.string(), "res://scenes/a.jscn",
            AssetFileKind::SceneJscn, opts.render_config, &key_v4));
    ASSERT_NE(key_v4, key_v3);

    service.InvalidateAsset("res://scenes/a.jscn");
    EXPECT_EQ(service.GetStats().pending_render_queue_size, 0u);
    service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    ASSERT_EQ(service.TickMainThread(), 1u);
    const auto view_v4 = service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    ASSERT_EQ(view_v4.state, AssetThumbnailState::Ready);
    EXPECT_EQ(view_v4.cache_key, key_v4);

    // Scenario 3: InvalidateAsset(A) + re-request in same epoch occurs mid-render (re-entrant)!
    dirs.WriteFile("scenes/a.jscn", MakeSimpleSceneJson("VersionFive_BeforeMidRender"));
    service.InvalidateAsset("res://scenes/a.jscn");
    service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());

    bool invalidated_mid_render = false;
    std::string key_v6;
    service.SetPixelRendererOverrideForTesting(
            [&](const std::string&, const std::string&, AssetFileKind,
                const ThumbnailRenderConfig& cfg, ThumbnailPixelBuffer* out, std::string*) {
                const int px = static_cast<int>(cfg.ClampedResolutionPx());
                out->width = px;
                out->height = px;
                out->channels = 3;
                out->pixels.assign(static_cast<std::size_t>(px) * static_cast<std::size_t>(px) * 3u, 99u);
                if (!invalidated_mid_render) {
                    invalidated_mid_render = true;
                    dirs.WriteFile("scenes/a.jscn", MakeSimpleSceneJson("VersionSix_AfterMidRender"));
                    key_checker.ClearMemoizationCache();
                    EXPECT_TRUE(key_checker.ComputeCacheKey(
                            dirs.project_root.string(), "res://scenes/a.jscn",
                            AssetFileKind::SceneJscn, opts.render_config, &key_v6));
                    service.InvalidateAsset("res://scenes/a.jscn");
                    service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
                }
                return true;
            });

    // Old render returns true, but MUST be discarded because generation bumped mid-render!
    service.TickMainThread();
    EXPECT_TRUE(invalidated_mid_render);
    EXPECT_EQ(service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn).state,
              AssetThumbnailState::Pending);

    // Now the gen-v6 request completes and becomes Ready with key_v6!
    ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
    service.TickMainThread();
    const auto view_v6 = service.RequestOrGet("res://scenes/a.jscn", AssetFileKind::SceneJscn);
    ASSERT_EQ(view_v6.state, AssetThumbnailState::Ready);
    EXPECT_EQ(view_v6.cache_key, key_v6);
}

TEST(TestAssetThumbnailService, RealHeadlessEglRendersNonBlankStudioThumbnailsAndReloadsFromDisk) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }

    HeadlessRenderContext egl_ctx;
    ASSERT_TRUE(egl_ctx.Initialize()) << egl_ctx.GetLastError();

    TempThumbProject dirs("gobot_s246b2_real_egl_studio");
    ProjectSettings settings(/*register_singleton=*/true);
    ASSERT_TRUE(settings.SetProjectPath(dirs.project_root.string()));

    Ref<ResourceFormatLoaderScene> scene_loader = MakeRef<ResourceFormatLoaderScene>();
    Ref<ResourceFormatSaverScene> scene_saver = MakeRef<ResourceFormatSaverScene>();
    Ref<ResourceFormatLoaderMesh> mesh_loader = MakeRef<ResourceFormatLoaderMesh>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceLoader::AddResourceFormatLoader(mesh_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    // Author a real .jscn scene with a brightly colored box mesh and a real .obj mesh.
    {
        auto* root = Object::New<Node3D>();
        root->SetName("StudioTestAsset");
        auto* mi = Object::New<MeshInstance3D>();
        mi->SetName("ColoredBlock");
        auto box = MakeRef<BoxMesh>();
        box->SetSize(Vector3(0.4, 0.3, 0.5));
        auto mat = MakeRef<PBRMaterial3D>();
        mat->SetAlbedo(Color(0.92f, 0.32f, 0.14f, 1.0f));
        box->SetMaterial(mat);
        mi->SetMesh(box);
        root->AddChild(mi);
        Ref<PackedScene> packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, "res://scenes/studio_box.jscn"));
        ASSERT_TRUE(ResourceSaver::Save(mat, "res://materials/orange_paint.jres"));
        Object::Delete(root);
    }
    dirs.WriteFile("meshes/tetra.obj",
                   "v 0.0 0.0 0.0\n"
                   "v 0.6 0.0 0.0\n"
                   "v 0.3 0.6 0.0\n"
                   "v 0.3 0.3 0.6\n"
                   "f 1 3 2\n"
                   "f 1 2 4\n"
                   "f 2 3 4\n"
                   "f 3 1 4\n");

    const auto project_files_before = dirs.ListFiles(dirs.project_root);

    AssetThumbnailServiceOptions opts;
    opts.disk_cache_options.cache_root_dir = dirs.cache_root.string();
    opts.render_config.resolution_px = 128;
    // Keep the realistic default frame budget (2.0 ms) and drain via a bounded tick loop so software
    // rasterizers like Mesa llvmpipe never fail on cold shader compilation wall-clock latency.
    opts.main_thread_frame_budget_ms = 2.0;
    opts.max_gpu_renders_per_tick = 4;

    const std::array<std::pair<std::string, AssetFileKind>, 3> targets = {{
            {"res://scenes/studio_box.jscn", AssetFileKind::SceneJscn},
            {"res://meshes/tetra.obj", AssetFileKind::Mesh},
            {"res://materials/orange_paint.jres", AssetFileKind::ResourceJres},
    }};
    constexpr std::size_t kMaxTicks = 16u;

    std::string scene_cache_key;
    {
        AssetThumbnailService service(opts);
        service.SetProjectRoot(dirs.project_root.string());

        for (const auto& [path, kind] : targets) {
            service.RequestOrGet(path, kind);
        }
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());

        auto all_ready = [&]() -> bool {
            for (const auto& [path, kind] : targets) {
                if (service.RequestOrGet(path, kind).state != AssetThumbnailState::Ready) {
                    return false;
                }
            }
            return true;
        };

        std::size_t total_processed = 0;
        std::size_t ticks = 0;
        while (!all_ready() && ticks < kMaxTicks) {
            const std::size_t processed = service.TickMainThread();
            EXPECT_GE(processed, 1u) << "Expected forward progress on EGL tick " << ticks;
            total_processed += processed;
            ++ticks;
        }
        ASSERT_TRUE(all_ready()) << "Not all EGL thumbnails became Ready within " << kMaxTicks << " ticks.";
        EXPECT_GE(total_processed, targets.size());
        EXPECT_EQ(service.GetStats().gpu_renders_completed, targets.size());
        EXPECT_EQ(service.GetStats().active_staged_gpu_snapshots, 0u);
        EXPECT_GE(service.GetStats().transient_gpu_snapshots_released, targets.size());
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());

        const auto scene_view = service.RequestOrGet("res://scenes/studio_box.jscn", AssetFileKind::SceneJscn);
        const auto mesh_view = service.RequestOrGet("res://meshes/tetra.obj", AssetFileKind::Mesh);
        const auto mat_view = service.RequestOrGet("res://materials/orange_paint.jres", AssetFileKind::ResourceJres);

        ASSERT_TRUE(scene_view.HasGpuTexture());
        ASSERT_TRUE(mesh_view.HasGpuTexture());
        ASSERT_TRUE(mat_view.HasGpuTexture());
        EXPECT_EQ(scene_view.width, 128);
        EXPECT_EQ(scene_view.height, 128);
        scene_cache_key = scene_view.cache_key;

        // Verify persisted PNG contains genuine non-uniform studio foreground vs background pixels!
        AssetThumbnailDiskCache verifier(opts.disk_cache_options);
        for (const std::string& key : {scene_view.cache_key, mesh_view.cache_key, mat_view.cache_key}) {
            ThumbnailPixelBuffer decoded;
            ASSERT_TRUE(verifier.TryLoad(key, &decoded));
            ASSERT_EQ(decoded.width, 128);
            ASSERT_EQ(decoded.height, 128);
            std::size_t distinct_from_corner = 0;
            const std::uint8_t bg_r = decoded.pixels[0];
            const std::uint8_t bg_g = decoded.pixels[1];
            const std::uint8_t bg_b = decoded.pixels[2];
            for (std::size_t i = 0; i + 2 < decoded.pixels.size(); i += 3) {
                if (std::abs(int(decoded.pixels[i]) - int(bg_r)) > 15 ||
                    std::abs(int(decoded.pixels[i + 1]) - int(bg_g)) > 15 ||
                    std::abs(int(decoded.pixels[i + 2]) - int(bg_b)) > 15) {
                    ++distinct_from_corner;
                }
            }
            EXPECT_GT(distinct_from_corner, 500u)
                    << "Rendered studio thumbnail appears blank/uniform for cache_key=" << key;
        }

        // Verify explicit GPU resource release clears cached textures and bytes cleanly.
        service.ReleaseGpuResources();
        EXPECT_EQ(service.GetStats().gpu_cache_entry_count, 0u);
        EXPECT_EQ(service.GetStats().gpu_cache_bytes, 0u);
    }

    // Second cold service instance MUST hit disk cache without performing any GPU offscreen render!
    {
        AssetThumbnailService cold_service(opts);
        cold_service.SetProjectRoot(dirs.project_root.string());
        cold_service.RequestOrGet("res://scenes/studio_box.jscn", AssetFileKind::SceneJscn);
        ASSERT_TRUE(cold_service.WaitForWorkerIdleForTesting());
        std::size_t cold_ticks = 0;
        while (cold_service.RequestOrGet("res://scenes/studio_box.jscn", AssetFileKind::SceneJscn).state !=
                       AssetThumbnailState::Ready &&
               cold_ticks < kMaxTicks) {
            EXPECT_GE(cold_service.TickMainThread(), 1u);
            ++cold_ticks;
        }

        const auto cached_view =
                cold_service.RequestOrGet("res://scenes/studio_box.jscn", AssetFileKind::SceneJscn);
        ASSERT_TRUE(cached_view.HasGpuTexture());
        EXPECT_EQ(cached_view.cache_key, scene_cache_key);
        EXPECT_EQ(cold_service.GetStats().gpu_renders_completed, 0u);
        EXPECT_EQ(cold_service.GetStats().worker_stats.cache_hits, 1u);

        cold_service.ReleaseGpuResources();
        EXPECT_EQ(cold_service.GetStats().gpu_cache_entry_count, 0u);
        EXPECT_EQ(cold_service.GetStats().gpu_cache_bytes, 0u);
    }

    // Zero files written into source project directory!
    EXPECT_EQ(dirs.ListFiles(dirs.project_root), project_files_before);
    EXPECT_EQ(glGetError(), static_cast<GLenum>(GL_NO_ERROR));

    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceLoader::RemoveResourceFormatLoader(mesh_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    egl_ctx.Shutdown();
}

std::string MakeOffsetTetraObj(double dx) {
    return "v " + std::to_string(dx) + " 0 0\n"
           "v " + std::to_string(dx + 0.2) + " 0 0\n"
           "v " + std::to_string(dx + 0.1) + " 0.2 0\n"
           "v " + std::to_string(dx + 0.1) + " 0.1 0.2\n"
           "f 1 3 2\n"
           "f 1 2 4\n"
           "f 2 3 4\n"
           "f 3 1 4\n";
}

bool SaveMultiMeshScene(const std::filesystem::path& project_root,
                        const std::string& scene_res_path,
                        const std::string& root_name,
                        const std::vector<std::string>& mesh_res_paths) {
    ProjectSettings local_ps(/*register_singleton=*/false);
    if (!local_ps.SetProjectPath(project_root.string())) {
        return false;
    }
    ProjectSettings::Scope ps_scope(&local_ps);
    ResourceCache::ScopedBypass bypass_cache;

    auto* root = Object::New<Node3D>();
    root->SetName(root_name);
    for (std::size_t i = 0; i < mesh_res_paths.size(); ++i) {
        Ref<Resource> res = ResourceLoader::Load(
                mesh_res_paths[i], "Mesh", ResourceFormatLoader::CacheMode::Ignore);
        Ref<Mesh> mesh = dynamic_pointer_cast<Mesh>(res);
        if (!mesh.IsValid()) {
            Object::Delete(root);
            return false;
        }
        mesh->SetPathWithoutCache(mesh_res_paths[i]);
        auto* mi = Object::New<MeshInstance3D>();
        mi->SetName("Part_" + std::to_string(i));
        mi->SetMesh(mesh);
        mi->SetPosition(Vector3(static_cast<RealType>(i) * static_cast<RealType>(0.25), 0.0, 0.0));
        root->AddChild(mi);
    }
    Ref<PackedScene> packed = MakeRef<PackedScene>();
    const bool ok = packed->Pack(root) && ResourceSaver::Save(packed, scene_res_path);
    Object::Delete(root);
    return ok;
}

TEST(TestAssetThumbnailService, ResourceCacheScopedBypassIsolatesOffThreadLoads) {
    TempThumbProject dirs("gobot_s246f_scoped_bypass");
    dirs.WriteFile("meshes/a.obj", MakeOffsetTetraObj(0.0));

    auto mesh_loader = MakeRef<ResourceFormatLoaderMesh>();
    ResourceLoader::AddResourceFormatLoader(mesh_loader, true);

    ProjectSettings local_ps(/*register_singleton=*/false);
    ASSERT_TRUE(local_ps.SetProjectPath(dirs.project_root.string()));
    ProjectSettings::Scope ps_scope(&local_ps);

    Ref<Resource> live = ResourceLoader::Load(
            "res://meshes/a.obj", "Mesh", ResourceFormatLoader::CacheMode::Reuse);
    ASSERT_TRUE(live.IsValid());
    ASSERT_TRUE(ResourceCache::Has("res://meshes/a.obj"));

    EXPECT_FALSE(ResourceCache::IsBypassedOnCurrentThread());
    {
        ResourceCache::ScopedBypass bypass;
        EXPECT_TRUE(ResourceCache::IsBypassedOnCurrentThread());
        EXPECT_FALSE(ResourceCache::Has("res://meshes/a.obj"));
        EXPECT_FALSE(ResourceCache::GetRef("res://meshes/a.obj").IsValid());

        Ref<Resource> isolated = ResourceLoader::Load(
                "res://meshes/a.obj", "Mesh", ResourceFormatLoader::CacheMode::Reuse);
        ASSERT_TRUE(isolated.IsValid());
        EXPECT_NE(isolated.Get(), live.Get());
        EXPECT_FALSE(isolated->IsCachedInResourceCache());
    }
    EXPECT_FALSE(ResourceCache::IsBypassedOnCurrentThread());
    EXPECT_EQ(ResourceCache::GetRef("res://meshes/a.obj").Get(), live.Get());

    live.Reset();
    ResourceLoader::RemoveResourceFormatLoader(mesh_loader);
}

TEST(TestAssetThumbnailService,
     AsyncPrepAndIncrementalPrewarmKeepMainThreadBoundedAndReleaseTransientGpuCache) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }

    HeadlessRenderContext egl_ctx;
    ASSERT_TRUE(egl_ctx.Initialize()) << egl_ctx.GetLastError();

    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto mesh_loader = MakeRef<ResourceFormatLoaderMesh>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceLoader::AddResourceFormatLoader(mesh_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    TempThumbProject dirs("gobot_s246f_async_prewarm_test");
    std::vector<std::string> mesh_paths;
    for (int i = 0; i < 8; ++i) {
        const std::string rel = "meshes/part_" + std::to_string(i) + ".obj";
        dirs.WriteFile(rel, MakeOffsetTetraObj(static_cast<double>(i) * 0.1));
        mesh_paths.push_back("res://" + rel);
    }
    ASSERT_TRUE(SaveMultiMeshScene(dirs.project_root, "res://scenes/multi_mesh.jscn", "MultiMeshRoot", mesh_paths));

    // Also write a real PNG texture to verify pure-CPU background ImageTexture resampling.
    ThumbnailPixelBuffer src_tex;
    src_tex.width = 64;
    src_tex.height = 64;
    src_tex.channels = 3;
    src_tex.pixels.assign(64u * 64u * 3u, 0u);
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * 64u + static_cast<std::size_t>(x)) * 3u;
            src_tex.pixels[idx + 0u] = static_cast<std::uint8_t>((x * 4) & 0xFF);
            src_tex.pixels[idx + 1u] = static_cast<std::uint8_t>((y * 4) & 0xFF);
            src_tex.pixels[idx + 2u] = 200u;
        }
    }
    std::vector<std::uint8_t> png_bytes;
    ASSERT_TRUE(EncodeThumbnailPng(src_tex, &png_bytes));
    {
        const auto png_path = dirs.project_root / "textures" / "checker.png";
        std::filesystem::create_directories(png_path.parent_path());
        std::ofstream out(png_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(png_bytes.data()), static_cast<std::streamsize>(png_bytes.size()));
    }

    // Verify ResourceCache::ScopedBypass: load part_0.obj into ResourceCache on main thread before
    // thumbnail prep so we confirm background prep never pollutes or reuses live ResourceCache entries.
    ProjectSettings local_ps(/*register_singleton=*/false);
    ASSERT_TRUE(local_ps.SetProjectPath(dirs.project_root.string()));
    ProjectSettings::Scope ps_scope(&local_ps);
    Ref<Resource> live_cached_mesh = ResourceLoader::Load(
            "res://meshes/part_0.obj", "Mesh", ResourceFormatLoader::CacheMode::Reuse);
    ASSERT_TRUE(live_cached_mesh.IsValid());
    ASSERT_TRUE(ResourceCache::Has("res://meshes/part_0.obj"));

    AssetThumbnailServiceOptions opts;
    opts.disk_cache_options.cache_root_dir = dirs.cache_root.string();
    opts.render_config.resolution_px = 128;
    opts.main_thread_frame_budget_ms = 50.0;
    opts.max_gpu_renders_per_tick = 1;
    // Cap 2 mesh items per prewarm slice to deterministically exercise multi-frame incremental GPU upload.
    opts.max_prewarm_items_per_tick = 2;

    {
        AssetThumbnailService service(opts);
        service.SetProjectRoot(dirs.project_root.string());

        EXPECT_EQ(service.RequestOrGet("res://scenes/multi_mesh.jscn", AssetFileKind::SceneJscn).state,
                  AssetThumbnailState::Pending);
        EXPECT_EQ(service.RequestOrGet("res://textures/checker.png", AssetFileKind::ImageTexture).state,
                  AssetThumbnailState::Pending);
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());

        bool observed_mid_prewarm = false;
        std::size_t ticks = 0;
        while ((service.RequestOrGet("res://scenes/multi_mesh.jscn", AssetFileKind::SceneJscn).state !=
                        AssetThumbnailState::Ready ||
                service.RequestOrGet("res://textures/checker.png", AssetFileKind::ImageTexture).state !=
                        AssetThumbnailState::Ready) &&
               ticks < 24u) {
            const std::size_t processed = service.TickMainThread();
            EXPECT_GE(processed, 1u);
            if (service.GetStats().active_staged_gpu_snapshots == 1u) {
                observed_mid_prewarm = true;
                EXPECT_GT(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);
            }
            ++ticks;
        }

        EXPECT_TRUE(observed_mid_prewarm) << "Expected multi-frame incremental GPU prewarm slicing";
        const auto scene_view =
                service.RequestOrGet("res://scenes/multi_mesh.jscn", AssetFileKind::SceneJscn);
        const auto tex_view =
                service.RequestOrGet("res://textures/checker.png", AssetFileKind::ImageTexture);
        ASSERT_TRUE(scene_view.HasGpuTexture());
        ASSERT_TRUE(tex_view.HasGpuTexture());

        const auto st = service.GetStats();
        EXPECT_EQ(st.cpu_prep_completed, 2u);
        EXPECT_GT(st.total_cpu_prep_ms, 0.0);
        EXPECT_GE(st.gpu_prewarm_slices, 4u);
        EXPECT_GE(st.total_gpu_upload_ms, 0.0);
        EXPECT_EQ(st.gpu_renders_completed, 1u);  // Scene used offscreen GPU render; PNG was pure-CPU resampled.
        EXPECT_GE(st.total_offscreen_render_ms, 0.0);
        EXPECT_EQ(st.active_staged_gpu_snapshots, 0u);
        EXPECT_EQ(st.transient_gpu_snapshots_released, 1u);
        // Transient thumbnail meshes MUST be released immediately from GLRasterizerScene!
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.texture_entries, 0u);

        // Live ResourceCache entry remained untouched; background-only meshes were NOT added to ResourceCache.
        EXPECT_EQ(ResourceCache::GetRef("res://meshes/part_0.obj").Get(), live_cached_mesh.Get());
        EXPECT_FALSE(ResourceCache::Has("res://meshes/part_1.obj"));

        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
        // Verify resampled ImageTexture was persisted to disk cache too.
        AssetThumbnailDiskCache verifier(opts.disk_cache_options);
        ThumbnailPixelBuffer decoded_tex;
        ASSERT_TRUE(verifier.TryLoad(tex_view.cache_key, &decoded_tex));
        EXPECT_EQ(decoded_tex.width, 128);
        EXPECT_EQ(decoded_tex.height, 128);

        service.Shutdown();
        EXPECT_EQ(service.GetStats().gpu_cache_entry_count, 0u);
        EXPECT_EQ(service.GetStats().gpu_cache_bytes, 0u);
    }

    live_cached_mesh.Reset();
    EXPECT_EQ(glGetError(), static_cast<GLenum>(GL_NO_ERROR));

    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceLoader::RemoveResourceFormatLoader(mesh_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    egl_ctx.Shutdown();
}

TEST(TestAssetThumbnailService,
     AsyncLifecycleProjectSwitchRefreshDeleteAndShutdownRejectStaleAndReleaseGpu) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }

    HeadlessRenderContext egl_ctx;
    ASSERT_TRUE(egl_ctx.Initialize()) << egl_ctx.GetLastError();

    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto mesh_loader = MakeRef<ResourceFormatLoaderMesh>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceLoader::AddResourceFormatLoader(mesh_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    TempThumbProject dirs_a("gobot_s246f_lifecycle_a");
    TempThumbProject dirs_b("gobot_s246f_lifecycle_b");

    std::vector<std::string> meshes_a;
    std::vector<std::string> meshes_b;
    for (int i = 0; i < 6; ++i) {
        const std::string rel = "meshes/p_" + std::to_string(i) + ".obj";
        dirs_a.WriteFile(rel, MakeOffsetTetraObj(static_cast<double>(i) * 0.12));
        dirs_b.WriteFile(rel, MakeOffsetTetraObj(static_cast<double>(i) * 0.15 + 0.05));
        meshes_a.push_back("res://" + rel);
        meshes_b.push_back("res://" + rel);
    }
    ASSERT_TRUE(SaveMultiMeshScene(dirs_a.project_root, "res://scenes/proj_a.jscn", "ProjA", meshes_a));
    ASSERT_TRUE(SaveMultiMeshScene(dirs_a.project_root, "res://scenes/refresh_target.jscn", "RefreshV1", {meshes_a[0]}));
    ASSERT_TRUE(SaveMultiMeshScene(dirs_a.project_root, "res://scenes/ephemeral.jscn", "Ephemeral", {meshes_a[1]}));
    ASSERT_TRUE(SaveMultiMeshScene(dirs_b.project_root, "res://scenes/proj_b.jscn", "ProjB", meshes_b));

    AssetThumbnailServiceOptions opts;
    opts.disk_cache_options.cache_root_dir = dirs_a.cache_root.string();
    opts.render_config.resolution_px = 96;
    opts.main_thread_frame_budget_ms = 50.0;
    opts.max_gpu_renders_per_tick = 1;
    opts.max_prewarm_items_per_tick = 2;

    {
        AssetThumbnailService service(opts);
        service.SetProjectRoot(dirs_a.project_root.string());

        // 1. Project switch while background CPU prep is in flight: stale Project A prep MUST NOT write back.
        std::promise<void> entered_a;
        std::promise<void> release_a;
        std::shared_future<void> release_a_fut = release_a.get_future().share();
        std::atomic<bool> hooked_a{false};
        service.SetPrepStartHookForTesting([&](const std::string& path) {
            if (path == "res://scenes/proj_a.jscn" && !hooked_a.exchange(true)) {
                entered_a.set_value();
                release_a_fut.wait_for(std::chrono::seconds(5));
            }
        });

        EXPECT_EQ(service.RequestOrGet("res://scenes/proj_a.jscn", AssetFileKind::SceneJscn).state,
                  AssetThumbnailState::Pending);
        ASSERT_EQ(entered_a.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);

        // Switch project while proj_a.jscn prep is blocked in flight!
        service.SetProjectRoot(dirs_b.project_root.string());
        EXPECT_EQ(service.RequestOrGet("res://scenes/proj_b.jscn", AssetFileKind::SceneJscn).state,
                  AssetThumbnailState::Pending);
        release_a.set_value();
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
        service.SetPrepStartHookForTesting(nullptr);

        // 2. Project switch mid-prewarm (partial GPU uploads active): staged GL meshes MUST be freed immediately!
        ASSERT_GE(service.TickMainThread(), 1u);
        ASSERT_EQ(service.GetStats().active_staged_gpu_snapshots, 1u);
        ASSERT_GT(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);

        service.SetProjectRoot(dirs_a.project_root.string());
        EXPECT_EQ(service.GetStats().active_staged_gpu_snapshots, 0u);
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);
        EXPECT_GE(service.GetStats().cpu_prep_cancelled + service.GetStats().stale_prep_results_discarded, 1u);
        // Project A never received stale write-back from the first pre-switch request.
        EXPECT_EQ(service.GetStats().gpu_cache_entry_count, 0u);

        // 3. Rapid continuous refresh / invalidate burst mid-prep: only latest version writes back!
        std::promise<void> entered_refresh;
        std::promise<void> release_refresh;
        std::shared_future<void> release_refresh_fut = release_refresh.get_future().share();
        std::atomic<bool> hooked_refresh{false};
        service.SetPrepStartHookForTesting([&](const std::string& path) {
            if (path == "res://scenes/refresh_target.jscn" && !hooked_refresh.exchange(true)) {
                entered_refresh.set_value();
                release_refresh_fut.wait_for(std::chrono::seconds(5));
            }
        });

        EXPECT_EQ(service.RequestOrGet("res://scenes/refresh_target.jscn", AssetFileKind::SceneJscn).state,
                  AssetThumbnailState::Pending);
        ASSERT_EQ(entered_refresh.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);

        ASSERT_TRUE(SaveMultiMeshScene(
                dirs_a.project_root, "res://scenes/refresh_target.jscn", "RefreshV2", {meshes_a[1]}));
        service.InvalidateAsset("res://scenes/refresh_target.jscn");
        service.RequestOrGet("res://scenes/refresh_target.jscn", AssetFileKind::SceneJscn);

        ASSERT_TRUE(SaveMultiMeshScene(
                dirs_a.project_root, "res://scenes/refresh_target.jscn", "RefreshV3_Final", {meshes_a[2]}));
        service.InvalidateAsset("res://scenes/refresh_target.jscn");
        service.RequestOrGet("res://scenes/refresh_target.jscn", AssetFileKind::SceneJscn);

        AssetThumbnailKeyEngine key_checker;
        std::string expected_v3_key;
        ASSERT_TRUE(key_checker.ComputeCacheKey(
                dirs_a.project_root.string(),
                "res://scenes/refresh_target.jscn",
                AssetFileKind::SceneJscn,
                opts.render_config,
                &expected_v3_key));

        release_refresh.set_value();
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
        service.SetPrepStartHookForTesting(nullptr);

        for (int t = 0; t < 12; ++t) {
            if (service.RequestOrGet("res://scenes/refresh_target.jscn", AssetFileKind::SceneJscn).state ==
                AssetThumbnailState::Ready) {
                break;
            }
            service.TickMainThread();
        }
        const auto v3_view =
                service.RequestOrGet("res://scenes/refresh_target.jscn", AssetFileKind::SceneJscn);
        ASSERT_TRUE(v3_view.HasGpuTexture());
        EXPECT_EQ(v3_view.cache_key, expected_v3_key);
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);

        // 4. Asset deleted from disk while prep is in flight: fails gracefully without crash or GPU leak!
        std::promise<void> entered_del;
        std::promise<void> release_del;
        std::shared_future<void> release_del_fut = release_del.get_future().share();
        std::atomic<bool> hooked_del{false};
        service.SetPrepStartHookForTesting([&](const std::string& path) {
            if (path == "res://scenes/ephemeral.jscn" && !hooked_del.exchange(true)) {
                entered_del.set_value();
                release_del_fut.wait_for(std::chrono::seconds(5));
            }
        });

        service.RequestOrGet("res://scenes/ephemeral.jscn", AssetFileKind::SceneJscn);
        ASSERT_EQ(entered_del.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
        std::error_code rm_ec;
        std::filesystem::remove(dirs_a.project_root / "scenes" / "ephemeral.jscn", rm_ec);
        ASSERT_FALSE(rm_ec);
        release_del.set_value();
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
        service.SetPrepStartHookForTesting(nullptr);
        service.TickMainThread();

        const auto del_view = service.RequestOrGet("res://scenes/ephemeral.jscn", AssetFileKind::SceneJscn);
        EXPECT_NE(del_view.state, AssetThumbnailState::Ready);
        EXPECT_FALSE(del_view.HasGpuTexture());
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);

        // 5. Editor close / Shutdown mid-prewarm: workers join cleanly and all GPU resources are freed!
        service.RequestOrGet("res://scenes/proj_a.jscn", AssetFileKind::SceneJscn);
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
        ASSERT_GE(service.TickMainThread(), 1u);
        ASSERT_EQ(service.GetStats().active_staged_gpu_snapshots, 1u);

        service.Shutdown();
        const auto after_shutdown = service.GetStats();
        EXPECT_EQ(after_shutdown.gpu_cache_entry_count, 0u);
        EXPECT_EQ(after_shutdown.gpu_cache_bytes, 0u);
        EXPECT_EQ(after_shutdown.active_staged_gpu_snapshots, 0u);
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.texture_entries, 0u);
    }

    EXPECT_EQ(glGetError(), static_cast<GLenum>(GL_NO_ERROR));

    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceLoader::RemoveResourceFormatLoader(mesh_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    egl_ctx.Shutdown();
}

TEST(TestAssetThumbnailService,
     UnifiedPipelineBackpressureBoundsInFlightPreparedScenesUnderSlowGpuAndScrollUnblocks) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }

    HeadlessRenderContext egl_ctx;
    ASSERT_TRUE(egl_ctx.Initialize()) << egl_ctx.GetLastError();

    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto mesh_loader = MakeRef<ResourceFormatLoaderMesh>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceLoader::AddResourceFormatLoader(mesh_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    TempThumbProject dirs("gobot_s246f_unified_backpressure");
    std::vector<std::string> base_meshes;
    for (int i = 0; i < 4; ++i) {
        const std::string rel = "meshes/bp_mesh_" + std::to_string(i) + ".obj";
        dirs.WriteFile(rel, MakeOffsetTetraObj(static_cast<double>(i) * 0.14));
        base_meshes.push_back("res://" + rel);
    }

    constexpr std::size_t kSceneCount = 10u;
    constexpr std::size_t kCap = 2u;
    std::vector<std::string> scene_paths;
    scene_paths.reserve(kSceneCount);
    for (std::size_t s = 0; s < kSceneCount; ++s) {
        const std::string res_path = "res://scenes/bp_" + std::to_string(s) + ".jscn";
        ASSERT_TRUE(SaveMultiMeshScene(
                dirs.project_root, res_path, "BackpressureScene_" + std::to_string(s), base_meshes));
        scene_paths.push_back(res_path);
    }

    std::vector<std::string> scroll_old_paths;
    for (std::size_t s = 0; s < 6u; ++s) {
        const std::string res_path = "res://scenes/scroll_old_" + std::to_string(s) + ".jscn";
        ASSERT_TRUE(SaveMultiMeshScene(
                dirs.project_root, res_path, "ScrollOld_" + std::to_string(s), base_meshes));
        scroll_old_paths.push_back(res_path);
    }
    std::vector<std::string> scroll_new_paths;
    for (std::size_t s = 0; s < 2u; ++s) {
        const std::string res_path = "res://scenes/scroll_new_" + std::to_string(s) + ".jscn";
        ASSERT_TRUE(SaveMultiMeshScene(
                dirs.project_root, res_path, "ScrollNew_" + std::to_string(s), base_meshes));
        scroll_new_paths.push_back(res_path);
    }

    AssetThumbnailServiceOptions opts;
    opts.disk_cache_options.cache_root_dir = dirs.cache_root.string();
    opts.render_config.resolution_px = 96;
    opts.main_thread_frame_budget_ms = 50.0;
    opts.max_gpu_renders_per_tick = 1;
    // Simulate slow GPU upload (1 mesh per tick -> 4 ticks per scene) with strict unified cap = 2.
    opts.max_in_flight_prep_results = kCap;
    opts.max_prewarm_items_per_tick = 1;

    {
        AssetThumbnailService service(opts);
        service.SetProjectRoot(dirs.project_root.string());

        // Part 1: Burst 10 heavy scenes while GPU prewarm consumes only 1 mesh per frame.
        for (const std::string& path : scene_paths) {
            EXPECT_EQ(service.RequestOrGet(path, AssetFileKind::SceneJscn).state,
                      AssetThumbnailState::Pending);
        }

        // Wait until cache lookups finish and prep worker hits backpressure cap (2 in-flight, 8 queued).
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
        {
            const auto st0 = service.GetStats();
            EXPECT_LE(st0.current_in_flight_prepared_scenes, kCap);
            EXPECT_LE(st0.peak_in_flight_prepared_scenes, kCap);
            EXPECT_GT(st0.pending_prep_queue_size, 0u)
                    << "Expected prep worker to pause remaining scenes once unified cap is reached";
        }

        auto all_ready = [&]() -> bool {
            for (const std::string& path : scene_paths) {
                if (service.RequestOrGet(path, AssetFileKind::SceneJscn).state != AssetThumbnailState::Ready) {
                    return false;
                }
            }
            return true;
        };

        std::size_t ticks = 0;
        while (!all_ready() && ticks < 200u) {
            service.TickMainThread();
            // Let background prep worker race ahead after every main-thread tick to stress backpressure!
            ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
            const auto st = service.GetStats();
            ASSERT_LE(st.current_in_flight_prepared_scenes, kCap)
                    << "Unified in-flight prepared scenes exceeded cap on tick " << ticks;
            ASSERT_LE(st.peak_in_flight_prepared_scenes, kCap)
                    << "Peak in-flight prepared scenes exceeded cap on tick " << ticks;
            ASSERT_LE(st.pending_prepared_scenes_size + st.active_staged_gpu_snapshots, kCap)
                    << "Main-thread held prepared scenes exceeded cap on tick " << ticks;
            ++ticks;
        }

        ASSERT_TRUE(all_ready()) << "Not all 10 scenes completed under unified backpressure within 200 ticks";
        const auto done_st = service.GetStats();
        EXPECT_EQ(done_st.gpu_renders_completed, kSceneCount);
        EXPECT_EQ(done_st.cpu_prep_completed, kSceneCount);
        EXPECT_EQ(done_st.transient_gpu_snapshots_released, kSceneCount);
        EXPECT_EQ(done_st.current_in_flight_prepared_scenes, 0u);
        EXPECT_EQ(done_st.pending_prepared_scenes_size, 0u);
        EXPECT_EQ(done_st.active_staged_gpu_snapshots, 0u);
        EXPECT_EQ(done_st.peak_in_flight_prepared_scenes, kCap);
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.texture_entries, 0u);

        // Part 2: Saturate unified backpressure in epoch E, then scroll (CancelOffscreenRequests(E+1))
        // and verify immediate release + unblocking of newly visible assets in epoch E+1!
        const std::uint64_t old_epoch = service.GetActiveEpoch();
        for (const std::string& path : scroll_old_paths) {
            service.RequestOrGet(path, AssetFileKind::SceneJscn);
        }
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
        // Tick once so 1 scene is actively mid-prewarm on GPU and 1 sits in pending_prepared_scenes_.
        ASSERT_GE(service.TickMainThread(), 1u);
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
        const auto sat_st = service.GetStats();
        EXPECT_EQ(sat_st.active_staged_gpu_snapshots, 1u);
        EXPECT_EQ(sat_st.pending_prepared_scenes_size, 1u);
        EXPECT_EQ(sat_st.current_in_flight_prepared_scenes, kCap);
        EXPECT_GT(sat_st.pending_prep_queue_size, 0u);

        // Simulate rapid scroll away to new epoch.
        service.SetActiveEpoch(old_epoch + 1u);
        service.CancelOffscreenRequests(old_epoch + 1u);
        const auto after_cancel = service.GetStats();
        EXPECT_EQ(after_cancel.active_staged_gpu_snapshots, 0u);
        EXPECT_EQ(after_cancel.pending_prepared_scenes_size, 0u);
        EXPECT_EQ(after_cancel.current_in_flight_prepared_scenes, 0u);
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);

        // Newly visible assets MUST immediately make progress without backpressure deadlock.
        for (const std::string& path : scroll_new_paths) {
            EXPECT_EQ(service.RequestOrGet(path, AssetFileKind::SceneJscn).state,
                      AssetThumbnailState::Pending);
        }
        ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
        std::size_t new_ticks = 0;
        while ((service.RequestOrGet(scroll_new_paths[0], AssetFileKind::SceneJscn).state !=
                        AssetThumbnailState::Ready ||
                service.RequestOrGet(scroll_new_paths[1], AssetFileKind::SceneJscn).state !=
                        AssetThumbnailState::Ready) &&
               new_ticks < 40u) {
            service.TickMainThread();
            ASSERT_TRUE(service.WaitForWorkerIdleForTesting());
            EXPECT_LE(service.GetStats().peak_in_flight_prepared_scenes, kCap);
            ++new_ticks;
        }
        EXPECT_TRUE(service.RequestOrGet(scroll_new_paths[0], AssetFileKind::SceneJscn).HasGpuTexture());
        EXPECT_TRUE(service.RequestOrGet(scroll_new_paths[1], AssetFileKind::SceneJscn).HasGpuTexture());
        EXPECT_LE(service.GetStats().peak_in_flight_prepared_scenes, kCap);
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.mesh_entries, 0u);

        service.Shutdown();
        EXPECT_EQ(service.GetStats().gpu_cache_entry_count, 0u);
        EXPECT_EQ(service.GetStats().current_in_flight_prepared_scenes, 0u);
    }

    EXPECT_EQ(glGetError(), static_cast<GLenum>(GL_NO_ERROR));

    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceLoader::RemoveResourceFormatLoader(mesh_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    egl_ctx.Shutdown();
}

} // namespace
