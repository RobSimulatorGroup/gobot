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
        EXPECT_EQ(total_processed, targets.size());
        EXPECT_EQ(service.GetStats().gpu_renders_completed, targets.size());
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

} // namespace
