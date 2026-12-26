/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "gobot/scene/asset_thumbnail_cache.hpp"

namespace {

using namespace gobot;

struct TempDirPair {
    std::filesystem::path project_root;
    std::filesystem::path cache_root;

    explicit TempDirPair(const std::string& name) {
        const auto base = std::filesystem::temp_directory_path() / name;
        std::error_code ec;
        std::filesystem::remove_all(base, ec);
        project_root = base / "project";
        cache_root = base / "thumb_cache";
        std::filesystem::create_directories(project_root, ec);
        std::filesystem::create_directories(cache_root, ec);
        EXPECT_FALSE(ec);
    }

    ~TempDirPair() {
        std::error_code ec;
        std::filesystem::remove_all(project_root.parent_path(), ec);
    }

    std::filesystem::path WriteProjectFile(const std::string& rel, const std::string& content) const {
        const std::filesystem::path full = project_root / rel;
        std::filesystem::create_directories(full.parent_path());
        std::ofstream ofs(full, std::ios::binary | std::ios::trunc);
        EXPECT_TRUE(ofs.is_open()) << "Failed to write " << full;
        ofs << content;
        ofs.flush();
        return full;
    }

    std::set<std::string> ListProjectTree() const {
        std::set<std::string> files;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(project_root)) {
            files.insert(entry.path().lexically_relative(project_root).generic_string());
        }
        return files;
    }
};

ThumbnailPixelBuffer MakeSolidRgbBuffer(int w, int h, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    ThumbnailPixelBuffer buf;
    buf.width = w;
    buf.height = h;
    buf.channels = 3;
    buf.pixels.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u);
    for (int i = 0; i < w * h; ++i) {
        buf.pixels[static_cast<std::size_t>(i) * 3u + 0u] = r;
        buf.pixels[static_cast<std::size_t>(i) * 3u + 1u] = g;
        buf.pixels[static_cast<std::size_t>(i) * 3u + 2u] = b;
    }
    return buf;
}

std::string MakeToolSceneWithMeshRef() {
    return R"JSON({
  "__META_TYPE__": "SCENE",
  "__VERSION__": 1,
  "__EXT_RESOURCES__": [
    {"__ID__": "mesh1", "__PATH__": "res://meshes/palm.obj", "__TYPE__": "Mesh"}
  ],
  "__NODES__": [
    {"name": "ToolRoot", "type": "Robot3D", "parent": -1, "properties": {}},
    {"name": "palm_link", "type": "Link3D", "parent": 0, "properties": {}},
    {"name": "palm_mesh", "type": "MeshInstance3D", "parent": 1, "properties": {"mesh": "ExtResource(mesh1)"}}
  ]
})JSON";
}

std::string MakeWorkstationSceneReferencingTool() {
    return R"JSON({
  "__META_TYPE__": "SCENE",
  "__VERSION__": 1,
  "__EXT_RESOURCES__": [
    {"__ID__": "tool1", "__PATH__": "res://tools/gripper.jscn", "__TYPE__": "PackedScene"}
  ],
  "__NODES__": [
    {"name": "Workstation", "type": "Node3D", "parent": -1, "properties": {}},
    {"name": "ToolInst", "parent": 0, "instance": "ExtResource(tool1)"}
  ]
})JSON";
}

TEST(TestAssetThumbnailCache, EveryRenderConfigVersionFieldInvalidatesCacheKey) {
    TempDirPair dirs("gobot_s246b1_render_config_key");
    dirs.WriteProjectFile("meshes/palm.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    dirs.WriteProjectFile("tools/gripper.jscn", MakeToolSceneWithMeshRef());

    AssetThumbnailKeyEngine engine;
    const ThumbnailRenderConfig base_cfg;
    std::string base_key;
    std::string err;
    ASSERT_TRUE(engine.ComputeCacheKey(
            dirs.project_root.string(), "res://tools/gripper.jscn",
            AssetFileKind::SceneJscn, base_cfg, &base_key, nullptr, &err))
            << err;
    ASSERT_EQ(base_key.size(), 64u);

    // Changing any single one of the 5 render configuration dimensions MUST produce a different key.
    auto check_distinct = [&](ThumbnailRenderConfig mutated, const char* label) {
        std::string key;
        ASSERT_TRUE(engine.ComputeCacheKey(
                dirs.project_root.string(), "res://tools/gripper.jscn",
                AssetFileKind::SceneJscn, mutated, &key, nullptr, &err))
                << label << ": " << err;
        EXPECT_NE(key, base_key) << "Cache key failed to change when mutating " << label;
    };

    {
        auto c = base_cfg;
        c.renderer_version = 2;
        check_distinct(c, "renderer_version");
    }
    {
        auto c = base_cfg;
        c.resolution_px = 256;
        check_distinct(c, "resolution_px");
    }
    {
        auto c = base_cfg;
        c.camera_framing_policy = "front_elevated_v2";
        check_distinct(c, "camera_framing_policy");
    }
    {
        auto c = base_cfg;
        c.lighting_background_preset = "studio_high_contrast_v2";
        check_distinct(c, "lighting_background_preset");
    }
    {
        auto c = base_cfg;
        c.material_render_mode = "unlit_clay_v2";
        check_distinct(c, "material_render_mode");
    }
}

TEST(TestAssetThumbnailCache, TransitiveDependencyChangeInvalidatesChildAndParentScenes) {
    TempDirPair dirs("gobot_s246b1_transitive_invalidation");
    dirs.WriteProjectFile("meshes/palm.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    dirs.WriteProjectFile("tools/gripper.jscn", MakeToolSceneWithMeshRef());
    dirs.WriteProjectFile("workstation.jscn", MakeWorkstationSceneReferencingTool());

    AssetThumbnailKeyEngine engine;
    const ThumbnailRenderConfig cfg;

    std::string tool_key_v1;
    std::string cell_key_v1;
    std::size_t cell_deps = 0;
    ASSERT_TRUE(engine.ComputeCacheKey(
            dirs.project_root.string(), "res://tools/gripper.jscn",
            AssetFileKind::SceneJscn, cfg, &tool_key_v1));
    ASSERT_TRUE(engine.ComputeCacheKey(
            dirs.project_root.string(), "res://workstation.jscn",
            AssetFileKind::SceneJscn, cfg, &cell_key_v1, &cell_deps));
    EXPECT_GE(cell_deps, 3u);  // workstation.jscn + gripper.jscn + palm.obj

    // Mutate leaf external mesh -> BOTH tool and parent workstation cache keys MUST invalidate!
    dirs.WriteProjectFile("meshes/palm.obj", "v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n");
    std::string tool_key_v2;
    std::string cell_key_v2;
    ASSERT_TRUE(engine.ComputeCacheKey(
            dirs.project_root.string(), "res://tools/gripper.jscn",
            AssetFileKind::SceneJscn, cfg, &tool_key_v2));
    ASSERT_TRUE(engine.ComputeCacheKey(
            dirs.project_root.string(), "res://workstation.jscn",
            AssetFileKind::SceneJscn, cfg, &cell_key_v2));
    EXPECT_NE(tool_key_v2, tool_key_v1);
    EXPECT_NE(cell_key_v2, cell_key_v1);

    // Mutate sub-scene directly -> parent workstation cache key MUST invalidate again!
    dirs.WriteProjectFile("tools/gripper.jscn", MakeToolSceneWithMeshRef() + "\n");
    std::string cell_key_v3;
    ASSERT_TRUE(engine.ComputeCacheKey(
            dirs.project_root.string(), "res://workstation.jscn",
            AssetFileKind::SceneJscn, cfg, &cell_key_v3));
    EXPECT_NE(cell_key_v3, cell_key_v2);
}

TEST(TestAssetThumbnailCache, AtomicPngCachePersistenceLruEvictionAndZeroSourceProjectWrites) {
    TempDirPair dirs("gobot_s246b1_disk_cache_lru");
    dirs.WriteProjectFile("meshes/palm.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    dirs.WriteProjectFile("tools/gripper.jscn", MakeToolSceneWithMeshRef());
    const std::set<std::string> project_files_before = dirs.ListProjectTree();

    ThumbnailDiskCacheOptions opts;
    opts.cache_root_dir = dirs.cache_root.string();
    opts.max_disk_entries = 2u;
    opts.max_disk_bytes = 1024u * 1024u;
    AssetThumbnailDiskCache cache(opts);

    const std::string key_a(64, 'a');
    const std::string key_b(64, 'b');
    const std::string key_c(64, 'c');

    const auto buf_a = MakeSolidRgbBuffer(32, 32, 220, 40, 20);
    const auto buf_b = MakeSolidRgbBuffer(32, 32, 20, 200, 60);
    const auto buf_c = MakeSolidRgbBuffer(32, 32, 30, 80, 240);

    std::string err;
    ASSERT_TRUE(cache.StoreAtomic(key_a, buf_a, &err)) << err;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    ASSERT_TRUE(cache.StoreAtomic(key_b, buf_b, &err)) << err;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));

    // Round-trip PNG decode matches stored pixels identically!
    ThumbnailPixelBuffer loaded_a;
    ASSERT_TRUE(cache.TryLoad(key_a, &loaded_a, &err)) << err;
    EXPECT_EQ(loaded_a.width, 32);
    EXPECT_EQ(loaded_a.height, 32);
    EXPECT_EQ(loaded_a.channels, 3);
    EXPECT_EQ(loaded_a.pixels, buf_a.pixels);

    // Storing key_c with max_disk_entries=2 must evict oldest (key_b because key_a was just loaded & touched,
    // or at least keep total entries <= 2 and retain key_c!).
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    ASSERT_TRUE(cache.StoreAtomic(key_c, buf_c, &err)) << err;

    std::size_t png_count = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dirs.cache_root)) {
        if (entry.is_regular_file() && entry.path().extension() == ".png") {
            ++png_count;
        }
    }
    EXPECT_LE(png_count, 2u);
    ThumbnailPixelBuffer loaded_c;
    ASSERT_TRUE(cache.TryLoad(key_c, &loaded_c));
    EXPECT_EQ(loaded_c.pixels, buf_c.pixels);

    // Strict constraint: ZERO files created or modified inside the source project directory!
    EXPECT_EQ(dirs.ListProjectTree(), project_files_before);
}

TEST(TestAssetThumbnailCache, AsyncWorkerVisiblePriorityStaleEpochCancellationAndCacheHitRoundTrip) {
    TempDirPair dirs("gobot_s246b1_worker_queue");
    dirs.WriteProjectFile("meshes/palm.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    dirs.WriteProjectFile("tools/gripper.jscn", MakeToolSceneWithMeshRef());
    dirs.WriteProjectFile("workstation.jscn", MakeWorkstationSceneReferencingTool());

    ThumbnailDiskCacheOptions cache_opts;
    cache_opts.cache_root_dir = dirs.cache_root.string();
    AssetThumbnailCacheWorker worker(cache_opts);

    // Submit stale epoch 1 prefetch + current epoch 2 visible request, then cancel epoch < 2.
    ThumbnailLookupRequest stale_req;
    stale_req.project_root = dirs.project_root.string();
    stale_req.res_path = "res://workstation.jscn";
    stale_req.file_kind = AssetFileKind::SceneJscn;
    stale_req.priority = ThumbnailPriority::Prefetch;
    stale_req.request_epoch = 1;

    ThumbnailLookupRequest live_req;
    live_req.project_root = dirs.project_root.string();
    live_req.res_path = "res://tools/gripper.jscn";
    live_req.file_kind = AssetFileKind::SceneJscn;
    live_req.priority = ThumbnailPriority::Visible;
    live_req.request_epoch = 2;

    worker.CancelStaleRequests(2);
    worker.RequestLookup(stale_req);  // Immediately rejected as stale
    worker.RequestLookup(live_req);

    ASSERT_TRUE(worker.WaitForIdleForTesting());
    const auto events1 = worker.PollCompletedEvents();
    ASSERT_EQ(events1.size(), 1u);
    EXPECT_EQ(events1[0].kind, ThumbnailCacheEventKind::DiskCacheMiss);
    EXPECT_EQ(events1[0].res_path, "res://tools/gripper.jscn");
    ASSERT_EQ(events1[0].cache_key.size(), 64u);

    // Persist rendered pixels via background store queue, then re-request -> DiskCacheHit!
    const auto rendered = MakeSolidRgbBuffer(64, 64, 15, 160, 210);
    worker.EnqueueDiskStore(events1[0].cache_key, rendered);
    ASSERT_TRUE(worker.WaitForIdleForTesting());
    const auto store_events = worker.PollCompletedEvents();
    ASSERT_EQ(store_events.size(), 1u);
    EXPECT_EQ(store_events[0].kind, ThumbnailCacheEventKind::DiskStoreCompleted);
    EXPECT_TRUE(store_events[0].ok);

    worker.RequestLookup(live_req);
    ASSERT_TRUE(worker.WaitForIdleForTesting());
    const auto hit_events = worker.PollCompletedEvents();
    ASSERT_EQ(hit_events.size(), 1u);
    EXPECT_EQ(hit_events[0].kind, ThumbnailCacheEventKind::DiskCacheHit);
    EXPECT_EQ(hit_events[0].pixels.pixels, rendered.pixels);

    const auto stats = worker.GetStats();
    EXPECT_EQ(stats.cache_misses, 1u);
    EXPECT_EQ(stats.cache_hits, 1u);
    EXPECT_EQ(stats.disk_stores, 1u);
    EXPECT_GE(stats.cancelled_requests, 1u);
}

TEST(TestAssetThumbnailCache, StrictOwnershipPreservesNonOwnedPngsWrongShardsNestedDirsAndSymlinks) {
    TempDirPair dirs("gobot_s246b1_strict_ownership_guard");
    const std::filesystem::path external_dir = dirs.project_root.parent_path() / "external_user_images";
    std::filesystem::create_directories(external_dir);

    auto write_raw = [](const std::filesystem::path& p, const std::string& content) {
        std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.is_open()) << "Failed to write " << p;
        ofs << content;
        ofs.flush();
    };

    const std::string key_a(64, 'a');
    const std::string key_b(64, 'b');
    const std::string key_c(64, 'c');
    const std::string key_d(64, 'd');
    const std::string key_e(64, 'e');

    // Non-owned files placed inside cache_root_dir (simulating user-configured directory with existing PNGs):
    const auto root_user_png = dirs.cache_root / "vacation_photo.png";
    const auto shard_user_png = dirs.cache_root / "aa" / "diagram.png";
    const auto nested_png = dirs.cache_root / "aa" / "nested" / (key_a + ".png");
    const auto wrong_shard_png = dirs.cache_root / "aa" / (key_b + ".png");
    const auto uppercase_png = dirs.cache_root / "aa" / (std::string(64, 'A') + ".png");
    const auto short_hex_png = dirs.cache_root / "aa" / "aabbcc.png";
    const auto ext_dir_target_png = external_dir / (key_d + ".png");
    const auto ext_file_target_png = external_dir / "precious_user.png";

    write_raw(root_user_png, "user-root-png");
    write_raw(shard_user_png, "user-shard-png");
    write_raw(nested_png, "user-nested-png");
    write_raw(wrong_shard_png, "user-wrong-shard-png");
    write_raw(uppercase_png, "user-upper-png");
    write_raw(short_hex_png, "user-short-png");
    write_raw(ext_dir_target_png, "user-symlink-dir-target");
    write_raw(ext_file_target_png, "user-symlink-file-target");

    // Symlink shard directory (dd -> external_dir) and symlink file inside real shard (ee/<key_e>.png -> external file).
    std::error_code sym_ec;
    const auto symlink_shard_dir = dirs.cache_root / "dd";
    std::filesystem::create_directory_symlink(external_dir, symlink_shard_dir, sym_ec);
    const bool dir_symlink_supported = !sym_ec;

    std::filesystem::create_directories(dirs.cache_root / "ee");
    const auto symlink_entry_file = dirs.cache_root / "ee" / (key_e + ".png");
    std::filesystem::create_symlink(ext_file_target_png, symlink_entry_file, sym_ec);
    const bool file_symlink_supported = !sym_ec;

    ThumbnailDiskCacheOptions opts;
    opts.cache_root_dir = dirs.cache_root.string();
    opts.max_disk_entries = 1u;  // Aggressive LRU eviction on every StoreAtomic
    opts.max_disk_bytes = 1024u * 1024u;
    AssetThumbnailDiskCache cache(opts);

    // Ownership predicate must reject every non-owned layout and accept only canonical owned entries.
    EXPECT_FALSE(cache.IsOwnedCacheEntryPath(root_user_png));
    EXPECT_FALSE(cache.IsOwnedCacheEntryPath(shard_user_png));
    EXPECT_FALSE(cache.IsOwnedCacheEntryPath(nested_png));
    EXPECT_FALSE(cache.IsOwnedCacheEntryPath(wrong_shard_png));
    EXPECT_FALSE(cache.IsOwnedCacheEntryPath(uppercase_png));
    EXPECT_FALSE(cache.IsOwnedCacheEntryPath(short_hex_png));
    if (dir_symlink_supported) {
        EXPECT_FALSE(cache.IsOwnedCacheEntryPath(symlink_shard_dir / (key_d + ".png")));
    }
    if (file_symlink_supported) {
        EXPECT_FALSE(cache.IsOwnedCacheEntryPath(symlink_entry_file));
    }

    // Store owned thumbnails -> triggers automatic LRU eviction; also run manual EnforceBudget() & ClearAll().
    const auto buf_a = MakeSolidRgbBuffer(16, 16, 200, 10, 10);
    const auto buf_b = MakeSolidRgbBuffer(16, 16, 10, 200, 10);
    const auto buf_c = MakeSolidRgbBuffer(16, 16, 10, 10, 200);
    std::string err;
    ASSERT_TRUE(cache.StoreAtomic(key_a, buf_a, &err)) << err;
    EXPECT_TRUE(cache.IsOwnedCacheEntryPath(cache.GetEntryFilePath(key_a)));
    ASSERT_TRUE(cache.StoreAtomic(key_b, buf_b, &err)) << err;
    ASSERT_TRUE(cache.StoreAtomic(key_c, buf_c, &err)) << err;

    // Symlink shard & symlink entry must be rejected by StoreAtomic and TryLoad without touching targets.
    if (dir_symlink_supported) {
        EXPECT_FALSE(cache.StoreAtomic(key_d, buf_a, &err));
        ThumbnailPixelBuffer dummy;
        EXPECT_FALSE(cache.TryLoad(key_d, &dummy));
    }
    if (file_symlink_supported) {
        EXPECT_FALSE(cache.StoreAtomic(key_e, buf_a, &err));
        ThumbnailPixelBuffer dummy;
        EXPECT_FALSE(cache.TryLoad(key_e, &dummy));
    }

    // Manual budget enforcement and ClearAll() must only remove owned cache entries.
    cache.EnforceBudget();
    cache.ClearAll();

    EXPECT_FALSE(std::filesystem::exists(cache.GetEntryFilePath(key_a)));
    EXPECT_FALSE(std::filesystem::exists(cache.GetEntryFilePath(key_b)));
    EXPECT_FALSE(std::filesystem::exists(cache.GetEntryFilePath(key_c)));

    // Every single non-owned PNG and symlink target MUST survive untouched!
    EXPECT_TRUE(std::filesystem::exists(root_user_png));
    EXPECT_TRUE(std::filesystem::exists(shard_user_png));
    EXPECT_TRUE(std::filesystem::exists(nested_png));
    EXPECT_TRUE(std::filesystem::exists(wrong_shard_png));
    EXPECT_TRUE(std::filesystem::exists(uppercase_png));
    EXPECT_TRUE(std::filesystem::exists(short_hex_png));
    EXPECT_TRUE(std::filesystem::exists(ext_dir_target_png));
    EXPECT_TRUE(std::filesystem::exists(ext_file_target_png));
    if (dir_symlink_supported) {
        EXPECT_TRUE(std::filesystem::is_symlink(symlink_shard_dir));
    }
    if (file_symlink_supported) {
        EXPECT_TRUE(std::filesystem::is_symlink(symlink_entry_file));
    }
}

TEST(TestAssetThumbnailCache, IncrementalIndexAvoidsPerWriteScansSupportsBatchEvictionAndReconciles) {
    TempDirPair dirs("gobot_s246b1_incremental_index_scaling");
    auto make_key = [](std::size_t idx) {
        std::ostringstream oss;
        oss << std::hex << std::setfill('0') << std::setw(64) << idx;
        return oss.str();
    };
    const auto tiny_buf = MakeSolidRgbBuffer(8, 8, 90, 120, 150);

    // Phase 1: Batch generation under capacity must NOT trigger O(N^2) full directory scans!
    {
        ThumbnailDiskCacheOptions opts;
        opts.cache_root_dir = (dirs.cache_root / "scale").string();
        opts.max_disk_entries = 1000u;
        opts.max_disk_bytes = 64u * 1024u * 1024u;
        opts.eviction_target_ratio = 0.85;
        opts.reconcile_write_interval = 4096u;
        opts.reconcile_interval_ms = 600000u;
        AssetThumbnailDiskCache cache(opts);

        for (std::size_t i = 1; i <= 400; ++i) {
            ASSERT_TRUE(cache.StoreAtomic(make_key(i), tiny_buf));
        }
        const auto st1 = cache.GetStats();
        EXPECT_EQ(st1.full_scans, 1u) << "Expected single startup scan, not per-write rescans.";
        EXPECT_EQ(st1.indexed_entries, 400u);
        EXPECT_EQ(st1.evictions, 0u);
        EXPECT_GT(st1.indexed_bytes, 0u);

        // Phase 2: Exceeding cap triggers watermark batch eviction (evicting down to ~85% headroom in one pass).
        for (std::size_t i = 401; i <= 1005; ++i) {
            ASSERT_TRUE(cache.StoreAtomic(make_key(i), tiny_buf));
        }
        const auto st2 = cache.GetStats();
        EXPECT_EQ(st2.full_scans, 1u);
        EXPECT_LE(st2.indexed_entries, 1000u);
        EXPECT_GE(st2.evictions, 100u);  // Batch eviction cleared ~150 entries at once!
    }

    // Phase 3: Periodic reconciliation detects external deletions without manual intervention.
    {
        ThumbnailDiskCacheOptions opts;
        opts.cache_root_dir = (dirs.cache_root / "reconcile").string();
        opts.max_disk_entries = 100u;
        opts.max_disk_bytes = 16u * 1024u * 1024u;
        opts.reconcile_write_interval = 4u;
        opts.reconcile_interval_ms = 600000u;
        AssetThumbnailDiskCache cache(opts);

        for (std::size_t i = 1; i <= 6; ++i) {
            ASSERT_TRUE(cache.StoreAtomic(make_key(i), tiny_buf));
        }
        const std::uint64_t scans_before = cache.GetStats().full_scans;
        ASSERT_EQ(cache.GetStats().indexed_entries, 6u);

        // Externally delete 3 owned cache files behind the cache's back.
        for (std::size_t i = 1; i <= 3; ++i) {
            std::error_code ec;
            ASSERT_TRUE(std::filesystem::remove(cache.GetEntryFilePath(make_key(i)), ec));
        }

        // Writing reconcile_write_interval more entries triggers periodic reconciliation!
        for (std::size_t i = 7; i <= 10; ++i) {
            ASSERT_TRUE(cache.StoreAtomic(make_key(i), tiny_buf));
        }
        const auto st_after = cache.GetStats();
        EXPECT_GT(st_after.full_scans, scans_before);
        EXPECT_EQ(st_after.indexed_entries, 7u);  // 10 written - 3 externally deleted
    }
}

} // namespace
