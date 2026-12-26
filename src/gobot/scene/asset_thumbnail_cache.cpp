/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/asset_thumbnail_cache.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include <stb_image.h>
#include <stb_image_write.h>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/scene_document_migration.hpp"
#include "gobot/core/sha256.hpp"
#include "gobot/core/types.hpp"
#include "gobot/scene/scene_descriptor.hpp"

namespace gobot {
namespace {

std::string ToLowerAscii(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (unsigned char c : input) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string TrimAscii(std::string_view input) {
    std::size_t start = 0;
    while (start < input.size() && std::isspace(static_cast<unsigned char>(input[start]))) {
        ++start;
    }
    std::size_t end = input.size();
    while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1]))) {
        --end;
    }
    return std::string(input.substr(start, end - start));
}

bool IsLowerHexChar(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

bool IsValidShardDirName(std::string_view shard) noexcept {
    return shard.size() == 2u && IsLowerHexChar(shard[0]) && IsLowerHexChar(shard[1]);
}

bool IsCanonicalLowerSha256Hex(std::string_view key) noexcept {
    if (key.size() != 64u) return false;
    for (char c : key) {
        if (!IsLowerHexChar(c)) return false;
    }
    return true;
}

bool ParseOwnedCacheRelativePath(
        const std::filesystem::path& rel_path,
        std::string* out_shard,
        std::string* out_cache_key) {
    if (rel_path.empty() || rel_path.is_absolute()) {
        return false;
    }
    std::vector<std::string> parts;
    for (const auto& comp : rel_path) {
        parts.push_back(comp.string());
        if (parts.size() > 2u) {
            return false;
        }
    }
    if (parts.size() != 2u) {
        return false;
    }
    const std::string& shard = parts[0];
    const std::string& filename = parts[1];
    if (!IsValidShardDirName(shard)) {
        return false;
    }
    if (filename.size() != 68u) {
        return false;
    }
    const std::string_view name_sv(filename);
    if (name_sv.substr(64u) != ".png") {
        return false;
    }
    const std::string_view digest = name_sv.substr(0u, 64u);
    if (!IsCanonicalLowerSha256Hex(digest)) {
        return false;
    }
    if (digest[0] != shard[0] || digest[1] != shard[1]) {
        return false;
    }
    if (out_shard != nullptr) {
        *out_shard = shard;
    }
    if (out_cache_key != nullptr) {
        *out_cache_key = std::string(digest);
    }
    return true;
}

std::int64_t FileTimeToUnixNs(const std::filesystem::file_time_type& ft) {
    return static_cast<std::int64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count());
}

bool ReadWholeBinaryFile(const std::filesystem::path& path,
                         std::string* out_bytes,
                         std::string* out_error) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_error) *out_error = "Failed to open file '" + path.string() + "'.";
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        if (out_error) *out_error = "I/O error reading file '" + path.string() + "'.";
        return false;
    }
    *out_bytes = oss.str();
    return true;
}

void StbWriteVectorCallback(void* context, void* data, int size) {
    if (context == nullptr || data == nullptr || size <= 0) return;
    auto* out = static_cast<std::vector<std::uint8_t>*>(context);
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    out->insert(out->end(), bytes, bytes + size);
}

void CollectObjLocalDependencies(const std::filesystem::path& obj_path,
                                 std::set<std::filesystem::path>* out_paths) {
    std::string obj_text;
    if (!ReadWholeBinaryFile(obj_path, &obj_text, nullptr)) return;
    std::istringstream iss(obj_text);
    std::string line;
    std::vector<std::filesystem::path> mtl_files;
    while (std::getline(iss, line)) {
        const std::string trimmed = TrimAscii(line);
        if (trimmed.rfind("mtllib ", 0) == 0 || trimmed.rfind("mtllib\t", 0) == 0) {
            const std::string rel = TrimAscii(trimmed.substr(7));
            if (!rel.empty()) {
                const std::filesystem::path mtl_path = (obj_path.parent_path() / rel).lexically_normal();
                std::error_code ec;
                if (std::filesystem::is_regular_file(mtl_path, ec)) {
                    out_paths->insert(mtl_path);
                    mtl_files.push_back(mtl_path);
                }
            }
        }
    }
    for (const auto& mtl_path : mtl_files) {
        std::string mtl_text;
        if (!ReadWholeBinaryFile(mtl_path, &mtl_text, nullptr)) continue;
        std::istringstream miss(mtl_text);
        std::string mline;
        while (std::getline(miss, mline)) {
            const std::string trimmed = TrimAscii(mline);
            if (trimmed.rfind("map_", 0) == 0 || trimmed.rfind("bump ", 0) == 0 ||
                trimmed.rfind("norm ", 0) == 0) {
                const std::size_t last_ws = trimmed.find_last_of(" \t");
                if (last_ws != std::string::npos && last_ws + 1 < trimmed.size()) {
                    const std::string rel = trimmed.substr(last_ws + 1);
                    const std::filesystem::path tex_path = (mtl_path.parent_path() / rel).lexically_normal();
                    std::error_code ec;
                    if (std::filesystem::is_regular_file(tex_path, ec)) {
                        out_paths->insert(tex_path);
                    }
                }
            }
        }
    }
}

void CollectGltfLocalDependencies(const std::filesystem::path& gltf_path,
                                  std::set<std::filesystem::path>* out_paths) {
    std::string text;
    if (!ReadWholeBinaryFile(gltf_path, &text, nullptr)) return;
    Json doc;
    try {
        doc = Json::parse(text);
    } catch (...) {
        return;
    }
    if (!doc.is_object()) return;
    auto scan_uri_array = [&](const char* key) {
        if (!doc.contains(key) || !doc[key].is_array()) return;
        for (const auto& item : doc[key]) {
            if (!item.is_object() || !item.contains("uri") || !item["uri"].is_string()) continue;
            const std::string uri = item["uri"].get<std::string>();
            if (uri.empty() || uri.rfind("data:", 0) == 0) continue;
            const std::filesystem::path dep = (gltf_path.parent_path() / uri).lexically_normal();
            std::error_code ec;
            if (std::filesystem::is_regular_file(dep, ec)) {
                out_paths->insert(dep);
            }
        }
    };
    scan_uri_array("buffers");
    scan_uri_array("images");
}

void CollectXmlMeshDependencies(const std::filesystem::path& xml_path,
                                std::set<std::filesystem::path>* out_paths) {
    std::string text;
    if (!ReadWholeBinaryFile(xml_path, &text, nullptr)) return;
    for (const std::string_view attr : {std::string_view("filename=\""), std::string_view("file=\"")}) {
        std::size_t pos = 0;
        while ((pos = text.find(attr, pos)) != std::string::npos) {
            pos += attr.size();
            const std::size_t close = text.find('"', pos);
            if (close == std::string::npos) break;
            std::string ref = text.substr(pos, close - pos);
            pos = close + 1;
            if (ref.empty() || ref.rfind("package://", 0) == 0) continue;
            if (ref.rfind("file://", 0) == 0) ref = ref.substr(7);
            const std::filesystem::path candidate =
                    std::filesystem::path(ref).is_absolute()
                            ? std::filesystem::path(ref)
                            : (xml_path.parent_path() / ref).lexically_normal();
            std::error_code ec;
            if (std::filesystem::is_regular_file(candidate, ec)) {
                out_paths->insert(candidate);
            }
        }
    }
}

void CollectJresExternalDependencies(const std::filesystem::path& jres_path,
                                     const std::string& res_path,
                                     const ProjectSettings& settings,
                                     std::set<std::filesystem::path>* out_paths) {
    std::string text;
    if (!ReadWholeBinaryFile(jres_path, &text, nullptr)) return;
    Json doc;
    try {
        doc = Json::parse(text);
    } catch (...) {
        return;
    }
    std::vector<SceneDocumentExternalResourceEntry> entries;
    if (!ParseSceneDocumentExternalResources(doc, res_path, &entries, nullptr)) return;
    for (const auto& ext : entries) {
        const std::string p = ext.resolved_path.empty() ? ext.raw_path : ext.resolved_path;
        if (p.empty()) continue;
        const std::filesystem::path fs_path(settings.GlobalizePath(p));
        std::error_code ec;
        if (std::filesystem::is_regular_file(fs_path, ec)) {
            out_paths->insert(fs_path.lexically_normal());
        }
    }
}

std::string MakeTempSuffix() {
    static std::atomic<std::uint64_t> counter{0};
    const auto ticks = static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
    const auto tid = static_cast<std::uint64_t>(
            std::hash<std::thread::id>{}(std::this_thread::get_id()));
    const std::uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream oss;
    oss << std::hex << ticks << "_" << tid << "_" << seq;
    return oss.str();
}

} // namespace

std::uint32_t ThumbnailRenderConfig::ClampedResolutionPx() const noexcept {
    return std::clamp<std::uint32_t>(resolution_px, 32u, 1024u);
}

std::string ThumbnailRenderConfig::CanonicalDigestInput() const {
    std::ostringstream oss;
    oss << "renderer_version=" << renderer_version
        << "\nresolution_px=" << ClampedResolutionPx()
        << "\ncamera_framing_policy=" << camera_framing_policy
        << "\nlighting_background_preset=" << lighting_background_preset
        << "\nmaterial_render_mode=" << material_render_mode;
    return oss.str();
}

bool EncodeThumbnailPng(
        const ThumbnailPixelBuffer& buffer,
        std::vector<std::uint8_t>* out_png_bytes,
        std::string* out_error) {
    if (out_png_bytes == nullptr) {
        if (out_error) *out_error = "Output PNG byte vector must not be null.";
        return false;
    }
    out_png_bytes->clear();
    if (!buffer.IsValid()) {
        if (out_error) *out_error = "Invalid thumbnail pixel buffer for PNG encoding.";
        return false;
    }
    const int stride = buffer.width * buffer.channels;
    const int ok = stbi_write_png_to_func(
            &StbWriteVectorCallback,
            out_png_bytes,
            buffer.width,
            buffer.height,
            buffer.channels,
            buffer.pixels.data(),
            stride);
    if (ok == 0 || out_png_bytes->empty()) {
        out_png_bytes->clear();
        if (out_error) *out_error = "stb_image_write failed to encode thumbnail PNG.";
        return false;
    }
    return true;
}

bool DecodeThumbnailPng(
        std::span<const std::uint8_t> png_bytes,
        ThumbnailPixelBuffer* out_buffer,
        std::string* out_error) {
    if (out_buffer == nullptr) {
        if (out_error) *out_error = "Output thumbnail pixel buffer must not be null.";
        return false;
    }
    *out_buffer = {};
    if (png_bytes.empty()) {
        if (out_error) *out_error = "PNG byte buffer is empty.";
        return false;
    }
    int w = 0;
    int h = 0;
    int comp = 0;
    stbi_uc* decoded = stbi_load_from_memory(
            png_bytes.data(), static_cast<int>(png_bytes.size()), &w, &h, &comp, 0);
    if (decoded == nullptr || w <= 0 || h <= 0 || (comp != 3 && comp != 4)) {
        if (decoded != nullptr) stbi_image_free(decoded);
        if (out_error) {
            const char* reason = stbi_failure_reason();
            *out_error = std::string("Failed to decode thumbnail PNG: ") +
                         (reason != nullptr ? reason : "invalid dimensions/channels");
        }
        return false;
    }
    const std::size_t total_bytes =
            static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * static_cast<std::size_t>(comp);
    out_buffer->width = w;
    out_buffer->height = h;
    out_buffer->channels = comp;
    out_buffer->pixels.assign(decoded, decoded + total_bytes);
    stbi_image_free(decoded);
    return true;
}

std::string ResolveDefaultThumbnailCacheDir() {
    if (const char* override_dir = std::getenv("GOBOT_THUMBNAIL_CACHE_DIR");
        override_dir != nullptr && override_dir[0] != '\0') {
        return std::string(override_dir);
    }
#ifdef _WIN32
    if (const char* local_app_data = std::getenv("LOCALAPPDATA");
        local_app_data != nullptr && local_app_data[0] != '\0') {
        return (std::filesystem::path(local_app_data) / "gobot" / "cache" / "thumbnails" / "v1").string();
    }
#else
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return (std::filesystem::path(home) / ".gobot" / "cache" / "thumbnails" / "v1").string();
    }
#endif
    return (std::filesystem::temp_directory_path() / "gobot_cache" / "thumbnails" / "v1").string();
}

void AssetThumbnailKeyEngine::ClearMemoizationCache() {
    std::lock_guard<std::mutex> lock(memo_mutex_);
    file_hash_memo_.clear();
}

bool AssetThumbnailKeyEngine::HashFileMemoized(
        const std::string& abs_path,
        std::string* out_sha256,
        std::string* out_error) {
    std::error_code ec;
    const std::filesystem::path p(abs_path);
    const std::uint64_t size = std::filesystem::file_size(p, ec);
    if (ec) {
        if (out_error) *out_error = "Failed to stat file '" + abs_path + "': " + ec.message();
        return false;
    }
    const auto ftime = std::filesystem::last_write_time(p, ec);
    if (ec) {
        if (out_error) *out_error = "Failed to read mtime for '" + abs_path + "': " + ec.message();
        return false;
    }
    const std::int64_t mtime_ns = FileTimeToUnixNs(ftime);

    {
        std::lock_guard<std::mutex> lock(memo_mutex_);
        const auto it = file_hash_memo_.find(abs_path);
        if (it != file_hash_memo_.end() &&
            it->second.size_bytes == size &&
            it->second.mtime_ns == mtime_ns) {
            *out_sha256 = it->second.sha256_hex;
            return true;
        }
    }

    std::string bytes;
    if (!ReadWholeBinaryFile(p, &bytes, out_error)) {
        return false;
    }
    const std::string hex = Sha256Hex(bytes);
    {
        std::lock_guard<std::mutex> lock(memo_mutex_);
        file_hash_memo_[abs_path] = FileHashMemo{size, mtime_ns, hex};
    }
    *out_sha256 = hex;
    return true;
}

bool AssetThumbnailKeyEngine::ComputeCacheKey(
        const std::string& project_root,
        const std::string& res_path,
        AssetFileKind file_kind,
        const ThumbnailRenderConfig& render_config,
        std::string* out_cache_key,
        std::size_t* out_dependency_count,
        std::string* out_error) {
    if (out_cache_key == nullptr) {
        if (out_error) *out_error = "Output cache key pointer must not be null.";
        return false;
    }
    out_cache_key->clear();
    if (out_dependency_count != nullptr) {
        *out_dependency_count = 0;
    }
    if (project_root.empty() || res_path.empty()) {
        if (out_error) *out_error = "Project root and asset res_path must not be empty.";
        return false;
    }

    const std::string norm_res = ProjectAssetIndex::NormalizeResPath(res_path);

    // Isolate res:// resolution per worker thread via ProjectSettings::Scope.
    ProjectSettings local_settings(/*register_singleton=*/false);
    if (!local_settings.SetProjectPath(project_root)) {
        if (out_error) *out_error = "Failed to initialize ProjectSettings for '" + project_root + "'.";
        return false;
    }
    ProjectSettings::Scope settings_scope(&local_settings);

    const std::filesystem::path abs_asset =
            std::filesystem::path(local_settings.GlobalizePath(norm_res)).lexically_normal();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(abs_asset, ec)) {
        if (out_error) *out_error = "Asset file does not exist: " + abs_asset.string();
        return false;
    }

    std::map<std::string, std::string> dep_hashes;
    bool used_scene_closure = false;

    if (file_kind == AssetFileKind::SceneJscn) {
        SceneDependencyClosure closure;
        ReadOnlySceneExportErrorCode closure_code = ReadOnlySceneExportErrorCode::Ok;
        std::string closure_err;
        if (ReadOnlySceneExtractor::CollectSceneDependencyClosure(
                    norm_res, &closure, &closure_code, &closure_err)) {
            used_scene_closure = true;
            for (const auto& sc : closure.referenced_scenes) {
                dep_hashes["scene:" + sc.path] = sc.sha256;
            }
            for (const auto& res : closure.referenced_resources) {
                dep_hashes["res:" + res.path] = res.sha256;
            }
        }
    }

    if (!used_scene_closure) {
        std::string primary_sha;
        if (!HashFileMemoized(abs_asset.string(), &primary_sha, out_error)) {
            return false;
        }
        dep_hashes["self:" + norm_res] = primary_sha;
        if (file_kind == AssetFileKind::SceneJscn) {
            dep_hashes["scene_closure_status"] = "partial_fallback";
        }

        std::set<std::filesystem::path> extra_deps;
        const std::string ext_lower = ToLowerAscii(abs_asset.extension().string());
        if (ext_lower == ".obj") {
            CollectObjLocalDependencies(abs_asset, &extra_deps);
        } else if (ext_lower == ".gltf") {
            CollectGltfLocalDependencies(abs_asset, &extra_deps);
        } else if (file_kind == AssetFileKind::UrdfModel || file_kind == AssetFileKind::MjcfModel ||
                   ext_lower == ".urdf" || ext_lower == ".mjcf" || ext_lower == ".xml") {
            CollectXmlMeshDependencies(abs_asset, &extra_deps);
        } else if (file_kind == AssetFileKind::ResourceJres || ext_lower == ".jres" || ext_lower == ".res") {
            CollectJresExternalDependencies(abs_asset, norm_res, local_settings, &extra_deps);
        }

        for (const auto& dep_path : extra_deps) {
            std::string dep_sha;
            if (HashFileMemoized(dep_path.string(), &dep_sha, nullptr)) {
                const std::string dep_key = local_settings.LocalizePath(dep_path.string());
                dep_hashes["dep:" + dep_key] = dep_sha;
            }
        }
    }

    std::ostringstream key_material;
    key_material << render_config.CanonicalDigestInput() << "\n";
    key_material << "file_kind=" << ToString(file_kind) << "\n";
    for (const auto& [dep_label, dep_sha] : dep_hashes) {
        key_material << dep_label << "=" << dep_sha << "\n";
    }

    *out_cache_key = Sha256Hex(key_material.str());
    if (out_dependency_count != nullptr) {
        *out_dependency_count = dep_hashes.size();
    }
    return true;
}

AssetThumbnailDiskCache::AssetThumbnailDiskCache(ThumbnailDiskCacheOptions options)
        : options_(std::move(options)) {
    cache_root_dir_ = options_.cache_root_dir.empty()
                              ? ResolveDefaultThumbnailCacheDir()
                              : options_.cache_root_dir;
    std::error_code ec;
    const std::filesystem::path norm = std::filesystem::absolute(cache_root_dir_, ec).lexically_normal();
    if (!ec && !norm.empty()) {
        cache_root_dir_ = norm.string();
    }
    cache_root_path_ = std::filesystem::path(cache_root_dir_);
}

bool AssetThumbnailDiskCache::IsValidCacheKey(std::string_view cache_key) noexcept {
    return IsCanonicalLowerSha256Hex(cache_key);
}

bool AssetThumbnailDiskCache::IsOwnedCacheEntryPath(
        const std::filesystem::path& file_path,
        std::string* out_cache_key) const {
    std::lock_guard<std::mutex> lock(io_mutex_);
    return IsOwnedCacheEntryPathLocked(file_path, out_cache_key);
}

bool AssetThumbnailDiskCache::IsOwnedCacheEntryPathLocked(
        const std::filesystem::path& file_path,
        std::string* out_cache_key) const {
    if (cache_root_path_.empty() || file_path.empty()) {
        return false;
    }
    std::error_code ec;
    const std::filesystem::path abs_path =
            file_path.is_absolute()
                    ? file_path.lexically_normal()
                    : std::filesystem::absolute(file_path, ec).lexically_normal();
    if (ec || abs_path.empty()) {
        return false;
    }
    const std::filesystem::path rel = abs_path.lexically_relative(cache_root_path_);
    std::string shard;
    std::string cache_key;
    if (!ParseOwnedCacheRelativePath(rel, &shard, &cache_key)) {
        return false;
    }

    const std::filesystem::path shard_dir = cache_root_path_ / shard;
    const auto shard_st = std::filesystem::symlink_status(shard_dir, ec);
    if (ec || shard_st.type() != std::filesystem::file_type::directory) {
        return false;
    }
    const std::filesystem::path canonical_file = shard_dir / (cache_key + ".png");
    const auto file_st = std::filesystem::symlink_status(canonical_file, ec);
    if (ec || file_st.type() != std::filesystem::file_type::regular) {
        return false;
    }
    if (out_cache_key != nullptr) {
        *out_cache_key = std::move(cache_key);
    }
    return true;
}

std::vector<AssetThumbnailDiskCache::DiskIndexEntry>
AssetThumbnailDiskCache::EnumerateOwnedDiskEntriesLocked() const {
    std::vector<DiskIndexEntry> entries;
    std::error_code ec;
    if (!std::filesystem::is_directory(cache_root_path_, ec)) {
        return entries;
    }
    // Strict non-recursive 2-level enumeration: <cache_root>/<2-hex>/<64-hex>.png.
    // Never traverses symlinks, never enters deeper directories, and shares IsOwnedCacheEntryPathLocked.
    for (const auto& shard_entry : std::filesystem::directory_iterator(
                 cache_root_path_, std::filesystem::directory_options::skip_permission_denied, ec)) {
        if (ec) break;
        std::error_code st_ec;
        const auto shard_st = shard_entry.symlink_status(st_ec);
        if (st_ec || shard_st.type() != std::filesystem::file_type::directory) {
            continue;
        }
        const std::string shard_name = shard_entry.path().filename().string();
        if (!IsValidShardDirName(shard_name)) {
            continue;
        }
        std::error_code inner_ec;
        for (const auto& file_entry : std::filesystem::directory_iterator(
                     shard_entry.path(),
                     std::filesystem::directory_options::skip_permission_denied,
                     inner_ec)) {
            if (inner_ec) break;
            std::string cache_key;
            if (!IsOwnedCacheEntryPathLocked(file_entry.path(), &cache_key)) {
                continue;
            }
            std::error_code meta_ec;
            const std::uint64_t sz = file_entry.file_size(meta_ec);
            if (meta_ec) continue;
            const auto ft = file_entry.last_write_time(meta_ec);
            if (meta_ec) continue;
            entries.push_back(DiskIndexEntry{
                    std::move(cache_key),
                    file_entry.path().lexically_normal(),
                    sz,
                    FileTimeToUnixNs(ft),
            });
        }
    }
    return entries;
}

void AssetThumbnailDiskCache::RebuildIndexFromDiskLocked() {
    auto disk_entries = EnumerateOwnedDiskEntriesLocked();
    // Sort newest first so front = MRU, back = LRU.
    std::sort(disk_entries.begin(), disk_entries.end(),
              [](const DiskIndexEntry& a, const DiskIndexEntry& b) {
                  if (a.mtime_ns != b.mtime_ns) return a.mtime_ns > b.mtime_ns;
                  return a.cache_key < b.cache_key;
              });
    lru_list_.clear();
    lru_map_.clear();
    indexed_bytes_ = 0;
    for (auto& entry : disk_entries) {
        indexed_bytes_ += entry.size_bytes;
        const std::string key = entry.cache_key;
        lru_list_.push_back(std::move(entry));
        lru_map_[key] = std::prev(lru_list_.end());
    }
    index_initialized_ = true;
    writes_since_reconcile_ = 0;
    last_reconcile_time_ = std::chrono::steady_clock::now();
    ++stats_.full_scans;
}

void AssetThumbnailDiskCache::EnsureIndexInitializedLocked() {
    if (!index_initialized_) {
        RebuildIndexFromDiskLocked();
    }
}

void AssetThumbnailDiskCache::MaybePeriodicReconcileLocked() {
    if (!index_initialized_) {
        RebuildIndexFromDiskLocked();
        return;
    }
    const bool due_by_writes =
            options_.reconcile_write_interval > 0 &&
            writes_since_reconcile_ >= options_.reconcile_write_interval;
    bool due_by_time = false;
    if (options_.reconcile_interval_ms > 0) {
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now() - last_reconcile_time_)
                                        .count();
        due_by_time = elapsed_ms >= static_cast<std::int64_t>(options_.reconcile_interval_ms);
    }
    if (due_by_writes || due_by_time) {
        RebuildIndexFromDiskLocked();
    }
}

void AssetThumbnailDiskCache::UpsertIndexEntryLocked(
        const std::string& cache_key,
        const std::filesystem::path& file_path,
        std::uint64_t size_bytes,
        std::int64_t mtime_ns) {
    const auto it = lru_map_.find(cache_key);
    if (it != lru_map_.end()) {
        indexed_bytes_ = (indexed_bytes_ >= it->second->size_bytes)
                                 ? (indexed_bytes_ - it->second->size_bytes)
                                 : 0;
        it->second->file_path = file_path;
        it->second->size_bytes = size_bytes;
        it->second->mtime_ns = mtime_ns;
        indexed_bytes_ += size_bytes;
        if (it->second != lru_list_.begin()) {
            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
        }
        return;
    }
    lru_list_.push_front(DiskIndexEntry{cache_key, file_path, size_bytes, mtime_ns});
    lru_map_[cache_key] = lru_list_.begin();
    indexed_bytes_ += size_bytes;
}

void AssetThumbnailDiskCache::EraseIndexEntryLocked(const std::string& cache_key) {
    const auto it = lru_map_.find(cache_key);
    if (it == lru_map_.end()) {
        return;
    }
    indexed_bytes_ = (indexed_bytes_ >= it->second->size_bytes)
                             ? (indexed_bytes_ - it->second->size_bytes)
                             : 0;
    lru_list_.erase(it->second);
    lru_map_.erase(it);
}

std::size_t AssetThumbnailDiskCache::EvictToLimitsLocked(
        std::size_t target_bytes,
        std::size_t target_entries,
        const std::string& protected_key) {
    std::size_t evicted = 0;
    auto is_within_limits = [&]() -> bool {
        const bool bytes_ok = (target_bytes == 0 || indexed_bytes_ <= target_bytes);
        const bool count_ok = (target_entries == 0 || lru_list_.size() <= target_entries);
        return bytes_ok && count_ok;
    };

    if (is_within_limits()) {
        return 0;
    }

    // Walk from oldest (back) to newest (front), skipping protected_key.
    auto it = lru_list_.end();
    while (it != lru_list_.begin() && !is_within_limits()) {
        --it;
        if (!protected_key.empty() && it->cache_key == protected_key) {
            continue;
        }
        const auto victim_it = it;
        const std::string victim_key = victim_it->cache_key;
        const std::filesystem::path victim_path = victim_it->file_path;
        const std::uint64_t victim_size = victim_it->size_bytes;

        // Re-verify strict cache-file ownership immediately prior to unlinking.
        if (IsOwnedCacheEntryPathLocked(victim_path)) {
            std::error_code rm_ec;
            if (std::filesystem::remove(victim_path, rm_ec) && !rm_ec) {
                ++evicted;
                ++stats_.evictions;
            }
        }
        // Remove from index whether deleted by us or already absent externally.
        indexed_bytes_ = (indexed_bytes_ >= victim_size) ? (indexed_bytes_ - victim_size) : 0;
        lru_map_.erase(victim_key);
        it = lru_list_.erase(victim_it);
    }
    return evicted;
}

std::string AssetThumbnailDiskCache::GetEntryFilePath(std::string_view cache_key) const {
    if (!IsValidCacheKey(cache_key)) {
        return {};
    }
    const std::string shard(cache_key.substr(0, 2));
    return (cache_root_path_ / shard / (std::string(cache_key) + ".png")).string();
}

bool AssetThumbnailDiskCache::TryLoad(
        std::string_view cache_key,
        ThumbnailPixelBuffer* out_buffer,
        std::string* out_error) {
    if (out_buffer == nullptr) {
        if (out_error) *out_error = "Output pixel buffer must not be null.";
        return false;
    }
    const std::string file_path = GetEntryFilePath(cache_key);
    if (file_path.empty()) {
        if (out_error) *out_error = "Invalid thumbnail cache key.";
        return false;
    }

    std::lock_guard<std::mutex> lock(io_mutex_);
    const std::filesystem::path p(file_path);
    if (!IsOwnedCacheEntryPathLocked(p)) {
        ++stats_.misses;
        return false;
    }

    std::string raw_png;
    if (!ReadWholeBinaryFile(p, &raw_png, out_error)) {
        ++stats_.misses;
        return false;
    }

    const std::span<const std::uint8_t> bytes(
            reinterpret_cast<const std::uint8_t*>(raw_png.data()), raw_png.size());
    if (!DecodeThumbnailPng(bytes, out_buffer, out_error)) {
        // Corrupt owned cache entry: unlink safely so it regenerates cleanly next time.
        if (IsOwnedCacheEntryPathLocked(p)) {
            std::error_code rm_ec;
            std::filesystem::remove(p, rm_ec);
        }
        if (index_initialized_) {
            EraseIndexEntryLocked(std::string(cache_key));
        }
        ++stats_.misses;
        return false;
    }

    // Touch mtime for LRU recency (best-effort; never fail cache load if touch fails).
    const auto now_ft = std::filesystem::file_time_type::clock::now();
    std::error_code touch_ec;
    std::filesystem::last_write_time(p, now_ft, touch_ec);
    if (index_initialized_) {
        UpsertIndexEntryLocked(
                std::string(cache_key),
                p.lexically_normal(),
                static_cast<std::uint64_t>(raw_png.size()),
                FileTimeToUnixNs(now_ft));
    }
    ++stats_.hits;
    return true;
}

bool AssetThumbnailDiskCache::StoreAtomic(
        std::string_view cache_key,
        const ThumbnailPixelBuffer& buffer,
        std::string* out_error) {
    const std::string target_str = GetEntryFilePath(cache_key);
    if (target_str.empty()) {
        if (out_error) *out_error = "Invalid thumbnail cache key.";
        return false;
    }
    std::vector<std::uint8_t> png_bytes;
    if (!EncodeThumbnailPng(buffer, &png_bytes, out_error)) {
        return false;
    }

    std::lock_guard<std::mutex> lock(io_mutex_);
    const std::filesystem::path target_path = std::filesystem::path(target_str).lexically_normal();
    const std::filesystem::path shard_dir = target_path.parent_path();
    std::error_code ec;

    // Reject symlink shard directories and symlink target files before writing.
    const auto shard_st = std::filesystem::symlink_status(shard_dir, ec);
    if (!ec && shard_st.type() != std::filesystem::file_type::not_found) {
        if (shard_st.type() != std::filesystem::file_type::directory) {
            if (out_error) {
                *out_error = "Refusing to write thumbnail through non-directory or symlink shard '" +
                             shard_dir.string() + "'.";
            }
            return false;
        }
    } else {
        ec.clear();
        std::filesystem::create_directories(shard_dir, ec);
        if (ec) {
            if (out_error) {
                *out_error = "Failed to create thumbnail cache directory '" +
                             shard_dir.string() + "': " + ec.message();
            }
            return false;
        }
        const auto post_shard_st = std::filesystem::symlink_status(shard_dir, ec);
        if (ec || post_shard_st.type() != std::filesystem::file_type::directory) {
            if (out_error) {
                *out_error = "Thumbnail shard directory verification failed for '" +
                             shard_dir.string() + "'.";
            }
            return false;
        }
    }

    const auto existing_target_st = std::filesystem::symlink_status(target_path, ec);
    if (!ec && existing_target_st.type() != std::filesystem::file_type::not_found &&
        existing_target_st.type() != std::filesystem::file_type::regular) {
        if (out_error) {
            *out_error = "Refusing to overwrite non-regular or symlink thumbnail target '" +
                         target_str + "'.";
        }
        return false;
    }

    const std::filesystem::path tmp_path =
            shard_dir / (".tmp_" + std::string(cache_key) + "_" + MakeTempSuffix() + ".png");
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (out_error) *out_error = "Failed to open temporary thumbnail file '" + tmp_path.string() + "'.";
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(png_bytes.data()),
                  static_cast<std::streamsize>(png_bytes.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            if (out_error) *out_error = "Failed writing temporary thumbnail file '" + tmp_path.string() + "'.";
            return false;
        }
    }

    std::filesystem::rename(tmp_path, target_path, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        if (out_error) {
            *out_error = "Failed to atomically publish thumbnail cache file '" + target_str +
                         "': " + ec.message();
        }
        return false;
    }

    ++stats_.writes;

    // Maintain incremental disk LRU index (O(1) per write) and run batch eviction only when
    // capacity limits are exceeded, with periodic reconciliation for external/multi-process changes.
    const bool has_budget = (options_.max_disk_bytes > 0 || options_.max_disk_entries > 0);
    if (has_budget || index_initialized_) {
        EnsureIndexInitializedLocked();
        const auto now_ft = std::filesystem::file_time_type::clock::now();
        UpsertIndexEntryLocked(
                std::string(cache_key),
                target_path,
                static_cast<std::uint64_t>(png_bytes.size()),
                FileTimeToUnixNs(now_ft));
        ++writes_since_reconcile_;
        MaybePeriodicReconcileLocked();

        if (has_budget) {
            const bool over_bytes =
                    (options_.max_disk_bytes > 0 && indexed_bytes_ > options_.max_disk_bytes);
            const bool over_count =
                    (options_.max_disk_entries > 0 && lru_list_.size() > options_.max_disk_entries);
            if (over_bytes || over_count) {
                const double ratio = std::clamp(options_.eviction_target_ratio, 0.1, 1.0);
                std::size_t target_bytes = 0;
                if (options_.max_disk_bytes > 0) {
                    target_bytes = std::max<std::size_t>(
                            1u,
                            static_cast<std::size_t>(
                                    std::floor(static_cast<double>(options_.max_disk_bytes) * ratio)));
                    if (png_bytes.size() > target_bytes) {
                        target_bytes = std::min(options_.max_disk_bytes, png_bytes.size());
                    }
                }
                std::size_t target_entries = 0;
                if (options_.max_disk_entries > 0) {
                    if (options_.max_disk_entries <= 4u) {
                        target_entries = options_.max_disk_entries;
                    } else {
                        target_entries = std::max<std::size_t>(
                                1u,
                                static_cast<std::size_t>(std::floor(
                                        static_cast<double>(options_.max_disk_entries) * ratio)));
                    }
                }
                EvictToLimitsLocked(target_bytes, target_entries, std::string(cache_key));
            }
        }
    }

    return true;
}

std::size_t AssetThumbnailDiskCache::EnforceBudget() {
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (options_.max_disk_bytes == 0 && options_.max_disk_entries == 0) {
        return 0;
    }
    std::error_code exists_ec;
    if (!std::filesystem::is_directory(cache_root_path_, exists_ec)) {
        return 0;
    }
    // Manual cleanup reconciles first so external / multi-process owned entries are accounted for.
    RebuildIndexFromDiskLocked();
    return EvictToLimitsLocked(options_.max_disk_bytes, options_.max_disk_entries, {});
}

void AssetThumbnailDiskCache::ReconcileIndex() {
    std::lock_guard<std::mutex> lock(io_mutex_);
    RebuildIndexFromDiskLocked();
}

void AssetThumbnailDiskCache::ClearAll() {
    std::lock_guard<std::mutex> lock(io_mutex_);
    const auto owned_entries = EnumerateOwnedDiskEntriesLocked();
    for (const auto& entry : owned_entries) {
        if (IsOwnedCacheEntryPathLocked(entry.file_path)) {
            std::error_code rm_ec;
            std::filesystem::remove(entry.file_path, rm_ec);
        }
    }
    lru_list_.clear();
    lru_map_.clear();
    indexed_bytes_ = 0;
    index_initialized_ = true;
    writes_since_reconcile_ = 0;
    last_reconcile_time_ = std::chrono::steady_clock::now();
}

ThumbnailDiskCacheStats AssetThumbnailDiskCache::GetStats() const {
    std::lock_guard<std::mutex> lock(io_mutex_);
    ThumbnailDiskCacheStats st = stats_;
    st.indexed_entries = lru_list_.size();
    st.indexed_bytes = indexed_bytes_;
    return st;
}

AssetThumbnailCacheWorker::AssetThumbnailCacheWorker(ThumbnailDiskCacheOptions cache_options)
        : disk_cache_(std::move(cache_options)) {
    worker_ = std::thread(&AssetThumbnailCacheWorker::WorkerLoop, this);
}

AssetThumbnailCacheWorker::~AssetThumbnailCacheWorker() {
    Stop();
}

void AssetThumbnailCacheWorker::Stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        lookup_queue_.clear();
        store_queue_.clear();
        disk_cache_miss_handler_ = nullptr;
    }
    cv_.notify_all();
    idle_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

bool AssetThumbnailCacheWorker::IsAssetGenerationStaleLocked(
        const std::string& res_path, std::uint64_t generation) const {
    const auto it = min_asset_generations_.find(res_path);
    return it != min_asset_generations_.end() && generation < it->second;
}

bool AssetThumbnailCacheWorker::IsRequestStaleLocked(
        const std::string& res_path,
        std::uint64_t project_epoch,
        std::uint64_t request_epoch,
        std::uint64_t asset_generation) const {
    return project_epoch < min_valid_project_epoch_ ||
           request_epoch < min_valid_epoch_ ||
           IsAssetGenerationStaleLocked(res_path, asset_generation);
}

void AssetThumbnailCacheWorker::RequestLookup(ThumbnailLookupRequest request) {
    request.res_path = ProjectAssetIndex::NormalizeResPath(request.res_path);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_ || IsRequestStaleLocked(
                             request.res_path, request.project_epoch,
                             request.request_epoch, request.asset_generation)) {
            ++stats_.cancelled_requests;
            return;
        }
        // Deduplicate queued lookups for the same asset; promote newer generation/seq/epoch or Visible priority.
        for (auto it = lookup_queue_.begin(); it != lookup_queue_.end(); ++it) {
            if (it->res_path == request.res_path && it->project_root == request.project_root &&
                it->project_epoch == request.project_epoch) {
                const bool newer_or_equal =
                        (request.asset_generation > it->asset_generation) ||
                        (request.asset_generation == it->asset_generation &&
                         (request.request_seq > it->request_seq ||
                          (request.request_seq == it->request_seq &&
                           request.request_epoch >= it->request_epoch)));
                if (newer_or_equal) {
                    const bool promote = (request.priority == ThumbnailPriority::Visible &&
                                          it->priority != ThumbnailPriority::Visible);
                    *it = std::move(request);
                    if (promote) {
                        ThumbnailLookupRequest moved = std::move(*it);
                        lookup_queue_.erase(it);
                        lookup_queue_.push_front(std::move(moved));
                    }
                } else {
                    ++stats_.cancelled_requests;
                }
                return;
            }
        }
        if (request.priority == ThumbnailPriority::Visible) {
            // Insert Visible requests ahead of Prefetch requests while preserving FIFO within Visible.
            auto insert_pos = lookup_queue_.begin();
            while (insert_pos != lookup_queue_.end() &&
                   insert_pos->priority == ThumbnailPriority::Visible) {
                ++insert_pos;
            }
            lookup_queue_.insert(insert_pos, std::move(request));
        } else {
            lookup_queue_.push_back(std::move(request));
        }
    }
    cv_.notify_one();
}

void AssetThumbnailCacheWorker::CancelRequest(const std::string& res_path) {
    const std::string norm = ProjectAssetIndex::NormalizeResPath(res_path);
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = lookup_queue_.begin(); it != lookup_queue_.end();) {
        if (it->res_path == norm) {
            it = lookup_queue_.erase(it);
            ++stats_.cancelled_requests;
        } else {
            ++it;
        }
    }
}

void AssetThumbnailCacheWorker::InvalidateAsset(
        const std::string& res_path, std::uint64_t min_valid_generation) {
    const std::string norm = ProjectAssetIndex::NormalizeResPath(res_path);
    key_engine_.ClearMemoizationCache();
    std::lock_guard<std::mutex> lock(mutex_);
    auto& min_gen = min_asset_generations_[norm];
    if (min_valid_generation > min_gen) {
        min_gen = min_valid_generation;
    }
    for (auto it = lookup_queue_.begin(); it != lookup_queue_.end();) {
        if (it->res_path == norm && it->asset_generation < min_gen) {
            it = lookup_queue_.erase(it);
            ++stats_.cancelled_requests;
        } else {
            ++it;
        }
    }
    for (auto it = completed_events_.begin(); it != completed_events_.end();) {
        if (it->kind != ThumbnailCacheEventKind::DiskStoreCompleted &&
            it->res_path == norm && it->asset_generation < min_gen) {
            it = completed_events_.erase(it);
            ++stats_.cancelled_requests;
        } else {
            ++it;
        }
    }
}

void AssetThumbnailCacheWorker::CancelStaleRequests(std::uint64_t min_valid_epoch) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (min_valid_epoch > min_valid_epoch_) {
        min_valid_epoch_ = min_valid_epoch;
    }
    for (auto it = lookup_queue_.begin(); it != lookup_queue_.end();) {
        if (it->request_epoch < min_valid_epoch_) {
            it = lookup_queue_.erase(it);
            ++stats_.cancelled_requests;
        } else {
            ++it;
        }
    }
    for (auto it = completed_events_.begin(); it != completed_events_.end();) {
        if (it->kind != ThumbnailCacheEventKind::DiskStoreCompleted &&
            it->request_epoch < min_valid_epoch_) {
            it = completed_events_.erase(it);
            ++stats_.cancelled_requests;
        } else {
            ++it;
        }
    }
}

void AssetThumbnailCacheWorker::CancelStaleProjectEpoch(std::uint64_t min_valid_project_epoch) {
    key_engine_.ClearMemoizationCache();
    std::lock_guard<std::mutex> lock(mutex_);
    if (min_valid_project_epoch > min_valid_project_epoch_) {
        min_valid_project_epoch_ = min_valid_project_epoch;
    }
    for (auto it = lookup_queue_.begin(); it != lookup_queue_.end();) {
        if (it->project_epoch < min_valid_project_epoch_) {
            it = lookup_queue_.erase(it);
            ++stats_.cancelled_requests;
        } else {
            ++it;
        }
    }
    for (auto it = completed_events_.begin(); it != completed_events_.end();) {
        if (it->kind != ThumbnailCacheEventKind::DiskStoreCompleted &&
            it->project_epoch < min_valid_project_epoch_) {
            it = completed_events_.erase(it);
            ++stats_.cancelled_requests;
        } else {
            ++it;
        }
    }
}

void AssetThumbnailCacheWorker::SetDiskCacheMissHandler(DiskCacheMissHandler handler) {
    std::lock_guard<std::mutex> lock(mutex_);
    disk_cache_miss_handler_ = std::move(handler);
}

void AssetThumbnailCacheWorker::EnqueueDiskStore(std::string cache_key, ThumbnailPixelBuffer pixels) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) {
            return;
        }
        store_queue_.push_back(PendingStoreJob{std::move(cache_key), std::move(pixels)});
    }
    cv_.notify_one();
}

std::vector<ThumbnailCacheEvent> AssetThumbnailCacheWorker::PollCompletedEvents(std::size_t max_events) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<ThumbnailCacheEvent> out;
    const std::size_t count = std::min(max_events, completed_events_.size());
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back(std::move(completed_events_.front()));
        completed_events_.pop_front();
    }
    return out;
}

ThumbnailCacheWorkerStats AssetThumbnailCacheWorker::GetStats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    ThumbnailCacheWorkerStats s = stats_;
    s.queued_lookups = lookup_queue_.size();
    s.queued_stores = store_queue_.size();
    return s;
}

ThumbnailDiskCacheStats AssetThumbnailCacheWorker::GetDiskCacheStats() const {
    return disk_cache_.GetStats();
}

bool AssetThumbnailCacheWorker::IsIdle() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !worker_busy_ && lookup_queue_.empty() && store_queue_.empty();
}

void AssetThumbnailCacheWorker::SetLookupStartHookForTesting(LookupStartHook hook) {
    std::lock_guard<std::mutex> lock(mutex_);
    lookup_start_hook_ = std::move(hook);
}

bool AssetThumbnailCacheWorker::WaitForIdleForTesting(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return idle_cv_.wait_for(lock, timeout, [this]() {
        return !worker_busy_ && lookup_queue_.empty() && store_queue_.empty();
    });
}

void AssetThumbnailCacheWorker::WorkerLoop() {
    for (;;) {
        std::optional<PendingStoreJob> store_job;
        std::optional<ThumbnailLookupRequest> lookup_job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() {
                return stop_ || !store_queue_.empty() || !lookup_queue_.empty();
            });
            if (stop_) {
                return;
            }
            worker_busy_ = true;
            // Prioritize Visible lookups before background disk stores; otherwise drain stores before Prefetch.
            if (!lookup_queue_.empty() &&
                lookup_queue_.front().priority == ThumbnailPriority::Visible) {
                lookup_job = std::move(lookup_queue_.front());
                lookup_queue_.pop_front();
            } else if (!store_queue_.empty()) {
                store_job = std::move(store_queue_.front());
                store_queue_.pop_front();
            } else if (!lookup_queue_.empty()) {
                lookup_job = std::move(lookup_queue_.front());
                lookup_queue_.pop_front();
            }
        }

        if (store_job.has_value()) {
            std::string store_err;
            const bool ok = disk_cache_.StoreAtomic(store_job->cache_key, store_job->pixels, &store_err);
            ThumbnailCacheEvent ev;
            ev.kind = ThumbnailCacheEventKind::DiskStoreCompleted;
            ev.cache_key = store_job->cache_key;
            ev.ok = ok;
            ev.error = std::move(store_err);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (ok) ++stats_.disk_stores;
                completed_events_.push_back(std::move(ev));
                worker_busy_ = false;
            }
            idle_cv_.notify_all();
            continue;
        }

        if (lookup_job.has_value()) {
            LookupStartHook hook;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (stop_ || IsRequestStaleLocked(
                                     lookup_job->res_path, lookup_job->project_epoch,
                                     lookup_job->request_epoch, lookup_job->asset_generation)) {
                    ++stats_.cancelled_requests;
                    worker_busy_ = false;
                    idle_cv_.notify_all();
                    continue;
                }
                hook = lookup_start_hook_;
            }

            if (hook) {
                hook(*lookup_job);
            }

            std::string cache_key;
            std::size_t dep_count = 0;
            std::string key_err;
            ThumbnailCacheEvent ev;
            ev.project_root = lookup_job->project_root;
            ev.res_path = lookup_job->res_path;
            ev.file_kind = lookup_job->file_kind;
            ev.render_config = lookup_job->render_config;
            ev.priority = lookup_job->priority;
            ev.project_epoch = lookup_job->project_epoch;
            ev.request_epoch = lookup_job->request_epoch;
            ev.asset_generation = lookup_job->asset_generation;
            ev.request_seq = lookup_job->request_seq;

            if (!key_engine_.ComputeCacheKey(
                        lookup_job->project_root,
                        lookup_job->res_path,
                        lookup_job->file_kind,
                        lookup_job->render_config,
                        &cache_key,
                        &dep_count,
                        &key_err)) {
                ev.kind = ThumbnailCacheEventKind::Failed;
                ev.ok = false;
                ev.error = std::move(key_err);
            } else {
                ev.cache_key = cache_key;
                ev.dependency_count = dep_count;
                ThumbnailPixelBuffer decoded;
                if (disk_cache_.TryLoad(cache_key, &decoded)) {
                    ev.kind = ThumbnailCacheEventKind::DiskCacheHit;
                    ev.pixels = std::move(decoded);
                    ev.ok = true;
                } else {
                    ev.kind = ThumbnailCacheEventKind::DiskCacheMiss;
                    ev.ok = true;
                }
            }

            DiskCacheMissHandler miss_handler;
            bool should_invoke_miss_handler = false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (stop_ || IsRequestStaleLocked(
                                     lookup_job->res_path, lookup_job->project_epoch,
                                     lookup_job->request_epoch, lookup_job->asset_generation)) {
                    ++stats_.cancelled_requests;
                    worker_busy_ = false;
                } else if (ev.kind == ThumbnailCacheEventKind::DiskCacheMiss &&
                           disk_cache_miss_handler_) {
                    ++stats_.cache_misses;
                    miss_handler = disk_cache_miss_handler_;
                    should_invoke_miss_handler = true;
                    // Keep worker_busy_ = true until miss_handler finishes enqueuing downstream
                    // so WaitForIdle observes handoff atomically.
                } else {
                    if (ev.kind == ThumbnailCacheEventKind::DiskCacheHit) {
                        ++stats_.cache_hits;
                    } else if (ev.kind == ThumbnailCacheEventKind::DiskCacheMiss) {
                        ++stats_.cache_misses;
                    } else {
                        ++stats_.failed_requests;
                    }
                    completed_events_.push_back(std::move(ev));
                    worker_busy_ = false;
                }
            }

            if (should_invoke_miss_handler) {
                const bool handled = miss_handler(ev);
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (!handled && !stop_ &&
                        !IsRequestStaleLocked(lookup_job->res_path, lookup_job->project_epoch,
                                              lookup_job->request_epoch, lookup_job->asset_generation)) {
                        completed_events_.push_back(std::move(ev));
                    }
                    worker_busy_ = false;
                }
            }
            idle_cv_.notify_all();
        }
    }
}

} // namespace gobot
