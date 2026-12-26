/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/asset_thumbnail_cache.hpp"

#include <algorithm>
#include <cctype>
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

bool IsValidHexKey(std::string_view key) {
    if (key.size() < 4u || key.size() > 128u) return false;
    for (unsigned char c : key) {
        if (!std::isxdigit(c)) return false;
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
}

std::string AssetThumbnailDiskCache::GetEntryFilePath(std::string_view cache_key) const {
    if (!IsValidHexKey(cache_key)) {
        return {};
    }
    const std::string shard(cache_key.substr(0, 2));
    return (std::filesystem::path(cache_root_dir_) / shard / (std::string(cache_key) + ".png")).string();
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
    std::error_code ec;
    const std::filesystem::path p(file_path);
    const auto st = std::filesystem::symlink_status(p, ec);
    if (ec || st.type() != std::filesystem::file_type::regular) {
        return false;
    }

    std::string raw_png;
    if (!ReadWholeBinaryFile(p, &raw_png, out_error)) {
        return false;
    }

    const std::span<const std::uint8_t> bytes(
            reinterpret_cast<const std::uint8_t*>(raw_png.data()), raw_png.size());
    if (!DecodeThumbnailPng(bytes, out_buffer, out_error)) {
        // Corrupt cache entry: unlink safely so it regenerates cleanly next time.
        std::filesystem::remove(p, ec);
        return false;
    }

    // Touch mtime for LRU recency (best-effort; never fail cache load if touch fails).
    std::filesystem::last_write_time(p, std::filesystem::file_time_type::clock::now(), ec);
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
    const std::filesystem::path target_path(target_str);
    std::error_code ec;
    std::filesystem::create_directories(target_path.parent_path(), ec);
    if (ec) {
        if (out_error) {
            *out_error = "Failed to create thumbnail cache directory '" +
                         target_path.parent_path().string() + "': " + ec.message();
        }
        return false;
    }

    const std::filesystem::path tmp_path =
            target_path.parent_path() /
            (".tmp_" + std::string(cache_key) + "_" + MakeTempSuffix() + ".png");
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

    // Enforce bounded disk LRU budget strictly inside cache_root_dir_.
    if (options_.max_disk_bytes > 0 || options_.max_disk_entries > 0) {
        struct CacheEntryFile {
            std::filesystem::path path;
            std::uint64_t size{0};
            std::int64_t mtime_ns{0};
        };
        std::vector<CacheEntryFile> files;
        std::uint64_t total_bytes = 0;
        std::error_code walk_ec;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(
                     cache_root_dir_, std::filesystem::directory_options::none, walk_ec)) {
            if (walk_ec) break;
            std::error_code st_ec;
            const auto st = entry.symlink_status(st_ec);
            if (st_ec || st.type() != std::filesystem::file_type::regular) continue;
            const std::string fname = entry.path().filename().string();
            if (fname.empty() || fname[0] == '.' || ToLowerAscii(entry.path().extension().string()) != ".png") {
                continue;
            }
            const std::uint64_t sz = entry.file_size(st_ec);
            if (st_ec) continue;
            const auto ft = entry.last_write_time(st_ec);
            if (st_ec) continue;
            total_bytes += sz;
            files.push_back(CacheEntryFile{entry.path(), sz, FileTimeToUnixNs(ft)});
        }

        const bool over_bytes = (options_.max_disk_bytes > 0 && total_bytes > options_.max_disk_bytes);
        const bool over_count = (options_.max_disk_entries > 0 && files.size() > options_.max_disk_entries);
        if (over_bytes || over_count) {
            std::sort(files.begin(), files.end(), [](const CacheEntryFile& a, const CacheEntryFile& b) {
                if (a.mtime_ns != b.mtime_ns) return a.mtime_ns < b.mtime_ns;
                return a.path.string() < b.path.string();
            });
            std::size_t remaining = files.size();
            for (const auto& f : files) {
                if ((options_.max_disk_bytes == 0 || total_bytes <= options_.max_disk_bytes) &&
                    (options_.max_disk_entries == 0 || remaining <= options_.max_disk_entries)) {
                    break;
                }
                if (f.path == target_path) continue;
                std::error_code rm_ec;
                if (std::filesystem::remove(f.path, rm_ec) && !rm_ec) {
                    total_bytes = (total_bytes >= f.size) ? (total_bytes - f.size) : 0;
                    if (remaining > 0) --remaining;
                }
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
    if (!std::filesystem::is_directory(cache_root_dir_, exists_ec)) {
        return 0;
    }

    struct CacheEntryFile {
        std::filesystem::path path;
        std::uint64_t size{0};
        std::int64_t mtime_ns{0};
    };
    std::vector<CacheEntryFile> files;
    std::uint64_t total_bytes = 0;
    std::error_code walk_ec;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(
                 cache_root_dir_, std::filesystem::directory_options::none, walk_ec)) {
        if (walk_ec) break;
        std::error_code st_ec;
        const auto st = entry.symlink_status(st_ec);
        if (st_ec || st.type() != std::filesystem::file_type::regular) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.empty() || fname[0] == '.' || ToLowerAscii(entry.path().extension().string()) != ".png") {
            continue;
        }
        const std::uint64_t sz = entry.file_size(st_ec);
        if (st_ec) continue;
        const auto ft = entry.last_write_time(st_ec);
        if (st_ec) continue;
        total_bytes += sz;
        files.push_back(CacheEntryFile{entry.path(), sz, FileTimeToUnixNs(ft)});
    }

    std::sort(files.begin(), files.end(), [](const CacheEntryFile& a, const CacheEntryFile& b) {
        if (a.mtime_ns != b.mtime_ns) return a.mtime_ns < b.mtime_ns;
        return a.path.string() < b.path.string();
    });

    std::size_t evicted = 0;
    std::size_t remaining = files.size();
    for (const auto& f : files) {
        if ((options_.max_disk_bytes == 0 || total_bytes <= options_.max_disk_bytes) &&
            (options_.max_disk_entries == 0 || remaining <= options_.max_disk_entries)) {
            break;
        }
        std::error_code rm_ec;
        if (std::filesystem::remove(f.path, rm_ec) && !rm_ec) {
            total_bytes = (total_bytes >= f.size) ? (total_bytes - f.size) : 0;
            if (remaining > 0) --remaining;
            ++evicted;
        }
    }
    return evicted;
}

void AssetThumbnailDiskCache::ClearAll() {
    std::lock_guard<std::mutex> lock(io_mutex_);
    std::error_code ec;
    if (!std::filesystem::is_directory(cache_root_dir_, ec)) {
        return;
    }
    for (const auto& entry : std::filesystem::recursive_directory_iterator(
                 cache_root_dir_, std::filesystem::directory_options::none, ec)) {
        if (ec) break;
        std::error_code st_ec;
        if (entry.is_regular_file(st_ec) &&
            ToLowerAscii(entry.path().extension().string()) == ".png") {
            std::filesystem::remove(entry.path(), st_ec);
        }
    }
}

AssetThumbnailCacheWorker::AssetThumbnailCacheWorker(ThumbnailDiskCacheOptions cache_options)
        : disk_cache_(std::move(cache_options)) {
    worker_ = std::thread(&AssetThumbnailCacheWorker::WorkerLoop, this);
}

AssetThumbnailCacheWorker::~AssetThumbnailCacheWorker() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        lookup_queue_.clear();
        store_queue_.clear();
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void AssetThumbnailCacheWorker::RequestLookup(ThumbnailLookupRequest request) {
    request.res_path = ProjectAssetIndex::NormalizeResPath(request.res_path);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (request.request_epoch < min_valid_epoch_) {
            ++stats_.cancelled_requests;
            return;
        }
        // Deduplicate queued lookups for the same asset; promote priority/epoch if newer.
        for (auto it = lookup_queue_.begin(); it != lookup_queue_.end(); ++it) {
            if (it->res_path == request.res_path && it->project_root == request.project_root) {
                if (request.request_epoch >= it->request_epoch) {
                    const bool promote = (request.priority == ThumbnailPriority::Visible &&
                                          it->priority != ThumbnailPriority::Visible);
                    *it = std::move(request);
                    if (promote) {
                        ThumbnailLookupRequest moved = std::move(*it);
                        lookup_queue_.erase(it);
                        lookup_queue_.push_front(std::move(moved));
                    }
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

void AssetThumbnailCacheWorker::EnqueueDiskStore(std::string cache_key, ThumbnailPixelBuffer pixels) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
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
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (lookup_job->request_epoch < min_valid_epoch_) {
                    ++stats_.cancelled_requests;
                    worker_busy_ = false;
                    idle_cv_.notify_all();
                    continue;
                }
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
            ev.request_epoch = lookup_job->request_epoch;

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

            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (lookup_job->request_epoch < min_valid_epoch_) {
                    ++stats_.cancelled_requests;
                } else {
                    if (ev.kind == ThumbnailCacheEventKind::DiskCacheHit) {
                        ++stats_.cache_hits;
                    } else if (ev.kind == ThumbnailCacheEventKind::DiskCacheMiss) {
                        ++stats_.cache_misses;
                    } else {
                        ++stats_.failed_requests;
                    }
                    completed_events_.push_back(std::move(ev));
                }
                worker_busy_ = false;
            }
            idle_cv_.notify_all();
        }
    }
}

} // namespace gobot
