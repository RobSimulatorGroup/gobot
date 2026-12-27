/* SPDX-License-Identifier: Apache-2.0 */

#include "gobot/editor/imgui/editor_workspace_manager.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <nlohmann/json.hpp>

#include "gobot/core/sha256.hpp"
#include "default_dock_layout.hpp"
#include "gobot/log.hpp"

namespace gobot {
namespace {

using Json = nlohmann::json;

std::atomic<std::uint64_t> g_temp_file_counter{1};

std::uint64_t CurrentProcessId() {
#ifdef _WIN32
    return static_cast<std::uint64_t>(_getpid());
#else
    return static_cast<std::uint64_t>(::getpid());
#endif
}

std::string MakeUniqueInstanceId() {
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::uint64_t seq = g_temp_file_counter.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream oss;
    oss << "pid" << CurrentProcessId() << "_" << std::hex << now_ns << "_" << seq;
    return oss.str();
}

std::string ToLowerAscii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool IsRegularNonSymlinkFile(const std::filesystem::path& path) {
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(path, ec);
    if (ec || !std::filesystem::exists(st)) {
        return false;
    }
    return !std::filesystem::is_symlink(st) && std::filesystem::is_regular_file(st);
}

bool ReadFileBytes(const std::filesystem::path& path, std::string* out_bytes, std::string* out_error = nullptr) {
    if (out_bytes == nullptr) {
        return false;
    }
    out_bytes->clear();
    if (!IsRegularNonSymlinkFile(path)) {
        if (out_error != nullptr) {
            *out_error = "File does not exist or is not a regular file: " + path.string();
        }
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (out_error != nullptr) {
            *out_error = "Failed to open file for reading: " + path.string();
        }
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        if (out_error != nullptr) {
            *out_error = "Failed while reading file: " + path.string();
        }
        return false;
    }
    *out_bytes = oss.str();
    return true;
}

bool WriteFileAtomic(const std::filesystem::path& target,
                     std::string_view bytes,
                     std::string* out_error = nullptr) {
    std::error_code ec;
    const std::filesystem::path parent = target.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            if (out_error != nullptr) {
                *out_error = "Failed to create directory '" + parent.string() + "': " + ec.message();
            }
            return false;
        }
    }

    if (std::filesystem::is_symlink(target, ec)) {
        if (out_error != nullptr) {
            *out_error = "Refusing to overwrite symlink: " + target.string();
        }
        return false;
    }

    const std::uint64_t seq = g_temp_file_counter.fetch_add(1, std::memory_order_relaxed);
    const std::filesystem::path temp_path =
            parent / (target.filename().string() + ".tmp." + std::to_string(CurrentProcessId()) + "." +
                      std::to_string(seq));

#ifdef _WIN32
    {
        std::ofstream ofs(temp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (out_error != nullptr) {
                *out_error = "Failed to create temporary file: " + temp_path.string();
            }
            return false;
        }
        if (!bytes.empty()) {
            ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(temp_path, ec);
            if (out_error != nullptr) {
                *out_error = "Failed writing temporary file: " + temp_path.string();
            }
            return false;
        }
    }
    if (!MoveFileExW(temp_path.c_str(), target.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::filesystem::remove(temp_path, ec);
        if (out_error != nullptr) {
            *out_error = "Atomic replace failed for: " + target.string();
        }
        return false;
    }
    return true;
#else
    const int fd = ::open(temp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        if (out_error != nullptr) {
            *out_error = "Failed to create temporary file '" + temp_path.string() +
                         "': " + std::strerror(errno);
        }
        return false;
    }
    std::size_t written_total = 0;
    while (written_total < bytes.size()) {
        const ssize_t n = ::write(fd, bytes.data() + written_total, bytes.size() - written_total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            const int err = errno;
            ::close(fd);
            ::unlink(temp_path.c_str());
            if (out_error != nullptr) {
                *out_error = "Failed writing temporary file '" + temp_path.string() +
                             "': " + std::strerror(err);
            }
            return false;
        }
        written_total += static_cast<std::size_t>(n);
    }
    if (::fsync(fd) != 0) {
        const int err = errno;
        ::close(fd);
        ::unlink(temp_path.c_str());
        if (out_error != nullptr) {
            *out_error = "fsync failed for temporary file '" + temp_path.string() +
                         "': " + std::strerror(err);
        }
        return false;
    }
    if (::close(fd) != 0) {
        const int err = errno;
        ::unlink(temp_path.c_str());
        if (out_error != nullptr) {
            *out_error = "close failed for temporary file '" + temp_path.string() +
                         "': " + std::strerror(err);
        }
        return false;
    }
    if (::rename(temp_path.c_str(), target.c_str()) != 0) {
        const int err = errno;
        ::unlink(temp_path.c_str());
        if (out_error != nullptr) {
            *out_error = "Atomic rename failed for '" + target.string() +
                         "': " + std::strerror(err);
        }
        return false;
    }
    return true;
#endif
}

bool WriteBackupIfMissingAtomic(const std::filesystem::path& backup_path,
                                std::string_view bytes,
                                bool* out_created,
                                std::string* out_error) {
    if (out_created != nullptr) {
        *out_created = false;
    }
    std::error_code ec;
    if (std::filesystem::exists(backup_path, ec)) {
        if (std::filesystem::is_symlink(backup_path, ec)) {
            if (out_error != nullptr) {
                *out_error = "Existing legacy backup path is a symlink: " + backup_path.string();
            }
            return false;
        }
        return true;
    }
    if (!WriteFileAtomic(backup_path, bytes, out_error)) {
        return false;
    }
    if (out_created != nullptr) {
        *out_created = true;
    }
    return true;
}

class ScopedConfigLock {
public:
    explicit ScopedConfigLock(const std::filesystem::path& lock_path) {
        if (lock_path.empty()) {
            return;
        }
        std::error_code ec;
        const auto parent = lock_path.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent, ec);
        }
#ifdef _WIN32
        handle_ = CreateFileW(lock_path.c_str(),
                              GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE,
                              nullptr,
                              OPEN_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL,
                              nullptr);
        if (handle_ != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            if (LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &ov)) {
                locked_ = true;
            }
        }
#else
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd_ >= 0) {
            while (::flock(fd_, LOCK_EX) != 0) {
                if (errno != EINTR) {
                    break;
                }
            }
            locked_ = true;
        }
#endif
    }

    ~ScopedConfigLock() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) {
            if (locked_) {
                OVERLAPPED ov{};
                UnlockFileEx(handle_, 0, MAXDWORD, MAXDWORD, &ov);
            }
            CloseHandle(handle_);
        }
#else
        if (fd_ >= 0) {
            if (locked_) {
                ::flock(fd_, LOCK_UN);
            }
            ::close(fd_);
        }
#endif
    }

    ScopedConfigLock(const ScopedConfigLock&) = delete;
    ScopedConfigLock& operator=(const ScopedConfigLock&) = delete;

private:
#ifdef _WIN32
    HANDLE handle_{INVALID_HANDLE_VALUE};
#else
    int fd_{-1};
#endif
    bool locked_{false};
};

std::map<std::string, bool> NormalizePanelOpenMap(const std::map<std::string, bool>& raw,
                                                  EditorWorkspacePreset fallback_preset) {
    std::map<std::string, bool> result = EditorWorkspaceManager::MakeFactoryPanelOpenMap(fallback_preset);
    for (const auto& [key, open] : raw) {
        const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(key);
        if (desc == nullptr) {
            continue;
        }
        result[desc->slug] = desc->closable ? open : true;
    }
    // Non-closable 3D Viewport is always open.
    result["scene_view3d"] = true;
    return result;
}

bool WorkspaceRecordContentEquals(const EditorWorkspaceRecord& a, const EditorWorkspaceRecord& b) {
    return a.id == b.id &&
           a.display_name == b.display_name &&
           a.is_builtin == b.is_builtin &&
           a.is_migrated == b.is_migrated &&
           a.fallback_preset == b.fallback_preset &&
           a.ini_filename == b.ini_filename &&
           a.ini_sha256 == b.ini_sha256 &&
           a.modified_from_factory == b.modified_from_factory &&
           a.panel_open == b.panel_open;
}

std::map<std::string, bool> InferPanelOpenFromSanitizedIni(std::string_view sanitized_ini) {
    std::map<std::string, bool> open_map =
            EditorWorkspaceManager::MakeFactoryPanelOpenMap(EditorWorkspacePreset::Default);
    for (const auto& panel : GetEditorPanelRegistry()) {
        const std::string needle = std::string("[Window][") + panel.slug + "]";
        if (sanitized_ini.find(needle) != std::string_view::npos) {
            open_map[panel.slug] = true;
        }
    }
    open_map["scene_view3d"] = true;
    return open_map;
}

} // namespace

EditorWorkspaceManager::EditorWorkspaceManager()
    : instance_id_(MakeUniqueInstanceId()) {
    ResetToFactoryInMemory();
}

std::map<std::string, bool> EditorWorkspaceManager::MakeFactoryPanelOpenMap(EditorWorkspacePreset preset) {
    std::map<std::string, bool> result;
    for (const auto& st : GetEditorWorkspacePresetPanelStates(preset)) {
        const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(st.id);
        if (desc != nullptr) {
            result[desc->slug] = desc->closable ? st.default_open : true;
        }
    }
    result["scene_view3d"] = true;
    return result;
}

bool EditorWorkspaceManager::IsSafeLayoutFilename(std::string_view filename) {
    if (filename.size() < 5 || filename.size() > 96) {
        return false;
    }
    if (filename.front() == '.' || filename.substr(filename.size() - 4) != ".ini") {
        return false;
    }
    if (filename.find("..") != std::string_view::npos) {
        return false;
    }
    for (unsigned char c : filename) {
        const bool ok = std::isalnum(c) || c == '_' || c == '-' || c == '.';
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool EditorWorkspaceManager::ValidateSanitizedLayoutIni(std::string_view sanitized_ini,
                                                        std::string* out_error) {
    if (sanitized_ini.empty()) {
        if (out_error != nullptr) {
            *out_error = "Layout INI is empty.";
        }
        return false;
    }
    if (sanitized_ini.find('\0') != std::string_view::npos) {
        if (out_error != nullptr) {
            *out_error = "Layout INI contains embedded NUL bytes.";
        }
        return false;
    }
    EditorIniSanitizeStats stats;
    const std::string resanitized = SanitizeEditorIniSettings(sanitized_ini, &stats);
    if (resanitized.empty() || (stats.kept_docking_sections == 0 && stats.kept_window_sections == 0)) {
        if (out_error != nullptr) {
            *out_error = "Layout INI contains no valid docking or registered panel sections.";
        }
        return false;
    }
    return true;
}

std::string EditorWorkspaceManager::TrimDisplayName(std::string_view raw) {
    std::size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) {
        ++start;
    }
    std::size_t end = raw.size();
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) {
        --end;
    }
    return std::string(raw.substr(start, end - start));
}

bool EditorWorkspaceManager::HasDisplayNameCollision(
        std::string_view candidate,
        std::string_view ignore_workspace_id,
        const std::map<std::string, EditorWorkspaceRecord>& existing) {
    const std::string lowered = ToLowerAscii(candidate);
    for (const auto& spec : GetAllEditorWorkspaceLayoutSpecs()) {
        if (ToLowerAscii(spec.id) == lowered ||
            ToLowerAscii(spec.display_name) == lowered ||
            ToLowerAscii(spec.short_label) == lowered) {
            return true;
        }
    }
    for (const auto& [id, rec] : existing) {
        if (id == ignore_workspace_id) {
            continue;
        }
        if (ToLowerAscii(rec.display_name) == lowered || ToLowerAscii(rec.id) == lowered) {
            return true;
        }
    }
    return false;
}

std::string EditorWorkspaceManager::GenerateUniqueCustomId(
        std::string_view display_name,
        const std::map<std::string, EditorWorkspaceRecord>& existing) const {
    std::string slug;
    slug.reserve(display_name.size());
    bool prev_underscore = false;
    for (unsigned char c : display_name) {
        if (std::isalnum(c)) {
            slug.push_back(static_cast<char>(std::tolower(c)));
            prev_underscore = false;
        } else if (!prev_underscore && !slug.empty()) {
            slug.push_back('_');
            prev_underscore = true;
        }
    }
    while (!slug.empty() && slug.back() == '_') {
        slug.pop_back();
    }
    if (slug.empty()) {
        slug = Sha256Hex(display_name).substr(0, 10);
    }
    if (slug.size() > 40) {
        slug.resize(40);
    }
    std::string base = "custom_" + slug;
    std::string candidate = base;
    int suffix = 2;
    while (existing.contains(candidate) || FindEditorWorkspacePresetById(candidate).has_value()) {
        candidate = base + "_" + std::to_string(suffix++);
    }
    return candidate;
}

void EditorWorkspaceManager::ResetToFactoryInMemory() {
    workspaces_.clear();
    custom_order_.clear();
    for (const auto& spec : GetAllEditorWorkspaceLayoutSpecs()) {
        EditorWorkspaceRecord rec;
        rec.id = spec.id;
        rec.display_name = spec.display_name;
        rec.is_builtin = true;
        rec.is_migrated = false;
        rec.fallback_preset = spec.preset;
        rec.ini_filename = std::string("builtin_") + spec.id + ".ini";
        rec.modified_from_factory = false;
        rec.panel_open = MakeFactoryPanelOpenMap(spec.preset);
        workspaces_[rec.id] = std::move(rec);
    }
    active_workspace_id_ = "default";
    lock_layout_ = false;
    allow_os_floating_viewports_ = false;
    last_dock_width_ = 0.0f;
    last_dock_height_ = 0.0f;
    last_ui_scale_ = 1.0f;
    legacy_migration_done_ = false;
    legacy_backup_rel_.clear();
    loaded_revision_ = 0;
    loaded_state_sha256_.clear();
    baseline_active_workspace_id_ = active_workspace_id_;
    baseline_lock_layout_ = lock_layout_;
    baseline_os_viewports_ = allow_os_floating_viewports_;
    baseline_workspaces_ = workspaces_;
    loaded_ini_sha256_.clear();
    baseline_workspace_revision_.clear();
    for (const auto& [id, _] : workspaces_) {
        baseline_workspace_revision_[id] = 0;
    }
}

void EditorWorkspaceManager::ApplyFullDiskReloadToInMemory(const DiskSnapshot& snap) {
    active_workspace_id_ = snap.active_workspace_id;
    lock_layout_ = snap.lock_layout;
    allow_os_floating_viewports_ = snap.allow_os_floating_viewports;
    last_dock_width_ = snap.last_dock_width;
    last_dock_height_ = snap.last_dock_height;
    last_ui_scale_ = snap.last_ui_scale;
    legacy_migration_done_ = snap.legacy_migration_done;
    legacy_backup_rel_ = snap.legacy_backup_path;
    workspaces_ = snap.workspaces;
    custom_order_ = snap.custom_order;
    if (!workspaces_.contains(active_workspace_id_)) {
        active_workspace_id_ = "default";
    }
    loaded_revision_ = snap.revision;
    loaded_state_sha256_ = snap.sha256;
    baseline_active_workspace_id_ = active_workspace_id_;
    baseline_lock_layout_ = lock_layout_;
    baseline_os_viewports_ = allow_os_floating_viewports_;
    baseline_workspaces_ = workspaces_;
    baseline_workspace_revision_.clear();
    for (const auto& [id, _] : workspaces_) {
        baseline_workspace_revision_[id] = snap.revision;
    }
}

void EditorWorkspaceManager::SyncDiskViewPreservingBaselines(const DiskSnapshot& snap) {
    last_dock_width_ = snap.last_dock_width;
    last_dock_height_ = snap.last_dock_height;
    last_ui_scale_ = snap.last_ui_scale;
    legacy_migration_done_ = snap.legacy_migration_done;
    legacy_backup_rel_ = snap.legacy_backup_path;
    workspaces_ = snap.workspaces;
    custom_order_ = snap.custom_order;
    if (!workspaces_.contains(active_workspace_id_)) {
        active_workspace_id_ = "default";
    }
    loaded_revision_ = snap.revision;
    loaded_state_sha256_ = snap.sha256;
}

std::uint64_t EditorWorkspaceManager::GetBaselineRevisionForWorkspace(
        std::string_view workspace_id) const {
    auto it = baseline_workspace_revision_.find(std::string(workspace_id));
    if (it != baseline_workspace_revision_.end()) {
        return it->second;
    }
    return loaded_revision_;
}

EditorWorkspaceManager::DiskSnapshot EditorWorkspaceManager::BuildSnapshotFromInMemory() const {
    DiskSnapshot snap;
    snap.exists = true;
    snap.valid_json = true;
    snap.revision = loaded_revision_;
    snap.last_writer_instance_id = instance_id_;
    snap.active_workspace_id = active_workspace_id_;
    snap.lock_layout = lock_layout_;
    snap.allow_os_floating_viewports = allow_os_floating_viewports_;
    snap.last_dock_width = last_dock_width_;
    snap.last_dock_height = last_dock_height_;
    snap.last_ui_scale = last_ui_scale_;
    snap.legacy_migration_done = legacy_migration_done_;
    snap.legacy_backup_path = legacy_backup_rel_;
    snap.workspaces = workspaces_;
    snap.custom_order = custom_order_;
    return snap;
}

bool EditorWorkspaceManager::ReadDiskSnapshotUnlocked(DiskSnapshot* out_snapshot,
                                                      std::string* out_error) const {
    if (out_snapshot == nullptr) {
        return false;
    }
    *out_snapshot = DiskSnapshot{};

    // Always seed the 5 built-in presets with factory defaults first.
    for (const auto& spec : GetAllEditorWorkspaceLayoutSpecs()) {
        EditorWorkspaceRecord rec;
        rec.id = spec.id;
        rec.display_name = spec.display_name;
        rec.is_builtin = true;
        rec.fallback_preset = spec.preset;
        rec.ini_filename = std::string("builtin_") + spec.id + ".ini";
        rec.panel_open = MakeFactoryPanelOpenMap(spec.preset);
        out_snapshot->workspaces[rec.id] = std::move(rec);
    }

    std::error_code ec;
    if (!std::filesystem::exists(state_path_, ec)) {
        out_snapshot->exists = false;
        return true;
    }
    out_snapshot->exists = true;

    std::string raw;
    if (!ReadFileBytes(state_path_, &raw, out_error)) {
        return false;
    }
    out_snapshot->raw_bytes = raw;
    out_snapshot->sha256 = Sha256Hex(raw);

    const Json root = Json::parse(raw, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        if (out_error != nullptr) {
            *out_error = "workspace_state.json is not a valid JSON object.";
        }
        return false;
    }
    if (!root.contains("schema_version") || !root["schema_version"].is_number_integer() ||
        root["schema_version"].get<int>() != kSchemaVersion) {
        if (out_error != nullptr) {
            *out_error = "workspace_state.json has missing or unsupported schema_version.";
        }
        return false;
    }

    out_snapshot->valid_json = true;
    if (root.contains("revision") && root["revision"].is_number_unsigned()) {
        out_snapshot->revision = root["revision"].get<std::uint64_t>();
    }
    if (root.contains("last_writer_instance_id") && root["last_writer_instance_id"].is_string()) {
        out_snapshot->last_writer_instance_id = root["last_writer_instance_id"].get<std::string>();
    }
    if (root.contains("active_workspace_id") && root["active_workspace_id"].is_string()) {
        out_snapshot->active_workspace_id = root["active_workspace_id"].get<std::string>();
    }
    if (root.contains("lock_layout") && root["lock_layout"].is_boolean()) {
        out_snapshot->lock_layout = root["lock_layout"].get<bool>();
    }
    if (root.contains("allow_os_floating_viewports") && root["allow_os_floating_viewports"].is_boolean()) {
        out_snapshot->allow_os_floating_viewports = root["allow_os_floating_viewports"].get<bool>();
    }
    if (root.contains("last_dock_size") && root["last_dock_size"].is_array() &&
        root["last_dock_size"].size() == 2 &&
        root["last_dock_size"][0].is_number() && root["last_dock_size"][1].is_number()) {
        out_snapshot->last_dock_width = root["last_dock_size"][0].get<float>();
        out_snapshot->last_dock_height = root["last_dock_size"][1].get<float>();
    }
    if (root.contains("last_ui_scale") && root["last_ui_scale"].is_number()) {
        out_snapshot->last_ui_scale = std::clamp(root["last_ui_scale"].get<float>(), 0.75f, 4.0f);
    }
    if (root.contains("legacy_migration_done") && root["legacy_migration_done"].is_boolean()) {
        out_snapshot->legacy_migration_done = root["legacy_migration_done"].get<bool>();
    }
    if (root.contains("legacy_backup_path") && root["legacy_backup_path"].is_string()) {
        out_snapshot->legacy_backup_path = root["legacy_backup_path"].get<std::string>();
    }

    if (root.contains("workspaces") && root["workspaces"].is_object()) {
        for (const auto& [ws_id, ws_json] : root["workspaces"].items()) {
            if (!ws_json.is_object() || ws_id.empty()) {
                continue;
            }
            const auto builtin_preset = FindEditorWorkspacePresetById(ws_id);
            const bool is_builtin_entry =
                    builtin_preset.has_value() &&
                    GetEditorWorkspaceLayoutSpec(*builtin_preset).id == ws_id;

            EditorWorkspaceRecord rec;
            if (is_builtin_entry) {
                rec = out_snapshot->workspaces[ws_id];
            } else {
                rec.id = ws_id;
                rec.is_builtin = false;
                rec.fallback_preset = EditorWorkspacePreset::Default;
                if (ws_json.contains("display_name") && ws_json["display_name"].is_string()) {
                    rec.display_name = TrimDisplayName(ws_json["display_name"].get<std::string>());
                }
                if (rec.display_name.empty()) {
                    rec.display_name = ws_id;
                }
                if (ws_json.contains("is_migrated") && ws_json["is_migrated"].is_boolean()) {
                    rec.is_migrated = ws_json["is_migrated"].get<bool>();
                }
                if (ws_json.contains("ini_file") && ws_json["ini_file"].is_string()) {
                    const std::string cand = ws_json["ini_file"].get<std::string>();
                    if (IsSafeLayoutFilename(cand)) {
                        rec.ini_filename = cand;
                    }
                }
                if (rec.ini_filename.empty()) {
                    continue;
                }
            }

            if (ws_json.contains("ini_sha256") && ws_json["ini_sha256"].is_string()) {
                rec.ini_sha256 = ws_json["ini_sha256"].get<std::string>();
            }
            if (ws_json.contains("modified_from_factory") &&
                ws_json["modified_from_factory"].is_boolean()) {
                rec.modified_from_factory = ws_json["modified_from_factory"].get<bool>();
            }
            if (ws_json.contains("panel_open") && ws_json["panel_open"].is_object()) {
                std::map<std::string, bool> raw_open;
                for (const auto& [slug, val] : ws_json["panel_open"].items()) {
                    if (val.is_boolean()) {
                        raw_open[slug] = val.get<bool>();
                    }
                }
                rec.panel_open = NormalizePanelOpenMap(raw_open, rec.fallback_preset);
            } else if (!is_builtin_entry) {
                rec.panel_open = MakeFactoryPanelOpenMap(EditorWorkspacePreset::Default);
            }

            out_snapshot->workspaces[ws_id] = std::move(rec);
        }
    }

    if (root.contains("custom_workspace_order") && root["custom_workspace_order"].is_array()) {
        for (const auto& item : root["custom_workspace_order"]) {
            if (!item.is_string()) {
                continue;
            }
            const std::string id = item.get<std::string>();
            auto it = out_snapshot->workspaces.find(id);
            if (it != out_snapshot->workspaces.end() && !it->second.is_builtin &&
                std::find(out_snapshot->custom_order.begin(), out_snapshot->custom_order.end(), id) ==
                        out_snapshot->custom_order.end()) {
                out_snapshot->custom_order.push_back(id);
            }
        }
    }
    // Include any valid custom workspace omitted from custom_workspace_order.
    for (const auto& [id, rec] : out_snapshot->workspaces) {
        if (!rec.is_builtin &&
            std::find(out_snapshot->custom_order.begin(), out_snapshot->custom_order.end(), id) ==
                    out_snapshot->custom_order.end()) {
            out_snapshot->custom_order.push_back(id);
        }
    }

    if (!out_snapshot->workspaces.contains(out_snapshot->active_workspace_id)) {
        out_snapshot->active_workspace_id = "default";
    }
    return true;
}

bool EditorWorkspaceManager::WriteStateSnapshotUnlocked(const DiskSnapshot& snap,
                                                        std::string* out_written_sha256,
                                                        std::string* out_error) const {
    Json ws_obj = Json::object();
    for (const auto& [id, rec] : snap.workspaces) {
        Json panel_obj = Json::object();
        const auto normalized = NormalizePanelOpenMap(rec.panel_open, rec.fallback_preset);
        for (const auto& [slug, is_open] : normalized) {
            panel_obj[slug] = is_open;
        }
        ws_obj[id] = Json{
                {"display_name", rec.display_name},
                {"is_builtin", rec.is_builtin},
                {"is_migrated", rec.is_migrated},
                {"fallback_preset", GetEditorWorkspaceLayoutSpec(rec.fallback_preset).id},
                {"ini_file", rec.ini_filename},
                {"ini_sha256", rec.ini_sha256},
                {"modified_from_factory", rec.modified_from_factory},
                {"panel_open", std::move(panel_obj)},
        };
    }

    Json root{
            {"schema_version", kSchemaVersion},
            {"revision", snap.revision},
            {"last_writer_instance_id", instance_id_},
            {"active_workspace_id", snap.active_workspace_id},
            {"lock_layout", snap.lock_layout},
            {"allow_os_floating_viewports", snap.allow_os_floating_viewports},
            {"last_dock_size", Json::array({snap.last_dock_width, snap.last_dock_height})},
            {"last_ui_scale", snap.last_ui_scale},
            {"legacy_migration_done", snap.legacy_migration_done},
            {"legacy_backup_path", snap.legacy_backup_path},
            {"custom_workspace_order", snap.custom_order},
            {"workspaces", std::move(ws_obj)},
    };

    const std::string serialized = root.dump(2) + "\n";
    if (!WriteFileAtomic(state_path_, serialized, out_error)) {
        return false;
    }
    if (out_written_sha256 != nullptr) {
        *out_written_sha256 = Sha256Hex(serialized);
    }
    return true;
}

void EditorWorkspaceManager::RefreshAllIniBaselineHashesUnlocked() {
    loaded_ini_sha256_.clear();
    for (const auto& [id, rec] : workspaces_) {
        if (!IsSafeLayoutFilename(rec.ini_filename)) {
            loaded_ini_sha256_[id] = "";
            continue;
        }
        const std::filesystem::path ini_path = layouts_dir_ / rec.ini_filename;
        std::string raw;
        if (ReadFileBytes(ini_path, &raw)) {
            loaded_ini_sha256_[id] = Sha256Hex(raw);
        } else {
            loaded_ini_sha256_[id] = "";
        }
    }
}

bool EditorWorkspaceManager::RunLegacyMigrationUnlocked() {
    migration_report_ = {};
    if (!IsRegularNonSymlinkFile(legacy_ini_path_)) {
        return false;
    }
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(legacy_ini_path_, ec);
    if (ec || fsize == 0) {
        return false;
    }

    migration_report_.attempted = true;

    std::string legacy_raw;
    std::string io_err;
    if (!ReadFileBytes(legacy_ini_path_, &legacy_raw, &io_err)) {
        migration_report_.error = "Failed reading legacy imgui.ini: " + io_err;
        LOG_WARN("{}", migration_report_.error);
        return false;
    }

    // Step 1: Non-destructive atomic backup to imgui.ini.bak (never modify/delete original imgui.ini).
    bool backup_created = false;
    if (!WriteBackupIfMissingAtomic(legacy_backup_path_, legacy_raw, &backup_created, &io_err)) {
        migration_report_.error = "Failed backing up legacy imgui.ini to imgui.ini.bak: " + io_err;
        LOG_WARN("{}", migration_report_.error);
        return false;
    }
    migration_report_.backup_created = backup_created;
    migration_report_.backup_path = legacy_backup_path_.string();

    // Step 2: Sanitize legacy INI via whitelist sanitizer.
    EditorIniSanitizeStats stats;
    const std::string sanitized = SanitizeEditorIniSettings(legacy_raw, &stats);
    std::string valid_err;
    if (!ValidateSanitizedLayoutIni(sanitized, &valid_err)) {
        migration_report_.error =
                "Legacy imgui.ini backup saved, but no usable layout sections remained: " + valid_err;
        LOG_WARN("{}", migration_report_.error);
        return false;
    }

    // Step 3: Write sanitized legacy layout to layouts/custom_migrated_previous.ini atomically.
    const std::string migrated_id = "migrated_previous";
    const std::string migrated_ini_file = "custom_migrated_previous.ini";
    const std::filesystem::path migrated_ini_path = layouts_dir_ / migrated_ini_file;
    if (!WriteFileAtomic(migrated_ini_path, sanitized, &io_err)) {
        migration_report_.error = "Failed writing migrated layout file: " + io_err;
        LOG_WARN("{}", migration_report_.error);
        return false;
    }

    EditorWorkspaceRecord migrated_rec;
    migrated_rec.id = migrated_id;
    migrated_rec.display_name = "Migrated Previous";
    migrated_rec.is_builtin = false;
    migrated_rec.is_migrated = true;
    migrated_rec.fallback_preset = EditorWorkspacePreset::Default;
    migrated_rec.ini_filename = migrated_ini_file;
    migrated_rec.ini_sha256 = Sha256Hex(sanitized);
    migrated_rec.modified_from_factory = true;
    migrated_rec.panel_open = InferPanelOpenFromSanitizedIni(sanitized);

    workspaces_[migrated_id] = std::move(migrated_rec);
    custom_order_.push_back(migrated_id);
    active_workspace_id_ = "default";
    legacy_migration_done_ = true;
    legacy_backup_rel_ = "imgui.ini.bak";

    DiskSnapshot snap = BuildSnapshotFromInMemory();
    snap.revision = 1;
    std::string written_sha;
    if (!WriteStateSnapshotUnlocked(snap, &written_sha, &io_err)) {
        migration_report_.error = "Failed persisting migrated workspace_state.json: " + io_err;
        LOG_WARN("{}", migration_report_.error);
        ResetToFactoryInMemory();
        return false;
    }

    snap.sha256 = written_sha;
    ApplyFullDiskReloadToInMemory(snap);
    RefreshAllIniBaselineHashesUnlocked();

    migration_report_.succeeded = true;
    migration_report_.migrated_preset_created = true;
    migration_report_.migrated_workspace_id = migrated_id;
    LOG_INFO("Migrated legacy imgui.ini (kept {} window(s), {} docking section(s), stripped {} table(s)) "
             "into 'Migrated Previous'; backup at '{}'.",
             stats.kept_window_sections, stats.kept_docking_sections, stats.removed_table_sections,
             legacy_backup_path_.string());
    return true;
}

bool EditorWorkspaceManager::Initialize(const std::filesystem::path& config_dir) {
    ResetToFactoryInMemory();
    loaded_from_corrupt_fallback_ = false;
    migration_report_ = {};
    last_conflict_ = {};

    if (config_dir.empty()) {
        initialized_ = false;
        return false;
    }

    config_dir_ = config_dir;
    layouts_dir_ = config_dir_ / "layouts";
    state_path_ = config_dir_ / "workspace_state.json";
    lock_path_ = config_dir_ / ".workspace_state.lock";
    legacy_ini_path_ = config_dir_ / "imgui.ini";
    legacy_backup_path_ = config_dir_ / "imgui.ini.bak";

    std::error_code ec;
    std::filesystem::create_directories(config_dir_, ec);
    if (ec) {
        LOG_WARN("Failed creating Gobot config directory '{}': {}", config_dir_.string(), ec.message());
        initialized_ = false;
        return false;
    }

    ScopedConfigLock lock(lock_path_);

    DiskSnapshot snap;
    std::string read_err;
    if (!ReadDiskSnapshotUnlocked(&snap, &read_err)) {
        // Corrupt workspace_state.json: preserve a .corrupt copy and fall back cleanly to Default.
        LOG_WARN("Failed loading '{}': {}. Falling back cleanly to Default workspace.",
                 state_path_.string(), read_err);
        if (snap.exists && !snap.raw_bytes.empty()) {
            std::string bak_err;
            WriteFileAtomic(config_dir_ / "workspace_state.json.corrupt", snap.raw_bytes, &bak_err);
        }
        ResetToFactoryInMemory();
        loaded_from_corrupt_fallback_ = true;
        // Record the corrupt file's hash as baseline so an intentional user save can replace it,
        // while keeping revision 0 cleanly.
        loaded_state_sha256_ = snap.sha256;
        RefreshAllIniBaselineHashesUnlocked();
        initialized_ = true;
        return true;
    }

    if (snap.exists) {
        ApplyFullDiskReloadToInMemory(snap);
        RefreshAllIniBaselineHashesUnlocked();
        initialized_ = true;
        return true;
    }

    // First-time upgrade path: check for legacy imgui.ini and migrate non-destructively.
    RunLegacyMigrationUnlocked();
    RefreshAllIniBaselineHashesUnlocked();
    initialized_ = true;
    return true;
}

const EditorWorkspaceRecord* EditorWorkspaceManager::FindWorkspace(std::string_view workspace_id) const {
    auto it = workspaces_.find(std::string(workspace_id));
    if (it == workspaces_.end()) {
        return nullptr;
    }
    return &it->second;
}

const EditorWorkspaceRecord& EditorWorkspaceManager::GetActiveWorkspace() const {
    if (const auto* rec = FindWorkspace(active_workspace_id_)) {
        return *rec;
    }
    return workspaces_.at("default");
}

std::optional<std::string> EditorWorkspaceManager::ResolveWorkspaceId(std::string_view id_or_name) const {
    const std::string trimmed = TrimDisplayName(id_or_name);
    if (trimmed.empty()) {
        return std::nullopt;
    }
    if (workspaces_.contains(trimmed)) {
        return trimmed;
    }
    const std::string lowered = ToLowerAscii(trimmed);
    for (const auto& spec : GetAllEditorWorkspaceLayoutSpecs()) {
        if (ToLowerAscii(spec.id) == lowered ||
            ToLowerAscii(spec.display_name) == lowered ||
            ToLowerAscii(spec.short_label) == lowered) {
            return std::string(spec.id);
        }
    }
    for (const auto& [id, rec] : workspaces_) {
        if (ToLowerAscii(id) == lowered || ToLowerAscii(rec.display_name) == lowered) {
            return id;
        }
    }
    return std::nullopt;
}

std::vector<EditorWorkspaceRecord> EditorWorkspaceManager::ListBuiltinWorkspaces() const {
    std::vector<EditorWorkspaceRecord> out;
    out.reserve(kEditorWorkspacePresetCount);
    for (const auto& spec : GetAllEditorWorkspaceLayoutSpecs()) {
        if (const auto* rec = FindWorkspace(spec.id)) {
            out.push_back(*rec);
        }
    }
    return out;
}

std::vector<EditorWorkspaceRecord> EditorWorkspaceManager::ListCustomWorkspaces() const {
    std::vector<EditorWorkspaceRecord> out;
    out.reserve(custom_order_.size());
    for (const std::string& id : custom_order_) {
        if (const auto* rec = FindWorkspace(id); rec != nullptr && !rec->is_builtin) {
            out.push_back(*rec);
        }
    }
    return out;
}

bool EditorWorkspaceManager::LoadWorkspaceIni(std::string_view workspace_id,
                                              std::string* out_sanitized_ini,
                                              std::string* out_error) {
    if (out_sanitized_ini != nullptr) {
        out_sanitized_ini->clear();
    }
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (!initialized_) {
        return false;
    }
    const EditorWorkspaceRecord* rec = FindWorkspace(workspace_id);
    if (rec == nullptr || !IsSafeLayoutFilename(rec->ini_filename)) {
        if (out_error != nullptr) {
            *out_error = "Unknown workspace or invalid INI filename.";
        }
        return false;
    }

    ScopedConfigLock lock(lock_path_);
    const std::filesystem::path ini_path = layouts_dir_ / rec->ini_filename;
    std::error_code ec;
    if (!std::filesystem::exists(ini_path, ec)) {
        loaded_ini_sha256_[rec->id] = "";
        return false;
    }

    std::string raw;
    std::string io_err;
    if (!ReadFileBytes(ini_path, &raw, &io_err)) {
        if (out_error != nullptr) {
            *out_error = io_err;
        }
        return false;
    }

    const std::string raw_sha = Sha256Hex(raw);
    const std::string sanitized = SanitizeEditorIniSettings(raw);
    std::string valid_err;
    if (!ValidateSanitizedLayoutIni(sanitized, &valid_err)) {
        if (out_error != nullptr) {
            *out_error = "Corrupt layout file '" + ini_path.string() + "': " + valid_err;
        }
        return false;
    }

    loaded_ini_sha256_[rec->id] = raw_sha;
    if (out_sanitized_ini != nullptr) {
        *out_sanitized_ini = sanitized;
    }
    return true;
}

bool EditorWorkspaceManager::RefreshWorkspaceFromDisk(std::string_view workspace_id) {
    if (!initialized_) {
        return false;
    }
    ScopedConfigLock lock(lock_path_);
    DiskSnapshot disk;
    if (!ReadDiskSnapshotUnlocked(&disk) || !disk.exists || !disk.valid_json) {
        return false;
    }
    const std::string ws_key(workspace_id);
    auto it = disk.workspaces.find(ws_key);
    if (it == disk.workspaces.end()) {
        return false;
    }
    workspaces_[ws_key] = it->second;
    baseline_workspaces_[ws_key] = it->second;
    baseline_workspace_revision_[ws_key] = disk.revision;
    if (!it->second.is_builtin &&
        std::find(custom_order_.begin(), custom_order_.end(), ws_key) == custom_order_.end()) {
        custom_order_.push_back(ws_key);
    }
    return true;
}

EditorWorkspaceSaveResult EditorWorkspaceManager::SaveWorkspaceState(
        std::string_view workspace_id,
        std::string_view sanitized_ini,
        const std::map<std::string, bool>& panel_open,
        float dock_width,
        float dock_height,
        float ui_scale,
        bool modified_from_factory,
        EditorWorkspaceSaveReason reason) {
    EditorWorkspaceSaveResult result;
    if (!initialized_) {
        result.error = "Workspace manager is not initialized.";
        return result;
    }
    const std::string ws_key(workspace_id);
    EditorWorkspaceRecord local_record_copy;
    if (auto local_it = workspaces_.find(ws_key); local_it != workspaces_.end()) {
        local_record_copy = local_it->second;
    } else if (auto base_it = baseline_workspaces_.find(ws_key); base_it != baseline_workspaces_.end()) {
        // Workspace was removed externally and synced out of workspaces_, but this instance still
        // holds a loaded baseline for it — report an explicit conflict (or allow ForceOverwrite).
        local_record_copy = base_it->second;
    } else {
        result.error = "Unknown workspace id: " + ws_key;
        return result;
    }

    const std::string clean_ini = sanitized_ini.empty() ? std::string{} : SanitizeEditorIniSettings(sanitized_ini);
    const std::string clean_ini_sha = clean_ini.empty() ? std::string{} : Sha256Hex(clean_ini);
    const auto normalized_open = NormalizePanelOpenMap(panel_open, local_record_copy.fallback_preset);

    ScopedConfigLock lock(lock_path_);

    DiskSnapshot disk;
    std::string disk_err;
    const bool disk_ok = ReadDiskSnapshotUnlocked(&disk, &disk_err);
    const bool repairing_same_corrupt_file =
            loaded_from_corrupt_fallback_ && disk.exists && !disk_ok &&
            !loaded_state_sha256_.empty() && disk.sha256 == loaded_state_sha256_;
    const bool state_changed_externally =
            disk.exists && !repairing_same_corrupt_file &&
            (!disk_ok || loaded_state_sha256_.empty() ||
             disk.sha256 != loaded_state_sha256_ || disk.revision != loaded_revision_);

    const std::filesystem::path ini_path = layouts_dir_ / local_record_copy.ini_filename;
    std::string existing_ini_raw;
    const bool existing_ini_ok = ReadFileBytes(ini_path, &existing_ini_raw);
    const std::string disk_ini_sha = existing_ini_ok ? Sha256Hex(existing_ini_raw) : std::string{};
    const std::string baseline_ini_sha =
            loaded_ini_sha256_.contains(ws_key) ? loaded_ini_sha256_[ws_key] : std::string{};
    const bool ini_changed_externally = (disk_ini_sha != baseline_ini_sha);
    const std::uint64_t ws_local_revision = GetBaselineRevisionForWorkspace(ws_key);

    auto make_conflict = [&](const std::string& msg) {
        EditorWorkspaceConflictInfo info;
        info.detected = true;
        info.message = msg;
        info.local_revision = ws_local_revision;
        info.disk_revision = disk.revision;
        info.disk_writer_instance_id = disk.last_writer_instance_id;
        info.conflicting_workspace_id = ws_key;
        last_conflict_ = info;
        result.ok = false;
        result.conflict_detected = true;
        result.conflict = info;
        result.error = msg;
    };

    DiskSnapshot target_snap;
    bool initialized_fresh_disk_snapshot = false;
    if (reason == EditorWorkspaceSaveReason::ForceOverwrite) {
        // Explicit overwrite is strictly scoped to ws_key: read the latest valid disk snapshot
        // under lock so other workspaces, external custom presets, and global preferences stay intact.
        if (disk.exists && disk_ok && disk.valid_json) {
            target_snap = disk;
            if (!target_snap.workspaces.contains(ws_key)) {
                target_snap.workspaces[ws_key] = local_record_copy;
                if (!local_record_copy.is_builtin &&
                    std::find(target_snap.custom_order.begin(), target_snap.custom_order.end(), ws_key) ==
                            target_snap.custom_order.end()) {
                    target_snap.custom_order.push_back(ws_key);
                }
            }
            result.merged_external_changes = state_changed_externally;
        } else {
            if (disk.exists && !disk.raw_bytes.empty()) {
                std::string bak_err;
                WriteFileAtomic(config_dir_ / "workspace_state.json.corrupt", disk.raw_bytes, &bak_err);
            }
            target_snap = BuildSnapshotFromInMemory();
            initialized_fresh_disk_snapshot = true;
        }
        target_snap.revision = std::max(loaded_revision_, disk.revision) + 1;
    } else if (!disk.exists || repairing_same_corrupt_file) {
        if (ini_changed_externally) {
            make_conflict("Workspace '" + local_record_copy.display_name +
                          "' layout file on disk was modified externally; refusing to overwrite.");
            return result;
        }
        target_snap = BuildSnapshotFromInMemory();
        target_snap.revision = loaded_revision_ + 1;
        initialized_fresh_disk_snapshot = true;
    } else {
        if (!disk_ok || !disk.valid_json) {
            make_conflict("Workspace state file on disk was modified externally and is unreadable; "
                          "refusing to overwrite.");
            return result;
        }
        auto disk_ws_it = disk.workspaces.find(ws_key);
        if (disk_ws_it == disk.workspaces.end()) {
            make_conflict("Workspace '" + local_record_copy.display_name +
                          "' was removed by another Gobot instance; refusing to overwrite disk state.");
            return result;
        }
        // Always compare the target workspace against THIS instance's actually loaded baseline for
        // ws_key (not merely loaded_revision_), so prior metadata writes (e.g. SetGlobalPreferences)
        // never bypass conflict protection for an unreloaded workspace.
        const auto base_ws_it = baseline_workspaces_.find(ws_key);
        const bool ws_meta_changed_externally =
                (base_ws_it == baseline_workspaces_.end()) ||
                !WorkspaceRecordContentEquals(disk_ws_it->second, base_ws_it->second);
        if (ini_changed_externally || ws_meta_changed_externally) {
            make_conflict("Workspace '" + local_record_copy.display_name +
                          "' was modified by another Gobot instance (disk rev " +
                          std::to_string(disk.revision) + " vs local rev " +
                          std::to_string(ws_local_revision) +
                          "); kept newer disk configuration.");
            return result;
        }

        // Start from the latest valid disk snapshot so unrelated workspaces, external custom
        // presets, and external global preferences are preserved cleanly.
        target_snap = disk;
        target_snap.revision = std::max(loaded_revision_, disk.revision) + 1;
        if (reason == EditorWorkspaceSaveReason::WorkspaceSwitch ||
            reason == EditorWorkspaceSaveReason::ExplicitUserSave) {
            if (disk.active_workspace_id == baseline_active_workspace_id_) {
                target_snap.active_workspace_id = active_workspace_id_;
            }
            if (disk.lock_layout == baseline_lock_layout_) {
                target_snap.lock_layout = lock_layout_;
            }
            if (disk.allow_os_floating_viewports == baseline_os_viewports_) {
                target_snap.allow_os_floating_viewports = allow_os_floating_viewports_;
            }
        }
        result.merged_external_changes = state_changed_externally;
    }

    // Write target workspace's sanitized INI atomically if provided.
    std::string io_err;
    std::string effective_ini_sha = disk_ini_sha;
    if (!clean_ini.empty()) {
        if (clean_ini_sha != disk_ini_sha || !existing_ini_ok) {
            if (!WriteFileAtomic(ini_path, clean_ini, &io_err)) {
                result.error = io_err;
                return result;
            }
            effective_ini_sha = clean_ini_sha;
        }
    }

    auto& rec_out = target_snap.workspaces[ws_key];
    rec_out.panel_open = normalized_open;
    rec_out.modified_from_factory = modified_from_factory;
    if (!effective_ini_sha.empty()) {
        rec_out.ini_sha256 = effective_ini_sha;
    }
    if (dock_width > 64.0f && dock_height > 64.0f) {
        target_snap.last_dock_width = dock_width;
        target_snap.last_dock_height = dock_height;
    }
    if (ui_scale >= 0.75f && ui_scale <= 4.0f) {
        target_snap.last_ui_scale = ui_scale;
    }

    std::string written_sha;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        result.error = io_err;
        return result;
    }

    target_snap.sha256 = written_sha;
    SyncDiskViewPreservingBaselines(target_snap);
    // Update baseline ONLY for ws_key (never for unreloaded sibling workspaces).
    baseline_workspaces_[ws_key] = target_snap.workspaces.at(ws_key);
    loaded_ini_sha256_[ws_key] = effective_ini_sha;
    baseline_workspace_revision_[ws_key] = target_snap.revision;
    if (initialized_fresh_disk_snapshot) {
        baseline_active_workspace_id_ = target_snap.active_workspace_id;
        baseline_lock_layout_ = target_snap.lock_layout;
        baseline_os_viewports_ = target_snap.allow_os_floating_viewports;
    }
    loaded_from_corrupt_fallback_ = false;
    if (!last_conflict_.detected || last_conflict_.conflicting_workspace_id == ws_key) {
        last_conflict_ = {};
    }
    result.ok = true;
    return result;
}

EditorWorkspaceSaveResult EditorWorkspaceManager::SetActiveWorkspace(
        std::string_view workspace_id,
        bool persist,
        EditorWorkspaceSaveReason reason) {
    EditorWorkspaceSaveResult result;
    const std::string ws_key(workspace_id);
    if (!workspaces_.contains(ws_key)) {
        result.error = "Unknown workspace id: " + ws_key;
        return result;
    }
    active_workspace_id_ = ws_key;
    if (!persist || !initialized_) {
        result.ok = true;
        return result;
    }

    ScopedConfigLock lock(lock_path_);
    DiskSnapshot disk;
    std::string disk_err;
    const bool disk_ok = ReadDiskSnapshotUnlocked(&disk, &disk_err);
    const bool repairing_same_corrupt_file =
            loaded_from_corrupt_fallback_ && disk.exists && !disk_ok &&
            !loaded_state_sha256_.empty() && disk.sha256 == loaded_state_sha256_;
    const bool state_changed_externally =
            disk.exists && !repairing_same_corrupt_file &&
            (!disk_ok || loaded_state_sha256_.empty() ||
             disk.sha256 != loaded_state_sha256_ || disk.revision != loaded_revision_);

    DiskSnapshot target_snap;
    if (disk.exists && disk_ok && disk.valid_json) {
        if (!disk.workspaces.contains(ws_key)) {
            last_conflict_ = EditorWorkspaceConflictInfo{
                    true,
                    "Workspace state was modified externally; kept newer disk state.",
                    GetBaselineRevisionForWorkspace(ws_key),
                    disk.revision,
                    disk.last_writer_instance_id,
                    ws_key,
            };
            result.conflict_detected = true;
            result.conflict = last_conflict_;
            result.error = last_conflict_.message;
            return result;
        }
        // Merge active_workspace_id onto latest disk snapshot (preserving external workspaces/prefs).
        target_snap = disk;
        if (reason != EditorWorkspaceSaveReason::AutoShutdown || !state_changed_externally) {
            target_snap.active_workspace_id = ws_key;
        }
        target_snap.revision = std::max(loaded_revision_, disk.revision) + 1;
        result.merged_external_changes = state_changed_externally;
    } else if (disk.exists && !repairing_same_corrupt_file &&
               reason != EditorWorkspaceSaveReason::ForceOverwrite) {
        last_conflict_ = EditorWorkspaceConflictInfo{
                true,
                "Workspace state was modified externally; kept newer disk state.",
                loaded_revision_,
                disk.revision,
                disk.last_writer_instance_id,
                ws_key,
        };
        result.conflict_detected = true;
        result.conflict = last_conflict_;
        result.error = last_conflict_.message;
        return result;
    } else {
        target_snap = BuildSnapshotFromInMemory();
        target_snap.active_workspace_id = ws_key;
        target_snap.revision = std::max(loaded_revision_, disk.revision) + 1;
    }

    std::string written_sha;
    std::string io_err;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        result.error = io_err;
        return result;
    }
    target_snap.sha256 = written_sha;
    SyncDiskViewPreservingBaselines(target_snap);
    baseline_active_workspace_id_ = target_snap.active_workspace_id;
    loaded_from_corrupt_fallback_ = false;
    result.ok = true;
    return result;
}

EditorWorkspaceSaveResult EditorWorkspaceManager::SetGlobalPreferences(
        bool lock_layout,
        bool allow_os_floating_viewports,
        EditorWorkspaceSaveReason reason) {
    EditorWorkspaceSaveResult result;
    lock_layout_ = lock_layout;
    allow_os_floating_viewports_ = allow_os_floating_viewports;
    if (!initialized_) {
        result.ok = true;
        return result;
    }

    ScopedConfigLock lock(lock_path_);
    DiskSnapshot disk;
    std::string disk_err;
    const bool disk_ok = ReadDiskSnapshotUnlocked(&disk, &disk_err);
    const bool repairing_same_corrupt_file =
            loaded_from_corrupt_fallback_ && disk.exists && !disk_ok &&
            !loaded_state_sha256_.empty() && disk.sha256 == loaded_state_sha256_;
    const bool state_changed_externally =
            disk.exists && !repairing_same_corrupt_file &&
            (!disk_ok || loaded_state_sha256_.empty() ||
             disk.sha256 != loaded_state_sha256_ || disk.revision != loaded_revision_);

    DiskSnapshot target_snap;
    if (disk.exists && disk_ok && disk.valid_json) {
        target_snap = disk;
        target_snap.lock_layout = lock_layout;
        target_snap.allow_os_floating_viewports = allow_os_floating_viewports;
        target_snap.revision = std::max(loaded_revision_, disk.revision) + 1;
        result.merged_external_changes = state_changed_externally;
    } else if (disk.exists && !repairing_same_corrupt_file &&
               reason != EditorWorkspaceSaveReason::ForceOverwrite) {
        last_conflict_ = EditorWorkspaceConflictInfo{
                true,
                "External workspace state modification prevented saving preferences.",
                loaded_revision_,
                disk.revision,
                disk.last_writer_instance_id,
                active_workspace_id_,
        };
        result.conflict_detected = true;
        result.conflict = last_conflict_;
        result.error = last_conflict_.message;
        return result;
    } else {
        target_snap = BuildSnapshotFromInMemory();
        target_snap.lock_layout = lock_layout;
        target_snap.allow_os_floating_viewports = allow_os_floating_viewports;
        target_snap.revision = std::max(loaded_revision_, disk.revision) + 1;
    }

    std::string written_sha;
    std::string io_err;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        result.error = io_err;
        return result;
    }
    target_snap.sha256 = written_sha;
    // Never refresh unreloaded workspace layout baselines when updating global preferences!
    SyncDiskViewPreservingBaselines(target_snap);
    baseline_lock_layout_ = lock_layout_;
    baseline_os_viewports_ = allow_os_floating_viewports_;
    loaded_from_corrupt_fallback_ = false;
    result.ok = true;
    return result;
}

EditorWorkspaceSaveResult EditorWorkspaceManager::SaveCurrentLayoutAs(
        std::string_view display_name,
        std::string_view sanitized_ini,
        const std::map<std::string, bool>& panel_open,
        float dock_width,
        float dock_height,
        float ui_scale,
        std::string* out_workspace_id) {
    EditorWorkspaceSaveResult result;
    const std::string trimmed = TrimDisplayName(display_name);
    if (trimmed.empty()) {
        result.error = "Layout name cannot be empty.";
        return result;
    }
    if (trimmed.size() > 64) {
        result.error = "Layout name must be 64 characters or fewer.";
        return result;
    }

    const std::string clean_ini = SanitizeEditorIniSettings(sanitized_ini);
    std::string valid_err;
    if (!ValidateSanitizedLayoutIni(clean_ini, &valid_err)) {
        result.error = "Cannot save layout: " + valid_err;
        return result;
    }

    if (!initialized_) {
        if (HasDisplayNameCollision(trimmed, "", workspaces_)) {
            result.error = "A workspace named '" + trimmed + "' already exists.";
            return result;
        }
        const std::string new_id = GenerateUniqueCustomId(trimmed, workspaces_);
        EditorWorkspaceRecord rec;
        rec.id = new_id;
        rec.display_name = trimmed;
        rec.is_builtin = false;
        rec.fallback_preset = EditorWorkspacePreset::Default;
        rec.ini_filename = new_id + ".ini";
        rec.ini_sha256 = Sha256Hex(clean_ini);
        rec.modified_from_factory = true;
        rec.panel_open = NormalizePanelOpenMap(panel_open, EditorWorkspacePreset::Default);
        workspaces_[new_id] = std::move(rec);
        custom_order_.push_back(new_id);
        active_workspace_id_ = new_id;
        if (out_workspace_id != nullptr) {
            *out_workspace_id = new_id;
        }
        result.ok = true;
        return result;
    }

    ScopedConfigLock lock(lock_path_);
    DiskSnapshot disk;
    std::string disk_err;
    const bool disk_ok = ReadDiskSnapshotUnlocked(&disk, &disk_err);
    const bool repairing_same_corrupt_file =
            loaded_from_corrupt_fallback_ && disk.exists && !disk_ok &&
            !loaded_state_sha256_.empty() && disk.sha256 == loaded_state_sha256_;
    if (disk.exists && !disk_ok && !repairing_same_corrupt_file) {
        last_conflict_ = EditorWorkspaceConflictInfo{
                true,
                "Workspace state file on disk was modified externally and is unreadable; refusing to overwrite.",
                loaded_revision_,
                disk.revision,
                disk.last_writer_instance_id,
                active_workspace_id_,
        };
        result.conflict_detected = true;
        result.conflict = last_conflict_;
        result.error = last_conflict_.message;
        return result;
    }
    DiskSnapshot target_snap = (disk.exists && disk_ok && disk.valid_json)
                                       ? disk
                                       : BuildSnapshotFromInMemory();
    if (disk.exists && disk_ok && disk.valid_json &&
        (disk.sha256 != loaded_state_sha256_ || disk.revision != loaded_revision_)) {
        result.merged_external_changes = true;
    }

    if (HasDisplayNameCollision(trimmed, "", target_snap.workspaces)) {
        result.error = "A workspace named '" + trimmed + "' already exists.";
        return result;
    }

    const std::string new_id = GenerateUniqueCustomId(trimmed, target_snap.workspaces);
    const std::string ini_file = new_id + ".ini";
    std::string io_err;
    if (!WriteFileAtomic(layouts_dir_ / ini_file, clean_ini, &io_err)) {
        result.error = io_err;
        return result;
    }

    EditorWorkspaceRecord rec;
    rec.id = new_id;
    rec.display_name = trimmed;
    rec.is_builtin = false;
    rec.is_migrated = false;
    rec.fallback_preset = EditorWorkspacePreset::Default;
    rec.ini_filename = ini_file;
    rec.ini_sha256 = Sha256Hex(clean_ini);
    rec.modified_from_factory = true;
    rec.panel_open = NormalizePanelOpenMap(panel_open, EditorWorkspacePreset::Default);

    target_snap.workspaces[new_id] = rec;
    target_snap.custom_order.push_back(new_id);
    target_snap.active_workspace_id = new_id;
    if (dock_width > 64.0f && dock_height > 64.0f) {
        target_snap.last_dock_width = dock_width;
        target_snap.last_dock_height = dock_height;
    }
    if (ui_scale >= 0.75f && ui_scale <= 4.0f) {
        target_snap.last_ui_scale = ui_scale;
    }
    target_snap.revision = std::max(loaded_revision_, target_snap.revision) + 1;

    std::string written_sha;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        std::error_code rm_ec;
        std::filesystem::remove(layouts_dir_ / ini_file, rm_ec);
        result.error = io_err;
        return result;
    }

    target_snap.sha256 = written_sha;
    SyncDiskViewPreservingBaselines(target_snap);
    active_workspace_id_ = new_id;
    baseline_active_workspace_id_ = new_id;
    baseline_workspaces_[new_id] = rec;
    loaded_ini_sha256_[new_id] = rec.ini_sha256;
    baseline_workspace_revision_[new_id] = target_snap.revision;
    loaded_from_corrupt_fallback_ = false;
    if (out_workspace_id != nullptr) {
        *out_workspace_id = new_id;
    }
    result.ok = true;
    return result;
}

EditorWorkspaceSaveResult EditorWorkspaceManager::RenameCustomWorkspace(
        std::string_view workspace_id,
        std::string_view new_display_name) {
    EditorWorkspaceSaveResult result;
    const std::string ws_key(workspace_id);
    const std::string trimmed = TrimDisplayName(new_display_name);
    if (trimmed.empty() || trimmed.size() > 64) {
        result.error = "Layout name must be between 1 and 64 characters.";
        return result;
    }
    auto it = workspaces_.find(ws_key);
    if (it == workspaces_.end() || it->second.is_builtin) {
        result.error = "Only custom workspaces can be renamed.";
        return result;
    }

    if (!initialized_) {
        if (HasDisplayNameCollision(trimmed, ws_key, workspaces_)) {
            result.error = "A workspace named '" + trimmed + "' already exists.";
            return result;
        }
        it->second.display_name = trimmed;
        result.ok = true;
        return result;
    }

    ScopedConfigLock lock(lock_path_);
    DiskSnapshot disk;
    std::string disk_err;
    const bool disk_ok = ReadDiskSnapshotUnlocked(&disk, &disk_err);
    const bool repairing_same_corrupt_file =
            loaded_from_corrupt_fallback_ && disk.exists && !disk_ok &&
            !loaded_state_sha256_.empty() && disk.sha256 == loaded_state_sha256_;
    if (disk.exists && !disk_ok && !repairing_same_corrupt_file) {
        result.conflict_detected = true;
        result.error = "Workspace state file on disk was modified externally and is unreadable.";
        return result;
    }
    DiskSnapshot target_snap = (disk.exists && disk_ok && disk.valid_json)
                                       ? disk
                                       : BuildSnapshotFromInMemory();

    auto disk_it = target_snap.workspaces.find(ws_key);
    if (disk_it == target_snap.workspaces.end() || disk_it->second.is_builtin) {
        result.conflict_detected = true;
        result.error = "Custom workspace no longer exists on disk.";
        return result;
    }
    if (HasDisplayNameCollision(trimmed, ws_key, target_snap.workspaces)) {
        result.error = "A workspace named '" + trimmed + "' already exists.";
        return result;
    }
    disk_it->second.display_name = trimmed;
    target_snap.revision = std::max(loaded_revision_, target_snap.revision) + 1;

    std::string written_sha;
    std::string io_err;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        result.error = io_err;
        return result;
    }
    target_snap.sha256 = written_sha;
    SyncDiskViewPreservingBaselines(target_snap);
    if (auto base_it = baseline_workspaces_.find(ws_key); base_it != baseline_workspaces_.end()) {
        base_it->second.display_name = trimmed;
    }
    loaded_from_corrupt_fallback_ = false;
    result.ok = true;
    return result;
}

EditorWorkspaceSaveResult EditorWorkspaceManager::DeleteCustomWorkspace(std::string_view workspace_id) {
    EditorWorkspaceSaveResult result;
    const std::string ws_key(workspace_id);
    auto it = workspaces_.find(ws_key);
    if (it == workspaces_.end() || it->second.is_builtin) {
        result.error = "Built-in workspaces cannot be deleted.";
        return result;
    }

    if (!initialized_) {
        workspaces_.erase(it);
        custom_order_.erase(std::remove(custom_order_.begin(), custom_order_.end(), ws_key),
                            custom_order_.end());
        if (active_workspace_id_ == ws_key) {
            active_workspace_id_ = "default";
        }
        result.ok = true;
        return result;
    }

    ScopedConfigLock lock(lock_path_);
    DiskSnapshot disk;
    std::string disk_err;
    const bool disk_ok = ReadDiskSnapshotUnlocked(&disk, &disk_err);
    const bool repairing_same_corrupt_file =
            loaded_from_corrupt_fallback_ && disk.exists && !disk_ok &&
            !loaded_state_sha256_.empty() && disk.sha256 == loaded_state_sha256_;
    if (disk.exists && !disk_ok && !repairing_same_corrupt_file) {
        result.conflict_detected = true;
        result.error = "Workspace state file on disk was modified externally and is unreadable.";
        return result;
    }
    DiskSnapshot target_snap = (disk.exists && disk_ok && disk.valid_json)
                                       ? disk
                                       : BuildSnapshotFromInMemory();

    auto disk_it = target_snap.workspaces.find(ws_key);
    if (disk_it == target_snap.workspaces.end() || disk_it->second.is_builtin) {
        result.error = "Custom workspace does not exist on disk.";
        return result;
    }
    const std::string ini_file = disk_it->second.ini_filename;
    target_snap.workspaces.erase(disk_it);
    target_snap.custom_order.erase(
            std::remove(target_snap.custom_order.begin(), target_snap.custom_order.end(), ws_key),
            target_snap.custom_order.end());
    const bool cleared_disk_active = (target_snap.active_workspace_id == ws_key);
    if (cleared_disk_active) {
        target_snap.active_workspace_id = "default";
    }
    target_snap.revision = std::max(loaded_revision_, target_snap.revision) + 1;

    std::string written_sha;
    std::string io_err;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        result.error = io_err;
        return result;
    }

    if (IsSafeLayoutFilename(ini_file)) {
        std::error_code rm_ec;
        const auto ini_path = layouts_dir_ / ini_file;
        if (IsRegularNonSymlinkFile(ini_path)) {
            std::filesystem::remove(ini_path, rm_ec);
        }
    }

    target_snap.sha256 = written_sha;
    SyncDiskViewPreservingBaselines(target_snap);
    baseline_workspaces_.erase(ws_key);
    loaded_ini_sha256_.erase(ws_key);
    baseline_workspace_revision_.erase(ws_key);
    if (active_workspace_id_ == ws_key) {
        active_workspace_id_ = "default";
    }
    if (cleared_disk_active) {
        baseline_active_workspace_id_ = "default";
    }
    loaded_from_corrupt_fallback_ = false;
    result.ok = true;
    return result;
}

EditorWorkspaceSaveResult EditorWorkspaceManager::ResetBuiltinWorkspaceToFactory(
        std::string_view workspace_id) {
    EditorWorkspaceSaveResult result;
    const std::string ws_key(workspace_id);
    auto it = workspaces_.find(ws_key);
    if (it == workspaces_.end() || !it->second.is_builtin) {
        result.error = "Workspace is not a built-in preset.";
        return result;
    }

    const EditorWorkspacePreset preset = it->second.fallback_preset;
    if (!initialized_) {
        it->second.ini_sha256.clear();
        it->second.modified_from_factory = false;
        it->second.panel_open = MakeFactoryPanelOpenMap(preset);
        result.ok = true;
        return result;
    }

    ScopedConfigLock lock(lock_path_);
    DiskSnapshot disk;
    std::string disk_err;
    const bool disk_ok = ReadDiskSnapshotUnlocked(&disk, &disk_err);
    const bool repairing_same_corrupt_file =
            loaded_from_corrupt_fallback_ && disk.exists && !disk_ok &&
            !loaded_state_sha256_.empty() && disk.sha256 == loaded_state_sha256_;
    if (disk.exists && !disk_ok && !repairing_same_corrupt_file) {
        result.conflict_detected = true;
        result.error = "Workspace state file on disk was modified externally and is unreadable.";
        return result;
    }
    DiskSnapshot target_snap = (disk.exists && disk_ok && disk.valid_json)
                                       ? disk
                                       : BuildSnapshotFromInMemory();

    auto& rec = target_snap.workspaces[ws_key];
    rec.ini_sha256.clear();
    rec.modified_from_factory = false;
    rec.panel_open = MakeFactoryPanelOpenMap(preset);
    if (IsSafeLayoutFilename(rec.ini_filename)) {
        std::error_code rm_ec;
        const auto ini_path = layouts_dir_ / rec.ini_filename;
        if (IsRegularNonSymlinkFile(ini_path)) {
            std::filesystem::remove(ini_path, rm_ec);
        }
    }
    target_snap.revision = std::max(loaded_revision_, target_snap.revision) + 1;

    std::string written_sha;
    std::string io_err;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        result.error = io_err;
        return result;
    }

    target_snap.sha256 = written_sha;
    SyncDiskViewPreservingBaselines(target_snap);
    baseline_workspaces_[ws_key] = target_snap.workspaces.at(ws_key);
    loaded_ini_sha256_[ws_key] = "";
    baseline_workspace_revision_[ws_key] = target_snap.revision;
    loaded_from_corrupt_fallback_ = false;
    if (!last_conflict_.detected || last_conflict_.conflicting_workspace_id == ws_key) {
        last_conflict_ = {};
    }
    result.ok = true;
    return result;
}

EditorWorkspaceSaveResult EditorWorkspaceManager::RestoreFactoryBuiltins() {
    EditorWorkspaceSaveResult result;
    if (!initialized_) {
        for (const auto& spec : GetAllEditorWorkspaceLayoutSpecs()) {
            auto& rec = workspaces_[spec.id];
            rec.ini_sha256.clear();
            rec.modified_from_factory = false;
            rec.panel_open = MakeFactoryPanelOpenMap(spec.preset);
        }
        lock_layout_ = false;
        active_workspace_id_ = "default";
        result.ok = true;
        return result;
    }

    ScopedConfigLock lock(lock_path_);
    DiskSnapshot disk;
    std::string disk_err;
    const bool disk_ok = ReadDiskSnapshotUnlocked(&disk, &disk_err);
    // Start from latest disk snapshot so ALL user custom workspaces (P1-3) are 100% preserved!
    if (disk.exists && !disk_ok && !disk.raw_bytes.empty()) {
        std::string bak_err;
        WriteFileAtomic(config_dir_ / "workspace_state.json.corrupt", disk.raw_bytes, &bak_err);
    }
    DiskSnapshot target_snap = (disk.exists && disk_ok && disk.valid_json)
                                       ? disk
                                       : BuildSnapshotFromInMemory();

    for (const auto& spec : GetAllEditorWorkspaceLayoutSpecs()) {
        auto& rec = target_snap.workspaces[spec.id];
        rec.id = spec.id;
        rec.display_name = spec.display_name;
        rec.is_builtin = true;
        rec.is_migrated = false;
        rec.fallback_preset = spec.preset;
        rec.ini_filename = std::string("builtin_") + spec.id + ".ini";
        rec.ini_sha256.clear();
        rec.modified_from_factory = false;
        rec.panel_open = MakeFactoryPanelOpenMap(spec.preset);

        std::error_code rm_ec;
        const auto ini_path = layouts_dir_ / rec.ini_filename;
        if (IsRegularNonSymlinkFile(ini_path)) {
            std::filesystem::remove(ini_path, rm_ec);
        }
    }

    target_snap.lock_layout = false;
    target_snap.active_workspace_id = "default";
    target_snap.revision = std::max(loaded_revision_, target_snap.revision) + 1;

    std::string written_sha;
    std::string io_err;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        result.error = io_err;
        return result;
    }

    target_snap.sha256 = written_sha;
    SyncDiskViewPreservingBaselines(target_snap);
    active_workspace_id_ = "default";
    baseline_active_workspace_id_ = "default";
    lock_layout_ = false;
    baseline_lock_layout_ = false;
    for (const auto& spec : GetAllEditorWorkspaceLayoutSpecs()) {
        baseline_workspaces_[spec.id] = target_snap.workspaces.at(spec.id);
        loaded_ini_sha256_[spec.id] = "";
        baseline_workspace_revision_[spec.id] = target_snap.revision;
    }
    loaded_from_corrupt_fallback_ = false;
    last_conflict_ = {};
    result.ok = true;
    return result;
}

bool EditorWorkspaceManager::ReloadFromDisk(std::string* out_error) {
    if (!initialized_) {
        return false;
    }
    ScopedConfigLock lock(lock_path_);
    DiskSnapshot snap;
    std::string err;
    if (!ReadDiskSnapshotUnlocked(&snap, &err)) {
        if (out_error != nullptr) {
            *out_error = err;
        }
        return false;
    }
    if (snap.exists && snap.valid_json) {
        ApplyFullDiskReloadToInMemory(snap);
    } else {
        ResetToFactoryInMemory();
    }
    RefreshAllIniBaselineHashesUnlocked();
    loaded_from_corrupt_fallback_ = false;
    last_conflict_ = {};
    return true;
}

} // namespace gobot
