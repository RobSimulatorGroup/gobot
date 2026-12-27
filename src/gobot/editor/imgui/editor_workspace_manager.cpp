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
#include <unordered_set>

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
                     std::string* out_error = nullptr);

void FsyncDirectoryBestEffort(const std::filesystem::path& dir) {
#ifndef _WIN32
    if (dir.empty()) {
        return;
    }
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd >= 0) {
        (void)::fsync(fd);
        ::close(fd);
    }
#else
    (void)dir;
#endif
}

bool WriteAndVerifyVersionedIniFile(const std::filesystem::path& ini_path,
                                    std::string_view bytes,
                                    std::string_view expected_sha256,
                                    std::string* out_error = nullptr) {
    if (!WriteFileAtomic(ini_path, bytes, out_error)) {
        return false;
    }
    std::string read_back;
    std::string verify_err;
    if (!ReadFileBytes(ini_path, &read_back, &verify_err) ||
        read_back != bytes ||
        Sha256Hex(read_back) != expected_sha256) {
        std::error_code rm_ec;
        std::filesystem::remove(ini_path, rm_ec);
        if (out_error != nullptr) {
            *out_error = "Written layout INI verification failed for '" + ini_path.string() +
                         "'" + (verify_err.empty() ? "." : (": " + verify_err));
        }
        return false;
    }
    return true;
}

bool IsLowerHexString(std::string_view s) {
    if (s.empty()) {
        return false;
    }
    for (unsigned char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool IsDigitsString(std::string_view s) {
    if (s.empty()) {
        return false;
    }
    for (unsigned char c : s) {
        if (!(c >= '0' && c <= '9')) {
            return false;
        }
    }
    return true;
}

// Strict matcher for versioned INI filenames created by EditorWorkspaceManager:
//   (builtin_<slug> | custom_<slug>).r<digits>_<12hex>[_<digits>].ini
// Returns the embedded 12-hex content hash prefix when valid.
std::optional<std::string> ExtractManagedVersionedIniHashPrefix(std::string_view filename) {
    if (!EditorWorkspaceManager::IsSafeLayoutFilename(filename)) {
        return std::nullopt;
    }
    if (filename.substr(0, 8) != "builtin_" && filename.substr(0, 7) != "custom_") {
        return std::nullopt;
    }
    const std::size_t dot_r = filename.find(".r");
    if (dot_r == std::string_view::npos || dot_r < 8) {
        return std::nullopt;
    }
    const std::string_view rest = filename.substr(dot_r + 2, filename.size() - (dot_r + 2) - 4);
    const std::size_t under1 = rest.find('_');
    if (under1 == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string_view rev_part = rest.substr(0, under1);
    if (!IsDigitsString(rev_part)) {
        return std::nullopt;
    }
    const std::string_view after_rev = rest.substr(under1 + 1);
    const std::size_t under2 = after_rev.find('_');
    if (under2 == std::string_view::npos) {
        if (after_rev.size() == 12 && IsLowerHexString(after_rev)) {
            return std::string(after_rev);
        }
        return std::nullopt;
    }
    const std::string_view hash_part = after_rev.substr(0, under2);
    const std::string_view suffix_part = after_rev.substr(under2 + 1);
    if (hash_part.size() == 12 && IsLowerHexString(hash_part) && IsDigitsString(suffix_part)) {
        return std::string(hash_part);
    }
    return std::nullopt;
}

bool IsManagedVersionedLayoutFilename(std::string_view filename) {
    return ExtractManagedVersionedIniHashPrefix(filename).has_value();
}

std::string MakeVersionedLayoutFilename(std::string_view workspace_id,
                                        bool is_builtin,
                                        std::uint64_t target_revision,
                                        std::string_view content_sha256,
                                        const std::filesystem::path& layouts_dir) {
    std::string base;
    if (is_builtin) {
        base = "builtin_" + std::string(workspace_id);
    } else if (workspace_id == "migrated_previous") {
        base = "custom_migrated_previous";
    } else {
        base = std::string(workspace_id);
    }
    const std::string short_hash =
            content_sha256.size() >= 12 ? std::string(content_sha256.substr(0, 12))
                                        : std::string(content_sha256);
    const std::string stem = base + ".r" + std::to_string(target_revision) + "_" + short_hash;
    std::string candidate = stem + ".ini";
    std::error_code ec;
    int collision_suffix = 2;
    while (std::filesystem::exists(layouts_dir / candidate, ec)) {
        candidate = stem + "_" + std::to_string(collision_suffix++) + ".ini";
    }
    return candidate;
}

bool IsFilenameReferencedBySnapshot(
        std::string_view filename,
        const std::map<std::string, EditorWorkspaceRecord>& workspaces) {
    if (filename.empty()) {
        return false;
    }
    for (const auto& [_, rec] : workspaces) {
        if (rec.ini_filename == filename) {
            return true;
        }
    }
    return false;
}

void RemoveUnreferencedIniBestEffort(
        const std::filesystem::path& layouts_dir,
        std::string_view filename,
        const std::map<std::string, EditorWorkspaceRecord>& committed_workspaces) {
    if (filename.empty() || !EditorWorkspaceManager::IsSafeLayoutFilename(filename)) {
        return;
    }
    if (IsFilenameReferencedBySnapshot(filename, committed_workspaces)) {
        return;
    }
    const std::filesystem::path ini_path = layouts_dir / std::string(filename);
    if (!IsRegularNonSymlinkFile(ini_path)) {
        return;
    }
    std::error_code rm_ec;
    std::filesystem::remove(ini_path, rm_ec);
}

bool WriteFileAtomic(const std::filesystem::path& target,
                     std::string_view bytes,
                     std::string* out_error) {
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
    FsyncDirectoryBestEffort(parent);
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

// Dear ImGui's DockContextBuildAddWindowsToNodes() asserts `node != NULL` and dereferences it in
// Release builds if a [Window] references a DockId that does not exist in [Docking][Data]. Strip
// any dangling DockId lines before feeding INI text to ImGui::LoadIniSettingsFromMemory() so
// hand-edited or partial INI files can never crash the Editor (SanitizeEditorDockLayout then
// re-docks those panels cleanly into their canonical slots).
std::string StripDanglingWindowDockIds(std::string_view sanitized_ini) {
    std::unordered_set<std::uint32_t> declared_dock_ids;
    {
        bool in_docking_data = false;
        std::size_t pos = 0;
        while (pos < sanitized_ini.size()) {
            std::size_t line_end = sanitized_ini.find('\n', pos);
            const bool has_nl = (line_end != std::string_view::npos);
            if (!has_nl) {
                line_end = sanitized_ini.size();
            }
            std::string_view line = sanitized_ini.substr(pos, line_end - pos);
            if (!line.empty() && line.back() == '\r') {
                line.remove_suffix(1);
            }
            pos = has_nl ? (line_end + 1) : sanitized_ini.size();

            if (line.size() >= 4 && line.front() == '[' && line.back() == ']') {
                in_docking_data = (line == "[Docking][Data]");
                continue;
            }
            if (!in_docking_data) {
                continue;
            }
            std::string line_str(line);
            const char* p = line_str.c_str();
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (std::strncmp(p, "DockNode", 8) == 0) {
                p += 8;
            } else if (std::strncmp(p, "DockSpace", 9) == 0) {
                p += 9;
            } else {
                continue;
            }
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            unsigned int node_id = 0;
            int consumed = 0;
            if (std::sscanf(p, "ID=0x%08X%n", &node_id, &consumed) == 1 && node_id != 0) {
                declared_dock_ids.insert(static_cast<std::uint32_t>(node_id));
            }
        }
    }

    std::string out;
    out.reserve(sanitized_ini.size());
    bool in_window_section = false;
    std::size_t pos = 0;
    while (pos < sanitized_ini.size()) {
        std::size_t line_end = sanitized_ini.find('\n', pos);
        const bool has_nl = (line_end != std::string_view::npos);
        if (!has_nl) {
            line_end = sanitized_ini.size();
        }
        std::string_view line = sanitized_ini.substr(pos, line_end - pos);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        pos = has_nl ? (line_end + 1) : sanitized_ini.size();

        if (line.size() >= 4 && line.front() == '[' && line.back() == ']') {
            in_window_section = (line.substr(0, 9) == "[Window][");
        } else if (in_window_section && line.substr(0, 9) == "DockId=0x") {
            unsigned int dock_id = 0;
            const std::string line_str(line);
            if (std::sscanf(line_str.c_str(), "DockId=0x%08X", &dock_id) == 1 &&
                dock_id != 0 &&
                !declared_dock_ids.contains(static_cast<std::uint32_t>(dock_id))) {
                continue;
            }
        }
        out.append(line.data(), line.size());
        if (has_nl) {
            out.push_back('\n');
        }
    }
    return out;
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
    if (filename.size() < 5 || filename.size() > 128) {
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

    // Validate [Docking][Data] structural integrity: every Split=X/Y node must have 2 children so
    // Dear ImGui's DockNodeTreeUpdatePosSize() never dereferences a null ChildNodes[1] on load.
    std::unordered_map<std::uint32_t, int> split_child_counts;
    bool in_docking = false;
    std::size_t pos = 0;
    while (pos < resanitized.size()) {
        std::size_t line_end = resanitized.find('\n', pos);
        if (line_end == std::string::npos) {
            line_end = resanitized.size();
        }
        std::string_view line(resanitized.data() + pos, line_end - pos);
        pos = (line_end < resanitized.size()) ? (line_end + 1) : resanitized.size();
        if (line.size() >= 4 && line.front() == '[' && line.back() == ']') {
            in_docking = (line == "[Docking][Data]");
            continue;
        }
        if (!in_docking) {
            continue;
        }
        std::string line_str(line);
        const char* p = line_str.c_str();
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        if (std::strncmp(p, "DockNode", 8) == 0) {
            p += 8;
        } else if (std::strncmp(p, "DockSpace", 9) == 0) {
            p += 9;
        } else {
            continue;
        }
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        unsigned int node_id = 0;
        int r = 0;
        if (std::sscanf(p, "ID=0x%08X%n", &node_id, &r) != 1 || node_id == 0) {
            continue;
        }
        p += r;
        unsigned int parent_id = 0;
        if (std::sscanf(p, " Parent=0x%08X%n", &parent_id, &r) == 1 && parent_id != 0) {
            auto pit = split_child_counts.find(static_cast<std::uint32_t>(parent_id));
            if (pit != split_child_counts.end()) {
                ++pit->second;
            }
        }
        if (line.find("Split=X") != std::string_view::npos ||
            line.find("Split=Y") != std::string_view::npos) {
            split_child_counts[static_cast<std::uint32_t>(node_id)] = 0;
        }
    }
    for (const auto& [nid, child_count] : split_child_counts) {
        if (child_count != 2) {
            if (out_error != nullptr) {
                *out_error = "Layout INI has malformed split DockNode without two children.";
            }
            return false;
        }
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
                if (ws_json.contains("ini_file") && ws_json["ini_file"].is_string()) {
                    const std::string cand = ws_json["ini_file"].get<std::string>();
                    if (cand.empty()) {
                        rec.ini_filename.clear();
                    } else if (IsSafeLayoutFilename(cand)) {
                        rec.ini_filename = cand;
                    }
                }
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

void EditorWorkspaceManager::SweepOrphanVersionedInisUnlocked(
        const DiskSnapshot& committed_snap) const {
    std::error_code ec;
    if (layouts_dir_.empty() || !std::filesystem::exists(layouts_dir_, ec) ||
        !std::filesystem::is_directory(layouts_dir_, ec)) {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(layouts_dir_, ec)) {
        if (ec) {
            break;
        }
        const std::filesystem::path entry_path = entry.path();
        const std::string name = entry_path.filename().string();
        if (!IsManagedVersionedLayoutFilename(name)) {
            continue;
        }
        if (IsFilenameReferencedBySnapshot(name, committed_snap.workspaces)) {
            continue;
        }
        if (!IsRegularNonSymlinkFile(entry_path)) {
            continue;
        }
        std::error_code rm_ec;
        std::filesystem::remove(entry_path, rm_ec);
    }
}

void EditorWorkspaceManager::RefreshAllIniBaselineHashesUnlocked() {
    loaded_ini_sha256_.clear();
    for (const auto& [id, rec] : workspaces_) {
        if (rec.ini_filename.empty() || !IsSafeLayoutFilename(rec.ini_filename)) {
            loaded_ini_sha256_[id] = "";
            continue;
        }
        if (!rec.ini_sha256.empty()) {
            // Anchor baseline to the committed integrity hash recorded in workspace_state.json,
            // never to an unverified/tampered INI on disk, so subsequent saves cannot silently
            // overwrite or delete a file whose content drifted from the index hash.
            loaded_ini_sha256_[id] = ToLowerAscii(rec.ini_sha256);
            continue;
        }
        const auto versioned_prefix = ExtractManagedVersionedIniHashPrefix(rec.ini_filename);
        const std::filesystem::path ini_path = layouts_dir_ / rec.ini_filename;
        std::string raw;
        if (ReadFileBytes(ini_path, &raw)) {
            const std::string raw_sha = Sha256Hex(raw);
            if (versioned_prefix.has_value() &&
                (raw_sha.size() < versioned_prefix->size() ||
                 raw_sha.compare(0, versioned_prefix->size(), *versioned_prefix) != 0)) {
                loaded_ini_sha256_[id] = *versioned_prefix;
            } else {
                loaded_ini_sha256_[id] = raw_sha;
            }
        } else {
            loaded_ini_sha256_[id] = versioned_prefix.has_value() ? *versioned_prefix : "";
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

    // Step 3: Write and verify versioned sanitized legacy layout before committing workspace_state.json.
    const std::string migrated_id = "migrated_previous";
    const std::string sanitized_sha = Sha256Hex(sanitized);
    const std::string migrated_ini_file =
            MakeVersionedLayoutFilename(migrated_id, false, 1, sanitized_sha, layouts_dir_);
    const std::filesystem::path migrated_ini_path = layouts_dir_ / migrated_ini_file;
    if (!WriteAndVerifyVersionedIniFile(migrated_ini_path, sanitized, sanitized_sha, &io_err)) {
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
    migrated_rec.ini_sha256 = sanitized_sha;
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
        std::error_code rm_ec;
        std::filesystem::remove(migrated_ini_path, rm_ec);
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
        SweepOrphanVersionedInisUnlocked(snap);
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
    if (rec == nullptr) {
        if (out_error != nullptr) {
            *out_error = "Unknown workspace id.";
        }
        return false;
    }
    if (rec->ini_filename.empty()) {
        loaded_ini_sha256_[rec->id] = "";
        return false;
    }
    if (!IsSafeLayoutFilename(rec->ini_filename)) {
        if (out_error != nullptr) {
            *out_error = "Invalid INI filename.";
        }
        return false;
    }

    ScopedConfigLock lock(lock_path_);
    const std::filesystem::path ini_path = layouts_dir_ / rec->ini_filename;
    const std::string expected_sha = ToLowerAscii(rec->ini_sha256);
    const auto versioned_prefix = ExtractManagedVersionedIniHashPrefix(rec->ini_filename);
    const bool has_expected_integrity = !expected_sha.empty() || versioned_prefix.has_value();

    std::error_code ec;
    if (!std::filesystem::exists(ini_path, ec)) {
        if (has_expected_integrity) {
            if (out_error != nullptr) {
                *out_error = "Referenced layout file '" + ini_path.string() +
                             "' is missing (expected SHA-256 " +
                             (!expected_sha.empty() ? expected_sha : (*versioned_prefix + "...")) +
                             "); falling back to safe layout.";
            }
            return false;
        }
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
    if (!expected_sha.empty()) {
        if (expected_sha.size() != 64 || !IsLowerHexString(expected_sha) || raw_sha != expected_sha) {
            if (out_error != nullptr) {
                *out_error = "Layout file '" + ini_path.string() +
                             "' failed SHA-256 integrity check (expected " + expected_sha +
                             ", actual " + raw_sha + "); preserved original file on disk.";
            }
            return false;
        }
    } else if (versioned_prefix.has_value()) {
        if (raw_sha.size() < versioned_prefix->size() ||
            raw_sha.compare(0, versioned_prefix->size(), *versioned_prefix) != 0) {
            if (out_error != nullptr) {
                *out_error = "Versioned layout file '" + ini_path.string() +
                             "' failed filename hash prefix check (expected prefix " +
                             *versioned_prefix + ", actual " + raw_sha +
                             "); preserved original file on disk.";
            }
            return false;
        }
    }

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
        *out_sanitized_ini = StripDanglingWindowDockIds(sanitized);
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
    if (!it->second.ini_filename.empty() && IsSafeLayoutFilename(it->second.ini_filename)) {
        if (!it->second.ini_sha256.empty()) {
            loaded_ini_sha256_[ws_key] = ToLowerAscii(it->second.ini_sha256);
        } else {
            const auto versioned_prefix =
                    ExtractManagedVersionedIniHashPrefix(it->second.ini_filename);
            std::string raw_ini;
            if (ReadFileBytes(layouts_dir_ / it->second.ini_filename, &raw_ini)) {
                const std::string raw_sha = Sha256Hex(raw_ini);
                if (versioned_prefix.has_value() &&
                    (raw_sha.size() < versioned_prefix->size() ||
                     raw_sha.compare(0, versioned_prefix->size(), *versioned_prefix) != 0)) {
                    loaded_ini_sha256_[ws_key] = *versioned_prefix;
                } else {
                    loaded_ini_sha256_[ws_key] = raw_sha;
                }
            } else {
                loaded_ini_sha256_[ws_key] = versioned_prefix.has_value() ? *versioned_prefix : "";
            }
        }
    } else {
        loaded_ini_sha256_[ws_key] = "";
    }
    if (!it->second.is_builtin &&
        std::find(custom_order_.begin(), custom_order_.end(), ws_key) == custom_order_.end()) {
        custom_order_.push_back(ws_key);
    }
    return true;
}

EditorWorkspaceSaveResult EditorWorkspaceManager::CommitWorkspaceStateUnlocked(
        const std::string& ws_key,
        const EditorWorkspaceRecord& local_record_copy,
        const std::string& clean_ini,
        const std::string& clean_ini_sha,
        const std::map<std::string, bool>& normalized_open,
        float dock_width,
        float dock_height,
        float ui_scale,
        bool modified_from_factory,
        bool initialized_fresh_disk_snapshot,
        bool merged_external_changes,
        const std::string& old_ini_filename,
        bool existing_ini_ok,
        const std::string& disk_ini_sha,
        DiskSnapshot& target_snap) {
    EditorWorkspaceSaveResult result;
    result.merged_external_changes = merged_external_changes;

    std::string io_err;
    auto& rec_out = target_snap.workspaces[ws_key];
    std::string effective_ini_filename = rec_out.ini_filename;
    std::string effective_ini_sha = disk_ini_sha;
    std::string newly_written_ini_filename;

    // Step 1 & 2 (P1-2): When writing layout INI bytes, write and verify a NEW versioned INI file
    // without touching the previously committed INI file. Only atomically switch the JSON index
    // afterward, then delete the obsolete INI file once JSON commit succeeds.
    if (!clean_ini.empty()) {
        const bool need_new_file =
                !existing_ini_ok || clean_ini_sha != disk_ini_sha ||
                effective_ini_filename.empty() || !IsSafeLayoutFilename(effective_ini_filename);
        if (need_new_file) {
            newly_written_ini_filename = MakeVersionedLayoutFilename(
                    ws_key, local_record_copy.is_builtin, target_snap.revision, clean_ini_sha,
                    layouts_dir_);
            if (!WriteAndVerifyVersionedIniFile(layouts_dir_ / newly_written_ini_filename,
                                                clean_ini, clean_ini_sha, &io_err)) {
                result.error = io_err;
                return result;
            }
            effective_ini_filename = newly_written_ini_filename;
            effective_ini_sha = clean_ini_sha;
        }
    }

    rec_out.ini_filename = effective_ini_filename;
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

    // Step 3: Atomically switch workspace_state.json to point at the verified versioned INI.
    std::string written_sha;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        // Roll back the unreferenced versioned INI best-effort; previous INI & JSON remain untouched.
        if (!newly_written_ini_filename.empty()) {
            std::error_code rm_ec;
            std::filesystem::remove(layouts_dir_ / newly_written_ini_filename, rm_ec);
        }
        result.error = io_err;
        return result;
    }

    // Step 4: JSON commit succeeded — clean up replaced INI and any orphaned versioned INIs.
    if (!newly_written_ini_filename.empty() && !old_ini_filename.empty() &&
        old_ini_filename != newly_written_ini_filename) {
        RemoveUnreferencedIniBestEffort(layouts_dir_, old_ini_filename, target_snap.workspaces);
    }
    SweepOrphanVersionedInisUnlocked(target_snap);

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
    if (reason == EditorWorkspaceSaveReason::ForceOverwrite &&
        last_conflict_.detected &&
        !last_conflict_.conflicting_workspace_id.empty() &&
        last_conflict_.conflicting_workspace_id != ws_key) {
        result.ok = false;
        result.conflict_detected = true;
        result.conflict = last_conflict_;
        result.error = "Refusing to overwrite workspace '" + ws_key +
                       "': unresolved conflict is bound to workspace '" +
                       last_conflict_.conflicting_workspace_id + "'.";
        return result;
    }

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

    std::string disk_ini_filename = local_record_copy.ini_filename;
    if (disk.exists && disk_ok && disk.valid_json) {
        if (const auto disk_ws_it = disk.workspaces.find(ws_key); disk_ws_it != disk.workspaces.end()) {
            disk_ini_filename = disk_ws_it->second.ini_filename;
        } else {
            disk_ini_filename.clear();
        }
    }

    std::string existing_ini_raw;
    const bool existing_ini_ok =
            !disk_ini_filename.empty() && IsSafeLayoutFilename(disk_ini_filename) &&
            ReadFileBytes(layouts_dir_ / disk_ini_filename, &existing_ini_raw);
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
        info.observed_disk_state_sha256 = disk.exists ? disk.sha256 : std::string{};
        info.observed_disk_ini_sha256 = disk_ini_sha;
        last_conflict_ = info;
        result.ok = false;
        result.conflict_detected = true;
        result.conflict = info;
        result.error = msg;
    };

    DiskSnapshot target_snap;
    bool initialized_fresh_disk_snapshot = false;
    bool merged_external_changes = false;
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
            merged_external_changes = state_changed_externally;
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
        merged_external_changes = state_changed_externally;
    }

    return CommitWorkspaceStateUnlocked(
            ws_key, local_record_copy, clean_ini, clean_ini_sha, normalized_open,
            dock_width, dock_height, ui_scale, modified_from_factory,
            initialized_fresh_disk_snapshot, merged_external_changes,
            disk_ini_filename, existing_ini_ok, disk_ini_sha, target_snap);
}

EditorWorkspaceSaveResult EditorWorkspaceManager::ForceOverwriteConflictingWorkspace(
        std::string_view expected_workspace_id,
        const EditorWorkspaceConflictInfo& expected_conflict,
        std::string_view sanitized_ini,
        const std::map<std::string, bool>& panel_open,
        float dock_width,
        float dock_height,
        float ui_scale,
        bool modified_from_factory) {
    EditorWorkspaceSaveResult result;
    if (!initialized_) {
        result.error = "Workspace manager is not initialized.";
        return result;
    }
    const std::string ws_key(expected_workspace_id);
    if (!last_conflict_.detected || !expected_conflict.detected ||
        expected_conflict.conflicting_workspace_id.empty()) {
        result.error = "No active workspace conflict to overwrite.";
        return result;
    }
    if (ws_key != expected_conflict.conflicting_workspace_id ||
        ws_key != last_conflict_.conflicting_workspace_id) {
        result.conflict_detected = true;
        result.conflict = last_conflict_;
        result.error = "Refusing conflict overwrite for workspace '" + ws_key +
                       "': conflict is bound to workspace '" +
                       last_conflict_.conflicting_workspace_id + "'.";
        return result;
    }

    EditorWorkspaceRecord local_record_copy;
    if (auto local_it = workspaces_.find(ws_key); local_it != workspaces_.end()) {
        local_record_copy = local_it->second;
    } else if (auto base_it = baseline_workspaces_.find(ws_key); base_it != baseline_workspaces_.end()) {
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
    const std::string cur_state_sha = disk.exists ? disk.sha256 : std::string{};

    std::string disk_ini_filename = local_record_copy.ini_filename;
    if (disk.exists && disk_ok && disk.valid_json) {
        if (const auto disk_ws_it = disk.workspaces.find(ws_key); disk_ws_it != disk.workspaces.end()) {
            disk_ini_filename = disk_ws_it->second.ini_filename;
        } else {
            disk_ini_filename.clear();
        }
    }
    std::string existing_ini_raw;
    const bool existing_ini_ok =
            !disk_ini_filename.empty() && IsSafeLayoutFilename(disk_ini_filename) &&
            ReadFileBytes(layouts_dir_ / disk_ini_filename, &existing_ini_raw);
    const std::string disk_ini_sha = existing_ini_ok ? Sha256Hex(existing_ini_raw) : std::string{};

    const bool disk_changed_during_confirm =
            (disk.revision != expected_conflict.disk_revision) ||
            (cur_state_sha != expected_conflict.observed_disk_state_sha256) ||
            (disk_ini_sha != expected_conflict.observed_disk_ini_sha256);
    if (disk_changed_during_confirm) {
        EditorWorkspaceConflictInfo refreshed;
        refreshed.detected = true;
        refreshed.local_revision = GetBaselineRevisionForWorkspace(ws_key);
        refreshed.disk_revision = disk.revision;
        refreshed.disk_writer_instance_id = disk.last_writer_instance_id;
        refreshed.conflicting_workspace_id = ws_key;
        refreshed.observed_disk_state_sha256 = cur_state_sha;
        refreshed.observed_disk_ini_sha256 = disk_ini_sha;
        refreshed.message = "Disk state for workspace '" + local_record_copy.display_name +
                            "' changed again during confirmation (disk rev " +
                            std::to_string(expected_conflict.disk_revision) + " -> " +
                            std::to_string(disk.revision) +
                            "); please review and confirm again.";
        last_conflict_ = refreshed;
        result.ok = false;
        result.conflict_detected = true;
        result.conflict = refreshed;
        result.error = refreshed.message;
        return result;
    }

    DiskSnapshot target_snap;
    bool initialized_fresh_disk_snapshot = false;
    bool merged_external_changes = false;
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
        merged_external_changes =
                (disk.sha256 != loaded_state_sha256_ || disk.revision != loaded_revision_);
    } else {
        if (disk.exists && !disk.raw_bytes.empty()) {
            std::string bak_err;
            WriteFileAtomic(config_dir_ / "workspace_state.json.corrupt", disk.raw_bytes, &bak_err);
        }
        target_snap = BuildSnapshotFromInMemory();
        initialized_fresh_disk_snapshot = true;
    }
    target_snap.revision = std::max(loaded_revision_, disk.revision) + 1;

    return CommitWorkspaceStateUnlocked(
            ws_key, local_record_copy, clean_ini, clean_ini_sha, normalized_open,
            dock_width, dock_height, ui_scale, modified_from_factory,
            initialized_fresh_disk_snapshot, merged_external_changes,
            disk_ini_filename, existing_ini_ok, disk_ini_sha, target_snap);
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
                    disk.sha256,
                    "",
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
                disk.exists ? disk.sha256 : "",
                "",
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
                disk.exists ? disk.sha256 : "",
                "",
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
                disk.exists ? disk.sha256 : "",
                "",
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
    const std::uint64_t next_rev = std::max(loaded_revision_, target_snap.revision) + 1;
    const std::string clean_ini_sha = Sha256Hex(clean_ini);
    const std::string ini_file =
            MakeVersionedLayoutFilename(new_id, false, next_rev, clean_ini_sha, layouts_dir_);
    std::string io_err;
    if (!WriteAndVerifyVersionedIniFile(layouts_dir_ / ini_file, clean_ini, clean_ini_sha, &io_err)) {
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
    rec.ini_sha256 = clean_ini_sha;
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
    target_snap.revision = next_rev;

    std::string written_sha;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        std::error_code rm_ec;
        std::filesystem::remove(layouts_dir_ / ini_file, rm_ec);
        result.error = io_err;
        return result;
    }

    SweepOrphanVersionedInisUnlocked(target_snap);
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

    RemoveUnreferencedIniBestEffort(layouts_dir_, ini_file, target_snap.workspaces);
    SweepOrphanVersionedInisUnlocked(target_snap);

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
    const std::string old_ini_file = rec.ini_filename;
    rec.ini_filename.clear();
    rec.ini_sha256.clear();
    rec.modified_from_factory = false;
    rec.panel_open = MakeFactoryPanelOpenMap(preset);
    target_snap.revision = std::max(loaded_revision_, target_snap.revision) + 1;

    std::string written_sha;
    std::string io_err;
    if (!WriteStateSnapshotUnlocked(target_snap, &written_sha, &io_err)) {
        result.error = io_err;
        return result;
    }

    // Delete obsolete INI ONLY AFTER workspace_state.json commit succeeds (P1-2).
    RemoveUnreferencedIniBestEffort(layouts_dir_, old_ini_file, target_snap.workspaces);
    SweepOrphanVersionedInisUnlocked(target_snap);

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

    std::vector<std::string> old_ini_files;
    for (const auto& spec : GetAllEditorWorkspaceLayoutSpecs()) {
        auto& rec = target_snap.workspaces[spec.id];
        if (!rec.ini_filename.empty()) {
            old_ini_files.push_back(rec.ini_filename);
        }
        rec.id = spec.id;
        rec.display_name = spec.display_name;
        rec.is_builtin = true;
        rec.is_migrated = false;
        rec.fallback_preset = spec.preset;
        rec.ini_filename.clear();
        rec.ini_sha256.clear();
        rec.modified_from_factory = false;
        rec.panel_open = MakeFactoryPanelOpenMap(spec.preset);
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

    // Delete obsolete built-in INI files ONLY AFTER workspace_state.json commit succeeds (P1-2).
    for (const std::string& old_file : old_ini_files) {
        RemoveUnreferencedIniBestEffort(layouts_dir_, old_file, target_snap.workspaces);
    }
    SweepOrphanVersionedInisUnlocked(target_snap);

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
