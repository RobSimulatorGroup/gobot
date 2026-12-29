/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-28
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/editor.hpp"
#include "gobot/core/sha256.hpp"
#include "gobot/editor/imgui/editor_workspace_manager.hpp"
#include "imgui/default_dock_layout.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1U << 0)
#endif
#elif defined(__APPLE__)
#include <stdio.h>
#endif
#endif

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/core/io/resource_format_mjcf.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/editor/edited_scene.hpp"
#include "gobot/editor/node3d_editor.hpp"
#include "gobot/editor/project_hook_runner.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"
#include "gobot/editor/imgui/console_sink.hpp"
#include "gobot/editor/imgui/imgui_manager.hpp"
#include "gobot/editor/imgui/scene_view_3d_panel.hpp"
#include "gobot/editor/imgui/scene_editor_panel.hpp"
#include "gobot/editor/scene_authoring.hpp"
#include "gobot/editor/imgui/inspector_panel.hpp"
#include "gobot/editor/imgui/asset_browser_panel.hpp"
#include "gobot/editor/imgui/physics_panel.hpp"
#include "gobot/editor/imgui/tactile_panel.hpp"
#include "gobot/editor/imgui/motion_planning_panel.hpp"
#include "imgui_extension/gizmos/ImGuizmo.h"
#include "gobot/editor/imgui/python_panel.hpp"
#include "gobot/editor/imgui/resource_panel.hpp"
#include "gobot/editor/imgui/scene_bundle_panel.hpp"
#include "gobot/editor/property_inspector/editor_inspector.hpp"
#include "gobot/editor/ik_ghost_session.hpp"
#include "gobot/editor/motion_planning_session.hpp"
#include "gobot/editor/planning_scene_bridge.hpp"
#include "gobot/editor/scene_play_session.hpp"
#include "gobot/editor/trajectory_execution_session.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/main/main.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/python/python_app_context.hpp"
#include "gobot/python/python_script_runner.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/imgui_window.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/mesh.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "gobot/simulation/simulation_server.hpp"
#include "gobot/core/config/engine.hpp"
#include "gobot/core/config/project_setting.hpp"
#include "gobot/editor/imgui/imgui_utilities.hpp"
#include "gobot/scene/scene_command.hpp"
#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_extension/file_browser/ImFileBrowser.h"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

namespace gobot {
namespace {

std::string ToLower(std::string value) {
    std::ranges::transform(value, value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

thread_local Editor::SaveBranchTestHooksForTesting g_save_branch_test_hooks;
thread_local EditorDirtyAssetProvider g_dirty_asset_provider;

std::string QuoteShellArg(const std::string& arg) {
    if (arg.empty()) {
        return "''";
    }
    bool simple = true;
    for (char c : arg) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (!(std::isalnum(uc) || c == '/' || c == '.' || c == '_' || c == '-' || c == ':' || c == '+')) {
            simple = false;
            break;
        }
    }
    if (simple) {
        return arg;
    }
    std::string quoted = "'";
    for (char c : arg) {
        if (c == '\'') {
            quoted += "'\\''";
        } else {
            quoted.push_back(c);
        }
    }
    quoted.push_back('\'');
    return quoted;
}

void CollectReferencedScriptPathsFromTree(const Node* node, std::unordered_set<std::string>* out_paths) {
    if (node == nullptr || out_paths == nullptr) {
        return;
    }
    if (const Ref<PythonScript> script = node->GetScript(); script.IsValid() && !script->GetPath().empty()) {
        std::string p = script->GetPath();
        if (ProjectSettings::HasInstance()) {
            p = ProjectSettings::GetInstance()->LocalizePath(p);
        }
        out_paths->insert(std::move(p));
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectReferencedScriptPathsFromTree(node->GetChild(static_cast<int>(i)), out_paths);
    }
}

std::uint64_t CurrentProcessIdValue() {
#ifdef _WIN32
    return static_cast<std::uint64_t>(::_getpid());
#else
    return static_cast<std::uint64_t>(::getpid());
#endif
}

bool ResolveSymlinkChainForRollback(const std::filesystem::path& initial_path,
                                    std::filesystem::path* out_resolved,
                                    std::string* out_error) {
    if (out_resolved == nullptr) {
        return false;
    }
    std::filesystem::path current = initial_path;
    for (unsigned hops = 0; hops <= 40; ++hops) {
        std::error_code ec;
        const std::filesystem::file_status st = std::filesystem::symlink_status(current, ec);
        if (st.type() == std::filesystem::file_type::not_found ||
            ec == std::errc::no_such_file_or_directory) {
            *out_resolved = current;
            return true;
        }
        if (ec) {
            if (out_error != nullptr) {
                *out_error = "Cannot inspect path '" + current.string() + "': " + ec.message();
            }
            return false;
        }
        if (st.type() != std::filesystem::file_type::symlink) {
            *out_resolved = current;
            return true;
        }
        if (hops == 40) {
            if (out_error != nullptr) {
                *out_error = "Too many symbolic link hops resolving '" + initial_path.string() + "'.";
            }
            return false;
        }
        const std::filesystem::path link_target = std::filesystem::read_symlink(current, ec);
        if (ec) {
            if (out_error != nullptr) {
                *out_error = "Cannot read symbolic link '" + current.string() + "': " + ec.message();
            }
            return false;
        }
        current = link_target.is_absolute() ? link_target : (current.parent_path() / link_target);
    }
    return false;
}

bool ReadRegularFileBytesNoFollow(const std::filesystem::path& file_path,
                                  std::string* out_bytes,
                                  bool* out_not_found,
                                  bool* out_not_regular,
                                  std::optional<std::filesystem::perms>* out_perms,
                                  std::string* out_error) {
    if (out_bytes != nullptr) {
        out_bytes->clear();
    }
    if (out_not_found != nullptr) {
        *out_not_found = false;
    }
    if (out_not_regular != nullptr) {
        *out_not_regular = false;
    }
    if (out_perms != nullptr) {
        out_perms->reset();
    }
#ifdef _WIN32
    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::symlink_status(file_path, ec);
    if (st.type() == std::filesystem::file_type::not_found ||
        ec == std::errc::no_such_file_or_directory) {
        if (out_not_found != nullptr) {
            *out_not_found = true;
        }
        return false;
    }
    if (ec) {
        if (out_error != nullptr) {
            *out_error = ec.message();
        }
        return false;
    }
    if (st.type() != std::filesystem::file_type::regular) {
        if (out_not_regular != nullptr) {
            *out_not_regular = true;
        }
        if (out_error != nullptr) {
            *out_error = "Target is not a regular file.";
        }
        return false;
    }
    if (out_perms != nullptr) {
        *out_perms = st.permissions();
    }
    std::ifstream in(file_path, std::ios::binary);
    if (!in.is_open()) {
        if (out_error != nullptr) {
            *out_error = "Failed to open file for reading.";
        }
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) {
        if (out_error != nullptr) {
            *out_error = "I/O error while reading file.";
        }
        return false;
    }
    if (out_bytes != nullptr) {
        *out_bytes = ss.str();
    }
    return true;
#else
    const int fd = ::open(file_path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        const int err = errno;
        if (err == ENOENT) {
            if (out_not_found != nullptr) {
                *out_not_found = true;
            }
        } else if (err == ELOOP) {
            if (out_not_regular != nullptr) {
                *out_not_regular = true;
            }
            if (out_error != nullptr) {
                *out_error = "Target is a symbolic link rather than a regular file.";
            }
        } else if (out_error != nullptr) {
            *out_error = std::generic_category().message(err);
        }
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        if (out_error != nullptr) {
            *out_error = std::generic_category().message(err);
        }
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        if (out_not_regular != nullptr) {
            *out_not_regular = true;
        }
        if (out_error != nullptr) {
            *out_error = "Target is not a regular file.";
        }
        return false;
    }
    if (out_perms != nullptr) {
        *out_perms = static_cast<std::filesystem::perms>(st.st_mode & 0777);
    }
    std::string buffer;
    if (st.st_size > 0) {
        buffer.reserve(static_cast<std::size_t>(st.st_size));
    }
    char chunk[16384];
    for (;;) {
        const ssize_t n = ::read(fd, chunk, sizeof(chunk));
        if (n > 0) {
            buffer.append(chunk, static_cast<std::size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            const int err = errno;
            ::close(fd);
            if (out_error != nullptr) {
                *out_error = std::generic_category().message(err);
            }
            return false;
        }
    }
    if (::close(fd) != 0) {
        const int err = errno;
        if (out_error != nullptr) {
            *out_error = std::generic_category().message(err);
        }
        return false;
    }
    if (out_bytes != nullptr) {
        *out_bytes = std::move(buffer);
    }
    return true;
#endif
}

struct ExclusiveTempWriteResult {
    bool ok{false};
    std::filesystem::path path;
    std::string error;
};

ExclusiveTempWriteResult WriteBytesToUniqueExclusiveFile(
        const std::filesystem::path& dir,
        std::string_view prefix,
        std::string_view suffix,
        const std::string& bytes,
        std::optional<std::filesystem::perms> desired_perms,
        bool use_default_create_mode = false) {
    ExclusiveTempWriteResult result;
    if (dir.empty()) {
        result.error = "Target directory path is empty.";
        return result;
    }
    static std::atomic<std::uint64_t> s_exclusive_file_seq{0};
    const std::uint64_t pid = CurrentProcessIdValue();
    constexpr std::size_t kMaxAttempts = 4096;

    int fd = -1;
    std::filesystem::path candidate;
    int last_errno = 0;
    for (std::size_t attempt = 0; attempt < kMaxAttempts; ++attempt) {
        const std::uint64_t seq = s_exclusive_file_seq.fetch_add(1, std::memory_order_relaxed);
        candidate = dir / (std::string(prefix) + std::to_string(pid) + "-" + std::to_string(seq) +
                           std::string(suffix));
#ifdef _WIN32
        fd = ::_wopen(candidate.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
        const mode_t create_mode = (!desired_perms.has_value() && use_default_create_mode) ? 0666 : 0600;
        fd = ::open(candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, create_mode);
#endif
        if (fd >= 0) {
            break;
        }
        last_errno = errno;
        if (last_errno != EEXIST) {
            break;
        }
    }
    if (fd < 0) {
        result.error = "Cannot exclusively create temp file in '" + dir.string() + "': " +
                       (last_errno != 0 ? std::generic_category().message(last_errno)
                                        : "exhausted unique candidate names");
        return result;
    }

    int write_error = 0;
#ifdef _WIN32
    std::FILE* file = ::_fdopen(fd, "wb");
    if (file == nullptr) {
        write_error = errno != 0 ? errno : EIO;
        ::_close(fd);
    } else {
        if (!bytes.empty() &&
            std::fwrite(bytes.data(), 1, bytes.size(), file) != bytes.size()) {
            write_error = errno != 0 ? errno : EIO;
        }
        if (write_error == 0 && std::fflush(file) != 0) {
            write_error = errno != 0 ? errno : EIO;
        }
        if (std::fclose(file) != 0 && write_error == 0) {
            write_error = errno != 0 ? errno : EIO;
        }
    }
    if (write_error == 0 && desired_perms.has_value()) {
        std::error_code perm_ec;
        std::filesystem::permissions(candidate, *desired_perms, std::filesystem::perm_options::replace, perm_ec);
    }
#else
    std::FILE* file = ::fdopen(fd, "wb");
    if (file == nullptr) {
        write_error = errno != 0 ? errno : EIO;
        ::close(fd);
    } else {
        if (!bytes.empty() &&
            std::fwrite(bytes.data(), 1, bytes.size(), file) != bytes.size()) {
            write_error = errno != 0 ? errno : EIO;
        }
        if (write_error == 0 && std::fflush(file) != 0) {
            write_error = errno != 0 ? errno : EIO;
        }
        if (write_error == 0 && ::fsync(fd) != 0 &&
            errno != EINVAL && errno != EROFS && errno != ENOTSUP) {
            write_error = errno != 0 ? errno : EIO;
        }
        if (write_error == 0 && desired_perms.has_value()) {
            const mode_t mode = static_cast<mode_t>(*desired_perms) & 0777;
            if (::fchmod(fd, mode) != 0) {
                write_error = errno != 0 ? errno : EIO;
            }
        }
        if (std::fclose(file) != 0 && write_error == 0) {
            write_error = errno != 0 ? errno : EIO;
        }
    }
#endif
    if (write_error != 0) {
        std::error_code rm_ec;
        std::filesystem::remove(candidate, rm_ec);
        result.error = "Failed writing exclusive temp file '" + candidate.string() + "': " +
                       std::generic_category().message(write_error);
        return result;
    }

    result.ok = true;
    result.path = std::move(candidate);
    return result;
}

bool AtomicReplaceFile(const std::filesystem::path& temp_path,
                       const std::filesystem::path& target_path,
                       std::string* out_error) {
#ifdef _WIN32
    if (::MoveFileExW(temp_path.c_str(), target_path.c_str(),
                      MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0) {
        return true;
    }
    if (out_error != nullptr) {
        *out_error = "MoveFileExW failed with error code " + std::to_string(::GetLastError());
    }
    return false;
#else
    if (::rename(temp_path.c_str(), target_path.c_str()) == 0) {
        return true;
    }
    if (out_error != nullptr) {
        *out_error = std::generic_category().message(errno);
    }
    return false;
#endif
}

bool PublishNewFileExclusive(const std::filesystem::path& stage_path,
                             const std::filesystem::path& target_path,
                             bool* out_already_exists,
                             std::string* out_error) {
    if (out_already_exists != nullptr) {
        *out_already_exists = false;
    }
    auto fail_exists = [&]() {
        if (out_already_exists != nullptr) {
            *out_already_exists = true;
        }
        if (out_error != nullptr) {
            *out_error = "target path was created concurrently before publish";
        }
        return false;
    };
#ifdef _WIN32
    if (::MoveFileExW(stage_path.c_str(), target_path.c_str(), MOVEFILE_WRITE_THROUGH) != 0) {
        return true;
    }
    const DWORD err = ::GetLastError();
    if (err == ERROR_ALREADY_EXISTS || err == ERROR_FILE_EXISTS) {
        return fail_exists();
    }
    if (out_error != nullptr) {
        *out_error = "MoveFileExW failed with error code " + std::to_string(err);
    }
    return false;
#else
    // 1. Prefer atomic kernel-enforced non-replacing rename when available:
    //    - Linux: renameat2(AT_FDCWD, stage, AT_FDCWD, target, RENAME_NOREPLACE)
    //    - macOS: renamex_np(stage, target, RENAME_EXCL)
    int injected_rename_err = 0;
    if (g_save_branch_test_hooks.inject_exclusive_rename_errno) {
        injected_rename_err = g_save_branch_test_hooks.inject_exclusive_rename_errno(
                stage_path.string(), target_path.string());
    }
    int atomic_rename_err = ENOSYS;
    bool attempted_atomic_rename = false;
#if defined(__linux__) && defined(SYS_renameat2)
    attempted_atomic_rename = true;
    if (injected_rename_err != 0) {
        atomic_rename_err = injected_rename_err;
    } else if (::syscall(SYS_renameat2,
                         AT_FDCWD,
                         stage_path.c_str(),
                         AT_FDCWD,
                         target_path.c_str(),
                         static_cast<unsigned int>(RENAME_NOREPLACE)) == 0) {
        return true;
    } else {
        atomic_rename_err = errno;
    }
#elif defined(__APPLE__) && defined(RENAME_EXCL)
    attempted_atomic_rename = true;
    if (injected_rename_err != 0) {
        atomic_rename_err = injected_rename_err;
    } else if (::renamex_np(stage_path.c_str(), target_path.c_str(), RENAME_EXCL) == 0) {
        return true;
    } else {
        atomic_rename_err = errno;
    }
#else
    if (injected_rename_err != 0) {
        attempted_atomic_rename = true;
        atomic_rename_err = injected_rename_err;
    }
#endif
    if (attempted_atomic_rename) {
        if (atomic_rename_err == EEXIST) {
            return fail_exists();
        }
        const bool rename_unsupported =
                atomic_rename_err == ENOSYS ||
                atomic_rename_err == EINVAL ||
                atomic_rename_err == ENOTSUP ||
                atomic_rename_err == EOPNOTSUPP;
        if (!rename_unsupported) {
            if (out_error != nullptr) {
                *out_error = std::generic_category().message(atomic_rename_err);
            }
            return false;
        }
    }

    // 2. Fallback to atomic POSIX hard-link publish (link() atomically fails with EEXIST if target exists).
    int injected_link_err = 0;
    if (g_save_branch_test_hooks.inject_exclusive_link_errno) {
        injected_link_err = g_save_branch_test_hooks.inject_exclusive_link_errno(
                stage_path.string(), target_path.string());
    }
    int link_err = 0;
    if (injected_link_err != 0) {
        link_err = injected_link_err;
    } else if (::link(stage_path.c_str(), target_path.c_str()) == 0) {
        ::unlink(stage_path.c_str());
        return true;
    } else {
        link_err = errno;
    }
    if (link_err == EEXIST) {
        return fail_exists();
    }
    const bool link_unsupported =
            link_err == EPERM ||
            link_err == EXDEV ||
            link_err == ENOTSUP ||
            link_err == EOPNOTSUPP ||
            link_err == ENOSYS;
    if (link_unsupported) {
        // Never degrade to lstat() + rename(), which introduces a TOCTOU overwrite window.
        if (out_error != nullptr) {
            *out_error =
                    "cannot guarantee atomic exclusive file publish on this filesystem "
                    "(atomic no-replace rename failed with '" +
                    std::generic_category().message(atomic_rename_err) +
                    "' and hard link failed with '" +
                    std::generic_category().message(link_err) + "')";
        }
        return false;
    }
    if (out_error != nullptr) {
        *out_error = std::generic_category().message(link_err);
    }
    return false;
#endif
}

std::string PreserveRecoverableBackup(const std::filesystem::path& target_path,
                                      const std::string& original_bytes,
                                      std::string* out_backup_error) {
    const std::string base_name = target_path.filename().string();
    const ExclusiveTempWriteResult sibling_res = WriteBytesToUniqueExclusiveFile(
            target_path.parent_path(),
            ".gobot-recovery-" + base_name + "-",
            ".bak",
            original_bytes,
            std::nullopt);
    if (sibling_res.ok) {
        return sibling_res.path.string();
    }

    std::error_code tmp_ec;
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path(tmp_ec);
    if (!tmp_ec && !tmp_dir.empty()) {
        const ExclusiveTempWriteResult tmp_res = WriteBytesToUniqueExclusiveFile(
                tmp_dir,
                "gobot-recovery-" + base_name + "-",
                ".bak",
                original_bytes,
                std::nullopt);
        if (tmp_res.ok) {
            return tmp_res.path.string();
        }
        if (out_backup_error != nullptr) {
            *out_backup_error = "sibling backup failed (" + sibling_res.error +
                                "); temp-dir backup failed (" + tmp_res.error + ")";
        }
        return {};
    }

    if (out_backup_error != nullptr) {
        *out_backup_error = sibling_res.error;
    }
    return {};
}

struct ManagedDiskFileSnapshot {
    std::filesystem::path path;
    bool existed_before{false};
    std::string original_bytes;
    std::optional<std::filesystem::perms> original_perms;
    bool written_by_transaction{false};
    std::string transaction_written_bytes;
};

struct FileRollbackResult {
    bool ok{false};
    bool ownership_conflict{false};
    std::string error;
    std::string recovery_backup_path;
};

FileRollbackResult RollbackManagedDiskFile(
        const ManagedDiskFileSnapshot& snap,
        const Editor::SaveBranchTestHooksForTesting& hooks) {
    FileRollbackResult res;
    if (snap.path.empty()) {
        res.ok = true;
        return res;
    }

    auto format_with_backup = [&](const std::string& reason, const std::string& existing_backup_path) {
        std::string backup_path = existing_backup_path;
        std::string backup_err;
        if (backup_path.empty() && snap.existed_before) {
            backup_path = PreserveRecoverableBackup(snap.path, snap.original_bytes, &backup_err);
        }
        res.recovery_backup_path = backup_path;
        if (!backup_path.empty()) {
            res.error = reason + " Recoverable backup of original contents preserved at '" + backup_path + "'.";
        } else if (snap.existed_before) {
            res.error = reason + " Additionally failed to write recoverable backup (" + backup_err + ").";
        } else {
            res.error = reason;
        }
    };

    std::string current_bytes;
    bool not_found = false;
    bool not_regular = false;
    std::string read_err;
    const bool read_ok = ReadRegularFileBytesNoFollow(
            snap.path, &current_bytes, &not_found, &not_regular, nullptr, &read_err);

    if (!snap.existed_before) {
        if (not_found) {
            res.ok = true;
            return res;
        }
        if (!snap.written_by_transaction) {
            res.ownership_conflict = true;
            res.error = "Rollback refused to delete '" + snap.path.string() +
                        "': file was not confirmed written by this save transaction.";
            return res;
        }
        if (not_regular) {
            res.ownership_conflict = true;
            res.error = "Rollback refused to delete '" + snap.path.string() +
                        "': path was concurrently replaced by a non-regular entry (symlink or directory).";
            return res;
        }
        if (!read_ok) {
            res.error = "Rollback could not verify transaction ownership of '" + snap.path.string() +
                        "': " + read_err;
            return res;
        }
        if (current_bytes != snap.transaction_written_bytes) {
            res.ownership_conflict = true;
            res.error = "Rollback refused to delete '" + snap.path.string() +
                        "': file contents changed concurrently outside this save transaction.";
            return res;
        }
        if (hooks.inject_rollback_failure) {
            const std::string injected = hooks.inject_rollback_failure(snap.path.string());
            if (!injected.empty()) {
                res.error = "Rollback failed to remove newly created '" + snap.path.string() + "': " + injected;
                return res;
            }
        }
        std::error_code rm_ec;
        const bool removed = std::filesystem::remove(snap.path, rm_ec);
        if (rm_ec || !removed) {
            res.error = "Rollback failed to remove newly created '" + snap.path.string() + "': " +
                        (rm_ec ? rm_ec.message() : "file could not be removed");
            return res;
        }
        res.ok = true;
        return res;
    }

    // Pre-existing file rollback: verify current disk state before overwriting anything.
    if (read_ok && current_bytes == snap.original_bytes) {
        res.ok = true;
        return res;
    }
    if (not_found) {
        res.ownership_conflict = true;
        format_with_backup(
                "Rollback refused to recreate '" + snap.path.string() +
                        "': file disappeared concurrently during save transaction.",
                {});
        return res;
    }
    if (not_regular) {
        res.ownership_conflict = true;
        format_with_backup(
                "Rollback refused to overwrite '" + snap.path.string() +
                        "': target was concurrently replaced by a non-regular entry (symlink or directory).",
                {});
        return res;
    }
    if (!read_ok) {
        format_with_backup(
                "Rollback could not verify transaction ownership of '" + snap.path.string() + "': " + read_err + ".",
                {});
        return res;
    }
    if (!snap.written_by_transaction || current_bytes != snap.transaction_written_bytes) {
        res.ownership_conflict = true;
        format_with_backup(
                "Rollback refused to overwrite concurrently modified '" + snap.path.string() +
                        "': on-disk bytes no longer match this save transaction.",
                {});
        return res;
    }

    if (hooks.inject_rollback_failure) {
        const std::string injected = hooks.inject_rollback_failure(snap.path.string());
        if (!injected.empty()) {
            format_with_backup(
                    "Rollback failed to restore '" + snap.path.string() + "': " + injected + ".",
                    {});
            return res;
        }
    }

    const ExclusiveTempWriteResult temp_res = WriteBytesToUniqueExclusiveFile(
            snap.path.parent_path(),
            ".gobot-rollback-" + snap.path.filename().string() + "-",
            ".tmp",
            snap.original_bytes,
            snap.original_perms);
    if (!temp_res.ok) {
        format_with_backup(
                "Rollback failed to stage restoration of '" + snap.path.string() + "': " + temp_res.error + ".",
                {});
        return res;
    }

    std::string rename_err;
    if (!AtomicReplaceFile(temp_res.path, snap.path, &rename_err)) {
        // Keep the already verified exclusive temp file on disk as the recoverable backup!
        format_with_backup(
                "Rollback failed to replace '" + snap.path.string() + "': " + rename_err + ".",
                temp_res.path.string());
        return res;
    }

    res.ok = true;
    return res;
}

bool StageVerifyAndPublishSceneToDisk(
        const Ref<PackedScene>& packed_scene,
        const std::string& logical_scene_path,
        ResourceSaverFlags flags,
        ManagedDiskFileSnapshot* snap,
        const std::function<void(const std::string&, const std::string&)>& pre_publish_hook,
        std::string* out_error) {
    auto fail = [&](const std::string& msg) {
        if (out_error != nullptr) {
            *out_error = msg;
        }
        return false;
    };
    if (!packed_scene.IsValid() || snap == nullptr || snap->path.empty()) {
        return fail("Invalid scene or destination path for transactional publish.");
    }

    // 1. Serialize deterministically in memory FIRST so transaction ownership bytes come
    //    strictly from this transaction's own serialized artifact (never re-read from target_path).
    USING_ENUM_BITWISE_OPERATORS;
    const std::string old_resource_path = packed_scene->GetPath();
    const bool change_path = static_cast<bool>(flags & ResourceSaverFlags::ChangePath);
    if (change_path && ProjectSettings::HasInstance()) {
        packed_scene->SetPath(ProjectSettings::GetInstance()->LocalizePath(logical_scene_path));
    }
    std::string serialized_payload;
    std::string serialize_err;
    std::vector<std::pair<Ref<Resource>, std::string>> pending_takeovers;
    ResourceFormatSaverSceneInstance saver;
    const bool serialized = saver.SerializeToString(
            logical_scene_path, packed_scene, &serialized_payload, flags, &serialize_err, &pending_takeovers);
    if (change_path) {
        packed_scene->SetPath(old_resource_path);
    }
    if (!serialized) {
        return fail(serialize_err.empty()
                            ? ("Failed to serialize scene '" + logical_scene_path + "'")
                            : serialize_err);
    }

    // 2. Ensure destination parent directory exists before creating exclusive staging file.
    const std::filesystem::path target_dir = snap->path.parent_path();
    if (!target_dir.empty()) {
        std::error_code dir_ec;
        if (!std::filesystem::exists(target_dir, dir_ec)) {
            if (!std::filesystem::create_directories(target_dir, dir_ec) && dir_ec) {
                return fail("Cannot create directory '" + target_dir.string() + "' for '" +
                            logical_scene_path + "': " + dir_ec.message());
            }
        }
    }

    // 3. Write deterministic payload to a unique exclusive .jscn staging file in the same directory.
    const std::string base_name = snap->path.filename().string();
    const ExclusiveTempWriteResult stage_res = WriteBytesToUniqueExclusiveFile(
            target_dir,
            ".gobot-stage-" + base_name + "-",
            ".jscn",
            serialized_payload,
            snap->existed_before ? snap->original_perms : std::nullopt,
            /*use_default_create_mode=*/!snap->existed_before);
    if (!stage_res.ok) {
        return fail("Failed to stage scene '" + logical_scene_path + "': " + stage_res.error);
    }
    struct ScopedStageCleanup {
        std::filesystem::path path;
        bool active{true};
        ~ScopedStageCleanup() {
            if (active && !path.empty()) {
                std::error_code ec;
                std::filesystem::remove(path, ec);
            }
        }
    } stage_cleanup{stage_res.path, true};

    // 4. Verify staged .jscn round-trips cleanly BEFORE touching the live target path.
    {
        Ref<Resource> verify_res = ResourceLoader::Load(
                stage_res.path.string(), "PackedScene", ResourceFormatLoader::CacheMode::Ignore);
        Ref<PackedScene> verify_packed = dynamic_pointer_cast<PackedScene>(verify_res);
        if (!verify_packed.IsValid()) {
            return fail("Round-trip verification failed: staged scene for '" + logical_scene_path +
                        "' could not be reloaded");
        }
        Node* verify_inst = verify_packed->InstantiateDeferred(nullptr);
        if (verify_inst == nullptr) {
            return fail("Round-trip verification failed: staged scene for '" + logical_scene_path +
                        "' could not be instantiated");
        }
        Object::Delete(verify_inst);
    }

    if (pre_publish_hook) {
        pre_publish_hook(stage_res.path.string(), snap->path.string());
    }

    // 5. Re-verify target path still matches the initial pre-transaction snapshot before publishing.
    {
        std::string live_bytes;
        bool live_not_found = false;
        bool live_not_regular = false;
        std::string live_read_err;
        const bool live_read_ok = ReadRegularFileBytesNoFollow(
                snap->path, &live_bytes, &live_not_found, &live_not_regular, nullptr, &live_read_err);
        if (!snap->existed_before) {
            if (!live_not_found) {
                return fail("Refused to publish scene '" + logical_scene_path +
                            "': target path was created concurrently before publish.");
            }
        } else {
            if (live_not_found) {
                return fail("Refused to publish scene '" + logical_scene_path +
                            "': target file disappeared concurrently before publish.");
            }
            if (live_not_regular) {
                return fail("Refused to publish scene '" + logical_scene_path +
                            "': target path was concurrently replaced by a non-regular entry before publish.");
            }
            if (!live_read_ok) {
                return fail("Refused to publish scene '" + logical_scene_path +
                            "': failed to verify target snapshot before publish (" + live_read_err + ").");
            }
            if (live_bytes != snap->original_bytes) {
                return fail("Refused to publish scene '" + logical_scene_path +
                            "': target file was modified concurrently before publish.");
            }
        }
    }

    // 6. Anchor transaction ownership bytes strictly from our in-memory serialized artifact BEFORE publish.
    snap->transaction_written_bytes = std::move(serialized_payload);

    // 7. Publish atomically: non-overwriting exclusive publish for new targets; atomic rename for overwrites.
    std::string publish_err;
    bool published = false;
    if (!snap->existed_before) {
        bool already_exists = false;
        published = PublishNewFileExclusive(stage_res.path, snap->path, &already_exists, &publish_err);
        if (published) {
            stage_cleanup.active = false;
        }
    } else {
        published = AtomicReplaceFile(stage_res.path, snap->path, &publish_err);
        if (published) {
            stage_cleanup.active = false;
        }
    }

    if (!published) {
        snap->transaction_written_bytes.clear();
        snap->written_by_transaction = false;
        return fail("Failed to publish scene '" + logical_scene_path + "': " + publish_err);
    }

    snap->written_by_transaction = true;
    if (static_cast<bool>(flags & ResourceSaverFlags::ReplaceSubResourcePaths)) {
        for (const auto& [saved_resource, sub_id] : pending_takeovers) {
            saved_resource->SetUniqueId(sub_id);
            saved_resource->SetPathWithoutCache(logical_scene_path + "::" + sub_id);
        }
    }
    return true;
}

std::string NativeScenePathForImport(const std::filesystem::path& selected_path) {
    std::filesystem::path native_filename = selected_path.filename();
    native_filename.replace_extension(".jscn");

    ProjectSettings* settings = ProjectSettings::GetInstance();
    if (settings != nullptr && !settings->GetProjectPath().empty()) {
        return "res://" + native_filename.string();
    }

    std::filesystem::path native_path = selected_path;
    native_path.replace_extension(".jscn");
    return settings != nullptr ? settings->LocalizePath(native_path.string()) : native_path.string();
}

std::string FileStemOrFilename(const std::string& path) {
    const std::filesystem::path fs_path(path);
    std::string name = fs_path.stem().string();
    if (name.empty()) {
        name = fs_path.filename().string();
    }
    return name.empty() ? "[unsaved]" : name;
}

std::string ResolveExportTargetAbsolutePath(const std::string& path) {
    if (path.empty()) {
        return {};
    }
    std::string global_path = path;
    if (ProjectSettings::HasInstance()) {
        const auto* settings = ProjectSettings::GetInstance();
        if (path.starts_with("res://")) {
            global_path = settings->GlobalizePath(settings->LocalizePath(path));
        } else {
            global_path = settings->GlobalizePath(path);
        }
    }
    if (global_path.empty() || global_path.find("://") != std::string::npos) {
        return {};
    }
    std::error_code ec;
    const std::filesystem::path fs_path(global_path);
    const std::filesystem::path abs_path = std::filesystem::absolute(fs_path, ec);
    if (ec || abs_path.empty()) {
        return fs_path.lexically_normal().generic_string();
    }
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(abs_path, ec);
    if (!ec && !canonical.empty()) {
        return canonical.lexically_normal().generic_string();
    }
    return abs_path.lexically_normal().generic_string();
}

std::optional<NodePath> CaptureRelativeNodePath(const Node* root, const Node* node) {
    if (root == nullptr || node == nullptr) {
        return std::nullopt;
    }
    if (node == root) {
        return NodePath(".");
    }
    if (!root->IsAncestorOf(node)) {
        return std::nullopt;
    }
    const NodePath relative = root->GetPathTo(node);
    if (relative.IsEmpty()) {
        return std::nullopt;
    }
    return relative;
}

Node* ResolveRelativeNode(Node* root, const std::optional<NodePath>& relative_path) {
    if (root == nullptr || !relative_path.has_value() || relative_path->IsEmpty()) {
        return nullptr;
    }
    if (*relative_path == NodePath(".")) {
        return root;
    }
    return root->GetNodeOrNull(*relative_path);
}

Node* MapNodeBetweenTrees(const Node* source_root, const Node* node, Node* target_root) {
    return ResolveRelativeNode(target_root, CaptureRelativeNodePath(source_root, node));
}

void SelectEditorPlayBackend(SimulationServer* simulation) {
    if (simulation == nullptr || simulation->GetBackendType() != PhysicsBackendType::Null) {
        return;
    }

    const PhysicsBackendInfo mujoco_info =
            PhysicsServer::GetBackendInfo(PhysicsBackendType::MuJoCoCpu);
    if (!mujoco_info.available) {
        return;
    }

    simulation->SetBackendType(PhysicsBackendType::MuJoCoCpu);
    LOG_INFO("Editor Play selected MuJoCo CPU physics backend.");
}

// Enable Motion mode on top-level runtime Robot3D clones strictly AFTER compiling the
// physics world (so q=0 assembly geometry compiles cleanly while SyncRuntimeSceneFromSimulation
// animates authored initial_position and live physics motion in the 3D viewport without
// mutating the authored edited scene or touching SceneCommandStack).
void EnableRuntimeRobotMotion(Node* node) {
    if (node == nullptr) {
        return;
    }
    if (auto* robot = Object::PointerCastTo<Robot3D>(node);
        robot != nullptr && !robot->IsMountedSubRobot() &&
        robot->GetMode() != RobotMode::Motion) {
        robot->SetMode(RobotMode::Motion);
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        EnableRuntimeRobotMotion(node->GetChild(static_cast<int>(i)));
    }
}

bool ShouldSyncRuntimeSceneOnTransition(const SimulationServer* simulation) {
    return simulation != nullptr &&
           (!simulation->HasExternalSession() || !simulation->IsSessionAsynchronous());
}

} // namespace

Editor* Editor::s_singleton = nullptr;

Editor::Editor(WindowInterface* host_window) {
    s_singleton = this;
    SetName("Editor");

    imgui_manager_ = Object::New<ImGuiManager>(host_window);

    edited_scene_ = Object::New<EditedScene>();
    AddChild(edited_scene_, true);
    SetSelected(edited_scene_->GetRoot());
    engine_context_ = new EngineContext(ProjectSettings::GetInstance(),
                                        SimulationServer::GetInstance());
    python::RegisterExternalAppContext(engine_context_);
    engine_context_->SetSceneChangedCallback([this]() {
        ++scene_change_version_;
        scene_dirty_ = engine_context_ != nullptr && engine_context_->IsSceneDirty();
        if (engine_context_ != nullptr && !engine_context_->GetScenePath().empty() &&
            current_scene_path_ != engine_context_->GetScenePath()) {
            current_scene_path_ = engine_context_->GetScenePath();
        }
    });
    engine_context_->SetLoadSceneCallback([this](const std::string& path) {
        return OpenSceneFromPath(path);
    });
    engine_context_->SetResourcePathMovedCallback([this](const std::string& from_path,
                                                         const std::string& to_path,
                                                         bool is_directory) {
        if (python_panel_ != nullptr) {
            python_panel_->SyncMovedScriptPath(from_path, to_path, is_directory);
        }
    });
    scene_play_session_ = std::make_unique<ScenePlaySession>();
    scene_play_session_->SetBeforeRuntimeDestroyCallback([this]() {
        HandleRuntimeSceneWillDestroy();
    });
    planning_scene_bridge_ = std::make_unique<PlanningSceneBridge>();
    ik_ghost_session_ = std::make_unique<InteractiveIKGhostSession>(planning_scene_bridge_.get());
    motion_planning_session_ = std::make_unique<MotionPlanningSession>(planning_scene_bridge_.get());
    trajectory_execution_session_ = std::make_unique<TrajectoryExecutionSession>();
    BindEngineContextToEditedScene();
    python::SetActiveAppContext(engine_context_);
    python::PythonScriptRunner::SetSceneScriptContext(engine_context_);
    python::PythonScriptRunner::SetSceneScriptRoot(GetEditedSceneRoot(), engine_context_->GetSceneEpoch());

    node3d_editor_ = Object::New<Node3DEditor>();
    node3d_editor_->SetName("Node3DEditor");
    AddChild(node3d_editor_);

    spdlog::sink_ptr sink = std::make_shared<ImGuiConsoleSinkMultiThreaded>();
    Logger::GetInstance().AddSink(sink);

    EditorInspector::AddInspectorPlugin(MakeRef<EditorInspectorDefaultPlugin>());

    AddChild(Object::New<ConsolePanel>());
    python_panel_ = Object::New<PythonPanel>();
    AddChild(python_panel_);
    scene_bundle_panel_ = Object::New<SceneBundlePanel>();
    AddChild(scene_bundle_panel_);
    asset_browser_panel_ = Object::New<AssetBrowserPanel>();
    AddChild(asset_browser_panel_);
    scene_editor_panel_ = Object::New<SceneEditorPanel>();
    AddChild(scene_editor_panel_);
    inspector_panel_ = Object::New<InspectorPanel>();
    AddChild(inspector_panel_);
    AddChild(Object::New<PhysicsPanel>());
    AddChild(Object::New<TactilePanel>());
    AddChild(Object::New<MotionPlanningPanel>());
    resource_panel_ = Object::New<ResourcePanel>();
    AddChild(resource_panel_);

    ApplyWorkspacePresetPanelVisibility(active_workspace_preset_);

    workspace_manager_ = std::make_unique<EditorWorkspaceManager>();
    if (imgui_manager_ != nullptr && !imgui_manager_->IsHeadless()) {
        const std::filesystem::path config_dir = ImGuiManager::ResolveConfigDirectory();
        if (!config_dir.empty() && workspace_manager_->Initialize(config_dir)) {
            workspace_persistence_enabled_ = true;
            pending_workspace_action_ = PendingWorkspaceAction::LoadStartup;
            dock_layout_locked_ = workspace_manager_->IsLayoutLocked();
            const char* env_viewports = std::getenv("GOBOT_EDITOR_OS_VIEWPORTS");
            if (env_viewports == nullptr || *env_viewports == '\0') {
                imgui_manager_->SetOsFloatingViewportsEnabled(
                        workspace_manager_->IsOsFloatingViewportsEnabled());
            }
            const auto& mig = workspace_manager_->GetMigrationReport();
            if (mig.succeeded && mig.migrated_preset_created) {
                SetAuthoringStatusNotice(
                        false,
                        "Migrated legacy layout to 'Migrated Previous' (backup saved as imgui.ini.bak).");
            } else if (workspace_manager_->LoadedFromCorruptFallback()) {
                SetAuthoringStatusNotice(
                        true,
                        "Workspace config was corrupt; started cleanly in Default layout.");
            }
        }
    }

    file_browser_ = new ImGui::FileBrowser();
    file_browser_->SetTitle("File Browser");

    project_hook_runner_ = std::make_unique<ProjectHookRunner>();
    BeginCurrentProjectLoad();
}

Editor::~Editor() {
    if (!shutdown_workspace_persisted_ && workspace_persistence_enabled_ &&
        has_rendered_dock_frame_ && workspace_manager_ != nullptr &&
        ImGui::GetCurrentContext() != nullptr) {
        shutdown_workspace_persisted_ = true;
        PersistActiveWorkspace(EditorWorkspaceSaveReason::AutoShutdown);
    }
    workspace_manager_.reset();

    project_hook_runner_.reset();
    trajectory_execution_session_.reset();
    motion_planning_session_.reset();
    ik_ghost_session_.reset();
    planning_scene_bridge_.reset();
    if (scene_play_session_ != nullptr) {
        scene_play_session_->SetBeforeRuntimeDestroyCallback(nullptr);
        scene_play_session_->Stop();
    }
    ReleasePendingResetPlayLock();
    python::PythonScriptRunner::ShutdownSimulationWorkers();
    python::PythonScriptRunner::ClearSceneScriptContext(engine_context_);
    if (python::GetActiveAppContextOrNull() == engine_context_) {
        python::SetActiveAppContext(nullptr);
    }
    python::UnregisterExternalAppContext(engine_context_);
    delete engine_context_;
    engine_context_ = nullptr;
    s_singleton = nullptr;

    delete file_browser_;
    delete imgui_manager_;
}

Editor* Editor::GetInstance() {
    ERR_FAIL_COND_V_MSG(s_singleton == nullptr, nullptr, "Must call this after initialize Editor");
    return s_singleton;
}

Node3D* Editor::GetEditedSceneRoot() const {
    return edited_scene_ ? edited_scene_->GetRoot() : nullptr;
}

Node* Editor::GetActiveSceneRoot() const {
    if (scene_play_session_ != nullptr && scene_play_session_->IsRunning()) {
        return scene_play_session_->GetRuntimeRoot();
    }
    return GetEditedSceneRoot();
}

SceneTree* Editor::GetRuntimeSceneTree() const {
    if (scene_play_session_ != nullptr && scene_play_session_->IsRunning()) {
        return scene_play_session_->GetRuntimeTree();
    }
    return nullptr;
}

Node* Editor::GetSceneTreeRoot() const {
    return GetActiveSceneRoot();
}

bool Editor::IsRuntimeNode(const Node* node) const {
    if (node == nullptr || scene_play_session_ == nullptr || !scene_play_session_->IsRunning()) {
        return false;
    }

    Node* runtime_root = scene_play_session_->GetRuntimeRoot();
    return runtime_root != nullptr && (node == runtime_root || runtime_root->IsAncestorOf(node));
}

bool Editor::IsRuntimeObject(const Object* object) const {
    if (object == nullptr || scene_play_session_ == nullptr || !scene_play_session_->IsRunning()) {
        return false;
    }

    if (const auto* node = Object::PointerCastTo<Node>(const_cast<Object*>(object))) {
        return IsRuntimeNode(node);
    }

    if (const auto* resource = Object::PointerCastTo<Resource>(const_cast<Object*>(object))) {
        return scene_play_session_->OwnsRuntimeResource(resource);
    }

    return false;
}

void Editor::RegisterRuntimeResource(const Resource* resource) {
    if (scene_play_session_ != nullptr) {
        scene_play_session_->RegisterRuntimeResource(resource);
    }
}

bool Editor::IsSceneTreeReadOnly() const {
    return IsPlayActiveOrResetPending();
}

void Editor::BindEngineContextToEditedScene() {
    if (engine_context_ == nullptr) {
        return;
    }

    engine_context_->SetSceneRoot(GetEditedSceneRoot(),
                                  false,
                                  current_scene_path_);
}

Node* Editor::GetSelected() const {
    const auto nodes = GetSelectedNodes();
    return nodes.empty() ? nullptr : nodes.back();
}

std::vector<Node*> Editor::GetSelectedNodes() const {
    std::vector<Node*> result;
    result.reserve(selected_ids_.size());
    std::unordered_set<ObjectID> seen;
    const bool play_running = IsScenePlaySessionRunning();
    Node* edited_root = play_running ? nullptr : GetEditedSceneRoot();
    for (const ObjectID id : selected_ids_) {
        if (id.IsNull() || !seen.insert(id).second) {
            continue;
        }
        auto* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id));
        if (node == nullptr || node->IsDeletedInUndo()) {
            continue;
        }
        if (play_running && !IsRuntimeNode(node)) {
            continue;
        }
        if (!play_running && edited_root != nullptr &&
            node != edited_root && !edited_root->IsAncestorOf(node)) {
            continue;
        }
        result.push_back(node);
    }
    return result;
}

std::size_t Editor::GetSelectionCount() const {
    return GetSelectedNodes().size();
}

bool Editor::IsSelected(const Node* node) const {
    if (node == nullptr || node->IsDeletedInUndo()) {
        return false;
    }
    const ObjectID target_id = node->GetInstanceId();
    if (target_id.IsNull()) {
        return false;
    }
    const bool play_running = IsScenePlaySessionRunning();
    if (play_running) {
        if (!IsRuntimeNode(node)) {
            return false;
        }
    } else if (Node* edited_root = GetEditedSceneRoot();
               edited_root != nullptr && node != edited_root && !edited_root->IsAncestorOf(node)) {
        return false;
    }
    return std::find(selected_ids_.begin(), selected_ids_.end(), target_id) != selected_ids_.end();
}

void Editor::SetSelected(Node* selected) {
    if (selected == nullptr) {
        selected_ids_.clear();
        return;
    }
    SetSelectedNodes({selected}, selected);
}

void Editor::SetSelectedNodes(const std::vector<Node*>& nodes, Node* primary) {
    selected_ids_.clear();
    const bool play_running = IsScenePlaySessionRunning();
    Node* edited_root = play_running ? nullptr : GetEditedSceneRoot();
    auto normalize_node = [&](Node* candidate) -> Node* {
        if (candidate == nullptr || candidate->IsDeletedInUndo()) {
            return nullptr;
        }
        if (play_running && !IsRuntimeNode(candidate)) {
            return MapNodeBetweenTrees(
                    GetEditedSceneRoot(),
                    candidate,
                    scene_play_session_->GetRuntimeRoot());
        }
        if (!play_running && edited_root != nullptr &&
            candidate != edited_root && !edited_root->IsAncestorOf(candidate)) {
            return nullptr;
        }
        return candidate;
    };

    std::unordered_set<ObjectID> seen;
    for (Node* candidate : nodes) {
        Node* resolved = normalize_node(candidate);
        if (resolved == nullptr) {
            continue;
        }
        const ObjectID id = resolved->GetInstanceId();
        if (!id.IsNull() && seen.insert(id).second) {
            selected_ids_.push_back(id);
        }
    }

    if (primary != nullptr) {
        Node* resolved_primary = normalize_node(primary);
        if (resolved_primary != nullptr) {
            const ObjectID primary_id = resolved_primary->GetInstanceId();
            if (!primary_id.IsNull()) {
                selected_ids_.erase(
                        std::remove(selected_ids_.begin(), selected_ids_.end(), primary_id),
                        selected_ids_.end());
                selected_ids_.push_back(primary_id);
            }
        }
    }
}

void Editor::AddToSelection(Node* node) {
    if (node == nullptr) {
        return;
    }
    auto current = GetSelectedNodes();
    current.push_back(node);
    SetSelectedNodes(current, node);
}

void Editor::RemoveFromSelection(Node* node) {
    if (node == nullptr) {
        return;
    }
    const ObjectID target_id = node->GetInstanceId();
    selected_ids_.erase(
            std::remove(selected_ids_.begin(), selected_ids_.end(), target_id),
            selected_ids_.end());
}

void Editor::ToggleSelection(Node* node) {
    if (node == nullptr) {
        return;
    }
    if (IsSelected(node)) {
        RemoveFromSelection(node);
    } else {
        AddToSelection(node);
    }
}

void Editor::ClearSelection() {
    selected_ids_.clear();
}

Node* Editor::ResolveViewportPickSelection(Node* picked,
                                           Node* current_selected,
                                           const Node* scene_root) {
    if (picked == nullptr || scene_root == nullptr) {
        return picked;
    }

    Node* outermost = Node::FindOutermostSceneInstance(picked, scene_root);
    if (outermost == nullptr) {
        return picked;
    }

    if (current_selected != nullptr &&
        (current_selected == outermost || outermost->IsAncestorOf(current_selected))) {
        return picked;
    }

    return outermost;
}

Node* Editor::ResolveViewportToggleSelection(Node* picked,
                                             const std::vector<Node*>& selected_nodes,
                                             Node* current_selected,
                                             const Node* scene_root) {
    if (picked == nullptr) {
        return nullptr;
    }
    if (std::find(selected_nodes.begin(), selected_nodes.end(), picked) != selected_nodes.end()) {
        return picked;
    }
    return ResolveViewportPickSelection(picked, current_selected, scene_root);
}

bool Editor::SyncRuntimeSceneFromSimulation() {
    if (!IsScenePlaySessionRunning() || !SimulationServer::HasInstance()) {
        return false;
    }

    SimulationServer* simulation = SimulationServer::GetInstance();
    if (!simulation->HasActiveSession() ||
        simulation->GetSceneRoot() != scene_play_session_->GetRuntimeRoot()) {
        return false;
    }

    if (simulation->SyncSceneFromWorld()) {
        return true;
    }

    const std::string& error = simulation->GetLastError();
    RequestPlayError(error.empty() ? "Failed to synchronize the runtime simulation scene."
                                   : error);
    return false;
}

bool Editor::SaveEditedScene(const std::string& path) const {
    if (path == current_scene_path_) {
        SaveCurrentSceneViewState(true);
    }

    if (edited_scene_ == nullptr || !edited_scene_->SaveToPath(path)) {
        return false;
    }

    SceneAuthoring::InvalidateAssetCache();
    if (resource_panel_ != nullptr) {
        resource_panel_->Refresh();
    }
    return true;
}

bool Editor::ExportFlattenedSnapshot(const std::string& path, FlattenedExportReport* out_report) {
    if (out_report != nullptr) {
        *out_report = FlattenedExportReport{};
    }
    if (IsPlayActiveOrResetPending()) {
        const std::string msg = fmt::format(
                "Cannot export flattened snapshot '{}' while Scene Play is active.", path);
        if (out_report != nullptr) {
            out_report->error = msg;
        }
        LOG_WARN("{}", msg);
        return false;
    }
    if (edited_scene_ == nullptr || edited_scene_->GetRoot() == nullptr) {
        const std::string msg = fmt::format(
                "Cannot export flattened snapshot '{}': edited scene is null.", path);
        if (out_report != nullptr) {
            out_report->error = msg;
        }
        LOG_ERROR("{}", msg);
        return false;
    }
    if (path.empty()) {
        const std::string msg = "Cannot export flattened snapshot: target path is empty.";
        if (out_report != nullptr) {
            out_report->error = msg;
        }
        LOG_ERROR("{}", msg);
        return false;
    }

    const std::string resolved_target = ResolveExportTargetAbsolutePath(path);
    if (resolved_target.empty()) {
        const std::string msg = fmt::format(
                "Failed to resolve target path '{}' for flattened snapshot export.", path);
        if (out_report != nullptr) {
            out_report->error = msg;
        }
        LOG_ERROR("{}", msg);
        RequestExportNotice("Export Flattened Snapshot Failed", msg);
        return false;
    }

    const std::string open_source =
            (engine_context_ != nullptr && !engine_context_->GetSceneSourcePath().empty())
                    ? ResolveAbsoluteResourcePath(engine_context_->GetSceneSourcePath())
                    : std::string();
    const std::string current_source =
            !current_scene_path_.empty()
                    ? ResolveAbsoluteResourcePath(current_scene_path_)
                    : std::string();
    if ((!open_source.empty() && open_source == resolved_target) ||
        (!current_source.empty() && current_source == resolved_target)) {
        const std::string msg = fmt::format(
                "Refusing to overwrite the currently open authored scene '{}' with a flattened snapshot. "
                "Choose a separate output .jscn file.",
                current_scene_path_.empty() ? path : current_scene_path_);
        if (out_report != nullptr) {
            out_report->error = msg;
        }
        LOG_ERROR("{}", msg);
        RequestExportNotice("Export Flattened Snapshot Blocked", msg);
        return false;
    }

    std::unordered_set<std::string> referenced_scene_paths;
    bool dependency_scan_complete = true;
    std::string dependency_scan_error;
    auto record_scan_result = [&](bool ok, const std::string& error) {
        if (!ok) {
            dependency_scan_complete = false;
            if (dependency_scan_error.empty() && !error.empty()) {
                dependency_scan_error = error;
            }
        }
    };
    // 1. Latest recursive on-disk dependencies of the currently open authored scene file itself.
    if (!current_scene_path_.empty()) {
        std::string err;
        record_scan_result(
                PackedScene::CollectReferencedScenePaths(
                        current_scene_path_, &referenced_scene_paths, &err),
                err);
    }
    if (!open_source.empty() && open_source != current_source) {
        std::string err;
        record_scan_result(
                PackedScene::CollectReferencedScenePaths(
                        open_source, &referenced_scene_paths, &err),
                err);
    }
    // 2. Active scene tree instances, unresolved attachments, and their on-disk dependencies.
    {
        std::string err;
        record_scan_result(
                PackedScene::CollectReferencedScenePaths(
                        edited_scene_->GetRoot(), &referenced_scene_paths, &err),
                err);
    }
    // 3. Undo/Redo-retained scene instances and their on-disk dependencies.
    if (engine_context_ != nullptr) {
        std::vector<Ref<PackedScene>> retained_scenes;
        engine_context_->CollectCommandReferencedPackedScenes(&retained_scenes);
        for (const Ref<PackedScene>& retained_scene : retained_scenes) {
            std::string err;
            record_scan_result(
                    PackedScene::CollectReferencedScenePaths(
                            retained_scene, &referenced_scene_paths, &err),
                    err);
        }
    }
    if (referenced_scene_paths.contains(resolved_target)) {
        const std::string msg = fmt::format(
                "Refusing to overwrite referenced source scene asset '{}' with a flattened snapshot. "
                "Choose a separate output .jscn file.",
                path);
        if (out_report != nullptr) {
            out_report->error = msg;
        }
        LOG_ERROR("{}", msg);
        RequestExportNotice("Export Flattened Snapshot Blocked", msg);
        return false;
    }
    if (!dependency_scan_complete) {
        const std::string msg = fmt::format(
                "Refusing to export flattened snapshot '{}': unable to completely verify referenced "
                "source scene dependencies ({}).",
                path,
                dependency_scan_error.empty()
                        ? "incomplete scene dependency scan"
                        : dependency_scan_error);
        if (out_report != nullptr) {
            out_report->error = msg;
        }
        LOG_ERROR("{}", msg);
        RequestExportNotice("Export Flattened Snapshot Blocked", msg);
        return false;
    }

    FlattenedExportReport report;
    if (!edited_scene_->ExportFlattenedSnapshot(resolved_target, &report)) {
        if (out_report != nullptr) {
            *out_report = report;
        }
        const std::string msg = !report.error.empty()
                ? fmt::format("Failed to export flattened snapshot to '{}':\n\n{}", path, report.error)
                : fmt::format("Failed to export flattened snapshot to '{}'.", path);
        LOG_ERROR("{}", msg);
        RequestExportNotice("Export Flattened Snapshot Failed", msg);
        return false;
    }

    if (out_report != nullptr) {
        *out_report = report;
    }
    if (resource_panel_ != nullptr) {
        resource_panel_->Refresh();
    }

    if (report.HasWarnings()) {
        const std::string msg = fmt::format(
                "Exported flattened snapshot to '{}'.\n\n"
                "Excluded non-active authoring records:\n"
                "- Unresolved overrides: {}\n"
                "- Rejected overrides: {}\n"
                "- Unresolved local attachments: {}\n\n"
                "Your current edited scene remains unchanged.",
                path,
                report.excluded_unresolved_overrides,
                report.excluded_rejected_overrides,
                report.excluded_unresolved_attachments);
        RequestExportNotice("Export Flattened Snapshot Complete (With Warnings)", msg);
    }

    LOG_INFO("Exported flattened snapshot: {}", path);
    return true;
}

bool Editor::SaveCurrentScene() {
    if (!HasCurrentScenePath()) {
        OpenSceneFileDialog(SceneFileDialogMode::SaveAs);
        return false;
    }

    if (SaveEditedScene(current_scene_path_)) {
        ClearSceneDirty();
        RecordLoadedDependencyDiskState();
        if (scene_bundle_panel_ != nullptr) {
            scene_bundle_panel_->NotifySceneSavedOrChanged();
        }
        if (asset_browser_panel_ != nullptr) {
            asset_browser_panel_->NotifyAssetModified(current_scene_path_);
        }
        LOG_INFO("Saved scene: {}", current_scene_path_);
        return true;
    }

    LOG_ERROR("Failed to save scene: {}", current_scene_path_);
    return false;
}

bool Editor::LoadEditedScene(const std::string& path) {
    StopScenePlaySession();
    ClearPanelNodeReferences();
    ClearAuthoringStatusNotice();
    SceneAuthoring::InvalidateAssetCache();
    const std::string extension = ToLower(std::filesystem::path(path).extension().string());
    const bool default_robot_motion_mode = extension == ".urdf" || extension == ".xml";
    if (edited_scene_ == nullptr || !edited_scene_->LoadFromPath(path, default_robot_motion_mode)) {
        return false;
    }

    SetSelected(edited_scene_->GetRoot());
    BindEngineContextToEditedScene();
    return true;
}

bool Editor::OpenSceneFromPath(const std::string& path) {
    if (!LoadEditedScene(path)) {
        LOG_ERROR("Failed to open scene: {}", path);
        return false;
    }

    current_scene_path_ = path;
    BindEngineContextToEditedScene();
    ClearSceneDirty();
    RestoreCurrentSceneViewState();
    UpdatePythonPanelFromSceneRootScript();
    RecordLoadedDependencyDiskState();
    if (scene_bundle_panel_ != nullptr) {
        scene_bundle_panel_->NotifySceneSwitched(current_scene_path_);
    }
    LOG_INFO("Opened scene: {}", current_scene_path_);
    return true;
}

void Editor::RequestOpenSceneFromPath(const std::string& path) {
    RequestSceneSwitch([this, path]() {
        OpenSceneFromPath(path);
    });
}

bool Editor::NewEditedScene() {
    StopScenePlaySession();
    ClearPanelNodeReferences();
    ClearAuthoringStatusNotice();
    if (edited_scene_ == nullptr || !edited_scene_->NewScene()) {
        LOG_ERROR("Failed to create a new scene.");
        return false;
    }

    SetSelected(edited_scene_->GetRoot());
    SaveCurrentSceneViewState();
    current_scene_path_.clear();
    BindEngineContextToEditedScene();
    node3d_editor_->ResetCamera();
    ClearSceneDirty();
    loaded_dependency_disk_state_.clear();
    if (scene_bundle_panel_ != nullptr) {
        scene_bundle_panel_->NotifySceneSwitched({});
    }
    LOG_INFO("Created a new scene.");
    return true;
}

void Editor::RequestNewEditedScene() {
    RequestSceneSwitch([this]() {
        NewEditedScene();
    });
}

void Editor::RequestImportSceneFromPath(const std::string& path) {
    if (path.empty()) {
        return;
    }
    RequestSceneSwitch([this, path]() {
        if (LoadEditedScene(path)) {
            current_scene_path_ = NativeScenePathForImport(std::filesystem::path(path));
            BindEngineContextToEditedScene();
            RestoreCurrentSceneViewState();
            if (engine_context_ != nullptr) {
                engine_context_->MarkSceneDirtyBaseline();
            } else {
                scene_dirty_ = true;
                ++scene_change_version_;
            }
            loaded_dependency_disk_state_.clear();
            if (scene_bundle_panel_ != nullptr) {
                scene_bundle_panel_->NotifySceneSwitched(current_scene_path_);
            }
            LOG_INFO("Imported scene: {}. Native save target: {}", path, current_scene_path_);
        } else {
            SetAuthoringStatusNotice(true, "Failed to import scene: " + path);
            LOG_ERROR("Failed to import scene: {}", path);
        }
    });
}

void Editor::SetAuthoringStatusNotice(bool is_error, std::string message) {
    authoring_status_notice_.active = !message.empty();
    authoring_status_notice_.is_error = is_error;
    authoring_status_notice_.message = std::move(message);
    authoring_status_notice_.timestamp = std::chrono::steady_clock::now();
}

void Editor::ClearAuthoringStatusNotice() {
    authoring_status_notice_ = {};
}

bool Editor::AddSceneToEditedScene(const std::string& path,
                                   Node* parent,
                                   std::string* out_error) {
    return AddSceneToEditedSceneAtTransform(
            path, parent, Affine3::Identity(), /*apply_world_transform=*/false, out_error);
}

bool Editor::AddSceneToEditedSceneAtTransform(const std::string& path,
                                              Node* parent,
                                              const Affine3& world_transform,
                                              bool apply_world_transform,
                                              std::string* out_error) {
    auto fail = [&](const std::string& msg) {
        if (out_error != nullptr) {
            *out_error = msg;
        }
        SetAuthoringStatusNotice(true, msg);
        LOG_ERROR("Cannot add scene '{}': {}", path, msg);
        return false;
    };

    if (IsPlayActiveOrResetPending()) {
        return fail("Cannot add scene while Scene Play is active.");
    }

    Node3D* root = GetEditedSceneRoot();
    if (root == nullptr || engine_context_ == nullptr) {
        return fail("No active edited scene.");
    }

    Node* target_parent = parent != nullptr ? parent : static_cast<Node*>(root);
    const std::string owner_scene_path =
            !engine_context_->GetSceneSourcePath().empty()
                    ? engine_context_->GetSceneSourcePath()
                    : current_scene_path_;

    const SceneDropValidation validation = SceneAuthoring::InspectSceneResourceDrop(
            path, target_parent, root, owner_scene_path, IsSceneTreeReadOnly());
    if (!validation.valid) {
        return fail(validation.reason.empty() ? "Scene drop validation failed." : validation.reason);
    }

    Ref<Resource> resource = ResourceLoader::Load(path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse);
    Ref<PackedScene> packed_scene = dynamic_pointer_cast<PackedScene>(resource);
    if (!packed_scene.IsValid()) {
        return fail("ResourceLoader did not return a PackedScene.");
    }
    if (packed_scene->GetPath().empty()) {
        packed_scene->SetPath(NormalizeResourcePath(path), false);
    }

    const bool needs_transaction =
            apply_world_transform || validation.update_mount_child_link;
    const std::string tx_name = validation.action_kind == SceneDropActionKind::MountRobotOnJoint
            ? "Mount Scene Instance"
            : "Add Scene Instance";

    if (needs_transaction && !engine_context_->BeginSceneTransaction(tx_name)) {
        return fail("Failed to begin scene edit transaction.");
    }

    auto command_result = std::make_shared<SceneCommandNodeResult>();
    auto add_command = std::make_unique<AddPackedSceneChildCommand>(
            target_parent->GetInstanceId(),
            packed_scene,
            true,
            true,
            command_result);
    if (!engine_context_->ExecuteSceneCommand(std::move(add_command))) {
        if (needs_transaction) {
            engine_context_->CancelSceneTransaction();
        }
        return fail("Failed to attach scene instance.");
    }

    auto* added = Object::PointerCastTo<Node>(ObjectDB::GetInstance(command_result->node_id));
    if (apply_world_transform && added != nullptr &&
        validation.action_kind != SceneDropActionKind::MountRobotOnJoint &&
        Object::PointerCastTo<Node3D>(added) != nullptr) {
        if (!engine_context_->ExecuteSceneCommand(std::make_unique<SetNode3DTransformCommand>(
                    added->GetInstanceId(), world_transform, /*global=*/true))) {
            engine_context_->CancelSceneTransaction();
            return fail("Failed to place scene instance at drop position.");
        }
    }

    if (validation.update_mount_child_link && !validation.resolved_mount_child_link.empty()) {
        if (!engine_context_->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
                    target_parent->GetInstanceId(),
                    "child_link",
                    Variant(validation.resolved_mount_child_link),
                    /*allow_merge=*/false,
                    "Update Mount Joint Child Link"))) {
            engine_context_->CancelSceneTransaction();
            return fail("Failed to update mount Joint3D child_link.");
        }
    }

    if (needs_transaction && !engine_context_->CommitSceneTransaction()) {
        engine_context_->CancelSceneTransaction();
        return fail("Failed to commit scene instance transaction.");
    }

    SetSelected(added);
    if (!validation.advisory_warning.empty()) {
        SetAuthoringStatusNotice(false, validation.summary + " (" + validation.advisory_warning + ")");
    } else {
        SetAuthoringStatusNotice(false, validation.summary);
    }
    return true;
}

bool Editor::AddMeshToEditedSceneAtTransform(const std::string& mesh_path,
                                             Node* parent,
                                             const Affine3& world_transform,
                                             bool apply_world_transform,
                                             std::string* out_error) {
    auto fail = [&](const std::string& msg) {
        if (out_error != nullptr) *out_error = msg;
        SetAuthoringStatusNotice(true, msg);
        LOG_ERROR("Cannot add mesh '{}': {}", mesh_path, msg);
        return false;
    };

    if (IsPlayActiveOrResetPending()) {
        return fail("Cannot add mesh while Scene Play is active.");
    }
    Node3D* root = GetEditedSceneRoot();
    if (root == nullptr || engine_context_ == nullptr) {
        return fail("No active edited scene.");
    }
    Node* target_parent = parent != nullptr ? parent : static_cast<Node*>(root);
    if (target_parent->IsDeletedInUndo() ||
        (target_parent != root && !root->IsAncestorOf(target_parent))) {
        return fail("Drop target is not part of the active edited scene.");
    }

    const std::string norm_path = NormalizeResourcePath(mesh_path);
    Ref<Resource> res = ResourceLoader::Load(norm_path, "Mesh", ResourceFormatLoader::CacheMode::Reuse);
    Ref<Mesh> mesh = dynamic_pointer_cast<Mesh>(res);
    if (!mesh.IsValid()) {
        return fail("Failed to load mesh resource '" + norm_path + "'.");
    }
    if (mesh->GetPath().empty()) {
        mesh->SetPath(norm_path, false);
    }

    auto* mesh_node = Object::New<MeshInstance3D>();
    std::string stem = std::filesystem::path(norm_path).stem().string();
    if (stem.empty()) stem = "MeshInstance3D";
    mesh_node->SetName(stem);
    mesh_node->SetMesh(mesh);

    std::string edit_error;
    if (!target_parent->CanEditChildren(mesh_node, &edit_error)) {
        Object::Delete(mesh_node);
        return fail(edit_error.empty() ? "Cannot add mesh under selected target." : edit_error);
    }

    Affine3 placed_tf = world_transform;
    if (apply_world_transform) {
        if (auto geom = mesh->GetGeometry(); geom != nullptr && !geom->surfaces.empty()) {
            RealType min_z = std::numeric_limits<RealType>::infinity();
            for (const auto& s : geom->surfaces) {
                if (s.bounds.IsValid()) {
                    min_z = std::min(min_z, s.bounds.GetMin().z());
                }
            }
            if (std::isfinite(static_cast<double>(min_z)) && min_z < static_cast<RealType>(0.0)) {
                placed_tf.translation().z() -= min_z;
            }
        }
    }

    const bool needs_tx = apply_world_transform;
    if (needs_tx && !engine_context_->BeginSceneTransaction("Add Mesh Instance")) {
        Object::Delete(mesh_node);
        return fail("Failed to begin add mesh transaction.");
    }
    if (!engine_context_->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
                target_parent->GetInstanceId(), mesh_node->GetInstanceId(), true))) {
        if (needs_tx) engine_context_->CancelSceneTransaction();
        Object::Delete(mesh_node);
        return fail("Failed to attach MeshInstance3D.");
    }
    if (apply_world_transform &&
        !engine_context_->ExecuteSceneCommand(std::make_unique<SetNode3DTransformCommand>(
                mesh_node->GetInstanceId(), placed_tf, /*global=*/true))) {
        engine_context_->CancelSceneTransaction();
        return fail("Failed to place MeshInstance3D at drop transform.");
    }
    if (needs_tx && !engine_context_->CommitSceneTransaction()) {
        engine_context_->CancelSceneTransaction();
        return fail("Failed to commit add mesh transaction.");
    }

    SetSelected(mesh_node);
    SetAuthoringStatusNotice(false, "Added mesh '" + mesh_node->GetName() + "'");
    return true;
}

bool Editor::ApplyMaterialToNode(Node* target_node,
                                 const std::string& material_path,
                                 std::string* out_error) {
    auto fail = [&](const std::string& msg) {
        if (out_error != nullptr) *out_error = msg;
        SetAuthoringStatusNotice(true, msg);
        LOG_ERROR("Cannot apply material '{}': {}", material_path, msg);
        return false;
    };

    if (IsPlayActiveOrResetPending()) {
        return fail("Cannot apply material while Scene Play is active.");
    }
    Node3D* root = GetEditedSceneRoot();
    if (root == nullptr || engine_context_ == nullptr) {
        return fail("No active edited scene.");
    }
    auto* mesh_node = Object::PointerCastTo<MeshInstance3D>(target_node);
    if (mesh_node == nullptr || mesh_node->IsDeletedInUndo() ||
        (mesh_node != root && !root->IsAncestorOf(mesh_node))) {
        return fail("Material must be applied to an editable MeshInstance3D node.");
    }

    std::string prop_err;
    if (!mesh_node->CanEditProperty("material", &prop_err)) {
        return fail(prop_err.empty() ? "Target MeshInstance3D material is read-only." : prop_err);
    }

    const std::string norm_path = NormalizeResourcePath(material_path);
    Ref<Resource> res = ResourceLoader::Load(norm_path, "Material", ResourceFormatLoader::CacheMode::Reuse);
    Ref<Material> mat = dynamic_pointer_cast<Material>(res);
    if (!mat.IsValid()) {
        return fail("Failed to load material resource '" + norm_path + "'.");
    }
    if (mat->GetPath().empty()) {
        mat->SetPath(norm_path, false);
    }

    if (!engine_context_->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
                mesh_node->GetInstanceId(),
                "material",
                Variant(mat),
                /*allow_merge=*/false,
                "Assign Material"))) {
        return fail("Failed to assign material to '" + mesh_node->GetName() + "'.");
    }

    SetSelected(mesh_node);
    SetAuthoringStatusNotice(false, "Applied material '" +
                                    std::filesystem::path(norm_path).filename().string() +
                                    "' to '" + mesh_node->GetName() + "'");
    return true;
}

bool Editor::ImportRobotModelToEditedSceneAtTransform(const std::string& model_path,
                                                      Node* parent,
                                                      const Affine3& world_transform,
                                                      bool apply_world_transform,
                                                      std::string* out_error) {
    auto fail = [&](const std::string& msg) {
        if (out_error != nullptr) *out_error = msg;
        SetAuthoringStatusNotice(true, msg);
        LOG_ERROR("Cannot import robot model '{}': {}", model_path, msg);
        return false;
    };

    if (IsPlayActiveOrResetPending()) {
        return fail("Cannot import robot model while Scene Play is active.");
    }
    Node3D* root = GetEditedSceneRoot();
    if (root == nullptr || engine_context_ == nullptr) {
        return fail("No active edited scene.");
    }
    Node* target_parent = parent != nullptr ? parent : static_cast<Node*>(root);
    if (target_parent->IsDeletedInUndo() ||
        (target_parent != root && !root->IsAncestorOf(target_parent))) {
        return fail("Drop target is not part of the active edited scene.");
    }

    const std::string norm_path = NormalizeResourcePath(model_path);
    const std::string ext_lower = ToLower(std::filesystem::path(norm_path).extension().string());
    bool is_mjcf = (ext_lower == ".mjcf");
    if (!is_mjcf && ext_lower == ".xml") {
        std::string global_path = norm_path;
        if (ProjectSettings::HasInstance() && ProjectSettings::GetInstance() != nullptr) {
            global_path = ProjectSettings::GetInstance()->GlobalizePath(norm_path);
        }
        std::ifstream ifs(global_path, std::ios::binary);
        if (ifs.is_open()) {
            std::string head(4096u, '\0');
            ifs.read(head.data(), static_cast<std::streamsize>(head.size()));
            head.resize(static_cast<std::size_t>(ifs.gcount()));
            const std::string head_lower = ToLower(head);
            if (head_lower.find("<mujoco") != std::string::npos) {
                is_mjcf = true;
            }
        }
    }

    if (is_mjcf && !ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        return fail("MJCF import requires MuJoCo support (reconfigure with -DGOB_BUILD_MUJOCO=ON).");
    }

    // In-memory import (D3 Option A): never writes an implicit .jscn beside the source URDF/MJCF.
    Ref<Resource> res = ResourceLoader::Load(norm_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore);
    Ref<PackedScene> packed = dynamic_pointer_cast<PackedScene>(res);
    if (!packed.IsValid()) {
        return fail("Failed to import robot model '" + norm_path + "' into memory.");
    }

    if (Node* probe = packed->InstantiateDeferred(nullptr)) {
        std::string edit_error;
        const bool ok = target_parent->CanEditChildren(probe, &edit_error);
        Object::Delete(probe);
        if (!ok) {
            return fail(edit_error.empty() ? "Cannot import robot model under selected target." : edit_error);
        }
    }

    const bool needs_tx = apply_world_transform;
    if (needs_tx && !engine_context_->BeginSceneTransaction("Import Robot Model")) {
        return fail("Failed to begin robot model import transaction.");
    }

    auto cmd_result = std::make_shared<SceneCommandNodeResult>();
    if (!engine_context_->ExecuteSceneCommand(std::make_unique<AddPackedSceneChildCommand>(
                target_parent->GetInstanceId(),
                packed,
                /*force_readable_name=*/true,
                /*mark_scene_instance=*/false,
                cmd_result))) {
        if (needs_tx) engine_context_->CancelSceneTransaction();
        return fail("Failed to attach imported robot model.");
    }

    auto* added = Object::PointerCastTo<Node>(ObjectDB::GetInstance(cmd_result->node_id));
    if (apply_world_transform && added != nullptr && Object::PointerCastTo<Node3D>(added) != nullptr) {
        if (!engine_context_->ExecuteSceneCommand(std::make_unique<SetNode3DTransformCommand>(
                    added->GetInstanceId(), world_transform, /*global=*/true))) {
            engine_context_->CancelSceneTransaction();
            return fail("Failed to place imported robot model at drop transform.");
        }
    }
    if (needs_tx && !engine_context_->CommitSceneTransaction()) {
        engine_context_->CancelSceneTransaction();
        return fail("Failed to commit robot model import transaction.");
    }

    SetSelected(added);
    SetAuthoringStatusNotice(false, "Imported '" + std::filesystem::path(norm_path).filename().string() +
                                    "' in-memory (undoable; no source directory files written)");
    return true;
}

bool Editor::SetRobotMode(Robot3D* robot, RobotMode mode) {
    if (IsPlayActiveOrResetPending()) {
        LOG_WARN("Cannot change Robot3D mode while Scene Play is active.");
        return false;
    }
    Node3D* edited_root = GetEditedSceneRoot();
    if (robot == nullptr || edited_root == nullptr || engine_context_ == nullptr ||
        robot->IsDeletedInUndo() ||
        (robot != edited_root && !edited_root->IsAncestorOf(robot))) {
        return false;
    }
    if (robot->GetMode() == mode) {
        return true;
    }
    const std::string command_name = mode == RobotMode::Motion
            ? "Set Robot Mode (Motion)"
            : "Set Robot Mode (Assembly)";
    return engine_context_->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
            robot->GetInstanceId(),
            "mode",
            Variant(mode),
            /*allow_merge=*/false,
            command_name));
}

bool Editor::ReplaceSceneInstance(Node* instance_root,
                                  const std::string& new_scene_path,
                                  ReplaceSceneInstanceReport* out_report,
                                  std::string* out_error) {
    auto fail = [&](const std::string& msg) {
        if (out_error != nullptr) {
            *out_error = msg;
        }
        SetAuthoringStatusNotice(true, msg);
        LOG_ERROR("Cannot replace scene instance with '{}': {}", new_scene_path, msg);
        return false;
    };

    if (IsPlayActiveOrResetPending()) {
        return fail("Cannot replace scene instance while Scene Play is active.");
    }
    Node3D* root = GetEditedSceneRoot();
    if (root == nullptr || engine_context_ == nullptr || instance_root == nullptr) {
        return fail("No active scene instance selected.");
    }

    const std::string owner_scene_path =
            !engine_context_->GetSceneSourcePath().empty()
                    ? engine_context_->GetSceneSourcePath()
                    : current_scene_path_;

    const ReplaceSceneInstancePreview preview = SceneAuthoring::InspectReplaceSceneInstance(
            instance_root, new_scene_path, root, owner_scene_path, IsSceneTreeReadOnly());
    if (!preview.valid) {
        return fail(preview.reason.empty() ? "Replacement validation failed." : preview.reason);
    }

    Ref<Resource> resource = ResourceLoader::Load(
            preview.new_scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse);
    Ref<PackedScene> packed_scene = dynamic_pointer_cast<PackedScene>(resource);
    if (!packed_scene.IsValid()) {
        return fail("ResourceLoader did not return a PackedScene.");
    }
    if (packed_scene->GetPath().empty()) {
        packed_scene->SetPath(preview.new_scene_path, false);
    }

    Node* parent = instance_root->GetParent();
    const bool needs_transaction = preview.update_mount_child_link && parent != nullptr;
    if (needs_transaction && !engine_context_->BeginSceneTransaction("Replace Scene Instance")) {
        return fail("Failed to begin scene replacement transaction.");
    }

    auto cmd_report = std::make_shared<ReplaceSceneInstanceReport>();
    auto cmd = std::make_unique<ReplaceSceneInstanceCommand>(
            instance_root->GetInstanceId(),
            packed_scene,
            /*preserve_root_transform=*/true,
            /*preserve_compatible_overrides=*/true,
            cmd_report);
    if (!engine_context_->ExecuteSceneCommand(std::move(cmd))) {
        if (needs_transaction) {
            engine_context_->CancelSceneTransaction();
        }
        return fail("Failed to execute ReplaceSceneInstanceCommand.");
    }

    if (preview.update_mount_child_link && parent != nullptr && !preview.resolved_mount_child_link.empty()) {
        if (!engine_context_->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
                    parent->GetInstanceId(),
                    "child_link",
                    Variant(preview.resolved_mount_child_link),
                    /*allow_merge=*/false,
                    "Update Mount Joint Child Link"))) {
            engine_context_->CancelSceneTransaction();
            return fail("Failed to update mount Joint3D child_link.");
        }
    }

    if (needs_transaction && !engine_context_->CommitSceneTransaction()) {
        engine_context_->CancelSceneTransaction();
        return fail("Failed to commit scene replacement transaction.");
    }

    auto* replacement = Object::PointerCastTo<Node>(ObjectDB::GetInstance(cmd_report->new_node_id));
    SetSelected(replacement);
    if (out_report != nullptr) {
        *out_report = *cmd_report;
    }

    std::string notice = "Replaced scene instance with '" + preview.replacement_asset.file_name + "'";
    std::vector<std::string> details;
    if (cmd_report->preserved_override_count > 0 || !cmd_report->dropped_incompatible_overrides.empty()) {
        details.push_back(fmt::format("{} override(s) preserved, {} incompatible dropped",
                                      cmd_report->preserved_override_count,
                                      cmd_report->dropped_incompatible_overrides.size()));
    }
    if (cmd_report->detached_local_child_count > 0) {
        details.push_back(fmt::format("{} local child(ren) detached",
                                      cmd_report->detached_local_child_count));
    }
    if (!details.empty()) {
        notice += " (";
        for (std::size_t i = 0; i < details.size(); ++i) {
            if (i > 0) {
                notice += "; ";
            }
            notice += details[i];
        }
        notice += ")";
    }
    SetAuthoringStatusNotice(false, std::move(notice));
    return true;
}

void Editor::SetSaveBranchTestHooksForTesting(SaveBranchTestHooksForTesting hooks) {
    g_save_branch_test_hooks = std::move(hooks);
}

bool Editor::SaveBranchAsScene(Node* branch_root,
                               const std::string& target_scene_path,
                               const SaveBranchAsSceneOptions& options,
                               SaveBranchAsSceneReport* out_report,
                               std::string* out_error) {
    SaveBranchAsSceneReport local_report;
    auto fail = [&](const std::string& msg) {
        if (out_report != nullptr) {
            *out_report = local_report;
        }
        if (out_error != nullptr) {
            *out_error = msg;
        }
        SetAuthoringStatusNotice(true, msg);
        LOG_ERROR("SaveBranchAsScene('{}') failed: {}", target_scene_path, msg);
        return false;
    };

    if (IsPlayActiveOrResetPending()) {
        return fail("Cannot save branch as scene while Scene Play is active.");
    }
    Node3D* root = GetEditedSceneRoot();
    if (root == nullptr || engine_context_ == nullptr || branch_root == nullptr) {
        return fail("No active branch selected.");
    }

    const std::string owner_scene_path =
            !engine_context_->GetSceneSourcePath().empty()
                    ? engine_context_->GetSceneSourcePath()
                    : current_scene_path_;

    // Stage 1: Full preflight inspection & in-memory packing + instantiation probe (zero disk/tree mutation).
    const SaveBranchAsScenePreview preview = SceneAuthoring::InspectSaveBranchAsScene(
            branch_root, target_scene_path, root, owner_scene_path, IsSceneTreeReadOnly(), options);
    if (!preview.valid) {
        return fail(preview.reason.empty() ? "Branch extraction preflight failed." : preview.reason);
    }

    if (options.save_parent_scene && current_scene_path_.empty()) {
        return fail("Cannot save parent scene during branch extraction: current scene has no path.");
    }

    Ref<PackedScene> branch_packed;
    std::string pack_error;
    if (!SceneAuthoring::PackBranchForSave(
                branch_root, options.normalize_root_transform, &branch_packed, &pack_error)) {
        return fail(pack_error.empty() ? "Failed to pack selected branch." : pack_error);
    }

    // Verify in-memory instantiation & parent attachability before writing anything to disk.
    Node* parent = branch_root->GetParent();
    {
        Node* probe = branch_packed->InstantiateDeferred(nullptr);
        if (probe == nullptr) {
            return fail("Packed branch failed in-memory instantiation precheck.");
        }
        if (options.replace_with_instance && parent != nullptr) {
            std::string attach_error;
            if (!parent->CanEditChildren(probe, &attach_error)) {
                Object::Delete(probe);
                return fail(attach_error.empty()
                                    ? ("Parent '" + parent->GetName() + "' cannot attach extracted scene instance.")
                                    : attach_error);
            }
        }
        Object::Delete(probe);
    }

    // Snapshot pre-extraction resolved identities keyed by relative NodePath from branch_root.
    std::vector<std::pair<NodePath, ResolvedStableIdentity>> before_identities;
    {
        auto collect_ids = [&](const Node* node, auto&& self_ref) -> void {
            if (node == nullptr) {
                return;
            }
            const NodePath rel = (node == branch_root) ? NodePath(".") : branch_root->GetPathTo(node);
            before_identities.emplace_back(rel, ResolveNodeStableIdentity(node, root));
            for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
                self_ref(node->GetChild(static_cast<int>(i)), self_ref);
            }
        };
        collect_ids(branch_root, collect_ids);
    }

    // Stage 2: Snapshot existing target (and parent if saving parent), save target .jscn, verify round-trip reload.
    ManagedDiskFileSnapshot target_snap;
    {
        std::string resolve_err;
        if (!ResolveSymlinkChainForRollback(std::filesystem::path(preview.global_target_path),
                                            &target_snap.path,
                                            &resolve_err)) {
            return fail("Failed to inspect target scene '" + preview.normalized_target_path + "': " + resolve_err);
        }
        bool not_found = false;
        bool not_regular = false;
        std::string read_err;
        if (ReadRegularFileBytesNoFollow(target_snap.path,
                                         &target_snap.original_bytes,
                                         &not_found,
                                         &not_regular,
                                         &target_snap.original_perms,
                                         &read_err)) {
            target_snap.existed_before = true;
        } else if (!not_found) {
            return fail("Failed to back up existing target scene '" + preview.normalized_target_path +
                        "' before overwrite: " + read_err);
        }
    }

    ManagedDiskFileSnapshot parent_snap;
    if (options.save_parent_scene) {
        const std::string parent_abs = ResolveAbsoluteResourcePath(current_scene_path_);
        if (!parent_abs.empty()) {
            std::string resolve_err;
            if (!ResolveSymlinkChainForRollback(std::filesystem::path(parent_abs),
                                                &parent_snap.path,
                                                &resolve_err)) {
                return fail("Failed to inspect parent scene '" + current_scene_path_ +
                            "' before multi-file save: " + resolve_err);
            }
            bool not_found = false;
            bool not_regular = false;
            std::string read_err;
            if (ReadRegularFileBytesNoFollow(parent_snap.path,
                                             &parent_snap.original_bytes,
                                             &not_found,
                                             &not_regular,
                                             &parent_snap.original_perms,
                                             &read_err)) {
                parent_snap.existed_before = true;
            } else if (!not_found) {
                return fail("Failed to back up parent scene '" + current_scene_path_ +
                            "' before multi-file save: " + read_err);
            }
        }
    }

    local_report.saved_scene_path = preview.normalized_target_path;
    local_report.old_node_id = branch_root->GetInstanceId();
    local_report.new_node_id = branch_root->GetInstanceId();

    auto rollback_disk_and_fail = [&](const std::string& base_reason, bool include_parent) {
        local_report.rollback_attempted = true;
        local_report.rollback_succeeded = true;
        local_report.rollback_errors.clear();
        local_report.recovery_backup_paths.clear();

        const FileRollbackResult target_rb = RollbackManagedDiskFile(target_snap, g_save_branch_test_hooks);
        if (!target_rb.ok) {
            local_report.rollback_succeeded = false;
            local_report.rollback_errors.push_back(target_rb.error);
            if (!target_rb.recovery_backup_path.empty()) {
                local_report.recovery_backup_paths.push_back(target_rb.recovery_backup_path);
            }
        } else if (target_snap.existed_before) {
            // Re-sync cache with restored original file if it was cached.
            ResourceLoader::Load(
                    preview.normalized_target_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace);
        }

        if (include_parent && !parent_snap.path.empty()) {
            const FileRollbackResult parent_rb = RollbackManagedDiskFile(parent_snap, g_save_branch_test_hooks);
            if (!parent_rb.ok) {
                local_report.rollback_succeeded = false;
                local_report.rollback_errors.push_back(parent_rb.error);
                if (!parent_rb.recovery_backup_path.empty()) {
                    local_report.recovery_backup_paths.push_back(parent_rb.recovery_backup_path);
                }
            }
        }

        SceneAuthoring::InvalidateAssetCache();
        if (resource_panel_ != nullptr) {
            resource_panel_->Refresh();
        }

        std::string full_msg = base_reason;
        if (local_report.rollback_succeeded) {
            full_msg += "; rolled back extracted scene and live edits.";
        } else {
            full_msg += "; ROLLBACK FAILED:";
            for (const std::string& rb_err : local_report.rollback_errors) {
                full_msg += " " + rb_err;
            }
        }
        return fail(full_msg);
    };

    USING_ENUM_BITWISE_OPERATORS;
    {
        std::string target_publish_err;
        if (!StageVerifyAndPublishSceneToDisk(
                    branch_packed,
                    preview.normalized_target_path,
                    ResourceSaverFlags::ReplaceSubResourcePaths | ResourceSaverFlags::ChangePath,
                    &target_snap,
                    g_save_branch_test_hooks.before_target_publish,
                    &target_publish_err)) {
            if (target_snap.written_by_transaction) {
                return rollback_disk_and_fail(target_publish_err, false);
            }
            return fail(target_publish_err);
        }
    }

    if (g_save_branch_test_hooks.after_target_saved) {
        g_save_branch_test_hooks.after_target_saved(target_snap.path.string());
    }

    auto save_parent_transactional = [&](std::string* out_parent_err) -> bool {
        SaveCurrentSceneViewState(true);
        if (edited_scene_ == nullptr) {
            if (out_parent_err != nullptr) {
                *out_parent_err = "Failed to save parent scene '" + current_scene_path_ + "': edited scene is null.";
            }
            return false;
        }
        Ref<PackedScene> parent_packed = edited_scene_->Pack(PackedScene::PackMode::Authoring);
        if (!parent_packed.IsValid()) {
            if (out_parent_err != nullptr) {
                *out_parent_err = "Failed to pack parent scene '" + current_scene_path_ + "'.";
            }
            return false;
        }
        std::string stage_err;
        if (!StageVerifyAndPublishSceneToDisk(
                    parent_packed,
                    current_scene_path_,
                    ResourceSaverFlags::ReplaceSubResourcePaths | ResourceSaverFlags::ChangePath,
                    &parent_snap,
                    g_save_branch_test_hooks.before_parent_publish,
                    &stage_err)) {
            if (out_parent_err != nullptr) {
                *out_parent_err = "Failed to save parent scene '" + current_scene_path_ + "': " + stage_err;
            }
            return false;
        }
        if (g_save_branch_test_hooks.after_parent_saved) {
            g_save_branch_test_hooks.after_parent_saved(parent_snap.path.string());
        }
        if (g_save_branch_test_hooks.inject_post_parent_save_failure) {
            const std::string injected = g_save_branch_test_hooks.inject_post_parent_save_failure();
            if (!injected.empty()) {
                if (out_parent_err != nullptr) {
                    *out_parent_err = "Failed after saving parent scene '" + current_scene_path_ + "': " + injected;
                }
                return false;
            }
        }
        return true;
    };

    // Stage 3: Optionally replace live branch with a linked instance via atomic SceneCommand.
    if (options.replace_with_instance) {
        Ref<Resource> loaded_res = ResourceLoader::Load(
                preview.normalized_target_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace);
        Ref<PackedScene> loaded_packed = dynamic_pointer_cast<PackedScene>(loaded_res);
        if (!loaded_packed.IsValid()) {
            return rollback_disk_and_fail(
                    "Failed to load cached extracted PackedScene '" + preview.normalized_target_path + "'", false);
        }
        if (loaded_packed->GetPath().empty()) {
            loaded_packed->SetPath(preview.normalized_target_path, false);
        }

        // Build explicit stable_id continuity overrides for authored descendants so their
        // resolved stable_key / stable_id remains bit-for-bit invariant after extraction.
        std::vector<ReplaceBranchWithSceneInstanceCommand::InitialOverride> initial_overrides;
        if (options.preserve_existing_identities) {
            for (const auto& [rel_path, before_id] : before_identities) {
                if (static_cast<std::string>(rel_path) == ".") {
                    continue;
                }
                if (before_id.source == StableIdentitySource::Authored &&
                    !before_id.stable_key.empty() &&
                    Node::IsValidStableId(before_id.stable_key)) {
                    initial_overrides.push_back({rel_path, "stable_id", Variant(before_id.stable_key)});
                }
            }
        }

        const bool needs_transaction =
                (preview.update_mount_child_link && parent != nullptr) || options.save_parent_scene;
        if (needs_transaction && !engine_context_->BeginSceneTransaction("Save Branch as Scene")) {
            return rollback_disk_and_fail("Failed to begin branch extraction transaction", false);
        }

        auto cmd_report = std::make_shared<ReplaceSceneInstanceReport>();
        auto cmd = std::make_unique<ReplaceBranchWithSceneInstanceCommand>(
                branch_root->GetInstanceId(),
                loaded_packed,
                /*preserve_root_transform=*/options.normalize_root_transform,
                initial_overrides,
                cmd_report);
        if (!engine_context_->ExecuteSceneCommand(std::move(cmd))) {
            if (needs_transaction) {
                engine_context_->CancelSceneTransaction();
            }
            return rollback_disk_and_fail("Failed to replace branch with linked scene instance", false);
        }

        if (preview.update_mount_child_link && parent != nullptr && !preview.resolved_mount_child_link.empty()) {
            if (!engine_context_->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
                        parent->GetInstanceId(),
                        "child_link",
                        Variant(preview.resolved_mount_child_link),
                        /*allow_merge=*/false,
                        "Update Mount Joint Child Link"))) {
                engine_context_->CancelSceneTransaction();
                return rollback_disk_and_fail(
                        "Failed to update mount Joint3D child_link during branch extraction", false);
            }
            local_report.updated_mount_child_link = true;
            local_report.resolved_mount_child_link = preview.resolved_mount_child_link;
        }

        // If multi-file atomic save is requested, execute Stage 4 BEFORE committing the transaction
        // so any failure rolls back live scene without leaving a dangling Redo entry!
        if (options.save_parent_scene) {
            std::string parent_err;
            if (!save_parent_transactional(&parent_err)) {
                engine_context_->CancelSceneTransaction();
                if (auto* restored = Object::PointerCastTo<Node>(ObjectDB::GetInstance(local_report.old_node_id))) {
                    SetSelected(restored);
                }
                return rollback_disk_and_fail(parent_err, parent_snap.written_by_transaction);
            }
            local_report.saved_parent_scene = true;
        }

        if (needs_transaction && !engine_context_->CommitSceneTransaction()) {
            engine_context_->CancelSceneTransaction();
            return rollback_disk_and_fail(
                    "Failed to commit branch extraction transaction", parent_snap.written_by_transaction);
        }
        if (local_report.saved_parent_scene) {
            ClearSceneDirty();
        }

        local_report.replaced_with_instance = true;
        local_report.new_node_id = cmd_report->new_node_id;
        local_report.preserved_identity_override_count = initial_overrides.size();

        auto* replacement = Object::PointerCastTo<Node>(ObjectDB::GetInstance(cmd_report->new_node_id));
        if (replacement != nullptr) {
            for (const auto& [rel_path, before_id] : before_identities) {
                const Node* after_node = (static_cast<std::string>(rel_path) == ".")
                        ? replacement
                        : replacement->GetNodeOrNull(rel_path);
                if (after_node == nullptr) {
                    continue;
                }
                const ResolvedStableIdentity after_id = ResolveNodeStableIdentity(after_node, root);
                if (after_id.stable_id == before_id.stable_id &&
                    after_id.stable_key == before_id.stable_key &&
                    after_id.source == before_id.source) {
                    ++local_report.unchanged_identity_count;
                } else {
                    local_report.identity_changes.push_back({
                            static_cast<std::string>(rel_path),
                            before_id.stable_key,
                            after_id.stable_key,
                            before_id.stable_id,
                            after_id.stable_id,
                            before_id.source,
                            after_id.source});
                }
            }
            SetSelected(replacement);
        }
    } else {
        local_report.unchanged_identity_count = before_identities.size();
    }

    // Stage 4 (when replace_with_instance is false): save parent scene with disk rollback on failure.
    if (options.save_parent_scene && !local_report.saved_parent_scene) {
        std::string parent_err;
        if (!save_parent_transactional(&parent_err)) {
            return rollback_disk_and_fail(parent_err, parent_snap.written_by_transaction);
        }
        ClearSceneDirty();
        local_report.saved_parent_scene = true;
    }

    SceneAuthoring::InvalidateAssetCache();
    if (resource_panel_ != nullptr) {
        resource_panel_->Refresh();
    }
    RecordLoadedDependencyDiskState();
    if (scene_bundle_panel_ != nullptr) {
        scene_bundle_panel_->NotifySceneSavedOrChanged();
    }
    if (asset_browser_panel_ != nullptr) {
        asset_browser_panel_->NotifyAssetModified(preview.normalized_target_path);
        if (!current_scene_path_.empty()) {
            asset_browser_panel_->NotifyAssetModified(current_scene_path_);
        }
    }

    if (out_report != nullptr) {
        *out_report = std::move(local_report);
    }

    std::string notice = options.replace_with_instance
            ? ("Saved branch to '" + preview.normalized_target_path + "' and replaced with linked instance")
            : ("Saved branch copy to '" + preview.normalized_target_path + "'");
    SetAuthoringStatusNotice(false, std::move(notice));
    return true;
}

bool Editor::AssignMissingStableIds(Node* scope_root,
                                    std::size_t* out_assigned_count,
                                    std::string* out_error,
                                    bool include_attached_collision_shapes) {
    if (out_assigned_count != nullptr) {
        *out_assigned_count = 0;
    }
    auto fail = [&](const std::string& msg) {
        if (out_error != nullptr) {
            *out_error = msg;
        }
        SetAuthoringStatusNotice(true, msg);
        return false;
    };

    if (IsPlayActiveOrResetPending()) {
        return fail("Cannot assign stable IDs while Scene Play is active.");
    }
    Node3D* edited_root = GetEditedSceneRoot();
    if (edited_root == nullptr || engine_context_ == nullptr) {
        return fail("No active edited scene.");
    }
    Node* effective_scope = scope_root != nullptr ? scope_root : edited_root;
    if (effective_scope != edited_root && !edited_root->IsAncestorOf(effective_scope)) {
        return fail("Selected scope node does not belong to the active edited scene.");
    }

    const AssignStableIdsPlan plan = SceneAuthoring::PlanAssignMissingStableIds(
            effective_scope,
            edited_root,
            /*include_inherited_descendants=*/false,
            include_attached_collision_shapes);
    if (plan.assignments.empty()) {
        std::string msg = "No missing stable IDs to assign";
        if (plan.skipped_inherited_descendants > 0) {
            msg += fmt::format(" ({} inherited descendant(s) inherit from source scene)",
                               plan.skipped_inherited_descendants);
        }
        SetAuthoringStatusNotice(false, std::move(msg));
        return true;
    }

    std::vector<std::unique_ptr<SceneCommand>> commands;
    commands.reserve(plan.assignments.size());
    for (const AssignStableIdEntry& entry : plan.assignments) {
        commands.push_back(std::make_unique<SetNodePropertyCommand>(
                entry.node_id,
                "stable_id",
                Variant(entry.assigned_stable_id),
                /*allow_merge=*/false,
                fmt::format("Assign stable_id '{}'", entry.assigned_stable_id)));
    }

    std::unique_ptr<SceneCommand> cmd =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Assign Missing Stable IDs ({} nodes)", commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);
    if (!engine_context_->ExecuteSceneCommand(std::move(cmd))) {
        return fail("Failed to execute Assign Missing Stable IDs command.");
    }

    if (out_assigned_count != nullptr) {
        *out_assigned_count = plan.assignments.size();
    }
    SetAuthoringStatusNotice(
            false,
            fmt::format("Assigned {} missing stable ID(s) (Ctrl+Z to undo).", plan.assignments.size()));
    return true;
}

void Editor::RequestShowSceneReferences(const std::string& scene_path) {
    if (scene_path.empty()) {
        return;
    }
    scene_references_target_path_ = scene_path;
    scene_references_report_ = SceneAuthoring::FindSceneReferences(scene_path);
    open_scene_references_dialog_ = true;
}

void Editor::DrawSceneReferencesDialog() {
    if (open_scene_references_dialog_) {
        ImGui::OpenPopup("Scene References");
        open_scene_references_dialog_ = false;
    }

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({820.0f, 520.0f}, ImGuiCond_Appearing);

    scene_references_dialog_open_ = false;
    if (!ImGui::BeginPopupModal("Scene References",
                                nullptr,
                                ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }
    scene_references_dialog_open_ = true;

    const SceneReferencesReport& report = scene_references_report_;
    ImGui::Text("Target Scene: %s", report.target_scene_path.c_str());
    ImGui::SameLine();
    if (report.target_exists) {
        ImGui::TextColored({0.35f, 0.90f, 0.56f, 1.0f}, "[Exists]");
    } else {
        ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f}, "[Missing on disk]");
    }
    ImGui::SameLine();
    if (ImGui::SmallButton(ICON_MDI_REFRESH " Refresh")) {
        scene_references_report_ = SceneAuthoring::FindSceneReferences(scene_references_target_path_);
    }
    ImGui::TextDisabled("Scanned %zu scene(s)  |  Used By: %zu direct, %zu transitive  |  Depends On: %zu direct, %zu transitive  |  Issues: %zu",
                        report.scanned_scene_count,
                        report.reverse_direct.size(),
                        report.reverse_transitive.size(),
                        report.forward_direct.size(),
                        report.forward_transitive.size(),
                        report.issues.size());
    ImGui::Separator();

    std::string pending_open_scene;
    auto format_chain = [](const std::vector<std::string>& chain) -> std::string {
        std::string s;
        for (std::size_t i = 0; i < chain.size(); ++i) {
            if (i > 0) {
                s += " -> ";
            }
            s += chain[i];
        }
        return s;
    };
    auto format_node_path_tail = [](const std::string& full_path) -> std::string {
        constexpr std::size_t kMaxInlineLen = 48;
        if (full_path.size() <= kMaxInlineLen) {
            return full_path;
        }
        std::vector<std::string_view> segments;
        const std::string_view sv(full_path);
        std::size_t pos = 0;
        while (pos < sv.size()) {
            const std::size_t slash = sv.find('/', pos);
            const std::string_view part =
                    (slash == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, slash - pos);
            if (!part.empty()) {
                segments.push_back(part);
            }
            if (slash == std::string_view::npos) {
                break;
            }
            pos = slash + 1;
        }
        if (segments.size() <= 3) {
            return full_path;
        }
        const std::string prefix = (!full_path.empty() && full_path[0] == '/')
                ? ("/" + std::string(segments.front()))
                : std::string(segments.front());
        return prefix + "/.../" + std::string(segments[segments.size() - 2]) + "/" +
               std::string(segments.back());
    };
    auto show_full_path_tooltip = [](const SceneReferenceOccurrence& occ) {
        if (!ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
            return;
        }
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 38.0f);
        if (!occ.node_path.empty()) {
            ImGui::Text("Node Path: %s", occ.node_path.c_str());
        }
        if (!occ.node_stable_id.empty()) {
            ImGui::Text("Stable ID: %s", occ.node_stable_id.c_str());
        }
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    };

    ImGui::BeginChild(
            "SceneReferencesScroll", {0.0f, -36.0f}, true, ImGuiWindowFlags_HorizontalScrollbar);

    if (ImGui::CollapsingHeader(
                fmt::format("Used By — Reverse References ({} direct, {} transitive)###RevRefsHeader",
                            report.reverse_direct.size(),
                            report.reverse_transitive.size())
                        .c_str(),
                ImGuiTreeNodeFlags_DefaultOpen)) {
        if (report.reverse_direct.empty() && report.reverse_transitive.empty()) {
            ImGui::TextDisabled("No scenes in this project reference this scene.");
        }
        int row_idx = 0;
        for (const SceneReferenceOccurrence& occ : report.reverse_direct) {
            ImGui::PushID(row_idx++);
            if (ImGui::SmallButton(ICON_MDI_OPEN_IN_NEW "##OpenRevDirect")) {
                pending_open_scene = occ.referrer_scene_path;
            }
            ImGui::SameLine();
            ImGui::TextColored({0.38f, 0.78f, 1.0f, 1.0f}, "[Direct]");
            ImGui::SameLine();
            const std::string short_path = format_node_path_tail(occ.node_path);
            if (!occ.node_stable_id.empty()) {
                ImGui::Text("%s  (%s)  [%s]",
                            occ.referrer_scene_path.c_str(),
                            short_path.c_str(),
                            occ.node_stable_id.c_str());
            } else {
                ImGui::Text("%s  (%s)", occ.referrer_scene_path.c_str(), short_path.c_str());
            }
            show_full_path_tooltip(occ);
            ImGui::PopID();
        }
        for (const SceneReferenceOccurrence& occ : report.reverse_transitive) {
            ImGui::PushID(row_idx++);
            if (ImGui::SmallButton(ICON_MDI_OPEN_IN_NEW "##OpenRevTrans")) {
                pending_open_scene = occ.referrer_scene_path;
            }
            ImGui::SameLine();
            ImGui::TextDisabled("[Transitive]");
            ImGui::SameLine();
            ImGui::Text("%s  [%s]", occ.referrer_scene_path.c_str(), format_chain(occ.dependency_chain).c_str());
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader(
                fmt::format("Depends On — Forward Dependencies ({} direct, {} transitive)###FwdRefsHeader",
                            report.forward_direct.size(),
                            report.forward_transitive.size())
                        .c_str(),
                ImGuiTreeNodeFlags_DefaultOpen)) {
        if (report.forward_direct.empty() && report.forward_transitive.empty()) {
            ImGui::TextDisabled("This scene has no subscene dependencies.");
        }
        int row_idx = 10000;
        for (const SceneReferenceOccurrence& occ : report.forward_direct) {
            ImGui::PushID(row_idx++);
            if (occ.target_missing) {
                ImGui::BeginDisabled();
            }
            if (ImGui::SmallButton(ICON_MDI_OPEN_IN_NEW "##OpenFwdDirect") && !occ.target_missing) {
                pending_open_scene = occ.target_scene_path;
            }
            if (occ.target_missing) {
                ImGui::EndDisabled();
            }
            ImGui::SameLine();
            if (occ.target_missing) {
                ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f}, "[Missing]");
            } else {
                ImGui::TextColored({0.35f, 0.90f, 0.56f, 1.0f}, "[Direct]");
            }
            ImGui::SameLine();
            const std::string short_path = format_node_path_tail(occ.node_path);
            if (!occ.node_stable_id.empty()) {
                ImGui::Text("%s  (%s)  [%s]",
                            occ.target_scene_path.c_str(),
                            short_path.c_str(),
                            occ.node_stable_id.c_str());
            } else {
                ImGui::Text("%s  (%s)", occ.target_scene_path.c_str(), short_path.c_str());
            }
            show_full_path_tooltip(occ);
            ImGui::PopID();
        }
        for (const SceneReferenceOccurrence& occ : report.forward_transitive) {
            ImGui::PushID(row_idx++);
            if (occ.target_missing) {
                ImGui::BeginDisabled();
            }
            if (ImGui::SmallButton(ICON_MDI_OPEN_IN_NEW "##OpenFwdTrans") && !occ.target_missing) {
                pending_open_scene = occ.target_scene_path;
            }
            if (occ.target_missing) {
                ImGui::EndDisabled();
            }
            ImGui::SameLine();
            if (occ.target_missing) {
                ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f}, "[Missing]");
            } else {
                ImGui::TextDisabled("[Transitive]");
            }
            ImGui::SameLine();
            ImGui::Text("%s  [%s]", occ.target_scene_path.c_str(), format_chain(occ.dependency_chain).c_str());
            ImGui::PopID();
        }
    }

    if (!report.issues.empty()) {
        if (ImGui::CollapsingHeader(
                    fmt::format("Diagnostics ({})###RefIssuesHeader", report.issues.size()).c_str(),
                    ImGuiTreeNodeFlags_DefaultOpen)) {
            for (const SceneReferenceIssue& issue : report.issues) {
                ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f},
                                   "%s %s",
                                   ICON_MDI_ALERT_CIRCLE,
                                   issue.message.c_str());
            }
        }
    }

    ImGui::EndChild();

    if (ImGui::Button("Close", {110.0f, 0.0f}) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        scene_references_dialog_open_ = false;
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();

    if (!pending_open_scene.empty()) {
        RequestOpenSceneFromPath(pending_open_scene);
    }
}

bool Editor::RequestReplaceSceneInstance(Node* instance_root,
                                         const std::string& new_scene_path,
                                         bool* out_awaiting_confirmation,
                                         std::string* out_error) {
    if (out_awaiting_confirmation != nullptr) {
        *out_awaiting_confirmation = false;
    }
    auto fail = [&](const std::string& msg) {
        if (out_error != nullptr) {
            *out_error = msg;
        }
        SetAuthoringStatusNotice(true, msg);
        return false;
    };

    if (IsPlayActiveOrResetPending()) {
        return fail("Cannot replace scene instance while Scene Play is active.");
    }
    Node3D* root = GetEditedSceneRoot();
    if (root == nullptr || engine_context_ == nullptr || instance_root == nullptr) {
        return fail("No active scene instance selected.");
    }

    const std::string owner_scene_path =
            !engine_context_->GetSceneSourcePath().empty()
                    ? engine_context_->GetSceneSourcePath()
                    : current_scene_path_;

    const ReplaceSceneInstancePreview preview = SceneAuthoring::InspectReplaceSceneInstance(
            instance_root, new_scene_path, root, owner_scene_path, IsSceneTreeReadOnly());
    if (!preview.valid) {
        return fail(preview.reason.empty() ? "Replacement validation failed." : preview.reason);
    }
    if (preview.old_scene_path == preview.new_scene_path) {
        return false;
    }

    if (!preview.HasPotentialDataLoss()) {
        CancelPendingLossyReplace();
        return ReplaceSceneInstance(instance_root, new_scene_path, nullptr, out_error);
    }

    pending_lossy_replace_node_id_ = instance_root->GetInstanceId();
    pending_lossy_replace_path_ = preview.new_scene_path;
    pending_lossy_replace_preview_ = preview;
    request_lossy_replace_confirm_dialog_ = true;
    if (out_awaiting_confirmation != nullptr) {
        *out_awaiting_confirmation = true;
    }
    return true;
}

bool Editor::ConfirmPendingLossyReplace(ReplaceSceneInstanceReport* out_report,
                                        std::string* out_error) {
    if (!HasPendingLossyReplaceConfirmation()) {
        if (out_error != nullptr) {
            *out_error = "No pending scene instance replacement confirmation.";
        }
        return false;
    }
    const ObjectID target_id = pending_lossy_replace_node_id_;
    const std::string new_path = pending_lossy_replace_path_;
    CancelPendingLossyReplace();

    Node* edited_root = GetEditedSceneRoot();
    auto* target = Object::PointerCastTo<Node>(ObjectDB::GetInstance(target_id));
    if (target == nullptr || target->IsDeletedInUndo() || edited_root == nullptr ||
        (target != edited_root && !edited_root->IsAncestorOf(target))) {
        const std::string msg = "Pending replacement target is no longer valid.";
        if (out_error != nullptr) {
            *out_error = msg;
        }
        SetAuthoringStatusNotice(true, msg);
        return false;
    }
    return ReplaceSceneInstance(target, new_path, out_report, out_error);
}

void Editor::CancelPendingLossyReplace() {
    request_lossy_replace_confirm_dialog_ = false;
    pending_lossy_replace_node_id_ = ObjectID{};
    pending_lossy_replace_path_.clear();
    pending_lossy_replace_preview_ = {};
}

bool Editor::AddGroundToEditedScene() {
    if (IsPlayActiveOrResetPending()) {
        LOG_WARN("Cannot add ground while Scene Play is active.");
        return false;
    }

    Node3D* root = GetEditedSceneRoot();
    if (root == nullptr) {
        LOG_ERROR("Cannot add ground: edited scene root is null.");
        return false;
    }

    constexpr RealType kGroundSize = 8.0;
    constexpr RealType kGroundThickness = 0.05;
    const Vector3 ground_size{kGroundSize, kGroundSize, kGroundThickness};
    const Vector3 ground_position{0.0, 0.0, -kGroundThickness * 0.5};

    auto* visual = Object::New<MeshInstance3D>();
    visual->SetName("ground_visual");
    auto ground_mesh = MakeRef<BoxMesh>();
    ground_mesh->SetSize(ground_size);
    visual->SetMesh(ground_mesh);
    visual->SetSurfaceColor({0.28f, 0.30f, 0.32f, 1.0f});
    visual->SetPosition(ground_position);

    auto* collision = Object::New<CollisionShape3D>();
    collision->SetName("ground_collision");
    auto ground_shape = MakeRef<BoxShape3D>();
    ground_shape->SetSize(ground_size);
    collision->SetShape(ground_shape);
    collision->SetPosition(ground_position);

    if (engine_context_ != nullptr) {
        if (!engine_context_->BeginSceneTransaction("Add Ground")) {
            Object::Delete(visual);
            Object::Delete(collision);
            return false;
        }
        if (!engine_context_->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
                root->GetInstanceId(),
                visual->GetInstanceId(),
                true))) {
            engine_context_->CancelSceneTransaction();
            Object::Delete(visual);
            Object::Delete(collision);
            return false;
        }
        if (!engine_context_->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
                root->GetInstanceId(),
                collision->GetInstanceId(),
                true))) {
            engine_context_->CancelSceneTransaction();
            Object::Delete(collision);
            return false;
        }
        if (!engine_context_->CommitSceneTransaction()) {
            Object::Delete(collision);
            return false;
        }
    } else {
        Object::Delete(visual);
        Object::Delete(collision);
        return false;
    }

    SetSelected(visual);
    LOG_INFO("Added ground to scene root '{}'.", root->GetName());
    return true;
}

bool Editor::OpenProjectMainScene() {
    ProjectSettings* settings = ProjectSettings::GetInstance();
    if (settings == nullptr || settings->GetMainScenePath().empty()) {
        return false;
    }

    const std::string main_scene_path = settings->GetMainScenePath();
    if (!std::filesystem::exists(settings->GlobalizePath(main_scene_path))) {
        LOG_ERROR("Project main scene does not exist: {}", main_scene_path);
        return false;
    }

    if (!OpenSceneFromPath(main_scene_path)) {
        LOG_ERROR("Failed to open project main scene: {}", main_scene_path);
        return false;
    }

    if (resource_panel_ != nullptr) {
        resource_panel_->SelectResource(main_scene_path);
    }
    LOG_INFO("Opened project main scene: {}", main_scene_path);
    return true;
}

void Editor::RequestOpenProject(const std::string& path) {
    RequestSceneSwitch([this, path]() {
        OpenProjectFromPath(path);
    });
}

bool Editor::OpenProjectFromPath(const std::string& path) {
    if (path.empty() || !std::filesystem::is_directory(path)) {
        LOG_ERROR("Invalid project path specified: {}", path);
        return false;
    }

    if (project_hook_runner_ != nullptr) {
        project_hook_runner_->Cancel();
    }

    // Clear the old authored scene while its project settings are still active,
    // so view state cannot be written into the newly opened project.
    if (!NewEditedScene()) {
        return false;
    }

    ProjectSettings* settings = ProjectSettings::GetInstance();
    if (settings == nullptr || !settings->SetProjectPath(path)) {
        return false;
    }

    if (resource_panel_ != nullptr) {
        resource_panel_->NotifyProjectOpened();
    }
    if (asset_browser_panel_ != nullptr) {
        asset_browser_panel_->NotifyProjectChanged(path);
    }
    BeginCurrentProjectLoad();
    return true;
}

void Editor::BeginCurrentProjectLoad() {
    project_load_completion_handled_ = false;
    project_load_succeeded_ = false;
    project_load_error_.clear();
    active_project_hook_path_.clear();
    active_project_hook_global_path_.clear();
    active_project_hook_python_.clear();
    active_project_hook_working_directory_.clear();
    project_hook_start_pending_ = false;
    request_project_load_dialog_ = false;

    ProjectSettings* settings = ProjectSettings::GetInstance();
    if (settings == nullptr || settings->GetProjectPath().empty()) {
        project_load_completion_handled_ = true;
        return;
    }

    active_project_hook_path_ = settings->GetProjectLoadHook();
    if (active_project_hook_path_.empty()) {
        project_load_completion_handled_ = true;
        project_load_succeeded_ = OpenProjectMainScene();
        return;
    }

    request_project_load_dialog_ = true;
    const std::optional<std::string> hook_path = settings->ResolveProjectLoadHookPath();
    if (!hook_path || !std::filesystem::is_regular_file(*hook_path)) {
        project_load_completion_handled_ = true;
        project_load_error_ = "Project load hook is missing or outside the project: " +
                              active_project_hook_path_;
        LOG_ERROR("{}", project_load_error_);
        return;
    }

    const char* configured_python = std::getenv("GOBOT_PYTHON_EXECUTABLE");
    active_project_hook_python_ =
            configured_python != nullptr && configured_python[0] != '\0'
                    ? configured_python
                    : "python3";
    active_project_hook_global_path_ = *hook_path;
    active_project_hook_working_directory_ = settings->GetProjectPath();
    if (project_hook_runner_ == nullptr) {
        project_load_completion_handled_ = true;
        project_load_error_ = "Project hook runner is unavailable.";
        return;
    }

    StartCurrentProjectHook();
}

bool Editor::StartCurrentProjectHook() {
    if (project_hook_runner_ == nullptr || active_project_hook_global_path_.empty()) {
        project_load_completion_handled_ = true;
        project_load_error_ = "Project hook runner is unavailable.";
        return false;
    }

    ProjectSettings* settings = ProjectSettings::GetInstance();
    const std::optional<std::string> resolved_path =
            settings != nullptr ? settings->ResolveProjectLoadHookPath() : std::nullopt;
    if (!resolved_path || !std::filesystem::is_regular_file(*resolved_path)) {
        project_hook_start_pending_ = false;
        project_load_completion_handled_ = true;
        project_load_error_ = "Project load hook is missing or outside the project: " +
                              active_project_hook_path_;
        LOG_ERROR("{}", project_load_error_);
        return false;
    }
    active_project_hook_global_path_ = *resolved_path;

    if (project_hook_runner_->GetSnapshot().state == ProjectHookState::Running) {
        project_hook_runner_->Cancel();
        project_hook_start_pending_ = true;
        return false;
    }

    project_hook_start_pending_ = false;
    LOG_INFO("Running project load hook: {}", active_project_hook_path_);
    return project_hook_runner_->Start(active_project_hook_python_,
                                       active_project_hook_global_path_,
                                       active_project_hook_working_directory_);
}

void Editor::UpdateProjectLoadHook() {
    if (project_hook_runner_ == nullptr || active_project_hook_path_.empty()) {
        return;
    }

    for (ProjectHookOutputLine& line : project_hook_runner_->DrainOutput()) {
        ConsolePanel::AddMessage(MakeRef<ConsoleMessage>(
                line.text,
                line.is_stderr ? ConsoleMessage::Warn : ConsoleMessage::Info,
                "Project Hook"));
    }

    ProjectHookSnapshot snapshot = project_hook_runner_->GetSnapshot();
    if (project_hook_start_pending_ && snapshot.state != ProjectHookState::Running) {
        StartCurrentProjectHook();
        snapshot = project_hook_runner_->GetSnapshot();
    }
    if (snapshot.state != ProjectHookState::Succeeded || project_load_completion_handled_) {
        return;
    }

    project_load_completion_handled_ = true;
    RefreshResourcePanel();
    project_load_succeeded_ = OpenProjectMainScene();
    if (project_load_succeeded_) {
        LOG_INFO("Project load hook completed: {}", active_project_hook_path_);
    } else {
        project_load_error_ = "Project setup completed, but the main scene could not be opened.";
        LOG_ERROR("{}", project_load_error_);
    }
}

void Editor::RefreshResourcePanel() {
    if (resource_panel_ != nullptr) {
        resource_panel_->Refresh();
    }
    if (asset_browser_panel_ != nullptr) {
        asset_browser_panel_->RefreshIndex();
    }
}

bool Editor::OpenPythonScriptFromPath(const std::string& path) {
    if (python_panel_ == nullptr) {
        return false;
    }
    python_panel_->SetOpen(true);
    const bool opened = python_panel_->OpenScript(path);
    if (opened) {
        if (resource_panel_ != nullptr) {
            resource_panel_->SelectResource(path);
        }
        FocusPythonPanel();
    }
    return opened;
}

void Editor::UpdatePythonPanelFromSceneRootScript() {
    if (python_panel_ == nullptr) {
        return;
    }

    Node* root = GetEditedSceneRoot();
    if (root == nullptr) {
        return;
    }

    Ref<PythonScript> script = root->GetScript();
    if (!script.IsValid() || script->GetPath().empty()) {
        return;
    }

    // Preload the attached scene script into PythonPanel without force-opening it or overriding
    // the active workspace's bottom-drawer tab (e.g., Asset Browser in Default/Asset Authoring).
    python_panel_->LoadScript(script->GetPath());
}

void Editor::SaveCurrentSceneViewState(bool persist_to_project) const {
    if (current_scene_path_.empty() || node3d_editor_ == nullptr) {
        return;
    }

    ProjectSettings* settings = ProjectSettings::GetInstance();
    if (settings == nullptr || settings->GetProjectPath().empty()) {
        return;
    }

    const EditorSceneViewState state = node3d_editor_->GetSceneViewState();
    if (persist_to_project) {
        settings->SaveEditorSceneViewState(current_scene_path_, state);
    } else {
        settings->CacheEditorSceneViewState(current_scene_path_, state);
    }
}

void Editor::RestoreCurrentSceneViewState() {
    if (node3d_editor_ == nullptr) {
        return;
    }

    if (current_scene_path_.empty()) {
        if (!node3d_editor_->FrameDefaultSceneSubject(GetEditedSceneRoot())) {
            node3d_editor_->ResetCamera();
        }
        return;
    }

    ProjectSettings* settings = ProjectSettings::GetInstance();
    if (settings == nullptr) {
        if (!node3d_editor_->FrameDefaultSceneSubject(GetEditedSceneRoot())) {
            node3d_editor_->ResetCamera();
        }
        return;
    }

    std::optional<EditorSceneViewState> state = settings->GetEditorSceneViewState(current_scene_path_);
    if (state) {
        node3d_editor_->ApplySceneViewState(*state);
    } else if (!node3d_editor_->FrameDefaultSceneSubject(GetEditedSceneRoot())) {
        node3d_editor_->ResetCamera();
    }
}

void Editor::FocusSceneViewerPanel() {
    request_scene_viewer_focus_ = true;
    request_python_panel_focus_ = false;
    request_scene_bundle_panel_focus_ = false;
    request_asset_browser_panel_focus_ = false;
}

void Editor::FocusPythonPanel() {
    EnsureTransientStateAllowsPanel("###python");
    request_python_panel_focus_ = true;
    request_scene_viewer_focus_ = false;
    request_scene_bundle_panel_focus_ = false;
    request_asset_browser_panel_focus_ = false;
    EnsurePanelDockedForOpen("###python");
    if (python_panel_ != nullptr) {
        python_panel_->RequestFocus();
    }
}

void Editor::FocusSceneBundlePanel() {
    EnsureTransientStateAllowsPanel("###scene_bundle");
    request_scene_bundle_panel_focus_ = true;
    request_scene_viewer_focus_ = false;
    request_python_panel_focus_ = false;
    request_asset_browser_panel_focus_ = false;
    EnsurePanelDockedForOpen("###scene_bundle");
    if (scene_bundle_panel_ != nullptr) {
        scene_bundle_panel_->SetOpen(true);
        scene_bundle_panel_->RequestFocus();
    }
}

void Editor::FocusAssetBrowserPanel() {
    EnsureTransientStateAllowsPanel("###asset_browser");
    request_asset_browser_panel_focus_ = true;
    request_scene_viewer_focus_ = false;
    request_python_panel_focus_ = false;
    request_scene_bundle_panel_focus_ = false;
    EnsurePanelDockedForOpen("###asset_browser");
    if (asset_browser_panel_ != nullptr) {
        asset_browser_panel_->SetOpen(true);
        asset_browser_panel_->RequestFocus();
    }
}

ImGuiNode* Editor::FindEditorPanelNodeById(std::string_view canonical_id) const {
    const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(canonical_id);
    const std::string_view target_slug =
            desc != nullptr ? std::string_view(desc->slug) : ExtractEditorPanelSlug(canonical_id);
    if (target_slug.empty()) {
        return nullptr;
    }

    std::function<ImGuiWindow*(const Node*)> find_recursive = [&](const Node* node) -> ImGuiWindow* {
        if (node == nullptr) {
            return nullptr;
        }
        if (auto* window = Object::PointerCastTo<ImGuiWindow>(const_cast<Node*>(node))) {
            if (window->GetImGuiWindowId() == target_slug ||
                ExtractEditorPanelSlug(window->GetCanonicalDockName()) == target_slug) {
                return window;
            }
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            if (ImGuiWindow* found = find_recursive(node->GetChild(static_cast<int>(i)))) {
                return found;
            }
        }
        return nullptr;
    };
    return find_recursive(this);
}

bool Editor::IsEditorPanelOpen(std::string_view canonical_id) const {
    auto* window = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(canonical_id));
    return window != nullptr && window->IsOpened();
}

bool Editor::IsEditorPanelClosable(std::string_view canonical_id) const {
    auto* window = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(canonical_id));
    return window != nullptr && window->IsClosable();
}

bool Editor::SetEditorPanelOpen(std::string_view canonical_id, bool open) {
    auto* window = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(canonical_id));
    if (window == nullptr) {
        return false;
    }
    if (open) {
        EnsureTransientStateAllowsPanel(canonical_id);
        EnsurePanelDockedForOpen(canonical_id);
    }
    window->SetOpen(open);
    return true;
}

void Editor::ApplyWorkspacePresetPanelVisibility(EditorWorkspacePreset preset) {
    const auto& states = GetEditorWorkspacePresetPanelStates(preset);
    for (const auto& state : states) {
        if (auto* panel = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(state.id))) {
            panel->SetOpen(state.default_open);
        }
    }
}

void Editor::ApplyPanelOpenMap(const std::map<std::string, bool>& panel_open) {
    for (const auto& desc : GetEditorPanelRegistry()) {
        auto* panel = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(desc.id));
        if (panel == nullptr) {
            continue;
        }
        if (!desc.closable) {
            panel->SetOpen(true);
            continue;
        }
        auto it = panel_open.find(desc.slug);
        if (it != panel_open.end()) {
            panel->SetOpen(it->second);
        }
    }
}

std::map<std::string, bool> Editor::CaptureCurrentPanelOpenMap() const {
    std::map<std::string, bool> open_map;
    for (const auto& desc : GetEditorPanelRegistry()) {
        if (!desc.closable) {
            open_map[desc.slug] = true;
            continue;
        }
        if (auto* window = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(desc.id))) {
            open_map[desc.slug] = window->IsOpened();
        } else if (auto it = last_live_panel_open_.find(desc.slug); it != last_live_panel_open_.end()) {
            open_map[desc.slug] = it->second;
        } else {
            open_map[desc.slug] = false;
        }
    }
    return open_map;
}

std::string Editor::CaptureCurrentSanitizedIni() const {
    if (ImGui::GetCurrentContext() == nullptr) {
        return {};
    }
    std::size_t len = 0;
    const char* raw = ImGui::SaveIniSettingsToMemory(&len);
    if (raw == nullptr || len == 0) {
        return {};
    }
    return SanitizeEditorIniSettings(std::string_view(raw, len));
}

std::string Editor::GetActiveWorkspaceDisplayName() const {
    if (workspace_manager_ != nullptr) {
        if (const auto* rec = workspace_manager_->FindWorkspace(active_workspace_id_)) {
            return rec->display_name;
        }
    }
    return GetEditorWorkspaceLayoutSpec(active_workspace_preset_).display_name;
}

bool Editor::IsActiveWorkspaceCustom() const {
    if (workspace_manager_ != nullptr) {
        if (const auto* rec = workspace_manager_->FindWorkspace(active_workspace_id_)) {
            return !rec->is_builtin;
        }
    }
    return false;
}

bool Editor::IsActiveWorkspaceModified() const {
    if (IsActiveWorkspaceCustom()) {
        return false;
    }
    const auto factory_open = EditorWorkspaceManager::MakeFactoryPanelOpenMap(active_workspace_preset_);
    if (CaptureCurrentPanelOpenMap() != factory_open) {
        return true;
    }
    if (loaded_persisted_ini_this_workspace_) {
        return true;
    }
    if (workspace_manager_ != nullptr) {
        if (const auto* rec = workspace_manager_->FindWorkspace(active_workspace_id_);
            rec != nullptr && rec->modified_from_factory) {
            return true;
        }
    }
    if (!factory_baseline_ini_sha256_.empty() && factory_baseline_capture_countdown_ == 0 &&
        ImGui::GetCurrentContext() != nullptr) {
        const std::string cur_ini = CaptureBaseSanitizedIniForPersistence();
        if (!cur_ini.empty() && Sha256Hex(cur_ini) != factory_baseline_ini_sha256_) {
            return true;
        }
    }
    return false;
}

float Editor::GetEffectiveUIScale() const {
    if (ui_scale_override_for_testing_ > 0.0f) {
        return std::clamp(ui_scale_override_for_testing_, 0.75f, 4.0f);
    }
    return imgui_manager_ != nullptr ? imgui_manager_->GetUIScale() : 1.0f;
}

void Editor::SetUIScaleOverrideForTesting(float scale) {
    ui_scale_override_for_testing_ = scale > 0.0f ? std::clamp(scale, 0.75f, 4.0f) : 0.0f;
}

std::string Editor::CaptureBaseSanitizedIniForPersistence() const {
    if ((IsPanelMaximized() || bottom_drawer_collapsed_) && !pre_transient_layout_ini_.empty()) {
        return pre_transient_layout_ini_;
    }
    return CaptureCurrentSanitizedIni();
}

void Editor::ClearTransientLayoutStateForWorkspaceTransition() {
    for (const auto& desc : GetEditorPanelRegistry()) {
        if (auto* panel = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(desc.id))) {
            panel->SetRenderSuppressed(false);
        }
    }
    pending_transient_layout_action_ = PendingTransientLayoutAction::None;
    pending_maximize_target_id_.clear();
    maximized_panel_id_.clear();
    maximize_rebuild_requested_ = false;
    bottom_drawer_collapsed_ = false;
    restore_bottom_collapsed_after_maximize_ = false;
    collapsed_bottom_panel_ids_.clear();
    pre_maximize_selected_tabs_.clear();
    pre_collapse_bottom_selected_tabs_.clear();
    pending_restore_selected_tabs_.clear();
    pending_restore_selected_tabs_frames_ = 0;
    pre_transient_layout_ini_.clear();
}

void Editor::EnsureTransientStateAllowsPanel(std::string_view canonical_id) {
    const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(canonical_id);
    if (desc == nullptr) {
        return;
    }
    if (IsPanelMaximized() && maximized_panel_id_ != desc->id) {
        ExitMaximizePanel();
    }
    if (bottom_drawer_collapsed_) {
        const ImGuiID dockspace_id = ComputeEditorDockspaceId();
        const bool is_collapsed =
                std::find(collapsed_bottom_panel_ids_.begin(),
                          collapsed_bottom_panel_ids_.end(),
                          std::string(desc->id)) != collapsed_bottom_panel_ids_.end() ||
                IsPanelDockedInBottomDrawer(dockspace_id, active_workspace_preset_, desc->id);
        if (is_collapsed) {
            SetBottomDrawerCollapsed(false);
        }
    }
}

bool Editor::ToggleMaximizePanel(std::string_view panel_id) {
    if (IsPanelMaximized()) {
        return ExitMaximizePanel();
    }
    std::string target_id;
    if (!panel_id.empty()) {
        if (const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(panel_id)) {
            target_id = desc->id;
        }
    }
    if (target_id.empty()) {
        if (const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(last_focused_editor_panel_id_);
            desc != nullptr && IsEditorPanelOpen(desc->id)) {
            target_id = desc->id;
        } else {
            target_id = "###scene_view3d";
        }
    }
    if (!IsEditorPanelOpen(target_id)) {
        target_id = "###scene_view3d";
    }
    pending_transient_layout_action_ = PendingTransientLayoutAction::EnterMaximize;
    pending_maximize_target_id_ = std::move(target_id);
    return true;
}

bool Editor::ToggleMaximizeViewport() {
    if (IsPanelMaximized()) {
        return ExitMaximizePanel();
    }
    return ToggleMaximizePanel("###scene_view3d");
}

bool Editor::ExitMaximizePanel() {
    if (!IsPanelMaximized() &&
        pending_transient_layout_action_ != PendingTransientLayoutAction::EnterMaximize) {
        return false;
    }
    if (!IsPanelMaximized() &&
        pending_transient_layout_action_ == PendingTransientLayoutAction::EnterMaximize) {
        pending_transient_layout_action_ = PendingTransientLayoutAction::None;
        pending_maximize_target_id_.clear();
        return true;
    }
    pending_transient_layout_action_ = PendingTransientLayoutAction::ExitMaximize;
    pending_maximize_target_id_.clear();
    return true;
}

bool Editor::ToggleBottomDrawer() {
    return SetBottomDrawerCollapsed(!bottom_drawer_collapsed_);
}

bool Editor::SetBottomDrawerCollapsed(bool collapsed) {
    if (collapsed) {
        if (bottom_drawer_collapsed_ &&
            pending_transient_layout_action_ != PendingTransientLayoutAction::RestoreBottomDrawer) {
            return true;
        }
        pending_transient_layout_action_ = PendingTransientLayoutAction::CollapseBottomDrawer;
        return true;
    }
    if (!bottom_drawer_collapsed_ &&
        pending_transient_layout_action_ != PendingTransientLayoutAction::CollapseBottomDrawer) {
        return false;
    }
    if (!bottom_drawer_collapsed_ &&
        pending_transient_layout_action_ == PendingTransientLayoutAction::CollapseBottomDrawer) {
        pending_transient_layout_action_ = PendingTransientLayoutAction::None;
        return true;
    }
    pending_transient_layout_action_ = PendingTransientLayoutAction::RestoreBottomDrawer;
    return true;
}

void Editor::UpdateLastFocusedEditorPanel() {
    ImGuiContext* ctx = ImGui::GetCurrentContext();
    if (ctx == nullptr || ctx->NavWindow == nullptr) {
        return;
    }
    const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(ctx->NavWindow->Name);
    if (desc != nullptr) {
        last_focused_editor_panel_id_ = desc->id;
    }
}

void Editor::ProcessPendingTransientLayoutActionBeforeFrame() {
    if (pending_transient_layout_action_ == PendingTransientLayoutAction::None) {
        return;
    }
    const PendingTransientLayoutAction action = pending_transient_layout_action_;
    const std::string target_id_req = pending_maximize_target_id_;
    pending_transient_layout_action_ = PendingTransientLayoutAction::None;
    pending_maximize_target_id_.clear();

    if (ImGui::GetCurrentContext() == nullptr) {
        return;
    }

    if (action == PendingTransientLayoutAction::EnterMaximize) {
        const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(target_id_req);
        if (desc == nullptr) {
            return;
        }
        if (!IsPanelMaximized() && !bottom_drawer_collapsed_) {
            pre_transient_layout_ini_ = CaptureCurrentSanitizedIni();
        }
        // Snapshot every dock node's active tab across the main dockspace so ExitMaximize restores
        // all sibling tabs (e.g. SceneTree vs Resources, Inspector vs Physics, Asset Browser vs Console).
        pre_maximize_selected_tabs_.clear();
        const ImGuiID dockspace_id = ComputeEditorDockspaceId();
        for (const auto& panel : GetEditorPanelRegistry()) {
            const ImGuiID did = detail::FindLiveDockNodeForPanel(panel.id, dockspace_id);
            if (did == 0) {
                continue;
            }
            if (ImGuiDockNode* dn = ImGui::DockBuilderGetNode(did);
                dn != nullptr && dn->SelectedTabId != 0) {
                const bool exists = std::any_of(
                        pre_maximize_selected_tabs_.begin(), pre_maximize_selected_tabs_.end(),
                        [did](const auto& kv) { return kv.first == did; });
                if (!exists) {
                    pre_maximize_selected_tabs_.emplace_back(did, dn->SelectedTabId);
                }
            }
        }
        if (bottom_drawer_collapsed_) {
            restore_bottom_collapsed_after_maximize_ = true;
            bottom_drawer_collapsed_ = false;
        }
        maximized_panel_id_ = desc->id;
        for (const auto& panel : GetEditorPanelRegistry()) {
            if (auto* w = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(panel.id))) {
                w->SetRenderSuppressed(std::string_view(panel.id) != maximized_panel_id_);
            }
        }
        ImGui::ClearIniSettings();
        maximize_rebuild_requested_ = true;
        initial_dock_layout_sanitized_ = true;
        return;
    }

    if (action == PendingTransientLayoutAction::ExitMaximize) {
        const std::string prev_max = maximized_panel_id_;
        maximized_panel_id_.clear();
        maximize_rebuild_requested_ = false;
        for (const auto& panel : GetEditorPanelRegistry()) {
            if (auto* w = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(panel.id))) {
                w->SetRenderSuppressed(false);
            }
        }
        if (!pre_transient_layout_ini_.empty()) {
            ImGui::ClearIniSettings();
            ImGui::LoadIniSettingsFromMemory(pre_transient_layout_ini_.c_str(),
                                             pre_transient_layout_ini_.size());
            reset_layout_requested_ = false;
            initial_dock_layout_sanitized_ = true;
        } else {
            reset_layout_requested_ = true;
            initial_dock_layout_sanitized_ = false;
        }
        if (!pre_maximize_selected_tabs_.empty()) {
            pending_restore_selected_tabs_ = std::move(pre_maximize_selected_tabs_);
            pre_maximize_selected_tabs_.clear();
            pending_restore_selected_tabs_frames_ = 3;
        }
        if (restore_bottom_collapsed_after_maximize_) {
            restore_bottom_collapsed_after_maximize_ = false;
            bottom_drawer_collapsed_ = true;
            for (const std::string& cid : collapsed_bottom_panel_ids_) {
                if (auto* w = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(cid))) {
                    w->SetRenderSuppressed(true);
                }
            }
        } else {
            pre_transient_layout_ini_.clear();
        }
        if (prev_max == "###scene_view3d" || prev_max.empty()) {
            defer_viewport_focus_after_layout_build_ = true;
        }
        return;
    }

    if (action == PendingTransientLayoutAction::CollapseBottomDrawer) {
        if (IsPanelMaximized()) {
            // Exit maximize first cleanly, then collapse bottom drawer against the restored layout.
            maximized_panel_id_.clear();
            maximize_rebuild_requested_ = false;
            restore_bottom_collapsed_after_maximize_ = false;
            for (const auto& panel : GetEditorPanelRegistry()) {
                if (auto* w = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(panel.id))) {
                    w->SetRenderSuppressed(false);
                }
            }
            if (!pre_transient_layout_ini_.empty()) {
                ImGui::ClearIniSettings();
                ImGui::LoadIniSettingsFromMemory(pre_transient_layout_ini_.c_str(),
                                                 pre_transient_layout_ini_.size());
            }
        } else if (!bottom_drawer_collapsed_) {
            pre_transient_layout_ini_ = CaptureCurrentSanitizedIni();
        }

        const ImGuiID dockspace_id = ComputeEditorDockspaceId();
        const std::vector<ImGuiID> bottom_dock_ids =
                CollectBottomDrawerDockNodeIds(dockspace_id, active_workspace_preset_);
        std::vector<std::string> to_collapse;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> saved_tabs;
        for (const auto& panel : GetEditorPanelRegistry()) {
            if (!panel.closable) {
                continue;
            }
            auto* w = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(panel.id));
            if (w == nullptr || !w->IsOpened()) {
                continue;
            }
            const ImGuiID dock_id = detail::FindLiveDockNodeForPanel(panel.id, dockspace_id);
            if (dock_id == 0 ||
                std::find(bottom_dock_ids.begin(), bottom_dock_ids.end(), dock_id) == bottom_dock_ids.end()) {
                continue;
            }
            to_collapse.emplace_back(panel.id);
            if (ImGuiDockNode* dn = ImGui::DockBuilderGetNode(dock_id);
                dn != nullptr && dn->SelectedTabId != 0) {
                const bool already = std::any_of(
                        saved_tabs.begin(), saved_tabs.end(),
                        [dock_id](const auto& kv) { return kv.first == dock_id; });
                if (!already) {
                    saved_tabs.emplace_back(dock_id, dn->SelectedTabId);
                }
            }
        }
        if (to_collapse.empty()) {
            if (!IsPanelMaximized() && !bottom_drawer_collapsed_) {
                pre_transient_layout_ini_.clear();
            }
            return;
        }
        collapsed_bottom_panel_ids_ = std::move(to_collapse);
        pre_collapse_bottom_selected_tabs_ = std::move(saved_tabs);
        for (const std::string& cid : collapsed_bottom_panel_ids_) {
            if (auto* w = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(cid))) {
                w->SetRenderSuppressed(true);
            }
        }
        bottom_drawer_collapsed_ = true;
        return;
    }

    if (action == PendingTransientLayoutAction::RestoreBottomDrawer) {
        for (const std::string& cid : collapsed_bottom_panel_ids_) {
            if (auto* w = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(cid))) {
                w->SetRenderSuppressed(false);
            }
        }
        collapsed_bottom_panel_ids_.clear();
        bottom_drawer_collapsed_ = false;
        if (!pre_transient_layout_ini_.empty()) {
            ImGui::ClearIniSettings();
            ImGui::LoadIniSettingsFromMemory(pre_transient_layout_ini_.c_str(),
                                             pre_transient_layout_ini_.size());
            pre_transient_layout_ini_.clear();
            reset_layout_requested_ = false;
            initial_dock_layout_sanitized_ = true;
        }
        if (!pre_collapse_bottom_selected_tabs_.empty()) {
            pending_restore_selected_tabs_ = std::move(pre_collapse_bottom_selected_tabs_);
            pre_collapse_bottom_selected_tabs_.clear();
            pending_restore_selected_tabs_frames_ = 3;
        }
        defer_viewport_focus_after_layout_build_ = true;
        return;
    }
}

void Editor::RequestInitialWorkspace(std::string_view workspace_id_or_name) {
    initial_workspace_override_ = std::string(workspace_id_or_name);
    if (initial_workspace_override_.empty()) {
        return;
    }
    if (!workspace_persistence_enabled_) {
        if (const auto preset = FindEditorWorkspacePresetById(initial_workspace_override_)) {
            ApplyWorkspacePreset(*preset);
        } else if (workspace_manager_ != nullptr) {
            if (const auto resolved = workspace_manager_->ResolveWorkspaceId(initial_workspace_override_)) {
                SwitchWorkspace(*resolved);
            } else {
                LOG_WARN("Unknown --workspace '{}'; falling back to Default.", initial_workspace_override_);
            }
        }
        return;
    }
    if (!has_rendered_dock_frame_) {
        pending_workspace_action_ = PendingWorkspaceAction::LoadStartup;
    } else {
        SwitchWorkspace(initial_workspace_override_);
    }
}

bool Editor::SwitchWorkspace(std::string_view workspace_id_or_name) {
    std::string resolved;
    if (workspace_manager_ != nullptr) {
        if (const auto found = workspace_manager_->ResolveWorkspaceId(workspace_id_or_name)) {
            resolved = *found;
        }
    }
    if (resolved.empty()) {
        if (const auto preset = FindEditorWorkspacePresetById(workspace_id_or_name)) {
            resolved = GetEditorWorkspaceLayoutSpec(*preset).id;
        } else {
            return false;
        }
    }
    if (!workspace_persistence_enabled_) {
        if (const auto preset = FindEditorWorkspacePresetById(resolved)) {
            ApplyWorkspacePreset(*preset);
            return true;
        }
        return false;
    }
    pending_workspace_action_ = PendingWorkspaceAction::SwitchWorkspace;
    pending_workspace_target_id_ = resolved;
    return true;
}

bool Editor::EnableWorkspacePersistenceForTesting(const std::filesystem::path& config_dir) {
    if (workspace_manager_ == nullptr) {
        workspace_manager_ = std::make_unique<EditorWorkspaceManager>();
    }
    if (!workspace_manager_->Initialize(config_dir)) {
        workspace_persistence_enabled_ = false;
        return false;
    }
    workspace_persistence_enabled_ = true;
    dock_layout_locked_ = workspace_manager_->IsLayoutLocked();
    pending_workspace_action_ = PendingWorkspaceAction::LoadStartup;
    return true;
}

void Editor::DisableWorkspacePersistenceForTesting() {
    workspace_persistence_enabled_ = false;
    pending_workspace_action_ = PendingWorkspaceAction::None;
    pending_save_error_switch_target_id_.clear();
    workspace_save_error_message_.clear();
    open_workspace_save_error_modal_ = false;
}

void Editor::SetDockLayoutLocked(bool locked) {
    dock_layout_locked_ = locked;
    if (workspace_persistence_enabled_ && workspace_manager_ != nullptr) {
        const auto res = workspace_manager_->SetGlobalPreferences(
                dock_layout_locked_, IsOsFloatingViewportsEnabled(),
                EditorWorkspaceSaveReason::ExplicitUserSave);
        if (res.conflict_detected) {
            SetAuthoringStatusNotice(true, res.conflict.message);
        }
    }
}

bool Editor::IsOsFloatingViewportsEnabled() const {
    if (imgui_manager_ != nullptr && !imgui_manager_->IsHeadless()) {
        return imgui_manager_->IsOsFloatingViewportsEnabled();
    }
    return workspace_manager_ != nullptr ? workspace_manager_->IsOsFloatingViewportsEnabled() : false;
}

void Editor::SetOsFloatingViewportsEnabled(bool enabled) {
    if (imgui_manager_ != nullptr) {
        imgui_manager_->SetOsFloatingViewportsEnabled(enabled);
    }
    if (workspace_persistence_enabled_ && workspace_manager_ != nullptr) {
        const auto res = workspace_manager_->SetGlobalPreferences(
                dock_layout_locked_, enabled, EditorWorkspaceSaveReason::ExplicitUserSave);
        if (res.conflict_detected) {
            SetAuthoringStatusNotice(true, res.conflict.message);
        }
    }
}

bool Editor::SaveCurrentLayoutAs(std::string_view display_name,
                                 std::string* out_workspace_id,
                                 std::string* out_error) {
    if (workspace_manager_ == nullptr) {
        if (out_error != nullptr) {
            *out_error = "Workspace manager is unavailable.";
        }
        return false;
    }
    const std::string sanitized_ini = CaptureBaseSanitizedIniForPersistence();
    const auto open_map = CaptureCurrentPanelOpenMap();
    const float ui_scale = GetEffectiveUIScale();
    std::string new_id;
    const auto res = workspace_manager_->SaveCurrentLayoutAs(
            display_name, sanitized_ini, open_map,
            last_dockspace_width_, last_dockspace_height_, ui_scale, &new_id);
    if (!res.ok) {
        if (out_error != nullptr) {
            *out_error = res.error;
        }
        return false;
    }
    active_workspace_id_ = new_id;
    active_workspace_preset_ = EditorWorkspacePreset::Default;
    loaded_persisted_ini_this_workspace_ = true;
    factory_baseline_ini_sha256_.clear();
    factory_baseline_capture_countdown_ = 0;
    if (out_workspace_id != nullptr) {
        *out_workspace_id = new_id;
    }
    SetAuthoringStatusNotice(false, "Saved custom layout '" + GetActiveWorkspaceDisplayName() + "'.");
    return true;
}

bool Editor::RenameCustomWorkspace(std::string_view workspace_id,
                                   std::string_view new_display_name,
                                   std::string* out_error) {
    if (workspace_manager_ == nullptr) {
        return false;
    }
    const auto res = workspace_manager_->RenameCustomWorkspace(workspace_id, new_display_name);
    if (!res.ok) {
        if (out_error != nullptr) {
            *out_error = res.error;
        }
        return false;
    }
    return true;
}

bool Editor::DeleteCustomWorkspace(std::string_view workspace_id, std::string* out_error) {
    if (workspace_manager_ == nullptr) {
        return false;
    }
    const bool deleting_active = (active_workspace_id_ == workspace_id);
    const auto res = workspace_manager_->DeleteCustomWorkspace(workspace_id);
    if (!res.ok) {
        if (out_error != nullptr) {
            *out_error = res.error;
        }
        return false;
    }
    if (deleting_active) {
        active_workspace_id_ = "default";
        active_workspace_preset_ = EditorWorkspacePreset::Default;
        pending_workspace_action_ = PendingWorkspaceAction::SwitchWorkspace;
        pending_workspace_target_id_ = "default";
    }
    return true;
}

bool Editor::ReloadWorkspacesFromDisk(std::string* out_error) {
    if (!workspace_persistence_enabled_ || workspace_manager_ == nullptr) {
        return false;
    }
    if (!workspace_manager_->ReloadFromDisk(out_error)) {
        return false;
    }
    active_workspace_conflict_ = {};
    pending_conflict_switch_target_id_.clear();
    workspace_conflict_error_.clear();
    open_workspace_conflict_modal_ = false;
    save_layout_as_for_conflict_resolution_ = false;
    pending_save_error_switch_target_id_.clear();
    workspace_save_error_message_.clear();
    open_workspace_save_error_modal_ = false;
    pending_workspace_action_ = PendingWorkspaceAction::ReloadFromDisk;
    return true;
}

bool Editor::HasPendingWorkspaceConflict() const {
    if (active_workspace_conflict_.detected) {
        return true;
    }
    return workspace_manager_ != nullptr && workspace_manager_->GetLastConflict().detected;
}

EditorWorkspaceConflictInfo Editor::GetActiveWorkspaceConflict() const {
    if (active_workspace_conflict_.detected) {
        return active_workspace_conflict_;
    }
    if (workspace_manager_ != nullptr) {
        return workspace_manager_->GetLastConflict();
    }
    return {};
}

bool Editor::ResolveWorkspaceConflictReload(std::string* out_error) {
    if (!workspace_persistence_enabled_ || workspace_manager_ == nullptr) {
        if (out_error != nullptr) {
            *out_error = "Workspace persistence is disabled.";
        }
        return false;
    }
    if (!workspace_manager_->ReloadFromDisk(out_error)) {
        if (out_error != nullptr) {
            workspace_conflict_error_ = *out_error;
        }
        return false;
    }
    const std::string paused_target = pending_conflict_switch_target_id_;
    pending_conflict_switch_target_id_.clear();
    active_workspace_conflict_ = {};
    workspace_conflict_error_.clear();
    open_workspace_conflict_modal_ = false;
    save_layout_as_for_conflict_resolution_ = false;

    if (!paused_target.empty() && workspace_manager_->FindWorkspace(paused_target) != nullptr) {
        skip_outgoing_save_on_next_switch_ = true;
        pending_workspace_action_ = PendingWorkspaceAction::SwitchWorkspace;
        pending_workspace_target_id_ = paused_target;
    } else {
        pending_workspace_action_ = PendingWorkspaceAction::ReloadFromDisk;
    }
    SetAuthoringStatusNotice(false, "Reloaded workspace configuration from disk.");
    return true;
}

bool Editor::ResolveWorkspaceConflictSaveAs(std::string_view display_name,
                                            std::string* out_workspace_id,
                                            std::string* out_error) {
    if (!SaveCurrentLayoutAs(display_name, out_workspace_id, out_error)) {
        return false;
    }
    if (workspace_manager_ != nullptr) {
        workspace_manager_->ClearLastConflict();
    }
    pending_conflict_switch_target_id_.clear();
    active_workspace_conflict_ = {};
    workspace_conflict_error_.clear();
    open_workspace_conflict_modal_ = false;
    save_layout_as_for_conflict_resolution_ = false;
    return true;
}

bool Editor::ResolveWorkspaceConflictOverwrite(std::string* out_error) {
    if (!workspace_persistence_enabled_ || workspace_manager_ == nullptr) {
        if (out_error != nullptr) {
            *out_error = "Workspace persistence is disabled.";
        }
        return false;
    }
    const EditorWorkspaceConflictInfo conflict = GetActiveWorkspaceConflict();
    if (!conflict.detected || conflict.conflicting_workspace_id.empty()) {
        if (out_error != nullptr) {
            *out_error = "No active workspace conflict to overwrite.";
        }
        return false;
    }
    if (active_workspace_id_ != conflict.conflicting_workspace_id) {
        const std::string msg =
                "Refusing to overwrite workspace '" + active_workspace_id_ +
                "': active conflict belongs to workspace '" + conflict.conflicting_workspace_id + "'.";
        workspace_conflict_error_ = msg;
        if (out_error != nullptr) {
            *out_error = msg;
        }
        return false;
    }

    const std::string sanitized_ini = CaptureBaseSanitizedIniForPersistence();
    const auto open_map = CaptureCurrentPanelOpenMap();
    const float ui_scale = GetEffectiveUIScale();
    const auto res = workspace_manager_->ForceOverwriteConflictingWorkspace(
            active_workspace_id_, conflict, sanitized_ini, open_map,
            last_dockspace_width_, last_dockspace_height_, ui_scale,
            IsActiveWorkspaceModified() || IsActiveWorkspaceCustom());
    if (!res.ok) {
        if (res.conflict_detected) {
            // Disk changed again during confirmation — refresh conflict state and re-prompt!
            active_workspace_conflict_ = res.conflict;
            workspace_conflict_error_ = res.error;
            open_workspace_conflict_modal_ = true;
            SetAuthoringStatusNotice(true, res.conflict.message);
        } else {
            workspace_conflict_error_ = res.error;
        }
        if (out_error != nullptr) {
            *out_error = res.error;
        }
        return false;
    }

    const std::string paused_target = pending_conflict_switch_target_id_;
    pending_conflict_switch_target_id_.clear();
    active_workspace_conflict_ = {};
    workspace_conflict_error_.clear();
    open_workspace_conflict_modal_ = false;
    save_layout_as_for_conflict_resolution_ = false;
    if (!paused_target.empty() && workspace_manager_->FindWorkspace(paused_target) != nullptr) {
        skip_outgoing_save_on_next_switch_ = true;
        pending_workspace_action_ = PendingWorkspaceAction::SwitchWorkspace;
        pending_workspace_target_id_ = paused_target;
    }
    SetAuthoringStatusNotice(false, "Saved workspace '" + GetActiveWorkspaceDisplayName() + "' to disk.");
    return true;
}

void Editor::ResolveWorkspaceConflictCancel() {
    pending_conflict_switch_target_id_.clear();
    workspace_conflict_error_.clear();
    open_workspace_conflict_modal_ = false;
    save_layout_as_for_conflict_resolution_ = false;
}

bool Editor::ResolveWorkspaceSaveErrorRetry(std::string* out_error) {
    if (!workspace_persistence_enabled_ || workspace_manager_ == nullptr) {
        if (out_error != nullptr) {
            *out_error = "Workspace persistence is disabled.";
        }
        return false;
    }
    if (pending_save_error_switch_target_id_.empty()) {
        if (out_error != nullptr) {
            *out_error = "No paused workspace switch to retry.";
        }
        return false;
    }
    const std::string paused_target = pending_save_error_switch_target_id_;
    const EditorWorkspaceSaveResult res =
            PersistActiveWorkspace(EditorWorkspaceSaveReason::WorkspaceSwitch);
    if (res.ok) {
        pending_save_error_switch_target_id_.clear();
        workspace_save_error_message_.clear();
        open_workspace_save_error_modal_ = false;
        if (workspace_manager_->FindWorkspace(paused_target) != nullptr) {
            skip_outgoing_save_on_next_switch_ = true;
            pending_workspace_action_ = PendingWorkspaceAction::SwitchWorkspace;
            pending_workspace_target_id_ = paused_target;
        }
        return true;
    }
    if (res.conflict_detected) {
        pending_save_error_switch_target_id_.clear();
        workspace_save_error_message_.clear();
        open_workspace_save_error_modal_ = false;
        pending_conflict_switch_target_id_ = paused_target;
        active_workspace_conflict_ = res.conflict;
        workspace_conflict_error_.clear();
        open_workspace_conflict_modal_ = true;
        if (out_error != nullptr) {
            *out_error = res.error;
        }
        return false;
    }
    workspace_save_error_message_ =
            res.error.empty()
                    ? ("Failed to save workspace '" + GetActiveWorkspaceDisplayName() + "'.")
                    : res.error;
    SetAuthoringStatusNotice(true, "Workspace switch paused: " + workspace_save_error_message_);
    if (out_error != nullptr) {
        *out_error = workspace_save_error_message_;
    }
    return false;
}

bool Editor::ResolveWorkspaceSaveErrorDiscardAndSwitch() {
    if (!workspace_persistence_enabled_ || workspace_manager_ == nullptr) {
        pending_save_error_switch_target_id_.clear();
        workspace_save_error_message_.clear();
        open_workspace_save_error_modal_ = false;
        return false;
    }
    const std::string paused_target = pending_save_error_switch_target_id_;
    pending_save_error_switch_target_id_.clear();
    workspace_save_error_message_.clear();
    open_workspace_save_error_modal_ = false;
    if (paused_target.empty() || workspace_manager_->FindWorkspace(paused_target) == nullptr) {
        return false;
    }
    skip_outgoing_save_on_next_switch_ = true;
    pending_workspace_action_ = PendingWorkspaceAction::SwitchWorkspace;
    pending_workspace_target_id_ = paused_target;
    SetAuthoringStatusNotice(false, "Discarded unsaved layout changes and switched workspace.");
    return true;
}

void Editor::ResolveWorkspaceSaveErrorCancel() {
    pending_save_error_switch_target_id_.clear();
    workspace_save_error_message_.clear();
    open_workspace_save_error_modal_ = false;
}

bool Editor::ForceSaveActiveWorkspace(std::string* out_error) {
    if (!workspace_persistence_enabled_ || workspace_manager_ == nullptr) {
        if (out_error != nullptr) {
            *out_error = "Workspace persistence is disabled.";
        }
        return false;
    }
    if (HasPendingWorkspaceConflict()) {
        return ResolveWorkspaceConflictOverwrite(out_error);
    }
    const std::string sanitized_ini = CaptureBaseSanitizedIniForPersistence();
    const auto open_map = CaptureCurrentPanelOpenMap();
    const float ui_scale = GetEffectiveUIScale();
    const auto res = workspace_manager_->SaveWorkspaceState(
            active_workspace_id_, sanitized_ini, open_map,
            last_dockspace_width_, last_dockspace_height_, ui_scale,
            IsActiveWorkspaceModified() || IsActiveWorkspaceCustom(),
            EditorWorkspaceSaveReason::ExplicitUserSave);
    if (!res.ok) {
        if (res.conflict_detected) {
            active_workspace_conflict_ = res.conflict;
            workspace_conflict_error_ = res.error;
            open_workspace_conflict_modal_ = true;
            SetAuthoringStatusNotice(true, res.conflict.message);
        }
        if (out_error != nullptr) {
            *out_error = res.error;
        }
        return false;
    }
    SetAuthoringStatusNotice(false, "Saved workspace '" + GetActiveWorkspaceDisplayName() + "' to disk.");
    return true;
}

bool Editor::FlushWorkspacePersistenceNow(EditorWorkspaceSaveReason reason) {
    if (!workspace_persistence_enabled_ || !has_rendered_dock_frame_ || workspace_manager_ == nullptr) {
        return false;
    }
    const auto res = PersistActiveWorkspace(reason);
    return res.ok && !res.conflict_detected;
}

EditorWorkspaceSaveResult Editor::PersistActiveWorkspace(EditorWorkspaceSaveReason reason) {
    EditorWorkspaceSaveResult res;
    if (!workspace_persistence_enabled_ || workspace_manager_ == nullptr || !has_rendered_dock_frame_) {
        return res;
    }
    const auto open_map = CaptureCurrentPanelOpenMap();
    const bool modified = IsActiveWorkspaceCustom() || IsActiveWorkspaceModified();
    const std::string sanitized_ini = modified ? CaptureBaseSanitizedIniForPersistence() : std::string{};
    const float ui_scale = GetEffectiveUIScale();
    res = workspace_manager_->SaveWorkspaceState(
            active_workspace_id_, sanitized_ini, open_map,
            last_dockspace_width_, last_dockspace_height_, ui_scale,
            modified, reason);
    if (res.conflict_detected) {
        active_workspace_conflict_ = res.conflict;
        LOG_WARN("{}", res.conflict.message);
        SetAuthoringStatusNotice(true, res.conflict.message);
    } else if (!res.ok && !res.error.empty()) {
        LOG_WARN("Failed persisting workspace '{}': {}", active_workspace_id_, res.error);
    } else if (res.ok && active_workspace_conflict_.detected &&
               active_workspace_conflict_.conflicting_workspace_id == active_workspace_id_) {
        active_workspace_conflict_ = {};
        workspace_conflict_error_.clear();
    }
    return res;
}

void Editor::MaybeAutoSaveWorkspace(float dt_seconds) {
    if (!workspace_persistence_enabled_ || !has_rendered_dock_frame_ || workspace_manager_ == nullptr ||
        IsPanelMaximized() || bottom_drawer_collapsed_) {
        return;
    }
    ImGuiContext* ctx = ImGui::GetCurrentContext();
    if (ctx == nullptr) {
        return;
    }
    if (ctx->SettingsDirtyTimer > 0.0f) {
        workspace_autosave_timer_seconds_ += std::max(0.0f, dt_seconds);
        if (workspace_autosave_timer_seconds_ >= 3.0f) {
            workspace_autosave_timer_seconds_ = 0.0f;
            ctx->SettingsDirtyTimer = 0.0f;
            PersistActiveWorkspace(EditorWorkspaceSaveReason::AutoPeriodic);
        }
    } else {
        workspace_autosave_timer_seconds_ = 0.0f;
    }
}

void Editor::CaptureFactoryBaselineIfPending() {
    if (factory_baseline_capture_countdown_ <= 0 || IsPanelMaximized() || bottom_drawer_collapsed_) {
        return;
    }
    --factory_baseline_capture_countdown_;
    if (factory_baseline_capture_countdown_ == 0 && !loaded_persisted_ini_this_workspace_ &&
        !IsActiveWorkspaceCustom()) {
        const std::string ini = CaptureCurrentSanitizedIni();
        if (!ini.empty()) {
            factory_baseline_ini_sha256_ = Sha256Hex(ini);
        }
    }
}

void Editor::ProcessPendingWorkspaceActionBeforeFrame() {
    if (pending_workspace_action_ == PendingWorkspaceAction::None) {
        return;
    }
    const PendingWorkspaceAction action = pending_workspace_action_;
    const std::string target_id_req = pending_workspace_target_id_;
    pending_workspace_action_ = PendingWorkspaceAction::None;
    pending_workspace_target_id_.clear();

    if (workspace_manager_ == nullptr) {
        return;
    }

    auto load_workspace_into_imgui = [this](const std::string& ws_id) {
        const EditorWorkspaceRecord* rec = workspace_manager_->FindWorkspace(ws_id);
        if (rec == nullptr) {
            rec = workspace_manager_->FindWorkspace("default");
        }
        if (rec == nullptr) {
            return;
        }
        active_workspace_id_ = rec->id;
        active_workspace_preset_ = rec->fallback_preset;
        factory_baseline_ini_sha256_.clear();
        factory_baseline_capture_countdown_ = 0;

        std::string loaded_ini;
        std::string load_err;
        const bool has_saved_ini =
                workspace_persistence_enabled_ &&
                workspace_manager_->LoadWorkspaceIni(rec->id, &loaded_ini, &load_err);
        if (has_saved_ini && !loaded_ini.empty()) {
            ImGui::ClearIniSettings();
            ImGui::LoadIniSettingsFromMemory(loaded_ini.c_str(), loaded_ini.size());
            ApplyPanelOpenMap(rec->panel_open);
            loaded_persisted_ini_this_workspace_ = true;
            reset_layout_requested_ = false;
            initial_dock_layout_sanitized_ = false;
            // Focus the isolated 3D viewport on frame N+1 so newly appearing secondary panels do
            // not steal active tabs inside Left/Right/Bottom dock nodes.
            defer_viewport_focus_after_layout_build_ = true;
        } else {
            if (!load_err.empty()) {
                LOG_WARN("{} Falling back cleanly to preset '{}'.",
                         load_err, GetEditorWorkspaceLayoutSpec(rec->fallback_preset).display_name);
                SetAuthoringStatusNotice(
                        true,
                        "Saved layout '" + rec->display_name +
                                "' failed integrity check or was corrupt; original file preserved, restored factory layout.");
                ImGui::ClearIniSettings();
                ApplyWorkspacePresetPanelVisibility(rec->fallback_preset);
            } else {
                ImGui::ClearIniSettings();
                ApplyPanelOpenMap(rec->panel_open);
            }
            loaded_persisted_ini_this_workspace_ = false;
            reset_layout_requested_ = true;
            initial_dock_layout_sanitized_ = false;
            factory_baseline_capture_countdown_ = 2;
        }
        request_scene_viewer_focus_ = true;
        request_python_panel_focus_ = false;
        request_scene_bundle_panel_focus_ = false;
        request_asset_browser_panel_focus_ = false;
    };

    if (action == PendingWorkspaceAction::LoadStartup) {
        std::string startup_ws = workspace_manager_->GetActiveWorkspaceId();
        if (!initial_workspace_override_.empty()) {
            if (const auto resolved = workspace_manager_->ResolveWorkspaceId(initial_workspace_override_)) {
                startup_ws = *resolved;
            } else {
                LOG_WARN("Unknown --workspace '{}'; using '{}'.",
                         initial_workspace_override_, startup_ws);
            }
            initial_workspace_override_.clear();
        }
        dock_layout_locked_ = workspace_manager_->IsLayoutLocked();
        load_workspace_into_imgui(startup_ws);
        if (workspace_persistence_enabled_ && startup_ws != workspace_manager_->GetActiveWorkspaceId()) {
            workspace_manager_->SetActiveWorkspace(startup_ws, false);
        }
        return;
    }

    if (action == PendingWorkspaceAction::ReloadFromDisk) {
        ClearTransientLayoutStateForWorkspaceTransition();
        dock_layout_locked_ = workspace_manager_->IsLayoutLocked();
        load_workspace_into_imgui(workspace_manager_->GetActiveWorkspaceId());
        return;
    }

    if (action == PendingWorkspaceAction::SwitchWorkspace) {
        const bool skip_outgoing_save = skip_outgoing_save_on_next_switch_;
        skip_outgoing_save_on_next_switch_ = false;
        if (!skip_outgoing_save && has_rendered_dock_frame_ && workspace_persistence_enabled_) {
            const EditorWorkspaceSaveResult save_res =
                    PersistActiveWorkspace(EditorWorkspaceSaveReason::WorkspaceSwitch);
            if (!save_res.ok) {
                if (save_res.conflict_detected) {
                    // P1-1: Pause workspace switch on conflict so the user resolves the outgoing
                    // workspace explicitly instead of silently switching and misbinding overwrite.
                    pending_save_error_switch_target_id_.clear();
                    workspace_save_error_message_.clear();
                    open_workspace_save_error_modal_ = false;
                    pending_conflict_switch_target_id_ = target_id_req;
                    active_workspace_conflict_ = save_res.conflict;
                    workspace_conflict_error_.clear();
                    open_workspace_conflict_modal_ = true;
                } else {
                    // P1: Pause workspace switch on ANY save failure (I/O error, permissions, disk
                    // full, atomic replace failure) so unsaved layout changes are never lost.
                    pending_save_error_switch_target_id_ = target_id_req;
                    workspace_save_error_message_ =
                            save_res.error.empty()
                                    ? ("Failed to save workspace '" + GetActiveWorkspaceDisplayName() + "'.")
                                    : save_res.error;
                    open_workspace_save_error_modal_ = true;
                    SetAuthoringStatusNotice(
                            true, "Workspace switch paused: " + workspace_save_error_message_);
                }
                return;
            }
        }
        pending_save_error_switch_target_id_.clear();
        workspace_save_error_message_.clear();
        open_workspace_save_error_modal_ = false;
        ClearTransientLayoutStateForWorkspaceTransition();
        workspace_manager_->RefreshWorkspaceFromDisk(target_id_req);
        load_workspace_into_imgui(target_id_req);
        if (workspace_persistence_enabled_) {
            const auto res = workspace_manager_->SetActiveWorkspace(
                    active_workspace_id_, true, EditorWorkspaceSaveReason::WorkspaceSwitch);
            if (res.conflict_detected) {
                active_workspace_conflict_ = res.conflict;
                SetAuthoringStatusNotice(true, res.conflict.message);
            } else if (!res.ok && !res.error.empty()) {
                LOG_WARN("Failed persisting active workspace selection '{}': {}",
                         active_workspace_id_, res.error);
                SetAuthoringStatusNotice(
                        true, "Switched workspace, but failed saving active selection: " + res.error);
            }
        }
        return;
    }

    if (action == PendingWorkspaceAction::ResetCurrent) {
        active_workspace_conflict_ = {};
        pending_conflict_switch_target_id_.clear();
        workspace_conflict_error_.clear();
        open_workspace_conflict_modal_ = false;
        pending_save_error_switch_target_id_.clear();
        workspace_save_error_message_.clear();
        open_workspace_save_error_modal_ = false;
        ClearTransientLayoutStateForWorkspaceTransition();
        if (IsActiveWorkspaceCustom()) {
            workspace_manager_->RefreshWorkspaceFromDisk(active_workspace_id_);
            load_workspace_into_imgui(active_workspace_id_);
            SetAuthoringStatusNotice(false, "Reloaded saved layout '" + GetActiveWorkspaceDisplayName() + "'.");
        } else {
            if (workspace_persistence_enabled_) {
                workspace_manager_->ResetBuiltinWorkspaceToFactory(active_workspace_id_);
            }
            ImGui::ClearIniSettings();
            ApplyWorkspacePresetPanelVisibility(active_workspace_preset_);
            loaded_persisted_ini_this_workspace_ = false;
            factory_baseline_ini_sha256_.clear();
            factory_baseline_capture_countdown_ = 2;
            reset_layout_requested_ = true;
            initial_dock_layout_sanitized_ = false;
            request_scene_viewer_focus_ = true;
            SetAuthoringStatusNotice(false, "Reset layout '" + GetActiveWorkspaceDisplayName() + "' to factory default.");
        }
        return;
    }

    if (action == PendingWorkspaceAction::RestoreFactory) {
        active_workspace_conflict_ = {};
        pending_conflict_switch_target_id_.clear();
        workspace_conflict_error_.clear();
        open_workspace_conflict_modal_ = false;
        pending_save_error_switch_target_id_.clear();
        workspace_save_error_message_.clear();
        open_workspace_save_error_modal_ = false;
        ClearTransientLayoutStateForWorkspaceTransition();
        if (workspace_persistence_enabled_) {
            workspace_manager_->RestoreFactoryBuiltins();
        }
        dock_layout_locked_ = false;
        active_workspace_id_ = "default";
        active_workspace_preset_ = EditorWorkspacePreset::Default;
        ImGui::ClearIniSettings();
        ApplyWorkspacePresetPanelVisibility(EditorWorkspacePreset::Default);
        loaded_persisted_ini_this_workspace_ = false;
        factory_baseline_ini_sha256_.clear();
        factory_baseline_capture_countdown_ = 2;
        reset_layout_requested_ = true;
        initial_dock_layout_sanitized_ = false;
        request_scene_viewer_focus_ = true;
        SetAuthoringStatusNotice(
                false,
                "Restored built-in layouts to factory defaults (custom layouts preserved).");
        return;
    }
}

void Editor::EnsurePanelDockedForOpen(std::string_view canonical_id) {
    if (ImGui::GetCurrentContext() == nullptr) {
        return;
    }
    const ImGuiID dockspace_id = ComputeEditorDockspaceId();
    if (ImGui::DockBuilderGetNode(dockspace_id) == nullptr) {
        return;
    }
    const EditorDockSanitizeMode effective_mode =
            dock_layout_locked_ ? EditorDockSanitizeMode::Locked : dock_sanitize_mode_;
    const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(canonical_id);
    if (desc != nullptr) {
        EnsureRegisteredEditorPanelDocked(desc->id, dockspace_id, effective_mode);
    }
}

void Editor::ApplyWorkspacePreset(EditorWorkspacePreset preset) {
    const auto& spec = GetEditorWorkspaceLayoutSpec(preset);
    if (workspace_persistence_enabled_) {
        SwitchWorkspace(spec.id);
        return;
    }
    ClearTransientLayoutStateForWorkspaceTransition();
    active_workspace_preset_ = preset;
    active_workspace_id_ = spec.id;
    loaded_persisted_ini_this_workspace_ = false;
    factory_baseline_ini_sha256_.clear();
    factory_baseline_capture_countdown_ = 2;
    ApplyWorkspacePresetPanelVisibility(preset);
    reset_layout_requested_ = true;
    request_scene_viewer_focus_ = true;
    request_python_panel_focus_ = false;
    request_scene_bundle_panel_focus_ = false;
    request_asset_browser_panel_focus_ = false;
}

void Editor::ResetCurrentLayout() {
    if (workspace_persistence_enabled_) {
        pending_workspace_action_ = PendingWorkspaceAction::ResetCurrent;
        return;
    }
    ApplyWorkspacePreset(active_workspace_preset_);
}

void Editor::RestoreFactoryLayout() {
    if (workspace_persistence_enabled_) {
        pending_workspace_action_ = PendingWorkspaceAction::RestoreFactory;
        return;
    }
    dock_layout_locked_ = false;
    ApplyWorkspacePreset(EditorWorkspacePreset::Default);
}

Node* Editor::ResolveNodeByScenePath(Node* scene_root, const std::string& scene_path) {
    if (scene_root == nullptr) {
        return nullptr;
    }
    if (scene_path.empty() || scene_path == "." || scene_path == "/") {
        return scene_root;
    }
    const std::string root_name = scene_root->GetName();
    if (scene_path == root_name || scene_path == ("/" + root_name)) {
        return scene_root;
    }

    std::vector<std::string> segments;
    std::size_t pos = 0;
    while (pos < scene_path.size()) {
        while (pos < scene_path.size() && scene_path[pos] == '/') {
            ++pos;
        }
        if (pos >= scene_path.size()) {
            break;
        }
        const std::size_t next = scene_path.find('/', pos);
        if (next == std::string::npos) {
            segments.push_back(scene_path.substr(pos));
            break;
        }
        segments.push_back(scene_path.substr(pos, next - pos));
        pos = next + 1;
    }
    if (segments.empty()) {
        return scene_root;
    }

    // Build scene_root's ancestor name chain (e.g. ["root", "EditedScene", "Scene"]) so both
    // full SceneTree canonical paths ("/root/EditedScene/Scene/...") and scene-root-prefixed
    // paths ("/Scene/..." or "Scene/...") resolve cleanly to descendants of scene_root.
    std::vector<std::string> root_ancestors;
    for (const Node* n = scene_root; n != nullptr; n = n->GetParent()) {
        root_ancestors.push_back(n->GetName());
    }
    std::reverse(root_ancestors.begin(), root_ancestors.end());

    auto walk_from_root = [&](std::size_t start_idx) -> Node* {
        Node* cur = scene_root;
        for (std::size_t i = start_idx; i < segments.size(); ++i) {
            Node* found = nullptr;
            for (std::size_t c = 0; c < cur->GetChildCount(); ++c) {
                Node* child = cur->GetChild(static_cast<int>(c));
                if (child != nullptr && child->GetName() == segments[i]) {
                    found = child;
                    break;
                }
            }
            if (found == nullptr) {
                return nullptr;
            }
            cur = found;
        }
        return cur;
    };

    // 1. Exact full ancestor chain match (e.g. "/root/EditedScene/Scene/Child").
    if (segments.size() >= root_ancestors.size() &&
        std::equal(root_ancestors.begin(), root_ancestors.end(), segments.begin())) {
        if (Node* resolved = walk_from_root(root_ancestors.size()); resolved != nullptr) {
            return resolved;
        }
    }
    // 2. Leading root-name match (e.g. "/Scene/Child" or "Scene/Child").
    if (segments.front() == root_name) {
        if (Node* resolved = walk_from_root(1); resolved != nullptr) {
            return resolved;
        }
    }
    // 3. Direct relative path under scene_root (e.g. "Child/Sub" or "/Child/Sub").
    if (Node* resolved = walk_from_root(0); resolved != nullptr) {
        return resolved;
    }

    if (scene_path.front() != '/') {
        if (Node* resolved = scene_root->GetNodeOrNull(NodePath(scene_path)); resolved != nullptr) {
            return resolved;
        }
    }
    return nullptr;
}

void Editor::SetDirtyAssetProvider(EditorDirtyAssetProvider provider) {
    g_dirty_asset_provider = std::move(provider);
}

void Editor::RecordLoadedDependencyDiskState() {
    loaded_dependency_disk_state_.clear();
    Node* root = GetEditedSceneRoot();
    if (root == nullptr) {
        return;
    }
    std::unordered_set<std::string> ref_paths;
    std::string err;
    PackedScene::CollectReferencedScenePaths(root, &ref_paths, &err);
    if (!current_scene_path_.empty()) {
        PackedScene::CollectReferencedScenePaths(current_scene_path_, &ref_paths, &err);
    }

    const std::string current_abs =
            !current_scene_path_.empty() ? ResolveAbsoluteResourcePath(current_scene_path_) : std::string();
    for (const std::string& abs_path : ref_paths) {
        if (abs_path.empty() || abs_path == current_abs) {
            continue;
        }
        std::error_code ec;
        const std::filesystem::path fs_path(abs_path);
        if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
            continue;
        }
        const std::uintmax_t sz = std::filesystem::file_size(fs_path, ec);
        if (ec) {
            continue;
        }
        const auto mtime = std::filesystem::last_write_time(fs_path, ec);
        if (ec) {
            continue;
        }
        std::string norm = abs_path;
        if (ProjectSettings::HasInstance()) {
            norm = ProjectSettings::GetInstance()->LocalizePath(abs_path);
        }
        loaded_dependency_disk_state_[abs_path] = LoadedDependencyDiskFingerprint{std::move(norm), sz, mtime};
    }
}

EditorExportDirtyState Editor::InspectExportDirtyDependencies() const {
    EditorExportDirtyState state;
    state.root_scene_unsaved = !HasCurrentScenePath();
    state.root_scene_dirty = IsSceneDirty();

    if (state.root_scene_unsaved) {
        state.entries.push_back(EditorDirtyDependencyEntry{
                "root_scene",
                "[unsaved]",
                "Current scene has never been saved to a .jscn file. Save Scene As... before exporting.",
                /*can_auto_save=*/false,
                /*blocks_export=*/true});
    } else if (state.root_scene_dirty) {
        state.entries.push_back(EditorDirtyDependencyEntry{
                "root_scene",
                current_scene_path_,
                "Current scene has unsaved in-memory edits.",
                /*can_auto_save=*/true,
                /*blocks_export=*/true});
    }

    std::unordered_set<std::string> referenced_abs_paths;
    std::string scan_err;
    if (Node* root = GetEditedSceneRoot(); root != nullptr) {
        PackedScene::CollectReferencedScenePaths(root, &referenced_abs_paths, &scan_err);
    }
    if (!current_scene_path_.empty()) {
        PackedScene::CollectReferencedScenePaths(current_scene_path_, &referenced_abs_paths, &scan_err);
    }

    std::vector<std::string> candidate_asset_paths;
    std::unordered_set<std::string> seen_norm_paths;
    const std::string current_norm =
            (!current_scene_path_.empty() && ProjectSettings::HasInstance())
                    ? ProjectSettings::GetInstance()->LocalizePath(current_scene_path_)
                    : current_scene_path_;
    const std::string current_abs =
            !current_scene_path_.empty() ? ResolveAbsoluteResourcePath(current_scene_path_) : std::string();

    auto register_candidate = [&](const std::string& raw_path) {
        if (raw_path.empty()) {
            return;
        }
        std::string norm = raw_path;
        if (ProjectSettings::HasInstance()) {
            norm = ProjectSettings::GetInstance()->LocalizePath(raw_path);
        }
        if (norm == current_norm || raw_path == current_abs) {
            return;
        }
        if (seen_norm_paths.insert(norm).second) {
            candidate_asset_paths.push_back(std::move(norm));
        }
    };

    for (const std::string& abs_path : referenced_abs_paths) {
        register_candidate(abs_path);
    }
    if (!current_scene_path_.empty()) {
        SceneDependencyClosure closure;
        if (ReadOnlySceneExtractor::CollectSceneDependencyClosure(current_scene_path_, &closure)) {
            for (const auto& s : closure.referenced_scenes) {
                register_candidate(s.path);
            }
            for (const auto& r : closure.referenced_resources) {
                register_candidate(r.path);
            }
        }
    }
    std::sort(candidate_asset_paths.begin(), candidate_asset_paths.end());

    // 1. Check registered open-document / sub-scene dirty provider for any referenced sub-scene or resource.
    if (g_dirty_asset_provider.inspect_dirty_asset) {
        for (const std::string& asset_path : candidate_asset_paths) {
            std::string kind = "sub_scene";
            std::string reason;
            bool can_auto_save = static_cast<bool>(g_dirty_asset_provider.save_dirty_asset);
            if (g_dirty_asset_provider.inspect_dirty_asset(asset_path, &kind, &reason, &can_auto_save)) {
                state.entries.push_back(EditorDirtyDependencyEntry{
                        kind.empty() ? "sub_scene" : kind,
                        asset_path,
                        reason.empty() ? ("Open referenced asset '" + asset_path + "' has unsaved edits.") : reason,
                        can_auto_save && static_cast<bool>(g_dirty_asset_provider.save_dirty_asset),
                        /*blocks_export=*/true});
            }
        }
    }

    // 2. Check PythonPanel for unsaved edits to any script referenced by the active scene tree.
    if (python_panel_ != nullptr && python_panel_->IsScriptDirty() && !python_panel_->GetScriptLocalPath().empty()) {
        std::unordered_set<std::string> scene_scripts;
        CollectReferencedScriptPathsFromTree(GetEditedSceneRoot(), &scene_scripts);
        const std::string dirty_script = python_panel_->GetScriptLocalPath();
        if (scene_scripts.contains(dirty_script)) {
            state.entries.push_back(EditorDirtyDependencyEntry{
                    "script",
                    dirty_script,
                    "Referenced Python script has unsaved edits in the Python panel.",
                    /*can_auto_save=*/true,
                    /*blocks_export=*/true});
        }
    }

    // 3. Detect referenced sub-scenes modified on disk since this scene was opened/saved.
    std::vector<std::string> sorted_drift_keys;
    for (const auto& [abs_path, fp] : loaded_dependency_disk_state_) {
        std::error_code ec;
        const std::filesystem::path fs_path(abs_path);
        if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
            sorted_drift_keys.push_back(abs_path);
            continue;
        }
        const std::uintmax_t sz = std::filesystem::file_size(fs_path, ec);
        const auto mtime = !ec ? std::filesystem::last_write_time(fs_path, ec)
                               : std::filesystem::file_time_type{};
        if (ec || sz != fp.file_size || mtime != fp.last_write_time) {
            sorted_drift_keys.push_back(abs_path);
        }
    }
    std::sort(sorted_drift_keys.begin(), sorted_drift_keys.end());
    for (const std::string& abs_path : sorted_drift_keys) {
        const auto& fp = loaded_dependency_disk_state_.at(abs_path);
        state.entries.push_back(EditorDirtyDependencyEntry{
                "external_disk_drift",
                fp.normalized_path,
                "Referenced sub-scene changed on disk since this scene was opened; formal export will use the on-disk file.",
                /*can_auto_save=*/false,
                /*blocks_export=*/false});
    }

    return state;
}

bool Editor::SaveDirtyExportDependencies(std::string* out_error) {
    auto fail = [&](std::string msg) {
        if (out_error != nullptr) {
            *out_error = std::move(msg);
        }
        return false;
    };

    const EditorExportDirtyState initial = InspectExportDirtyDependencies();
    if (!initial.HasBlockingDirtyAssets()) {
        return true;
    }
    if (!initial.CanAutoSaveAllBlocking()) {
        std::string blocking;
        for (const auto& e : initial.entries) {
            if (e.blocks_export && !e.can_auto_save) {
                if (!blocking.empty()) blocking += ", ";
                blocking += e.path;
            }
        }
        return fail("Cannot auto-save all dirty export dependencies; please save manually first: " + blocking);
    }

    for (const auto& entry : initial.entries) {
        if (!entry.blocks_export || entry.kind == "root_scene" || entry.kind == "script") {
            continue;
        }
        if (!g_dirty_asset_provider.save_dirty_asset) {
            return fail("No save handler registered for dirty referenced asset '" + entry.path + "'.");
        }
        std::string asset_err;
        if (!g_dirty_asset_provider.save_dirty_asset(entry.path, &asset_err)) {
            return fail("Failed to save referenced asset '" + entry.path + "': " +
                        (asset_err.empty() ? "save failed" : asset_err));
        }
    }

    for (const auto& entry : initial.entries) {
        if (entry.blocks_export && entry.kind == "script" && python_panel_ != nullptr) {
            if (!python_panel_->SaveScript()) {
                return fail("Failed to save dirty referenced Python script '" + entry.path + "'.");
            }
        }
    }

    if (initial.root_scene_dirty) {
        if (!SaveCurrentScene()) {
            return fail("Failed to save current scene '" + current_scene_path_ + "'.");
        }
    }

    const EditorExportDirtyState after = InspectExportDirtyDependencies();
    if (after.HasBlockingDirtyAssets()) {
        std::string remaining;
        for (const auto& e : after.entries) {
            if (e.blocks_export) {
                if (!remaining.empty()) remaining += ", ";
                remaining += e.path;
            }
        }
        return fail("Unsaved dependencies remain after save attempt: " + remaining);
    }
    return true;
}

EditorSceneValidationResult Editor::ValidateEditedScene(
        const EditorSceneValidationOptions& options) const {
    EditorSceneValidationResult result;
    result.source = options.source;
    result.scene_was_dirty = IsSceneDirty();
    result.has_saved_scene_path = HasCurrentScenePath();
    result.dirty_state = InspectExportDirtyDependencies();

    if (options.source == SceneBundleValidationSource::SavedScene) {
        if (!HasCurrentScenePath()) {
            result.executed = false;
            result.report.ok = false;
            result.report.error_code = ReadOnlySceneExportErrorCode::InvalidArgument;
            result.report.error = "Cannot validate Saved Scene: current scene has not been saved to a .jscn file.";
            result.report.build_real_precision = ReadOnlySceneExtractor::GetBuildRealPrecision();
            result.report.allow_f32_preview = !ReadOnlySceneExtractor::IsDoublePrecisionBuild();
            return result;
        }
        result.executed = true;
        result.report = SceneBundleWorkflow::ValidateSceneFromPath(current_scene_path_, options.export_options);
        return result;
    }

    result.source = SceneBundleValidationSource::LiveScene;
    Node* root = GetEditedSceneRoot();
    if (root == nullptr) {
        result.executed = false;
        result.report.ok = false;
        result.report.error_code = ReadOnlySceneExportErrorCode::InvalidArgument;
        result.report.error = "Cannot validate Live Scene: edited scene root is null.";
        result.report.build_real_precision = ReadOnlySceneExtractor::GetBuildRealPrecision();
        result.report.allow_f32_preview = !ReadOnlySceneExtractor::IsDoublePrecisionBuild();
        return result;
    }
    result.executed = true;
    result.report = SceneBundleWorkflow::ValidateSceneFromNode(root, current_scene_path_, options.export_options);
    return result;
}

bool Editor::ExtractCandidateDescriptorSnapshot(
        SceneBundleValidationSource preferred_source,
        const ReadOnlySceneExportOptions& options,
        SceneBundleDescriptorSnapshot* out_snapshot,
        SceneBundleValidationSource* out_actual_source,
        std::string* out_error) const {
    auto fail = [&](std::string msg) {
        if (out_error != nullptr) {
            *out_error = std::move(msg);
        }
        return false;
    };

    const EditorExportDirtyState dirty = InspectExportDirtyDependencies();
    SceneBundleValidationSource actual = preferred_source;
    if (actual == SceneBundleValidationSource::None || actual == SceneBundleValidationSource::ExportedBundle) {
        actual = (!dirty.HasBlockingDirtyAssets() && HasCurrentScenePath())
                         ? SceneBundleValidationSource::SavedScene
                         : SceneBundleValidationSource::LiveScene;
    }
    if (actual == SceneBundleValidationSource::SavedScene && !HasCurrentScenePath()) {
        actual = SceneBundleValidationSource::LiveScene;
    }

    ReadOnlySceneExportOptions preview_options = options;
    preview_options.check_initial_self_contacts = false;
    preview_options.fail_on_initial_self_contact = false;

    ReadOnlySceneExportResult extracted;
    std::string label;
    if (actual == SceneBundleValidationSource::SavedScene) {
        extracted = ReadOnlySceneExtractor::LoadAndExtractFromPath(current_scene_path_, preview_options);
        label = "Saved Scene (" + current_scene_path_ + ")";
    } else {
        Node* root = GetEditedSceneRoot();
        if (root == nullptr) {
            return fail("Edited scene root is null.");
        }
        extracted = ReadOnlySceneExtractor::Extract(root, current_scene_path_, preview_options);
        if (extracted.ok && HasCurrentScenePath()) {
            const std::filesystem::path fs_path = ResolveAbsoluteResourcePath(current_scene_path_);
            std::error_code ec;
            if (std::filesystem::is_regular_file(fs_path, ec) && !ec) {
                ReadOnlySceneExtractor::PopulateOnDiskDependencyProvenance(current_scene_path_, &extracted);
            }
        }
        label = HasCurrentScenePath() ? ("Live Scene Draft (" + current_scene_path_ + ")")
                                      : "Live Scene Draft ([unsaved])";
    }
    if (!extracted.ok) {
        return fail(extracted.error.empty() ? ToString(extracted.error_code) : extracted.error);
    }

    Json desc_json = ReadOnlySceneExtractor::ToJson(extracted.descriptor);
    const std::string desc_text = desc_json.dump(2) + "\n";
    if (out_snapshot != nullptr) {
        out_snapshot->label = std::move(label);
        out_snapshot->descriptor_sha256 = ReadOnlySceneExtractor::ComputeSha256Hex(desc_text);
        out_snapshot->descriptor_json = std::move(desc_json);
        out_snapshot->build_real_precision = extracted.descriptor.provenance.build_real_precision;
        out_snapshot->allow_f32_preview = extracted.descriptor.provenance.allow_f32_preview;
        out_snapshot->source_scene_path = extracted.descriptor.provenance.source_scene_path;
        out_snapshot->has_compiled_mujoco_artifact = extracted.descriptor.compiled_physics_artifact.has_value();
    }
    if (out_actual_source != nullptr) {
        *out_actual_source = actual;
    }
    return true;
}

EditorPreOverwriteDiffResult Editor::PreviewOverwriteSceneBundleDiff(
        const std::string& target_bundle_dir,
        const ReadOnlySceneExportOptions& export_options,
        bool allow_f32_existing_bundle) const {
    EditorPreOverwriteDiffResult result;
    result.target_bundle_dir = target_bundle_dir;

    std::error_code ec;
    result.target_exists = !target_bundle_dir.empty() && std::filesystem::exists(target_bundle_dir, ec) && !ec;
    if (!result.target_exists) {
        result.error_code = "missing_target";
        result.error = "Target directory does not exist yet; nothing will be overwritten.";
        return result;
    }

    SceneBundleVerifyOptions verify_opts;
    verify_opts.require_double_precision = !allow_f32_existing_bundle && export_options.require_double_precision;
    verify_opts.verify_sha256 = true;

    SceneBundleDescriptorSnapshot before_snap;
    if (!SceneBundleWorkflow::CaptureVerifiedBundleSnapshot(
                target_bundle_dir, verify_opts, &before_snap, &result.existing_bundle_verify)) {
        result.target_is_verified_bundle = false;
        result.error_code = result.existing_bundle_verify.error_code;
        result.error = result.existing_bundle_verify.error;
        return result;
    }
    result.target_is_verified_bundle = true;
    result.existing_source_scene_path = before_snap.source_scene_path;

    SceneBundleDescriptorSnapshot candidate_snap;
    std::string extract_err;
    if (!ExtractCandidateDescriptorSnapshot(
                SceneBundleValidationSource::None,
                export_options,
                &candidate_snap,
                &result.candidate_source,
                &extract_err)) {
        result.error_code = "validation_error";
        result.error = "Failed to extract candidate scene for overwrite preview: " + extract_err;
        return result;
    }
    result.candidate_source_scene_path = candidate_snap.source_scene_path;
    result.cross_source_scene_overwrite =
            (before_snap.source_scene_path != candidate_snap.source_scene_path) &&
            !(before_snap.source_scene_path.empty() && candidate_snap.source_scene_path.empty());

    SceneBundleDiffOptions diff_opts;
    diff_opts.require_double_precision = !allow_f32_existing_bundle && export_options.require_double_precision;
    result.diff_report = SceneBundleWorkflow::DiffSceneDescriptorSnapshots(before_snap, candidate_snap, diff_opts);
    if (!result.diff_report.ok) {
        result.error_code = result.diff_report.error_code;
        result.error = result.diff_report.error;
        return result;
    }
    result.highlights = SceneBundleWorkflow::SummarizeDiffHighlights(result.diff_report);
    result.ok = true;
    result.error_code = "ok";
    return result;
}

bool Editor::PrepareSceneBundleDiskExportJob(
        const EditorSceneBundleExportOptions& options,
        SceneBundleExportDiskJob* out_job,
        EditorSceneBundleExportResult* out_early_failure) {
    EditorSceneBundleExportResult result;
    result.dirty_state = InspectExportDirtyDependencies();

    auto fail = [&](std::string code, std::string msg) -> bool {
        result.ok = false;
        result.bundle_written = false;
        result.outcome = EditorSceneBundleExportOutcome::Failed;
        result.error_code = std::move(code);
        result.error = std::move(msg);
        if (out_early_failure != nullptr) {
            *out_early_failure = std::move(result);
        }
        return false;
    };

    if (out_job == nullptr) {
        return fail("invalid_argument", "Disk export job output pointer must not be null.");
    }

    if (IsPlayActiveOrResetPending() ||
        (trajectory_execution_session_ != nullptr &&
         (trajectory_execution_session_->IsInitializing() ||
          trajectory_execution_session_->GetState() == TrajectoryExecutionState::Executing ||
          trajectory_execution_session_->GetState() == TrajectoryExecutionState::HoldingGoal))) {
        result.blocked_by_play_mode = true;
        return fail("play_mode_active",
                    "Cannot export Scene Bundle while Scene Play or trajectory execution is active. Stop simulation first.");
    }

    if (options.export_options.require_double_precision && !ReadOnlySceneExtractor::IsDoublePrecisionBuild()) {
        result.blocked_by_precision = true;
        return fail("precision_mismatch",
                    "Production Scene Bundle export requires a double-precision (f64) Gobot build "
                    "(GOB_REAL_T_IS_DOUBLE=ON). Explicitly opt in to f32 preview export or use the f64 CLI.");
    }

    if (options.output_dir.empty()) {
        return fail("invalid_argument", "Output Scene Bundle directory must not be empty.");
    }

    if (result.dirty_state.HasBlockingDirtyAssets()) {
        if (!options.save_dirty_dependencies_before_export) {
            result.blocked_by_dirty_scene = true;
            std::string paths;
            for (const auto& entry : result.dirty_state.entries) {
                if (entry.blocks_export) {
                    if (!paths.empty()) paths += ", ";
                    paths += entry.path;
                }
            }
            return fail("dirty_scene",
                        "Formal Scene Bundle export requires a clean saved scene and clean referenced assets. "
                        "Unsaved item(s): " + paths);
        }
        std::string save_err;
        if (!SaveDirtyExportDependencies(&save_err)) {
            result.blocked_by_dirty_scene = true;
            result.dirty_state = InspectExportDirtyDependencies();
            return fail("dirty_scene_save_failed", save_err);
        }
        result.dirty_state = InspectExportDirtyDependencies();
    }

    if (!HasCurrentScenePath()) {
        result.blocked_by_dirty_scene = true;
        return fail("unsaved_scene", "Current scene has no saved .jscn path.");
    }

    // Load & extract on the Editor main thread because ResourceLoader/PackedScene instantiation
    // touches non-thread-safe RenderServer storage and ResourceLoader registry. Transitive SHA-256
    // dependency hashing, pre-overwrite snapshot checks, bundle staging/publishing, post-export
    // verification, and semantic diffing all run off-thread via ExecuteSceneBundleDiskExportJob.
    ReadOnlySceneExportResult extracted =
            ReadOnlySceneExtractor::LoadAndExtractFromPathCore(current_scene_path_, options.export_options);
    if (!extracted.ok) {
        result.export_report.ok = false;
        result.export_report.error_code = extracted.error_code;
        result.export_report.error = extracted.error;
        result.export_report.output_dir = options.output_dir;
        result.export_report.initial_self_contact_check = extracted.initial_self_contact_check;
        result.export_report.extracted = extracted;
        return fail(ToString(extracted.error_code),
                    extracted.error.empty() ? "Scene Bundle extraction failed." : extracted.error);
    }

    SceneBundleExportDiskJob job;
    if (ProjectSettings::HasInstance()) {
        job.project_dir = ProjectSettings::GetInstance()->GetProjectPath();
    }
    job.source_scene_path = current_scene_path_;
    job.output_dir = options.output_dir;
    job.export_options = options.export_options;
    job.write_options = options.write_options;
    job.allow_cross_source_scene_overwrite = options.allow_cross_source_scene_overwrite;
    job.verify_after_export = options.verify_after_export;
    job.diff_previous_bundle_on_overwrite = options.diff_previous_bundle_on_overwrite;
    job.dependency_provenance_populated = false;
    job.extracted = std::move(extracted);
    job.dirty_state = std::move(result.dirty_state);
    *out_job = std::move(job);
    return true;
}

void Editor::FinalizeBundleExportMainThread(const EditorSceneBundleExportResult& result) {
    if (!result.bundle_written) {
        return;
    }
    if (resource_panel_ != nullptr) {
        resource_panel_->Refresh();
    }
    RecordLoadedDependencyDiskState();
    if (result.ok) {
        LOG_INFO("Exported and verified Scene Bundle: '{}' -> '{}' (sha256={})",
                 result.export_report.source_scene_path,
                 result.export_report.output_dir,
                 result.export_report.descriptor_sha256);
    } else if (result.outcome == EditorSceneBundleExportOutcome::ExportedButStale) {
        LOG_WARN("Exported Scene Bundle '{}' -> '{}', but post-export verification reported STALE: {}",
                 result.export_report.source_scene_path,
                 result.export_report.output_dir,
                 result.error);
    } else {
        LOG_ERROR("Exported Scene Bundle '{}' -> '{}', but post-export verification FAILED: {}",
                  result.export_report.source_scene_path,
                  result.export_report.output_dir,
                  result.error);
    }
}

EditorSceneBundleExportResult Editor::ExportEditedSceneBundle(
        const EditorSceneBundleExportOptions& options) {
    SceneBundleExportDiskJob disk_job;
    EditorSceneBundleExportResult early_failure;
    if (!PrepareSceneBundleDiskExportJob(options, &disk_job, &early_failure)) {
        return early_failure;
    }
    EditorSceneBundleExportResult result = ExecuteSceneBundleDiskExportJob(std::move(disk_job));
    FinalizeBundleExportMainThread(result);
    return result;
}

SceneBundleVerifyReport Editor::VerifySceneBundleAtPath(
        const std::string& bundle_dir,
        bool require_double_precision,
        bool against_current_project) const {
    SceneBundleVerifyOptions opts;
    opts.require_double_precision = require_double_precision;
    opts.verify_sha256 = true;
    if (against_current_project && ProjectSettings::HasInstance()) {
        const std::string proj = ProjectSettings::GetInstance()->GetProjectPath();
        if (!proj.empty()) {
            opts.against_project_dir = proj;
        }
    }
    return SceneBundleWorkflow::VerifySceneBundle(bundle_dir, opts);
}

SceneBundleDiffReport Editor::DiffSceneBundlesAtPath(
        const std::string& before_dir,
        const std::string& after_dir,
        bool require_double_precision) const {
    SceneBundleDiffOptions opts;
    opts.require_double_precision = require_double_precision;
    return SceneBundleWorkflow::DiffSceneBundles(before_dir, after_dir, opts);
}

std::string Editor::FormatCliExportCommand(
        const std::string& output_dir,
        const ReadOnlySceneExportOptions& export_options,
        const ReadOnlySceneBundleWriteOptions& write_options,
        bool force_production_f64) const {
    std::string project_dir = "<project_dir>";
    if (ProjectSettings::HasInstance() && !ProjectSettings::GetInstance()->GetProjectPath().empty()) {
        project_dir = ProjectSettings::GetInstance()->GetProjectPath();
    }
    const std::string scene_arg = HasCurrentScenePath() ? current_scene_path_ : "<scene.jscn>";
    const std::string out_arg = !output_dir.empty() ? output_dir : "<bundle_output_dir>";

    std::ostringstream cmd;
    cmd << "gobot_scene_export export"
        << " --project " << QuoteShellArg(project_dir)
        << " --scene " << QuoteShellArg(scene_arg)
        << " --out " << QuoteShellArg(out_arg);
    if (export_options.include_compiled_mujoco_artifact) {
        cmd << " --with-mujoco-artifact";
    }
    if (export_options.require_authored_stable_ids) {
        cmd << " --require-authored-stable-ids";
    }
    if (export_options.fail_on_compile_warnings) {
        cmd << " --fail-on-warnings";
    }
    if (write_options.overwrite_existing) {
        cmd << " --overwrite";
    }
    if (!force_production_f64 && !export_options.require_double_precision) {
        cmd << " --allow-f32";
    }
    return cmd.str();
}

void Editor::OpenExportSceneBundleDirDialog() {
    OpenSceneFileDialog(SceneFileDialogMode::ExportSceneBundleDir);
}

void Editor::OpenVerifySceneBundleDirDialog() {
    OpenSceneFileDialog(SceneFileDialogMode::VerifySceneBundleDir);
}

void Editor::OpenDiffBaselineBundleDirDialog() {
    OpenSceneFileDialog(SceneFileDialogMode::DiffBaselineBundleDir);
}

void Editor::OpenDiffTargetBundleDirDialog() {
    OpenSceneFileDialog(SceneFileDialogMode::DiffTargetBundleDir);
}

void Editor::MarkSceneDirty() {
    LOG_ERROR("Editor::MarkSceneDirty() is not a mutation API. Use SceneCommand through EngineContext.");
}

void Editor::ClearSceneDirty() {
    if (engine_context_ != nullptr) {
        engine_context_->MarkSceneClean();
        scene_dirty_ = engine_context_->IsSceneDirty();
        return;
    }
    ++scene_change_version_;
    scene_dirty_ = false;
}

bool Editor::IsSceneDirty() const {
    return engine_context_ != nullptr ? engine_context_->IsSceneDirty() : scene_dirty_;
}

std::uint64_t Editor::GetSceneChangeVersion() const {
    return engine_context_ != nullptr ? engine_context_->GetSceneCommandVersion() : scene_change_version_;
}

std::string Editor::GetSceneDisplayName() const {
    return HasCurrentScenePath() ? FileStemOrFilename(current_scene_path_) : "[unsaved]";
}

std::string Editor::GetSceneViewTitle() const {
    std::string title = GetSceneDisplayName();
    if (IsSceneDirty()) {
        title += "(*)";
    }
    return title;
}

bool Editor::SelectRuntimePoseControl() {
    std::vector<Node*> controls;
    const auto visit = [&](auto&& self, Node* node) -> void {
        if (!node) return;
        if (engine_context_->HasRuntimePoseTarget(node->GetInstanceId())) controls.push_back(node);
        for (int i=0; i<node->GetChildCount(); ++i) self(self,node->GetChild(i));
    };
    visit(visit,scene_play_session_->GetRuntimeRoot());
    if (controls.size()==1) {
        SetSelected(controls.front());
        node3d_editor_->SetImGuizmoOperation(ImGuizmo::TRANSLATE);
        return true;
    }
    return false;
}

void Editor::ClearPanelNodeReferences() {
    CancelPendingLossyReplace();
    if (inspector_panel_ != nullptr) {
        inspector_panel_->ClearInspectedNodes();
    }
    if (node3d_editor_ != nullptr) {
        node3d_editor_->ClearInteractionState(engine_context_);
    }
    if (scene_editor_panel_ != nullptr) {
        scene_editor_panel_->ClearTransientNodeReferences();
    }
    if (motion_planning_session_ != nullptr) {
        const ObjectID pinned = motion_planning_session_->GetPinnedRobotId();
        if (pinned.IsValid()) {
            Node* edited_root = GetEditedSceneRoot();
            auto* pinned_robot = Object::PointerCastTo<Robot3D>(ObjectDB::GetInstance(pinned));
            const bool belongs_to_edited =
                    pinned_robot != nullptr &&
                    !pinned_robot->IsDeletedInUndo() &&
                    edited_root != nullptr &&
                    (pinned_robot == edited_root || edited_root->IsAncestorOf(pinned_robot));
            if (!belongs_to_edited) {
                motion_planning_session_->SetPinnedRobotId(ObjectID{});
            }
        }
    }
    if (auto* input = Input::GetInstanceOrNull()) {
        input->SetControlFocus(false);
    }
}

void Editor::SanitizeSelectionForEditedScene() {
    Node* edited_root = GetEditedSceneRoot();
    std::vector<ObjectID> sanitized;
    sanitized.reserve(selected_ids_.size());
    std::unordered_set<ObjectID> seen;
    for (const ObjectID id : selected_ids_) {
        if (id.IsNull() || !seen.insert(id).second) {
            continue;
        }
        auto* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id));
        if (node == nullptr || node->IsDeletedInUndo()) {
            continue;
        }
        if (edited_root != nullptr && node != edited_root && !edited_root->IsAncestorOf(node)) {
            continue;
        }
        sanitized.push_back(id);
    }
    selected_ids_ = std::move(sanitized);
}

void Editor::HandleRuntimeSceneWillDestroy() {
    ClearPanelNodeReferences();
    if (handling_play_transition_ || pending_deferred_play_reset_) {
        return;
    }

    Node* edited_root = GetEditedSceneRoot();
    Node* runtime_root = scene_play_session_ != nullptr ? scene_play_session_->GetRuntimeRoot() : nullptr;
    std::vector<Node*> mapped_edited_nodes;
    bool saw_non_edited_selection = false;
    for (const ObjectID id : selected_ids_) {
        auto* node = id.IsValid() ? Object::PointerCastTo<Node>(ObjectDB::GetInstance(id)) : nullptr;
        if (node != nullptr && runtime_root != nullptr &&
            (node == runtime_root || runtime_root->IsAncestorOf(node))) {
            saw_non_edited_selection = true;
            if (Node* mapped = MapNodeBetweenTrees(runtime_root, node, edited_root)) {
                mapped_edited_nodes.push_back(mapped);
            }
        } else if (node == nullptr || node->IsDeletedInUndo() ||
                   (edited_root != nullptr && node != edited_root && !edited_root->IsAncestorOf(node))) {
            saw_non_edited_selection = true;
        } else {
            mapped_edited_nodes.push_back(node);
        }
    }

    if (saw_non_edited_selection) {
        if (mapped_edited_nodes.empty() && edited_root != nullptr) {
            mapped_edited_nodes.push_back(edited_root);
        }
        SetSelectedNodes(mapped_edited_nodes,
                         mapped_edited_nodes.empty() ? nullptr : mapped_edited_nodes.back());
    }
    SanitizeSelectionForEditedScene();
}

void Editor::SyncSelectionAfterCallbackLifecycleChange(ObjectID before_runtime_root_id) {
    if (scene_play_session_ == nullptr) {
        return;
    }
    if (pending_deferred_play_reset_) {
        ClearPanelNodeReferences();
        return;
    }
    if (!scene_play_session_->IsRunning()) {
        if (SimulationServer::HasInstance()) {
            SimulationServer* simulation = SimulationServer::GetInstance();
            if (!simulation->HasActiveSession() ||
                (before_runtime_root_id.IsValid() &&
                 simulation->GetSceneRoot() != nullptr &&
                 simulation->GetSceneRoot()->GetInstanceId() == before_runtime_root_id)) {
                simulation->SetPaused(true);
                simulation->SetSyncSceneOnFixedStep(true);
            }
        }
        ClearPanelNodeReferences();
        SanitizeSelectionForEditedScene();
        return;
    }

    Node* after_runtime_root = scene_play_session_->GetRuntimeRoot();
    const ObjectID after_runtime_root_id =
            after_runtime_root != nullptr ? after_runtime_root->GetInstanceId() : ObjectID{};
    if (after_runtime_root != nullptr && after_runtime_root_id != before_runtime_root_id) {
        ClearPanelNodeReferences();
        Node* edited_root = GetEditedSceneRoot();
        std::vector<Node*> mapped_nodes;
        for (const ObjectID id : selected_ids_) {
            auto* node = id.IsValid() ? Object::PointerCastTo<Node>(ObjectDB::GetInstance(id)) : nullptr;
            if (node == nullptr || node->IsDeletedInUndo()) {
                continue;
            }
            if (node == after_runtime_root || after_runtime_root->IsAncestorOf(node)) {
                mapped_nodes.push_back(node);
            } else if (Node* mapped = MapNodeBetweenTrees(edited_root, node, after_runtime_root)) {
                mapped_nodes.push_back(mapped);
            }
        }
        SetSelectedNodes(mapped_nodes, mapped_nodes.empty() ? nullptr : mapped_nodes.back());
    }
}

void Editor::RestoreSelectionAfterResetFailure(
        const std::vector<std::optional<NodePath>>& previous_relative_paths) {
    if (SimulationServer::HasInstance()) {
        SimulationServer* simulation = SimulationServer::GetInstance();
        simulation->SetPaused(true);
        simulation->SetSyncSceneOnFixedStep(true);
    }
    ClearPanelNodeReferences();
    Node* edited_root = GetEditedSceneRoot();
    std::vector<Node*> restored_nodes;
    for (const auto& rel : previous_relative_paths) {
        if (Node* fallback = ResolveRelativeNode(edited_root, rel)) {
            restored_nodes.push_back(fallback);
        }
    }
    if (restored_nodes.empty() && edited_root != nullptr) {
        restored_nodes.push_back(edited_root);
    }
    SetSelectedNodes(restored_nodes, restored_nodes.empty() ? nullptr : restored_nodes.back());
    SanitizeSelectionForEditedScene();
}

bool Editor::CompletePostResetSetup(
        const std::vector<std::optional<NodePath>>& previous_relative_paths,
        bool restore_paused) {
    Node* runtime_root = scene_play_session_ != nullptr ? scene_play_session_->GetRuntimeRoot() : nullptr;
    if (runtime_root == nullptr) {
        RestoreSelectionAfterResetFailure(previous_relative_paths);
        return false;
    }
    if (!SelectRuntimePoseControl()) {
        std::vector<Node*> mapped_nodes;
        for (const auto& rel : previous_relative_paths) {
            if (Node* resolved = ResolveRelativeNode(runtime_root, rel)) {
                mapped_nodes.push_back(resolved);
            }
        }
        SetSelectedNodes(mapped_nodes, mapped_nodes.empty() ? nullptr : mapped_nodes.back());
    }
    if (SimulationServer::HasInstance()) {
        SimulationServer* simulation = SimulationServer::GetInstance();
        if (simulation->HasExternalSession()) {
            if (simulation->GetSceneRoot() != runtime_root) {
                StopScenePlaySession();
                simulation->SetPaused(true);
                RequestPlayError("External simulation session registered a different runtime scene.");
                return false;
            }
            simulation->SetSyncSceneOnFixedStep(false);
        } else {
            simulation->ClearWorld();
            simulation->SetSyncSceneOnFixedStep(false);
            if (!simulation->BuildWorldFromScene(runtime_root)) {
                const std::string error = simulation->GetLastError();
                StopScenePlaySession();
                simulation->SetPaused(true);
                RequestPlayError(error.empty() ? "Failed to build the runtime physics world." : error);
                return false;
            }
            EnableRuntimeRobotMotion(runtime_root);
        }
        simulation->SetPaused(restore_paused);
        if (ShouldSyncRuntimeSceneOnTransition(simulation) &&
            !SyncRuntimeSceneFromSimulation()) {
            return false;
        }
    }
    if (auto* input = Input::GetInstanceOrNull()) {
        input->SetControlFocus(true);
    }
    return true;
}

void Editor::AcquirePendingResetPlayLock() {
    if (engine_context_ != nullptr && !pending_reset_play_lock_) {
        engine_context_->AcquireScenePlayLock();
        pending_reset_play_lock_ = true;
    }
}

void Editor::ReleasePendingResetPlayLock() {
    if (engine_context_ != nullptr && pending_reset_play_lock_) {
        engine_context_->ReleaseScenePlayLock();
        pending_reset_play_lock_ = false;
    }
}

bool Editor::FlushPendingPlayReset() {
    if (!pending_deferred_play_reset_ ||
        physics_dispatch_depth_ > 0 ||
        scene_play_session_ == nullptr ||
        scene_play_session_->IsDispatching() ||
        scene_play_session_->IsStarting() ||
        scene_play_session_->IsStopping()) {
        return false;
    }

    if (SimulationServer::HasInstance()) {
        SimulationServer* simulation = SimulationServer::GetInstance();
        if (simulation->IsWorkerRetiring()) {
            // Keep pending_deferred_play_reset_, play lock, options, selection, and pause
            // state intact until the retiring async worker finishes destroying the previous world.
            return false;
        }
    }

    pending_deferred_play_reset_ = false;
    struct PendingResetLockReleaseGuard {
        Editor* self;
        ~PendingResetLockReleaseGuard() { self->ReleasePendingResetPlayLock(); }
    } pending_lock_release{this};

    std::vector<std::optional<NodePath>> saved_paths = std::move(pending_reset_selection_paths_);
    pending_reset_selection_paths_.clear();
    const bool restore_paused = pending_reset_was_paused_;
    pending_reset_was_paused_ = false;
    const ScenePlayStartOptions saved_options = pending_reset_start_options_;
    pending_reset_start_options_ = {};

    Node* edited_root = GetEditedSceneRoot();
    ClearPanelNodeReferences();
    bool started = false;
    {
        struct TransitionGuard {
            bool& flag;
            bool previous;
            explicit TransitionGuard(bool& f) : flag(f), previous(f) { flag = true; }
            ~TransitionGuard() { flag = previous; }
        } guard(handling_play_transition_);
        started = scene_play_session_->Start(edited_root, engine_context_, saved_options);
    }
    if (!started) {
        ReleasePendingResetPlayLock();
        active_play_start_options_ = {};
        RestoreSelectionAfterResetFailure(saved_paths);
        RequestPlayError(scene_play_session_->GetLastError());
        return false;
    }
    // ScenePlaySession::Start() now holds its own context play lock; release our bridge lock
    // cleanly while keeping IsScenePlayActive() continuously true across the reset.
    ReleasePendingResetPlayLock();
    active_play_start_options_ = saved_options;
    return CompletePostResetSetup(saved_paths, restore_paused);
}

bool Editor::StartScenePlaySession(ScenePlayStartOptions options) {
    if (scene_play_session_ == nullptr) {
        RequestPlayError("Scene Play Session is unavailable.");
        return false;
    }
    Node* edited_root = GetEditedSceneRoot();
    const std::vector<Node*> previous_selected_nodes = GetSelectedNodes();
    std::vector<ObjectID> previous_selected_ids;
    previous_selected_ids.reserve(previous_selected_nodes.size());
    for (Node* prev_node : previous_selected_nodes) {
        if (prev_node != nullptr && !prev_node->IsDeletedInUndo()) {
            previous_selected_ids.push_back(prev_node->GetInstanceId());
        }
    }

    ClearPanelNodeReferences();
    bool started = false;
    {
        struct TransitionGuard {
            bool& flag;
            bool previous;
            explicit TransitionGuard(bool& f) : flag(f), previous(f) { flag = true; }
            ~TransitionGuard() { flag = previous; }
        } guard(handling_play_transition_);
        started = scene_play_session_->Start(edited_root, engine_context_, options);
    }
    if (!started) {
        active_play_start_options_ = {};
        ClearPanelNodeReferences();
        std::vector<Node*> restored_nodes;
        restored_nodes.reserve(previous_selected_ids.size());
        for (const ObjectID id : previous_selected_ids) {
            if (auto* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id));
                node != nullptr && !node->IsDeletedInUndo() && edited_root != nullptr &&
                (node == edited_root || edited_root->IsAncestorOf(node))) {
                restored_nodes.push_back(node);
            }
        }
        if (restored_nodes.empty() && !previous_selected_ids.empty() && edited_root != nullptr) {
            restored_nodes.push_back(edited_root);
        }
        SetSelectedNodes(restored_nodes, restored_nodes.empty() ? nullptr : restored_nodes.back());
        SanitizeSelectionForEditedScene();
        RequestPlayError(scene_play_session_->GetLastError());
        return false;
    }
    ClearAuthoringStatusNotice();
    active_play_start_options_ = options;
    if (!SelectRuntimePoseControl()) {
        std::vector<Node*> mapped_nodes;
        mapped_nodes.reserve(previous_selected_ids.size());
        for (const ObjectID id : previous_selected_ids) {
            if (auto* prev_node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id));
                prev_node != nullptr && !prev_node->IsDeletedInUndo()) {
                if (Node* mapped = MapNodeBetweenTrees(
                            edited_root, prev_node, scene_play_session_->GetRuntimeRoot())) {
                    mapped_nodes.push_back(mapped);
                }
            }
        }
        SetSelectedNodes(mapped_nodes, mapped_nodes.empty() ? nullptr : mapped_nodes.back());
    }
    if (auto* input = Input::GetInstanceOrNull()) {
        input->SetControlFocus(true);
    }
    return true;
}

bool Editor::StartTrajectoryExecution() {
    if (trajectory_execution_session_ == nullptr || motion_planning_session_ == nullptr) {
        return false;
    }
    return trajectory_execution_session_->Start(this, motion_planning_session_.get());
}

bool Editor::PlayScene(ScenePlayStartOptions options) {
    SimulationServer* simulation = SimulationServer::HasInstance()
                                           ? SimulationServer::GetInstance()
                                           : nullptr;
    if (simulation == nullptr || GetEditedSceneRoot() == nullptr) {
        RequestPlayError("Cannot play without an edited scene and Simulation Server.");
        return false;
    }
    if (trajectory_execution_session_ != nullptr && trajectory_execution_session_->IsActive()) {
        if (trajectory_execution_session_->IsInitializing()) {
            if (simulation->HasActiveSession()) {
                (void)simulation->AdvanceRealtime(0.0);
            }
            (void)trajectory_execution_session_->PollInitialization();
            return false;
        }
        if (trajectory_execution_session_->IsRunningControl() &&
            !trajectory_execution_session_->ValidateRuntimeIntegrity()) {
            return false;
        }
        const TrajectoryExecutionState exec_state = trajectory_execution_session_->GetState();
        if (exec_state == TrajectoryExecutionState::Aborted ||
            exec_state == TrajectoryExecutionState::Faulted) {
            return false;
        }
    }
    if (pending_deferred_play_reset_) {
        if (!FlushPendingPlayReset()) {
            if (pending_deferred_play_reset_) {
                RequestPlayError("The previous physics world is still resetting. Play is available after its current step finishes.");
            }
            return false;
        }
    }
    if (simulation->IsWorkerRetiring()) {
        RequestPlayError("The previous physics world is still stopping. Play is available after its current step finishes.");
        return false;
    }

    if (!IsScenePlaySessionRunning()) {
        if (!options.override_backend.has_value()) {
            SelectEditorPlayBackend(simulation);
        }
        if (!StartScenePlaySession(options)) {
            simulation->SetPaused(true);
            return false;
        }
    }

    Node* play_root = GetActiveSceneRoot();
    if (play_root == nullptr) {
        StopScenePlaySession();
        simulation->SetPaused(true);
        RequestPlayError("Scene Play Session did not produce a runtime scene.");
        return false;
    }

    if (simulation->HasExternalSession()) {
        if (simulation->GetSceneRoot() != play_root) {
            StopScenePlaySession();
            simulation->SetPaused(true);
            RequestPlayError("External simulation session registered a different runtime scene.");
            return false;
        }
        simulation->SetSyncSceneOnFixedStep(false);
    } else if (!simulation->HasWorld() || simulation->GetSceneRoot() != play_root) {
        simulation->ClearWorld();
        simulation->SetSyncSceneOnFixedStep(false);
        if (!simulation->BuildWorldFromScene(play_root)) {
            const std::string error = simulation->GetLastError();
            StopScenePlaySession();
            simulation->SetPaused(true);
            RequestPlayError(error.empty() ? "Failed to build the runtime physics world." : error);
            return false;
        }
        EnableRuntimeRobotMotion(play_root);
    } else {
        simulation->SetSyncSceneOnFixedStep(false);
    }

    simulation->SetPaused(false);
    if (!ShouldSyncRuntimeSceneOnTransition(simulation)) {
        return true;
    }
    return SyncRuntimeSceneFromSimulation();
}

bool Editor::PauseScene() {
    if (!SimulationServer::HasInstance()) {
        return false;
    }
    SimulationServer* simulation = SimulationServer::GetInstance();
    simulation->SetPaused(true);
    simulation->SetSyncSceneOnFixedStep(true);
    if (IsScenePlaySessionRunning() &&
        simulation->HasActiveSession() &&
        simulation->GetSceneRoot() == scene_play_session_->GetRuntimeRoot() &&
        !simulation->IsFaulted() &&
        ShouldSyncRuntimeSceneOnTransition(simulation)) {
        return SyncRuntimeSceneFromSimulation();
    }
    return true;
}

bool Editor::StopScene() {
    if (trajectory_execution_session_ != nullptr) {
        trajectory_execution_session_->OnPlaySessionStopped();
    }
    if (SimulationServer::HasInstance()) {
        SimulationServer::GetInstance()->SetPaused(true);
        SimulationServer::GetInstance()->SetSyncSceneOnFixedStep(true);
        SimulationServer::GetInstance()->ClearWorld();
    }
    StopScenePlaySession();
    return true;
}

bool Editor::StepScene() {
    SimulationServer* simulation = SimulationServer::HasInstance()
                                           ? SimulationServer::GetInstance()
                                           : nullptr;
    if (simulation == nullptr) {
        return false;
    }
    if (pending_deferred_play_reset_) {
        (void)FlushPendingPlayReset();
        return false;
    }
    if (trajectory_execution_session_ != nullptr && trajectory_execution_session_->IsActive()) {
        if (trajectory_execution_session_->IsInitializing()) {
            if (simulation->HasActiveSession()) {
                (void)simulation->AdvanceRealtime(0.0);
            }
            (void)trajectory_execution_session_->PollInitialization();
            return false;
        }
        if (trajectory_execution_session_->IsRunningControl() &&
            !trajectory_execution_session_->ValidateRuntimeIntegrity()) {
            return false;
        }
        const TrajectoryExecutionState exec_state = trajectory_execution_session_->GetState();
        if (exec_state == TrajectoryExecutionState::Aborted ||
            exec_state == TrajectoryExecutionState::Faulted) {
            return false;
        }
    }
    if (!IsScenePlaySessionRunning() && !PlayScene()) {
        return false;
    }
    simulation->SetPaused(true);
    simulation->SetSyncSceneOnFixedStep(true);
    bool stepped = false;
    {
        struct PhysicsDispatchGuard {
            int& depth;
            explicit PhysicsDispatchGuard(int& d) : depth(d) { ++depth; }
            ~PhysicsDispatchGuard() { --depth; }
        } guard(physics_dispatch_depth_);
        stepped = simulation->RequestStep([this](RealType fixed_delta) {
            NotifyScenePlaySessionPhysicsProcess(static_cast<double>(fixed_delta));
            if (trajectory_execution_session_ != nullptr &&
                trajectory_execution_session_->IsActive()) {
                trajectory_execution_session_->OnFixedStepPre(static_cast<double>(fixed_delta));
            }
        });
    }
    if (trajectory_execution_session_ != nullptr) {
        trajectory_execution_session_->SyncPostTickState();
    }
    if (pending_deferred_play_reset_) {
        return FlushPendingPlayReset();
    }
    return stepped;
}

bool Editor::ResetScene() {
    if (!GetPlayToolbarState().can_reset) {
        return false;
    }
    if (IsPlayActiveOrResetPending()) {
        return ResetScenePlaySession();
    }
    if (SimulationServer::HasInstance()) {
        return SimulationServer::GetInstance()->Reset();
    }
    return false;
}

int Editor::AdvancePlayPhysics(double delta_time) {
    if (pending_deferred_play_reset_) {
        (void)FlushPendingPlayReset();
        return 0;
    }
    SimulationServer* simulation = SimulationServer::HasInstance()
                                           ? SimulationServer::GetInstance()
                                           : nullptr;
    if (trajectory_execution_session_ != nullptr && trajectory_execution_session_->IsActive()) {
        if (trajectory_execution_session_->IsInitializing()) {
            if (simulation != nullptr && simulation->HasActiveSession()) {
                (void)simulation->AdvanceRealtime(0.0);
            }
            (void)trajectory_execution_session_->PollInitialization();
            if (!trajectory_execution_session_->IsActive() ||
                trajectory_execution_session_->IsInitializing()) {
                return 0;
            }
        }
        if (trajectory_execution_session_->IsRunningControl()) {
            (void)trajectory_execution_session_->ValidateRuntimeIntegrity();
        }
        const TrajectoryExecutionState exec_state = trajectory_execution_session_->GetState();
        if (exec_state == TrajectoryExecutionState::Aborted ||
            exec_state == TrajectoryExecutionState::Faulted) {
            if (simulation != nullptr && simulation->HasActiveSession()) {
                simulation->SetPaused(true);
                (void)simulation->AdvanceRealtime(0.0);
            }
            return 0;
        }
    }
    const bool play_running = IsScenePlaySessionRunning();
    int steps = 0;
    if (simulation != nullptr && simulation->HasActiveSession()) {
        struct PhysicsDispatchGuard {
            int& depth;
            explicit PhysicsDispatchGuard(int& d) : depth(d) { ++depth; }
            ~PhysicsDispatchGuard() { --depth; }
        } guard(physics_dispatch_depth_);
        if (play_running) {
            steps = simulation->AdvanceRealtime(
                    static_cast<RealType>(delta_time),
                    [this](RealType fixed_delta) {
                        NotifyScenePlaySessionPhysicsProcess(static_cast<double>(fixed_delta));
                        if (trajectory_execution_session_ != nullptr &&
                            trajectory_execution_session_->IsActive()) {
                            trajectory_execution_session_->OnFixedStepPre(static_cast<double>(fixed_delta));
                        }
                    });
        } else {
            steps = simulation->AdvanceRealtime(static_cast<RealType>(delta_time));
        }
    } else if (play_running &&
               (simulation == nullptr || !simulation->IsPaused()) &&
               std::isfinite(delta_time) && delta_time > 0.0) {
        NotifyScenePlaySessionPhysicsProcess(delta_time);
        steps = 1;
    }

    if (trajectory_execution_session_ != nullptr) {
        trajectory_execution_session_->SyncPostTickState();
    }
    if (pending_deferred_play_reset_) {
        (void)FlushPendingPlayReset();
    }
    return steps;
}

void Editor::StopScenePlaySession() {
    if (trajectory_execution_session_ != nullptr) {
        trajectory_execution_session_->OnPlaySessionStopped();
    }
    const bool had_pending_deferred_reset = pending_deferred_play_reset_;
    std::vector<std::optional<NodePath>> saved_pending_reset_paths =
            std::move(pending_reset_selection_paths_);
    pending_deferred_play_reset_ = false;
    pending_reset_selection_paths_.clear();
    pending_reset_was_paused_ = false;
    pending_reset_start_options_ = {};
    active_play_start_options_ = {};
    ReleasePendingResetPlayLock();
    if (scene_play_session_ != nullptr && SimulationServer::HasInstance()) {
        SimulationServer* simulation = SimulationServer::GetInstance();
        if (simulation->GetSceneRoot() == scene_play_session_->GetRuntimeRoot()) {
            simulation->SetPaused(true);
            simulation->SetSyncSceneOnFixedStep(true);
            simulation->ClearWorld();
        }
    }
    if (scene_play_session_ != nullptr) {
        Node* edited_root = GetEditedSceneRoot();
        Node* runtime_root = scene_play_session_->GetRuntimeRoot();
        const std::vector<Node*> current_selected_nodes = GetSelectedNodes();
        std::vector<Node*> mapped_edited_nodes;
        bool saw_runtime_selection = current_selected_nodes.empty() || had_pending_deferred_reset;
        for (const ObjectID id : selected_ids_) {
            auto* node = id.IsValid() ? Object::PointerCastTo<Node>(ObjectDB::GetInstance(id)) : nullptr;
            if (node != nullptr && runtime_root != nullptr &&
                (node == runtime_root || runtime_root->IsAncestorOf(node))) {
                saw_runtime_selection = true;
                if (Node* mapped = MapNodeBetweenTrees(runtime_root, node, edited_root)) {
                    mapped_edited_nodes.push_back(mapped);
                }
            } else if (node == nullptr || node->IsDeletedInUndo() ||
                       (edited_root != nullptr && node != edited_root && !edited_root->IsAncestorOf(node))) {
                saw_runtime_selection = true;
            } else {
                mapped_edited_nodes.push_back(node);
            }
        }
        if (had_pending_deferred_reset && mapped_edited_nodes.empty()) {
            for (const auto& rel : saved_pending_reset_paths) {
                if (Node* restored = ResolveRelativeNode(edited_root, rel)) {
                    mapped_edited_nodes.push_back(restored);
                }
            }
        }
        ClearPanelNodeReferences();
        {
            struct TransitionGuard {
                bool& flag;
                bool previous;
                explicit TransitionGuard(bool& f) : flag(f), previous(f) { flag = true; }
                ~TransitionGuard() { flag = previous; }
            } guard(handling_play_transition_);
            scene_play_session_->Stop();
        }
        if (saw_runtime_selection) {
            if (mapped_edited_nodes.empty() && edited_root != nullptr) {
                mapped_edited_nodes.push_back(edited_root);
            }
            SetSelectedNodes(mapped_edited_nodes,
                             mapped_edited_nodes.empty() ? nullptr : mapped_edited_nodes.back());
        }
        SanitizeSelectionForEditedScene();
    }
}

ScenePlayResetResult Editor::ResetScenePlaySessionWithStatus() {
    if (scene_play_session_ == nullptr) {
        return ScenePlayResetResult::Failed;
    }
    Node* edited_root = GetEditedSceneRoot();
    if (scene_play_session_->IsStarting() || scene_play_session_->IsStopping()) {
        (void)scene_play_session_->ResetWithStatus(edited_root, engine_context_);
        return ScenePlayResetResult::Failed;
    }
    if (pending_deferred_play_reset_) {
        return ScenePlayResetResult::Deferred;
    }
    if (IsTrajectoryExecutionRestartPending()) {
        return ScenePlayResetResult::Failed;
    }
    if (trajectory_execution_session_ != nullptr && trajectory_execution_session_->IsActive()) {
        trajectory_execution_session_->OnPlaySessionStopped();
    }

    Node* old_runtime_root = scene_play_session_->GetRuntimeRoot();
    const std::vector<Node*> current_selected_nodes = GetSelectedNodes();
    std::vector<std::optional<NodePath>> previous_relative_paths;
    previous_relative_paths.reserve(current_selected_nodes.size());
    for (Node* current_selected : current_selected_nodes) {
        std::optional<NodePath> rel = CaptureRelativeNodePath(old_runtime_root, current_selected);
        if (!rel.has_value()) {
            rel = CaptureRelativeNodePath(edited_root, current_selected);
        }
        if (rel.has_value()) {
            previous_relative_paths.push_back(std::move(rel));
        }
    }
    const bool was_paused = SimulationServer::HasInstance()
                                    ? SimulationServer::GetInstance()->IsPaused()
                                    : false;

    const ScenePlayStartOptions saved_start_options = active_play_start_options_;

    // Reset replaces the runtime clone; never retain selected IDs or panel refs into it.
    selected_ids_.clear();
    ClearPanelNodeReferences();

    // Defer teardown completion & physics-world rebuild until both script/tree dispatch and
    // any active SimulationServer fixed-step callback have fully exited.
    if (physics_dispatch_depth_ > 0 || scene_play_session_->IsDispatching()) {
        pending_deferred_play_reset_ = true;
        AcquirePendingResetPlayLock();
        pending_reset_selection_paths_ = std::move(previous_relative_paths);
        pending_reset_was_paused_ = was_paused;
        pending_reset_start_options_ = saved_start_options;
        struct TransitionGuard {
            bool& flag;
            bool previous;
            explicit TransitionGuard(bool& f) : flag(f), previous(f) { flag = true; }
            ~TransitionGuard() { flag = previous; }
        } guard(handling_play_transition_);
        scene_play_session_->Stop();
        return ScenePlayResetResult::Deferred;
    }

    // In asynchronous mode (or while a previous async worker is still retiring), teardown
    // initiates asynchronous worker retirement; wait non-blockingly via FlushPendingPlayReset()
    // instead of racing BuildWorldFromScene() against IsWorkerRetiring().
    if (SimulationServer::HasInstance()) {
        SimulationServer* simulation = SimulationServer::GetInstance();
        if (simulation->IsSessionAsynchronous() || simulation->IsWorkerRetiring()) {
            pending_deferred_play_reset_ = true;
            AcquirePendingResetPlayLock();
            pending_reset_selection_paths_ = std::move(previous_relative_paths);
            pending_reset_was_paused_ = was_paused;
            pending_reset_start_options_ = saved_start_options;
            {
                struct TransitionGuard {
                    bool& flag;
                    bool previous;
                    explicit TransitionGuard(bool& f) : flag(f), previous(f) { flag = true; }
                    ~TransitionGuard() { flag = previous; }
                } guard(handling_play_transition_);
                scene_play_session_->Stop();
            }
            if (simulation->HasActiveSession() && simulation->IsSessionAsynchronous()) {
                simulation->ClearWorld();
            }
            if (FlushPendingPlayReset()) {
                return ScenePlayResetResult::Completed;
            }
            return pending_deferred_play_reset_ ? ScenePlayResetResult::Deferred
                                                : ScenePlayResetResult::Failed;
        }
    }

    ScenePlayResetResult reset_status = ScenePlayResetResult::Failed;
    {
        struct TransitionGuard {
            bool& flag;
            bool previous;
            explicit TransitionGuard(bool& f) : flag(f), previous(f) { flag = true; }
            ~TransitionGuard() { flag = previous; }
        } guard(handling_play_transition_);
        reset_status = scene_play_session_->ResetWithStatus(edited_root, engine_context_);
    }
    if (reset_status == ScenePlayResetResult::Deferred) {
        pending_deferred_play_reset_ = true;
        AcquirePendingResetPlayLock();
        pending_reset_selection_paths_ = std::move(previous_relative_paths);
        pending_reset_was_paused_ = was_paused;
        pending_reset_start_options_ = saved_start_options;
        return ScenePlayResetResult::Deferred;
    }
    if (reset_status != ScenePlayResetResult::Completed) {
        active_play_start_options_ = {};
        RestoreSelectionAfterResetFailure(previous_relative_paths);
        return ScenePlayResetResult::Failed;
    }

    active_play_start_options_ = saved_start_options;
    return CompletePostResetSetup(previous_relative_paths, was_paused)
                   ? ScenePlayResetResult::Completed
                   : ScenePlayResetResult::Failed;
}

bool Editor::ResetScenePlaySession() {
    return ResetScenePlaySessionWithStatus() != ScenePlayResetResult::Failed;
}

bool Editor::IsTrajectoryExecutionRestartPending() const {
    return trajectory_execution_session_ != nullptr &&
           trajectory_execution_session_->IsRestartPending();
}

bool Editor::IsScenePlaySessionRunning() const {
    return scene_play_session_ != nullptr && scene_play_session_->IsRunning();
}

std::size_t Editor::GetActiveSceneScriptCount() const {
    return scene_play_session_ != nullptr ? scene_play_session_->GetActiveScriptCount() : 0;
}

std::string Editor::GetScenePlaySessionLastError() const {
    return scene_play_session_ != nullptr ? scene_play_session_->GetLastError() : std::string();
}

void Editor::NotifyScenePlaySessionProcess() {
    if (pending_deferred_play_reset_) {
        (void)FlushPendingPlayReset();
        return;
    }
    if (trajectory_execution_session_ != nullptr &&
        trajectory_execution_session_->IsRestartPending()) {
        (void)trajectory_execution_session_->PollInitialization();
        return;
    }
    if (scene_play_session_ == nullptr || !scene_play_session_->IsRunning()) {
        return;
    }
    if (SimulationServer::HasInstance() && SimulationServer::GetInstance()->IsPaused()) {
        return;
    }
    Node* before_root = scene_play_session_->GetRuntimeRoot();
    const ObjectID before_root_id = before_root != nullptr ? before_root->GetInstanceId() : ObjectID{};
    SyncRuntimeSceneFromSimulation();
    scene_play_session_->NotifyProcess(GetProcessDeltaTime());
    if (pending_deferred_play_reset_) {
        (void)FlushPendingPlayReset();
    } else {
        SyncSelectionAfterCallbackLifecycleChange(before_root_id);
    }
}

void Editor::NotifyScenePlaySessionPhysicsProcess(double fixed_delta) {
    if (scene_play_session_ == nullptr || !scene_play_session_->IsRunning()) {
        return;
    }
    if (engine_context_ != nullptr) {
        python::PythonScriptRunner::SetSceneScriptContext(engine_context_);
    }
    Node* before_root = scene_play_session_->GetRuntimeRoot();
    const ObjectID before_root_id = before_root != nullptr ? before_root->GetInstanceId() : ObjectID{};
    scene_play_session_->NotifyPhysicsProcess(fixed_delta);
    SyncSelectionAfterCallbackLifecycleChange(before_root_id);
}

void Editor::NotificationCallBack(NotificationType notification) {
    if (notification == NotificationType::PreDelete) {
        if (!shutdown_workspace_persisted_ && workspace_persistence_enabled_ &&
            has_rendered_dock_frame_ && workspace_manager_ != nullptr &&
            ImGui::GetCurrentContext() != nullptr) {
            shutdown_workspace_persisted_ = true;
            PersistActiveWorkspace(EditorWorkspaceSaveReason::AutoShutdown);
        }
        SaveCurrentSceneViewState();
        StopScene();
        if (scene_play_session_ != nullptr) {
            scene_play_session_->SetBeforeRuntimeDestroyCallback(nullptr);
        }
        ClearPanelNodeReferences();
        node3d_editor_ = nullptr;
        scene_editor_panel_ = nullptr;
        inspector_panel_ = nullptr;
        resource_panel_ = nullptr;
        asset_browser_panel_ = nullptr;
        python_panel_ = nullptr;
        scene_bundle_panel_ = nullptr;
        edited_scene_ = nullptr;
        return;
    }

    if (engine_context_ != nullptr) {
        python::PythonScriptRunner::SetSceneScriptContext(engine_context_);
        python::PythonScriptRunner::SetSceneScriptRoot(GetEditedSceneRoot(), engine_context_->GetSceneEpoch());
    }

    switch (notification) {
        case NotificationType::Process: {
            NotifyScenePlaySessionProcess();
            OnImGui();
            break;
        }
        default:
            break;
    }
}


bool Editor::Begin() {
    ProcessPendingWorkspaceActionBeforeFrame();
    ProcessPendingTransientLayoutActionBeforeFrame();
    imgui_manager_->BeginFrame();

    HandleGlobalShortcuts();
    DrawMenuBar();
    // Apply deferred viewport focus before BeginDockSpace() on the frame after a layout build so
    // any panel appearing for the first time during the build frame cannot keep g.NavWindow and
    // flip a sibling tab on the following frame.
    if ((defer_viewport_focus_after_layout_build_ || request_scene_viewer_focus_) &&
        !IsPanelMaximized() &&
        ImGui::FindWindowByName("###scene_view3d") != nullptr) {
        ImGui::SetWindowFocus("###scene_view3d");
        defer_viewport_focus_after_layout_build_ = false;
        request_scene_viewer_focus_ = false;
    }
    BeginDockSpace();
    has_rendered_dock_frame_ = true;
    if (IsPanelMaximized()) {
        if (ImGui::FindWindowByName(maximized_panel_id_.c_str()) != nullptr) {
            ImGui::SetWindowFocus(maximized_panel_id_.c_str());
        }
    } else if (request_python_panel_focus_) {
        ImGui::SetWindowFocus("###python");
        request_python_panel_focus_ = false;
    } else if (request_scene_bundle_panel_focus_) {
        ImGui::SetWindowFocus("###scene_bundle");
        request_scene_bundle_panel_focus_ = false;
    } else if (request_asset_browser_panel_focus_) {
        ImGui::SetWindowFocus("###asset_browser");
        request_asset_browser_panel_focus_ = false;
    }

    return true;
}

void Editor::End() {
    EndDockSpace();
    UpdateLastFocusedEditorPanel();
    DrawStatusBar();
    last_live_panel_open_ = CaptureCurrentPanelOpenMap();
    CaptureFactoryBaselineIfPending();
    MaybeAutoSaveWorkspace(ImGui::GetIO().DeltaTime);

    imgui_manager_->EndFrame();
}

Robot3D* Editor::ResolvePlanningRobot(Node* scene_root) const {
    if (scene_root == nullptr) {
        return nullptr;
    }
    if (motion_planning_session_ != nullptr) {
        const ObjectID pinned = motion_planning_session_->GetPinnedRobotId();
        if (pinned.IsValid()) {
            auto* pinned_robot = Object::PointerCastTo<Robot3D>(ObjectDB::GetInstance(pinned));
            if (pinned_robot != nullptr && !pinned_robot->IsDeletedInUndo() &&
                (pinned_robot == scene_root || scene_root->IsAncestorOf(pinned_robot))) {
                return pinned_robot;
            }
        }
    }
    if (auto* robot = Robot3D::FindOwningRobot(GetSelected());
        robot != nullptr && (robot == scene_root || scene_root->IsAncestorOf(robot))) {
        return robot;
    }
    std::function<Robot3D*(Node*)> find_first = [&](Node* node) -> Robot3D* {
        if (node == nullptr) return nullptr;
        if (auto* robot = Object::PointerCastTo<Robot3D>(node);
            robot != nullptr && !robot->IsMountedSubRobot()) {
            return robot;
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            if (auto* r = find_first(node->GetChild(static_cast<int>(i)))) return r;
        }
        return nullptr;
    };
    return find_first(scene_root);
}

void Editor::UpdatePlanningSessions(double dt_seconds) {
    if (engine_context_ == nullptr || planning_scene_bridge_ == nullptr) {
        return;
    }
    Node* scene_root = GetActiveSceneRoot();
    const bool is_play_mode = IsPlayActiveOrResetPending();
    Robot3D* active_robot = is_play_mode ? nullptr : ResolvePlanningRobot(scene_root);
    const std::uint64_t scene_epoch = engine_context_->GetSceneEpoch();
    const std::uint64_t change_ver = GetSceneChangeVersion();

    if (motion_planning_session_ != nullptr) {
        motion_planning_session_->Update(scene_root, active_robot, scene_epoch, change_ver, is_play_mode, dt_seconds);
    }
    if (ik_ghost_session_ != nullptr) {
        ik_ghost_session_->Update(scene_root, active_robot, scene_epoch, change_ver, is_play_mode);
    }
}

void Editor::OnImGuiContent() {
    HandleQuitRequest();
    UpdateProjectLoadHook();
    UpdatePlanningSessions(static_cast<double>(ImGui::GetIO().DeltaTime));
    file_browser_->Display();
    HandleSceneFileDialogSelection();
    DrawUnsavedSceneDialog();
    DrawPlayErrorDialog();
    DrawExportNoticeDialog();
    DrawProjectLoadDialog();
    DrawLossyReplaceConfirmDialog();
    DrawSceneReferencesDialog();
    DrawSaveLayoutAsDialog();
    DrawManageLayoutsDialog();
    DrawWorkspaceConflictDialog();
    DrawWorkspaceSaveErrorDialog();
}

void Editor::DrawMenuBar() {
    if (ImGui::BeginMainMenuBar()) {
        const bool play_running = IsPlayActiveOrResetPending();
        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("New Scene")) {
                RequestNewEditedScene();
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Save Scene", "Ctrl+S")) {
                SaveCurrentScene();
            }
            if (ImGui::MenuItem("Save Scene As...")) {
                OpenSceneFileDialog(SceneFileDialogMode::SaveAs);
            }
            if (ImGui::MenuItem("Export Flattened Snapshot...", nullptr, false, !play_running)) {
                OpenSceneFileDialog(SceneFileDialogMode::ExportFlattened);
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Validate Scene...")) {
                if (scene_bundle_panel_ != nullptr) {
                    scene_bundle_panel_->OpenAndFocusTab(SceneBundlePanel::Tab::Validate, true);
                }
            }
            if (ImGui::MenuItem("Export Scene Bundle...", nullptr, false, !play_running)) {
                if (scene_bundle_panel_ != nullptr) {
                    scene_bundle_panel_->OpenAndFocusTab(SceneBundlePanel::Tab::Export, false);
                }
            }
            if (ImGui::MenuItem("Verify / Diff Scene Bundle...")) {
                if (scene_bundle_panel_ != nullptr) {
                    scene_bundle_panel_->OpenAndFocusTab(SceneBundlePanel::Tab::Audit, false);
                }
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Load Scene...")) {
                OpenSceneFileDialog(SceneFileDialogMode::Load);
            }
            if (ImGui::MenuItem("Add Scene...", nullptr, false, !play_running)) {
                OpenSceneFileDialog(SceneFileDialogMode::AddScene);
            }
            if (ImGui::MenuItem("Import Robot...")) {
                OpenSceneFileDialog(SceneFileDialogMode::Import);
            }
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Edit")) {
            const bool can_undo = !play_running && engine_context_ != nullptr && engine_context_->CanUndoSceneCommand();
            const bool can_redo = !play_running && engine_context_ != nullptr && engine_context_->CanRedoSceneCommand();
            if (ImGui::MenuItem("Undo", "CTRL+Z", false, can_undo)) {
                UndoSceneCommand();
            }
            if (ImGui::MenuItem("Redo", "CTRL+SHIFT+Z / CTRL+Y", false, can_redo)) {
                RedoSceneCommand();
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Cut", "CTRL+X")) {}
            if (ImGui::MenuItem("Copy", "CTRL+C")) {}
            if (ImGui::MenuItem("Paste", "CTRL+V")) {}
            ImGui::Separator();
            if (ImGui::MenuItem("Add Ground", nullptr, false, !play_running)) {
                AddGroundToEditedScene();
            }
            if (ImGui::MenuItem("Assign Missing Stable IDs (Scene)", nullptr, false, !play_running)) {
                AssignMissingStableIds(GetEditedSceneRoot());
            }
            ImGui::EndMenu();
        }
        DrawViewMenu();
        const float left_menu_end_x = ImGui::GetCursorPosX();
        DrawWorkspaceSwitcherAndPlayToolbar(left_menu_end_x);
        ImGui::EndMainMenuBar();
    }
}

Editor::PlayToolbarState Editor::GetPlayToolbarState() const {
    SimulationServer* simulation = SimulationServer::HasInstance()
                                           ? SimulationServer::GetInstance()
                                           : nullptr;
    const bool has_scene = GetEditedSceneRoot() != nullptr;
    const bool reset_pending = HasPendingDeferredPlayReset();
    const bool restart_pending = IsTrajectoryExecutionRestartPending();
    const bool worker_retiring = simulation != nullptr && simulation->IsWorkerRetiring();
    const bool play_transitioning =
            scene_play_session_ != nullptr &&
            (scene_play_session_->IsStarting() || scene_play_session_->IsStopping());
    const bool traj_initializing =
            trajectory_execution_session_ != nullptr &&
            trajectory_execution_session_->IsInitializing();
    const bool traj_blocks_stepping =
            trajectory_execution_session_ != nullptr &&
            (traj_initializing ||
             trajectory_execution_session_->GetState() == TrajectoryExecutionState::Aborted ||
             trajectory_execution_session_->GetState() == TrajectoryExecutionState::Faulted);
    const bool play_active = IsPlayActiveOrResetPending();
    const bool playing = simulation != nullptr && !simulation->IsPaused();
    const bool has_active_session = simulation != nullptr && simulation->HasActiveSession();

    PlayToolbarState state;
    state.can_play = has_scene && !playing && !reset_pending && !worker_retiring && !traj_blocks_stepping;
    state.can_pause = playing && !reset_pending && !worker_retiring && !traj_blocks_stepping;
    state.can_stop = play_active;
    state.can_step = has_scene && !reset_pending && !worker_retiring && !traj_blocks_stepping;
    state.can_reset = has_active_session && !reset_pending && !restart_pending &&
                      !worker_retiring && !play_transitioning && !traj_initializing;
    return state;
}

void Editor::DrawPlayToolbar() {
    const PlayToolbarState toolbar = GetPlayToolbarState();
    const bool reset_pending = HasPendingDeferredPlayReset();
    const bool restart_pending = IsTrajectoryExecutionRestartPending();

    auto draw_button = [](const char* id, const char* icon, const char* tooltip, bool enabled, auto&& on_pressed) {
        if (!enabled) {
            ImGui::BeginDisabled();
        }
        ImGui::PushID(id);
        if (ImGui::SmallButton(icon)) {
            on_pressed();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("%s", tooltip);
        }
        ImGui::PopID();
        if (!enabled) {
            ImGui::EndDisabled();
        }
        ImGui::SameLine();
    };

    draw_button("play_scene",
                ICON_MDI_PLAY,
                restart_pending ? "Restarting trajectory execution..."
                                : (reset_pending ? "Resetting scene..." : "Play scene"),
                toolbar.can_play,
                [this]() { PlayScene(); });
    draw_button("pause_scene", ICON_MDI_PAUSE, "Pause scene", toolbar.can_pause, [this]() {
        PauseScene();
    });
    draw_button("stop_scene",
                ICON_MDI_STOP,
                restart_pending ? "Cancel restart and stop execution"
                                : (reset_pending ? "Cancel reset and stop scene" : "Stop scene"),
                toolbar.can_stop,
                [this]() { StopScene(); });
    draw_button("step_scene", ICON_MDI_STEP_FORWARD, "Step one physics tick", toolbar.can_step, [this]() {
        StepScene();
    });
    draw_button("reset_scene",
                ICON_MDI_RESTART,
                restart_pending ? "Restarting trajectory execution..."
                                : (reset_pending ? "Resetting scene..."
                                                 : "Reset scene playback or physics world"),
                toolbar.can_reset,
                [this]() { ResetScene(); });
}

void Editor::DrawWorkspacePopupMenuItems() {
    static constexpr const char* kShortcuts[5] = {"Alt+1", "Alt+2", "Alt+3", "Alt+4", "Alt+5"};
    const auto& specs = GetAllEditorWorkspaceLayoutSpecs();
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto& spec = specs[i];
        const bool is_active = (active_workspace_id_ == spec.id);
        const bool is_mod = is_active && IsActiveWorkspaceModified();
        std::string label = spec.display_name;
        if (is_mod) {
            label += " *";
        }
        if (ImGui::MenuItem(label.c_str(), kShortcuts[i], is_active)) {
            SwitchWorkspace(spec.id);
        }
    }

    if (workspace_manager_ != nullptr) {
        const auto custom_list = workspace_manager_->ListCustomWorkspaces();
        if (!custom_list.empty()) {
            ImGui::Separator();
            for (const auto& rec : custom_list) {
                const bool is_active = (active_workspace_id_ == rec.id);
                if (ImGui::MenuItem(rec.display_name.c_str(), nullptr, is_active)) {
                    SwitchWorkspace(rec.id);
                }
            }
        }
    }

    ImGui::Separator();
    if (ImGui::MenuItem("Save Layout As...")) {
        save_layout_name_buf_.fill('\0');
        save_layout_error_.clear();
        open_save_layout_as_modal_ = true;
    }
    if (ImGui::MenuItem("Manage Layouts...")) {
        manage_layouts_rename_id_.clear();
        manage_layouts_rename_buf_.fill('\0');
        manage_layouts_error_.clear();
        open_manage_layouts_modal_ = true;
    }
    if (ImGui::MenuItem("Reset Current Layout")) {
        ResetCurrentLayout();
    }
    if (ImGui::MenuItem("Restore Factory Layout")) {
        RestoreFactoryLayout();
    }
}

void Editor::DrawWorkspaceSwitcherAndPlayToolbar(float left_menu_end_x) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float ui_scale = GetEffectiveUIScale();
    const float window_w = ImGui::GetWindowWidth();
    const float gap = std::max(8.0f * ui_scale, style.ItemSpacing.x * 1.5f);
    const float pill_pad_x = 12.0f * ui_scale;
    const float pill_gap = 6.0f * ui_scale;

    // 1. Measure right-aligned transport controls (+ optional scene name + lock/conflict badge),
    //    matching the Gobot-Default.png visual benchmark (workspace tabs centered, play controls right).
    const auto measure_small_btn = [&](const char* text) -> float {
        return ImGui::CalcTextSize(text).x + style.FramePadding.x * 2.0f;
    };
    const float play_buttons_w =
            measure_small_btn(ICON_MDI_PLAY) +
            measure_small_btn(ICON_MDI_PAUSE) +
            measure_small_btn(ICON_MDI_STOP) +
            measure_small_btn(ICON_MDI_STEP_FORWARD) +
            measure_small_btn(ICON_MDI_RESTART) +
            style.ItemSpacing.x * 4.0f;

    std::string scene_label;
    if (!current_scene_path_.empty()) {
        scene_label = std::filesystem::path(current_scene_path_).stem().string();
    }
    if (!scene_label.empty() && scene_dirty_) {
        scene_label.push_back('*');
    }
    if (scene_label.size() > 24) {
        scene_label = scene_label.substr(0, 21) + "...";
    }
    const bool show_scene_label = !scene_label.empty() && window_w >= 1180.0f * ui_scale;
    const float scene_label_w = show_scene_label
                                        ? (ImGui::CalcTextSize(scene_label.c_str()).x + gap)
                                        : 0.0f;

    const bool has_conflict =
            workspace_manager_ != nullptr && workspace_manager_->GetLastConflict().detected;
    const float badge_w =
            (dock_layout_locked_ ? (measure_small_btn(ICON_MDI_LOCK) + style.ItemSpacing.x) : 0.0f) +
            (has_conflict ? (measure_small_btn(ICON_MDI_ALERT_OUTLINE) + style.ItemSpacing.x) : 0.0f);

    const float right_total_w = badge_w + play_buttons_w + scene_label_w;
    const float right_margin = style.ItemSpacing.x;
    const float play_start_x = std::max(left_menu_end_x + gap, window_w - right_total_w - right_margin);
    const float play_end_x = play_start_x + right_total_w;

    // 2. Measure centered workspace pills dynamically against available center gap.
    const auto& specs = GetAllEditorWorkspaceLayoutSpecs();
    const bool active_is_custom = IsActiveWorkspaceCustom();
    const bool active_is_modified = IsActiveWorkspaceModified();
    std::string custom_pill_label;
    if (active_is_custom) {
        custom_pill_label = GetActiveWorkspaceDisplayName();
        if (custom_pill_label.size() > 18) {
            custom_pill_label = custom_pill_label.substr(0, 15) + "...";
        }
        custom_pill_label += " " ICON_MDI_MENU_DOWN;
    }

    float pills_total_w = 0.0f;
    std::array<float, kEditorWorkspacePresetCount> pill_widths{};
    for (std::size_t i = 0; i < specs.size(); ++i) {
        std::string lbl = specs[i].short_label;
        if (active_workspace_id_ == specs[i].id && active_is_modified) {
            lbl += "*";
        }
        pill_widths[i] = ImGui::CalcTextSize(lbl.c_str()).x + pill_pad_x * 2.0f;
        pills_total_w += pill_widths[i];
        if (i + 1 < specs.size()) {
            pills_total_w += pill_gap;
        }
    }
    float custom_pill_w = 0.0f;
    if (active_is_custom) {
        custom_pill_w = ImGui::CalcTextSize(custom_pill_label.c_str()).x + pill_pad_x * 2.0f;
        pills_total_w += pill_gap + custom_pill_w;
    }

    const float center_min_x = left_menu_end_x + gap;
    const float center_max_x = std::max(center_min_x, play_start_x - gap);
    const float available_center_w = std::max(0.0f, center_max_x - center_min_x);
    const bool collapse_to_dropdown = (available_center_w < pills_total_w + 8.0f * ui_scale);

    float ws_start_x = center_min_x;
    float ws_end_x = center_min_x;

    // Active blue pill styling aligned with Gobot-Default.png benchmark.
    const ImVec4 active_bg(0.24f, 0.44f, 0.69f, 1.0f);
    const ImVec4 active_hover(0.29f, 0.50f, 0.77f, 1.0f);
    const ImVec4 active_press(0.20f, 0.38f, 0.61f, 1.0f);
    const ImVec4 inactive_bg(0.0f, 0.0f, 0.0f, 0.0f);
    const ImVec4 inactive_hover(1.0f, 1.0f, 1.0f, 0.09f);
    const ImVec4 inactive_press(1.0f, 1.0f, 1.0f, 0.16f);

    if (!collapse_to_dropdown && available_center_w >= pills_total_w) {
        const float ideal_x = (window_w - pills_total_w) * 0.5f;
        ws_start_x = std::clamp(ideal_x, center_min_x, center_max_x - pills_total_w);
        ws_end_x = ws_start_x + pills_total_w;

        ImGui::SetCursorPosX(ws_start_x);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 4.0f * ui_scale);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(pill_pad_x, style.FramePadding.y));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(pill_gap, style.ItemSpacing.y));

        for (std::size_t i = 0; i < specs.size(); ++i) {
            const auto& spec = specs[i];
            const bool is_active = (active_workspace_id_ == spec.id);
            std::string lbl = spec.short_label;
            if (is_active && active_is_modified) {
                lbl += "*";
            }
            ImGui::PushStyleColor(ImGuiCol_Button, is_active ? active_bg : inactive_bg);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, is_active ? active_hover : inactive_hover);
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, is_active ? active_press : inactive_press);
            ImGui::PushID(spec.id);
            if (ImGui::SmallButton(lbl.c_str())) {
                SwitchWorkspace(spec.id);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s workspace (Alt+%zu)%s",
                                  spec.display_name, i + 1,
                                  (is_active && active_is_modified) ? " [Modified]" : "");
            }
            if (ImGui::BeginPopupContextItem("ws_pill_ctx")) {
                if (ImGui::MenuItem("Reset This Layout")) {
                    if (!is_active) {
                        SwitchWorkspace(spec.id);
                    }
                    ResetCurrentLayout();
                }
                if (ImGui::MenuItem("Save Layout As...")) {
                    save_layout_name_buf_.fill('\0');
                    save_layout_error_.clear();
                    open_save_layout_as_modal_ = true;
                }
                if (ImGui::MenuItem("Manage Layouts...")) {
                    manage_layouts_rename_id_.clear();
                    manage_layouts_error_.clear();
                    open_manage_layouts_modal_ = true;
                }
                ImGui::EndPopup();
            }
            ImGui::PopID();
            ImGui::PopStyleColor(3);
            if (i + 1 < specs.size() || active_is_custom) {
                ImGui::SameLine();
            }
        }

        if (active_is_custom) {
            ImGui::PushStyleColor(ImGuiCol_Button, active_bg);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, active_hover);
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, active_press);
            if (ImGui::SmallButton((custom_pill_label + "##active_custom_ws").c_str())) {
                ImGui::OpenPopup("##topbar_workspace_dropdown");
            }
            ImGui::PopStyleColor(3);
        }

        ImGui::PopStyleVar(3);
    } else if (available_center_w >= 48.0f * ui_scale) {
        std::string active_label = GetActiveWorkspaceDisplayName();
        if (active_is_modified) {
            active_label += "*";
        }
        std::string drop_label = active_label + " " ICON_MDI_MENU_DOWN;
        float drop_w = std::min(available_center_w,
                                ImGui::CalcTextSize(drop_label.c_str()).x + pill_pad_x * 2.0f);
        if (drop_w < 56.0f * ui_scale) {
            drop_label = ICON_MDI_MENU_DOWN;
            drop_w = std::min(available_center_w,
                              ImGui::CalcTextSize(drop_label.c_str()).x + pill_pad_x * 2.0f);
        }
        const float ideal_x = (window_w - drop_w) * 0.5f;
        ws_start_x = std::clamp(ideal_x, center_min_x, center_max_x - drop_w);
        ws_end_x = ws_start_x + drop_w;

        ImGui::SetCursorPosX(ws_start_x);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 4.0f * ui_scale);
        ImGui::PushStyleColor(ImGuiCol_Button, active_bg);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, active_hover);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, active_press);
        if (ImGui::SmallButton((drop_label + "##topbar_ws_compact").c_str())) {
            ImGui::OpenPopup("##topbar_workspace_dropdown");
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Active workspace: %s (click to switch)", active_label.c_str());
        }
        ImGui::PopStyleColor(3);
        ImGui::PopStyleVar();
    }

    if (ImGui::BeginPopup("##topbar_workspace_dropdown")) {
        DrawWorkspacePopupMenuItems();
        ImGui::EndPopup();
    }

    // 3. Render right-aligned Lock/Conflict badges + Play controls + Scene label.
    ImGui::SetCursorPosX(play_start_x);
    if (dock_layout_locked_) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        if (ImGui::SmallButton(ICON_MDI_LOCK "##topbar_lock_indicator")) {
            SetDockLayoutLocked(false);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Dock layout is locked (click to unlock)");
        }
        ImGui::PopStyleColor();
        ImGui::SameLine();
    }
    if (has_conflict) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.68f, 0.42f, 0.12f, 0.85f));
        if (ImGui::SmallButton(ICON_MDI_ALERT_OUTLINE "##topbar_ws_conflict")) {
            manage_layouts_rename_id_.clear();
            manage_layouts_error_.clear();
            open_manage_layouts_modal_ = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s\nClick to open Manage Layouts",
                              workspace_manager_->GetLastConflict().message.c_str());
        }
        ImGui::PopStyleColor();
        ImGui::SameLine();
    }

    DrawPlayToolbar();

    if (show_scene_label) {
        ImGui::SameLine(0.0f, gap * 0.5f);
        ImGui::TextDisabled("%s", scene_label.c_str());
    }
    ImGui::Dummy(ImVec2(1.0f, 1.0f));

    last_topbar_metrics_ = EditorWorkspaceTopBarMetrics{
            collapse_to_dropdown,
            window_w,
            left_menu_end_x,
            ws_start_x,
            ws_end_x,
            play_start_x,
            play_end_x,
    };
}

void Editor::DrawSaveLayoutAsDialog() {
    if (open_save_layout_as_modal_) {
        ImGui::OpenPopup("Save Layout As");
        open_save_layout_as_modal_ = false;
    }
    if (ImGui::BeginPopupModal("Save Layout As", nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        ImGui::TextUnformatted("Save the current dock layout and panel visibility as a custom workspace:");
        ImGui::SetNextItemWidth(320.0f);
        const bool enter_pressed = ImGui::InputText(
                "##save_layout_name", save_layout_name_buf_.data(), save_layout_name_buf_.size(),
                ImGuiInputTextFlags_EnterReturnsTrue);
        if (!save_layout_error_.empty()) {
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "%s", save_layout_error_.c_str());
        }
        if (ImGui::Button("Save") || enter_pressed) {
            std::string err;
            const bool ok = save_layout_as_for_conflict_resolution_
                                    ? ResolveWorkspaceConflictSaveAs(save_layout_name_buf_.data(), nullptr, &err)
                                    : SaveCurrentLayoutAs(save_layout_name_buf_.data(), nullptr, &err);
            if (ok) {
                save_layout_error_.clear();
                save_layout_as_for_conflict_resolution_ = false;
                ImGui::CloseCurrentPopup();
            } else {
                save_layout_error_ = err;
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
            save_layout_error_.clear();
            const bool reopen_conflict =
                    save_layout_as_for_conflict_resolution_ && HasPendingWorkspaceConflict() &&
                    !pending_conflict_switch_target_id_.empty();
            save_layout_as_for_conflict_resolution_ = false;
            ImGui::CloseCurrentPopup();
            if (reopen_conflict) {
                open_workspace_conflict_modal_ = true;
            }
        }
        ImGui::EndPopup();
    }
}

void Editor::DrawWorkspaceConflictDialog() {
    if (open_workspace_conflict_modal_) {
        ImGui::OpenPopup("Workspace Save Conflict");
        open_workspace_conflict_modal_ = false;
    }
    if (ImGui::BeginPopupModal("Workspace Save Conflict", nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        const EditorWorkspaceConflictInfo conflict = GetActiveWorkspaceConflict();
        if (!conflict.detected) {
            ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
            return;
        }
        std::string conflict_name = conflict.conflicting_workspace_id;
        if (workspace_manager_ != nullptr) {
            if (const auto* rec = workspace_manager_->FindWorkspace(conflict.conflicting_workspace_id)) {
                conflict_name = rec->display_name;
            }
        }
        ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.0f),
                           "Workspace '%s' was modified on disk by another instance.",
                           conflict_name.c_str());
        ImGui::PushTextWrapPos(480.0f);
        ImGui::TextUnformatted(conflict.message.c_str());
        if (!pending_conflict_switch_target_id_.empty()) {
            std::string target_name = pending_conflict_switch_target_id_;
            if (workspace_manager_ != nullptr) {
                if (const auto* rec = workspace_manager_->FindWorkspace(pending_conflict_switch_target_id_)) {
                    target_name = rec->display_name;
                }
            }
            ImGui::TextDisabled("Workspace switch to '%s' is paused until this conflict is resolved.",
                                target_name.c_str());
        }
        if (!workspace_conflict_error_.empty() && workspace_conflict_error_ != conflict.message) {
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "%s",
                               workspace_conflict_error_.c_str());
        }
        ImGui::PopTextWrapPos();
        ImGui::Separator();

        if (ImGui::Button("Reload From Disk")) {
            std::string err;
            if (ResolveWorkspaceConflictReload(&err)) {
                ImGui::CloseCurrentPopup();
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Save As New Preset...")) {
            save_layout_name_buf_.fill('\0');
            save_layout_error_.clear();
            save_layout_as_for_conflict_resolution_ = true;
            open_save_layout_as_modal_ = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        const bool ws_matches = (active_workspace_id_ == conflict.conflicting_workspace_id);
        ImGui::BeginDisabled(!ws_matches);
        const std::string overwrite_label = "Overwrite '" + conflict_name + "'##conflict_overwrite";
        if (ImGui::Button(overwrite_label.c_str())) {
            std::string err;
            if (ResolveWorkspaceConflictOverwrite(&err)) {
                ImGui::CloseCurrentPopup();
            }
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
            ResolveWorkspaceConflictCancel();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void Editor::DrawWorkspaceSaveErrorDialog() {
    if (open_workspace_save_error_modal_) {
        ImGui::OpenPopup("Workspace Save Failed");
        open_workspace_save_error_modal_ = false;
    }
    if (ImGui::BeginPopupModal("Workspace Save Failed", nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        if (!HasPendingWorkspaceSaveError()) {
            ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
            return;
        }
        const std::string active_name = GetActiveWorkspaceDisplayName();
        std::string target_name = pending_save_error_switch_target_id_;
        if (workspace_manager_ != nullptr) {
            if (const auto* rec = workspace_manager_->FindWorkspace(pending_save_error_switch_target_id_)) {
                target_name = rec->display_name;
            }
        }
        ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                           "Failed to save workspace '%s' before switching.",
                           active_name.c_str());
        ImGui::PushTextWrapPos(480.0f);
        ImGui::TextUnformatted(workspace_save_error_message_.c_str());
        ImGui::TextDisabled(
                "Workspace switch to '%s' is paused so your unsaved layout changes are not lost.",
                target_name.c_str());
        ImGui::PopTextWrapPos();
        ImGui::Separator();

        if (ImGui::Button("Retry Save & Switch")) {
            std::string err;
            if (ResolveWorkspaceSaveErrorRetry(&err) || HasPendingWorkspaceConflict()) {
                ImGui::CloseCurrentPopup();
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Discard Changes & Switch")) {
            ResolveWorkspaceSaveErrorDiscardAndSwitch();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
            ResolveWorkspaceSaveErrorCancel();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void Editor::DrawManageLayoutsDialog() {
    if (open_manage_layouts_modal_) {
        ImGui::OpenPopup("Manage Layouts");
        open_manage_layouts_modal_ = false;
    }
    if (ImGui::BeginPopupModal("Manage Layouts", nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        const EditorWorkspaceConflictInfo conflict = GetActiveWorkspaceConflict();
        if (workspace_manager_ != nullptr && conflict.detected) {
            std::string conflict_name = conflict.conflicting_workspace_id;
            if (const auto* rec = workspace_manager_->FindWorkspace(conflict.conflicting_workspace_id)) {
                conflict_name = rec->display_name;
            }
            const bool ws_matches = (active_workspace_id_ == conflict.conflicting_workspace_id);
            ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.0f),
                               "External workspace modification detected (%s):",
                               conflict_name.c_str());
            ImGui::PushTextWrapPos(460.0f);
            ImGui::TextUnformatted(conflict.message.c_str());
            if (!ws_matches) {
                ImGui::TextColored(
                        ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                        "Active workspace '%s' does not match conflicting workspace '%s'; "
                        "direct overwrite is blocked.",
                        active_workspace_id_.c_str(), conflict.conflicting_workspace_id.c_str());
            }
            ImGui::PopTextWrapPos();
            if (ImGui::Button("Reload From Disk")) {
                std::string err;
                if (!ResolveWorkspaceConflictReload(&err)) {
                    manage_layouts_error_ = err;
                } else {
                    manage_layouts_error_.clear();
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Save As New Preset...")) {
                save_layout_name_buf_.fill('\0');
                save_layout_error_.clear();
                save_layout_as_for_conflict_resolution_ = true;
                open_save_layout_as_modal_ = true;
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(!ws_matches);
            const std::string overwrite_btn = "Overwrite '" + conflict_name + "'##manage_overwrite";
            if (ImGui::Button(overwrite_btn.c_str())) {
                std::string err;
                if (!ResolveWorkspaceConflictOverwrite(&err)) {
                    manage_layouts_error_ = err;
                } else {
                    manage_layouts_error_.clear();
                }
            }
            ImGui::EndDisabled();
            ImGui::Separator();
        }

        ImGui::TextUnformatted("Custom Workspaces:");
        if (workspace_manager_ != nullptr) {
            const auto custom_list = workspace_manager_->ListCustomWorkspaces();
            if (custom_list.empty()) {
                ImGui::TextDisabled("No custom layouts saved yet. Use View -> Layouts -> Save Layout As...");
            } else {
                for (const auto& rec : custom_list) {
                    ImGui::PushID(rec.id.c_str());
                    const bool is_active = (active_workspace_id_ == rec.id);
                    if (manage_layouts_rename_id_ == rec.id) {
                        ImGui::SetNextItemWidth(200.0f);
                        const bool confirm = ImGui::InputText(
                                "##rename_input", manage_layouts_rename_buf_.data(),
                                manage_layouts_rename_buf_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Apply") || confirm) {
                            std::string err;
                            if (RenameCustomWorkspace(rec.id, manage_layouts_rename_buf_.data(), &err)) {
                                manage_layouts_rename_id_.clear();
                                manage_layouts_error_.clear();
                            } else {
                                manage_layouts_error_ = err;
                            }
                        }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Cancel")) {
                            manage_layouts_rename_id_.clear();
                            manage_layouts_error_.clear();
                        }
                    } else {
                        ImGui::Text("%s%s", rec.display_name.c_str(), is_active ? " (active)" : "");
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Load")) {
                            SwitchWorkspace(rec.id);
                        }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Rename")) {
                            manage_layouts_rename_id_ = rec.id;
                            manage_layouts_rename_buf_.fill('\0');
                            std::snprintf(manage_layouts_rename_buf_.data(),
                                          manage_layouts_rename_buf_.size(),
                                          "%s", rec.display_name.c_str());
                            manage_layouts_error_.clear();
                        }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Delete")) {
                            std::string err;
                            if (!DeleteCustomWorkspace(rec.id, &err)) {
                                manage_layouts_error_ = err;
                            } else {
                                manage_layouts_error_.clear();
                            }
                        }
                    }
                    ImGui::PopID();
                }
            }
        }

        if (!manage_layouts_error_.empty()) {
            ImGui::Separator();
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "%s", manage_layouts_error_.c_str());
        }

        ImGui::Separator();
        if (ImGui::Button("Restore Factory Built-ins")) {
            RestoreFactoryLayout();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Resets the 5 built-in presets to factory defaults; preserves custom layouts.");
        }
        ImGui::SameLine();
        if (ImGui::Button("Close")) {
            manage_layouts_rename_id_.clear();
            manage_layouts_error_.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void Editor::DrawViewMenu() {
    if (!ImGui::BeginMenu("View")) {
        return;
    }

    if (ImGui::BeginMenu("Layouts")) {
        DrawWorkspacePopupMenuItems();
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Panels")) {
        auto draw_category = [this](EditorPanelCategory category) {
            for (const auto& desc : GetEditorPanelRegistry()) {
                if (desc.category != category) {
                    continue;
                }
                auto* window = Object::PointerCastTo<ImGuiWindow>(FindEditorPanelNodeById(desc.id));
                if (window == nullptr) {
                    continue;
                }
                if (!window->IsClosable()) {
                    ImGui::BeginDisabled();
                    bool always_open = true;
                    ImGui::MenuItem(desc.display_name, nullptr, &always_open, false);
                    ImGui::EndDisabled();
                } else {
                    bool open = window->IsOpened();
                    if (ImGui::MenuItem(desc.display_name, nullptr, &open)) {
                        if (open) {
                            EnsurePanelDockedForOpen(desc.id);
                        }
                        window->SetOpen(open);
                    }
                }
            }
        };

        draw_category(EditorPanelCategory::Core);
        ImGui::Separator();
        draw_category(EditorPanelCategory::Simulation);
        ImGui::Separator();
        draw_category(EditorPanelCategory::Tools);
        ImGui::EndMenu();
    }

    ImGui::Separator();
    bool locked = dock_layout_locked_;
    if (ImGui::MenuItem("Lock Dock Layout", nullptr, &locked)) {
        SetDockLayoutLocked(locked);
    }

    const bool can_toggle_viewports = imgui_manager_ != nullptr && !imgui_manager_->IsHeadless();
    bool os_viewports = IsOsFloatingViewportsEnabled();
    if (ImGui::MenuItem("Allow OS Floating Windows", nullptr, &os_viewports, can_toggle_viewports)) {
        SetOsFloatingViewportsEnabled(os_viewports);
    }

    ImGui::Separator();
    bool panel_maximized = IsPanelMaximized();
    if (ImGui::MenuItem("Maximize Panel", "Shift+Space", &panel_maximized)) {
        ToggleMaximizePanel();
    }
    bool bottom_drawer_visible = !bottom_drawer_collapsed_;
    if (ImGui::MenuItem("Show Bottom Drawer", "Ctrl+`", &bottom_drawer_visible)) {
        SetBottomDrawerCollapsed(!bottom_drawer_visible);
    }

    ImGui::EndMenu();
}

void Editor::DrawPanelViewMenuItems(Node* node) {
    if (node == nullptr) {
        return;
    }

    if (auto* window = Object::PointerCastTo<ImGuiWindow>(node)) {
        if (!window->IsClosable()) {
            ImGui::BeginDisabled();
            bool always_open = true;
            ImGui::MenuItem(window->GetImGuiWindowTitle().c_str(), nullptr, &always_open, false);
            ImGui::EndDisabled();
        } else {
            bool open = window->IsOpened();
            if (ImGui::MenuItem(window->GetImGuiWindowTitle().c_str(), nullptr, &open)) {
                if (open) {
                    EnsurePanelDockedForOpen(window->GetCanonicalDockName());
                }
                window->SetOpen(open);
            }
        }
    }

    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        DrawPanelViewMenuItems(node->GetChild(static_cast<int>(i)));
    }
}

void Editor::HandleGlobalShortcuts() {
    if (scene_file_dialog_mode_ != SceneFileDialogMode::None ||
        ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
        return;
    }

    const bool ctrl_down = Input::GetInstance()->GetKeyHeld(KeyCode::LeftCtrl) ||
                           Input::GetInstance()->GetKeyHeld(KeyCode::RightCtrl) ||
                           ImGui::GetIO().KeyCtrl;
    const bool shift_down = Input::GetInstance()->GetKeyHeld(KeyCode::LeftShift) ||
                            Input::GetInstance()->GetKeyHeld(KeyCode::RightShift) ||
                            ImGui::GetIO().KeyShift;
    const bool alt_down = Input::GetInstance()->GetKeyHeld(KeyCode::LeftAlt) ||
                          Input::GetInstance()->GetKeyHeld(KeyCode::RightAlt) ||
                          ImGui::GetIO().KeyAlt;
    const bool s_down = Input::GetInstance()->GetKeyHeld(KeyCode::S) ||
                        ImGui::IsKeyDown(ImGuiKey_S);
    const bool z_down = Input::GetInstance()->GetKeyHeld(KeyCode::Z) ||
                        ImGui::IsKeyDown(ImGuiKey_Z);
    const bool y_down = Input::GetInstance()->GetKeyHeld(KeyCode::Y) ||
                        ImGui::IsKeyDown(ImGuiKey_Y);

    if (!z_down) {
        z_shortcut_consumed_by_undo_ = false;
        z_shortcut_consumed_by_redo_ = false;
    }

    const bool want_text_input = ImGui::GetIO().WantTextInput;
    const bool save_shortcut_down = ctrl_down && !shift_down && !alt_down && s_down;
    if (save_shortcut_down && !save_shortcut_down_ && !want_text_input) {
        SaveCurrentScene();
    }
    save_shortcut_down_ = save_shortcut_down;

    const bool undo_down = ctrl_down && !shift_down && !alt_down && z_down;
    if (undo_down && !undo_shortcut_down_ && !z_shortcut_consumed_by_redo_ && !want_text_input) {
        UndoSceneCommand();
        z_shortcut_consumed_by_undo_ = true;
    }
    undo_shortcut_down_ = undo_down;

    const bool redo_y_down = ctrl_down && !shift_down && !alt_down && y_down;
    if (redo_y_down && !redo_shortcut_down_ && !want_text_input) {
        RedoSceneCommand();
    }
    redo_shortcut_down_ = redo_y_down;

    const bool redo_shift_z_down = ctrl_down && shift_down && !alt_down && z_down;
    if (redo_shift_z_down && !redo_shift_z_shortcut_down_ && !z_shortcut_consumed_by_undo_ && !want_text_input) {
        RedoSceneCommand();
        z_shortcut_consumed_by_redo_ = true;
    }
    redo_shift_z_shortcut_down_ = redo_shift_z_down;

    // Alt+1..5 workspace preset switching (P1-1 non-destructive; ignored while typing in text inputs).
    static constexpr std::array<KeyCode, 5> kDigitKeyCodes = {
            KeyCode::D1, KeyCode::D2, KeyCode::D3, KeyCode::D4, KeyCode::D5};
    static constexpr std::array<ImGuiKey, 5> kDigitImGuiKeys = {
            ImGuiKey_1, ImGuiKey_2, ImGuiKey_3, ImGuiKey_4, ImGuiKey_5};
    const auto& specs = GetAllEditorWorkspaceLayoutSpecs();
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const bool digit_down = Input::GetInstance()->GetKeyHeld(kDigitKeyCodes[i]) ||
                                ImGui::IsKeyDown(kDigitImGuiKeys[i]);
        const bool combo_down = alt_down && !ctrl_down && digit_down;
        if (combo_down && !workspace_shortcut_down_[i] && !want_text_input) {
            SwitchWorkspace(specs[i].id);
        }
        workspace_shortcut_down_[i] = combo_down;
    }

    // Shift+Space temporary panel/viewport maximize toggle (non-destructive, ignored in text inputs).
    const bool space_down = Input::GetInstance()->GetKeyHeld(KeyCode::Space) ||
                            ImGui::IsKeyDown(ImGuiKey_Space);
    const bool maximize_combo_down = shift_down && !ctrl_down && !alt_down && space_down;
    if (maximize_combo_down && !maximize_shortcut_down_ && !want_text_input) {
        ToggleMaximizePanel();
    }
    maximize_shortcut_down_ = maximize_combo_down;

    // Ctrl+` temporary bottom drawer collapse/restore toggle (non-destructive, ignored in text inputs).
    const bool grave_down = Input::GetInstance()->GetKeyHeld(KeyCode::GraveAccent) ||
                            ImGui::IsKeyDown(ImGuiKey_GraveAccent);
    const bool drawer_combo_down = ctrl_down && !alt_down && !shift_down && grave_down;
    if (drawer_combo_down && !bottom_drawer_shortcut_down_ && !want_text_input) {
        ToggleBottomDrawer();
    }
    bottom_drawer_shortcut_down_ = drawer_combo_down;
}

Node* Editor::ResolveSelectionAfterCommand(Node* edited_scene_root, ObjectID previous_selected_id) {
    if (edited_scene_root == nullptr) {
        return nullptr;
    }
    if (!previous_selected_id.IsNull()) {
        auto* previous = Object::PointerCastTo<Node>(ObjectDB::GetInstance(previous_selected_id));
        if (previous != nullptr && !previous->IsDeletedInUndo() &&
            (previous == edited_scene_root || edited_scene_root->IsAncestorOf(previous))) {
            return previous;
        }
    }
    return edited_scene_root;
}

void Editor::UndoSceneCommand() {
    if (IsPlayActiveOrResetPending()) {
        return;
    }
    const std::vector<ObjectID> previous_selected_ids = selected_ids_;
    if (engine_context_ == nullptr || !engine_context_->UndoSceneCommand()) {
        return;
    }
    Node* edited_root = GetEditedSceneRoot();
    std::vector<Node*> live_nodes;
    for (const ObjectID prev_id : previous_selected_ids) {
        if (auto* prev = Object::PointerCastTo<Node>(ObjectDB::GetInstance(prev_id));
            prev != nullptr && !prev->IsDeletedInUndo() && edited_root != nullptr &&
            (prev == edited_root || edited_root->IsAncestorOf(prev))) {
            live_nodes.push_back(prev);
        }
    }
    if (live_nodes.empty()) {
        SetSelected(ResolveSelectionAfterCommand(edited_root, ObjectID{}));
    } else {
        SetSelectedNodes(live_nodes, live_nodes.back());
    }
    RefreshResourcePanel();
}

void Editor::RedoSceneCommand() {
    if (IsPlayActiveOrResetPending()) {
        return;
    }
    const std::vector<ObjectID> previous_selected_ids = selected_ids_;
    if (engine_context_ == nullptr || !engine_context_->RedoSceneCommand()) {
        return;
    }
    Node* edited_root = GetEditedSceneRoot();
    std::vector<Node*> live_nodes;
    for (const ObjectID prev_id : previous_selected_ids) {
        if (auto* prev = Object::PointerCastTo<Node>(ObjectDB::GetInstance(prev_id));
            prev != nullptr && !prev->IsDeletedInUndo() && edited_root != nullptr &&
            (prev == edited_root || edited_root->IsAncestorOf(prev))) {
            live_nodes.push_back(prev);
        }
    }
    if (live_nodes.empty()) {
        SetSelected(ResolveSelectionAfterCommand(edited_root, ObjectID{}));
    } else {
        SetSelectedNodes(live_nodes, live_nodes.back());
    }
    RefreshResourcePanel();
}

void Editor::DrawUnsavedSceneDialog() {
    if (request_unsaved_scene_dialog_) {
        ImGui::OpenPopup("Unsaved Scene");
        request_unsaved_scene_dialog_ = false;
    }

    if (!ImGui::BeginPopupModal("Unsaved Scene",
                                nullptr,
                                ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    ImGui::TextUnformatted("The current scene has unsaved changes.");
    ImGui::TextUnformatted("Save before switching scenes?");
    ImGui::Separator();

    if (ImGui::Button("Save")) {
        if (!HasCurrentScenePath()) {
            OpenSceneFileDialog(SceneFileDialogMode::SaveAs);
            ImGui::CloseCurrentPopup();
        } else if (SaveCurrentScene()) {
            if (pending_quit_request_) {
                pending_quit_request_ = false;
                if (SceneTree* scene_tree = GetTreeOrNull(); scene_tree != nullptr) {
                    scene_tree->ConfirmQuit();
                }
            } else {
                ContinuePendingSceneSwitch();
            }
            ImGui::CloseCurrentPopup();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Don't Save")) {
        if (pending_quit_request_) {
            ClearSceneDirty();
            pending_quit_request_ = false;
            SaveCurrentSceneViewState();
            if (SceneTree* scene_tree = GetTreeOrNull(); scene_tree != nullptr) {
                scene_tree->ConfirmQuit();
            }
        } else {
            ContinuePendingSceneSwitch();
        }
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) {
        pending_scene_switch_action_ = nullptr;
        if (pending_quit_request_) {
            pending_quit_request_ = false;
            if (SceneTree* scene_tree = GetTreeOrNull(); scene_tree != nullptr) {
                scene_tree->CancelQuit();
            }
        }
        ImGui::CloseCurrentPopup();
    }

    ImGui::EndPopup();
}

void Editor::RequestPlayError(std::string message) {
    play_error_dialog_message_ = message.empty() ? "Scene playback failed." : std::move(message);
    request_play_error_dialog_ = true;
}

void Editor::DrawPlayErrorDialog() {
    if (request_play_error_dialog_) {
        ImGui::OpenPopup("Play Error");
        request_play_error_dialog_ = false;
    }

    if (!ImGui::BeginPopupModal("Play Error",
                                nullptr,
                                ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 36.0f);
    ImGui::TextUnformatted(play_error_dialog_message_.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Separator();
    if (ImGui::Button("Close")) {
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void Editor::RequestExportNotice(std::string title, std::string message) {
    export_notice_dialog_title_ = title.empty() ? "Export Flattened Snapshot" : std::move(title);
    export_notice_dialog_message_ = std::move(message);
    request_export_notice_dialog_ = true;
}

void Editor::DrawExportNoticeDialog() {
    if (request_export_notice_dialog_) {
        ImGui::OpenPopup("Export Flattened Snapshot Notice");
        request_export_notice_dialog_ = false;
    }

    if (!ImGui::BeginPopupModal("Export Flattened Snapshot Notice",
                                nullptr,
                                ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    if (!export_notice_dialog_title_.empty()) {
        ImGui::TextUnformatted(export_notice_dialog_title_.c_str());
        ImGui::Separator();
    }
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 38.0f);
    ImGui::TextUnformatted(export_notice_dialog_message_.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Separator();
    if (ImGui::Button("Close")) {
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void Editor::DrawLossyReplaceConfirmDialog() {
    if (request_lossy_replace_confirm_dialog_) {
        ImGui::OpenPopup("Confirm Scene Instance Replacement");
        request_lossy_replace_confirm_dialog_ = false;
    }

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    if (viewport != nullptr) {
        ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
    }
    ImGui::SetNextWindowSizeConstraints({480.0f, 0.0f}, {660.0f, 520.0f});

    if (!ImGui::BeginPopupModal("Confirm Scene Instance Replacement",
                                nullptr,
                                ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    Node* edited_root = GetEditedSceneRoot();
    auto* target = Object::PointerCastTo<Node>(ObjectDB::GetInstance(pending_lossy_replace_node_id_));
    if (target == nullptr || target->IsDeletedInUndo() || edited_root == nullptr ||
        (target != edited_root && !edited_root->IsAncestorOf(target)) ||
        IsSceneTreeReadOnly() || pending_lossy_replace_path_.empty()) {
        CancelPendingLossyReplace();
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return;
    }

    const std::string owner_path =
            (engine_context_ != nullptr && !engine_context_->GetSceneSourcePath().empty())
                    ? engine_context_->GetSceneSourcePath()
                    : current_scene_path_;
    const ReplaceSceneInstancePreview preview = SceneAuthoring::InspectReplaceSceneInstance(
            target, pending_lossy_replace_path_, edited_root, owner_path, IsSceneTreeReadOnly());
    pending_lossy_replace_preview_ = preview;
    if (!preview.valid) {
        SetAuthoringStatusNotice(true, preview.reason);
        CancelPendingLossyReplace();
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return;
    }

    ImGui::TextColored({0.96f, 0.74f, 0.26f, 1.0f},
                       "%s Potential data loss on scene instance replacement",
                       ICON_MDI_ALERT);
    ImGui::Separator();
    ImGui::Text("Instance: %s", target->GetName().c_str());
    if (!preview.old_scene_path.empty()) {
        ImGui::TextDisabled("From: %s", preview.old_scene_path.c_str());
    }
    ImGui::Text("To:   %s", preview.new_scene_path.c_str());
    ImGui::Spacing();

    if (preview.compatible_override_count > 0) {
        ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f},
                           "%s %zu compatible override(s) will be preserved.",
                           ICON_MDI_CHECK_CIRCLE,
                           preview.compatible_override_count);
    }

    constexpr std::size_t kMaxListedItems = 8;
    if (!preview.incompatible_overrides.empty()) {
        ImGui::TextColored({0.96f, 0.74f, 0.26f, 1.0f},
                           "%s %zu incompatible override(s) will be dropped:",
                           ICON_MDI_ALERT,
                           preview.incompatible_overrides.size());
        ImGui::Indent();
        const std::size_t show_count = std::min(preview.incompatible_overrides.size(), kMaxListedItems);
        for (std::size_t i = 0; i < show_count; ++i) {
            ImGui::BulletText("%s", preview.incompatible_overrides[i].c_str());
        }
        if (preview.incompatible_overrides.size() > show_count) {
            ImGui::TextDisabled("... and %zu more override(s)",
                                preview.incompatible_overrides.size() - show_count);
        }
        ImGui::Unindent();
    }

    if (preview.local_child_count > 0) {
        ImGui::TextColored({0.96f, 0.74f, 0.26f, 1.0f},
                           "%s %zu local child node(s) attached inside '%s' will be detached:",
                           ICON_MDI_ALERT,
                           preview.local_child_count,
                           target->GetName().c_str());
        ImGui::Indent();
        const std::size_t show_count = std::min(preview.local_child_paths.size(), kMaxListedItems);
        for (std::size_t i = 0; i < show_count; ++i) {
            ImGui::BulletText("%s", preview.local_child_paths[i].c_str());
        }
        if (preview.local_child_paths.size() > show_count) {
            ImGui::TextDisabled("... and %zu more local child(ren)",
                                preview.local_child_paths.size() - show_count);
        }
        ImGui::Unindent();
    }

    ImGui::Spacing();
    ImGui::TextDisabled("A single Undo (Ctrl+Z) restores the original instance, its overrides, and all local children.");
    ImGui::Separator();

    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.68f, 0.44f, 0.10f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.80f, 0.54f, 0.14f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.58f, 0.36f, 0.08f, 1.0f));
    if (ImGui::Button(ICON_MDI_SWAP_HORIZONTAL " Replace Anyway", {168.0f, 0.0f})) {
        ConfirmPendingLossyReplace();
        ImGui::CloseCurrentPopup();
    }
    ImGui::PopStyleColor(3);
    ImGui::SameLine();
    if (ImGui::IsWindowAppearing()) {
        ImGui::SetItemDefaultFocus();
    }
    if (ImGui::Button("Cancel", {100.0f, 0.0f}) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        CancelPendingLossyReplace();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void Editor::DrawProjectLoadDialog() {
    if (request_project_load_dialog_) {
        ImGui::OpenPopup("Preparing Project");
        request_project_load_dialog_ = false;
    }

    if (!ImGui::BeginPopupModal("Preparing Project",
                                nullptr,
                                ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    if (project_load_succeeded_) {
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return;
    }

    ProjectHookSnapshot snapshot;
    if (project_hook_runner_ != nullptr && project_load_error_.empty()) {
        snapshot = project_hook_runner_->GetSnapshot();
    }

    ImGui::TextUnformatted(active_project_hook_path_.c_str());
    ImGui::Separator();
    const std::string message = !project_load_error_.empty()
                                        ? project_load_error_
                                        : (!snapshot.message.empty()
                                                   ? snapshot.message
                                                   : "Preparing project resources...");
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 36.0f);
    ImGui::TextUnformatted(message.c_str());
    if (!snapshot.error.empty() && project_load_error_.empty()) {
        ImGui::TextUnformatted(snapshot.error.c_str());
    }
    ImGui::PopTextWrapPos();

    char progress_text[96]{};
    float progress = 0.0f;
    if (snapshot.total > 0) {
        progress = std::clamp(static_cast<float>(snapshot.current) /
                                      static_cast<float>(snapshot.total),
                              0.0f,
                              1.0f);
        std::snprintf(progress_text,
                      sizeof(progress_text),
                      "%.1f / %.1f MiB",
                      static_cast<double>(snapshot.current) / (1024.0 * 1024.0),
                      static_cast<double>(snapshot.total) / (1024.0 * 1024.0));
    } else {
        std::snprintf(progress_text, sizeof(progress_text), "Working...");
    }
    ImGui::ProgressBar(progress, ImVec2(ImGui::GetFontSize() * 30.0f, 0.0f), progress_text);
    ImGui::Separator();

    if (snapshot.state == ProjectHookState::Running) {
        if (ImGui::Button("Cancel")) {
            project_hook_start_pending_ = false;
            project_hook_runner_->Cancel();
        }
    } else {
        if (ImGui::Button("Retry")) {
            BeginCurrentProjectLoad();
        }
        ImGui::SameLine();
        if (ImGui::Button("Close")) {
            ImGui::CloseCurrentPopup();
        }
    }

    ImGui::EndPopup();
}

void Editor::HandleQuitRequest() {
    SceneTree* scene_tree = GetTreeOrNull();
    if (scene_tree == nullptr || !scene_tree->IsQuitRequested() || pending_quit_request_) {
        return;
    }

    if (IsSceneDirty()) {
        pending_quit_request_ = true;
        pending_scene_switch_action_ = nullptr;
        request_unsaved_scene_dialog_ = true;
        return;
    }

    SaveCurrentSceneViewState();
    scene_tree->ConfirmQuit();
}

void Editor::RequestSceneSwitch(std::function<void()> action) {
    if (!action) {
        return;
    }

    if (IsSceneDirty()) {
        pending_scene_switch_action_ = std::move(action);
        request_unsaved_scene_dialog_ = true;
        return;
    }

    SaveCurrentSceneViewState();
    action();
}

void Editor::ContinuePendingSceneSwitch() {
    if (!pending_scene_switch_action_) {
        return;
    }

    auto action = std::move(pending_scene_switch_action_);
    pending_scene_switch_action_ = nullptr;
    SaveCurrentSceneViewState();
    action();
}

void Editor::OpenExportTrajectoryDialog() {
    OpenSceneFileDialog(SceneFileDialogMode::ExportTrajectory);
}

void Editor::OpenImportTrajectoryDialog() {
    OpenSceneFileDialog(SceneFileDialogMode::ImportTrajectory);
}

void Editor::OpenSceneFileDialog(SceneFileDialogMode mode) {
    if (file_browser_ == nullptr) {
        return;
    }
    if ((mode == SceneFileDialogMode::AddScene ||
         mode == SceneFileDialogMode::ExportFlattened ||
         mode == SceneFileDialogMode::ExportSceneBundleDir ||
         mode == SceneFileDialogMode::ExportTrajectory ||
         mode == SceneFileDialogMode::ImportTrajectory) &&
        IsPlayActiveOrResetPending()) {
        LOG_WARN("Cannot open dialog while Scene Play is active.");
        return;
    }

    scene_file_dialog_mode_ = mode;
    if (mode == SceneFileDialogMode::SaveAs ||
        mode == SceneFileDialogMode::ExportFlattened ||
        mode == SceneFileDialogMode::ExportTrajectory) {
        file_browser_->SetFlags(ImGuiFileBrowserFlags_EnterNewFilename);
    } else if (mode == SceneFileDialogMode::ExportSceneBundleDir ||
               mode == SceneFileDialogMode::VerifySceneBundleDir ||
               mode == SceneFileDialogMode::DiffBaselineBundleDir ||
               mode == SceneFileDialogMode::DiffTargetBundleDir) {
        file_browser_->SetFlags(ImGuiFileBrowserFlags_SelectDirectory | ImGuiFileBrowserFlags_CreateNewDir);
    } else {
        file_browser_->SetFlags(0);
    }

    if (mode == SceneFileDialogMode::SaveAs) {
        file_browser_->SetTitle("Save Scene");
        file_browser_->SetOkText("Save");
        file_browser_->SetFileFilters({".jscn"});
    } else if (mode == SceneFileDialogMode::ExportFlattened) {
        file_browser_->SetTitle("Export Flattened Snapshot");
        file_browser_->SetOkText("Export");
        file_browser_->SetFileFilters({".jscn"});
    } else if (mode == SceneFileDialogMode::ExportSceneBundleDir) {
        file_browser_->SetTitle("Select Scene Bundle Output Directory");
        file_browser_->SetOkText("Select");
        file_browser_->ClearFilters();
    } else if (mode == SceneFileDialogMode::VerifySceneBundleDir) {
        file_browser_->SetTitle("Select Scene Bundle Directory to Verify");
        file_browser_->SetOkText("Verify");
        file_browser_->ClearFilters();
    } else if (mode == SceneFileDialogMode::DiffBaselineBundleDir) {
        file_browser_->SetTitle("Select Baseline Scene Bundle Directory");
        file_browser_->SetOkText("Select");
        file_browser_->ClearFilters();
    } else if (mode == SceneFileDialogMode::DiffTargetBundleDir) {
        file_browser_->SetTitle("Select Target Scene Bundle Directory");
        file_browser_->SetOkText("Select");
        file_browser_->ClearFilters();
    } else if (mode == SceneFileDialogMode::ExportTrajectory) {
        file_browser_->SetTitle("Export Trajectory (.gtraj.json)");
        file_browser_->SetOkText("Export");
        file_browser_->SetFileFilters({".gtraj.json", ".json"});
    } else if (mode == SceneFileDialogMode::ImportTrajectory) {
        file_browser_->SetTitle("Import Trajectory (.gtraj.json)");
        file_browser_->SetOkText("Import");
        file_browser_->SetFileFilters({".gtraj.json", ".json"});
    } else if (mode == SceneFileDialogMode::AddScene) {
        file_browser_->SetTitle("Add Scene");
        file_browser_->SetOkText("Add");
        file_browser_->SetFileFilters({".jscn"});
    } else if (mode == SceneFileDialogMode::Import) {
        file_browser_->SetTitle("Import Robot");
        file_browser_->SetOkText("Import");
        file_browser_->SetFileFilters({".urdf", ".mjcf", ".xml"});
    } else {
        file_browser_->SetTitle("Load Scene");
        file_browser_->SetOkText("Load");
        file_browser_->SetFileFilters({".jscn", ".urdf", ".mjcf", ".xml"});
    }

    std::string browser_path = ProjectSettings::GetInstance()->GetProjectPath();
    if (!browser_path.empty()) {
        file_browser_->SetPwd(browser_path);
    }

    file_browser_->Open();
}

void Editor::HandleSceneFileDialogSelection() {
    if (scene_file_dialog_mode_ == SceneFileDialogMode::None || file_browser_ == nullptr) {
        return;
    }

    if (!file_browser_->IsOpened() && !file_browser_->HasSelected()) {
        scene_file_dialog_mode_ = SceneFileDialogMode::None;
        ResetFileDialogDefaults();
        return;
    }

    if (!file_browser_->HasSelected()) {
        return;
    }

    std::filesystem::path selected_path = file_browser_->GetSelected();
    if ((scene_file_dialog_mode_ == SceneFileDialogMode::SaveAs ||
         scene_file_dialog_mode_ == SceneFileDialogMode::ExportFlattened) &&
        ToLower(selected_path.extension().string()) != ".jscn") {
        selected_path += ".jscn";
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::ExportTrajectory) {
        const std::string lower_name = ToLower(selected_path.filename().string());
        const bool has_gtraj = lower_name.size() >= 11 &&
                               lower_name.compare(lower_name.size() - 11, 11, ".gtraj.json") == 0;
        const bool has_json = ToLower(selected_path.extension().string()) == ".json";
        if (!has_gtraj && !has_json) {
            selected_path += ".gtraj.json";
        }
    }

    const std::string scene_path = ProjectSettings::GetInstance()->LocalizePath(selected_path.string());
    if (scene_file_dialog_mode_ == SceneFileDialogMode::SaveAs) {
        const std::string previous_scene_path = current_scene_path_;
        if (SaveEditedScene(scene_path)) {
            current_scene_path_ = scene_path;
            if (engine_context_ != nullptr) {
                engine_context_->SetScenePath(current_scene_path_);
            }
            SaveCurrentSceneViewState();
            ClearSceneDirty();
            RecordLoadedDependencyDiskState();
            if (scene_bundle_panel_ != nullptr) {
                if (!previous_scene_path.empty() && previous_scene_path != current_scene_path_) {
                    scene_bundle_panel_->NotifySceneSwitched(current_scene_path_);
                } else {
                    scene_bundle_panel_->NotifySceneSavedOrChanged();
                }
            }
            if (asset_browser_panel_ != nullptr) {
                asset_browser_panel_->NotifyAssetModified(current_scene_path_);
            }
            LOG_INFO("Saved scene: {}", current_scene_path_);
            if (pending_quit_request_) {
                pending_quit_request_ = false;
                if (SceneTree* scene_tree = GetTreeOrNull(); scene_tree != nullptr) {
                    scene_tree->ConfirmQuit();
                }
            } else {
                ContinuePendingSceneSwitch();
            }
        } else {
            LOG_ERROR("Failed to save scene: {}", scene_path);
        }
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::ExportFlattened) {
        ExportFlattenedSnapshot(scene_path);
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::ExportTrajectory) {
        std::string err;
        if (motion_planning_session_ != nullptr &&
            motion_planning_session_->ExportTrajectoryToJsonFile(selected_path.string(), &err)) {
            LOG_INFO("Exported trajectory: {}", selected_path.string());
        } else {
            const std::string msg = err.empty() ? "Failed to export trajectory." : err;
            LOG_ERROR("Failed to export trajectory '{}': {}", selected_path.string(), msg);
            RequestExportNotice("Export Trajectory Failed", msg);
        }
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::ImportTrajectory) {
        std::string err;
        if (motion_planning_session_ != nullptr &&
            motion_planning_session_->ImportTrajectoryFromJsonFile(selected_path.string(), &err)) {
            LOG_INFO("Imported trajectory: {}", selected_path.string());
        } else {
            const std::string msg = err.empty() ? "Failed to import trajectory." : err;
            LOG_ERROR("Failed to import trajectory '{}': {}", selected_path.string(), msg);
            RequestExportNotice("Import Trajectory Failed", msg);
        }
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::Load) {
        if (IsNativeScenePath(scene_path)) {
            RequestOpenSceneFromPath(scene_path);
        } else {
            RequestImportSceneFromPath(scene_path);
        }
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::AddScene) {
        if (AddSceneToEditedScene(scene_path)) {
            LOG_INFO("Added scene: {}", scene_path);
        } else {
            LOG_ERROR("Failed to add scene: {}", scene_path);
        }
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::Import) {
        RequestImportSceneFromPath(scene_path);
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::ExportSceneBundleDir) {
        if (scene_bundle_panel_ != nullptr) {
            scene_bundle_panel_->SetOutputBundleDir(selected_path.string());
        }
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::VerifySceneBundleDir) {
        if (scene_bundle_panel_ != nullptr) {
            scene_bundle_panel_->SetVerifyBundleDir(selected_path.string());
            scene_bundle_panel_->TriggerVerifyBundleAsync();
        }
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::DiffBaselineBundleDir) {
        if (scene_bundle_panel_ != nullptr) {
            scene_bundle_panel_->SetDiffBaselineDir(selected_path.string());
        }
    } else if (scene_file_dialog_mode_ == SceneFileDialogMode::DiffTargetBundleDir) {
        if (scene_bundle_panel_ != nullptr) {
            scene_bundle_panel_->SetDiffTargetDir(selected_path.string());
        }
    }

    file_browser_->ClearSelected();
    scene_file_dialog_mode_ = SceneFileDialogMode::None;
    ResetFileDialogDefaults();
}

void Editor::ResetFileDialogDefaults() {
    if (file_browser_ == nullptr) {
        return;
    }

    file_browser_->SetFlags(0);
    file_browser_->SetTitle("File Browser");
    file_browser_->SetOkText("OK");
    file_browser_->ClearFilters();
}

bool Editor::IsNativeScenePath(const std::string& path) {
    return ToLower(std::filesystem::path(path).extension().string()) == ".jscn";
}

float Editor::GetStatusBarHeight() const {
    const float scale = GetEffectiveUIScale();
    const float frame_h = ImGui::GetCurrentContext() != nullptr
                                  ? ImGui::GetFrameHeight()
                                  : (22.0f * scale);
    return std::max(24.0f * scale, frame_h + 2.0f);
}

void Editor::DrawStatusBar() {
    last_status_bar_metrics_ = {};
    ImGuiViewport* viewport = ImGui::GetMainViewport();
    if (viewport == nullptr || viewport->Size.x <= 64.0f || viewport->Size.y <= 64.0f) {
        return;
    }

    const float bar_h = GetStatusBarHeight();
    const ImVec2 bar_pos(viewport->Pos.x, viewport->Pos.y + viewport->Size.y - bar_h);
    const ImVec2 bar_size(viewport->Size.x, bar_h);

    ImGui::SetNextWindowPos(bar_pos);
    ImGui::SetNextWindowSize(bar_size);
    ImGui::SetNextWindowViewport(viewport->ID);

    const ImGuiWindowFlags flags =
            ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse |
            ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar |
            ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoSavedSettings |
            ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;

    const float scale = GetEffectiveUIScale();
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f * scale, 2.0f * scale));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f * scale, 2.0f * scale));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImGui::GetStyleColorVec4(ImGuiCol_MenuBarBg));

    if (ImGui::Begin("##GobotEditorStatusBar", nullptr, flags)) {
        last_status_bar_metrics_.visible = true;
        last_status_bar_metrics_.height = bar_h;
        last_status_bar_metrics_.width = bar_size.x;

        const float pad_x = 10.0f * scale;
        const float text_y = (bar_h - ImGui::GetTextLineHeight()) * 0.5f;
        const float btn_h = std::max(18.0f * scale, bar_h - 6.0f * scale);
        const float btn_y = (bar_h - btn_h) * 0.5f;

        // Determine primary status dot color and label.
        ImU32 dot_color = IM_COL32(58, 212, 132, 255);  // Ready green
        std::string status_label = "Ready";
        std::string status_tooltip;
        const bool play_running = IsScenePlaySessionRunning();
        SimulationServer* sim = SimulationServer::HasInstance() ? SimulationServer::GetInstance() : nullptr;
        const bool play_paused = play_running && sim != nullptr && sim->IsPaused();
        const bool has_conflict = workspace_persistence_enabled_ && workspace_manager_ != nullptr &&
                                  workspace_manager_->GetLastConflict().detected;
        if (play_paused) {
            dot_color = IM_COL32(246, 182, 54, 255);
            status_label = "Paused";
        } else if (play_running) {
            dot_color = IM_COL32(58, 212, 132, 255);
            if (sim != nullptr) {
                char buf[48];
                std::snprintf(buf, sizeof(buf), "Playing · %.2fs", sim->GetSimulationTime());
                status_label = buf;
            } else {
                status_label = "Playing";
            }
        } else if (has_conflict) {
            dot_color = IM_COL32(242, 84, 84, 255);
            status_label = "Layout Conflict";
            status_tooltip = workspace_manager_->GetLastConflict().message;
        } else if (authoring_status_notice_.active) {
            dot_color = authoring_status_notice_.is_error ? IM_COL32(242, 84, 84, 255)
                                                          : IM_COL32(66, 178, 245, 255);
            status_tooltip = authoring_status_notice_.message;
            status_label = authoring_status_notice_.message;
            if (status_label.size() > 48) {
                status_label = status_label.substr(0, 45) + "...";
            }
        }

        // Build right-side items first so we know exact right_start_x and guarantee zero overlap.
        const std::string drawer_btn_label = bottom_drawer_collapsed_
                                                     ? (std::string(ICON_MDI_CHEVRON_UP) + " Drawer##StatusDrawerToggle")
                                                     : (std::string(ICON_MDI_CHEVRON_DOWN) + " Drawer##StatusDrawerToggle");
        const std::string drawer_vis = bottom_drawer_collapsed_
                                               ? (std::string(ICON_MDI_CHEVRON_UP) + " Drawer")
                                               : (std::string(ICON_MDI_CHEVRON_DOWN) + " Drawer");
        const float drawer_btn_w = ImGui::CalcTextSize(drawer_vis.c_str()).x + 12.0f * scale;

        const char* precision_str = (sizeof(RealType) == 8) ? "f64" : "f32";
        const float precision_w = ImGui::CalcTextSize(precision_str).x;

        const std::string ws_label = GetActiveWorkspaceDisplayName();
        const float ws_w = ImGui::CalcTextSize(ws_label.c_str()).x;

        std::string sel_label;
        if (Node* sel = GetSelected()) {
            sel_label = sel->GetName();
            if (sel_label.size() > 26) {
                sel_label = sel_label.substr(0, 23) + "...";
            }
        }
        const float sel_w = sel_label.empty() ? 0.0f : ImGui::CalcTextSize(sel_label.c_str()).x;

        const float sep_w = ImGui::CalcTextSize("|").x + 12.0f * scale;
        const bool show_selection = !sel_label.empty() && bar_size.x >= 960.0f * scale;
        const bool show_workspace = bar_size.x >= 680.0f * scale;
        const bool show_precision = bar_size.x >= 520.0f * scale;

        float right_total_w = drawer_btn_w;
        if (show_precision) right_total_w += sep_w + precision_w;
        if (show_workspace) right_total_w += sep_w + ws_w;
        if (show_selection) right_total_w += sep_w + sel_w;

        const float right_start_x = std::max(pad_x + 140.0f * scale,
                                             bar_size.x - pad_x - right_total_w);

        // Left section: status dot + status label + scene path (clipped cleanly before right_start_x).
        float cur_x = pad_x;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float dot_r = 3.5f * scale;
        dl->AddCircleFilled(ImVec2(bar_pos.x + cur_x + dot_r, bar_pos.y + bar_h * 0.5f),
                            dot_r, dot_color, 12);
        cur_x += dot_r * 2.0f + 6.0f * scale;

        ImGui::SetCursorPos(ImVec2(cur_x, text_y));
        ImGui::TextUnformatted(status_label.c_str());
        if (!status_tooltip.empty() && ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s", status_tooltip.c_str());
        }
        cur_x += ImGui::GetItemRectSize().x + 10.0f * scale;

        // Scene path indicator (middle-clamped to available space before right section / maximize pill).
        std::string max_pill_label;
        float max_pill_w = 0.0f;
        if (IsPanelMaximized()) {
            const EditorPanelDescriptor* max_desc = FindEditorPanelDescriptor(maximized_panel_id_);
            const char* pname = max_desc != nullptr ? max_desc->display_name : "Panel";
            max_pill_label = std::string(ICON_MDI_FULLSCREEN_EXIT) + " Maximized: " + pname +
                             "  (Shift+Space)";
            max_pill_w = ImGui::CalcTextSize(max_pill_label.c_str()).x + 16.0f * scale;
        }

        const float left_budget_end =
                (max_pill_w > 0.0f && right_start_x - max_pill_w - 20.0f * scale > cur_x + 40.0f * scale)
                        ? (right_start_x - max_pill_w - 16.0f * scale)
                        : (right_start_x - 12.0f * scale);

        if (left_budget_end > cur_x + 60.0f * scale) {
            std::string scene_display = current_scene_path_.empty()
                                                ? std::string("Untitled Scene")
                                                : current_scene_path_;
            if (scene_dirty_) {
                scene_display += " *";
            }
            const float avail_scene_w = left_budget_end - cur_x - sep_w;
            if (avail_scene_w > 40.0f * scale) {
                ImGui::SetCursorPos(ImVec2(cur_x, text_y));
                ImGui::TextDisabled("|");
                cur_x += sep_w;

                std::string shown = scene_display;
                if (ImGui::CalcTextSize(shown.c_str()).x > avail_scene_w) {
                    const std::string ell = "...";
                    const float ell_w = ImGui::CalcTextSize(ell.c_str()).x;
                    std::size_t keep_tail = shown.size();
                    while (keep_tail > 4 &&
                           ImGui::CalcTextSize(shown.c_str() + (shown.size() - keep_tail)).x + ell_w >
                                   avail_scene_w) {
                        --keep_tail;
                    }
                    shown = ell + shown.substr(shown.size() - keep_tail);
                }
                ImGui::SetCursorPos(ImVec2(cur_x, text_y));
                ImGui::TextDisabled("%s", shown.c_str());
                if (ImGui::IsItemHovered() && !current_scene_path_.empty()) {
                    ImGui::SetTooltip("%s", current_scene_path_.c_str());
                }
                cur_x += ImGui::GetItemRectSize().x + 8.0f * scale;
            }
        }
        last_status_bar_metrics_.left_end_x = cur_x;

        // Maximized indicator pill (clickable to restore).
        if (max_pill_w > 0.0f && cur_x + max_pill_w + 8.0f * scale <= right_start_x) {
            const float pill_x = std::clamp((bar_size.x - max_pill_w) * 0.5f,
                                            cur_x + 6.0f * scale,
                                            right_start_x - max_pill_w - 8.0f * scale);
            ImGui::SetCursorPos(ImVec2(pill_x, btn_y));
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.44f, 0.72f, 0.90f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.52f, 0.82f, 1.0f));
            if (ImGui::Button((max_pill_label + "##StatusRestoreMax").c_str(), ImVec2(max_pill_w, btn_h))) {
                ExitMaximizePanel();
            }
            ImGui::PopStyleColor(2);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Click or press Shift+Space to restore layout");
            }
        }

        // Right section.
        float rx = right_start_x;
        last_status_bar_metrics_.right_start_x = rx;
        if (show_selection) {
            ImGui::SetCursorPos(ImVec2(rx, text_y));
            ImGui::TextDisabled("%s", sel_label.c_str());
            rx += sel_w + 6.0f * scale;
            ImGui::SetCursorPos(ImVec2(rx, text_y));
            ImGui::TextDisabled("|");
            rx += sep_w - 6.0f * scale;
        }
        if (show_workspace) {
            ImGui::SetCursorPos(ImVec2(rx, text_y));
            ImGui::TextDisabled("%s", ws_label.c_str());
            rx += ws_w + 6.0f * scale;
            ImGui::SetCursorPos(ImVec2(rx, text_y));
            ImGui::TextDisabled("|");
            rx += sep_w - 6.0f * scale;
        }
        if (show_precision) {
            ImGui::SetCursorPos(ImVec2(rx, text_y));
            ImGui::TextDisabled("%s", precision_str);
            rx += precision_w + 6.0f * scale;
            ImGui::SetCursorPos(ImVec2(rx, text_y));
            ImGui::TextDisabled("|");
            rx += sep_w - 6.0f * scale;
        }

        ImGui::SetCursorPos(ImVec2(rx, btn_y));
        if (bottom_drawer_collapsed_) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.44f, 0.72f, 0.85f));
        }
        if (ImGui::Button(drawer_btn_label.c_str(), ImVec2(drawer_btn_w, btn_h))) {
            ToggleBottomDrawer();
        }
        if (bottom_drawer_collapsed_) {
            ImGui::PopStyleColor();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(bottom_drawer_collapsed_
                                      ? "Expand Bottom Drawer (Ctrl+`)"
                                      : "Collapse Bottom Drawer (Ctrl+`)");
        }
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(4);
}

void Editor::BeginDockSpace() {
    static bool p_open                    = true;
    static bool opt_fullscreen_persistant = true;
    ImGuiDockNodeFlags opt_flags          = ImGuiDockNodeFlags_NoWindowMenuButton | ImGuiDockNodeFlags_NoCloseButton;
    if (dock_layout_locked_) {
        opt_flags |= ImGuiDockNodeFlags_NoUndocking;
    }
    bool opt_fullscreen                   = opt_fullscreen_persistant;

    ImGuiWindowFlags window_flags = ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoSavedSettings;
    ImVec2 dockspace_pos(0.0f, 0.0f);
    ImVec2 dockspace_size = ImGui::GetIO().DisplaySize;
    if(opt_fullscreen) {
        ImGuiViewport* viewport = ImGui::GetMainViewport();
        auto pos     = viewport->Pos;
        auto size    = viewport->Size;
        bool menu_bar = true;
        if(menu_bar) {
            const float infoBarSize = ImGui::GetFrameHeight();
            pos.y += infoBarSize;
            size.y -= infoBarSize;
        }
        const float status_bar_h = GetStatusBarHeight();
        size.y = std::max(120.0f, size.y - status_bar_h);
        dockspace_pos = pos;
        dockspace_size = size;

        ImGui::SetNextWindowPos(pos);
        ImGui::SetNextWindowSize(size);
        ImGui::SetNextWindowViewport(viewport->ID);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        window_flags |= ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove;
        window_flags |= ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;
    }

    // When using ImGuiDockNodeFlags_PassthruDockspace, DockSpace() will render our background and handle the
    // pass-thru hole, so we ask Begin() to not render a background.
    if(opt_flags & ImGuiDockNodeFlags_DockSpace)
        window_flags |= ImGuiWindowFlags_NoBackground;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin("GobotDockspace###gobot_dockspace_v2", &p_open, window_flags);
    ImGui::PopStyleVar();

    if(opt_fullscreen)
        ImGui::PopStyleVar(2);

    const ImGuiID DockspaceID = ImGui::GetID("gobot_dockspace_v2");
    const float ui_scale = GetEffectiveUIScale();
    last_dockspace_width_ = dockspace_size.x;
    last_dockspace_height_ = dockspace_size.y;

    if (maximize_rebuild_requested_ && !maximized_panel_id_.empty()) {
        maximize_rebuild_requested_ = false;
        BuildMaximizedSinglePanelDockLayout(DockspaceID, dockspace_size, maximized_panel_id_.c_str());
        initial_dock_layout_sanitized_ = true;
    } else if (reset_layout_requested_ || !ImGui::DockBuilderGetNode(DockspaceID)) {
        reset_layout_requested_ = false;
        BuildEditorWorkspaceDockLayout(DockspaceID, dockspace_size, active_workspace_preset_, ui_scale);
        if (!loaded_persisted_ini_this_workspace_) {
            ApplyWorkspacePresetPanelVisibility(active_workspace_preset_);
            factory_baseline_capture_countdown_ = 2;
        }
        defer_viewport_focus_after_layout_build_ = true;
        initial_dock_layout_sanitized_ = true;
        last_dock_sanitize_report_ = EditorDockSanitizeReport{};
        last_dock_sanitize_report_.rebuilt_dockspace = true;
        dock_rescale_ref_width_ = dockspace_size.x;
        dock_rescale_ref_height_ = dockspace_size.y;
        dock_rescale_ref_scale_ = ui_scale;
    } else if (!initial_dock_layout_sanitized_) {
        EditorDockSanitizeMode effective_mode = dock_sanitize_mode_;
        if (dock_layout_locked_) {
            effective_mode = EditorDockSanitizeMode::Locked;
        } else if (IsActiveWorkspaceCustom() || loaded_persisted_ini_this_workspace_) {
            // Preserve intentional user floating panels/groups in custom or modified layouts,
            // while clamping off-screen groups back into the visible work area.
            effective_mode = EditorDockSanitizeMode::Custom;
        }
        last_dock_sanitize_report_ = SanitizeAndRecoverEditorDockLayout(
                DockspaceID, dockspace_pos, dockspace_size, active_workspace_preset_, ui_scale, effective_mode);
        if (last_dock_sanitize_report_.rebuilt_dockspace) {
            ApplyWorkspacePresetPanelVisibility(active_workspace_preset_);
            defer_viewport_focus_after_layout_build_ = true;
        } else if (loaded_persisted_ini_this_workspace_ && workspace_manager_ != nullptr) {
            const auto [saved_w, saved_h] = workspace_manager_->GetLastDockSize();
            const float saved_scale = workspace_manager_->GetLastUIScale();
            if (saved_w > 64.0f && saved_h > 64.0f) {
                last_dock_rescale_report_ = RescaleEditorDockLayoutForViewportChange(
                        DockspaceID, dockspace_pos, ImVec2(saved_w, saved_h), dockspace_size,
                        saved_scale, ui_scale, active_workspace_preset_);
            }
        }
        initial_dock_layout_sanitized_ = true;
        dock_rescale_ref_width_ = dockspace_size.x;
        dock_rescale_ref_height_ = dockspace_size.y;
        dock_rescale_ref_scale_ = ui_scale;
    } else if (!IsPanelMaximized() && !bottom_drawer_collapsed_ &&
               !ImGui::IsMouseDown(ImGuiMouseButton_Left) &&
               dock_rescale_ref_width_ > 64.0f && dock_rescale_ref_height_ > 64.0f) {
        const EditorDockRescaleReport rescale = RescaleEditorDockLayoutForViewportChange(
                DockspaceID, dockspace_pos,
                ImVec2(dock_rescale_ref_width_, dock_rescale_ref_height_),
                dockspace_size, dock_rescale_ref_scale_, ui_scale, active_workspace_preset_);
        if (rescale.rescaled || rescale.clamped_floating_count > 0) {
            last_dock_rescale_report_ = rescale;
            dock_rescale_ref_width_ = dockspace_size.x;
            dock_rescale_ref_height_ = dockspace_size.y;
            dock_rescale_ref_scale_ = ui_scale;
        }
    }

    // Apply any pending bottom-drawer tab restoration BEFORE ImGui::DockSpace() runs
    // DockNodeUpdateTabBar(), and keep g.NavWindow on the 3D viewport so newly reappearing
    // sibling tabs cannot override the restored SelectedTabId via line-of-focus.
    if (pending_restore_selected_tabs_frames_ > 0) {
        if (ImGui::FindWindowByName("###scene_view3d") != nullptr) {
            ImGui::SetWindowFocus("###scene_view3d");
        }
        for (const auto& [node_id, tab_id] : pending_restore_selected_tabs_) {
            if (ImGuiDockNode* dn = ImGui::DockBuilderGetNode(node_id)) {
                dn->SelectedTabId = tab_id;
                if (dn->TabBar != nullptr) {
                    dn->TabBar->SelectedTabId = tab_id;
                    dn->TabBar->NextSelectedTabId = tab_id;
                }
            }
        }
        --pending_restore_selected_tabs_frames_;
        if (pending_restore_selected_tabs_frames_ == 0) {
            pending_restore_selected_tabs_.clear();
        }
    }

    // Submit the DockSpace
    ImGuiIO& io = ImGui::GetIO();
    if(io.ConfigFlags & ImGuiConfigFlags_DockingEnable) {
        ImGui::DockSpace(DockspaceID, ImVec2(0.0f, 0.0f), opt_flags);
    }
}

void Editor::EndDockSpace() {
    ImGui::End();
}

}

GOBOT_REGISTRATION {
    Class_<Editor>("Editor")
        .constructor()(CtorAsRawPtr);

};
