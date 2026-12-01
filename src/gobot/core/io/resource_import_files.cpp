/*
 * SPDX-License-Identifier: Apache-2.0
 */
#include "gobot/core/io/resource_import_files.hpp"

#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <mutex>
#include <unistd.h>
#include <vector>
#include "gobot/log.hpp"

namespace gobot {
namespace fs = std::filesystem;

void ResourceImportFiles::Add(const std::string& resource_path, const fs::path& source,
                              const fs::path& destination) {
    const auto [it, inserted] = copies_.try_emplace(resource_path, Copy{source, destination});
    if (!inserted && it->second.source != source) {
        LOG_ERROR("Two imported assets target '{}': '{}' and '{}'.", resource_path,
                  it->second.source.string(), source.string());
        valid_ = false;
    }
}

std::string ResourceImportFiles::ReadPath(const std::string& resource_path) const {
    const auto it = copies_.find(resource_path);
    return it == copies_.end() ? resource_path : it->second.source.string();
}

namespace {
void CreateParentDirectories(const fs::path& dir, std::vector<fs::path>& created) {
    if (dir.empty() || fs::exists(dir)) {
        return;
    }
    CreateParentDirectories(dir.parent_path(), created);
    if (fs::create_directory(dir)) {
        created.push_back(dir);
    }
}

struct StagedFile {
    fs::path destination;
    fs::path staging_dir;
    bool has_backup = false;
    bool installed = false;
};
}

bool ResourceImportFiles::Commit() const {
    if (!valid_ || copies_.empty()) {
        return valid_;
    }

    // Serialize installs so one failed import cannot undo another completed import.
    static std::mutex commit_mutex;
    std::lock_guard lock(commit_mutex);
    std::vector<StagedFile> files;
    std::vector<fs::path> directories;
    bool success = false;
    try {
        for (const auto& [path, copy] : copies_) {
            const fs::path destination = fs::is_symlink(copy.destination)
                    ? fs::canonical(copy.destination) : copy.destination;
            CreateParentDirectories(destination.parent_path(), directories);
            std::string temp = (destination.parent_path() / ".gobot-import-XXXXXX").string();
            if (!::mkdtemp(temp.data())) {
                throw fs::filesystem_error("create import staging directory", temp,
                                            {errno, std::generic_category()});
            }
            auto& file = files.emplace_back(destination, temp);
            const auto status = fs::status(destination);
            if (fs::exists(status)) {
                if (!fs::is_regular_file(status) || ::faccessat(AT_FDCWD, destination.c_str(), W_OK, AT_EACCESS) != 0) {
                    throw fs::filesystem_error("import target must be a writable regular file", destination,
                                                std::make_error_code(std::errc::permission_denied));
                }
                const fs::path backup = file.staging_dir / "old";
                std::error_code link_error;
                fs::create_hard_link(destination, backup, link_error);
                if (link_error) {
                    fs::copy_file(destination, backup);
                    fs::last_write_time(backup, fs::last_write_time(destination));
                }
                file.has_backup = true;
            }
            fs::copy_file(copy.source, file.staging_dir / "new");
            if (file.has_backup) {
                fs::permissions(file.staging_dir / "new", status.permissions() & fs::perms(0777));
            }
        }
        for (auto& file : files) {
            fs::rename(file.staging_dir / "new", file.destination);
            file.installed = true;
        }
        success = true;
    } catch (const fs::filesystem_error& e) {
        LOG_ERROR("Failed to commit imported project assets: {}", e.what());
    }

    std::error_code ec;
    for (auto it = files.rbegin(); it != files.rend(); ++it) {
        if (!success && it->installed) {
            if (it->has_backup) {
                fs::rename(it->staging_dir / "old", it->destination, ec);
            } else {
                fs::remove(it->destination, ec);
            }
            if (ec) {
                LOG_ERROR("Cannot roll back '{}': {}. Recovery directory: '{}'.",
                          it->destination.string(), ec.message(), it->staging_dir.string());
                continue;
            }
        }
        fs::remove_all(it->staging_dir, ec);
    }
    if (!success) {
        for (auto it = directories.rbegin(); it != directories.rend(); ++it) {
            fs::remove(*it, ec);
        }
    }
    return success;
}

}
