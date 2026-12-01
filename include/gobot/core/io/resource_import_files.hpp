/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <filesystem>
#include <map>
#include <string>
#include "gobot_export.h"

namespace gobot {

// Files required by an import. Mesh decoding reads the source until publication.
class GOBOT_EXPORT ResourceImportFiles {
public:
    void Add(const std::string& resource_path, const std::filesystem::path& source,
             const std::filesystem::path& destination);
    std::string ReadPath(const std::string& resource_path) const;
    bool Commit() const;

private:
    struct Copy {
        std::filesystem::path source;
        std::filesystem::path destination;
    };
    std::map<std::string, Copy> copies_;
    bool valid_ = true;
};

}
