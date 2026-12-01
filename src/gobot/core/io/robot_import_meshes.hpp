/*
 * The gobot is a robot simulation platform.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <unordered_map>
#include "gobot/core/io/resource_import_files.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/scene/resources/mesh.hpp"

namespace gobot {

// Per-import sharing also works for an isolated scene, whose meshes never enter ResourceCache.
class RobotImportMeshes {
public:
    explicit RobotImportMeshes(ResourceFormatLoader::CacheMode mode, ResourceImportFiles* imports = nullptr)
        : isolated_(mode == ResourceFormatLoader::CacheMode::Ignore), imports_(imports) {}

    Ref<Mesh> Get(const std::string& path) {
        if (path.empty()) {
            return {};
        }
        if (const auto found = meshes_.find(path); found != meshes_.end()) {
            return found->second;
        }
        Ref<Mesh> mesh;
        if (!isolated_) {
            mesh = dynamic_pointer_cast<Mesh>(ResourceCache::GetRef(path));
        }
        const auto read_path = imports_ ? imports_->ReadPath(path) : path;
        const bool private_load = isolated_ || imports_;
        if (!mesh.IsValid() && RenderServer::HasInstance() && ResourceLoader::Exists(read_path, "Mesh")) {
            const auto mode = private_load ? ResourceFormatLoader::CacheMode::Ignore : ResourceFormatLoader::CacheMode::Reuse;
            mesh = dynamic_pointer_cast<Mesh>(ResourceLoader::Load(read_path, "Mesh", mode));
        }
        if (!mesh.IsValid()) {
            mesh = MakeRef<Mesh>();
            if (!private_load) {
                mesh->SetPath(path);
            }
        }
        if (private_load && mesh->GetPath().empty()) {
            mesh->SetPathWithoutCache(path);
        }
        meshes_.emplace(path, mesh);
        return mesh;
    }

    void Publish() const {
        if (!isolated_) {
            for (const auto& [path, mesh] : meshes_) {
                mesh->SetPath(path);
            }
        }
    }

private:
    bool isolated_;
    ResourceImportFiles* imports_;
    std::unordered_map<std::string, Ref<Mesh>> meshes_;
};

} // namespace gobot
