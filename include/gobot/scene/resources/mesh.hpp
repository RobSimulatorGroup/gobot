/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-12-21
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/color.hpp"
#include "gobot/core/math/aabb.hpp"
#include "gobot/core/math/matrix.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/scene/resources/material.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace gobot {

// Mutable value type used for importing, editing, and serialization.
struct MeshSurfaceData {
    std::vector<Vector3> vertices;
    std::vector<std::uint32_t> indices;
    std::vector<Vector3> normals;
    std::vector<Vector4> tangents;
    std::vector<Vector2> uv0;
    std::vector<Color> colors;
    Ref<Material> material;
    AABB bounds;
};

using MeshSurfaceList = std::vector<MeshSurfaceData>;

// Immutable CPU geometry for a single surface, shared across Meshes and render snapshots.
struct MeshSurfaceGeometry {
    std::vector<Vector3> vertices;
    std::vector<std::uint32_t> indices;
    std::vector<Vector3> normals;
    std::vector<Vector4> tangents;
    std::vector<Vector2> uv0;
    std::vector<Color> colors;
    AABB bounds;
};

// Immutable Mesh-level geometry snapshot carrying a stable monotonic GPU cache identity.
struct MeshGeometry {
    ObjectID cache_id;
    std::uint64_t geometry_revision = 1;
    std::uint64_t topology_revision = 1;
    std::vector<MeshSurfaceGeometry> surfaces;
};

GOBOT_EXPORT void CompleteMeshSurface(MeshSurfaceGeometry& surface);
GOBOT_EXPORT void CompleteMeshSurface(MeshSurfaceData& surface);

class GOBOT_EXPORT Mesh : public Resource {
    GOBCLASS(Mesh, Resource);
public:
    Mesh();

    [[nodiscard]] std::shared_ptr<const MeshGeometry> GetGeometry() const;

    [[nodiscard]] const std::vector<Ref<Material>>& GetSurfaceMaterials() const noexcept {
        return surface_materials_;
    }

    [[nodiscard]] Ref<Material> GetSurfaceMaterial(std::size_t surface_index) const;

    [[nodiscard]] MeshSurfaceList BuildSurfaceData() const;

    [[nodiscard]] std::size_t GetSurfaceCount() const;

    [[nodiscard]] std::uint64_t GetGeometryRevision() const {
        return geometry_ ? geometry_->geometry_revision : 1;
    }
    [[nodiscard]] std::uint64_t GetTopologyRevision() const {
        return geometry_ ? geometry_->topology_revision : 1;
    }
    [[nodiscard]] ObjectID GetGeometryCacheId() const {
        return geometry_ ? geometry_->cache_id : GetInstanceId();
    }

protected:
    [[nodiscard]] const std::shared_ptr<const MeshGeometry>& GeometrySnapshot() const noexcept {
        return geometry_;
    }

    // Public-input publish boundary: defensively copies external buffers before completion.
    void PublishExternalSurfaces(const MeshSurfaceList& surfaces);

    // Internal publish boundary for Mesh-owned freshly built geometry with no external aliases.
    void PublishOwnedGeometry(std::vector<MeshSurfaceGeometry> surfaces,
                              std::vector<Ref<Material>> surface_materials);

    void ReplaceSurfaceMaterials(const Ref<Material>& material);

    void ReplaceSurfaceMaterials(std::vector<Ref<Material>> surface_materials);

    void InheritGeometryFrom(const Mesh& source, std::vector<Ref<Material>> surface_materials);

private:
    struct GeometryCacheToken {
        ObjectID id;
    };

    static std::shared_ptr<const GeometryCacheToken> AllocateGeometryCacheToken();

    std::shared_ptr<const MeshGeometry> geometry_;
    std::vector<Ref<Material>> surface_materials_;
    std::shared_ptr<const GeometryCacheToken> geometry_cache_token_;

};

}
