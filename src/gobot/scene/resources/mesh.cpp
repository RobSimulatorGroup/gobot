/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-12-21
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/resources/mesh.hpp"
#include "gobot/core/math/math_defs.hpp"
#include "gobot/core/registration.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace gobot {

namespace {

Vector3 SafeNormal(const Vector3& value, const Vector3& fallback) {
    const RealType length = value.norm();
    if (length <= CMP_EPSILON || !value.allFinite()) {
        return fallback;
    }
    return value / length;
}

Vector3 DefaultTangentForNormal(const Vector3& normal) {
    const Vector3 helper = std::abs(normal.z()) < 0.999 ? Vector3::UnitZ() : Vector3::UnitY();
    return SafeNormal(helper.cross(normal), Vector3::UnitX());
}

template <typename SurfaceType>
void CompleteMeshSurfaceImpl(SurfaceType& surface) {
    const std::size_t vertex_count = surface.vertices.size();
    if (vertex_count == 0) {
        surface.indices.clear();
        surface.normals.clear();
        surface.tangents.clear();
        surface.uv0.clear();
        surface.colors.clear();
        surface.bounds = {};
        return;
    }

    surface.bounds = AABB::FromPoints(surface.vertices);

    surface.indices.erase(
            std::remove_if(surface.indices.begin(), surface.indices.end(),
                           [vertex_count](std::uint32_t index) { return index >= vertex_count; }),
            surface.indices.end());
    surface.indices.resize(surface.indices.size() - surface.indices.size() % 3);

    if (surface.normals.size() != vertex_count) {
        surface.normals.assign(vertex_count, Vector3::Zero());
        for (std::size_t i = 0; i + 2 < surface.indices.size(); i += 3) {
            const std::uint32_t ia = surface.indices[i];
            const std::uint32_t ib = surface.indices[i + 1];
            const std::uint32_t ic = surface.indices[i + 2];
            const Vector3 face = (surface.vertices[ib] - surface.vertices[ia])
                                         .cross(surface.vertices[ic] - surface.vertices[ia]);
            if (face.squaredNorm() <= CMP_EPSILON2) {
                continue;
            }
            surface.normals[ia] += face;
            surface.normals[ib] += face;
            surface.normals[ic] += face;
        }
        for (Vector3& normal : surface.normals) {
            normal = SafeNormal(normal, Vector3::UnitZ());
        }
    } else {
        for (Vector3& normal : surface.normals) {
            normal = SafeNormal(normal, Vector3::UnitZ());
        }
    }

    if (!surface.uv0.empty() && surface.uv0.size() != vertex_count) {
        surface.uv0.clear();
    }
    if (!surface.colors.empty() && surface.colors.size() != vertex_count) {
        surface.colors.clear();
    }

    if (surface.tangents.size() != vertex_count) {
        if (surface.uv0.size() != vertex_count) {
            surface.tangents.clear();
            return;
        }
        std::vector<Vector3> tangent_sum(vertex_count, Vector3::Zero());
        std::vector<Vector3> bitangent_sum(vertex_count, Vector3::Zero());
        for (std::size_t i = 0; i + 2 < surface.indices.size(); i += 3) {
            const std::uint32_t ia = surface.indices[i];
            const std::uint32_t ib = surface.indices[i + 1];
            const std::uint32_t ic = surface.indices[i + 2];
            const Vector3 edge1 = surface.vertices[ib] - surface.vertices[ia];
            const Vector3 edge2 = surface.vertices[ic] - surface.vertices[ia];
            const Vector2 duv1 = surface.uv0[ib] - surface.uv0[ia];
            const Vector2 duv2 = surface.uv0[ic] - surface.uv0[ia];
            const RealType determinant = duv1.x() * duv2.y() - duv1.y() * duv2.x();
            if (std::abs(determinant) <= CMP_EPSILON) {
                continue;
            }
            const RealType reciprocal = 1.0 / determinant;
            const Vector3 tangent = (edge1 * duv2.y() - edge2 * duv1.y()) * reciprocal;
            const Vector3 bitangent = (edge2 * duv1.x() - edge1 * duv2.x()) * reciprocal;
            tangent_sum[ia] += tangent;
            tangent_sum[ib] += tangent;
            tangent_sum[ic] += tangent;
            bitangent_sum[ia] += bitangent;
            bitangent_sum[ib] += bitangent;
            bitangent_sum[ic] += bitangent;
        }

        surface.tangents.resize(vertex_count);
        for (std::size_t i = 0; i < vertex_count; ++i) {
            const Vector3& normal = surface.normals[i];
            Vector3 tangent = tangent_sum[i] - normal * normal.dot(tangent_sum[i]);
            tangent = SafeNormal(tangent, DefaultTangentForNormal(normal));
            const RealType handedness = normal.cross(tangent).dot(bitangent_sum[i]) < 0.0 ? -1.0 : 1.0;
            surface.tangents[i] = Vector4{tangent.x(), tangent.y(), tangent.z(), handedness};
        }
    }
}

std::shared_ptr<const MeshGeometry> MakeEmptyGeometry(ObjectID cache_id) {
    auto geometry = std::make_shared<MeshGeometry>();
    geometry->cache_id = cache_id;
    geometry->geometry_revision = 1;
    geometry->topology_revision = 1;
    return geometry;
}

} // namespace

void CompleteMeshSurface(MeshSurfaceGeometry& surface) {
    CompleteMeshSurfaceImpl(surface);
}

void CompleteMeshSurface(MeshSurfaceData& surface) {
    CompleteMeshSurfaceImpl(surface);
}

std::shared_ptr<const Mesh::GeometryCacheToken> Mesh::AllocateGeometryCacheToken() {
    static std::atomic<std::uint64_t> next_id{1};
    // High bit (OBJECTDB_REFERENCE_BIT) stays clear so geometry cache tokens never
    // collide with RefCounted ObjectDB instance IDs.
    return std::make_shared<GeometryCacheToken>(
            GeometryCacheToken{ObjectID(next_id.fetch_add(1, std::memory_order_relaxed))});
}

Mesh::Mesh()
    : geometry_cache_token_(AllocateGeometryCacheToken()) {
    geometry_ = MakeEmptyGeometry(geometry_cache_token_->id);
}

std::shared_ptr<const MeshGeometry> Mesh::GetGeometry() const {
    return geometry_;
}

Ref<Material> Mesh::GetSurfaceMaterial(std::size_t surface_index) const {
    return surface_index < surface_materials_.size() ? surface_materials_[surface_index] : Ref<Material>{};
}

MeshSurfaceList Mesh::BuildSurfaceData() const {
    MeshSurfaceList result;
    if (!geometry_) {
        return result;
    }
    const auto& surfaces = geometry_->surfaces;
    result.reserve(surfaces.size());
    for (std::size_t i = 0; i < surfaces.size(); ++i) {
        MeshSurfaceData surface;
        surface.vertices = surfaces[i].vertices;
        surface.indices = surfaces[i].indices;
        surface.normals = surfaces[i].normals;
        surface.tangents = surfaces[i].tangents;
        surface.uv0 = surfaces[i].uv0;
        surface.colors = surfaces[i].colors;
        surface.bounds = surfaces[i].bounds;
        if (i < surface_materials_.size()) {
            surface.material = surface_materials_[i];
        }
        result.push_back(std::move(surface));
    }
    return result;
}

std::size_t Mesh::GetSurfaceCount() const {
    return geometry_ ? geometry_->surfaces.size() : 0;
}

void Mesh::PublishExternalSurfaces(const MeshSurfaceList& surfaces) {
    // Defensive copy at the public publish boundary so no external raw pointer
    // (vertices.data(), MeshSurfaceData*, etc.) can ever alias published geometry.
    std::vector<MeshSurfaceGeometry> geometries;
    std::vector<Ref<Material>> materials;
    geometries.reserve(surfaces.size());
    materials.reserve(surfaces.size());
    for (const MeshSurfaceData& input : surfaces) {
        MeshSurfaceGeometry surface;
        surface.vertices = input.vertices;
        surface.indices = input.indices;
        surface.normals = input.normals;
        surface.tangents = input.tangents;
        surface.uv0 = input.uv0;
        surface.colors = input.colors;
        geometries.push_back(std::move(surface));
        materials.push_back(input.material);
    }
    PublishOwnedGeometry(std::move(geometries), std::move(materials));
}

void Mesh::PublishOwnedGeometry(std::vector<MeshSurfaceGeometry> surfaces,
                                std::vector<Ref<Material>> surface_materials) {
    for (MeshSurfaceGeometry& surface : surfaces) {
        CompleteMeshSurface(surface);
    }
    surface_materials.resize(surfaces.size());

    bool topology_changed = !geometry_ || geometry_->surfaces.size() != surfaces.size();
    bool geometry_changed = topology_changed;
    if (!topology_changed) {
        for (std::size_t i = 0; i < surfaces.size(); ++i) {
            const auto& before = geometry_->surfaces[i];
            const auto& after = surfaces[i];
            topology_changed |= before.indices != after.indices || before.vertices.size() != after.vertices.size();
            geometry_changed |= topology_changed || before.vertices != after.vertices ||
                                before.normals != after.normals || before.tangents != after.tangents ||
                                before.uv0 != after.uv0 || before.colors != after.colors;
        }
    }

    if (geometry_changed) {
        const std::uint64_t next_topology_revision =
                (geometry_ ? geometry_->topology_revision : 1) + (topology_changed ? 1 : 0);
        const std::uint64_t next_geometry_revision =
                (geometry_ ? geometry_->geometry_revision : 1) + 1;
        if (!geometry_cache_token_ || geometry_cache_token_.use_count() > 1) {
            geometry_cache_token_ = AllocateGeometryCacheToken();
        }
        auto published = std::make_shared<MeshGeometry>();
        published->cache_id = geometry_cache_token_->id;
        published->geometry_revision = next_geometry_revision;
        published->topology_revision = next_topology_revision;
        published->surfaces = std::move(surfaces);
        geometry_ = std::move(published);
    }

    surface_materials_ = std::move(surface_materials);
    MarkChanged();
}

void Mesh::ReplaceSurfaceMaterials(const Ref<Material>& material) {
    surface_materials_.assign(GetSurfaceCount(), material);
    MarkChanged();
}

void Mesh::ReplaceSurfaceMaterials(std::vector<Ref<Material>> surface_materials) {
    surface_materials.resize(GetSurfaceCount());
    surface_materials_ = std::move(surface_materials);
    MarkChanged();
}

void Mesh::InheritGeometryFrom(const Mesh& source, std::vector<Ref<Material>> surface_materials) {
    if (source.geometry_ && source.geometry_cache_token_) {
        geometry_ = source.geometry_;
        geometry_cache_token_ = source.geometry_cache_token_;
    } else {
        geometry_cache_token_ = AllocateGeometryCacheToken();
        geometry_ = MakeEmptyGeometry(geometry_cache_token_->id);
    }
    surface_materials.resize(geometry_->surfaces.size());
    surface_materials_ = std::move(surface_materials);
    MarkChanged();
}

}

GOBOT_REGISTRATION {
    Class_<MeshSurfaceData>("MeshSurfaceData")
            .constructor()(CtorAsObject)
            .property("vertices", &MeshSurfaceData::vertices)
            .property("indices", &MeshSurfaceData::indices)
            .property("normals", &MeshSurfaceData::normals)
            .property("tangents", &MeshSurfaceData::tangents)
            .property("uv0", &MeshSurfaceData::uv0)
            .property("colors", &MeshSurfaceData::colors)
            .property("material", &MeshSurfaceData::material);

    Class_<Mesh>("Mesh")
        .constructor()(CtorAsRawPtr);

    gobot::Type::register_wrapper_converter_for_base_classes<Ref<Mesh>, Ref<Resource>>();

};
