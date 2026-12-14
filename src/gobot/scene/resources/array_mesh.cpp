/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/resources/array_mesh.hpp"

#include "gobot/core/object.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"

namespace gobot {

namespace {

Ref<ArrayMesh> CreateClonedArrayMeshInstance(const ArrayMesh& source) {
    const Type type = source.GetType();
    if (!type.is_valid()) {
        LOG_ERROR("Cannot clone ArrayMesh: reflected type '{}' is invalid.", source.GetClassStringName());
        return {};
    }
    Variant created = type.create();
    if (!created.is_valid() || !created.can_convert<Resource*>()) {
        LOG_ERROR("Failed to create cloned ArrayMesh instance for type '{}'.", source.GetClassStringName());
        return {};
    }
    Ref<ArrayMesh> clone = dynamic_pointer_cast<ArrayMesh>(Ref<Resource>(created.convert<Resource*>()));
    if (!clone.IsValid() || clone->GetType() != type) {
        LOG_ERROR("Created clone for '{}' did not match expected reflected ArrayMesh type.",
                  source.GetClassStringName());
        return {};
    }
    return clone;
}

} // namespace

void ArrayMesh::SetSurface(const std::vector<Vector3>& vertices,
                           const std::vector<uint32_t>& indices,
                           const std::vector<Vector3>& normals,
                           const std::vector<Color>& colors,
                           const std::vector<Vector4>& tangents,
                           const std::vector<Vector2>& uv0) {
    MeshSurfaceGeometry surface;
    surface.vertices = vertices;
    surface.indices = indices;
    surface.normals = normals;
    surface.colors = colors;
    surface.tangents = tangents;
    surface.uv0 = uv0;
    std::vector<MeshSurfaceGeometry> surfaces;
    surfaces.push_back(std::move(surface));
    PublishOwnedGeometry(std::move(surfaces), {material_});
}

void ArrayMesh::SetSurfaces(const MeshSurfaceList& surfaces) {
    PublishExternalSurfaces(surfaces);
}

MeshSurfaceList ArrayMesh::GetSurfaces() const {
    return BuildSurfaceData();
}

const std::vector<Vector3>& ArrayMesh::GetVertices() const {
    static const std::vector<Vector3> empty;
    const auto& geometry = GeometrySnapshot();
    return geometry && !geometry->surfaces.empty() ? geometry->surfaces.front().vertices : empty;
}

const std::vector<uint32_t>& ArrayMesh::GetIndices() const {
    static const std::vector<uint32_t> empty;
    const auto& geometry = GeometrySnapshot();
    return geometry && !geometry->surfaces.empty() ? geometry->surfaces.front().indices : empty;
}

const std::vector<Vector3>& ArrayMesh::GetNormals() const {
    static const std::vector<Vector3> empty;
    const auto& geometry = GeometrySnapshot();
    return geometry && !geometry->surfaces.empty() ? geometry->surfaces.front().normals : empty;
}

const std::vector<Color>& ArrayMesh::GetColors() const {
    static const std::vector<Color> empty;
    const auto& geometry = GeometrySnapshot();
    return geometry && !geometry->surfaces.empty() ? geometry->surfaces.front().colors : empty;
}

void ArrayMesh::SetMaterial(const Ref<Material>& material) {
    if (material_.Get() == material.Get()) {
        return;
    }
    material_ = material;
    ReplaceSurfaceMaterials(material_);
}

const Ref<Material>& ArrayMesh::GetMaterial() const {
    return material_;
}

Ref<Resource> ArrayMesh::IsolateForRuntimeSceneWithVisited(
        ResourceCloneMap& visited,
        std::unordered_set<ObjectID>* out_created_ids) const {
    if (IsRuntimeIsolationAborted()) {
        return {};
    }
    if (const auto existing = visited.find(this); existing != visited.end()) {
        return existing->second;
    }

    Ref<ArrayMesh> clone = CreateClonedArrayMeshInstance(*this);
    if (!clone.IsValid()) {
        return {};
    }
    clone->SetName(GetName());
    clone->SetUniqueId(GenerateResourceUniqueId());

    // Immutable MeshGeometry is shared via a single shared_ptr; isolate per-surface materials
    // and attach geometry BEFORE derived storage setters run so surface-count-dependent setters see real geometry.
    std::vector<Ref<Material>> cloned_surface_materials = GetSurfaceMaterials();
    for (Ref<Material>& surface_material : cloned_surface_materials) {
        if (surface_material.IsValid()) {
            Ref<Resource> mat_copy =
                    IsolateSubResourceForRuntimeScene(surface_material, visited, out_created_ids);
            if (IsRuntimeIsolationAborted()) {
                return {};
            }
            if (Ref<Material> cloned_mat = dynamic_pointer_cast<Material>(mat_copy); cloned_mat.IsValid()) {
                surface_material = std::move(cloned_mat);
            }
        }
    }

    Ref<Material> cloned_material = material_;
    if (cloned_material.IsValid()) {
        Ref<Resource> mat_copy = IsolateSubResourceForRuntimeScene(cloned_material, visited, out_created_ids);
        if (IsRuntimeIsolationAborted()) {
            return {};
        }
        if (Ref<Material> cloned_mat = dynamic_pointer_cast<Material>(mat_copy); cloned_mat.IsValid()) {
            cloned_material = std::move(cloned_mat);
        }
    }

    clone->material_ = std::move(cloned_material);
    clone->InheritGeometryFrom(*this, std::move(cloned_surface_materials));

    static const std::unordered_set<std::string> kSkipProperties = {"surfaces", "material"};
    CopyStoragePropertiesForRuntimeIsolation(clone.Get(), visited, out_created_ids, kSkipProperties);
    if (IsRuntimeIsolationAborted()) {
        return {};
    }
    visited.emplace(this, clone);
    if (out_created_ids != nullptr) {
        out_created_ids->insert(clone->GetInstanceId());
    }
    return clone;
}

Ref<Resource> ArrayMesh::CloneWithVisited(bool copy_subresource, ResourceCloneContext& context) const {
    if (const auto existing = context.visited.find(this); existing != context.visited.end()) {
        return existing->second;
    }

    Ref<ArrayMesh> clone = CreateClonedArrayMeshInstance(*this);
    if (!clone.IsValid()) {
        return {};
    }
    clone->SetName(GetName());
    clone->SetUniqueId(GenerateResourceUniqueId());

    std::vector<Ref<Material>> cloned_surface_materials = GetSurfaceMaterials();
    Ref<Material> cloned_material = material_;
    if (copy_subresource) {
        auto clone_material_slot = [&](Ref<Material>& slot) -> bool {
            if (!slot.IsValid()) {
                return true;
            }
            const bool clone_child = slot->IsBuiltIn() || slot->ShouldCloneForRuntimeScene();
            if (!clone_child) {
                return true;
            }
            Ref<Resource> mat_copy = CloneSubResource(slot, true, context);
            Ref<Material> typed_copy = dynamic_pointer_cast<Material>(mat_copy);
            if (!typed_copy.IsValid()) {
                LOG_ERROR("Failed to deep-clone material '{}' while cloning '{}'.",
                          slot->GetClassStringName(),
                          GetClassStringName());
                return false;
            }
            slot = std::move(typed_copy);
            return true;
        };

        for (Ref<Material>& surface_material : cloned_surface_materials) {
            if (!clone_material_slot(surface_material)) {
                return {};
            }
        }
        if (!clone_material_slot(cloned_material)) {
            return {};
        }
    }

    // Attach immutable CPU/GPU geometry and cloned materials directly now that all child clones
    // succeeded (cycles are rejected via active_stack), so derived storage setters and any
    // subclass Clone() override observe real geometry and materials immediately.
    clone->material_ = std::move(cloned_material);
    clone->InheritGeometryFrom(*this, std::move(cloned_surface_materials));

    static const std::unordered_set<std::string> kSkipProperties = {"surfaces", "material"};
    if (!CopyStoragePropertiesForClone(clone.Get(), copy_subresource, context, kSkipProperties)) {
        return {};
    }
    context.visited.emplace(this, clone);
    return clone;
}

} // namespace gobot

GOBOT_REGISTRATION {
    USING_ENUM_BITWISE_OPERATORS;

    Class_<gobot::ArrayMesh>("ArrayMesh")(RuntimeOwnedPropertySetters())
            .constructor()(CtorAsRawPtr)
            .property("surfaces", &gobot::ArrayMesh::GetSurfaces, &gobot::ArrayMesh::SetSurfaces)
            .property("material", &gobot::ArrayMesh::GetMaterial, &gobot::ArrayMesh::SetMaterial)(
                    AddMetaPropertyInfo(
                            gobot::PropertyInfo()
                                .SetName("Mesh Material")
                                .SetUsageFlags(gobot::PropertyUsageFlags::Storage | gobot::PropertyUsageFlags::Editor)));

    gobot::Type::register_wrapper_converter_for_base_classes<gobot::Ref<gobot::ArrayMesh>, gobot::Ref<gobot::Mesh>>();
};
