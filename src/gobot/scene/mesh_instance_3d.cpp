/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/mesh_instance_3d.hpp"

#include "gobot/core/registration.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"

namespace gobot {
namespace {

bool IsImportedMeshSourcePath(const std::string& path) {
    const std::string extension = ToLower(GetFileExtension(path));
    return extension == "stl" ||
           extension == "dae" ||
           extension == "obj" ||
           extension == "fbx" ||
           extension == "ply" ||
           extension == "glb" ||
           extension == "gltf";
}

} // namespace

void MeshInstance3D::SetMesh(const Ref<Mesh>& mesh) {
    mesh_ = mesh;
}

const Ref<Mesh>& MeshInstance3D::GetMesh() const {
    return mesh_;
}

void MeshInstance3D::SetSurfaceColor(const Color& color) {
    surface_color_ = color;
}

Color MeshInstance3D::GetSurfaceColor() const {
    return surface_color_;
}

void MeshInstance3D::SetMaterial(const Ref<Material>& material) {
    material_ = material;
}

const Ref<Material>& MeshInstance3D::GetMaterial() const {
    return material_;
}

void MeshInstance3D::SetMeshMaterial(const Ref<Material>& material) {
    if (Ref<ArrayMesh> array_mesh = dynamic_pointer_cast<ArrayMesh>(mesh_); array_mesh.IsValid()) {
        array_mesh->SetMaterial(material);
        return;
    }

    if (Ref<PrimitiveMesh> primitive_mesh = dynamic_pointer_cast<PrimitiveMesh>(mesh_); primitive_mesh.IsValid()) {
        primitive_mesh->SetMaterial(material);
    }
}

Ref<Material> MeshInstance3D::GetMeshMaterial() const {
    if (Ref<ArrayMesh> array_mesh = dynamic_pointer_cast<ArrayMesh>(mesh_); array_mesh.IsValid()) {
        return array_mesh->GetMaterial();
    }

    if (Ref<PrimitiveMesh> primitive_mesh = dynamic_pointer_cast<PrimitiveMesh>(mesh_); primitive_mesh.IsValid()) {
        return primitive_mesh->GetMaterial();
    }

    return {};
}

Ref<Material> MeshInstance3D::GetActiveMaterial() const {
    if (material_.IsValid()) {
        return material_;
    }

    return GetMeshMaterial();
}

void MeshInstance3D::SetVisibleInRgb(bool visible) {
    visible_in_rgb_ = visible;
}

bool MeshInstance3D::IsVisibleInRgb() const {
    return visible_in_rgb_;
}

void MeshInstance3D::SetCastShadow(bool cast_shadow) {
    cast_shadow_ = cast_shadow;
}

bool MeshInstance3D::IsCastShadow() const {
    return cast_shadow_;
}

PropertySerializationAction MeshInstance3D::ResolveSerializedProperty(
        const std::string& property_name,
        Variant* out_value) const {
    if (property_name == "mesh_material") {
        if (!mesh_.IsValid() || mesh_->IsBuiltIn() || !IsImportedMeshSourcePath(mesh_->GetPath())) {
            return PropertySerializationAction::Skip;
        }

        Ref<Material> mesh_material = GetMeshMaterial();
        if (!mesh_material.IsValid()) {
            return PropertySerializationAction::Skip;
        }

        LOG_TRACE("MeshInstance3D '{}' serializes imported mesh material from '{}' as mesh_material.",
                  GetName(),
                  mesh_->GetPath());
        if (out_value != nullptr) {
            *out_value = Variant(mesh_material);
        }
        return PropertySerializationAction::Override;
    }

    return Node3D::ResolveSerializedProperty(property_name, out_value);
}

}

GOBOT_REGISTRATION {

    USING_ENUM_BITWISE_OPERATORS;

    Class_<MeshInstance3D>("MeshInstance3D")
            .constructor()(CtorAsRawPtr)
            .property("mesh", &MeshInstance3D::GetMesh, &MeshInstance3D::SetMesh)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetRestorePriority(0)))
            .property("material", &MeshInstance3D::GetMaterial, &MeshInstance3D::SetMaterial)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetName("Material")
                                .SetUsageFlags(PropertyUsageFlags::Storage | PropertyUsageFlags::Editor)))
            .property("mesh_material", &MeshInstance3D::GetMeshMaterial, &MeshInstance3D::SetMeshMaterial)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetUsageFlags(PropertyUsageFlags::Storage)
                                .SetRestorePriority(10)
                                .SetInstanceOverridable(false)))
            .property("surface_color", &MeshInstance3D::GetSurfaceColor, &MeshInstance3D::SetSurfaceColor)
            .property("visible_in_rgb", &MeshInstance3D::IsVisibleInRgb, &MeshInstance3D::SetVisibleInRgb)
            .property("cast_shadow", &MeshInstance3D::IsCastShadow, &MeshInstance3D::SetCastShadow);

};
