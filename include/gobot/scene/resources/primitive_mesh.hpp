/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-12-21
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/scene/resources/mesh.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/core/math/matrix.hpp"

namespace gobot {

class GOBOT_EXPORT PrimitiveMesh : public Mesh {
    GOBCLASS(PrimitiveMesh, Mesh)
public:
    PrimitiveMesh() = default;

    ~PrimitiveMesh() override = default;

    void SetMaterial(const Ref<Material>& material);

    const Ref<Material>& GetMaterial() const;

protected:
    [[nodiscard]] Ref<Resource> IsolateForRuntimeSceneWithVisited(
            ResourceCloneMap& visited,
            std::unordered_set<ObjectID>* out_created_ids) const override;

    void SetGeneratedSurface(MeshSurfaceGeometry surface) const;

private:
    Ref<Material> material_{nullptr};
};


class GOBOT_EXPORT BoxMesh : public PrimitiveMesh {
    GOBCLASS(BoxMesh, PrimitiveMesh)
public:
    BoxMesh();

    void SetWidth(RealType p_width);

    RealType GetWidth() const;

    void SetSize(Vector3 size);

    const Vector3& GetSize() const;

    [[nodiscard]] bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

private:
    void UpdateMesh() const;

    Vector3 size_ = Vector3::Ones();
};

class GOBOT_EXPORT CylinderMesh : public PrimitiveMesh {
    GOBCLASS(CylinderMesh, PrimitiveMesh)
public:
    CylinderMesh();

    void SetRadius(RealType radius);

    RealType GetRadius() const;

    void SetHeight(RealType height);

    RealType GetHeight() const;

    void SetRadialSegments(int radial_segments);

    int GetRadialSegments() const;

    [[nodiscard]] bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

private:
    void UpdateMesh() const;

    RealType radius_{0.5};
    RealType height_{1.0};
    int radial_segments_{32};
};

class GOBOT_EXPORT PlaneMesh : public PrimitiveMesh {
    GOBCLASS(PlaneMesh, PrimitiveMesh)
public:
    PlaneMesh();

    void SetSize(Vector2 size);

    const Vector2& GetSize() const;

    [[nodiscard]] bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

private:
    void UpdateMesh() const;

    Vector2 size_{1.0, 1.0};
};

class GOBOT_EXPORT SphereMesh : public PrimitiveMesh {
    GOBCLASS(SphereMesh, PrimitiveMesh)
public:
    SphereMesh();

    void SetRadius(RealType radius);

    RealType GetRadius() const;

    void SetRadialSegments(int radial_segments);

    int GetRadialSegments() const;

    void SetRings(int rings);

    int GetRings() const;

    [[nodiscard]] bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

private:
    void UpdateMesh() const;

    RealType radius_{0.5};
    int radial_segments_{32};
    int rings_{16};
};


class GOBOT_EXPORT CapsuleMesh : public PrimitiveMesh {
    GOBCLASS(CapsuleMesh, PrimitiveMesh)
public:

    CapsuleMesh();
};



} // end of namespace gobot
