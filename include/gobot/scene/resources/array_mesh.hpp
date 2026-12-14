/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/scene/resources/mesh.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/core/color.hpp"
#include "gobot/core/math/matrix.hpp"

#include <vector>

namespace gobot {

class GOBOT_EXPORT ArrayMesh : public Mesh {
    GOBCLASS(ArrayMesh, Mesh)
public:
    ArrayMesh() = default;

    ~ArrayMesh() override = default;

    void SetSurface(const std::vector<Vector3>& vertices,
                    const std::vector<uint32_t>& indices,
                    const std::vector<Vector3>& normals = {},
                    const std::vector<Color>& colors = {},
                    const std::vector<Vector4>& tangents = {},
                    const std::vector<Vector2>& uv0 = {});

    void SetSurfaces(const MeshSurfaceList& surfaces);

    MeshSurfaceList GetSurfaces() const;

    const std::vector<Vector3>& GetVertices() const;

    const std::vector<uint32_t>& GetIndices() const;

    const std::vector<Vector3>& GetNormals() const;

    const std::vector<Color>& GetColors() const;

    void SetMaterial(const Ref<Material>& material);

    const Ref<Material>& GetMaterial() const;

protected:
    [[nodiscard]] Ref<Resource> IsolateForRuntimeSceneWithVisited(
            ResourceCloneMap& visited,
            std::unordered_set<ObjectID>* out_created_ids) const override;

    Ref<Resource> CloneWithVisited(bool copy_subresource, ResourceCloneContext& context) const override;

private:
    Ref<Material> material_{nullptr};
};

} // namespace gobot
