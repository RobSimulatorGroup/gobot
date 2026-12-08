/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <nlohmann/json_fwd.hpp>
#include <uipc/common/type_define.h>

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace gobot::libuipc_solver {

inline constexpr std::string_view kTetEncoding = "gobot.tetrahedral-mesh.le.v1";
inline constexpr std::string_view kTriangleEncoding = "gobot.triangle-mesh.le.v1";

struct TetMeshData {
    std::vector<uipc::Vector3> vertices;
    std::vector<uipc::Vector4i> tetrahedra;
};

struct TriangleMeshData {
    std::vector<uipc::Vector3> vertices;
    std::vector<uipc::Vector3i> triangles;
};

TetMeshData DecodeTetMesh(std::span<const std::uint8_t> data);
TriangleMeshData DecodeTriangleMesh(std::span<const std::uint8_t> data);

uipc::Matrix4x4 ParseTransform(const nlohmann::json& value,
                               std::string_view description);
uipc::Vector3 ParseVector3(const nlohmann::json& value,
                           std::string_view description);
uipc::Vector3 TransformPoint(const uipc::Matrix4x4& transform,
                             const uipc::Vector3& point);

TriangleMeshData MakeBox(const uipc::Vector3& size);
TriangleMeshData MakeSphere(double radius);
TriangleMeshData MakeCylinder(double radius, double height);
TriangleMeshData MakeCapsule(double radius, double height);

void AppendShape(TriangleMeshData* destination,
                 TriangleMeshData source,
                 const uipc::Matrix4x4& transform);

}  // namespace gobot::libuipc_solver
