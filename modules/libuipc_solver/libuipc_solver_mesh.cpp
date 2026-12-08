/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "libuipc_solver_mesh.hpp"

#include <nlohmann/json.hpp>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gobot::libuipc_solver {
namespace {

using Json = nlohmann::json;
using uipc::IndexT;
using uipc::Matrix4x4;
using uipc::Vector3;
using uipc::Vector3i;
using uipc::Vector4i;

static_assert(sizeof(IndexT) == sizeof(std::int32_t));
static_assert(sizeof(Vector3) == 3 * sizeof(double));
static_assert(sizeof(Matrix4x4) == 16 * sizeof(double));

constexpr std::string_view kTetMagic = "GOBTIPC1";
constexpr std::string_view kTriangleMagic = "GOBTTRI1";

std::uint32_t ReadU32(std::span<const std::uint8_t> data, std::size_t* cursor) {
    if (*cursor > data.size() || data.size() - *cursor < 4) {
        throw std::runtime_error("IPC tetrahedral mesh blob is truncated");
    }
    std::uint32_t value = 0;
    for (std::size_t byte = 0; byte < 4; ++byte) {
        value |= static_cast<std::uint32_t>(data[*cursor + byte]) << (byte * 8U);
    }
    *cursor += 4;
    return value;
}

double ReadF64(std::span<const std::uint8_t> data, std::size_t* cursor) {
    if (*cursor > data.size() || data.size() - *cursor < 8) {
        throw std::runtime_error("IPC tetrahedral mesh blob is truncated");
    }
    std::uint64_t bits = 0;
    for (std::size_t byte = 0; byte < 8; ++byte) {
        bits |= static_cast<std::uint64_t>(data[*cursor + byte]) << (byte * 8U);
    }
    *cursor += 8;
    return std::bit_cast<double>(bits);
}

}  // namespace

TetMeshData DecodeTetMesh(std::span<const std::uint8_t> data) {
    if (data.size() < 24 ||
        std::string_view(reinterpret_cast<const char*>(data.data()), 8) != kTetMagic) {
        throw std::runtime_error("IPC tetrahedral mesh blob has invalid magic");
    }
    std::size_t cursor = 8;
    const std::uint32_t version = ReadU32(data, &cursor);
    const std::uint32_t vertex_count = ReadU32(data, &cursor);
    const std::uint32_t tetrahedron_count = ReadU32(data, &cursor);
    const std::uint32_t surface_triangle_count = ReadU32(data, &cursor);
    if (version != 1 || vertex_count == 0 || tetrahedron_count == 0) {
        throw std::runtime_error("IPC tetrahedral mesh blob has invalid metadata");
    }
    const std::uint64_t expected = 24ULL + static_cast<std::uint64_t>(vertex_count) * 24ULL +
                                   static_cast<std::uint64_t>(tetrahedron_count) * 16ULL +
                                   static_cast<std::uint64_t>(surface_triangle_count) * 12ULL;
    if (expected != data.size()) {
        throw std::runtime_error("IPC tetrahedral mesh blob byte length is inconsistent");
    }

    TetMeshData mesh;
    mesh.vertices.reserve(vertex_count);
    mesh.tetrahedra.reserve(tetrahedron_count);
    for (std::uint32_t index = 0; index < vertex_count; ++index) {
        Vector3 vertex{ReadF64(data, &cursor), ReadF64(data, &cursor), ReadF64(data, &cursor)};
        if (!vertex.allFinite()) {
            throw std::runtime_error("IPC tetrahedral mesh contains a non-finite vertex");
        }
        mesh.vertices.push_back(vertex);
    }
    for (std::uint32_t index = 0; index < tetrahedron_count; ++index) {
        Vector4i tetrahedron;
        for (std::size_t corner = 0; corner < 4; ++corner) {
            const std::uint32_t vertex = ReadU32(data, &cursor);
            if (vertex >= vertex_count) {
                throw std::runtime_error("IPC tetrahedral mesh contains an invalid index");
            }
            tetrahedron[static_cast<Eigen::Index>(corner)] = static_cast<IndexT>(vertex);
        }
        mesh.tetrahedra.push_back(tetrahedron);
    }
    cursor += static_cast<std::size_t>(surface_triangle_count) * 12;
    return mesh;
}

TriangleMeshData DecodeTriangleMesh(std::span<const std::uint8_t> data) {
    if (data.size() < 20 ||
        std::string_view(reinterpret_cast<const char*>(data.data()), 8) !=
                kTriangleMagic) {
        throw std::runtime_error("IPC triangle mesh blob has invalid magic");
    }
    std::size_t cursor = 8;
    const std::uint32_t version = ReadU32(data, &cursor);
    const std::uint32_t vertex_count = ReadU32(data, &cursor);
    const std::uint32_t triangle_count = ReadU32(data, &cursor);
    if (version != 1 || vertex_count == 0 || triangle_count == 0) {
        throw std::runtime_error("IPC triangle mesh blob has invalid metadata");
    }
    const std::uint64_t expected =
            20ULL + static_cast<std::uint64_t>(vertex_count) * 24ULL +
            static_cast<std::uint64_t>(triangle_count) * 12ULL;
    if (expected != data.size()) {
        throw std::runtime_error(
                "IPC triangle mesh blob byte length is inconsistent");
    }

    TriangleMeshData mesh;
    mesh.vertices.reserve(vertex_count);
    mesh.triangles.reserve(triangle_count);
    for (std::uint32_t index = 0; index < vertex_count; ++index) {
        Vector3 vertex{ReadF64(data, &cursor), ReadF64(data, &cursor),
                       ReadF64(data, &cursor)};
        if (!vertex.allFinite()) {
            throw std::runtime_error(
                    "IPC triangle mesh contains a non-finite vertex");
        }
        mesh.vertices.push_back(vertex);
    }
    for (std::uint32_t index = 0; index < triangle_count; ++index) {
        Vector3i triangle;
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const std::uint32_t vertex = ReadU32(data, &cursor);
            if (vertex >= vertex_count) {
                throw std::runtime_error(
                        "IPC triangle mesh contains an invalid index");
            }
            triangle[static_cast<Eigen::Index>(corner)] =
                    static_cast<IndexT>(vertex);
        }
        mesh.triangles.push_back(triangle);
    }
    return mesh;
}

Matrix4x4 ParseTransform(const Json& value, std::string_view description) {
    if (!value.is_object() || !value.contains("matrix_row_major") ||
        !value["matrix_row_major"].is_array() ||
        value["matrix_row_major"].size() != 16) {
        throw std::runtime_error(std::string(description) + " must contain a 4x4 row-major matrix");
    }
    Matrix4x4 result;
    for (std::size_t index = 0; index < 16; ++index) {
        const double scalar = value["matrix_row_major"][index].get<double>();
        if (!std::isfinite(scalar)) {
            throw std::runtime_error(std::string(description) + " contains a non-finite value");
        }
        result(static_cast<Eigen::Index>(index / 4),
               static_cast<Eigen::Index>(index % 4)) = scalar;
    }
    return result;
}

Vector3 ParseVector3(const Json& value, std::string_view description) {
    if (!value.is_array() || value.size() != 3) {
        throw std::runtime_error(std::string(description) + " must contain three values");
    }
    Vector3 result{value[0].get<double>(), value[1].get<double>(), value[2].get<double>()};
    if (!result.allFinite()) {
        throw std::runtime_error(std::string(description) + " contains a non-finite value");
    }
    return result;
}

Vector3 TransformPoint(const Matrix4x4& transform, const Vector3& point) {
    const Eigen::Vector4d homogeneous = transform * Eigen::Vector4d{point.x(), point.y(), point.z(), 1.0};
    return homogeneous.head<3>();
}

TriangleMeshData MakeBox(const Vector3& size) {
    if (!size.allFinite() || (size.array() <= 0.0).any()) {
        throw std::runtime_error("IPC box collision shape has invalid size");
    }
    const Vector3 h = size * 0.5;
    TriangleMeshData mesh;
    mesh.vertices = {
            {-h.x(), -h.y(), -h.z()}, {h.x(), -h.y(), -h.z()},
            {h.x(), h.y(), -h.z()},   {-h.x(), h.y(), -h.z()},
            {-h.x(), -h.y(), h.z()},  {h.x(), -h.y(), h.z()},
            {h.x(), h.y(), h.z()},    {-h.x(), h.y(), h.z()}};
    mesh.triangles = {
            {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
            {0, 1, 5}, {0, 5, 4}, {3, 7, 6}, {3, 6, 2},
            {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5}};
    return mesh;
}

TriangleMeshData MakeSphere(double radius) {
    if (!std::isfinite(radius) || radius <= 0.0) {
        throw std::runtime_error("IPC sphere collision shape has invalid radius");
    }
    constexpr int kSegments = 16;
    constexpr int kRings = 8;
    TriangleMeshData mesh;
    mesh.vertices.push_back(Vector3{0.0, 0.0, radius});
    for (int ring = 1; ring < kRings; ++ring) {
        const double phi = std::numbers::pi * static_cast<double>(ring) /
                           static_cast<double>(kRings);
        for (int segment = 0; segment < kSegments; ++segment) {
            const double theta = 2.0 * std::numbers::pi * static_cast<double>(segment) /
                                 static_cast<double>(kSegments);
            mesh.vertices.push_back(Vector3{radius * std::sin(phi) * std::cos(theta),
                                            radius * std::sin(phi) * std::sin(theta),
                                            radius * std::cos(phi)});
        }
    }
    const IndexT bottom = static_cast<IndexT>(mesh.vertices.size());
    mesh.vertices.push_back(Vector3{0.0, 0.0, -radius});
    for (int segment = 0; segment < kSegments; ++segment) {
        const IndexT next = static_cast<IndexT>((segment + 1) % kSegments);
        mesh.triangles.push_back(Vector3i{0, 1 + segment, 1 + next});
    }
    for (int ring = 0; ring < kRings - 2; ++ring) {
        const IndexT current = 1 + ring * kSegments;
        const IndexT next_ring = current + kSegments;
        for (int segment = 0; segment < kSegments; ++segment) {
            const IndexT next = static_cast<IndexT>((segment + 1) % kSegments);
            mesh.triangles.push_back(
                    Vector3i{current + segment, next_ring + segment, current + next});
            mesh.triangles.push_back(
                    Vector3i{current + next, next_ring + segment, next_ring + next});
        }
    }
    const IndexT last_ring = 1 + (kRings - 2) * kSegments;
    for (int segment = 0; segment < kSegments; ++segment) {
        const IndexT next = static_cast<IndexT>((segment + 1) % kSegments);
        mesh.triangles.push_back(
                Vector3i{last_ring + next, last_ring + segment, bottom});
    }
    return mesh;
}

TriangleMeshData MakeCylinder(double radius, double height) {
    if (!std::isfinite(radius) || radius <= 0.0 ||
        !std::isfinite(height) || height <= 0.0) {
        throw std::runtime_error(
                "IPC cylinder collision shape has invalid dimensions");
    }
    constexpr int kSegments = 16;
    const double half_height = height * 0.5;
    TriangleMeshData mesh;
    mesh.vertices.reserve(kSegments * 2 + 2);
    for (int end = 0; end < 2; ++end) {
        const double z = end == 0 ? half_height : -half_height;
        for (int segment = 0; segment < kSegments; ++segment) {
            const double angle = 2.0 * std::numbers::pi *
                                 static_cast<double>(segment) /
                                 static_cast<double>(kSegments);
            mesh.vertices.push_back(
                    Vector3{radius * std::cos(angle),
                            radius * std::sin(angle), z});
        }
    }
    const IndexT top_center = static_cast<IndexT>(mesh.vertices.size());
    mesh.vertices.push_back(Vector3{0.0, 0.0, half_height});
    const IndexT bottom_center = static_cast<IndexT>(mesh.vertices.size());
    mesh.vertices.push_back(Vector3{0.0, 0.0, -half_height});
    for (int segment = 0; segment < kSegments; ++segment) {
        const IndexT next = static_cast<IndexT>((segment + 1) % kSegments);
        const IndexT top = static_cast<IndexT>(segment);
        const IndexT top_next = next;
        const IndexT bottom = static_cast<IndexT>(kSegments + segment);
        const IndexT bottom_next = static_cast<IndexT>(kSegments) + next;
        mesh.triangles.push_back(Vector3i{top_center, top, top_next});
        mesh.triangles.push_back(
                Vector3i{bottom_center, bottom_next, bottom});
        mesh.triangles.push_back(Vector3i{top, bottom, top_next});
        mesh.triangles.push_back(Vector3i{top_next, bottom, bottom_next});
    }
    return mesh;
}

TriangleMeshData MakeCapsule(double radius, double height) {
    if (!std::isfinite(radius) || radius <= 0.0 ||
        !std::isfinite(height) || height <= 0.0) {
        throw std::runtime_error(
                "IPC capsule collision shape has invalid dimensions");
    }
    constexpr int kSegments = 16;
    constexpr int kHemisphereRings = 4;
    const double half_height = height * 0.5;
    TriangleMeshData mesh;
    mesh.vertices.push_back(Vector3{0.0, 0.0, half_height + radius});

    std::vector<std::pair<double, double>> rings;
    for (int ring = 1; ring <= kHemisphereRings; ++ring) {
        const double angle = std::numbers::pi * 0.5 *
                             static_cast<double>(ring) /
                             static_cast<double>(kHemisphereRings);
        rings.emplace_back(radius * std::sin(angle),
                           half_height + radius * std::cos(angle));
    }
    rings.emplace_back(radius, -half_height);
    for (int ring = kHemisphereRings - 1; ring >= 1; --ring) {
        const double angle = std::numbers::pi * 0.5 *
                             static_cast<double>(ring) /
                             static_cast<double>(kHemisphereRings);
        rings.emplace_back(radius * std::sin(angle),
                           -half_height - radius * std::cos(angle));
    }
    for (const auto& [ring_radius, z] : rings) {
        for (int segment = 0; segment < kSegments; ++segment) {
            const double angle = 2.0 * std::numbers::pi *
                                 static_cast<double>(segment) /
                                 static_cast<double>(kSegments);
            mesh.vertices.push_back(
                    Vector3{ring_radius * std::cos(angle),
                            ring_radius * std::sin(angle), z});
        }
    }
    const IndexT bottom = static_cast<IndexT>(mesh.vertices.size());
    mesh.vertices.push_back(Vector3{0.0, 0.0, -half_height - radius});
    for (int segment = 0; segment < kSegments; ++segment) {
        const IndexT next = static_cast<IndexT>((segment + 1) % kSegments);
        mesh.triangles.push_back(Vector3i{0, 1 + segment, 1 + next});
    }
    for (std::size_t ring = 0; ring + 1 < rings.size(); ++ring) {
        const IndexT current = 1 + static_cast<IndexT>(ring * kSegments);
        const IndexT next_ring = current + kSegments;
        for (int segment = 0; segment < kSegments; ++segment) {
            const IndexT next = static_cast<IndexT>((segment + 1) % kSegments);
            mesh.triangles.push_back(Vector3i{
                    current + segment, next_ring + segment, current + next});
            mesh.triangles.push_back(Vector3i{
                    current + next, next_ring + segment, next_ring + next});
        }
    }
    const IndexT last_ring =
            1 + static_cast<IndexT>((rings.size() - 1) * kSegments);
    for (int segment = 0; segment < kSegments; ++segment) {
        const IndexT next = static_cast<IndexT>((segment + 1) % kSegments);
        mesh.triangles.push_back(
                Vector3i{last_ring + next, last_ring + segment, bottom});
    }
    return mesh;
}

void AppendShape(TriangleMeshData* destination,
                 TriangleMeshData source,
                 const Matrix4x4& transform) {
    if (destination->vertices.size() + source.vertices.size() >
        static_cast<std::size_t>(std::numeric_limits<IndexT>::max())) {
        throw std::runtime_error("IPC affine collision mesh exceeds libuipc index capacity");
    }
    const IndexT offset = static_cast<IndexT>(destination->vertices.size());
    for (const Vector3& vertex : source.vertices) {
        destination->vertices.push_back(TransformPoint(transform, vertex));
    }
    for (const Vector3i& triangle : source.triangles) {
        destination->triangles.push_back((triangle.array() + offset).matrix());
    }
}

}  // namespace gobot::libuipc_solver
