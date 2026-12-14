/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-27
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <memory>

#include <gobot/log.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/mesh.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include "gobot/rendering/render_server.hpp"

namespace {

void ExpectCompleteTexturedSurface(const gobot::Ref<gobot::Mesh>& mesh) {
    const auto geometry = mesh->GetGeometry();
    ASSERT_NE(geometry, nullptr);
    ASSERT_EQ(geometry->surfaces.size(), 1);
    const gobot::MeshSurfaceGeometry& surface = geometry->surfaces.front();
    ASSERT_FALSE(surface.vertices.empty());
    EXPECT_EQ(surface.normals.size(), surface.vertices.size());
    EXPECT_EQ(surface.uv0.size(), surface.vertices.size());
    EXPECT_EQ(surface.tangents.size(), surface.vertices.size());
    EXPECT_EQ(surface.indices.size() % 3, 0);
}

} // namespace

TEST(TestBoxMesh, test_create) {
    auto render_server = std::make_unique<gobot::RenderServer>();

    gobot::Variant variant = new gobot::BoxMesh();
    auto *r = variant.convert<gobot::Resource*>();
    gobot::Ref<gobot::Resource> a = gobot::Ref<gobot::Resource>(r);
    auto box_mesh = a.DynamicPointerCast<gobot::BoxMesh>();

    box_mesh->SetMaterial(new gobot::PBRMaterial3D());
    auto material = box_mesh->Get("material");
    gobot::Instance instance(material);
    ASSERT_TRUE(material.is_valid());
    ExpectCompleteTexturedSurface(box_mesh);

    const gobot::MeshSurfaceGeometry& surface = box_mesh->GetGeometry()->surfaces.front();
    for (std::size_t index = 0; index < surface.indices.size(); index += 3) {
        const std::uint32_t i0 = surface.indices[index];
        const std::uint32_t i1 = surface.indices[index + 1];
        const std::uint32_t i2 = surface.indices[index + 2];
        const gobot::Vector3 geometric_normal =
                (surface.vertices[i1] - surface.vertices[i0])
                        .cross(surface.vertices[i2] - surface.vertices[i0])
                        .normalized();
        EXPECT_GT(geometric_normal.dot(surface.normals[i0]), 0.99);
    }
}

TEST(TestBoxMesh, test_cast) {
    auto render_server = std::make_unique<gobot::RenderServer>();

    gobot::Variant variant =  gobot::Ref<gobot::Resource>(new gobot::PBRMaterial3D());
    ASSERT_TRUE(variant.can_convert<gobot::Ref<gobot::Material>>());
    ASSERT_TRUE(variant.can_convert<gobot::Ref<gobot::Resource>>());
}

TEST(TestCylinderMesh, test_properties_and_cast) {
    auto render_server = std::make_unique<gobot::RenderServer>();

    auto cylinder_mesh = gobot::MakeRef<gobot::CylinderMesh>();
    cylinder_mesh->SetRadius(0.75f);
    cylinder_mesh->SetHeight(2.5f);
    cylinder_mesh->SetRadialSegments(4);

    EXPECT_FLOAT_EQ(cylinder_mesh->GetRadius(), 0.75f);
    EXPECT_FLOAT_EQ(cylinder_mesh->GetHeight(), 2.5f);
    EXPECT_EQ(cylinder_mesh->GetRadialSegments(), 4);
    ExpectCompleteTexturedSurface(cylinder_mesh);

    gobot::Variant variant = cylinder_mesh;
    ASSERT_TRUE(variant.can_convert<gobot::Ref<gobot::PrimitiveMesh>>());
}

TEST(TestSphereMesh, test_properties_and_cast) {
    auto render_server = std::make_unique<gobot::RenderServer>();

    auto sphere_mesh = gobot::MakeRef<gobot::SphereMesh>();
    sphere_mesh->SetRadius(1.25f);
    sphere_mesh->SetRadialSegments(6);
    sphere_mesh->SetRings(5);

    EXPECT_FLOAT_EQ(sphere_mesh->GetRadius(), 1.25f);
    EXPECT_EQ(sphere_mesh->GetRadialSegments(), 6);
    EXPECT_EQ(sphere_mesh->GetRings(), 5);
    ExpectCompleteTexturedSurface(sphere_mesh);

    gobot::Variant variant = sphere_mesh;
    ASSERT_TRUE(variant.can_convert<gobot::Ref<gobot::PrimitiveMesh>>());
}

TEST(TestPlaneMesh, test_properties_and_cast) {
    auto render_server = std::make_unique<gobot::RenderServer>();

    auto plane_mesh = gobot::MakeRef<gobot::PlaneMesh>();
    plane_mesh->SetSize(gobot::Vector2{4.0f, 5.0f});

    EXPECT_FLOAT_EQ(plane_mesh->GetSize().x(), 4.0f);
    EXPECT_FLOAT_EQ(plane_mesh->GetSize().y(), 5.0f);
    ExpectCompleteTexturedSurface(plane_mesh);

    gobot::Variant variant = plane_mesh;
    ASSERT_TRUE(variant.can_convert<gobot::Ref<gobot::PrimitiveMesh>>());
}
