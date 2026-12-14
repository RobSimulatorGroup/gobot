#include <gtest/gtest.h>

#include <gobot/core/io/image.hpp>
#include <gobot/rendering/headless_render_context.hpp>
#include <gobot/rendering/render_product.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>

#include <cstdlib>

namespace gobot {

TEST(RenderResourceLifetime, image_owns_current_snapshot_and_preserves_retained_versions) {
    auto image = MakeRef<Image>(2, 2, false, ImageFormat::RGBA8);
    auto first = image->GetStorageSnapshot();
    std::weak_ptr<const ImageStorageData> weak = first;
    first.reset();
    EXPECT_FALSE(weak.expired());
    auto retained = weak.lock();
    EXPECT_EQ(retained, image->GetStorageSnapshot());
    image->SetPixel(0, 0, Color{1.0f, 0.0f, 0.0f, 1.0f});
    const auto changed = image->GetStorageSnapshot();
    EXPECT_NE(retained, changed);
    EXPECT_EQ(retained->data[0], 0);
    EXPECT_EQ(changed->data[0], 255);
    image.Reset();
    EXPECT_EQ(changed->data[0], 255);
    retained.reset();
    EXPECT_TRUE(weak.expired());
}

TEST(RenderResourceLifetime, mesh_separates_topology_geometry_and_material_revisions) {
    auto mesh = MakeRef<ArrayMesh>();
    std::vector<Vector3> vertices{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
    mesh->SetSurface(vertices, {0, 1, 2});
    const auto retained = mesh->GetGeometry();
    ASSERT_NE(retained, nullptr);
    const auto geometry = mesh->GetGeometryRevision();
    const auto topology = mesh->GetTopologyRevision();
    EXPECT_FALSE(mesh->GetSurfaceMaterial(0).IsValid());
    mesh->SetMaterial(MakeRef<PBRMaterial3D>());
    EXPECT_EQ(mesh->GetGeometry(), retained);
    EXPECT_EQ(mesh->GetGeometryRevision(), geometry);
    EXPECT_EQ(mesh->GetTopologyRevision(), topology);
    EXPECT_TRUE(mesh->GetSurfaceMaterial(0).IsValid());
    vertices[0].z() = 0.1;
    mesh->SetSurface(vertices, {0, 1, 2});
    EXPECT_NE(mesh->GetGeometry(), retained);
    EXPECT_GT(mesh->GetGeometryRevision(), geometry);
    EXPECT_EQ(mesh->GetTopologyRevision(), topology);
    EXPECT_EQ(retained->surfaces.front().vertices[0].z(), 0);
    mesh->SetSurface(vertices, {0, 2, 1});
    EXPECT_GT(mesh->GetTopologyRevision(), topology);
}

TEST(RenderResourceLifetime, immutable_mesh_geometry_prevents_aliasing_from_prior_mutable_pointer) {
    MeshSurfaceList surfaces(1);
    surfaces[0].vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    surfaces[0].indices = {0, 1, 2};

    // Obtain a mutable raw pointer before passing surfaces by lvalue into SetSurfaces().
    Vector3* external_ptr = surfaces[0].vertices.data();
    ASSERT_NE(external_ptr, nullptr);

    auto mesh = MakeRef<ArrayMesh>();
    mesh->SetSurfaces(surfaces);
    const auto snapshot = mesh->GetGeometry();
    ASSERT_NE(snapshot, nullptr);
    const auto rev_before = mesh->GetGeometryRevision();
    auto runtime = dynamic_pointer_cast<ArrayMesh>(mesh->IsolateForRuntimeScene());
    ASSERT_TRUE(runtime.IsValid());

    // After publishing, source, snapshot, and runtime share a single immutable MeshGeometry snapshot.
    EXPECT_EQ(runtime->GetGeometry(), snapshot);
    EXPECT_EQ(runtime->GetGeometry()->surfaces.front().vertices.data(),
              snapshot->surfaces.front().vertices.data());
    EXPECT_EQ(runtime->GetGeometry()->surfaces.front().indices.data(),
              snapshot->surfaces.front().indices.data());

    // Writing through the previously-acquired mutable pointer must only affect caller's local copy.
    external_ptr[0] = Vector3{99.0, -5.0, 3.0};
    EXPECT_TRUE(surfaces[0].vertices[0].isApprox(Vector3{99.0, -5.0, 3.0}, 1.0e-5));
    EXPECT_TRUE(mesh->GetGeometry()->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_TRUE(snapshot->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_TRUE(runtime->GetGeometry()->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_EQ(mesh->GetGeometryRevision(), rev_before);

    // Moving a std::vector after capturing raw data() into a MeshSurfaceList and passing by rvalue
    // must not alias published geometry; the caller's list remains intact and owns moved_ptr.
    std::vector<Vector3> moved_vertices{{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 2.0, 0.0}};
    Vector3* moved_ptr = moved_vertices.data();
    ASSERT_NE(moved_ptr, nullptr);

    MeshSurfaceList moved_surfaces(1);
    moved_surfaces[0].vertices = std::move(moved_vertices);
    moved_surfaces[0].indices = {0, 1, 2};
    ASSERT_EQ(moved_surfaces[0].vertices.data(), moved_ptr);

    auto moved_mesh = MakeRef<ArrayMesh>();
    moved_mesh->SetSurfaces(std::move(moved_surfaces));
    const auto moved_snapshot = moved_mesh->GetGeometry();
    ASSERT_NE(moved_snapshot, nullptr);
    const auto moved_rev_before = moved_mesh->GetGeometryRevision();
    auto moved_runtime = dynamic_pointer_cast<ArrayMesh>(moved_mesh->IsolateForRuntimeScene());
    ASSERT_TRUE(moved_runtime.IsValid());
    EXPECT_EQ(moved_runtime->GetGeometry(), moved_snapshot);
    EXPECT_NE(moved_snapshot->surfaces.front().vertices.data(), moved_ptr);

    moved_ptr[0] = Vector3{-42.0, 7.0, 13.0};
    EXPECT_TRUE(moved_surfaces[0].vertices[0].isApprox(Vector3{-42.0, 7.0, 13.0}, 1.0e-5));
    EXPECT_TRUE(moved_mesh->GetGeometry()->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_TRUE(moved_snapshot->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_TRUE(moved_runtime->GetGeometry()->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_EQ(moved_mesh->GetGeometryRevision(), moved_rev_before);

    // Moving a std::vector after capturing raw data() into SetSurface() must also not alias.
    std::vector<Vector3> single_vertices{{0.0, 0.0, 0.0}, {3.0, 0.0, 0.0}, {0.0, 3.0, 0.0}};
    Vector3* single_ptr = single_vertices.data();
    ASSERT_NE(single_ptr, nullptr);

    auto single_mesh = MakeRef<ArrayMesh>();
    single_mesh->SetSurface(std::move(single_vertices), {0, 1, 2});
    const auto single_snapshot = single_mesh->GetGeometry();
    ASSERT_NE(single_snapshot, nullptr);
    auto single_runtime = dynamic_pointer_cast<ArrayMesh>(single_mesh->IsolateForRuntimeScene());
    ASSERT_TRUE(single_runtime.IsValid());
    EXPECT_EQ(single_runtime->GetGeometry(), single_snapshot);

    single_ptr[0] = Vector3{77.0, 88.0, 99.0};
    EXPECT_TRUE(single_mesh->GetGeometry()->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_TRUE(single_snapshot->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_TRUE(single_runtime->GetGeometry()->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));

    // Retaining a MeshSurfaceData* into an outer MeshSurfaceList before SetSurfaces(std::move(...))
    // must not alias the published snapshot, while runtime clones still share MeshGeometry.
    MeshSurfaceList outer_surfaces(1);
    outer_surfaces[0].vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    outer_surfaces[0].indices = {0, 1, 2};
    MeshSurfaceData* outer_alias = &outer_surfaces[0];

    auto outer_mesh = MakeRef<ArrayMesh>();
    outer_mesh->SetSurfaces(std::move(outer_surfaces));
    const auto outer_snapshot = outer_mesh->GetGeometry();
    ASSERT_NE(outer_snapshot, nullptr);
    const auto outer_rev_before = outer_mesh->GetGeometryRevision();
    const ObjectID outer_cache_id_before = outer_mesh->GetGeometryCacheId();
    auto outer_runtime = dynamic_pointer_cast<ArrayMesh>(outer_mesh->IsolateForRuntimeScene());
    ASSERT_TRUE(outer_runtime.IsValid());
    EXPECT_EQ(outer_runtime->GetGeometry(), outer_snapshot);
    EXPECT_EQ(outer_runtime->GetGeometryCacheId(), outer_cache_id_before);

    outer_alias->vertices[0] = Vector3{42.0, 0.0, 0.0};
    EXPECT_TRUE(outer_mesh->GetGeometry()->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_TRUE(outer_snapshot->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_TRUE(outer_runtime->GetGeometry()->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_EQ(outer_mesh->GetGeometryRevision(), outer_rev_before);
    EXPECT_EQ(outer_mesh->GetGeometryCacheId(), outer_cache_id_before);
    EXPECT_EQ(outer_runtime->GetGeometry(), outer_snapshot);
}

TEST(RenderResourceLifetime, isolated_runtime_mesh_detaches_gpu_cache_key_when_geometry_diverges) {
    auto source_box = MakeRef<BoxMesh>();
    source_box->SetSize({1.0, 1.0, 1.0});

    auto rt_a = dynamic_pointer_cast<BoxMesh>(source_box->IsolateForRuntimeScene());
    auto rt_b = dynamic_pointer_cast<BoxMesh>(source_box->IsolateForRuntimeScene());
    ASSERT_TRUE(rt_a.IsValid() && rt_b.IsValid());

    const ObjectID shared_cache_id = source_box->GetGeometryCacheId();
    EXPECT_EQ(rt_a->GetGeometryCacheId(), shared_cache_id);
    EXPECT_EQ(rt_b->GetGeometryCacheId(), shared_cache_id);
    EXPECT_EQ(rt_a->GetGeometry(), source_box->GetGeometry());
    EXPECT_EQ(rt_b->GetGeometry(), source_box->GetGeometry());

    // Resizing the source mesh must detach its GPU cache key from existing runtime copies.
    source_box->SetSize({5.0, 5.0, 5.0});
    EXPECT_NE(source_box->GetGeometryCacheId(), shared_cache_id);
    EXPECT_NE(source_box->GetGeometry(), rt_a->GetGeometry());
    EXPECT_EQ(rt_a->GetGeometryCacheId(), shared_cache_id);
    EXPECT_EQ(rt_b->GetGeometryCacheId(), shared_cache_id);
    EXPECT_EQ(rt_a->GetGeometry(), rt_b->GetGeometry());
    EXPECT_NEAR(rt_a->GetGeometry()->surfaces.front().bounds.GetExtents().x(), 0.5, 1.0e-5);
    EXPECT_NEAR(source_box->GetGeometry()->surfaces.front().bounds.GetExtents().x(), 2.5, 1.0e-5);

    // Resizing one runtime copy detaches it from its sibling too.
    rt_a->SetSize({3.0, 3.0, 3.0});
    EXPECT_NE(rt_a->GetGeometryCacheId(), shared_cache_id);
    EXPECT_NE(rt_a->GetGeometryCacheId(), source_box->GetGeometryCacheId());
    EXPECT_NE(rt_a->GetGeometry(), rt_b->GetGeometry());
    EXPECT_EQ(rt_b->GetGeometryCacheId(), shared_cache_id);

    // Render snapshots containing both source and runtime meshes expose distinct GPU cache IDs.
    Node3D root;
    auto* n_src = Object::New<MeshInstance3D>();
    n_src->SetName("Source");
    n_src->SetMesh(source_box);
    auto* n_rt = Object::New<MeshInstance3D>();
    n_rt->SetName("Runtime");
    n_rt->SetMesh(rt_b);
    root.AddChild(n_src);
    root.AddChild(n_rt);
    const RenderSceneSnapshot snap = CaptureRenderSceneSnapshot(&root);
    ASSERT_EQ(snap.visual_meshes.size(), 2u);
    EXPECT_NE(snap.visual_meshes[0].mesh_id, snap.visual_meshes[1].mesh_id);
}

TEST(RenderResourceLifetime, opengl_reuses_uploads_and_reclaims_inactive_resources) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }
    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();
    auto* renderer = RenderServer::GetInstance();
    Node3D root;
    auto* node = Object::New<MeshInstance3D>();
    auto mesh = MakeRef<ArrayMesh>();
    auto box = MakeRef<BoxMesh>();
    mesh->SetSurfaces(box->BuildSurfaceData());
    auto image = MakeRef<Image>(2, 2, false, ImageFormat::RGBA8);
    auto texture = MakeRef<Texture2D>(image);
    auto material = MakeRef<PBRMaterial3D>();
    material->SetAlbedoTexture(texture);
    node->SetMesh(mesh);
    node->SetMaterial(material);
    root.AddChild(node);
    Camera3D camera;
    camera.SetViewMatrix({0, -3, 1}, {0, 0, 0}, {0, 0, 1});
    RenderProductDesc desc;
    desc.width = 64;
    desc.height = 64;
    desc.device = RenderDevice::Cpu;
    RenderProduct product(desc);
    const auto capture = [&] {
        return product.Capture(CaptureRenderSceneSnapshot(&root), CaptureRenderViewSnapshot(camera));
    };
    ASSERT_NE(capture(), nullptr);
    const auto initial = renderer->GetSceneRendererStats().resources;
    ASSERT_EQ(initial.mesh_entries, 1);
    ASSERT_EQ(initial.texture_entries, 1);
    for (int frame = 0; frame < 10; ++frame) {
        camera.SetViewMatrix({0, -3, RealType(1 + frame * 0.01)}, {0, 0, 0}, {0, 0, 1});
        ASSERT_NE(capture(), nullptr);
    }
    const auto stationary = renderer->GetSceneRendererStats().resources;
    EXPECT_EQ(stationary.uploaded_bytes, initial.uploaded_bytes);
    for (int frame = 0; frame < 100; ++frame) {
        auto surfaces = mesh->GetSurfaces();
        surfaces[0].vertices[0].z() += 0.001;
        mesh->SetSurfaces(std::move(surfaces));
        ASSERT_NE(capture(), nullptr);
    }
    const auto deformed = renderer->GetSceneRendererStats().resources;
    EXPECT_EQ(deformed.geometry_uploads, initial.geometry_uploads + 100);
    EXPECT_EQ(deformed.index_uploads, initial.index_uploads);
    EXPECT_EQ(deformed.mesh_entries, 1);
    EXPECT_EQ(deformed.resident_bytes, initial.resident_bytes);
    texture->SetWrapU(TextureWrap::ClampToEdge);
    ASSERT_NE(capture(), nullptr);
    EXPECT_EQ(renderer->GetSceneRendererStats().resources.image_uploads, initial.image_uploads);
    image->SetPixel(0, 0, Color{1.0f, 0.0f, 0.0f, 1.0f});
    ASSERT_NE(capture(), nullptr);
    EXPECT_EQ(renderer->GetSceneRendererStats().resources.image_uploads, initial.image_uploads + 1);
    root.RemoveChild(node);
    Object::Delete(node);
    for (int frame = 0; frame < 4; ++frame) {
        ASSERT_NE(capture(), nullptr);
    }
    const auto retained_short = renderer->GetSceneRendererStats().resources;
    EXPECT_EQ(retained_short.mesh_entries, 1);
    EXPECT_EQ(retained_short.texture_entries, 1);
    for (int frame = 0; frame < 120; ++frame) {
        ASSERT_NE(capture(), nullptr);
    }
    const auto cleared = renderer->GetSceneRendererStats().resources;
    EXPECT_EQ(cleared.mesh_entries, 0);
    EXPECT_EQ(cleared.texture_entries, 0);
    EXPECT_EQ(cleared.resident_bytes, 0);
}

} // namespace gobot
