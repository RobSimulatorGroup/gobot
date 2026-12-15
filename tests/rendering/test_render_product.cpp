#include <gtest/gtest.h>

#include <gobot/rendering/headless_render_context.hpp>
#include <gobot/rendering/render_product.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/drivers/opengl/material_storage_gl.hpp>
#include <gobot/drivers/opengl/texture_storage.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/gaussian_splat_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/scene_command.hpp>
#include <gobot/scene/deformable_body_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/gaussian_splat.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/texture.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>

namespace gobot {

TEST(RenderProduct, deformable_surface_tracks_runtime_vertices_and_preserves_snapshots) {
    DeformableBody3D body;
    body.SetModel(DeformableBodyModel::ThinShell);
    auto mesh = MakeRef<SurfaceMesh>();
    mesh->SetVertices({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}});
    mesh->SetTriangles({0, 1, 2});
    mesh->SetUV0({{0, 0}, {1, 0}, {0, 1}});
    ASSERT_TRUE(mesh->Validate());
    body.SetSurfaceMesh(mesh);
    const auto before = CaptureRenderSceneSnapshot(&body);
    ASSERT_EQ(before.visual_meshes.size(), 1);
    body.SetRuntimeVertices({{0, 0, 1}, {1, 0, 1}, {0, 1, 1}});
    const auto after = CaptureRenderSceneSnapshot(&body);
    ASSERT_EQ(after.visual_meshes.size(), 1);
    EXPECT_EQ(before.visual_meshes[0].mesh_id, after.visual_meshes[0].mesh_id);
    EXPECT_EQ(before.visual_meshes[0].mesh_topology_revision,
              after.visual_meshes[0].mesh_topology_revision);
    EXPECT_NE(before.visual_meshes[0].mesh_revision, after.visual_meshes[0].mesh_revision);
    EXPECT_FLOAT_EQ(before.visual_meshes[0].GetSurface()->vertices[0].z(), 0);
    EXPECT_FLOAT_EQ(after.visual_meshes[0].GetSurface()->vertices[0].z(), 1);
    EXPECT_EQ(after.visual_meshes[0].GetSurface()->uv0, mesh->GetUV0());
    mesh->SetUV0({{0.2, 0.3}, {0.8, 0.3}, {0.2, 0.9}});
    EXPECT_EQ(body.GetRenderMesh()->GetGeometry()->surfaces.front().uv0, mesh->GetUV0());
    EXPECT_FLOAT_EQ(before.visual_meshes[0].GetSurface()->uv0[0].x(), 0);
    body.ClearRuntimeVertices();
    EXPECT_FLOAT_EQ(body.GetRenderMesh()->GetVertices()[0].z(), 0);
    body.SetDebugSurfaceColor(Color(0, 0, 0, 0));
    EXPECT_TRUE(CaptureRenderSceneSnapshot(&body).visual_meshes.empty());
    // A regular scene material does not inherit debug-surface visibility.
    body.SetMaterial(MakeRef<PBRMaterial3D>());
    EXPECT_EQ(CaptureRenderSceneSnapshot(&body).visual_meshes.size(), 1);
    body.SetVisible(false);
    EXPECT_TRUE(CaptureRenderSceneSnapshot(&body).visual_meshes.empty());
    mesh->SetUV0({{0, 0}});
    EXPECT_FALSE(mesh->Validate());
}

TEST(RenderProduct, exposes_requested_cpu_buffers_and_metadata) {
    auto render_server = std::make_unique<RenderServer>();
    auto* root = Object::New<Node3D>();
    root->SetName("World");
    Camera3D camera;
    camera.SetViewMatrix({2.0, -2.0, 1.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});

    RenderProductDesc desc;
    desc.width = 8;
    desc.height = 6;
    desc.outputs = {
            RenderOutputType::Rgb,
            RenderOutputType::LinearDepth,
            RenderOutputType::WorldNormal,
            RenderOutputType::InstanceId,
            RenderOutputType::SemanticId};
    desc.device = RenderDevice::Cpu;
    RenderProduct product(desc);

    const auto frame = product.Capture(CaptureRenderSceneSnapshot(root),
                                       CaptureRenderViewSnapshot(camera));
    ASSERT_NE(frame, nullptr);
    EXPECT_EQ(frame->GetOutputs().size(), 5);
    EXPECT_EQ(frame->Get(RenderOutputType::Rgb)->GetShape(),
              (std::vector<std::size_t>{6, 8, 3}));
    EXPECT_EQ(frame->Get(RenderOutputType::LinearDepth)->GetShape(),
              (std::vector<std::size_t>{6, 8}));
    EXPECT_EQ(frame->Get(RenderOutputType::WorldNormal)->GetDataType(), RenderDataType::Float32);
    EXPECT_EQ(frame->Get(RenderOutputType::InstanceId)->GetDataType(), RenderDataType::UInt32);
    EXPECT_EQ(frame->Get(RenderOutputType::Rgb)->GetByteSize(), 6u * 8u * 3u);

    Object::Delete(root);
}

TEST(RenderProduct, retained_buffers_hold_slots_and_pool_exhaustion_is_explicit) {
    auto render_server = std::make_unique<RenderServer>();
    auto* root = Object::New<Node3D>();
    Camera3D camera;

    RenderProductDesc desc;
    desc.width = 4;
    desc.height = 3;
    desc.outputs = {RenderOutputType::LinearDepth};
    desc.device = RenderDevice::Cpu;
    desc.frame_slots = 2;
    RenderProduct product(desc);
    const RenderSceneSnapshot scene = CaptureRenderSceneSnapshot(root);
    const RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);

    auto first_frame = product.Capture(scene, view);
    auto retained_first = first_frame->Get(RenderOutputType::LinearDepth);
    first_frame.reset();
    auto second_frame = product.Capture(scene, view);
    EXPECT_THROW(product.Capture(scene, view), std::runtime_error);

    second_frame.reset();
    EXPECT_NO_THROW(product.Capture(scene, view));
    retained_first.reset();

    Object::Delete(root);
}

TEST(RenderProduct, explicit_cuda_never_silently_falls_back) {
    auto render_server = std::make_unique<RenderServer>();
    auto* root = Object::New<Node3D>();
    Camera3D camera;

    RenderProductDesc desc;
    desc.width = 4;
    desc.height = 3;
    desc.device = RenderDevice::Cuda;
    RenderProduct product(desc);
    EXPECT_THROW(product.Capture(CaptureRenderSceneSnapshot(root),
                                 CaptureRenderViewSnapshot(camera)),
                 std::runtime_error);

    Object::Delete(root);
}

TEST(RenderProduct, gaussian_capture_never_silently_omits_cuda_background) {
    auto render_server = std::make_unique<RenderServer>();
    const std::filesystem::path path = "/tmp/gobot-render-product-gaussian.ply";
    std::ofstream(path)
            << "ply\nformat ascii 1.0\nelement vertex 1\n"
               "property float x\nproperty float y\nproperty float z\n"
               "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
               "property float opacity\n"
               "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
               "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
               "end_header\n0 0 0 0 0 0 0 0 0 0 1 0 0 0\n";
    Ref<GaussianSplatResource> resource = MakeRef<GaussianSplatResource>();
    ASSERT_TRUE(resource->LoadPly(path.string()));
    auto* root = Object::New<Node3D>();
    auto* gaussian = Object::New<GaussianSplat3D>();
    gaussian->SetSplat(resource);
    root->AddChild(gaussian);
    Camera3D camera;

    RenderProductDesc desc;
    desc.width = 4;
    desc.height = 3;
    desc.device = RenderDevice::Cpu;
    RenderProduct product(desc);
    EXPECT_THROW(product.Capture(CaptureRenderSceneSnapshot(root),
                                 CaptureRenderViewSnapshot(camera)),
                 std::runtime_error);

    desc.outputs = {RenderOutputType::LinearDepth};
    RenderProduct depth_only_product(desc);
    const auto depth_frame = depth_only_product.Capture(
            CaptureRenderSceneSnapshot(root), CaptureRenderViewSnapshot(camera));
    ASSERT_NE(depth_frame, nullptr);
    EXPECT_NE(depth_frame->Get(RenderOutputType::LinearDepth), nullptr);

    Object::Delete(root);
    std::filesystem::remove(path);
}

TEST(RenderProduct, p20_review_camera_sensor_rejects_tombstoned_camera_and_recovers_on_undo) {
    auto render_server = std::make_unique<RenderServer>();
    auto* root = Object::New<Node3D>();
    root->SetName("world");
    auto* camera = Object::New<Camera3D>();
    camera->SetName("camera");
    camera->SetPerspective(60.0, 0.1, 20.0);
    camera->SetViewMatrix({0.0, 0.0, 3.0}, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0});
    root->AddChild(camera);

    RenderProductDesc desc;
    desc.width = 8;
    desc.height = 6;
    desc.device = RenderDevice::Cpu;
    desc.outputs = {RenderOutputType::Rgb};

    CameraSensor sensor(camera, root, desc);
    auto before = sensor.Capture();
    ASSERT_NE(before, nullptr);
    ASSERT_NE(before->Get(RenderOutputType::Rgb), nullptr);

    SceneCommandStack stack;
    ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
            root->GetInstanceId(), camera->GetInstanceId(), true)));
    EXPECT_TRUE(camera->IsDeletedInUndo());
    EXPECT_THROW((void)sensor.Capture(), std::runtime_error);
    EXPECT_THROW((void)CameraSensor(camera, root, desc), std::invalid_argument);

    ASSERT_TRUE(stack.Undo());
    EXPECT_FALSE(camera->IsDeletedInUndo());
    auto after_undo = sensor.Capture();
    ASSERT_NE(after_undo, nullptr);
    ASSERT_NE(after_undo->Get(RenderOutputType::Rgb), nullptr);

    Object::Delete(root);
}

TEST(RenderProduct, opengl_default_shader_preserves_smooth_normals_and_guards_zero_tangents) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }
    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    auto* root = Object::New<Node3D>();
    auto* mesh_node = Object::New<MeshInstance3D>();
    auto mesh = MakeRef<ArrayMesh>();
    MeshSurfaceData surface;
    // Flat XY quad whose geometric normal is (0, 0, 1), but authored smooth normals point at
    // (0, -0.6, 0.8) and tangents are explicitly zero with a normal map attached.
    const Vector3 authored_normal{0.0, -0.6, 0.8};
    surface.vertices = {{-2.0, -2.0, 0.0}, {2.0, -2.0, 0.0}, {2.0, 2.0, 0.0}, {-2.0, 2.0, 0.0}};
    surface.indices = {0, 1, 2, 0, 2, 3};
    surface.normals = {authored_normal, authored_normal, authored_normal, authored_normal};
    surface.tangents = {Vector4::Zero(), Vector4::Zero(), Vector4::Zero(), Vector4::Zero()};
    surface.uv0 = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
    mesh->SetSurfaces({surface});

    auto normal_image = MakeRef<Image>(4, 4, false, ImageFormat::RGBA8);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            normal_image->SetPixel(x, y, Color{0.5f, 0.5f, 1.0f, 1.0f});
        }
    }
    auto material = MakeRef<PBRMaterial3D>();
    material->SetNormalTexture(MakeRef<Texture2D>(normal_image));
    material->SetDoubleSided(true);
    mesh_node->SetMesh(mesh);
    mesh_node->SetMaterial(material);
    root->AddChild(mesh_node);

    Camera3D camera;
    camera.SetPerspective(50.0, 0.1, 20.0);
    camera.SetAspect(1.0);
    camera.SetViewMatrix({0.0, 0.0, 3.0}, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0});

    RenderProductDesc desc;
    desc.width = 33;
    desc.height = 33;
    desc.device = RenderDevice::Cpu;
    desc.outputs = {RenderOutputType::Rgb, RenderOutputType::WorldNormal};
    RenderProduct product(desc);
    const auto frame = product.Capture(CaptureRenderSceneSnapshot(root),
                                       CaptureRenderViewSnapshot(camera));
    ASSERT_NE(frame, nullptr);
    const auto* normal_buf = frame->Get(RenderOutputType::WorldNormal).get();
    ASSERT_NE(normal_buf, nullptr);
    const auto* normals = static_cast<const float*>(normal_buf->GetData());
    const std::size_t center_idx = (16u * 33u + 16u) * 3u;
    EXPECT_TRUE(std::isfinite(normals[center_idx + 0]));
    EXPECT_TRUE(std::isfinite(normals[center_idx + 1]));
    EXPECT_TRUE(std::isfinite(normals[center_idx + 2]));
    EXPECT_NEAR(normals[center_idx + 0], 0.0f, 1e-2f);
    EXPECT_NEAR(normals[center_idx + 1], -0.6f, 1e-2f);
    EXPECT_NEAR(normals[center_idx + 2], 0.8f, 1e-2f);

    Object::Delete(root);
}

TEST(RenderProduct, opengl_material_and_texture_storage_free_and_preserve_bound_fbo) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }
    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    // Drain any prior GL errors
    while (glGetError() != GL_NO_ERROR) {}

    // 1. GLMaterialStorage: ShaderFree & ShaderProgramFree release RIDs and GL objects cleanly.
    auto* material_storage = dynamic_cast<opengl::GLMaterialStorage*>(RSG::material_storage);
    ASSERT_NE(material_storage, nullptr);
    const RID vs = material_storage->ShaderAllocate();
    material_storage->ShaderInitialize(vs, ShaderType::VertexShader);
    const RID fs = material_storage->ShaderAllocate();
    material_storage->ShaderInitialize(fs, ShaderType::FragmentShader);
    const RID prog = material_storage->ShaderProgramAllocate();
    material_storage->ShaderProgramInitialize(prog);
    // Passing an invalid/uninitialized optional geometry shader RID must fail safely without crashing.
    const RID stale_geo = material_storage->ShaderAllocate();
    material_storage->ShaderInitialize(stale_geo, ShaderType::VertexShader);
    material_storage->ShaderFree(stale_geo);
    material_storage->ShaderProgramSetRasterizerShader(prog, vs, fs, stale_geo, {}, {}, "stale_geo_test");
    material_storage->ShaderFree(vs);
    material_storage->ShaderFree(fs);
    material_storage->ShaderProgramFree(prog);
    EXPECT_EQ(glGetError(), static_cast<GLenum>(GL_NO_ERROR));

    // 2. TextureStorage: creating a new RenderTarget must not clear another bound FBO.
    auto* texture_storage = opengl::TextureStorage::GetInstance();
    ASSERT_NE(texture_storage, nullptr);
    const RID rt_a = texture_storage->RenderTargetCreate();
    texture_storage->RenderTargetSetSize(rt_a, 8, 8, 1);
    auto* target_a = texture_storage->GetRenderTarget(rt_a);
    ASSERT_NE(target_a, nullptr);
    ASSERT_NE(target_a->fbo, 0u);
    glBindFramebuffer(GL_FRAMEBUFFER, target_a->fbo);
    glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    const RID rt_b = texture_storage->RenderTargetCreate();
    texture_storage->RenderTargetSetSize(rt_b, 8, 8, 1);
    GLint bound_fbo = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &bound_fbo);
    EXPECT_EQ(static_cast<GLuint>(bound_fbo), target_a->fbo);

    const std::vector<std::uint8_t> pixels_a = texture_storage->RenderTargetReadRgbPixels(rt_a, false);
    ASSERT_EQ(pixels_a.size(), 8u * 8u * 3u);
    EXPECT_EQ(pixels_a[0], 255u);
    EXPECT_EQ(pixels_a[1], 0u);
    EXPECT_EQ(pixels_a[2], 0u);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    texture_storage->RenderTargetFree(rt_b);
    texture_storage->RenderTargetFree(rt_a);
    EXPECT_EQ(glGetError(), static_cast<GLenum>(GL_NO_ERROR));
}

// A headless EGL context temporarily installs the GL rasterizer factory. After it shuts down,
// later render servers must use the previously registered backend again instead of a GL backend
// that no longer has a current context.
TEST(RenderProduct, opengl_headless_context_restores_previous_rasterizer_on_shutdown) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }
    {
        HeadlessRenderContext context;
        ASSERT_TRUE(context.Initialize()) << context.GetLastError();
        ASSERT_NE(opengl::TextureStorage::GetInstance(), nullptr);
        context.Shutdown();
        EXPECT_FALSE(RenderServer::HasInstance());
    }

    auto render_server = std::make_unique<RenderServer>();
    auto* root = Object::New<Node3D>();
    root->SetName("World");
    Camera3D camera;
    camera.SetViewMatrix({2.0, -2.0, 1.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});

    RenderProductDesc desc;
    desc.width = 8;
    desc.height = 6;
    desc.outputs = {RenderOutputType::Rgb};
    desc.device = RenderDevice::Cpu;
    RenderProduct product(desc);
    const auto frame = product.Capture(CaptureRenderSceneSnapshot(root),
                                       CaptureRenderViewSnapshot(camera));
    ASSERT_NE(frame, nullptr);
    ASSERT_NE(frame->Get(RenderOutputType::Rgb), nullptr);
    EXPECT_EQ(frame->Get(RenderOutputType::Rgb)->GetByteSize(), 6u * 8u * 3u);

    Object::Delete(root);
}

} // namespace gobot
