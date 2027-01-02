#include "gobot/rendering/luisa_renderer_module_api.hpp"
#include "gobot/rendering/headless_render_context.hpp"
#include "gobot/rendering/render_product.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/drivers/opengl/texture_storage.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/environment_3d.hpp"
#include "gobot/scene/gaussian_splat_3d.hpp"
#include "gobot/scene/light_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/resources/gaussian_splat.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"
#include "gobot/scene/resources/texture.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/scene_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include <gtest/gtest.h>

namespace gobot {

TEST(LuisaRendererModule, ExportsMatchingBackendNeutralAbi) {
    void* library = dlopen(GOBOT_TEST_LUISA_MODULE_PATH, RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(library, nullptr) << dlerror();

    auto get_api = reinterpret_cast<GetLuisaRendererModuleApi>(
            dlsym(library, "gobot_luisa_renderer_get_api"));
    ASSERT_NE(get_api, nullptr) << dlerror();

    const LuisaRendererModuleApi* api = get_api();
    ASSERT_NE(api, nullptr);
    EXPECT_EQ(api->abi_version, GOBOT_LUISA_RENDERER_ABI_VERSION);
    EXPECT_EQ(api->data_layout, LuisaRendererDataLayout());
    ASSERT_NE(api->create, nullptr);
    ASSERT_NE(api->destroy, nullptr);
    ASSERT_NE(api->capabilities, nullptr);
    ASSERT_NE(api->render, nullptr);
    ASSERT_NE(api->render_gaussian_background, nullptr);
    ASSERT_NE(api->reset_accumulation, nullptr);
    ASSERT_NE(api->capture_render_product, nullptr);
    ASSERT_NE(api->release_render_product, nullptr);
    ASSERT_NE(api->readback_render_product, nullptr);

    const SceneRendererCapabilities capabilities = api->capabilities(nullptr);
    EXPECT_TRUE(capabilities.ray_tracing_available);
    EXPECT_TRUE(capabilities.realtime);
    EXPECT_TRUE(capabilities.progressive);
    EXPECT_TRUE(capabilities.direct_presentation_interop);
    EXPECT_TRUE(capabilities.cuda_render_products);
    EXPECT_EQ(capabilities.gaussian_splatting,
              static_cast<bool>(GOBOT_TEST_HAS_GSPLAT_INFERENCE));
    EXPECT_EQ(capabilities.gaussian_splat_cuda,
              static_cast<bool>(GOBOT_TEST_HAS_GSPLAT_INFERENCE));
    EXPECT_EQ(capabilities.backend_name, "LuisaCompute CUDA");

    EXPECT_EQ(dlclose(library), 0);
}

TEST(LuisaRendererModule, RejectsMismatchedAbiAndUsesCpuRenderProduct) {
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY",
                     GOBOT_TEST_LUISA_BAD_ABI_MODULE_PATH,
                     1),
              0);
    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();
    RenderServer* render_server = RenderServer::GetInstance();
    ASSERT_NE(render_server, nullptr);

    const SceneRendererCapabilities capabilities =
            render_server->GetSceneRendererCapabilities();
    EXPECT_FALSE(capabilities.ray_tracing_available);
    EXPECT_FALSE(capabilities.cuda_render_products);
    EXPECT_NE(capabilities.status.find("ABI"), std::string::npos)
            << capabilities.status;

    auto* root = Object::New<Node3D>();
    auto* mesh = Object::New<MeshInstance3D>();
    mesh->SetName("box");
    mesh->SetMesh(MakeRef<BoxMesh>());
    root->AddChild(mesh);
    Camera3D camera;
    camera.SetViewMatrix({0.0, -3.0, 0.0},
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 1.0});

    RenderProductDesc desc;
    desc.width = 16;
    desc.height = 12;
    desc.device = RenderDevice::Auto;
    RenderProduct product(desc);
    const std::shared_ptr<RenderFrame> frame = product.Capture(
            CaptureRenderSceneSnapshot(root), CaptureRenderViewSnapshot(camera));
    ASSERT_NE(frame, nullptr);
    EXPECT_EQ(product.GetDevice(), RenderDevice::Cpu);
    EXPECT_NE(frame->Get(RenderOutputType::Rgb), nullptr);
    Object::Delete(root);
}

TEST(LuisaRendererModule, HonorsExplicitMissingLibraryOverrideWithoutAutoDiscovery) {
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY",
                     "/nonexistent/gobot_missing_luisa_renderer_override.so",
                     1),
              0);
    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();
    RenderServer* render_server = RenderServer::GetInstance();
    ASSERT_NE(render_server, nullptr);

    const SceneRendererCapabilities capabilities =
            render_server->GetSceneRendererCapabilities();
    EXPECT_FALSE(capabilities.ray_tracing_available);
    EXPECT_FALSE(capabilities.cuda_render_products);
    EXPECT_NE(capabilities.status.find("GOBOT_LUISA_RENDERER_LIBRARY"), std::string::npos)
            << capabilities.status;

    auto* root = Object::New<Node3D>();
    auto* mesh = Object::New<MeshInstance3D>();
    mesh->SetName("box");
    mesh->SetMesh(MakeRef<BoxMesh>());
    root->AddChild(mesh);
    Camera3D camera;
    camera.SetViewMatrix({0.0, -3.0, 0.0},
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 1.0});

    RenderProductDesc cuda_desc;
    cuda_desc.width = 8;
    cuda_desc.height = 8;
    cuda_desc.device = RenderDevice::Cuda;
    RenderProduct cuda_product(cuda_desc);
    EXPECT_THROW(cuda_product.Capture(CaptureRenderSceneSnapshot(root),
                                      CaptureRenderViewSnapshot(camera)),
                 std::runtime_error);
    Object::Delete(root);
    unsetenv("GOBOT_LUISA_RENDERER_LIBRARY");
}

TEST(LuisaRendererGpu, RendersCudaRenderProductAovs) {
    const char* run_gpu_test = std::getenv("GOBOT_RUN_LUISA_GPU_TEST");
    if (run_gpu_test == nullptr || std::string{run_gpu_test} != "1") {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA runner.";
    }
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);

    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) {
            Object::Delete(node);
        }
    };
    std::unique_ptr<Node3D, decltype(delete_node)> root(Object::New<Node3D>(), delete_node);
    root->SetName("World");
    root->SetSemanticLabel("crate");
    auto* mesh = Object::New<MeshInstance3D>();
    mesh->SetName("box");
    mesh->SetMesh(MakeRef<BoxMesh>());
    root->AddChild(mesh);

    constexpr int width = 65;
    constexpr int height = 49;
    Camera3D camera;
    camera.SetPerspective(55.0, 0.05, 20.0);
    camera.SetViewMatrix({0.0, -3.0, 0.0},
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 1.0});
    RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);
    view.camera.projection = Matrix4::Perspective(
            55.0, static_cast<RealType>(width) / height, 0.05, 20.0);
    view.camera.view_projection = view.camera.projection * view.camera.view;
    const RenderSceneSnapshot scene = CaptureRenderSceneSnapshot(root.get());

    RenderProductDesc desc;
    desc.width = width;
    desc.height = height;
    desc.device = RenderDevice::Cuda;
    desc.mode = RenderProductMode::Minimal;
    desc.outputs = {RenderOutputType::Rgb,
                    RenderOutputType::LinearDepth,
                    RenderOutputType::WorldNormal,
                    RenderOutputType::InstanceId,
                    RenderOutputType::SemanticId};
    RenderProduct product(desc);
    const std::shared_ptr<RenderFrame> frame = product.Capture(scene, view);
    ASSERT_NE(frame, nullptr);
    EXPECT_EQ(product.GetDevice(), RenderDevice::Cuda);

    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3u);
    std::vector<float> depth(static_cast<std::size_t>(width) * height);
    std::vector<float> normal(static_cast<std::size_t>(width) * height * 3u);
    std::vector<std::uint32_t> instance(static_cast<std::size_t>(width) * height);
    std::vector<std::uint32_t> semantic(static_cast<std::size_t>(width) * height);
    EXPECT_TRUE(frame->Get(RenderOutputType::Rgb)->CopyToHost(rgb.data(), rgb.size()));
    EXPECT_TRUE(frame->Get(RenderOutputType::LinearDepth)
                        ->CopyToHost(depth.data(), depth.size() * sizeof(float)));
    EXPECT_TRUE(frame->Get(RenderOutputType::WorldNormal)
                        ->CopyToHost(normal.data(), normal.size() * sizeof(float)));
    EXPECT_TRUE(frame->Get(RenderOutputType::InstanceId)
                        ->CopyToHost(instance.data(), instance.size() * sizeof(std::uint32_t)));
    EXPECT_TRUE(frame->Get(RenderOutputType::SemanticId)
                        ->CopyToHost(semantic.data(), semantic.size() * sizeof(std::uint32_t)));

    const std::size_t center = static_cast<std::size_t>(height / 2) * width + width / 2;
    EXPECT_NEAR(depth[center], 2.5f, 1.0e-3f);
    EXPECT_NEAR(normal[center * 3u], 0.0f, 1.0e-4f);
    EXPECT_NEAR(normal[center * 3u + 1u], -1.0f, 1.0e-4f);
    EXPECT_NEAR(normal[center * 3u + 2u], 0.0f, 1.0e-4f);
    EXPECT_NE(instance[center], 0u);
    EXPECT_NE(semantic[center], 0u);
    EXPECT_EQ(frame->GetInstancePaths().at(instance[center]), "box");
    EXPECT_EQ(frame->GetSemanticLabels().at(semantic[center]), "crate");

    EXPECT_TRUE(std::isinf(depth.front()));
    EXPECT_EQ(instance.front(), 0u);
    EXPECT_EQ(semantic.front(), 0u);
    EXPECT_FLOAT_EQ(normal[0], 0.0f);
    EXPECT_FLOAT_EQ(normal[1], 0.0f);
    EXPECT_FLOAT_EQ(normal[2], 0.0f);
}

TEST(LuisaRendererGpu, ReusesDeformingGeometryAndRetiresOldSceneVersions) {
    if (std::getenv("GOBOT_RUN_LUISA_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA runner.";
    }
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);
    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();
    Node3D root;
    auto* node = Object::New<MeshInstance3D>();
    auto mesh = MakeRef<ArrayMesh>();
    auto box = MakeRef<BoxMesh>();
    mesh->SetSurfaces(box->BuildSurfaceData());
    node->SetMesh(mesh);
    root.AddChild(node);
    Camera3D camera;
    camera.SetViewMatrix({0, -3, 1}, {0, 0, 0}, {0, 0, 1});
    RenderProductDesc desc;
    desc.width = 32;
    desc.height = 32;
    desc.device = RenderDevice::Cuda;
    RenderProduct product(desc);
    const auto capture = [&] {
        return product.Capture(CaptureRenderSceneSnapshot(&root), CaptureRenderViewSnapshot(camera));
    };
    auto retained = capture();
    ASSERT_NE(retained, nullptr);
    const auto initial = RenderServer::GetInstance()->GetSceneRendererStats().resources;
    ASSERT_EQ(initial.mesh_entries, 1);
    for (int frame = 0; frame < 100; ++frame) {
        auto surfaces = mesh->GetSurfaces();
        surfaces[0].vertices[0].z() += 0.0001;
        mesh->SetSurfaces(std::move(surfaces));
        ASSERT_NE(capture(), nullptr);
    }
    const auto deformed = RenderServer::GetInstance()->GetSceneRendererStats().resources;
    EXPECT_EQ(deformed.mesh_entries, 1);
    EXPECT_EQ(deformed.geometry_uploads, initial.geometry_uploads + 100);
    EXPECT_EQ(deformed.index_uploads, initial.index_uploads);
    EXPECT_EQ(deformed.resident_bytes, initial.resident_bytes);
    auto image = MakeRef<Image>(2, 2, false, ImageFormat::RGBA8);
    auto texture = MakeRef<Texture2D>(image);
    auto material = MakeRef<PBRMaterial3D>();
    material->SetAlbedoTexture(texture);
    node->SetMaterial(material);
    for (int frame = 0; frame < 10; ++frame) {
        image->SetPixel(0, 0, Color{frame * 0.1f, 0.0f, 0.0f, 1.0f});
        ASSERT_NE(capture(), nullptr);
        EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.texture_entries, 1);
    }
    const auto textured = RenderServer::GetInstance()->GetSceneRendererStats().resources;
    texture->SetWrapU(TextureWrap::ClampToEdge);
    ASSERT_NE(capture(), nullptr);
    EXPECT_EQ(RenderServer::GetInstance()->GetSceneRendererStats().resources.image_uploads, textured.image_uploads);
    root.RemoveChild(node);
    Object::Delete(node);
    ASSERT_NE(capture(), nullptr);
    const auto cleared = RenderServer::GetInstance()->GetSceneRendererStats().resources;
    EXPECT_EQ(cleared.mesh_entries, 0);
    EXPECT_EQ(cleared.texture_entries, 0);
    EXPECT_EQ(cleared.resident_bytes, 0);
    // A retained output frame is independent of the scene resource cache.
    EXPECT_NE(retained->Get(RenderOutputType::Rgb), nullptr);
}

TEST(LuisaRendererGpu, CompositesGaussianBackgroundBehindProxyAovs) {
#if !GOBOT_TEST_HAS_GSPLAT_INFERENCE
    GTEST_SKIP() << "The Luisa renderer was built without gsplat inference support.";
#endif
    const char* run_gpu_test = std::getenv("GOBOT_RUN_LUISA_GPU_TEST");
    if (run_gpu_test == nullptr || std::string{run_gpu_test} != "1") {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA runner.";
    }
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);

    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();
    const std::filesystem::path ply_path = "/tmp/gobot-gsplat-gpu-test.ply";
    {
        std::ofstream stream(ply_path);
        stream << "ply\nformat ascii 1.0\nelement vertex 2\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                  "property float opacity\n"
                  "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                  "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
                  "end_header\n"
                  "0 0 0 1.75 -1.75 -1.75 10 -0.693147 -0.693147 -0.693147 1 0 0 0\n"
                  "10 -2.9 0 -1.75 1.75 -1.75 10 -0.693147 -0.693147 -0.693147 1 0 0 0\n";
    }
    Ref<GaussianSplatResource> resource = MakeRef<GaussianSplatResource>();
    std::string load_error;
    ASSERT_TRUE(resource->LoadPly(ply_path.string(), &load_error)) << load_error;

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) Object::Delete(node);
    };
    std::unique_ptr<Node3D, decltype(delete_node)> root(Object::New<Node3D>(), delete_node);
    auto* environment = Object::New<Environment3D>();
    environment->SetClearColor({0.0f, 0.0f, 0.0f, 1.0f});
    environment->SetSkyColor({0.0f, 0.0f, 0.0f, 1.0f});
    environment->SetGroundColor({0.0f, 0.0f, 0.0f, 1.0f});
    root->AddChild(environment);
    auto* gaussian = Object::New<GaussianSplat3D>();
    gaussian->SetName("environment");
    gaussian->SetSplat(resource);
    root->AddChild(gaussian);
    auto* proxy = Object::New<MeshInstance3D>();
    proxy->SetName("proxy");
    proxy->SetMesh(MakeRef<BoxMesh>());
    proxy->SetVisibleInRgb(false);
    proxy->SetCastShadow(false);
    auto proxy_material = MakeRef<PBRMaterial3D>();
    proxy_material->SetAlphaMode(AlphaMode::Blend);
    proxy_material->SetAlbedo({0.2f, 0.8f, 0.2f, 0.2f});
    proxy_material->SetEmissive({0.0f, 10.0f, 0.0f, 1.0f});
    proxy->SetMaterial(proxy_material);
    root->AddChild(proxy);

    constexpr int width = 64;
    constexpr int height = 64;
    Camera3D camera;
    camera.SetPerspective(55.0, 0.05, 20.0);
    camera.SetViewMatrix({0.0, -3.0, 0.0},
                         {0.0, 0.0, 0.0},
                         {0.0, 0.0, 1.0});
    RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);
    view.camera.projection = Matrix4::Perspective(55.0, 1.0, 0.05, 20.0);
    view.camera.view_projection = view.camera.projection * view.camera.view;

    RenderProductDesc desc;
    desc.width = width;
    desc.height = height;
    desc.device = RenderDevice::Cuda;
    desc.mode = RenderProductMode::Minimal;
    desc.outputs = {RenderOutputType::Rgb,
                    RenderOutputType::LinearDepth,
                    RenderOutputType::InstanceId};
    RenderProduct product(desc);
    const std::shared_ptr<RenderFrame> frame = product.Capture(
            CaptureRenderSceneSnapshot(root.get()), view);
    ASSERT_NE(frame, nullptr);

    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3u);
    std::vector<float> depth(static_cast<std::size_t>(width) * height);
    std::vector<std::uint32_t> instance(static_cast<std::size_t>(width) * height);
    ASSERT_TRUE(frame->Get(RenderOutputType::Rgb)->CopyToHost(rgb.data(), rgb.size()));
    ASSERT_TRUE(frame->Get(RenderOutputType::LinearDepth)
                        ->CopyToHost(depth.data(), depth.size() * sizeof(float)));
    ASSERT_TRUE(frame->Get(RenderOutputType::InstanceId)
                        ->CopyToHost(instance.data(), instance.size() * sizeof(std::uint32_t)));
    const std::size_t center = static_cast<std::size_t>(height / 2) * width + width / 2;
    EXPECT_GT(rgb[center * 3u], rgb[center * 3u + 1u] + 40u);
    EXPECT_GT(rgb[center * 3u], rgb[center * 3u + 2u] + 40u);
    EXPECT_NEAR(depth[center], 2.5f, 1.0e-3f);
    EXPECT_NE(instance[center], 0u);

    RenderProductDesc cpu_desc = desc;
    cpu_desc.device = RenderDevice::Cpu;
    RenderProduct cpu_product(cpu_desc);
    const std::shared_ptr<RenderFrame> cpu_frame = cpu_product.Capture(
            CaptureRenderSceneSnapshot(root.get()), view);
    ASSERT_NE(cpu_frame, nullptr);
    EXPECT_EQ(cpu_product.GetDevice(), RenderDevice::Cpu);
    std::vector<std::uint8_t> cpu_rgb(static_cast<std::size_t>(width) * height * 3u);
    ASSERT_TRUE(cpu_frame->Get(RenderOutputType::Rgb)->CopyToHost(
            cpu_rgb.data(), cpu_rgb.size()));
    EXPECT_EQ(cpu_rgb[center * 3u], rgb[center * 3u]);
    EXPECT_EQ(cpu_rgb[center * 3u + 1u], rgb[center * 3u + 1u]);
    EXPECT_EQ(cpu_rgb[center * 3u + 2u], rgb[center * 3u + 2u]);

    RenderServer* render_server = RenderServer::GetInstance();
    ASSERT_NE(render_server, nullptr);
    const RID viewport = render_server->ViewportCreate();
    render_server->ViewportSetSize(viewport, width, height);
    SceneRendererSettings settings;
    settings.mode = SceneRendererMode::Raster;
    settings.raster.anti_aliasing = RasterAntiAliasingMode::Disabled;
    render_server->SetSceneRendererSettings(settings);
    camera.SetAspect(1.0);
    render_server->RenderSceneToViewport(viewport, root.get(), &camera);
    const std::vector<std::uint8_t> viewport_rgb =
            render_server->ReadViewportRgbPixels(viewport, true);
    ASSERT_EQ(viewport_rgb.size(), rgb.size());
    EXPECT_GT(viewport_rgb[center * 3u], viewport_rgb[center * 3u + 1u] + 40u);
    EXPECT_GT(viewport_rgb[center * 3u], viewport_rgb[center * 3u + 2u] + 40u);
    const SceneRendererStats stats = render_server->GetSceneRendererStats();
    EXPECT_EQ(stats.active_mode, SceneRendererMode::Raster) << stats.status;
    EXPECT_EQ(stats.gaussian_count, 2u) << stats.status;
    EXPECT_GT(stats.gaussian_splat_ms, 0.0) << stats.status;

    settings.mode = SceneRendererMode::RealtimeRayTracing;
    settings.denoise = false;
    render_server->SetSceneRendererSettings(settings);
    render_server->RenderSceneToViewport(viewport, root.get(), &camera);
    const std::vector<std::uint8_t> ray_traced_rgb =
            render_server->ReadViewportRgbPixels(viewport, true);
    ASSERT_EQ(ray_traced_rgb.size(), rgb.size());
    EXPECT_LT(ray_traced_rgb[center * 3u], 10u);
    EXPECT_LT(ray_traced_rgb[center * 3u + 1u], 10u);
    EXPECT_LT(ray_traced_rgb[center * 3u + 2u], 10u);

    // Reject world scales that underflow/overflow GPU float32 representation rather
    // than silently submitting a degenerate zero-scale model matrix to gsplat.
    const std::vector<double> invalid_scales = {0.0, 1.0e-60, 1.0e-40, 1.0e60};
    for (const double invalid_scale : invalid_scales) {
        gaussian->SetScale({static_cast<RealType>(invalid_scale),
                            static_cast<RealType>(invalid_scale),
                            static_cast<RealType>(invalid_scale)});
        const RenderSceneSnapshot invalid_scene = CaptureRenderSceneSnapshot(root.get());
        EXPECT_THROW(
                static_cast<void>(product.Capture(invalid_scene, view)),
                std::runtime_error)
                << "scale=" << invalid_scale;
    }

    // Restoring a valid positive float32-representable scale must capture cleanly again.
    gaussian->SetScale({1.0, 1.0, 1.0});
    const std::shared_ptr<RenderFrame> recovered = product.Capture(
            CaptureRenderSceneSnapshot(root.get()), view);
    ASSERT_NE(recovered, nullptr);
    ASSERT_TRUE(recovered->Get(RenderOutputType::Rgb)->CopyToHost(rgb.data(), rgb.size()));
    EXPECT_GT(rgb[center * 3u], rgb[center * 3u + 1u] + 40u);
    EXPECT_GT(rgb[center * 3u], rgb[center * 3u + 2u] + 40u);

    render_server->Free(viewport);
    std::filesystem::remove(ply_path);
}

TEST(LuisaRendererGpu, RendersProgressiveFramesAndResetsAccumulation) {
    const char* run_gpu_test = std::getenv("GOBOT_RUN_LUISA_GPU_TEST");
    if (run_gpu_test == nullptr || std::string{run_gpu_test} != "1") {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA/OpenGL runner.";
    }

    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);

    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();
    RenderServer* render_server = RenderServer::GetInstance();
    ASSERT_NE(render_server, nullptr);

    auto delete_tree = [](SceneTree* tree) {
        if (tree != nullptr) {
            Object::Delete(tree);
        }
    };
    std::unique_ptr<SceneTree, decltype(delete_tree)> tree(
            Object::New<SceneTree>(), delete_tree);
    tree->Initialize();

    auto material = MakeRef<PBRMaterial3D>();
    material->SetAlbedo({0.15f, 0.55f, 0.9f, 1.0f});
    material->SetRoughness(0.35);
    material->SetEmissive({0.08f, 0.02f, 0.01f, 1.0f});
    auto* mesh = Object::New<MeshInstance3D>();
    mesh->SetMesh(MakeRef<BoxMesh>());
    mesh->SetMaterial(material);
    tree->GetRoot()->AddChild(mesh, true);

    constexpr int width = 160;
    constexpr int height = 120;
    Camera3D camera;
    camera.SetAspect(static_cast<RealType>(width) / static_cast<RealType>(height));
    camera.SetPerspective(55.0, 0.05, 100.0);
    camera.SetViewMatrix({2.4, -3.0, 1.8}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});

    const RID viewport = render_server->ViewportCreate();
    render_server->ViewportSetSize(viewport, width, height);

    SceneRendererSettings settings;
    settings.mode = SceneRendererMode::ProgressivePathTracing;
    settings.samples_per_frame = 1;
    settings.max_accumulated_samples = 16;
    settings.max_bounces = 2;
    settings.denoise = false;
    settings.adaptive_quality = false;
    render_server->SetSceneRendererSettings(settings);

    const SceneRendererCapabilities capabilities =
            render_server->GetSceneRendererCapabilities();
    ASSERT_TRUE(capabilities.ray_tracing_available) << capabilities.status;
    EXPECT_EQ(capabilities.backend_name, "LuisaCompute CUDA");

    for (std::uint64_t expected_samples = 1; expected_samples <= 3; ++expected_samples) {
        render_server->RenderSceneToViewport(viewport, tree->GetRoot(), &camera);
        const SceneRendererStats stats = render_server->GetSceneRendererStats();
        ASSERT_EQ(stats.active_mode, SceneRendererMode::ProgressivePathTracing) << stats.status;
        EXPECT_EQ(stats.accumulated_samples, expected_samples);
    }

    const std::vector<std::uint8_t> pixels =
            render_server->ReadViewportRgbPixels(viewport, true);
    ASSERT_EQ(pixels.size(), static_cast<std::size_t>(width * height * 3));
    const auto [minimum, maximum] = std::minmax_element(pixels.begin(), pixels.end());
    ASSERT_NE(minimum, pixels.end());
    EXPECT_GT(*maximum, 16u);
    EXPECT_GT(static_cast<int>(*maximum) - static_cast<int>(*minimum), 8);

    camera.SetViewMatrix({2.8, -3.0, 2.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    render_server->RenderSceneToViewport(viewport, tree->GetRoot(), &camera);
    const SceneRendererStats reset_stats = render_server->GetSceneRendererStats();
    ASSERT_EQ(reset_stats.active_mode, SceneRendererMode::ProgressivePathTracing)
            << reset_stats.status;
    EXPECT_EQ(reset_stats.accumulated_samples, 1u);

    constexpr int resized_width = 96;
    constexpr int resized_height = 72;
    render_server->ViewportSetSize(viewport, resized_width, resized_height);
    camera.SetAspect(static_cast<RealType>(resized_width) /
                     static_cast<RealType>(resized_height));
    render_server->RenderSceneToViewport(viewport, tree->GetRoot(), &camera);
    const SceneRendererStats resized_stats = render_server->GetSceneRendererStats();
    ASSERT_EQ(resized_stats.active_mode, SceneRendererMode::ProgressivePathTracing)
            << resized_stats.status;
    EXPECT_EQ(resized_stats.accumulated_samples, 1u);
    const std::vector<std::uint8_t> resized_pixels =
            render_server->ReadViewportRgbPixels(viewport, true);
    ASSERT_EQ(resized_pixels.size(),
              static_cast<std::size_t>(resized_width * resized_height * 3));

    render_server->RenderSceneToViewport(viewport, tree->GetRoot(), &camera);
    const SceneRendererStats consecutive_stats = render_server->GetSceneRendererStats();
    ASSERT_EQ(consecutive_stats.active_mode, SceneRendererMode::ProgressivePathTracing)
            << consecutive_stats.status;
    EXPECT_EQ(consecutive_stats.accumulated_samples, 2u);

    std::unique_ptr<SceneTree, decltype(delete_tree)> empty_tree(
            Object::New<SceneTree>(), delete_tree);
    empty_tree->Initialize();
    render_server->RenderSceneToViewport(viewport, empty_tree->GetRoot(), &camera);
    const SceneRendererStats fallback_stats = render_server->GetSceneRendererStats();
    EXPECT_EQ(fallback_stats.active_mode, SceneRendererMode::Raster);
    EXPECT_NE(fallback_stats.status.find("Scene has no renderable mesh"), std::string::npos)
            << fallback_stats.status;

    render_server->Free(viewport);
}

TEST(LuisaRendererGpu, ZeroTangentNormalMapEnvironmentRotationAndOcclusion) {
    const char* run_gpu_test = std::getenv("GOBOT_RUN_LUISA_GPU_TEST");
    if (run_gpu_test == nullptr || std::string{run_gpu_test} != "1") {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA runner.";
    }
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);

    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) {
            Object::Delete(node);
        }
    };
    std::unique_ptr<Node3D, decltype(delete_node)> root(Object::New<Node3D>(), delete_node);
    root->SetName("World");

    // Half-red / half-blue equirectangular environment texture to verify environment_rotation.
    auto env_img = MakeRef<Image>(8, 4, false, ImageFormat::RGBA8);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 8; ++x) {
            const Color color = x < 4 ? Color{1.0f, 0.0f, 0.0f, 1.0f} : Color{0.0f, 0.0f, 1.0f, 1.0f};
            env_img->SetPixel(x, y, color);
        }
    }
    auto env_tex = MakeRef<Texture2D>(env_img);
    env_tex->SetMinFilter(TextureFilter::Nearest);
    env_tex->SetMagFilter(TextureFilter::Nearest);

    auto* env = Object::New<Environment3D>();
    env->SetEnvironmentTexture(env_tex);
    env->SetEnvironmentIntensity(1.5);
    env->SetAmbientIntensity(1.0);
    env->SetExposure(1.0);
    root->AddChild(env);

    // Small quad in the center with zero tangents, a normal map, and an occlusion map.
    auto quad_mesh = MakeRef<ArrayMesh>();
    MeshSurfaceData surface;
    surface.vertices = {{-0.4, 0.0, -0.4}, {0.4, 0.0, -0.4}, {0.4, 0.0, 0.4}, {-0.4, 0.0, 0.4}};
    surface.indices = {0, 1, 2, 0, 2, 3};
    surface.normals = {{0, -1, 0}, {0, -1, 0}, {0, -1, 0}, {0, -1, 0}};
    surface.tangents = {Vector4::Zero(), Vector4::Zero(), Vector4::Zero(), Vector4::Zero()};
    surface.uv0 = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    quad_mesh->SetSurfaces({surface});

    auto normal_img = MakeRef<Image>(2, 2, false, ImageFormat::RGBA8);
    auto occ_img = MakeRef<Image>(2, 2, false, ImageFormat::RGBA8);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            normal_img->SetPixel(x, y, Color{0.5f, 0.5f, 1.0f, 1.0f});
            occ_img->SetPixel(x, y, Color{0.0f, 0.0f, 0.0f, 1.0f});
        }
    }
    auto mat = MakeRef<PBRMaterial3D>();
    mat->SetAlbedo(Color{0.9f, 0.9f, 0.9f, 1.0f});
    mat->SetNormalTexture(MakeRef<Texture2D>(normal_img));
    mat->SetOcclusionTexture(MakeRef<Texture2D>(occ_img));
    mat->SetOcclusionStrength(0.0);
    mat->SetDoubleSided(true);

    auto* mesh_node = Object::New<MeshInstance3D>();
    mesh_node->SetName("ZeroTangentQuad");
    mesh_node->SetMesh(quad_mesh);
    mesh_node->SetMaterial(mat);
    root->AddChild(mesh_node);

    constexpr int width = 33;
    constexpr int height = 33;
    Camera3D camera;
    camera.SetPerspective(55.0, 0.05, 20.0);
    camera.SetAspect(1.0);
    camera.SetViewMatrix({0.0, -3.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    const RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);

    RenderProductDesc desc;
    desc.width = width;
    desc.height = height;
    desc.device = RenderDevice::Cuda;
    desc.mode = RenderProductMode::Minimal;
    desc.outputs = {RenderOutputType::Rgb, RenderOutputType::WorldNormal};
    RenderProduct product(desc);

    std::vector<std::uint8_t> rgb_unoccluded(static_cast<std::size_t>(width) * height * 3u);
    std::vector<float> normal_buf(static_cast<std::size_t>(width) * height * 3u);

    // 1. Unoccluded + identity env rotation
    RenderSceneSnapshot scene0 = CaptureRenderSceneSnapshot(root.get());
    scene0.environment.environment_rotation = Matrix3::Identity();
    auto frame0 = product.Capture(scene0, view);
    ASSERT_NE(frame0, nullptr);
    ASSERT_TRUE(frame0->Get(RenderOutputType::Rgb)->CopyToHost(rgb_unoccluded.data(), rgb_unoccluded.size()));
    ASSERT_TRUE(frame0->Get(RenderOutputType::WorldNormal)->CopyToHost(
            normal_buf.data(), normal_buf.size() * sizeof(float)));

    const std::size_t center = static_cast<std::size_t>(height / 2) * width + (width / 2);
    const std::size_t corner = 2u * width + 2u; // background sky pixel
    EXPECT_TRUE(std::isfinite(normal_buf[center * 3u + 0u]));
    EXPECT_TRUE(std::isfinite(normal_buf[center * 3u + 1u]));
    EXPECT_TRUE(std::isfinite(normal_buf[center * 3u + 2u]));
    EXPECT_NEAR(normal_buf[center * 3u + 1u], -1.0f, 1e-2f);

    // 2. Rotated environment (180 degrees around Z swaps red/blue halves)
    RenderSceneSnapshot scene_rot = scene0;
    scene_rot.environment.environment_rotation =
            AngleAxis(Math_PI, Vector3::UnitZ()).toRotationMatrix();
    std::vector<std::uint8_t> rgb_rotated(rgb_unoccluded.size());
    auto frame_rot = product.Capture(scene_rot, view);
    ASSERT_NE(frame_rot, nullptr);
    ASSERT_TRUE(frame_rot->Get(RenderOutputType::Rgb)->CopyToHost(rgb_rotated.data(), rgb_rotated.size()));
    const int bg_diff =
            std::abs(static_cast<int>(rgb_unoccluded[corner * 3u + 0u]) - static_cast<int>(rgb_rotated[corner * 3u + 0u])) +
            std::abs(static_cast<int>(rgb_unoccluded[corner * 3u + 2u]) - static_cast<int>(rgb_rotated[corner * 3u + 2u]));
    EXPECT_GT(bg_diff, 80);

    // 3. Full occlusion_strength = 1.0 with black occlusion texture darkens ambient response
    mat->SetOcclusionStrength(1.0);
    RenderSceneSnapshot scene_occ = CaptureRenderSceneSnapshot(root.get());
    std::vector<std::uint8_t> rgb_occluded(rgb_unoccluded.size());
    auto frame_occ = product.Capture(scene_occ, view);
    ASSERT_NE(frame_occ, nullptr);
    ASSERT_TRUE(frame_occ->Get(RenderOutputType::Rgb)->CopyToHost(rgb_occluded.data(), rgb_occluded.size()));
    const int unocc_luma = static_cast<int>(rgb_unoccluded[center * 3u + 0u]) +
                           static_cast<int>(rgb_unoccluded[center * 3u + 1u]) +
                           static_cast<int>(rgb_unoccluded[center * 3u + 2u]);
    const int occ_luma = static_cast<int>(rgb_occluded[center * 3u + 0u]) +
                         static_cast<int>(rgb_occluded[center * 3u + 1u]) +
                         static_cast<int>(rgb_occluded[center * 3u + 2u]);
    EXPECT_GT(unocc_luma, 100);
    EXPECT_LT(occ_luma, 15);
}

TEST(LuisaRendererGpu, AlphaMaskCutsPrimaryRaysAndShadowsAndDoubleSidedCullsBackface) {
    const char* run_gpu_test = std::getenv("GOBOT_RUN_LUISA_GPU_TEST");
    if (run_gpu_test == nullptr || std::string{run_gpu_test} != "1") {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA runner.";
    }
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);

    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) {
            Object::Delete(node);
        }
    };
    std::unique_ptr<Node3D, decltype(delete_node)> root(Object::New<Node3D>(), delete_node);
    root->SetName("World");

    auto* env = Object::New<Environment3D>();
    env->SetAmbientIntensity(0.0);
    env->SetExposure(1.0);
    root->AddChild(env);

    auto* light = Object::New<DirectionalLight3D>();
    light->SetName("KeyLight");
    light->SetColor(Color{1.0f, 1.0f, 1.0f, 1.0f});
    light->SetIntensity(3.0);
    light->SetShadowEnabled(true);
    // DirectionalLight3D direction (to-light) is local +Z; +90 deg around X maps +Z to -Y (camera side).
    light->SetQuaternion(Quaternion(AngleAxis(Math_PI * 0.5, Vector3::UnitX())));
    root->AddChild(light);

    auto make_quad = [](RealType y, bool flip_winding) {
        auto mesh = MakeRef<ArrayMesh>();
        MeshSurfaceData surface;
        surface.vertices = {{-2.0, y, -2.0}, {2.0, y, -2.0}, {2.0, y, 2.0}, {-2.0, y, 2.0}};
        surface.indices = flip_winding ? std::vector<std::uint32_t>{0, 2, 1, 0, 3, 2}
                                       : std::vector<std::uint32_t>{0, 1, 2, 0, 2, 3};
        const Vector3 n = flip_winding ? Vector3{0, 1, 0} : Vector3{0, -1, 0};
        surface.normals = {n, n, n, n};
        surface.uv0 = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
        mesh->SetSurfaces({surface});
        return mesh;
    };

    // Mask texture: left half opaque (u < 0.5, alpha = 1), right half cutout (u >= 0.5, alpha = 0).
    auto mask_img = MakeRef<Image>(4, 4, false, ImageFormat::RGBA8);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            const float a = x < 2 ? 1.0f : 0.0f;
            mask_img->SetPixel(x, y, Color{1.0f, 0.1f, 0.1f, a});
        }
    }
    auto mask_tex = MakeRef<Texture2D>(mask_img);
    mask_tex->SetMinFilter(TextureFilter::Nearest);
    mask_tex->SetMagFilter(TextureFilter::Nearest);

    auto front_mat = MakeRef<PBRMaterial3D>();
    front_mat->SetAlbedo(Color{1.0f, 1.0f, 1.0f, 1.0f});
    front_mat->SetAlbedoTexture(mask_tex);
    front_mat->SetAlphaMode(AlphaMode::Mask);
    front_mat->SetAlphaCutoff(0.5);
    front_mat->SetDoubleSided(true);

    auto* front_node = Object::New<MeshInstance3D>();
    front_node->SetName("FrontMask");
    front_node->SetMesh(make_quad(0.0, false));
    front_node->SetMaterial(front_mat);
    root->AddChild(front_node);

    auto back_mat = MakeRef<PBRMaterial3D>();
    back_mat->SetAlbedo(Color{0.1f, 0.9f, 0.1f, 1.0f});
    back_mat->SetDoubleSided(true);

    auto* back_node = Object::New<MeshInstance3D>();
    back_node->SetName("BackOpaque");
    back_node->SetMesh(make_quad(2.0, false));
    back_node->SetMaterial(back_mat);
    root->AddChild(back_node);

    constexpr int width = 32;
    constexpr int height = 32;
    Camera3D camera;
    camera.SetPerspective(55.0, 0.05, 20.0);
    camera.SetAspect(1.0);
    camera.SetViewMatrix({0.0, -3.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    const RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);

    RenderProductDesc desc;
    desc.width = width;
    desc.height = height;
    desc.device = RenderDevice::Cuda;
    desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::InstanceId};
    RenderProduct product(desc);

    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3u);
    std::vector<float> depth(static_cast<std::size_t>(width) * height);
    std::vector<std::uint32_t> instance_id(static_cast<std::size_t>(width) * height);

    auto frame = product.Capture(CaptureRenderSceneSnapshot(root.get()), view);
    ASSERT_NE(frame, nullptr);
    ASSERT_TRUE(frame->Get(RenderOutputType::Rgb)->CopyToHost(rgb.data(), rgb.size()));
    ASSERT_TRUE(frame->Get(RenderOutputType::LinearDepth)->CopyToHost(depth.data(), depth.size() * sizeof(float)));
    ASSERT_TRUE(frame->Get(RenderOutputType::InstanceId)->CopyToHost(
            instance_id.data(), instance_id.size() * sizeof(std::uint32_t)));

    const std::size_t left_px = static_cast<std::size_t>(height / 2) * width + (width / 4);
    const std::size_t right_px = static_cast<std::size_t>(height / 2) * width + (3 * width / 4);
    // Left half hits FrontMask at depth ~3.0; right half passes through cutout to BackOpaque at depth ~5.0
    EXPECT_NEAR(depth[left_px], 3.0f, 0.1f);
    EXPECT_NEAR(depth[right_px], 5.0f, 0.1f);
    EXPECT_NE(instance_id[left_px], 0u);
    EXPECT_NE(instance_id[right_px], 0u);
    EXPECT_NE(instance_id[left_px], instance_id[right_px]);
    // Right cutout must also let directional shadow rays pass through so BackOpaque is lit green.
    EXPECT_GT(rgb[right_px * 3u + 1u], 80u);

    // Double-sided check: flip front quad to face away from camera (single-sided should be culled).
    front_node->SetMesh(make_quad(0.0, true));
    front_mat->SetAlphaMode(AlphaMode::Opaque);
    front_mat->SetAlbedoTexture({});
    front_mat->SetDoubleSided(false);
    auto frame_culled = product.Capture(CaptureRenderSceneSnapshot(root.get()), view);
    ASSERT_NE(frame_culled, nullptr);
    ASSERT_TRUE(frame_culled->Get(RenderOutputType::LinearDepth)->CopyToHost(
            depth.data(), depth.size() * sizeof(float)));
    EXPECT_NEAR(depth[left_px], 5.0f, 0.1f);

    front_mat->SetDoubleSided(true);
    auto frame_double = product.Capture(CaptureRenderSceneSnapshot(root.get()), view);
    ASSERT_NE(frame_double, nullptr);
    ASSERT_TRUE(frame_double->Get(RenderOutputType::LinearDepth)->CopyToHost(
            depth.data(), depth.size() * sizeof(float)));
    EXPECT_NEAR(depth[left_px], 3.0f, 0.1f);
}

TEST(LuisaRendererGpu, AlphaBlendCompositesRgbAndPreservesBackgroundAovs) {
    const char* run_gpu_test = std::getenv("GOBOT_RUN_LUISA_GPU_TEST");
    if (run_gpu_test == nullptr || std::string{run_gpu_test} != "1") {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA runner.";
    }
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);

    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) {
            Object::Delete(node);
        }
    };
    std::unique_ptr<Node3D, decltype(delete_node)> root(Object::New<Node3D>(), delete_node);
    root->SetName("World");

    auto* env = Object::New<Environment3D>();
    env->SetAmbientIntensity(0.0);
    env->SetExposure(1.0);
    root->AddChild(env);

    auto make_quad = [](RealType y) {
        auto mesh = MakeRef<ArrayMesh>();
        MeshSurfaceData surface;
        surface.vertices = {{-2.0, y, -2.0}, {2.0, y, -2.0}, {2.0, y, 2.0}, {-2.0, y, 2.0}};
        surface.indices = {0, 1, 2, 0, 2, 3};
        surface.normals = {{0, -1, 0}, {0, -1, 0}, {0, -1, 0}, {0, -1, 0}};
        surface.uv0 = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        mesh->SetSurfaces({surface});
        return mesh;
    };

    auto front_mat = MakeRef<PBRMaterial3D>();
    front_mat->SetAlbedo(Color{1.0f, 0.0f, 0.0f, 0.5f});
    front_mat->SetEmissive(Color{1.0f, 0.0f, 0.0f, 1.0f});
    front_mat->SetAlphaMode(AlphaMode::Blend);
    front_mat->SetDoubleSided(true);

    auto* front_node = Object::New<MeshInstance3D>();
    front_node->SetName("FrontBlend");
    front_node->SetMesh(make_quad(0.0));
    front_node->SetMaterial(front_mat);
    root->AddChild(front_node);

    auto back_mat = MakeRef<PBRMaterial3D>();
    back_mat->SetAlbedo(Color{0.0f, 0.0f, 1.0f, 1.0f});
    back_mat->SetEmissive(Color{0.0f, 0.0f, 1.0f, 1.0f});
    back_mat->SetDoubleSided(true);

    auto* back_node = Object::New<MeshInstance3D>();
    back_node->SetName("BackOpaque");
    back_node->SetMesh(make_quad(2.0));
    back_node->SetMaterial(back_mat);
    root->AddChild(back_node);

    constexpr int width = 33;
    constexpr int height = 33;
    Camera3D camera;
    camera.SetPerspective(55.0, 0.05, 20.0);
    camera.SetAspect(1.0);
    camera.SetViewMatrix({0.0, -3.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    const RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);

    RenderProductDesc desc;
    desc.width = width;
    desc.height = height;
    desc.device = RenderDevice::Cuda;
    desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::InstanceId};
    RenderProduct product(desc);

    // Capture background-only instance id for exact comparison
    front_node->SetVisible(false);
    auto bg_frame = product.Capture(CaptureRenderSceneSnapshot(root.get()), view);
    ASSERT_NE(bg_frame, nullptr);
    std::vector<std::uint32_t> bg_instance_ids(static_cast<std::size_t>(width) * height);
    ASSERT_TRUE(bg_frame->Get(RenderOutputType::InstanceId)->CopyToHost(
            bg_instance_ids.data(), bg_instance_ids.size() * sizeof(std::uint32_t)));

    front_node->SetVisible(true);
    auto frame = product.Capture(CaptureRenderSceneSnapshot(root.get()), view);
    ASSERT_NE(frame, nullptr);
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3u);
    std::vector<float> depth(static_cast<std::size_t>(width) * height);
    std::vector<std::uint32_t> instance_ids(static_cast<std::size_t>(width) * height);
    ASSERT_TRUE(frame->Get(RenderOutputType::Rgb)->CopyToHost(rgb.data(), rgb.size()));
    ASSERT_TRUE(frame->Get(RenderOutputType::LinearDepth)->CopyToHost(depth.data(), depth.size() * sizeof(float)));
    ASSERT_TRUE(frame->Get(RenderOutputType::InstanceId)->CopyToHost(
            instance_ids.data(), instance_ids.size() * sizeof(std::uint32_t)));

    const std::size_t center = static_cast<std::size_t>(height / 2) * width + (width / 2);
    // RGB blends red foreground (alpha=0.5) over blue background.
    EXPECT_GT(rgb[center * 3u + 0u], 80u);
    EXPECT_GT(rgb[center * 3u + 2u], 80u);
    // AOVs (depth and instance_id) belong to the opaque geometry behind the Blend surface.
    EXPECT_NEAR(depth[center], 5.0f, 0.1f);
    EXPECT_EQ(instance_ids[center], bg_instance_ids[center]);
}

TEST(LuisaRendererGpu, ViewportDepthPrepassWritesAlphaMaskedDepthBuffer) {
    const char* run_gpu_test = std::getenv("GOBOT_RUN_LUISA_GPU_TEST");
    if (run_gpu_test == nullptr || std::string{run_gpu_test} != "1") {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA runner.";
    }
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);

    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();
    RenderServer* render_server = RenderServer::GetInstance();
    ASSERT_NE(render_server, nullptr);

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) {
            Object::Delete(node);
        }
    };
    std::unique_ptr<Node3D, decltype(delete_node)> root(Object::New<Node3D>(), delete_node);
    root->SetName("World");

    auto make_quad = [](RealType y) {
        auto mesh = MakeRef<ArrayMesh>();
        MeshSurfaceData surface;
        surface.vertices = {{-2.0, y, -2.0}, {2.0, y, -2.0}, {2.0, y, 2.0}, {-2.0, y, 2.0}};
        surface.indices = {0, 1, 2, 0, 2, 3};
        surface.normals = {{0, -1, 0}, {0, -1, 0}, {0, -1, 0}, {0, -1, 0}};
        surface.uv0 = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        mesh->SetSurfaces({surface});
        return mesh;
    };

    auto mask_img = MakeRef<Image>(4, 4, false, ImageFormat::RGBA8);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            mask_img->SetPixel(x, y, Color{1.0f, 1.0f, 1.0f, x < 2 ? 1.0f : 0.0f});
        }
    }
    auto mask_tex = MakeRef<Texture2D>(mask_img);
    mask_tex->SetMinFilter(TextureFilter::Nearest);
    mask_tex->SetMagFilter(TextureFilter::Nearest);

    auto front_mat = MakeRef<PBRMaterial3D>();
    front_mat->SetAlbedo(Color{1.0f, 1.0f, 1.0f, 1.0f});
    front_mat->SetAlbedoTexture(mask_tex);
    front_mat->SetAlphaMode(AlphaMode::Mask);
    front_mat->SetAlphaCutoff(0.5);
    front_mat->SetDoubleSided(true);

    auto* front_node = Object::New<MeshInstance3D>();
    front_node->SetName("FrontMask");
    front_node->SetMesh(make_quad(0.0));
    front_node->SetMaterial(front_mat);
    root->AddChild(front_node);

    auto back_mat = MakeRef<PBRMaterial3D>();
    back_mat->SetAlbedo(Color{0.2f, 0.8f, 0.2f, 1.0f});
    back_mat->SetDoubleSided(true);

    auto* back_node = Object::New<MeshInstance3D>();
    back_node->SetName("BackOpaque");
    back_node->SetMesh(make_quad(2.0));
    back_node->SetMaterial(back_mat);
    root->AddChild(back_node);

    constexpr int width = 64;
    constexpr int height = 64;
    Camera3D camera;
    camera.SetPerspective(55.0, 0.5, 20.0);
    camera.SetAspect(1.0);
    camera.SetViewMatrix({0.0, -3.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});

    SceneRendererSettings settings;
    settings.mode = SceneRendererMode::RealtimeRayTracing;
    settings.denoise = false;
    render_server->SetSceneRendererSettings(settings);

    auto* texture_storage = opengl::TextureStorage::GetInstance();
    ASSERT_NE(texture_storage, nullptr);
    const RID rt_rid = texture_storage->RenderTargetCreate();
    struct RenderTargetGuard {
        opengl::TextureStorage* storage;
        RID rid;
        ~RenderTargetGuard() {
            if (storage != nullptr && rid.IsValid()) {
                storage->RenderTargetFree(rid);
            }
        }
    } rt_guard{texture_storage, rt_rid};
    texture_storage->RenderTargetSetSize(rt_rid, width, height, 1);

    RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);
    view.mode = RenderViewMode::Viewport;
    const RenderSceneSnapshot scene = CaptureRenderSceneSnapshot(root.get());
    RSG::scene->RenderScene(rt_rid, scene, view);
    ASSERT_EQ(render_server->GetSceneRendererStats().active_mode, SceneRendererMode::RealtimeRayTracing);

    auto* rt = texture_storage->GetRenderTarget(rt_rid);
    ASSERT_NE(rt, nullptr);
    ASSERT_NE(rt->depth, 0u);
    std::vector<float> depth_buffer(static_cast<std::size_t>(width) * height, 1.0f);
    glGetTextureSubImage(rt->depth,
                         0,
                         0,
                         0,
                         0,
                         width,
                         height,
                         1,
                         GL_DEPTH_COMPONENT,
                         GL_FLOAT,
                         static_cast<GLsizei>(depth_buffer.size() * sizeof(float)),
                         depth_buffer.data());
    EXPECT_EQ(glGetError(), static_cast<GLenum>(GL_NO_ERROR));

    const auto expected_gl_depth = [&](RealType linear_z) {
        const Vector4 clip = view.camera.projection * Vector4(0.0, 0.0, -linear_z, 1.0);
        return static_cast<float>((clip.z() / clip.w()) * 0.5 + 0.5);
    };
    const std::size_t left_px = static_cast<std::size_t>(height / 2) * width + (width / 4);
    const std::size_t right_px = static_cast<std::size_t>(height / 2) * width + (3 * width / 4);
    EXPECT_NEAR(depth_buffer[left_px], expected_gl_depth(3.0), 1e-2f);
    EXPECT_NEAR(depth_buffer[right_px], expected_gl_depth(5.0), 1e-2f);
    EXPECT_LT(depth_buffer[left_px], depth_buffer[right_px]);
}

TEST(LuisaRendererGpu, ExtremePhotometricAndExposureSaturateWithoutNanAndPreserveDouble) {
    const char* run_gpu_test = std::getenv("GOBOT_RUN_LUISA_GPU_TEST");
    if (run_gpu_test == nullptr || std::string{run_gpu_test} != "1") {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA runner.";
    }
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);

    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();
    RenderServer* render_server = RenderServer::GetInstance();
    ASSERT_NE(render_server, nullptr);

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) {
            Object::Delete(node);
        }
    };
    std::unique_ptr<Node3D, decltype(delete_node)> root(Object::New<Node3D>(), delete_node);
    root->SetName("World");

    auto* env = Object::New<Environment3D>();
    env->SetSkyColor({0.4f, 0.5f, 0.6f, 1.0f});
    env->SetGroundColor({0.1f, 0.1f, 0.1f, 1.0f});
    env->SetAmbientIntensity(0.2);
    env->SetExposure(1.0);
    env->SetEnvironmentIntensity(1.0);
    root->AddChild(env);

    auto* light = Object::New<DirectionalLight3D>();
    light->SetName("Sun");
    light->SetColor({1.0f, 1.0f, 1.0f, 1.0f});
    light->SetIntensity(1.5);
    light->SetShadowEnabled(false);
    light->SetQuaternion(Quaternion(AngleAxis(Math_PI * 0.5, Vector3::UnitX())));
    root->AddChild(light);

    auto quad_mesh = MakeRef<ArrayMesh>();
    MeshSurfaceData surface;
    surface.vertices = {{-2.0, 0.0, -2.0}, {2.0, 0.0, -2.0}, {2.0, 0.0, 2.0}, {-2.0, 0.0, 2.0}};
    surface.indices = {0, 1, 2, 0, 2, 3};
    surface.normals = {{0.0, -1.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, -1.0, 0.0}};
    surface.tangents = {{1.0, 0.0, 0.0, 1.0}, {1.0, 0.0, 0.0, 1.0},
                        {1.0, 0.0, 0.0, 1.0}, {1.0, 0.0, 0.0, 1.0}};
    surface.uv0 = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
    quad_mesh->SetSurfaces({surface});

    auto normal_img = MakeRef<Image>(2, 2, false, ImageFormat::RGBA8);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            normal_img->SetPixel(x, y, Color{0.5f, 0.5f, 1.0f, 1.0f});
        }
    }
    auto material = MakeRef<PBRMaterial3D>();
    material->SetAlbedo({0.8f, 0.8f, 0.8f, 1.0f});
    material->SetRoughness(0.6);
    material->SetNormalTexture(MakeRef<Texture2D>(normal_img));
    material->SetDoubleSided(true);

    auto* quad_node = Object::New<MeshInstance3D>();
    quad_node->SetName("Quad");
    quad_node->SetMesh(quad_mesh);
    quad_node->SetMaterial(material);
    root->AddChild(quad_node);

    constexpr int width = 33;
    constexpr int height = 33;
    Camera3D camera;
    camera.SetPerspective(55.0, 0.1, 20.0);
    camera.SetAspect(1.0);
    camera.SetViewMatrix({0.0, -3.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    const RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);

    RenderProductDesc desc;
    desc.width = width;
    desc.height = height;
    desc.device = RenderDevice::Cuda;
    desc.mode = RenderProductMode::Minimal;
    desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::WorldNormal};
    RenderProduct product(desc);

    const std::size_t center = static_cast<std::size_t>(height / 2) * width + (width / 2);
    auto capture_product = [&](std::array<std::uint8_t, 3>* out_center_rgb,
                               bool expect_unperturbed_normal = true) {
        const auto frame = product.Capture(CaptureRenderSceneSnapshot(root.get()), view);
        ASSERT_NE(frame, nullptr);
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3u);
        std::vector<float> depth(static_cast<std::size_t>(width) * height);
        std::vector<float> normal(static_cast<std::size_t>(width) * height * 3u);
        ASSERT_TRUE(frame->Get(RenderOutputType::Rgb)->CopyToHost(rgb.data(), rgb.size()));
        ASSERT_TRUE(frame->Get(RenderOutputType::LinearDepth)
                            ->CopyToHost(depth.data(), depth.size() * sizeof(float)));
        ASSERT_TRUE(frame->Get(RenderOutputType::WorldNormal)
                            ->CopyToHost(normal.data(), normal.size() * sizeof(float)));
        EXPECT_TRUE(std::isfinite(depth[center]));
        EXPECT_NEAR(depth[center], 3.0f, 1.0e-2f);
        const float nx = normal[center * 3u + 0u];
        const float ny = normal[center * 3u + 1u];
        const float nz = normal[center * 3u + 2u];
        EXPECT_TRUE(std::isfinite(nx));
        EXPECT_TRUE(std::isfinite(ny));
        EXPECT_TRUE(std::isfinite(nz));
        EXPECT_NEAR(std::sqrt(nx * nx + ny * ny + nz * nz), 1.0f, 1.0e-2f);
        EXPECT_LT(ny, 0.0f);
        if (expect_unperturbed_normal) {
            EXPECT_NEAR(ny, -1.0f, 1.0e-2f);
        }
        *out_center_rgb = {rgb[center * 3u + 0u], rgb[center * 3u + 1u], rgb[center * 3u + 2u]};
    };

    constexpr RealType extreme = 1.0e60;

    // 1. Product kernel normal baseline: mid-tone lit surface.
    std::array<std::uint8_t, 3> baseline_rgb{};
    capture_product(&baseline_rgb);
    EXPECT_GT(baseline_rgb[0], 40u);
    EXPECT_LT(baseline_rgb[0], 245u);
    EXPECT_GT(baseline_rgb[1], 40u);
    EXPECT_LT(baseline_rgb[1], 245u);
    EXPECT_GT(baseline_rgb[2], 40u);
    EXPECT_LT(baseline_rgb[2], 245u);

    // 2. Product kernel: extreme intensity + normal exposure -> saturated bright white.
    light->SetIntensity(extreme);
    std::array<std::uint8_t, 3> extreme_light_rgb{};
    capture_product(&extreme_light_rgb);
    EXPECT_EQ(light->GetIntensity(), extreme);
    EXPECT_GE(extreme_light_rgb[0], 252u);
    EXPECT_GE(extreme_light_rgb[1], 252u);
    EXPECT_GE(extreme_light_rgb[2], 252u);

    // 3. Product kernel: normal intensity + extreme exposure -> saturated bright white.
    light->SetIntensity(1.5);
    env->SetExposure(extreme);
    std::array<std::uint8_t, 3> extreme_exposure_rgb{};
    capture_product(&extreme_exposure_rgb);
    EXPECT_EQ(env->GetExposure(), extreme);
    EXPECT_GE(extreme_exposure_rgb[0], 252u);
    EXPECT_GE(extreme_exposure_rgb[1], 252u);
    EXPECT_GE(extreme_exposure_rgb[2], 252u);

    // 4. Product kernel: combined extreme intensity + exposure + ambient + env + normal_scale.
    light->SetIntensity(extreme);
    env->SetExposure(extreme);
    env->SetAmbientIntensity(extreme);
    env->SetEnvironmentIntensity(extreme);
    material->SetNormalScale(extreme);
    std::array<std::uint8_t, 3> combined_white_rgb{};
    capture_product(&combined_white_rgb, false);
    EXPECT_EQ(light->GetIntensity(), extreme);
    EXPECT_EQ(env->GetExposure(), extreme);
    EXPECT_EQ(env->GetAmbientIntensity(), extreme);
    EXPECT_EQ(env->GetEnvironmentIntensity(), extreme);
    EXPECT_EQ(material->GetNormalScale(), extreme);
    EXPECT_GE(combined_white_rgb[0], 252u);
    EXPECT_GE(combined_white_rgb[1], 252u);
    EXPECT_GE(combined_white_rgb[2], 252u);

    // 5. Product kernel: pure red extreme light + extreme exposure + zero ambient.
    light->SetColor({1.0f, 0.0f, 0.0f, 1.0f});
    env->SetAmbientIntensity(0.0);
    std::array<std::uint8_t, 3> combined_red_rgb{};
    capture_product(&combined_red_rgb, false);
    EXPECT_GE(combined_red_rgb[0], 252u);
    EXPECT_LE(combined_red_rgb[1], 2u);
    EXPECT_LE(combined_red_rgb[2], 2u);

    // 6. Product kernel: close PointLight3D with extreme intensity & range.
    light->SetEnabled(false);
    auto* point_light = Object::New<PointLight3D>();
    point_light->SetName("ClosePoint");
    point_light->SetPosition({0.0, -0.05, 0.0});
    point_light->SetColor({0.0f, 1.0f, 0.0f, 1.0f});
    point_light->SetIntensity(extreme);
    point_light->SetRange(extreme);
    root->AddChild(point_light);
    material->SetNormalScale(1.0);
    std::array<std::uint8_t, 3> point_green_rgb{};
    capture_product(&point_green_rgb, true);
    EXPECT_EQ(point_light->GetIntensity(), extreme);
    EXPECT_EQ(point_light->GetRange(), extreme);
    EXPECT_LE(point_green_rgb[0], 2u);
    EXPECT_GE(point_green_rgb[1], 252u);
    EXPECT_LE(point_green_rgb[2], 2u);
    point_light->SetEnabled(false);
    light->SetEnabled(true);

    // 6. Product kernel: back-lit surface (n_dot_l == 0) with extreme light + moderate ambient.
    light->SetColor({1.0f, 1.0f, 1.0f, 1.0f});
    light->SetQuaternion(Quaternion(AngleAxis(-Math_PI * 0.5, Vector3::UnitX())));
    env->SetAmbientIntensity(0.35);
    env->SetExposure(1.0);
    env->SetEnvironmentIntensity(1.0);
    material->SetNormalScale(1.0);
    std::array<std::uint8_t, 3> backlit_rgb{};
    capture_product(&backlit_rgb);
    EXPECT_GT(backlit_rgb[0], 25u);
    EXPECT_LT(backlit_rgb[0], 220u);
    EXPECT_GT(backlit_rgb[1], 25u);
    EXPECT_LT(backlit_rgb[1], 220u);
    EXPECT_GT(backlit_rgb[2], 25u);
    EXPECT_LT(backlit_rgb[2], 220u);

    // 8. Viewport path-tracer (trace_kernel + tone_kernel): verify normal baseline
    //    produces mid-tone pixels and combined extreme intensity + exposure saturates
    //    cleanly across multi-frame accumulation both without and with denoising.
    const RID viewport = render_server->ViewportCreate();
    render_server->ViewportSetSize(viewport, width, height);
    light->SetQuaternion(Quaternion(AngleAxis(Math_PI * 0.5, Vector3::UnitX())));
    light->SetColor({1.0f, 1.0f, 1.0f, 1.0f});
    light->SetIntensity(1.5);
    env->SetSkyColor({0.0f, 0.0f, 0.0f, 1.0f});
    env->SetGroundColor({0.0f, 0.0f, 0.0f, 1.0f});
    env->SetAmbientIntensity(0.0);
    env->SetExposure(1.0);
    env->SetEnvironmentIntensity(0.0);
    {
        SceneRendererSettings baseline_settings;
        baseline_settings.mode = SceneRendererMode::ProgressivePathTracing;
        baseline_settings.samples_per_frame = 1;
        baseline_settings.max_accumulated_samples = 8;
        baseline_settings.max_bounces = 2;
        baseline_settings.denoise = false;
        baseline_settings.adaptive_quality = false;
        render_server->SetSceneRendererSettings(baseline_settings);
        render_server->RenderSceneToViewport(viewport, root.get(), &camera);
        ASSERT_EQ(render_server->GetSceneRendererStats().active_mode,
                  SceneRendererMode::ProgressivePathTracing);
        const std::vector<std::uint8_t> pt_base =
                render_server->ReadViewportRgbPixels(viewport, true);
        ASSERT_EQ(pt_base.size(), static_cast<std::size_t>(width) * height * 3u);
        EXPECT_GT(pt_base[center * 3u + 0u], 40u);
        EXPECT_LT(pt_base[center * 3u + 0u], 245u);
    }

    light->SetColor({1.0f, 0.0f, 0.0f, 1.0f});
    light->SetIntensity(extreme);
    env->SetExposure(extreme);

    for (const bool denoise : {false, true}) {
        SceneRendererSettings settings;
        settings.mode = SceneRendererMode::ProgressivePathTracing;
        settings.samples_per_frame = 1;
        settings.max_accumulated_samples = 8;
        settings.max_bounces = 2;
        settings.denoise = denoise;
        settings.adaptive_quality = false;
        render_server->SetSceneRendererSettings(settings);

        for (std::uint64_t sample = 1; sample <= 3; ++sample) {
            render_server->RenderSceneToViewport(viewport, root.get(), &camera);
            const SceneRendererStats stats = render_server->GetSceneRendererStats();
            ASSERT_EQ(stats.active_mode, SceneRendererMode::ProgressivePathTracing) << stats.status;
        }
        const std::vector<std::uint8_t> pt_rgb =
                render_server->ReadViewportRgbPixels(viewport, true);
        ASSERT_EQ(pt_rgb.size(), static_cast<std::size_t>(width) * height * 3u);
        EXPECT_GE(pt_rgb[center * 3u + 0u], 252u) << "denoise=" << denoise;
        EXPECT_LE(pt_rgb[center * 3u + 1u], 2u) << "denoise=" << denoise;
        EXPECT_LE(pt_rgb[center * 3u + 2u], 2u) << "denoise=" << denoise;
    }

    render_server->Free(viewport);
}

TEST(LuisaRendererGpu, HomogeneousUnprojectionAndNearPointLightMatchOpenGL) {
    const char* run_gpu_test = std::getenv("GOBOT_RUN_LUISA_GPU_TEST");
    if (run_gpu_test == nullptr || std::string{run_gpu_test} != "1") {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA runner.";
    }
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);

    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();
    RenderServer* render_server = RenderServer::GetInstance();
    ASSERT_NE(render_server, nullptr);

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) {
            Object::Delete(node);
        }
    };
    std::unique_ptr<Node3D, decltype(delete_node)> root(Object::New<Node3D>(), delete_node);
    root->SetName("World");

    auto* env = Object::New<Environment3D>();
    env->SetSkyColor({0.0f, 0.0f, 0.0f, 1.0f});
    env->SetGroundColor({0.0f, 0.0f, 0.0f, 1.0f});
    env->SetAmbientIntensity(0.0);
    env->SetExposure(1.0);
    env->SetEnvironmentIntensity(0.0);
    root->AddChild(env);

    auto* light = Object::New<DirectionalLight3D>();
    light->SetName("Sun");
    light->SetColor({1.0f, 1.0f, 1.0f, 1.0f});
    light->SetIntensity(1.5);
    light->SetShadowEnabled(false);
    light->SetQuaternion(Quaternion(AngleAxis(Math_PI * 0.5, Vector3::UnitX())));
    root->AddChild(light);

    auto quad_mesh = MakeRef<ArrayMesh>();
    MeshSurfaceData surface;
    surface.vertices = {{-2.0, 0.0, -2.0}, {2.0, 0.0, -2.0}, {2.0, 0.0, 2.0}, {-2.0, 0.0, 2.0}};
    surface.indices = {0, 1, 2, 0, 2, 3};
    surface.normals = {{0.0, -1.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, -1.0, 0.0}};
    surface.uv0 = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
    quad_mesh->SetSurfaces({surface});

    auto material = MakeRef<PBRMaterial3D>();
    material->SetAlbedo({0.8f, 0.8f, 0.8f, 1.0f});
    material->SetRoughness(0.6);
    material->SetNormalScale(0.0);
    material->SetDoubleSided(true);

    auto* quad_node = Object::New<MeshInstance3D>();
    quad_node->SetName("Quad");
    quad_node->SetMesh(quad_mesh);
    quad_node->SetMaterial(material);
    quad_node->SetPosition({10.0, 0.0, 0.0});
    root->AddChild(quad_node);

    constexpr int width = 33;
    constexpr int height = 33;
    const int total_pixels = width * height;
    const std::size_t center = static_cast<std::size_t>(height / 2) * width + (width / 2);

    RenderProductDesc cuda_desc;
    cuda_desc.width = width;
    cuda_desc.height = height;
    cuda_desc.device = RenderDevice::Cuda;
    cuda_desc.mode = RenderProductMode::Minimal;
    cuda_desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth};
    RenderProduct cuda_product(cuda_desc);

    RenderProductDesc gl_desc = cuda_desc;
    gl_desc.device = RenderDevice::Cpu;
    RenderProduct gl_product(gl_desc);

    auto capture_stats = [&](RenderProduct& prod,
                             bool is_cuda,
                             const RenderViewSnapshot& view,
                             float* out_center_depth,
                             int* out_hit_count,
                             std::array<std::uint8_t, 3>* out_center_rgb) {
        const auto frame = prod.Capture(CaptureRenderSceneSnapshot(root.get()), view);
        ASSERT_NE(frame, nullptr);
        std::vector<float> depth(static_cast<std::size_t>(total_pixels));
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(total_pixels) * 3u);
        if (is_cuda) {
            ASSERT_TRUE(frame->Get(RenderOutputType::LinearDepth)
                                ->CopyToHost(depth.data(), depth.size() * sizeof(float)));
            ASSERT_TRUE(frame->Get(RenderOutputType::Rgb)->CopyToHost(rgb.data(), rgb.size()));
        } else {
            std::memcpy(depth.data(),
                        frame->Get(RenderOutputType::LinearDepth)->GetData(),
                        depth.size() * sizeof(float));
            std::memcpy(rgb.data(),
                        frame->Get(RenderOutputType::Rgb)->GetData(),
                        rgb.size());
        }
        *out_center_depth = depth[center];
        *out_hit_count = static_cast<int>(std::count_if(
                depth.begin(), depth.end(), [](float d) { return std::isfinite(d) && d > 0.0f && d < 10.0f; }));
        *out_center_rgb = {rgb[center * 3u + 0u], rgb[center * 3u + 1u], rgb[center * 3u + 2u]};
    };

    // 1. Non-origin camera with normal far=20 and ultra-far=2,000,000 (far_h.w = 5e-7 < 1e-6),
    //    plus scaled equivalent view_projection matrices.
    Camera3D camera;
    camera.SetAspect(1.0);
    camera.SetViewMatrix({10.0, -3.0, 0.0}, {10.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    for (const double far_plane : {20.0, 2000000.0}) {
        camera.SetPerspective(55.0, 2.0, far_plane);
        const RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);
        float gl_depth = 0.0f;
        float cuda_depth = 0.0f;
        int gl_hits = 0;
        int cuda_hits = 0;
        std::array<std::uint8_t, 3> gl_rgb{};
        std::array<std::uint8_t, 3> cuda_rgb{};
        capture_stats(gl_product, false, view, &gl_depth, &gl_hits, &gl_rgb);
        capture_stats(cuda_product, true, view, &cuda_depth, &cuda_hits, &cuda_rgb);
        EXPECT_EQ(gl_hits, total_pixels) << "far=" << far_plane;
        EXPECT_EQ(cuda_hits, total_pixels) << "far=" << far_plane;
        EXPECT_NEAR(gl_depth, 3.0f, 1.0e-2f) << "far=" << far_plane;
        EXPECT_NEAR(cuda_depth, 3.0f, 1.0e-2f) << "far=" << far_plane;
        EXPECT_GT(cuda_rgb[0], 40u) << "far=" << far_plane;
        EXPECT_LE(std::abs(static_cast<int>(gl_rgb[0]) - static_cast<int>(cuda_rgb[0])), 4)
                << "far=" << far_plane;

        const std::vector<double> vp_scales = {1.0e7, -1.0e7, 1.0e100, 1.0e-100, -1.0e100};
        for (const double vp_scale : vp_scales) {
            RenderViewSnapshot scaled_view = view;
            scaled_view.camera.view_projection *= static_cast<RealType>(vp_scale);
            float scaled_depth = 0.0f;
            int scaled_hits = 0;
            std::array<std::uint8_t, 3> scaled_rgb{};
            capture_stats(cuda_product, true, scaled_view, &scaled_depth, &scaled_hits, &scaled_rgb);
            EXPECT_EQ(scaled_hits, total_pixels) << "far=" << far_plane << " vp_scale=" << vp_scale;
            EXPECT_NEAR(scaled_depth, 3.0f, 1.0e-2f)
                    << "far=" << far_plane << " vp_scale=" << vp_scale;
            EXPECT_GT(scaled_rgb[0], 40u) << "far=" << far_plane << " vp_scale=" << vp_scale;
        }
    }

    // 2. Verify trace_kernel (ProgressivePathTracing) with the same non-origin camera and far=2,000,000.
    const RID viewport = render_server->ViewportCreate();
    render_server->ViewportSetSize(viewport, width, height);
    camera.SetPerspective(55.0, 2.0, 2000000.0);
    SceneRendererSettings pt_settings;
    pt_settings.mode = SceneRendererMode::ProgressivePathTracing;
    pt_settings.samples_per_frame = 1;
    pt_settings.max_accumulated_samples = 4;
    pt_settings.max_bounces = 2;
    pt_settings.denoise = false;
    pt_settings.adaptive_quality = false;
    render_server->SetSceneRendererSettings(pt_settings);
    render_server->RenderSceneToViewport(viewport, root.get(), &camera);
    ASSERT_EQ(render_server->GetSceneRendererStats().active_mode,
              SceneRendererMode::ProgressivePathTracing);
    const std::vector<std::uint8_t> pt_rgb =
            render_server->ReadViewportRgbPixels(viewport, true);
    ASSERT_EQ(pt_rgb.size(), static_cast<std::size_t>(total_pixels) * 3u);
    EXPECT_GT(pt_rgb[center * 3u + 0u], 40u);
    EXPECT_GT(pt_rgb[center * 3u + 1u], 40u);
    EXPECT_GT(pt_rgb[center * 3u + 2u], 40u);
    render_server->Free(viewport);

    // 3. Cross-backend near point-light parity across the 1e-4 distance threshold.
    quad_node->SetPosition({0.0, 0.0, 0.0});
    camera.SetPerspective(55.0, 0.1, 20.0);
    camera.SetViewMatrix({0.0, -3.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    const RenderViewSnapshot near_view = CaptureRenderViewSnapshot(camera);
    light->SetEnabled(false);
    auto* point_light = Object::New<PointLight3D>();
    point_light->SetName("NearGreenPoint");
    point_light->SetColor({0.0f, 1.0f, 0.0f, 1.0f});
    // Use unsaturated intensity (attenuation at <0.1m is 100x) so cross-backend
    // mid-tone luminance directly verifies directional parity across 1e-4m.
    point_light->SetIntensity(0.004);
    point_light->SetRange(5.0);
    root->AddChild(point_light);

    std::uint8_t prev_green = 255u;
    for (const double y_pos : {-0.00011, -0.00009, -0.00005, 0.00005, 0.0}) {
        point_light->SetPosition({0.0, static_cast<RealType>(y_pos), 0.0});
        float gl_depth = 0.0f;
        float cuda_depth = 0.0f;
        int gl_hits = 0;
        int cuda_hits = 0;
        std::array<std::uint8_t, 3> gl_rgb{};
        std::array<std::uint8_t, 3> cuda_rgb{};
        capture_stats(gl_product, false, near_view, &gl_depth, &gl_hits, &gl_rgb);
        capture_stats(cuda_product, true, near_view, &cuda_depth, &cuda_hits, &cuda_rgb);
        EXPECT_LE(std::abs(static_cast<int>(gl_rgb[1]) - static_cast<int>(cuda_rgb[1])), 2)
                << "y=" << y_pos << " gl=" << int(gl_rgb[1]) << " cuda=" << int(cuda_rgb[1]);
        if (y_pos < 0.0) {
            EXPECT_GT(gl_rgb[1], 35u) << "y=" << y_pos;
            EXPECT_LT(gl_rgb[1], 220u) << "y=" << y_pos;
            EXPECT_GT(cuda_rgb[1], 35u) << "y=" << y_pos;
            EXPECT_LT(cuda_rgb[1], 220u) << "y=" << y_pos;
            EXPECT_LE(gl_rgb[1], prev_green) << "y=" << y_pos;
            prev_green = gl_rgb[1];
        } else {
            EXPECT_EQ(gl_rgb[1], 0u) << "y=" << y_pos;
            EXPECT_EQ(cuda_rgb[1], 0u) << "y=" << y_pos;
        }
    }
}

TEST(LuisaRendererGpu, ScaledNonUniformAndLargeScaleNormalsAndTangentsMatchOpenGL) {
    const char* run_gpu_test = std::getenv("GOBOT_RUN_LUISA_GPU_TEST");
    if (run_gpu_test == nullptr || std::string{run_gpu_test} != "1") {
        GTEST_SKIP() << "Set GOBOT_RUN_LUISA_GPU_TEST=1 on a CUDA runner.";
    }
    ASSERT_EQ(setenv("GOBOT_LUISA_RENDERER_LIBRARY", GOBOT_TEST_LUISA_MODULE_PATH, 1), 0);

    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) {
            Object::Delete(node);
        }
    };
    std::unique_ptr<Node3D, decltype(delete_node)> root(Object::New<Node3D>(), delete_node);
    root->SetName("World");

    auto* env = Object::New<Environment3D>();
    env->SetSkyColor({0.4f, 0.5f, 0.6f, 1.0f});
    env->SetGroundColor({0.1f, 0.1f, 0.1f, 1.0f});
    env->SetAmbientIntensity(0.2);
    env->SetExposure(1.0);
    env->SetEnvironmentIntensity(1.0);
    root->AddChild(env);

    auto* light = Object::New<DirectionalLight3D>();
    light->SetName("Sun");
    light->SetColor({1.0f, 1.0f, 1.0f, 1.0f});
    light->SetIntensity(1.5);
    light->SetShadowEnabled(false);
    light->SetQuaternion(Quaternion(AngleAxis(Math_PI * 0.5, Vector3::UnitX())));
    root->AddChild(light);

    MeshSurfaceData base_surface;
    base_surface.vertices = {{-2.0, 0.0, -2.0}, {2.0, 0.0, -2.0}, {2.0, 0.0, 2.0}, {-2.0, 0.0, 2.0}};
    base_surface.indices = {0, 1, 2, 0, 2, 3};
    base_surface.normals = {{0.0, -1.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, -1.0, 0.0}};
    base_surface.tangents = {{1.0, 0.0, 0.0, 1.0}, {1.0, 0.0, 0.0, 1.0},
                             {1.0, 0.0, 0.0, 1.0}, {1.0, 0.0, 0.0, 1.0}};
    base_surface.uv0 = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};

    auto material = MakeRef<PBRMaterial3D>();
    material->SetAlbedo({0.8f, 0.8f, 0.8f, 1.0f});
    material->SetRoughness(0.6);
    material->SetDoubleSided(true);

    auto* quad_node = Object::New<MeshInstance3D>();
    quad_node->SetName("Quad");
    quad_node->SetMaterial(material);
    root->AddChild(quad_node);

    constexpr int width = 33;
    constexpr int height = 33;
    const int total_pixels = width * height;
    const std::size_t center = static_cast<std::size_t>(height / 2) * width + (width / 2);

    Camera3D camera;
    camera.SetPerspective(55.0, 0.1, 20.0);
    camera.SetAspect(1.0);
    camera.SetViewMatrix({0.0, -3.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    const RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);

    RenderProductDesc cuda_desc;
    cuda_desc.width = width;
    cuda_desc.height = height;
    cuda_desc.device = RenderDevice::Cuda;
    cuda_desc.mode = RenderProductMode::Minimal;
    cuda_desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::WorldNormal};
    RenderProduct cuda_product(cuda_desc);

    RenderProductDesc gl_desc = cuda_desc;
    gl_desc.device = RenderDevice::Cpu;
    RenderProduct gl_product(gl_desc);

    auto capture_center = [&](RenderProduct& prod,
                              bool is_cuda,
                              Eigen::Vector3f* out_normal,
                              std::array<std::uint8_t, 3>* out_rgb,
                              float* out_depth) {
        const auto frame = prod.Capture(CaptureRenderSceneSnapshot(root.get()), view);
        ASSERT_NE(frame, nullptr);
        std::vector<float> depth(static_cast<std::size_t>(total_pixels));
        std::vector<float> normal(static_cast<std::size_t>(total_pixels) * 3u);
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(total_pixels) * 3u);
        if (is_cuda) {
            ASSERT_TRUE(frame->Get(RenderOutputType::LinearDepth)
                                ->CopyToHost(depth.data(), depth.size() * sizeof(float)));
            ASSERT_TRUE(frame->Get(RenderOutputType::WorldNormal)
                                ->CopyToHost(normal.data(), normal.size() * sizeof(float)));
            ASSERT_TRUE(frame->Get(RenderOutputType::Rgb)->CopyToHost(rgb.data(), rgb.size()));
        } else {
            std::memcpy(depth.data(),
                        frame->Get(RenderOutputType::LinearDepth)->GetData(),
                        depth.size() * sizeof(float));
            std::memcpy(normal.data(),
                        frame->Get(RenderOutputType::WorldNormal)->GetData(),
                        normal.size() * sizeof(float));
            std::memcpy(rgb.data(),
                        frame->Get(RenderOutputType::Rgb)->GetData(),
                        rgb.size());
        }
        *out_depth = depth[center];
        *out_normal = Eigen::Vector3f{normal[center * 3u + 0u],
                                      normal[center * 3u + 1u],
                                      normal[center * 3u + 2u]};
        *out_rgb = {rgb[center * 3u + 0u], rgb[center * 3u + 1u], rgb[center * 3u + 2u]};
    };

    // 1. 30 deg X-rotated quad across normal, anisotropic (10000, 0.005, 0.005),
    //    and large uniform scales (1e5, 1e10): OpenGL & Luisa CUDA WorldNormal and RGB match.
    const Eigen::Vector3f expected_rot_normal{
            0.0f, -static_cast<float>(std::cos(Math_PI / 6.0)),
            -static_cast<float>(std::sin(Math_PI / 6.0))};
    std::array<std::uint8_t, 3> baseline_rgb{};
    bool has_baseline = false;
    for (const auto [sx, sy] : std::array<std::pair<double, double>, 5>{
                 {{1.0, 1.0}, {10000.0, 0.02}, {10000.0, 0.005}, {1.0e5, 1.0e5}, {1.0e10, 1.0e10}}}) {
        auto mesh = MakeRef<ArrayMesh>();
        MeshSurfaceData surf = base_surface;
        for (auto& v : surf.vertices) {
            v.x() /= static_cast<RealType>(sx);
            v.z() /= static_cast<RealType>(sy);
        }
        mesh->SetSurfaces({surf});
        quad_node->SetMesh(mesh);
        quad_node->SetQuaternion(Quaternion(AngleAxis(Math_PI / 6.0, Vector3::UnitX())));
        quad_node->SetScale({static_cast<RealType>(sx),
                             static_cast<RealType>(sy),
                             static_cast<RealType>(sy)});

        Eigen::Vector3f gl_normal{}, cuda_normal{};
        std::array<std::uint8_t, 3> gl_rgb{}, cuda_rgb{};
        float gl_depth = 0.0f, cuda_depth = 0.0f;
        capture_center(gl_product, false, &gl_normal, &gl_rgb, &gl_depth);
        capture_center(cuda_product, true, &cuda_normal, &cuda_rgb, &cuda_depth);

        EXPECT_NEAR(gl_depth, 3.0f, 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(cuda_depth, 3.0f, 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(gl_normal.x(), expected_rot_normal.x(), 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(gl_normal.y(), expected_rot_normal.y(), 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(gl_normal.z(), expected_rot_normal.z(), 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(cuda_normal.x(), expected_rot_normal.x(), 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(cuda_normal.y(), expected_rot_normal.y(), 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(cuda_normal.z(), expected_rot_normal.z(), 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        for (int c = 0; c < 3; ++c) {
            EXPECT_LE(std::abs(static_cast<int>(gl_rgb[c]) - static_cast<int>(cuda_rgb[c])), 2)
                    << "sx=" << sx << " sy=" << sy << " c=" << c;
        }
        if (!has_baseline) {
            baseline_rgb = gl_rgb;
            has_baseline = true;
        } else {
            for (int c = 0; c < 3; ++c) {
                EXPECT_LE(std::abs(static_cast<int>(gl_rgb[c]) - static_cast<int>(baseline_rgb[c])), 2)
                        << "sx=" << sx << " sy=" << sy << " c=" << c;
                EXPECT_LE(std::abs(static_cast<int>(cuda_rgb[c]) - static_cast<int>(baseline_rgb[c])), 2)
                        << "sx=" << sx << " sy=" << sy << " c=" << c;
            }
        }
    }

    // 2. Smooth custom vertex normals distinct from geometric face normal must be
    //    preserved across large uniform scales (1e5, 1e10) on BOTH OpenGL and Luisa CUDA.
    quad_node->SetQuaternion(Quaternion::Identity());
    const Vector3 custom_vertex_normal{0.25, -std::sqrt(1.0 - 0.25 * 0.25), 0.0};
    for (const double s : {1.0, 1.0e5, 1.0e10}) {
        auto mesh = MakeRef<ArrayMesh>();
        MeshSurfaceData surf = base_surface;
        for (auto& v : surf.vertices) {
            v.x() /= static_cast<RealType>(s);
            v.z() /= static_cast<RealType>(s);
        }
        surf.normals = {custom_vertex_normal, custom_vertex_normal,
                        custom_vertex_normal, custom_vertex_normal};
        mesh->SetSurfaces({surf});
        quad_node->SetMesh(mesh);
        quad_node->SetScale({static_cast<RealType>(s),
                             static_cast<RealType>(s),
                             static_cast<RealType>(s)});

        Eigen::Vector3f gl_normal{}, cuda_normal{};
        std::array<std::uint8_t, 3> gl_rgb{}, cuda_rgb{};
        float gl_depth = 0.0f, cuda_depth = 0.0f;
        capture_center(gl_product, false, &gl_normal, &gl_rgb, &gl_depth);
        capture_center(cuda_product, true, &cuda_normal, &cuda_rgb, &cuda_depth);
        EXPECT_NEAR(gl_normal.x(), 0.25f, 1.0e-2f) << "scale=" << s;
        EXPECT_NEAR(gl_normal.y(), static_cast<float>(custom_vertex_normal.y()), 1.0e-2f) << "scale=" << s;
        EXPECT_NEAR(cuda_normal.x(), 0.25f, 1.0e-2f) << "scale=" << s;
        EXPECT_NEAR(cuda_normal.y(), static_cast<float>(custom_vertex_normal.y()), 1.0e-2f) << "scale=" << s;
    }

    // 3. Normal-map tangent scaling parity at 1.0 and 1e-5, plus zero-tangent sentinel.
    auto tilted_normal_img = MakeRef<Image>(2, 2, false, ImageFormat::RGBA8);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            tilted_normal_img->SetPixel(x, y, Color{0.75f, 0.5f, 0.85f, 1.0f});
        }
    }
    material->SetNormalTexture(MakeRef<Texture2D>(tilted_normal_img));
    material->SetNormalScale(1.0);
    for (const double s : {1.0, 1.0e-5}) {
        auto mesh = MakeRef<ArrayMesh>();
        MeshSurfaceData surf = base_surface;
        for (auto& v : surf.vertices) {
            v.x() /= static_cast<RealType>(s);
            v.z() /= static_cast<RealType>(s);
        }
        mesh->SetSurfaces({surf});
        quad_node->SetMesh(mesh);
        quad_node->SetScale({static_cast<RealType>(s),
                             static_cast<RealType>(s),
                             static_cast<RealType>(s)});

        Eigen::Vector3f gl_normal{}, cuda_normal{};
        std::array<std::uint8_t, 3> gl_rgb{}, cuda_rgb{};
        float gl_depth = 0.0f, cuda_depth = 0.0f;
        capture_center(gl_product, false, &gl_normal, &gl_rgb, &gl_depth);
        capture_center(cuda_product, true, &cuda_normal, &cuda_rgb, &cuda_depth);
        EXPECT_GT(gl_normal.x(), 0.45f) << "scale=" << s;
        EXPECT_GT(cuda_normal.x(), 0.45f) << "scale=" << s;
        EXPECT_NEAR(gl_normal.x(), cuda_normal.x(), 2.0e-2f) << "scale=" << s;
        EXPECT_NEAR(gl_normal.y(), cuda_normal.y(), 2.0e-2f) << "scale=" << s;
        EXPECT_NEAR(gl_normal.z(), cuda_normal.z(), 2.0e-2f) << "scale=" << s;
    }

    {
        auto mesh = MakeRef<ArrayMesh>();
        MeshSurfaceData surf = base_surface;
        surf.tangents = {{0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
        mesh->SetSurfaces({surf});
        quad_node->SetMesh(mesh);
        quad_node->SetScale({1.0, 1.0, 1.0});
        Eigen::Vector3f gl_normal{}, cuda_normal{};
        std::array<std::uint8_t, 3> gl_rgb{}, cuda_rgb{};
        float gl_depth = 0.0f, cuda_depth = 0.0f;
        capture_center(gl_product, false, &gl_normal, &gl_rgb, &gl_depth);
        capture_center(cuda_product, true, &cuda_normal, &cuda_rgb, &cuda_depth);
        EXPECT_NEAR(gl_normal.x(), 0.0f, 1.0e-2f);
        EXPECT_NEAR(gl_normal.y(), -1.0f, 1.0e-2f);
        EXPECT_NEAR(cuda_normal.x(), 0.0f, 1.0e-2f);
        EXPECT_NEAR(cuda_normal.y(), -1.0f, 1.0e-2f);
    }
}

} // namespace gobot
