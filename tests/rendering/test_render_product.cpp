#include <gtest/gtest.h>

#include <gobot/rendering/gpu_numeric_guard.hpp>
#include <gobot/rendering/headless_render_context.hpp>
#include <gobot/rendering/render_product.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/drivers/opengl/material_storage_gl.hpp>
#include <gobot/drivers/opengl/texture_storage.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/environment_3d.hpp>
#include <gobot/scene/gaussian_splat_3d.hpp>
#include <gobot/scene/light_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/scene_command.hpp>
#include <gobot/scene/deformable_body_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/gaussian_splat.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/texture.hpp>
#include "glsl_shader_hpp/default_mesh_frag.hpp"
#include "glsl_shader_hpp/default_mesh_vert.hpp"

#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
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

TEST(RenderProduct, gpu_numeric_guard_categories_and_aces_overflow_safety) {
    using namespace rendering;

    const RealType nan_real = std::numeric_limits<RealType>::quiet_NaN();
    const RealType inf_real = std::numeric_limits<RealType>::infinity();
    constexpr RealType huge_real = 1.0e60;

    // 1. Photometric scalars: saturate positive overflow (never collapse to black),
    //    use explicit semantic fallbacks for NaN, preserve normal values.
    EXPECT_FLOAT_EQ(NarrowGpuPhotometricScalar(static_cast<RealType>(2.5), 0.0f, 0.0f), 2.5f);
    EXPECT_FLOAT_EQ(NarrowGpuPhotometricScalar(huge_real, 0.0f, 0.0f), kMaxGpuPhotometricScalar);
    EXPECT_FLOAT_EQ(NarrowGpuPhotometricScalar(inf_real, 0.0f, 0.0f), kMaxGpuPhotometricScalar);
    EXPECT_FLOAT_EQ(NarrowGpuPhotometricScalar(static_cast<RealType>(-5.0), 0.0f, 1.0f), 0.0f);
    EXPECT_FLOAT_EQ(NarrowGpuPhotometricScalar(nan_real, 0.0f, 0.0f), 0.0f);
    EXPECT_FLOAT_EQ(NarrowGpuPhotometricScalar(nan_real, 0.0f, 1.0f), 1.0f);

    // 2. Coordinates / distances / normal_scale: sign-preserving coordinate saturation
    //    so length^2 stays finite; normal_scale stays below dot() overflow.
    EXPECT_FLOAT_EQ(NarrowGpuCoordinate(huge_real), kMaxGpuCoordinate);
    EXPECT_FLOAT_EQ(NarrowGpuCoordinate(-huge_real), -kMaxGpuCoordinate);
    EXPECT_FLOAT_EQ(NarrowGpuCoordinate(nan_real), 0.0f);
    EXPECT_TRUE(std::isfinite(NarrowGpuPosition3({huge_real, -huge_real, huge_real}).squaredNorm()));
    EXPECT_FLOAT_EQ(NarrowGpuNormalScale(huge_real), kMaxGpuNormalScale);
    EXPECT_FLOAT_EQ(NarrowGpuNormalScale(nan_real), 1.0f);

    // 3. Directions / vertex normals / tangents: preserve zero tangent sentinel and
    //    normalize overflowing directions in double without Inf/NaN.
    const Eigen::Vector3f huge_dir = NarrowGpuDirection3({huge_real, 0.0, 0.0});
    EXPECT_NEAR(huge_dir.x(), 1.0f, 1.0e-6f);
    EXPECT_FLOAT_EQ(huge_dir.y(), 0.0f);
    EXPECT_FLOAT_EQ(huge_dir.z(), 0.0f);
    EXPECT_EQ(NarrowGpuVertexNormal(Vector3::Zero()), Eigen::Vector3f::Zero());
    EXPECT_EQ(NarrowGpuVertexTangent(Vector4::Zero()), Eigen::Vector4f::Zero());
    const Eigen::Vector3f rescaled_normal = NarrowGpuVertexNormal({0.0, -huge_real, 0.0});
    EXPECT_NEAR(rescaled_normal.y(), -1.0f, 1.0e-6f);

    // 4. Matrices: separate affine, projective, and direction matrix strategies.
    Matrix4 affine = Matrix4::Identity();
    affine(0, 0) = 0.0;
    affine(0, 1) = -1.0;
    affine(1, 0) = 1.0;
    affine(1, 1) = 0.0;
    volatile RealType runtime_huge = huge_real;
    affine(0, 3) = runtime_huge;
    affine(1, 3) = -runtime_huge;
    std::feclearexcept(FE_ALL_EXCEPT);
    const Eigen::Matrix4f safe_affine = NarrowGpuAffineMatrix4(affine);
    EXPECT_EQ(std::fetestexcept(FE_OVERFLOW), 0);
    EXPECT_TRUE(safe_affine.allFinite());
    EXPECT_FLOAT_EQ(safe_affine(0, 1), -1.0f);
    EXPECT_FLOAT_EQ(safe_affine(1, 0), 1.0f);
    EXPECT_FLOAT_EQ(safe_affine(0, 3), kMaxGpuCoordinate);
    EXPECT_FLOAT_EQ(safe_affine(1, 3), -kMaxGpuCoordinate);

    Matrix4 nan_matrix = Matrix4::Identity();
    nan_matrix(0, 0) = nan_real;
    EXPECT_TRUE(NarrowGpuAffineMatrix4(nan_matrix).isApprox(Eigen::Matrix4f::Identity()));
    EXPECT_TRUE(NarrowGpuProjectiveMatrix4(nan_matrix).isApprox(Eigen::Matrix4f::Identity()));

    Matrix4 projective = Matrix4::Identity();
    projective *= huge_real;
    projective(3, 3) = huge_real * static_cast<RealType>(0.5);
    const Eigen::Matrix4f safe_proj = NarrowGpuProjectiveMatrix4(projective);
    EXPECT_TRUE(safe_proj.allFinite());
    const Eigen::Vector4f clip = safe_proj * Eigen::Vector4f{2.0f, -3.0f, 4.0f, 1.0f};
    EXPECT_NEAR(clip.x() / clip.w(), 4.0f, 1.0e-5f);
    EXPECT_NEAR(clip.y() / clip.w(), -6.0f, 1.0e-5f);
    EXPECT_NEAR(clip.z() / clip.w(), 8.0f, 1.0e-5f);

    // Scale-invariant normal matrix: small, large, and non-uniform scales with
    // rotation must preserve transformed normal direction rather than collapsing
    // to Identity, while singular and non-finite matrices still fall back safely.
    for (const double scale_d : {0.01, 1.0, 1.0e5, 1.0e10}) {
        Matrix4 rotated_model = Matrix4::Identity();
        rotated_model.block<3, 3>(0, 0) =
                AngleAxis(Math_PI * 0.5, Vector3::UnitZ()).toRotationMatrix() *
                static_cast<RealType>(scale_d);
        const Eigen::Matrix3f normal_mat = ComputeSafeNormalMatrix3(rotated_model);
        EXPECT_TRUE(normal_mat.allFinite());
        EXPECT_FALSE(normal_mat.isIdentity()) << "scale=" << scale_d;
        const Eigen::Vector3f transformed = (normal_mat * Eigen::Vector3f{1.0f, 0.0f, 0.0f}).normalized();
        EXPECT_NEAR(transformed.x(), 0.0f, 1.0e-5f);
        EXPECT_NEAR(transformed.y(), 1.0f, 1.0e-5f);
        EXPECT_NEAR(transformed.z(), 0.0f, 1.0e-5f);
    }

    // Orthogonal/uniform-scale fast path (including reflections) and near-orthogonal
    // FullPivLU fallback must match exact inverse-transpose to float32 precision.
    {
        const Matrix3 rot = AngleAxis(0.63, Vector3{1.0, 2.0, -0.5}.normalized()).toRotationMatrix();
        const std::array<Vector3, 4> diag_cases = {
                Vector3{1.0, 1.0, 1.0},
                Vector3{-2.5, -2.5, -2.5},
                Vector3{3.0, 3.0, -3.0},
                Vector3{1.0, 1.0 + 1.0e-5, 1.0},
        };
        for (const Vector3& diag : diag_cases) {
            Matrix4 m = Matrix4::Identity();
            m.block<3, 3>(0, 0) = rot * diag.asDiagonal();
            const Eigen::Matrix3f actual = ComputeSafeNormalMatrix3(m);
            const Eigen::Matrix3f expected =
                    m.block<3, 3>(0, 0).cast<double>().inverse().transpose().cast<float>();
            EXPECT_TRUE(actual.allFinite());
            EXPECT_TRUE(actual.isApprox(expected, 1.0e-5f))
                    << "diag=(" << diag.transpose() << ")\nactual:\n"
                    << actual << "\nexpected:\n"
                    << expected;
        }
    }

    // Non-uniform scales including (10000, 0.005, 0.005) (normalized det = 2.5e-13)
    // and negative reflection scale must preserve exact normal directions and sign.
    const Matrix3 rot_x30 = AngleAxis(Math_PI / 6.0, Vector3::UnitX()).toRotationMatrix();
    const Eigen::Vector3f expected_rot_y_normal{
            0.0f, -static_cast<float>(std::cos(Math_PI / 6.0)),
            -static_cast<float>(std::sin(Math_PI / 6.0))};
    for (const auto [sx, sy] : std::array<std::pair<double, double>, 3>{
                 {{10000.0, 0.02}, {10000.0, 0.005}, {-10000.0, 0.005}}}) {
        Matrix4 non_uniform = Matrix4::Identity();
        non_uniform.block<3, 3>(0, 0) =
                rot_x30 * Vector3{static_cast<RealType>(sx),
                                  static_cast<RealType>(sy),
                                  static_cast<RealType>(sy)}
                                  .asDiagonal();
        std::feclearexcept(FE_ALL_EXCEPT);
        const Eigen::Matrix3f normal_mat = ComputeSafeNormalMatrix3(non_uniform);
        EXPECT_EQ(std::fetestexcept(FE_OVERFLOW), 0);
        EXPECT_TRUE(normal_mat.allFinite());
        EXPECT_FALSE(normal_mat.isIdentity()) << "sx=" << sx << " sy=" << sy;
        const Eigen::Vector3f y_normal =
                (normal_mat * Eigen::Vector3f{0.0f, -1.0f, 0.0f}).normalized();
        EXPECT_NEAR(y_normal.x(), expected_rot_y_normal.x(), 1.0e-4f);
        EXPECT_NEAR(y_normal.y(), expected_rot_y_normal.y(), 1.0e-4f);
        EXPECT_NEAR(y_normal.z(), expected_rot_y_normal.z(), 1.0e-4f);
        const Eigen::Vector3f x_normal =
                (normal_mat * Eigen::Vector3f{1.0f, 0.0f, 0.0f}).normalized();
        EXPECT_NEAR(x_normal.x(), sx < 0.0 ? -1.0f : 1.0f, 1.0e-4f);
        EXPECT_NEAR(x_normal.y(), 0.0f, 1.0e-4f);
        EXPECT_NEAR(x_normal.z(), 0.0f, 1.0e-4f);
    }

    // Singular and non-finite model linear blocks must fall back cleanly to Identity.
    EXPECT_TRUE(ComputeSafeNormalMatrix3(Matrix4::Zero()).isApprox(Eigen::Matrix3f::Identity()));
    EXPECT_TRUE(ComputeSafeNormalMatrix3(nan_matrix).isApprox(Eigen::Matrix3f::Identity()));
    {
        Matrix4 inf_matrix = Matrix4::Identity();
        inf_matrix(1, 1) = inf_real;
        EXPECT_TRUE(ComputeSafeNormalMatrix3(inf_matrix).isApprox(Eigen::Matrix3f::Identity()));

        Matrix4 zero_col = Matrix4::Identity();
        zero_col.block<3, 3>(0, 0) = rot_x30 * Vector3{1.0, 1.0, 0.0}.asDiagonal();
        EXPECT_TRUE(ComputeSafeNormalMatrix3(zero_col).isApprox(Eigen::Matrix3f::Identity()));

        Matrix4 zero_row = Matrix4::Identity();
        zero_row.block<3, 3>(0, 0) = Vector3{1.0, 1.0, 0.0}.asDiagonal() * rot_x30;
        EXPECT_TRUE(ComputeSafeNormalMatrix3(zero_row).isApprox(Eigen::Matrix3f::Identity()));

        Matrix4 coplanar = Matrix4::Identity();
        coplanar(0, 0) = 1.0; coplanar(0, 1) = 2.0; coplanar(0, 2) = 3.0;
        coplanar(1, 0) = 0.0; coplanar(1, 1) = 1.0; coplanar(1, 2) = 1.0;
        coplanar(2, 0) = 2.0; coplanar(2, 1) = 3.0; coplanar(2, 2) = 5.0;
        EXPECT_TRUE(ComputeSafeNormalMatrix3(coplanar).isApprox(Eigen::Matrix3f::Identity()));
    }

    {
        // Both-sides rotated anisotropic scale (10000, 0.005, 0.005): even after
        // column equilibration |det| ~ 2.5e-13 <= 1e-12, yet FullPivLU stays accurate.
        const Matrix3 rot_left = AngleAxis(0.35, Vector3::UnitZ()).toRotationMatrix();
        const Matrix3 rot_right = AngleAxis(0.7, Vector3::UnitY()).toRotationMatrix();
        Matrix4 sheared_aniso = Matrix4::Identity();
        sheared_aniso.block<3, 3>(0, 0) =
                rot_left * Vector3{10000.0, 0.005, 0.005}.asDiagonal() * rot_right;
        const Eigen::Matrix3f aniso_normal_mat = ComputeSafeNormalMatrix3(sheared_aniso);
        EXPECT_TRUE(aniso_normal_mat.allFinite());
        EXPECT_FALSE(aniso_normal_mat.isIdentity());
        const Eigen::Vector3d expected_aniso =
                (sheared_aniso.block<3, 3>(0, 0).cast<double>().inverse().transpose() *
                 Eigen::Vector3d{0.0, -1.0, 0.0})
                        .normalized();
        const Eigen::Vector3f actual_aniso =
                (aniso_normal_mat * Eigen::Vector3f{0.0f, -1.0f, 0.0f}).normalized();
        EXPECT_NEAR(actual_aniso.x(), static_cast<float>(expected_aniso.x()), 1.0e-4f);
        EXPECT_NEAR(actual_aniso.y(), static_cast<float>(expected_aniso.y()), 1.0e-4f);
        EXPECT_NEAR(actual_aniso.z(), static_cast<float>(expected_aniso.z()), 1.0e-4f);

        // Both-sides rotated singular rank-2 matrix (double rounding noise ~1e-16)
        // must still be rejected cleanly as Identity.
        Matrix4 rotated_singular = Matrix4::Identity();
        rotated_singular.block<3, 3>(0, 0) =
                rot_left * Vector3{1.0, 1.0, 0.0}.asDiagonal() * rot_right;
        EXPECT_TRUE(ComputeSafeNormalMatrix3(rotated_singular)
                            .isApprox(Eigen::Matrix3f::Identity()));

        const RealType tiny_real = static_cast<RealType>(1.0e-60);
        Matrix3 tiny_dir_mat = Matrix3::Zero();
        tiny_dir_mat(0, 1) = -tiny_real;
        tiny_dir_mat(1, 0) = tiny_real;
        tiny_dir_mat(2, 2) = tiny_real;
        const Eigen::Matrix3f safe_dir_mat = NarrowGpuDirectionMatrix3(tiny_dir_mat);
        EXPECT_TRUE(safe_dir_mat.allFinite());
        EXPECT_NEAR(safe_dir_mat(0, 1), -1.0f, 1.0e-6f);
        EXPECT_NEAR(safe_dir_mat(1, 0), 1.0f, 1.0e-6f);
        EXPECT_NEAR(safe_dir_mat(2, 2), 1.0f, 1.0e-6f);

        for (const double extreme_scale : {1.0e100, 1.0e200, 1.0e-100}) {
            Matrix4 scaled_model = Matrix4::Identity();
            scaled_model.block<3, 3>(0, 0) =
                    AngleAxis(Math_PI * 0.5, Vector3::UnitZ()).toRotationMatrix() *
                    static_cast<RealType>(extreme_scale);
            std::feclearexcept(FE_ALL_EXCEPT);
            const Eigen::Matrix3f normal_mat = ComputeSafeNormalMatrix3(scaled_model);
            EXPECT_EQ(std::fetestexcept(FE_OVERFLOW), 0) << "extreme_scale=" << extreme_scale;
            EXPECT_TRUE(normal_mat.allFinite());
            const Eigen::Vector3f transformed =
                    (normal_mat * Eigen::Vector3f{1.0f, 0.0f, 0.0f}).normalized();
            EXPECT_NEAR(transformed.x(), 0.0f, 1.0e-5f);
            EXPECT_NEAR(transformed.y(), 1.0f, 1.0e-5f);
            EXPECT_NEAR(transformed.z(), 0.0f, 1.0e-5f);
        }
    }

    // Scale-invariant inverse view-projection & homogeneous ray unprojection:
    // non-origin camera, ultra-far clip plane (|far_h.w| << 1e-6), infinite far plane
    // (far_h.w == 0), and arbitrarily scaled equivalent VP matrices.
    EXPECT_TRUE(ComputeSafeInverseViewProjection(Matrix4::Zero()).isApprox(Eigen::Matrix4f::Identity()));
    EXPECT_TRUE(ComputeSafeInverseViewProjection(nan_matrix).isApprox(Eigen::Matrix4f::Identity()));
    {
        Camera3D cam;
        cam.SetAspect(1.0);
        cam.SetViewMatrix({10.0, -3.0, 0.0}, {10.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
        for (const double far_plane : {20.0, 2000000.0}) {
            cam.SetPerspective(55.0, 2.0, far_plane);
            const RenderViewSnapshot cam_view = CaptureRenderViewSnapshot(cam);
            const Matrix4d vp_d = cam_view.camera.view_projection.template cast<double>();
            const Matrix4d inv_ref_d = vp_d.inverse();
            const Vector4d ref_near = inv_ref_d * Vector4d{0.5, -0.5, -1.0, 1.0};
            const Vector4d ref_far = inv_ref_d * Vector4d{0.5, -0.5, 1.0, 1.0};
            const Vector3d ref_offcenter =
                    (ref_far.head<3>() / ref_far.w() - ref_near.head<3>() / ref_near.w()).normalized();

            const std::vector<double> scale_factors = {1.0, 1.0e7, -1.0e7, 1.0e100, 1.0e-100, -1.0e100};
            for (const double factor : scale_factors) {
                const Matrix4 scaled_vp =
                        cam_view.camera.view_projection * static_cast<RealType>(factor);
                const Eigen::Matrix4f inv_vp = ComputeSafeInverseViewProjection(scaled_vp);
                EXPECT_TRUE(inv_vp.allFinite()) << "far=" << far_plane << " factor=" << factor;
                EXPECT_FALSE(inv_vp.isIdentity()) << "far=" << far_plane << " factor=" << factor;
                const Eigen::Vector3f center_dir =
                        UnprojectRayDirectionFloat32(inv_vp, Eigen::Vector2f{0.0f, 0.0f});
                EXPECT_NEAR(center_dir.x(), 0.0f, 1.0e-4f)
                        << "far=" << far_plane << " factor=" << factor;
                EXPECT_NEAR(center_dir.y(), 1.0f, 1.0e-4f)
                        << "far=" << far_plane << " factor=" << factor;
                EXPECT_NEAR(center_dir.z(), 0.0f, 1.0e-4f)
                        << "far=" << far_plane << " factor=" << factor;
                const Eigen::Vector3f offcenter_dir =
                        UnprojectRayDirectionFloat32(inv_vp, Eigen::Vector2f{0.5f, -0.5f});
                EXPECT_NEAR(offcenter_dir.x(), static_cast<float>(ref_offcenter.x()), 1.0e-3f)
                        << "far=" << far_plane << " factor=" << factor;
                EXPECT_NEAR(offcenter_dir.y(), static_cast<float>(ref_offcenter.y()), 1.0e-3f)
                        << "far=" << far_plane << " factor=" << factor;
                EXPECT_NEAR(offcenter_dir.z(), static_cast<float>(ref_offcenter.z()), 1.0e-3f)
                        << "far=" << far_plane << " factor=" << factor;
            }
        }

        // Infinite far plane (far_h.w == 0): projective formula must still yield (0, 1, 0).
        cam.SetPerspective(55.0, 2.0, 20.0);
        const RenderViewSnapshot base_view = CaptureRenderViewSnapshot(cam);
        Matrix4 inf_proj = base_view.camera.projection;
        inf_proj(2, 2) = static_cast<RealType>(-1.0);
        inf_proj(2, 3) = static_cast<RealType>(-4.0);
        const Matrix4 inf_vp = inf_proj * base_view.camera.view;
        const Eigen::Matrix4f inv_inf_vp = ComputeSafeInverseViewProjection(inf_vp);
        EXPECT_TRUE(inv_inf_vp.allFinite());
        EXPECT_FALSE(inv_inf_vp.isIdentity());
        const Eigen::Vector3f inf_center =
                UnprojectRayDirectionFloat32(inv_inf_vp, Eigen::Vector2f{0.0f, 0.0f});
        EXPECT_NEAR(inf_center.x(), 0.0f, 1.0e-4f);
        EXPECT_NEAR(inf_center.y(), 1.0f, 1.0e-4f);
        EXPECT_NEAR(inf_center.z(), 0.0f, 1.0e-4f);

        // Degenerate zero inverse matrix returns explicit fallback without NaN.
        const Eigen::Vector3f zero_fallback =
                UnprojectRayDirectionFloat32(Eigen::Matrix4f::Zero(), Eigen::Vector2f{0.0f, 0.0f});
        EXPECT_TRUE(zero_fallback.allFinite());
        EXPECT_FLOAT_EQ(zero_fallback.z(), -1.0f);
    }

    // 5. Exposure + ACES reference parity and overflow immunity (including 1e12 * 1e12 = 1e24).
    const float float_max = std::numeric_limits<float>::max();
    const float float_inf = std::numeric_limits<float>::infinity();
    const float float_nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FLOAT_EQ(AcesFilmChannelFloat32(SafeExposeForAcesFloat32(1.0e12f, 1.0e12f)), 1.0f);
    EXPECT_FLOAT_EQ(AcesFilmChannelFloat32(SafeExposeForAcesFloat32(1.8e19f, 1.0f)), 1.0f);
    EXPECT_FLOAT_EQ(AcesFilmChannelFloat32(SafeExposeForAcesFloat32(float_max, float_max)), 1.0f);
    EXPECT_FLOAT_EQ(AcesFilmChannelFloat32(SafeExposeForAcesFloat32(float_inf, 1.0f)), 1.0f);
    EXPECT_FLOAT_EQ(AcesFilmChannelFloat32(SafeExposeForAcesFloat32(float_inf, 0.0f)), 0.0f);
    EXPECT_FLOAT_EQ(AcesFilmChannelFloat32(SafeExposeForAcesFloat32(0.0f, float_inf)), 0.0f);
    EXPECT_FLOAT_EQ(AcesFilmChannelFloat32(SafeExposeForAcesFloat32(float_nan, 1.0f)), 0.0f);
    EXPECT_FLOAT_EQ(AcesFilmChannelFloat32(SafeExposeForAcesFloat32(1.0f, float_nan)), 0.0f);

    // Physical reciprocity: 1e12 * 1e-12 = 1.0 stays exact.
    const float reciprocal_x = SafeExposeForAcesFloat32(1.0e12f, 1.0e-12f);
    EXPECT_NEAR(reciprocal_x, 1.0f, 1.0e-5f);
    const float expected_at_1 = (1.0f * (2.51f * 1.0f + 0.03f)) /
                                (1.0f * (2.43f * 1.0f + 0.59f) + 0.14f);
    EXPECT_NEAR(AcesFilmChannelFloat32(reciprocal_x), expected_at_1, 1.0e-5f);

    // Normal unsaturated inputs remain bit-identical to original ACES formula.
    for (const float x : {0.0f, 0.1f, 0.5f, 1.0f, 2.0f, 5.0f, 7.0f}) {
        const float reference = std::clamp(
                (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
        EXPECT_FLOAT_EQ(AcesFilmChannelFloat32(SafeExposeForAcesFloat32(x, 1.0f)), reference);
    }
}

TEST(RenderProduct, opengl_extreme_photometric_and_exposure_saturate_without_nan_and_preserve_double) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }
    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) Object::Delete(node);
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
    // +90 deg around X maps local +Z (to-light) to -Y (facing the quad front).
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
    desc.device = RenderDevice::Cpu;
    desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::WorldNormal};
    RenderProduct product(desc);

    const std::size_t center = static_cast<std::size_t>(height / 2) * width + (width / 2);
    auto capture_and_verify_aovs = [&](std::array<std::uint8_t, 3>* out_center_rgb,
                                       bool expect_unperturbed_normal = true) {
        const auto frame = product.Capture(CaptureRenderSceneSnapshot(root.get()), view);
        ASSERT_NE(frame, nullptr);
        const auto* rgb = static_cast<const std::uint8_t*>(frame->Get(RenderOutputType::Rgb)->GetData());
        const auto* depth = static_cast<const float*>(frame->Get(RenderOutputType::LinearDepth)->GetData());
        const auto* normal = static_cast<const float*>(frame->Get(RenderOutputType::WorldNormal)->GetData());
        ASSERT_NE(rgb, nullptr);
        ASSERT_NE(depth, nullptr);
        ASSERT_NE(normal, nullptr);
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

    // 1. Normal baseline scene: mid-tone lit surface.
    std::array<std::uint8_t, 3> baseline_rgb{};
    capture_and_verify_aovs(&baseline_rgb);
    EXPECT_GT(baseline_rgb[0], 40u);
    EXPECT_LT(baseline_rgb[0], 245u);
    EXPECT_GT(baseline_rgb[1], 40u);
    EXPECT_LT(baseline_rgb[1], 245u);
    EXPECT_GT(baseline_rgb[2], 40u);
    EXPECT_LT(baseline_rgb[2], 245u);

    // 2. Extreme light intensity + normal exposure: saturates bright white (not NaN/black).
    light->SetIntensity(extreme);
    std::array<std::uint8_t, 3> extreme_light_rgb{};
    capture_and_verify_aovs(&extreme_light_rgb);
    EXPECT_EQ(light->GetIntensity(), extreme);
    EXPECT_GE(extreme_light_rgb[0], 252u);
    EXPECT_GE(extreme_light_rgb[1], 252u);
    EXPECT_GE(extreme_light_rgb[2], 252u);

    // 3. Normal light + extreme exposure: saturates bright white (not NaN/black).
    light->SetIntensity(1.5);
    env->SetExposure(extreme);
    std::array<std::uint8_t, 3> extreme_exposure_rgb{};
    capture_and_verify_aovs(&extreme_exposure_rgb);
    EXPECT_EQ(env->GetExposure(), extreme);
    EXPECT_GE(extreme_exposure_rgb[0], 252u);
    EXPECT_GE(extreme_exposure_rgb[1], 252u);
    EXPECT_GE(extreme_exposure_rgb[2], 252u);

    // 4. Combined extreme intensity + extreme exposure + extreme ambient + extreme normal_scale.
    light->SetIntensity(extreme);
    env->SetExposure(extreme);
    env->SetAmbientIntensity(extreme);
    env->SetEnvironmentIntensity(extreme);
    material->SetNormalScale(extreme);
    std::array<std::uint8_t, 3> combined_white_rgb{};
    // Extreme normal_scale amplifies RGBA8 128/255 quantization residual while keeping
    // the perturbed normal finite and unit-length (no dot-product overflow to NaN).
    capture_and_verify_aovs(&combined_white_rgb, false);
    EXPECT_EQ(light->GetIntensity(), extreme);
    EXPECT_EQ(env->GetExposure(), extreme);
    EXPECT_EQ(env->GetAmbientIntensity(), extreme);
    EXPECT_EQ(env->GetEnvironmentIntensity(), extreme);
    EXPECT_EQ(material->GetNormalScale(), extreme);
    EXPECT_GE(combined_white_rgb[0], 252u);
    EXPECT_GE(combined_white_rgb[1], 252u);
    EXPECT_GE(combined_white_rgb[2], 252u);

    // 5. Pure red extreme light + extreme exposure + zero ambient: red saturates, G/B stay 0.
    light->SetColor({1.0f, 0.0f, 0.0f, 1.0f});
    env->SetAmbientIntensity(0.0);
    std::array<std::uint8_t, 3> combined_red_rgb{};
    capture_and_verify_aovs(&combined_red_rgb, false);
    EXPECT_GE(combined_red_rgb[0], 252u);
    EXPECT_LE(combined_red_rgb[1], 2u);
    EXPECT_LE(combined_red_rgb[2], 2u);

    // 6. Close PointLight3D with extreme intensity & range (high 1/d^2 attenuation).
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
    capture_and_verify_aovs(&point_green_rgb, true);
    EXPECT_EQ(point_light->GetIntensity(), extreme);
    EXPECT_EQ(point_light->GetRange(), extreme);
    EXPECT_LE(point_green_rgb[0], 2u);
    EXPECT_GE(point_green_rgb[1], 252u);
    EXPECT_LE(point_green_rgb[2], 2u);
    point_light->SetEnabled(false);
    light->SetEnabled(true);

    // 6. Back-lit surface (n_dot_l == 0) with extreme light + moderate ambient:
    //    must preserve ambient gray and never produce 0 * Inf = NaN -> black.
    light->SetColor({1.0f, 1.0f, 1.0f, 1.0f});
    light->SetQuaternion(Quaternion(AngleAxis(-Math_PI * 0.5, Vector3::UnitX())));
    env->SetAmbientIntensity(0.35);
    env->SetExposure(1.0);
    env->SetEnvironmentIntensity(1.0);
    material->SetNormalScale(1.0);
    std::array<std::uint8_t, 3> backlit_rgb{};
    capture_and_verify_aovs(&backlit_rgb);
    EXPECT_GT(backlit_rgb[0], 25u);
    EXPECT_LT(backlit_rgb[0], 220u);
    EXPECT_GT(backlit_rgb[1], 25u);
    EXPECT_LT(backlit_rgb[1], 220u);
    EXPECT_GT(backlit_rgb[2], 25u);
    EXPECT_LT(backlit_rgb[2], 220u);
}

TEST(RenderProduct, opengl_default_mesh_shader_float32_fbo_has_no_nan_under_extreme_uniforms) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }
    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    auto compile_shader = [](GLenum type, const char* src) -> GLuint {
        GLuint s = glCreateShader(type);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        GLint ok = GL_FALSE;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (ok != GL_TRUE) {
            glDeleteShader(s);
            return 0;
        }
        return s;
    };

    const GLuint vs = compile_shader(GL_VERTEX_SHADER, DEFAULT_MESH_VERT);
    const GLuint fs = compile_shader(GL_FRAGMENT_SHADER, DEFAULT_MESH_FRAG);
    ASSERT_NE(vs, 0u);
    ASSERT_NE(fs, 0u);
    const GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint linked = GL_FALSE;
    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    ASSERT_EQ(linked, GL_TRUE);

    constexpr int width = 8;
    constexpr int height = 8;
    GLuint fbo = 0;
    GLuint color_tex = 0;
    glCreateFramebuffers(1, &fbo);
    glCreateTextures(GL_TEXTURE_2D, 1, &color_tex);
    glTextureStorage2D(color_tex, 1, GL_RGBA32F, width, height);
    glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, color_tex, 0);
    const GLenum draw_buf = GL_COLOR_ATTACHMENT0;
    glNamedFramebufferDrawBuffers(fbo, 1, &draw_buf);
    ASSERT_EQ(glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER),
              static_cast<GLenum>(GL_FRAMEBUFFER_COMPLETE));

    const std::array<float, 12> verts = {
            -1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 0.0f, -1.0f, 1.0f, 0.0f};
    const std::array<float, 12> norms = {
            0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    const std::array<float, 16> cols = {
            1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
            1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const std::array<float, 16> tangs = {
            1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f,
            1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    const std::array<float, 8> uvs = {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
    const std::array<std::uint32_t, 6> indices = {0, 1, 2, 0, 2, 3};

    GLuint vao = 0;
    std::array<GLuint, 6> buffers{};
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(static_cast<GLsizei>(buffers.size()), buffers.data());
    auto bind_attr = [&](GLuint loc, GLuint buf, const void* data, std::size_t bytes, GLint comps) {
        glNamedBufferData(buf, static_cast<GLsizeiptr>(bytes), data, GL_STATIC_DRAW);
        glVertexArrayVertexBuffer(vao, loc, buf, 0, comps * static_cast<GLsizei>(sizeof(float)));
        glEnableVertexArrayAttrib(vao, loc);
        glVertexArrayAttribFormat(vao, loc, comps, GL_FLOAT, GL_FALSE, 0);
        glVertexArrayAttribBinding(vao, loc, loc);
    };
    bind_attr(0, buffers[0], verts.data(), sizeof(verts), 3);
    bind_attr(1, buffers[1], norms.data(), sizeof(norms), 3);
    bind_attr(2, buffers[2], cols.data(), sizeof(cols), 4);
    bind_attr(3, buffers[3], tangs.data(), sizeof(tangs), 4);
    bind_attr(4, buffers[4], uvs.data(), sizeof(uvs), 2);
    glNamedBufferData(buffers[5], sizeof(indices), indices.data(), GL_STATIC_DRAW);
    glVertexArrayElementBuffer(vao, buffers[5]);

    const Eigen::Matrix4f id4 = Eigen::Matrix4f::Identity();
    const Eigen::Matrix3f id3 = Eigen::Matrix3f::Identity();

    auto run_float_pass = [&](float r_col,
                              float g_col,
                              float b_col,
                              float light_intensity,
                              float exposure,
                              std::vector<float>* out_rgba) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glViewport(0, 0, width, height);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        const std::array<float, 4> clear_vals{0.0f, 0.0f, 0.0f, 1.0f};
        glClearBufferfv(GL_COLOR, 0, clear_vals.data());

        glUseProgram(prog);
        glUniformMatrix4fv(glGetUniformLocation(prog, "u_model"), 1, GL_FALSE, id4.data());
        glUniformMatrix3fv(glGetUniformLocation(prog, "u_normal_matrix"), 1, GL_FALSE, id3.data());
        glUniformMatrix4fv(glGetUniformLocation(prog, "u_view_projection"), 1, GL_FALSE, id4.data());
        glUniformMatrix4fv(glGetUniformLocation(prog, "u_view"), 1, GL_FALSE, id4.data());
        glUniform3f(glGetUniformLocation(prog, "u_camera_position"), 0.0f, 0.0f, 2.0f);
        glUniform4f(glGetUniformLocation(prog, "u_color"), 0.8f, 0.8f, 0.8f, 1.0f);
        glUniform1f(glGetUniformLocation(prog, "u_metallic"), 0.0f);
        glUniform1f(glGetUniformLocation(prog, "u_roughness"), 0.5f);
        glUniform1f(glGetUniformLocation(prog, "u_specular"), 0.5f);
        glUniform3f(glGetUniformLocation(prog, "u_sky_color"), 0.0f, 0.0f, 0.0f);
        glUniform3f(glGetUniformLocation(prog, "u_ground_color"), 0.0f, 0.0f, 0.0f);
        glUniform1f(glGetUniformLocation(prog, "u_ambient_intensity"), 0.0f);
        glUniform1f(glGetUniformLocation(prog, "u_exposure"), exposure);
        glUniform1f(glGetUniformLocation(prog, "u_normal_scale"), 1.0f);
        glUniform1f(glGetUniformLocation(prog, "u_occlusion_strength"), 1.0f);
        glUniform3f(glGetUniformLocation(prog, "u_emissive"), 0.0f, 0.0f, 0.0f);
        glUniform1i(glGetUniformLocation(prog, "u_alpha_mode"), 0);
        glUniform1f(glGetUniformLocation(prog, "u_alpha_cutoff"), 0.5f);
        glUniform1i(glGetUniformLocation(prog, "u_has_albedo_texture"), 0);
        glUniform1i(glGetUniformLocation(prog, "u_has_metallic_roughness_texture"), 0);
        glUniform1i(glGetUniformLocation(prog, "u_has_normal_texture"), 0);
        glUniform1i(glGetUniformLocation(prog, "u_has_occlusion_texture"), 0);
        glUniform1i(glGetUniformLocation(prog, "u_has_emissive_texture"), 0);
        glUniform1i(glGetUniformLocation(prog, "u_has_environment_texture"), 0);
        glUniformMatrix3fv(glGetUniformLocation(prog, "u_environment_rotation"), 1, GL_FALSE, id3.data());
        glUniform1f(glGetUniformLocation(prog, "u_environment_intensity"), 0.0f);
        glUniform1i(glGetUniformLocation(prog, "u_has_shadow_map"), 0);
        glUniform1i(glGetUniformLocation(prog, "u_shadow_light_index"), -1);
        glUniform1i(glGetUniformLocation(prog, "u_light_count"), 1);
        glUniform4f(glGetUniformLocation(prog, "u_light_position_type[0]"), 0.0f, 0.0f, 2.0f, 0.0f);
        glUniform4f(glGetUniformLocation(prog, "u_light_direction_range[0]"), 0.0f, 0.0f, 1.0f, 10.0f);
        glUniform4f(glGetUniformLocation(prog, "u_light_color_intensity[0]"),
                    r_col, g_col, b_col, light_intensity);
        glUniform2f(glGetUniformLocation(prog, "u_light_spot_cosines[0]"), 1.0f, 0.5f);

        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr);
        glBindVertexArray(0);
        glUseProgram(0);

        out_rgba->assign(static_cast<std::size_t>(width * height * 4), -1.0f);
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        glReadPixels(0, 0, width, height, GL_RGBA, GL_FLOAT, out_rgba->data());
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    };

    const float inf_f = std::numeric_limits<float>::infinity();
    std::vector<float> pixels;
    const std::size_t center = (static_cast<std::size_t>(height / 2) * width + (width / 2)) * 4u;

    // 1. Codex exact repro: intensity = 1e12, exposure = 1e12 (radiance * exposure = 1e24).
    run_float_pass(1.0f, 0.0f, 0.0f, 1.0e12f, 1.0e12f, &pixels);
    for (float v : pixels) {
        ASSERT_TRUE(std::isfinite(v));
    }
    EXPECT_NEAR(pixels[center + 0u], 1.0f, 1.0e-4f);
    EXPECT_FLOAT_EQ(pixels[center + 1u], 0.0f);
    EXPECT_FLOAT_EQ(pixels[center + 2u], 0.0f);

    // 2. Direct extreme shader floats: 1e38 * 1e38 (without C++ upload clamp).
    run_float_pass(1.0f, 0.0f, 0.0f, 1.0e38f, 1.0e38f, &pixels);
    for (float v : pixels) {
        ASSERT_TRUE(std::isfinite(v));
    }
    EXPECT_NEAR(pixels[center + 0u], 1.0f, 1.0e-4f);
    EXPECT_FLOAT_EQ(pixels[center + 1u], 0.0f);
    EXPECT_FLOAT_EQ(pixels[center + 2u], 0.0f);

    // 3. Direct +Inf intensity with +Inf exposure -> saturated 1.0 (not NaN/0).
    run_float_pass(1.0f, 1.0f, 1.0f, inf_f, inf_f, &pixels);
    for (float v : pixels) {
        ASSERT_TRUE(std::isfinite(v));
    }
    EXPECT_NEAR(pixels[center + 0u], 1.0f, 1.0e-4f);
    EXPECT_NEAR(pixels[center + 1u], 1.0f, 1.0e-4f);
    EXPECT_NEAR(pixels[center + 2u], 1.0f, 1.0e-4f);

    // 4. Direct +Inf intensity with 0.0 exposure -> clean 0.0 (no Inf * 0 = NaN).
    run_float_pass(1.0f, 1.0f, 1.0f, inf_f, 0.0f, &pixels);
    for (float v : pixels) {
        ASSERT_TRUE(std::isfinite(v));
    }
    EXPECT_FLOAT_EQ(pixels[center + 0u], 0.0f);
    EXPECT_FLOAT_EQ(pixels[center + 1u], 0.0f);
    EXPECT_FLOAT_EQ(pixels[center + 2u], 0.0f);

    glDeleteBuffers(static_cast<GLsizei>(buffers.size()), buffers.data());
    glDeleteVertexArrays(1, &vao);
    glDeleteTextures(1, &color_tex);
    glDeleteFramebuffers(1, &fbo);
    glDeleteProgram(prog);
    EXPECT_EQ(glGetError(), static_cast<GLenum>(GL_NO_ERROR));
}

TEST(RenderProduct, opengl_near_point_light_preserves_direction_across_distance_threshold) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }
    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) Object::Delete(node);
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
    root->AddChild(quad_node);

    auto* point_light = Object::New<PointLight3D>();
    point_light->SetName("NearGreenPoint");
    point_light->SetColor({0.0f, 1.0f, 0.0f, 1.0f});
    // Use unsaturated intensity (attenuation at <0.1m is 1/0.01 = 100x) so
    // directional falloff across 110um / 90um / 50um stays in linear mid-tones.
    point_light->SetIntensity(0.004);
    point_light->SetRange(5.0);
    root->AddChild(point_light);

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
    desc.device = RenderDevice::Cpu;
    desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth};
    RenderProduct product(desc);

    const std::size_t center = static_cast<std::size_t>(height / 2) * width + (width / 2);
    auto sample_green = [&](double y_pos) -> std::uint8_t {
        point_light->SetPosition({0.0, static_cast<RealType>(y_pos), 0.0});
        const auto frame = product.Capture(CaptureRenderSceneSnapshot(root.get()), view);
        EXPECT_NE(frame, nullptr);
        if (!frame) return 0u;
        const auto* rgb = static_cast<const std::uint8_t*>(frame->Get(RenderOutputType::Rgb)->GetData());
        const auto* depth = static_cast<const float*>(frame->Get(RenderOutputType::LinearDepth)->GetData());
        EXPECT_TRUE(std::isfinite(depth[center]));
        EXPECT_NEAR(depth[center], 3.0f, 1.0e-2f);
        EXPECT_EQ(rgb[center * 3u + 0u], 0u);
        EXPECT_EQ(rgb[center * 3u + 2u], 0u);
        return rgb[center * 3u + 1u];
    };

    // Distance straddling 1e-4 threshold: direction must remain -Y (never snap to +Z).
    const std::uint8_t green_110um = sample_green(-0.00011);
    const std::uint8_t green_90um = sample_green(-0.00009);
    const std::uint8_t green_50um = sample_green(-0.00005);
    const std::uint8_t green_behind = sample_green(0.00005);
    const std::uint8_t green_zero = sample_green(0.0);

    EXPECT_GT(green_110um, 70u);
    EXPECT_GT(green_90um, 60u);
    EXPECT_LE(green_90um, green_110um);
    EXPECT_GT(green_50um, 35u);
    EXPECT_LT(green_50um, green_90um);
    EXPECT_EQ(green_behind, 0u);
    EXPECT_EQ(green_zero, 0u);
}

TEST(RenderProduct, opengl_scaled_normal_and_tangent_preserve_world_normal_and_rgb) {
    if (std::getenv("GOBOT_RUN_RENDER_GPU_TEST") == nullptr) {
        GTEST_SKIP() << "Set GOBOT_RUN_RENDER_GPU_TEST=1 on an EGL runner.";
    }
    HeadlessRenderContext context;
    ASSERT_TRUE(context.Initialize()) << context.GetLastError();

    auto delete_node = [](Node3D* node) {
        if (node != nullptr) Object::Delete(node);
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
    const std::size_t center = static_cast<std::size_t>(height / 2) * width + (width / 2);
    Camera3D camera;
    camera.SetPerspective(55.0, 0.1, 20.0);
    camera.SetAspect(1.0);
    camera.SetViewMatrix({0.0, -3.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    const RenderViewSnapshot view = CaptureRenderViewSnapshot(camera);

    RenderProductDesc desc;
    desc.width = width;
    desc.height = height;
    desc.device = RenderDevice::Cpu;
    desc.outputs = {RenderOutputType::Rgb, RenderOutputType::LinearDepth, RenderOutputType::WorldNormal};
    RenderProduct product(desc);

    auto capture_center = [&](Eigen::Vector3f* out_normal,
                              std::array<std::uint8_t, 3>* out_rgb,
                              float* out_depth) {
        const auto frame = product.Capture(CaptureRenderSceneSnapshot(root.get()), view);
        ASSERT_NE(frame, nullptr);
        const auto* rgb = static_cast<const std::uint8_t*>(frame->Get(RenderOutputType::Rgb)->GetData());
        const auto* depth = static_cast<const float*>(frame->Get(RenderOutputType::LinearDepth)->GetData());
        const auto* normal = static_cast<const float*>(frame->Get(RenderOutputType::WorldNormal)->GetData());
        *out_depth = depth[center];
        *out_normal = Eigen::Vector3f{normal[center * 3u + 0u],
                                      normal[center * 3u + 1u],
                                      normal[center * 3u + 2u]};
        *out_rgb = {rgb[center * 3u + 0u], rgb[center * 3u + 1u], rgb[center * 3u + 2u]};
    };

    // 1. Positive regression: 30 deg X-rotated quad across normal, anisotropic
    //    (10000, 0.005, 0.005), and large uniform scales (1e5, 1e10) must match
    //    exact WorldNormal (0, -0.866025, -0.5) and baseline RGB (~180).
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

        Eigen::Vector3f normal{};
        std::array<std::uint8_t, 3> rgb{};
        float depth = 0.0f;
        capture_center(&normal, &rgb, &depth);
        EXPECT_TRUE(normal.allFinite()) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(depth, 3.0f, 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(normal.x(), expected_rot_normal.x(), 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(normal.y(), expected_rot_normal.y(), 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_NEAR(normal.z(), expected_rot_normal.z(), 1.0e-2f) << "sx=" << sx << " sy=" << sy;
        EXPECT_GT(rgb[0], 140u) << "sx=" << sx << " sy=" << sy;
        EXPECT_LT(rgb[0], 210u) << "sx=" << sx << " sy=" << sy;
        if (!has_baseline) {
            baseline_rgb = rgb;
            has_baseline = true;
        } else {
            EXPECT_LE(std::abs(static_cast<int>(rgb[0]) - static_cast<int>(baseline_rgb[0])), 2)
                    << "sx=" << sx << " sy=" << sy;
            EXPECT_LE(std::abs(static_cast<int>(rgb[1]) - static_cast<int>(baseline_rgb[1])), 2)
                    << "sx=" << sx << " sy=" << sy;
            EXPECT_LE(std::abs(static_cast<int>(rgb[2]) - static_cast<int>(baseline_rgb[2])), 2)
                    << "sx=" << sx << " sy=" << sy;
        }
    }

    // 2. Positive & negative tangent normalization across extreme small/large scales:
    //    tilted normal map must perturb WorldNormal identically at scale 1, 1e-5, 1e5,
    //    while zero tangent sentinel still disables tangent perturbation cleanly.
    auto tilted_normal_img = MakeRef<Image>(2, 2, false, ImageFormat::RGBA8);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            tilted_normal_img->SetPixel(x, y, Color{0.75f, 0.5f, 0.85f, 1.0f});
        }
    }
    material->SetNormalTexture(MakeRef<Texture2D>(tilted_normal_img));
    material->SetNormalScale(1.0);
    quad_node->SetQuaternion(Quaternion::Identity());

    Eigen::Vector3f baseline_tangent_normal = Eigen::Vector3f::Zero();
    for (const double s : {1.0, 1.0e-5, 1.0e5}) {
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

        Eigen::Vector3f normal{};
        std::array<std::uint8_t, 3> rgb{};
        float depth = 0.0f;
        capture_center(&normal, &rgb, &depth);
        EXPECT_TRUE(normal.allFinite()) << "scale=" << s;
        EXPECT_GT(normal.x(), 0.45f) << "scale=" << s;
        EXPECT_LT(normal.y(), -0.7f) << "scale=" << s;
        if (s == 1.0) {
            baseline_tangent_normal = normal;
        } else {
            EXPECT_NEAR(normal.x(), baseline_tangent_normal.x(), 1.0e-2f) << "scale=" << s;
            EXPECT_NEAR(normal.y(), baseline_tangent_normal.y(), 1.0e-2f) << "scale=" << s;
            EXPECT_NEAR(normal.z(), baseline_tangent_normal.z(), 1.0e-2f) << "scale=" << s;
        }
    }

    // Zero tangent sentinel must disable normal-map perturbation.
    {
        auto mesh = MakeRef<ArrayMesh>();
        MeshSurfaceData surf = base_surface;
        surf.tangents = {{0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0},
                         {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
        mesh->SetSurfaces({surf});
        quad_node->SetMesh(mesh);
        quad_node->SetScale({1.0, 1.0, 1.0});
        Eigen::Vector3f normal{};
        std::array<std::uint8_t, 3> rgb{};
        float depth = 0.0f;
        capture_center(&normal, &rgb, &depth);
        EXPECT_TRUE(normal.allFinite());
        EXPECT_NEAR(normal.x(), 0.0f, 1.0e-2f);
        EXPECT_NEAR(normal.y(), -1.0f, 1.0e-2f);
        EXPECT_NEAR(normal.z(), 0.0f, 1.0e-2f);
    }

    // 3. Negative vertex normal fallbacks: zero and NaN normals must cleanly fall
    //    back to finite unit +Z without NaN/Inf.
    material->SetNormalTexture({});
    const RealType nan_real = std::numeric_limits<RealType>::quiet_NaN();
    for (const Vector3 bad_normal : {Vector3{0.0, 0.0, 0.0}, Vector3{nan_real, 0.0, 0.0}}) {
        auto mesh = MakeRef<ArrayMesh>();
        MeshSurfaceData surf = base_surface;
        surf.normals = {bad_normal, bad_normal, bad_normal, bad_normal};
        mesh->SetSurfaces({surf});
        quad_node->SetMesh(mesh);
        quad_node->SetScale({1.0, 1.0, 1.0});
        Eigen::Vector3f normal{};
        std::array<std::uint8_t, 3> rgb{};
        float depth = 0.0f;
        capture_center(&normal, &rgb, &depth);
        EXPECT_TRUE(normal.allFinite());
        EXPECT_NEAR(normal.x(), 0.0f, 1.0e-2f);
        EXPECT_NEAR(normal.y(), 0.0f, 1.0e-2f);
        EXPECT_NEAR(normal.z(), 1.0f, 1.0e-2f);
    }
}

} // namespace gobot
