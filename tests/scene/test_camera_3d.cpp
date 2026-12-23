/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/core/camera_types.hpp>
#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/io/resource_format_scene.hpp>
#include <gobot/core/io/resource_loader.hpp>
#include <gobot/core/io/resource_saver.hpp>
#include <gobot/rendering/scene_render_items.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/scene_tree.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

namespace gobot {
namespace {

Vector2d ProjectWorldPointToPixel(const Matrix4& projection,
                                  const Matrix4& view,
                                  int width,
                                  int height,
                                  const Vector3d& world_point,
                                  double* out_ndc_z = nullptr) {
    const Vector4d p_h(world_point.x(), world_point.y(), world_point.z(), 1.0);
    const Vector4d clip = projection.cast<double>() * (view.cast<double>() * p_h);
    EXPECT_GT(clip.w(), 1.0e-9);
    const Vector3d ndc = clip.head<3>() / clip.w();
    if (out_ndc_z != nullptr) {
        *out_ndc_z = ndc.z();
    }
    const double u = (ndc.x() + 1.0) * 0.5 * static_cast<double>(width);
    const double v = (1.0 - ndc.y()) * 0.5 * static_cast<double>(height);
    return Vector2d(u, v);
}

constexpr double kScalarTol = sizeof(RealType) == sizeof(double) ? 1.0e-9 : 1.0e-4;

} // namespace

TEST(TestCamera3D, FollowsParentHierarchyInsideTreeAndDetached) {
    // 1. Inside a SceneTree: moving parent Link3D rigidly updates child wrist camera.
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* root = Object::New<Node3D>();
    root->SetName("World");
    tree->GetRoot()->AddChild(root);

    auto* wrist_link = Object::New<Link3D>();
    wrist_link->SetName("wrist_link");
    wrist_link->SetPosition({1.0, 2.0, 0.5});
    root->AddChild(wrist_link);

    auto* wrist_cam = Object::New<Camera3D>();
    wrist_cam->SetName("wrist_camera");
    wrist_cam->SetPosition({0.0, 0.0, 0.1});
    wrist_cam->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    wrist_link->AddChild(wrist_cam);

    const CameraExtrinsics ext_initial = wrist_cam->ComputeExtrinsics();
    EXPECT_TRUE(ext_initial.world_position.isApprox(Vector3d(1.0, 2.0, 0.6), kScalarTol));
    EXPECT_TRUE(wrist_cam->GetCameraWorldPosition().cast<double>().isApprox(
            Vector3d(1.0, 2.0, 0.6), kScalarTol));

    // Rotate wrist_link +90 deg around Z and translate it.
    Affine3 moved_wrist = Affine3::Identity();
    moved_wrist.translate(Vector3(3.0, -1.0, 1.2));
    moved_wrist.rotate(AngleAxis(static_cast<RealType>(M_PI * 0.5), Vector3::UnitZ()));
    wrist_link->SetGlobalTransform(moved_wrist);

    const CameraExtrinsics ext_moved = wrist_cam->ComputeExtrinsics();
    // Local offset (0, 0, 0.1) under Z-rotation stays (0, 0, 0.1).
    EXPECT_TRUE(ext_moved.world_position.isApprox(Vector3d(3.0, -1.0, 1.3), kScalarTol));

    // A world point 2m along the camera's OpenCV +Z axis (world +Z) should have depth +2m in GL (-z_gl).
    const Vector4d p_world(3.0, -1.0, 3.3, 1.0);
    const Vector4d p_gl = ext_moved.view_gl * p_world;
    EXPECT_NEAR(p_gl.x(), 0.0, kScalarTol);
    EXPECT_NEAR(p_gl.y(), 0.0, kScalarTol);
    EXPECT_NEAR(p_gl.z(), -2.0, kScalarTol);

    // CaptureRenderViewSnapshot must also track moving camera world_position & view.
    const RenderViewSnapshot view_snap = CaptureRenderViewSnapshot(*wrist_cam, 640, 480);
    EXPECT_TRUE(view_snap.camera.world_position.cast<double>().isApprox(
            Vector3d(3.0, -1.0, 1.3), kScalarTol));
    EXPECT_TRUE(view_snap.camera.view.cast<double>().isApprox(ext_moved.view_gl, kScalarTol));
    EXPECT_NE(view_snap.fingerprint, 0ULL);

    tree->Finalize();
    Object::Delete(tree);

    // 2. Detached subtree (not inside SceneTree): walking parent Node3D chain works identically.
    auto* detached_root = Object::New<Node3D>();
    detached_root->SetPosition({2.0, 0.0, 0.0});
    auto* detached_link = Object::New<Node3D>();
    detached_link->SetPosition({0.0, 1.5, 0.0});
    detached_root->AddChild(detached_link);
    auto* detached_cam = Object::New<Camera3D>();
    detached_cam->SetPosition({0.0, 0.0, 0.25});
    detached_link->AddChild(detached_cam);

    EXPECT_FALSE(detached_cam->IsInsideTree());
    EXPECT_TRUE(detached_cam->GetCameraWorldPosition().cast<double>().isApprox(
            Vector3d(2.0, 1.5, 0.25), kScalarTol));

    detached_link->SetPosition({0.5, -2.0, 0.75});
    EXPECT_TRUE(detached_cam->GetCameraWorldPosition().cast<double>().isApprox(
            Vector3d(2.5, -2.0, 1.0), kScalarTol));

    Object::Delete(detached_root);
}

TEST(TestCamera3D, SetViewMatrixMatchesLookAtAndFixesNodeTransformInversion) {
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* root = Object::New<Node3D>();
    tree->GetRoot()->AddChild(root);

    auto* parent = Object::New<Node3D>();
    parent->SetPosition({1.0, -2.0, 0.5});
    root->AddChild(parent);

    auto* cam = Object::New<Camera3D>();
    parent->AddChild(cam);

    const Vector3 eye(3.0, -4.0, 2.0);
    const Vector3 at(0.0, 0.0, 0.5);
    const Vector3 up(0.0, 0.0, 1.0);
    cam->SetViewMatrix(eye, at, up);

    // Node global position MUST equal eye (not inverted LookAt translation).
    EXPECT_TRUE(cam->GetGlobalPosition().isApprox(eye, static_cast<RealType>(1.0e-5)));
    EXPECT_TRUE(cam->GetCameraWorldPosition().isApprox(eye, static_cast<RealType>(1.0e-5)));

    // GetViewMatrix must match Matrix4::LookAt(eye, at, up).
    const Matrix4 expected_view = Matrix4::LookAt(eye, at, up);
    EXPECT_TRUE(cam->GetViewMatrix().isApprox(expected_view, static_cast<RealType>(1.0e-5)));

    // Legacy RTTR look-at setters ("eye"/"target"/"up") also synchronize the transform.
    auto* legacy_cam = Object::New<Camera3D>();
    EXPECT_TRUE(legacy_cam->Set("eye", Variant(Vector3(0.0, -3.0, 0.0))));
    EXPECT_TRUE(legacy_cam->Set("target", Variant(Vector3(0.0, 0.0, 0.0))));
    EXPECT_TRUE(legacy_cam->Set("up", Variant(Vector3(0.0, 0.0, 1.0))));
    const Matrix4 expected_legacy = Matrix4::LookAt({0.0, -3.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    EXPECT_TRUE(legacy_cam->GetViewMatrix().isApprox(expected_legacy, static_cast<RealType>(1.0e-5)));
    EXPECT_TRUE(legacy_cam->GetCameraWorldPosition().isApprox(
            Vector3(0.0, -3.0, 0.0), static_cast<RealType>(1.0e-5)));

    Object::Delete(legacy_cam);
    tree->Finalize();
    Object::Delete(tree);
}

TEST(TestCamera3D, CalibratedPinholeProjectionAndOpticalFramesAreExact) {
    const int width = 800;
    const int height = 600;
    const double fx = 620.0;
    const double fy = 580.0;
    const double cx = 435.0; // Deliberately off-center principal point
    const double cy = 270.0;
    const double z_near = 0.1;
    const double z_far = 50.0;

    // 1. OpenCV optical frame (+X right, +Y down, +Z forward) at world origin.
    Camera3D cv_cam;
    cv_cam.SetOpticalFrame(CameraOpticalFrame::OpenCV);
    cv_cam.SetNear(static_cast<RealType>(z_near));
    cv_cam.SetFar(static_cast<RealType>(z_far));
    cv_cam.SetPinholeIntrinsics(width, height,
                                static_cast<RealType>(fx),
                                static_cast<RealType>(fy),
                                static_cast<RealType>(cx),
                                static_cast<RealType>(cy));

    const CameraIntrinsics intr = cv_cam.ComputeIntrinsics();
    ASSERT_TRUE(intr.IsValid());
    EXPECT_EQ(intr.width, width);
    EXPECT_EQ(intr.height, height);
    EXPECT_NEAR(intr.fx, fx, kScalarTol);
    EXPECT_NEAR(intr.fy, fy, kScalarTol);
    EXPECT_NEAR(intr.cx, cx, kScalarTol);
    EXPECT_NEAR(intr.cy, cy, kScalarTol);
    EXPECT_EQ(intr.optical_frame, CameraOpticalFrame::OpenCV);

    const Matrix4 proj = cv_cam.GetProjectionMatrixForResolution(width, height);
    const Matrix4 view = cv_cam.GetViewMatrix();

    // Test 3D points expressed directly in world == OpenCV optical coordinates.
    const Vector3d p_axis(0.0, 0.0, 2.5);
    double ndc_z_axis = 0.0;
    const Vector2d uv_axis = ProjectWorldPointToPixel(proj, view, width, height, p_axis, &ndc_z_axis);
    EXPECT_NEAR(uv_axis.x(), cx, 1.0e-3);
    EXPECT_NEAR(uv_axis.y(), cy, 1.0e-3);
    EXPECT_GT(ndc_z_axis, -1.0);
    EXPECT_LT(ndc_z_axis, 1.0);

    const Vector3d p_off(0.45, -0.30, 3.0);
    const Vector2d uv_off = ProjectWorldPointToPixel(proj, view, width, height, p_off);
    EXPECT_NEAR(uv_off.x(), fx * (0.45 / 3.0) + cx, 1.0e-3);
    EXPECT_NEAR(uv_off.y(), fy * (-0.30 / 3.0) + cy, 1.0e-3);

    // Resolution scaling preserves normalized principal point and angular FOV.
    const CameraIntrinsics half = cv_cam.ComputeIntrinsics(400, 300);
    EXPECT_NEAR(half.fx, fx * 0.5, kScalarTol);
    EXPECT_NEAR(half.fy, fy * 0.5, kScalarTol);
    EXPECT_NEAR(half.cx, cx * 0.5, kScalarTol);
    EXPECT_NEAR(half.cy, cy * 0.5, kScalarTol);

    // 2. OpenGL frame (+X right, +Y up, -Z forward): same 3D point relative to optical axes projects identically.
    Camera3D gl_cam;
    gl_cam.SetOpticalFrame(CameraOpticalFrame::OpenGL);
    gl_cam.SetNear(static_cast<RealType>(z_near));
    gl_cam.SetFar(static_cast<RealType>(z_far));
    gl_cam.SetPinholeIntrinsics(width, height,
                                static_cast<RealType>(fx),
                                static_cast<RealType>(fy),
                                static_cast<RealType>(cx),
                                static_cast<RealType>(cy));
    const Vector3d p_gl(0.45, 0.30, -3.0); // Same point: +X right, +Y up = -Y_cv, -Z fwd = +Z_cv
    const Vector2d uv_gl = ProjectWorldPointToPixel(
            gl_cam.GetProjectionMatrixForResolution(width, height),
            gl_cam.GetViewMatrix(),
            width,
            height,
            p_gl);
    EXPECT_NEAR(uv_gl.x(), uv_off.x(), 1.0e-3);
    EXPECT_NEAR(uv_gl.y(), uv_off.y(), 1.0e-3);

    // 3. Orthogonal projection produces a valid finite orthographic matrix.
    Camera3D ortho_cam;
    ortho_cam.SetProjectionType(Camera3D::ProjectionType::Orthogonal);
    ortho_cam.SetOrthoSize(4.0);
    ortho_cam.SetNear(0.1);
    ortho_cam.SetFar(100.0);
    const Matrix4 ortho_proj = ortho_cam.GetProjectionMatrixForResolution(800, 400);
    EXPECT_TRUE(ortho_proj.allFinite());
    EXPECT_NEAR(ortho_proj(1, 1), 0.5, kScalarTol); // 2 / ortho_size = 2 / 4 = 0.5
    EXPECT_NEAR(ortho_proj(0, 0), 0.25, kScalarTol); // 2 / (ortho_size * 2) = 0.25
    EXPECT_NEAR(ortho_proj(3, 3), 1.0, kScalarTol);
}

TEST(TestCamera3D, StereoEyeExtrinsicsSatisfyExactDisparityGeometry) {
    const double baseline = 0.063;
    const int width = 640;
    const int height = 480;
    const double fx = 520.0;
    const double fy = 520.0;
    const double cx = 320.0;
    const double cy = 240.0;

    for (const CameraOpticalFrame frame : {CameraOpticalFrame::OpenGL, CameraOpticalFrame::OpenCV}) {
        Camera3D stereo_cam;
        stereo_cam.SetOpticalFrame(frame);
        stereo_cam.SetPinholeIntrinsics(width, height,
                                        static_cast<RealType>(fx),
                                        static_cast<RealType>(fy),
                                        static_cast<RealType>(cx),
                                        static_cast<RealType>(cy));
        stereo_cam.SetStereoBaseline(static_cast<RealType>(baseline));
        stereo_cam.SetPosition({0.5, -0.3, 1.4});
        stereo_cam.SetEulerDegree({10.0, -15.0, 25.0});

        const CameraExtrinsics left = stereo_cam.ComputeStereoEyeExtrinsics(StereoEye::Left);
        const CameraExtrinsics right = stereo_cam.ComputeStereoEyeExtrinsics(StereoEye::Right);
        const Matrix4d left_from_right_cv =
                RigidTransformInverse(left.world_from_opencv) * right.world_from_opencv;

        const Matrix3d rel_rot = left_from_right_cv.block<3, 3>(0, 0);
        EXPECT_TRUE(rel_rot.isApprox(Matrix3d::Identity(), 1.0e-6));
        EXPECT_NEAR(left_from_right_cv(0, 3), baseline, 1.0e-6);
        EXPECT_NEAR(left_from_right_cv(1, 3), 0.0, 1.0e-6);
        EXPECT_NEAR(left_from_right_cv(2, 3), 0.0, 1.0e-6);

        // Place a 3D target point at known depth Z = 1.8m directly in front of the stereo midpoint.
        const double depth_z = 1.8;
        const CameraExtrinsics mid = stereo_cam.ComputeExtrinsics();
        const Vector4d p_mid_cv(0.12, -0.05, depth_z, 1.0);
        const Vector3d p_world = (mid.world_from_opencv * p_mid_cv).head<3>();

        const Matrix4 proj = stereo_cam.GetProjectionMatrixForResolution(width, height);
        const Vector2d uv_left = ProjectWorldPointToPixel(
                proj, left.view_gl.cast<RealType>(), width, height, p_world);
        const Vector2d uv_right = ProjectWorldPointToPixel(
                proj, right.view_gl.cast<RealType>(), width, height, p_world);

        const double disparity_u = uv_left.x() - uv_right.x();
        const double expected_disparity = fx * baseline / depth_z;
        EXPECT_NEAR(disparity_u, expected_disparity, 1.0e-3);
        EXPECT_NEAR(uv_left.y(), uv_right.y(), 1.0e-3);
    }
}

TEST(TestCamera3D, JscnRoundTripPreservesTransformAndCalibrationWithoutLookAtClobber) {
    const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gobot_camera3d_s33_roundtrip_test";
    std::filesystem::remove_all(temp_dir);
    std::filesystem::create_directories(temp_dir);

    ProjectSettings project_settings;
    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader);
    ResourceSaver::AddResourceFormatSaver(scene_saver);

    auto* root = Object::New<Node3D>();
    root->SetName("Rig");
    auto* head_link = Object::New<Link3D>();
    head_link->SetName("head_link");
    head_link->SetPosition({0.0, 0.0, 1.35});
    root->AddChild(head_link);

    auto* cam = Object::New<Camera3D>();
    cam->SetName("head_stereo");
    cam->SetPosition({0.08, 0.0, 0.05});
    cam->SetEulerDegree({-12.5, 0.0, 0.0});
    cam->SetOpticalFrame(CameraOpticalFrame::OpenCV);
    cam->SetPinholeIntrinsics(1280, 720, 710.5, 712.25, 645.0, 358.5);
    cam->SetStereoBaseline(0.063);
    cam->SetFrameId("head_stereo_optical_frame");
    head_link->AddChild(cam);

    // Validation guards reject non-finite and out-of-range calibration values.
    const RealType nan_val = std::numeric_limits<RealType>::quiet_NaN();
    EXPECT_FALSE(cam->Set("fx", Variant(RealType(-5.0))));
    EXPECT_FALSE(cam->Set("fx", Variant(nan_val)));
    EXPECT_FALSE(cam->Set("stereo_baseline", Variant(RealType(-0.01))));
    EXPECT_FALSE(cam->Set("image_width", Variant(0)));
    EXPECT_FALSE(cam->Set("fov_y", Variant(RealType(185.0))));

    const CameraExtrinsics ext_before = cam->ComputeExtrinsics();
    const CameraIntrinsics intr_before = cam->ComputeIntrinsics();

    const std::filesystem::path scene_path = temp_dir / "camera_rig.jscn";
    auto packed = MakeRef<PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    ASSERT_TRUE(ResourceSaver::Save(packed, scene_path.string()));

    // Verify serialized .jscn does NOT emit legacy "eye"/"target"/"up" properties.
    std::ifstream ifs(scene_path);
    const std::string jscn_text((std::istreambuf_iterator<char>(ifs)),
                                std::istreambuf_iterator<char>());
    EXPECT_EQ(jscn_text.find("\"eye\""), std::string::npos);
    EXPECT_EQ(jscn_text.find("\"target\""), std::string::npos);

    auto reloaded_res = ResourceLoader::Load(
            scene_path.string(), "PackedScene", ResourceFormatLoader::CacheMode::Ignore);
    auto reloaded_packed = dynamic_pointer_cast<PackedScene>(reloaded_res);
    ASSERT_TRUE(reloaded_packed.IsValid());
    Node* reloaded_root = reloaded_packed->Instantiate();
    ASSERT_NE(reloaded_root, nullptr);

    auto* reloaded_cam = Object::PointerCastTo<Camera3D>(
            reloaded_root->GetNodeOrNull(NodePath("head_link/head_stereo")));
    ASSERT_NE(reloaded_cam, nullptr);
    EXPECT_EQ(reloaded_cam->GetOpticalFrame(), CameraOpticalFrame::OpenCV);
    EXPECT_EQ(reloaded_cam->GetIntrinsicsMode(), CameraIntrinsicsMode::Pinhole);
    EXPECT_EQ(reloaded_cam->GetImageWidth(), 1280);
    EXPECT_EQ(reloaded_cam->GetImageHeight(), 720);
    EXPECT_NEAR(reloaded_cam->GetFx(), 710.5, kScalarTol);
    EXPECT_NEAR(reloaded_cam->GetFy(), 712.25, kScalarTol);
    EXPECT_NEAR(reloaded_cam->GetCx(), 645.0, kScalarTol);
    EXPECT_NEAR(reloaded_cam->GetCy(), 358.5, kScalarTol);
    EXPECT_NEAR(reloaded_cam->GetStereoBaseline(), 0.063, kScalarTol);
    EXPECT_EQ(reloaded_cam->GetFrameId(), "head_stereo_optical_frame");

    const CameraExtrinsics ext_after = reloaded_cam->ComputeExtrinsics();
    const CameraIntrinsics intr_after = reloaded_cam->ComputeIntrinsics();
    EXPECT_TRUE(ext_after.world_from_camera_gl.isApprox(ext_before.world_from_camera_gl, 1.0e-5));
    EXPECT_TRUE(intr_after.KMatrix().isApprox(intr_before.KMatrix(), 1.0e-5));

    ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    Object::Delete(reloaded_root);
    Object::Delete(root);
    std::filesystem::remove_all(temp_dir);
}

} // namespace gobot
