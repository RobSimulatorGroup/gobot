/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <memory>

#include <gobot/core/config/engine.hpp>
#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/events/event.hpp>
#include <gobot/core/events/key_event.hpp>
#include <gobot/core/events/mouse_event.hpp>
#include <gobot/core/os/input.hpp>
#include <gobot/editor/editor.hpp>
#include <gobot/editor/editor_viewport_renderer.hpp>
#include <gobot/editor/node3d_editor.hpp>
#include <gobot/main/engine_context.hpp>
#include <gobot/physics/physics_server.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/simulation/simulation_server.hpp>
#include <imgui.h>
#include <imgui_extension/gizmos/ImGuizmo.h>

namespace {

gobot::Input* GetTestInput() {
    static gobot::Input* input = gobot::Object::New<gobot::Input>();
    input->Reset();
    return input;
}

void FireKeyPressed(gobot::KeyCode key) {
    const gobot::KeyPressedEvent event(key, gobot::KeyModifiers::None, 0);
    gobot::Event::Fire(event);
}

void FireKeyReleased(gobot::KeyCode key) {
    const gobot::KeyReleasedEvent event(key, gobot::KeyModifiers::None);
    gobot::Event::Fire(event);
}

void FireMouseMoved(int x, int y) {
    const gobot::MouseMovedEvent event(x, y, 0, 0, gobot::MouseButtonMask{});
    gobot::Event::Fire(event);
}

void FireMousePressed(gobot::MouseButton button) {
    const gobot::MouseButtonPressedEvent event(
            button, 0, 0, gobot::MouseButtonClickMode::Single);
    gobot::Event::Fire(event);
}

void FireMouseReleased(gobot::MouseButton button) {
    const gobot::MouseButtonReleasedEvent event(
            button, 0, 0, gobot::MouseButtonClickMode::Single);
    gobot::Event::Fire(event);
}

void FireMouseScrolled(float y_offset) {
    const gobot::MouseScrolledEvent event(0.0f, y_offset);
    gobot::Event::Fire(event);
}

class TestNode3DEditorCamera : public testing::Test {
protected:
    void SetUp() override {
        input_ = GetTestInput();
        FireMouseMoved(0, 0);
        render_server_ = std::make_unique<gobot::RenderServer>();
        editor_ = gobot::Object::New<gobot::Node3DEditor>();
        editor_->ApplySceneViewState({
                .eye = gobot::Vector3::Zero(),
                .at = gobot::Vector3::UnitX(),
                .up = gobot::Vector3::UnitZ(),
                .fov_y = 50.0,
        });
    }

    void TearDown() override {
        if (editor_ != nullptr) {
            gobot::Object::Delete(editor_);
            editor_ = nullptr;
        }
        render_server_.reset();
    }

    gobot::Input* input_{nullptr};
    gobot::Node3DEditor* editor_{nullptr};
    std::unique_ptr<gobot::RenderServer> render_server_;
};

TEST_F(TestNode3DEditorCamera, RightMouseLooksWithoutChangingPosition) {
    FireMousePressed(gobot::MouseButton::Right);
    editor_->UpdateCamera(1.0 / 60.0);

    FireMouseMoved(100, 0);
    editor_->UpdateCamera(1.0 / 60.0);

    const gobot::EditorSceneViewState state = editor_->GetSceneViewState();
    EXPECT_TRUE(state.eye.isApprox(gobot::Vector3::Zero(), CMP_EPSILON));
    EXPECT_FALSE((state.at - state.eye).normalized().isApprox(gobot::Vector3::UnitX(), CMP_EPSILON));
    EXPECT_NEAR((state.at - state.eye).norm(), 1.0, CMP_EPSILON);

    FireMouseReleased(gobot::MouseButton::Right);
}

TEST_F(TestNode3DEditorCamera, RightMouseAndWasdMovesThroughScene) {
    FireMousePressed(gobot::MouseButton::Right);
    FireKeyPressed(gobot::KeyCode::W);
    editor_->UpdateCamera(0.1);

    const gobot::EditorSceneViewState state = editor_->GetSceneViewState();
    EXPECT_NEAR(state.eye.x(), 0.3, CMP_EPSILON);
    EXPECT_NEAR(state.at.x(), 1.3, CMP_EPSILON);
    EXPECT_NEAR((state.at - state.eye).norm(), 1.0, CMP_EPSILON);

    FireKeyReleased(gobot::KeyCode::W);
    FireMouseReleased(gobot::MouseButton::Right);
}

TEST_F(TestNode3DEditorCamera, MouseWheelDolliesInsteadOfChangingFocalLength) {
    FireMouseScrolled(1.0f);
    editor_->UpdateCamera(1.0 / 60.0);

    const gobot::EditorSceneViewState state = editor_->GetSceneViewState();
    EXPECT_NEAR(state.eye.x(), 0.2, CMP_EPSILON);
    EXPECT_NEAR(state.at.x(), 1.2, CMP_EPSILON);
    EXPECT_NEAR((state.at - state.eye).norm(), 1.0, CMP_EPSILON);
}

TEST_F(TestNode3DEditorCamera, AltLeftMouseOrbitsAroundFocus) {
    FireKeyPressed(gobot::KeyCode::LeftAlt);
    FireMousePressed(gobot::MouseButton::Left);
    editor_->UpdateCamera(1.0 / 60.0);

    FireMouseMoved(100, 0);
    editor_->UpdateCamera(1.0 / 60.0);

    const gobot::EditorSceneViewState state = editor_->GetSceneViewState();
    EXPECT_TRUE(state.at.isApprox(gobot::Vector3::UnitX(), CMP_EPSILON));
    EXPECT_FALSE(state.eye.isApprox(gobot::Vector3::Zero(), CMP_EPSILON));
    EXPECT_NEAR((state.at - state.eye).norm(), 1.0, CMP_EPSILON);

    FireMouseReleased(gobot::MouseButton::Left);
    FireKeyReleased(gobot::KeyCode::LeftAlt);
}

TEST_F(TestNode3DEditorCamera, CtrlLeftClickBelowDragThresholdDoesNotOrbitCamera) {
    FireMouseMoved(100, 100);
    editor_->UpdateCamera(1.0 / 60.0);
    const gobot::EditorSceneViewState before = editor_->GetSceneViewState();

    FireKeyPressed(gobot::KeyCode::LeftCtrl);
    FireMousePressed(gobot::MouseButton::Left);
    editor_->UpdateCamera(1.0 / 60.0);

    // 3 px jitter stays below the 6 px drag threshold -> camera must not rotate.
    FireMouseMoved(103, 100);
    editor_->UpdateCamera(1.0 / 60.0);
    const gobot::EditorSceneViewState mid = editor_->GetSceneViewState();
    EXPECT_TRUE(mid.eye.isApprox(before.eye, 1.0e-6));
    EXPECT_TRUE(mid.at.isApprox(before.at, 1.0e-6));
    EXPECT_FALSE(editor_->IsCtrlOrbitEngaged());

    FireMouseReleased(gobot::MouseButton::Left);
    editor_->UpdateCamera(1.0 / 60.0);
    FireKeyReleased(gobot::KeyCode::LeftCtrl);

    const gobot::EditorSceneViewState after = editor_->GetSceneViewState();
    EXPECT_TRUE(after.eye.isApprox(before.eye, 1.0e-6));
    EXPECT_TRUE(after.at.isApprox(before.at, 1.0e-6));
}

TEST_F(TestNode3DEditorCamera, CtrlLeftDragOrbitsOnlyAfterCrossingDragThreshold) {
    FireMouseMoved(100, 100);
    editor_->UpdateCamera(1.0 / 60.0);
    const gobot::EditorSceneViewState before = editor_->GetSceneViewState();

    FireKeyPressed(gobot::KeyCode::LeftCtrl);
    FireMousePressed(gobot::MouseButton::Left);
    editor_->UpdateCamera(1.0 / 60.0);

    FireMouseMoved(103, 100);
    editor_->UpdateCamera(1.0 / 60.0);
    EXPECT_TRUE(editor_->GetSceneViewState().eye.isApprox(before.eye, 1.0e-6));
    EXPECT_FALSE(editor_->IsCtrlOrbitEngaged());

    // Crossing the 6 px threshold engages Ctrl-orbit cleanly on the same gesture.
    FireMouseMoved(112, 100);
    editor_->UpdateCamera(1.0 / 60.0);
    EXPECT_TRUE(editor_->IsCtrlOrbitEngaged());
    const gobot::EditorSceneViewState after_drag = editor_->GetSceneViewState();
    EXPECT_TRUE(after_drag.at.isApprox(before.at, CMP_EPSILON));
    EXPECT_FALSE(after_drag.eye.isApprox(before.eye, 1.0e-4));
    EXPECT_NEAR((after_drag.at - after_drag.eye).norm(), 1.0, CMP_EPSILON);

    FireMouseReleased(gobot::MouseButton::Left);
    FireKeyReleased(gobot::KeyCode::LeftCtrl);
    editor_->UpdateCamera(1.0 / 60.0);
    EXPECT_FALSE(editor_->IsCtrlOrbitEngaged());
}

TEST_F(TestNode3DEditorCamera, SceneViewStateRestoresFieldOfView) {
    EXPECT_DOUBLE_EQ(editor_->GetCamera3D()->GetFovy(), 50.0);
    EXPECT_DOUBLE_EQ(editor_->GetSceneViewState().fov_y, 50.0);
}

TEST_F(TestNode3DEditorCamera, GizmoModeTogglesBetweenLocalAndWorld) {
    EXPECT_EQ(editor_->GetGizmoMode(), gobot::Node3DEditor::GizmoMode::Local);
    editor_->SetGizmoMode(gobot::Node3DEditor::GizmoMode::World);
    EXPECT_EQ(editor_->GetGizmoMode(), gobot::Node3DEditor::GizmoMode::World);
    editor_->SetGizmoMode(gobot::Node3DEditor::GizmoMode::Local);
    EXPECT_EQ(editor_->GetGizmoMode(), gobot::Node3DEditor::GizmoMode::Local);
}

TEST_F(TestNode3DEditorCamera, FocusNodeFramesOffsetBoundsInNarrowViewport) {
    auto* tree = gobot::Object::New<gobot::SceneTree>();
    tree->Initialize();

    auto* parent = gobot::Object::New<gobot::Node3D>();
    parent->SetName("RigParent");
    parent->SetPosition({2.0, -1.0, 0.5});

    auto* child = gobot::Object::New<gobot::MeshInstance3D>();
    child->SetName("WidePanel");
    auto box = gobot::MakeRef<gobot::BoxMesh>();
    box->SetSize({10.0, 2.0, 2.0});
    child->SetMesh(box);
    child->SetPosition({3.0, 1.0, 0.5});
    parent->AddChild(child);
    tree->GetRoot()->AddChild(parent);

    // Narrow portrait viewport (aspect < 1) where horizontal FOV is tighter than vertical FOV.
    editor_->GetCamera3D()->SetPerspective(50.0, 0.05, 4000.0);
    editor_->GetCamera3D()->SetAspect(0.4);
    editor_->ApplySceneViewState({
            .eye = {5.0, -5.0, 1.0},
            .at = {5.0, 0.0, 1.0},
            .up = gobot::Vector3::UnitZ(),
            .fov_y = 50.0,
    });

    editor_->FocusNode(parent);

    gobot::Vector3 world_min = gobot::Vector3::Zero();
    gobot::Vector3 world_max = gobot::Vector3::Zero();
    ASSERT_TRUE(gobot::EditorViewportRenderer::ComputeNodeWorldBounds(parent, &world_min, &world_max));
    const gobot::Vector3 expected_center = (world_min + world_max) * 0.5;
    const gobot::EditorSceneViewState state = editor_->GetSceneViewState();
    EXPECT_TRUE(state.at.isApprox(expected_center, 1e-4));

    const gobot::Matrix4 view_proj =
            editor_->GetCamera3D()->GetProjectionMatrix() * editor_->GetCamera3D()->GetViewMatrix();
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                const gobot::Vector3 corner{
                        ix == 0 ? world_min.x() : world_max.x(),
                        iy == 0 ? world_min.y() : world_max.y(),
                        iz == 0 ? world_min.z() : world_max.z(),
                };
                const gobot::Vector4 clip =
                        view_proj * gobot::Vector4(corner.x(), corner.y(), corner.z(), 1.0);
                ASSERT_GT(clip.w(), 0.0);
                const gobot::Vector3 ndc = clip.head<3>() / clip.w();
                EXPECT_GE(ndc.x(), -1.0);
                EXPECT_LE(ndc.x(), 1.0);
                EXPECT_GE(ndc.y(), -1.0);
                EXPECT_LE(ndc.y(), 1.0);
                EXPECT_GE(ndc.z(), -1.0);
                EXPECT_LE(ndc.z(), 1.0);
            }
        }
    }

    tree->GetRoot()->RemoveChild(parent);
    gobot::Object::Delete(parent);
    tree->Finalize();
    gobot::Object::Delete(tree);
}

TEST_F(TestNode3DEditorCamera, GizmoDeltaPreservesFullRealTypePrecisionOnIdleAndEdit) {
    // High-precision transform whose sub-ULP float32 digits would be destroyed by a naive float32 round-trip.
    const gobot::RealType px = static_cast<gobot::RealType>(1.23456789012345);
    const gobot::RealType py = static_cast<gobot::RealType>(-2.98765432109876);
    const gobot::RealType pz = static_cast<gobot::RealType>(0.45678901234567);
    const gobot::Matrix3 rot =
            gobot::AngleAxis(static_cast<gobot::RealType>(0.37123456789012), gobot::Vector3::UnitZ())
                    .toRotationMatrix();
    const gobot::Vector3 scale(static_cast<gobot::RealType>(1.1234567890123),
                               static_cast<gobot::RealType>(2.2345678901234),
                               static_cast<gobot::RealType>(0.7654321098765));

    gobot::Matrix4 original = gobot::Matrix4::Identity();
    original.block<3, 3>(0, 0) = rot * scale.asDiagonal();
    original.block<3, 1>(0, 3) = gobot::Vector3(px, py, pz);

    auto to_f32 = [](const gobot::Matrix4& m, float (&out)[16]) {
        for (int i = 0; i < 16; ++i) {
            out[i] = static_cast<float>(m.data()[i]);
        }
    };

    float before_f32[16];
    float after_f32[16];
    float delta_f32[16];
    to_f32(original, before_f32);

    // 1. Idle frame (no manipulation): exact bit-for-bit identity preserved.
    to_f32(original, after_f32);
    to_f32(gobot::Matrix4::Identity(), delta_f32);
    const gobot::Matrix4 idle_result =
            gobot::Node3DEditor::ApplyGizmoDeltaToTransform(original, before_f32, after_f32, delta_f32);
    for (int i = 0; i < 16; ++i) {
        EXPECT_EQ(idle_result.data()[i], original.data()[i]);
    }

    // 2. Pure translation along +X by +0.25: rotation/scale and Y/Z stay bit-exact; X keeps f64 fractional digits.
    gobot::Matrix4 trans_delta = gobot::Matrix4::Identity();
    trans_delta(0, 3) = static_cast<gobot::RealType>(0.25);
    to_f32(trans_delta, delta_f32);
    to_f32(trans_delta * original, after_f32);
    const gobot::Matrix4 translated =
            gobot::Node3DEditor::ApplyGizmoDeltaToTransform(original, before_f32, after_f32, delta_f32);
    EXPECT_DOUBLE_EQ(static_cast<double>(translated(0, 3)),
                     static_cast<double>(px + static_cast<gobot::RealType>(0.25)));
    if constexpr (sizeof(gobot::RealType) == sizeof(double)) {
        // Confirm sub-float32 fractional digits survive the float32 gizmo boundary intact.
        EXPECT_NE(static_cast<double>(translated(0, 3)),
                  static_cast<double>(static_cast<float>(translated(0, 3))));
    }
    EXPECT_EQ(translated(1, 3), py);
    EXPECT_EQ(translated(2, 3), pz);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            EXPECT_EQ(translated(r, c), original(r, c));
        }
    }

    // 3. Pure local scale by (2.0, 1.0, 0.5): translation stays bit-exact, columns scale exactly.
    gobot::Matrix4 scale_delta = gobot::Matrix4::Identity();
    scale_delta(0, 0) = static_cast<gobot::RealType>(2.0);
    scale_delta(2, 2) = static_cast<gobot::RealType>(0.5);
    to_f32(scale_delta, delta_f32);
    to_f32(original * scale_delta, after_f32);
    const gobot::Matrix4 scaled =
            gobot::Node3DEditor::ApplyGizmoDeltaToTransform(original, before_f32, after_f32, delta_f32);
    EXPECT_EQ(scaled(0, 3), px);
    EXPECT_EQ(scaled(1, 3), py);
    EXPECT_EQ(scaled(2, 3), pz);
    const gobot::Matrix3 expected_scaled_linear =
            original.block<3, 3>(0, 0) * scale_delta.block<3, 3>(0, 0);
    const gobot::RealType scale_tol = (sizeof(gobot::RealType) == sizeof(double))
            ? static_cast<gobot::RealType>(1.0e-12)
            : static_cast<gobot::RealType>(1.0e-6);
    const bool scale_ok = scaled.block<3, 3>(0, 0).isApprox(expected_scaled_linear, scale_tol);
    EXPECT_TRUE(scale_ok);

    // 4. Pure rotation around world Y by 30 deg: pivot translation stays bit-exact (even with non-uniform scale).
    const gobot::Matrix3 rot_y =
            gobot::AngleAxis(static_cast<gobot::RealType>(Math_PI / 6.0), gobot::Vector3::UnitY()).toRotationMatrix();
    gobot::Matrix4 rot_delta = gobot::Matrix4::Identity();
    rot_delta.block<3, 3>(0, 0) = rot_y;
    rot_delta.block<3, 1>(0, 3) = original.block<3, 1>(0, 3) - rot_y * original.block<3, 1>(0, 3);
    to_f32(rot_delta, delta_f32);
    gobot::Matrix4 expected_rot = original;
    expected_rot.block<3, 3>(0, 0) = rot_y * original.block<3, 3>(0, 0);
    to_f32(expected_rot, after_f32);
    const gobot::Matrix4 rotated = gobot::Node3DEditor::ApplyGizmoDeltaToTransform(
            original, before_f32, after_f32, delta_f32, static_cast<uint32_t>(ImGuizmo::ROTATE));
    EXPECT_EQ(rotated(0, 3), px);
    EXPECT_EQ(rotated(1, 3), py);
    EXPECT_EQ(rotated(2, 3), pz);
    const bool rot_ok = rotated.block<3, 3>(0, 0).isApprox(
            expected_rot.block<3, 3>(0, 0), static_cast<gobot::RealType>(1.0e-5));
    EXPECT_TRUE(rot_ok);
}

TEST_F(TestNode3DEditorCamera, GizmoDeltaPreservesTinyRotationTinyScaleAndNonUniformLocalWorldRotations) {
    auto to_f32 = [](const gobot::Matrix4& m, float (&out)[16]) {
        for (int i = 0; i < 16; ++i) {
            out[i] = static_cast<float>(m.data()[i]);
        }
    };

    // 1. Tiny 1e-6 rad rotation at origin AND off-origin must NOT be swallowed by tolerance classification,
    //    under both explicit ImGuizmo::ROTATE and combined ImGuizmo::UNIVERSAL.
    {
        const double tiny_angle = 1.0e-6;
        const gobot::Matrix3 r_tiny =
                gobot::AngleAxis(static_cast<gobot::RealType>(tiny_angle), gobot::Vector3::UnitZ())
                        .toRotationMatrix();

        // 1a. Origin pivot (delta_translation == 0): previously swallowed as identity!
        const gobot::Matrix4 origin_mat = gobot::Matrix4::Identity();
        gobot::Matrix4 origin_after = origin_mat;
        origin_after.block<3, 3>(0, 0) = r_tiny;
        gobot::Matrix4 origin_delta = gobot::Matrix4::Identity();
        origin_delta.block<3, 3>(0, 0) = r_tiny;

        float before_f32[16];
        float after_f32[16];
        float delta_f32[16];
        to_f32(origin_mat, before_f32);
        to_f32(origin_after, after_f32);
        to_f32(origin_delta, delta_f32);

        for (uint32_t op : {static_cast<uint32_t>(ImGuizmo::ROTATE),
                            static_cast<uint32_t>(ImGuizmo::UNIVERSAL),
                            gobot::Node3DEditor::InvalidGuizmoOperation()}) {
            const gobot::Matrix4 res = gobot::Node3DEditor::ApplyGizmoDeltaToTransform(
                    origin_mat, before_f32, after_f32, delta_f32, op);
            EXPECT_NE(res(1, 0), origin_mat(1, 0)) << "op=" << op;
            EXPECT_NEAR(static_cast<double>(res(1, 0)), tiny_angle, 1.0e-7) << "op=" << op;
            EXPECT_NEAR(static_cast<double>(res(0, 1)), -tiny_angle, 1.0e-7) << "op=" << op;
            EXPECT_EQ(res(0, 3), static_cast<gobot::RealType>(0.0));
            EXPECT_EQ(res(1, 3), static_cast<gobot::RealType>(0.0));
            EXPECT_EQ(res(2, 3), static_cast<gobot::RealType>(0.0));
        }
    }

    // 2. Tiny (1 + 1e-6) scale delta must NOT be swallowed under SCALE, SCALEU, or UNIVERSAL.
    {
        const gobot::Vector3 pos(static_cast<gobot::RealType>(3.14159265358979),
                                 static_cast<gobot::RealType>(-2.71828182845904),
                                 static_cast<gobot::RealType>(1.61803398874989));
        const gobot::Matrix3 init_rot =
                gobot::AngleAxis(static_cast<gobot::RealType>(0.42), gobot::Vector3::UnitX()).toRotationMatrix();
        const gobot::Vector3 init_scale(static_cast<gobot::RealType>(1.5),
                                        static_cast<gobot::RealType>(3.0),
                                        static_cast<gobot::RealType>(0.4));
        gobot::Matrix4 original = gobot::Matrix4::Identity();
        original.block<3, 3>(0, 0) = init_rot * init_scale.asDiagonal();
        original.block<3, 1>(0, 3) = pos;

        const float tiny_s = 1.0f + 1.0e-6f;
        gobot::Matrix4 scale_delta = gobot::Matrix4::Identity();
        scale_delta(0, 0) = static_cast<gobot::RealType>(tiny_s);
        gobot::Matrix4 expected = original;
        expected.block<3, 3>(0, 0) = original.block<3, 3>(0, 0) * scale_delta.block<3, 3>(0, 0);

        float before_f32[16];
        float after_f32[16];
        float delta_f32[16];
        to_f32(original, before_f32);
        to_f32(expected, after_f32);
        to_f32(scale_delta, delta_f32);

        for (uint32_t op : {static_cast<uint32_t>(ImGuizmo::SCALE),
                            static_cast<uint32_t>(ImGuizmo::SCALEU),
                            static_cast<uint32_t>(ImGuizmo::UNIVERSAL),
                            gobot::Node3DEditor::InvalidGuizmoOperation()}) {
            const gobot::Matrix4 res = gobot::Node3DEditor::ApplyGizmoDeltaToTransform(
                    original, before_f32, after_f32, delta_f32, op);
            const double col0_before = static_cast<double>(original.block<3, 1>(0, 0).norm());
            const double col0_after = static_cast<double>(res.block<3, 1>(0, 0).norm());
            EXPECT_GT(col0_after, col0_before) << "op=" << op;
            EXPECT_NEAR(col0_after / col0_before, static_cast<double>(tiny_s), 5.0e-7) << "op=" << op;
            // Untouched axes and translation remain bit-exact!
            EXPECT_EQ(res(0, 3), pos.x());
            EXPECT_EQ(res(1, 3), pos.y());
            EXPECT_EQ(res(2, 3), pos.z());
            EXPECT_NEAR(static_cast<double>(res.block<3, 1>(0, 1).norm()), 3.0, 1.0e-6);
            EXPECT_NEAR(static_cast<double>(res.block<3, 1>(0, 2).norm()), 0.4, 1.0e-6);
        }
    }

    // 3. Non-uniform scale + LOCAL rotation: preserves exact non-uniform column scales with zero shear
    //    and exact R * R_local * S semantics (matching ImGuizmo::HandleRotation LOCAL formula).
    {
        const gobot::Vector3 pos(static_cast<gobot::RealType>(1.23456789012345),
                                 static_cast<gobot::RealType>(-2.98765432109876),
                                 static_cast<gobot::RealType>(0.45678901234567));
        const gobot::Matrix3 r_init =
                (gobot::AngleAxis(static_cast<gobot::RealType>(0.61), gobot::Vector3::UnitZ()) *
                 gobot::AngleAxis(static_cast<gobot::RealType>(-0.33), gobot::Vector3::UnitY()))
                        .toRotationMatrix();
        const gobot::Vector3 non_uniform_scale(static_cast<gobot::RealType>(1.5),
                                               static_cast<gobot::RealType>(3.0),
                                               static_cast<gobot::RealType>(0.4));
        gobot::Matrix4 original = gobot::Matrix4::Identity();
        original.block<3, 3>(0, 0) = r_init * non_uniform_scale.asDiagonal();
        original.block<3, 1>(0, 3) = pos;

        // Rotate about the object's LOCAL X axis by 25 deg -> ImGuizmo emits:
        //   after = [R * R_loc * S, pos; 0, 1]
        //   delta = [R * R_loc * R^T, pos - (R * R_loc * R^T) * pos; 0, 1]
        const gobot::Matrix3 r_local =
                gobot::AngleAxis(static_cast<gobot::RealType>(25.0 * Math_PI / 180.0), gobot::Vector3::UnitX())
                        .toRotationMatrix();
        const gobot::Matrix3 r_world = r_init * r_local * r_init.transpose();
        gobot::Matrix4 delta_mat = gobot::Matrix4::Identity();
        delta_mat.block<3, 3>(0, 0) = r_world;
        delta_mat.block<3, 1>(0, 3) = pos - r_world * pos;

        gobot::Matrix4 expected = original;
        expected.block<3, 3>(0, 0) = r_init * r_local * non_uniform_scale.asDiagonal();

        float before_f32[16];
        float after_f32[16];
        float delta_f32[16];
        to_f32(original, before_f32);
        to_f32(expected, after_f32);
        to_f32(delta_mat, delta_f32);

        for (uint32_t op : {static_cast<uint32_t>(ImGuizmo::ROTATE),
                            static_cast<uint32_t>(ImGuizmo::UNIVERSAL)}) {
            const gobot::Matrix4 res = gobot::Node3DEditor::ApplyGizmoDeltaToTransform(
                    original, before_f32, after_f32, delta_f32, op);
            // Pivot translation stays bit-exact.
            EXPECT_EQ(res(0, 3), pos.x());
            EXPECT_EQ(res(1, 3), pos.y());
            EXPECT_EQ(res(2, 3), pos.z());
            // Exact non-uniform scale magnitudes preserved without shear.
            const gobot::Vector3 c0 = res.block<3, 1>(0, 0);
            const gobot::Vector3 c1 = res.block<3, 1>(0, 1);
            const gobot::Vector3 c2 = res.block<3, 1>(0, 2);
            const double scale_tol = (sizeof(gobot::RealType) == sizeof(double)) ? 1.0e-12 : 1.0e-5;
            EXPECT_NEAR(static_cast<double>(c0.norm()), 1.5, scale_tol);
            EXPECT_NEAR(static_cast<double>(c1.norm()), 3.0, scale_tol);
            EXPECT_NEAR(static_cast<double>(c2.norm()), 0.4, scale_tol);
            EXPECT_NEAR(static_cast<double>(c0.normalized().dot(c1.normalized())), 0.0, scale_tol);
            EXPECT_NEAR(static_cast<double>(c1.normalized().dot(c2.normalized())), 0.0, scale_tol);
            EXPECT_NEAR(static_cast<double>(c2.normalized().dot(c0.normalized())), 0.0, scale_tol);
            const bool local_rot_ok = res.block<3, 3>(0, 0).isApprox(
                    expected.block<3, 3>(0, 0), static_cast<gobot::RealType>(1.0e-5));
            EXPECT_TRUE(local_rot_ok);
        }
    }

    // 4. Off-origin WORLD rotation (both large 40 deg and tiny 1e-6 rad at large offset) must NOT cause
    //    any position drift (even though delta_translation = pos - R_world * pos is non-zero!).
    {
        const gobot::Vector3 far_pos(static_cast<gobot::RealType>(10.5123456789012),
                                     static_cast<gobot::RealType>(-25.2598765432109),
                                     static_cast<gobot::RealType>(7.7511223344556));
        const gobot::Matrix3 r_init =
                gobot::AngleAxis(static_cast<gobot::RealType>(0.29), gobot::Vector3::UnitX()).toRotationMatrix();
        const gobot::Vector3 non_uniform_scale(static_cast<gobot::RealType>(1.5),
                                               static_cast<gobot::RealType>(3.0),
                                               static_cast<gobot::RealType>(0.4));
        gobot::Matrix4 original = gobot::Matrix4::Identity();
        original.block<3, 3>(0, 0) = r_init * non_uniform_scale.asDiagonal();
        original.block<3, 1>(0, 3) = far_pos;

        for (double angle_rad : {40.0 * Math_PI / 180.0, 1.0e-6}) {
            const gobot::Matrix3 r_world =
                    gobot::AngleAxis(static_cast<gobot::RealType>(angle_rad), gobot::Vector3::UnitY())
                            .toRotationMatrix();
            gobot::Matrix4 delta_mat = gobot::Matrix4::Identity();
            delta_mat.block<3, 3>(0, 0) = r_world;
            delta_mat.block<3, 1>(0, 3) = far_pos - r_world * far_pos;

            gobot::Matrix4 expected = original;
            expected.block<3, 3>(0, 0) = r_world * original.block<3, 3>(0, 0);

            float before_f32[16];
            float after_f32[16];
            float delta_f32[16];
            to_f32(original, before_f32);
            to_f32(expected, after_f32);
            to_f32(delta_mat, delta_f32);

            for (uint32_t op : {static_cast<uint32_t>(ImGuizmo::ROTATE),
                                static_cast<uint32_t>(ImGuizmo::UNIVERSAL)}) {
                const gobot::Matrix4 res = gobot::Node3DEditor::ApplyGizmoDeltaToTransform(
                        original, before_f32, after_f32, delta_f32, op);
                // Zero position drift (bit-exact pivot preservation)!
                EXPECT_EQ(res(0, 3), far_pos.x()) << "angle=" << angle_rad << " op=" << op;
                EXPECT_EQ(res(1, 3), far_pos.y()) << "angle=" << angle_rad << " op=" << op;
                EXPECT_EQ(res(2, 3), far_pos.z()) << "angle=" << angle_rad << " op=" << op;
                // Orientation actually updated even at 1e-6 rad (never dropped or turned into translation).
                const gobot::Matrix3 delta_applied =
                        res.block<3, 3>(0, 0) * original.block<3, 3>(0, 0).inverse();
                const Eigen::Vector3d skew_vec(
                        0.5 * (static_cast<double>(delta_applied(2, 1)) - static_cast<double>(delta_applied(1, 2))),
                        0.5 * (static_cast<double>(delta_applied(0, 2)) - static_cast<double>(delta_applied(2, 0))),
                        0.5 * (static_cast<double>(delta_applied(1, 0)) - static_cast<double>(delta_applied(0, 1))));
                const double cos_theta = 0.5 * (static_cast<double>(delta_applied.trace()) - 1.0);
                const double applied_angle = std::atan2(skew_vec.norm(), cos_theta);
                EXPECT_NEAR(applied_angle, angle_rad, 2.0e-7) << "angle=" << angle_rad << " op=" << op;
            }
        }
    }
}

TEST_F(TestNode3DEditorCamera, IdleOnImGuizmoFramesDoNotQuantizeCameraOrNodeTransform) {
    // Exercise live ImGuizmo::Manipulate + ImGuizmo::ViewManipulate across idle frames
    // and assert bit-exact preservation of high-precision transforms and camera view.
    gobot::Object::Delete(editor_);
    editor_ = nullptr;

    auto* engine = gobot::Object::New<gobot::Engine>();
    auto* project_settings = gobot::Object::New<gobot::ProjectSettings>();
    auto* physics_server = gobot::Object::New<gobot::PhysicsServer>();
    auto* simulation_server = gobot::Object::New<gobot::SimulationServer>();
    simulation_server->SetAsyncSteppingEnabled(false);

    auto* tree = gobot::Object::New<gobot::SceneTree>();
    tree->Initialize();

    auto* ed = gobot::Object::New<gobot::Editor>(nullptr);
    tree->GetRoot()->AddChild(ed);
    ASSERT_TRUE(ed->NewEditedScene());
    auto* root = ed->GetEditedSceneRoot();
    ASSERT_NE(root, nullptr);

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1280.0f, 720.0f);
    io.DeltaTime = 1.0f / 60.0f;
    unsigned char* pixels = nullptr;
    int font_w = 0, font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &font_w, &font_h);

    auto* target = gobot::Object::New<gobot::Node3D>();
    target->SetName("HighPrecisionTarget");
    const gobot::Vector3 precise_pos(
            static_cast<gobot::RealType>(1.23456789012345),
            static_cast<gobot::RealType>(-2.98765432109876),
            static_cast<gobot::RealType>(0.45678901234567));
    const gobot::Quaternion precise_rot(
            gobot::AngleAxis(static_cast<gobot::RealType>(0.37123456789012), gobot::Vector3::UnitZ()));
    target->SetPosition(precise_pos);
    target->SetQuaternion(precise_rot);
    root->AddChild(target);
    ed->SetSelected(target);

    gobot::Node3DEditor* n3d = ed->GetNode3dEditor();
    ASSERT_NE(n3d, nullptr);
    n3d->ApplySceneViewState({
            .eye = {static_cast<gobot::RealType>(4.1234567890123),
                    static_cast<gobot::RealType>(-3.9876543210987),
                    static_cast<gobot::RealType>(2.4567890123456)},
            .at = precise_pos,
            .up = gobot::Vector3::UnitZ(),
            .fov_y = static_cast<gobot::RealType>(50.0),
    });

    const gobot::Matrix4 node_before = target->GetGlobalTransform().matrix();
    const gobot::Matrix4 cam_view_before = n3d->GetCamera3D()->GetViewMatrix();

    const uint32_t ops[] = {ImGuizmo::TRANSLATE, ImGuizmo::ROTATE, ImGuizmo::SCALE, ImGuizmo::UNIVERSAL};
    const gobot::Node3DEditor::GizmoMode modes[] = {
            gobot::Node3DEditor::GizmoMode::Local,
            gobot::Node3DEditor::GizmoMode::World,
    };
    // Run consecutive idle ImGui frames across all operations and both Local/World modes.
    for (int round = 0; round < 3; ++round) {
        for (gobot::Node3DEditor::GizmoMode mode : modes) {
            n3d->SetGizmoMode(mode);
            for (uint32_t op : ops) {
                n3d->SetImGuizmoOperation(op);
                ImGui::NewFrame();
                ImGuizmo::BeginFrame();
                ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
                ImGui::SetNextWindowSize(ImVec2(1280.0f, 720.0f));
                ImGui::Begin("IdleGizmoViewport");
                ImGuizmo::SetRect(0.0f, 0.0f, 1280.0f, 720.0f);
                n3d->OnImGuizmo();
                ImGui::End();
                ImGui::EndFrame();
            }
        }
    }

    const gobot::Matrix4 node_after = target->GetGlobalTransform().matrix();
    const gobot::Matrix4 cam_view_after = n3d->GetCamera3D()->GetViewMatrix();
    for (int i = 0; i < 16; ++i) {
        EXPECT_EQ(node_after.data()[i], node_before.data()[i]);
        EXPECT_EQ(cam_view_after.data()[i], cam_view_before.data()[i]);
    }
    EXPECT_FALSE(ed->GetEngineContext()->CanUndoSceneCommand());

    tree->Finalize();
    gobot::Object::Delete(tree);
    gobot::Object::Delete(simulation_server);
    gobot::Object::Delete(physics_server);
    gobot::Object::Delete(project_settings);
    gobot::Object::Delete(engine);
}

} // namespace
