/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <memory>

#include <gobot/core/events/event.hpp>
#include <gobot/core/events/key_event.hpp>
#include <gobot/core/events/mouse_event.hpp>
#include <gobot/core/os/input.hpp>
#include <gobot/editor/editor_viewport_renderer.hpp>
#include <gobot/editor/node3d_editor.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/scene/window.hpp>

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
        gobot::Object::Delete(editor_);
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
    auto* tree = gobot::Object::New<gobot::SceneTree>(false);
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

} // namespace
