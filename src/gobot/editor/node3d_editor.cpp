/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-28
 * SPDX-License-Identifier: Apache-2.0
 */


#include "gobot/editor/node3d_editor.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/editor_viewport_renderer.hpp"
#include "gobot/editor/ik_ghost_session.hpp"
#include "gobot/editor/imgui/scene_view_3d_panel.hpp"
#include "gobot/error_macros.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/core/os/os.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/plane_shape_3d.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/terrain_3d.hpp"
#include "gobot/log.hpp"
#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_extension/gizmos/ImGuizmo.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <optional>

namespace gobot {

Node3DEditor* Node3DEditor::s_singleton = nullptr;

namespace {

Robot3D* FindRobotAncestor(Node* node) {
    return Robot3D::FindOwningRobot(node);
}

bool IsLockedByRobotMotionMode(Node* selected) {
    if (selected != nullptr &&
        (!selected->CanEditProperty("position") ||
         !selected->CanEditProperty("rotation_degrees") ||
         !selected->CanEditProperty("scale"))) {
        return true;
    }
    auto* robot = FindRobotAncestor(selected);
    return robot && robot != selected && robot->GetMode() == RobotMode::Motion;
}

bool ImGuiBlocksViewportInput() {
    ImGuiContext* context = ImGui::GetCurrentContext();
    if (context == nullptr) {
        return false;
    }

    return ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
}

bool IsFiniteVector(const Vector3& vector) {
    return std::isfinite(vector.x()) && std::isfinite(vector.y()) && std::isfinite(vector.z());
}

std::string ToLowerAsciiCopy(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool IsLikelyGroundOrTerrainNode(const Node* node) {
    if (node == nullptr) {
        return true;
    }
    if (Object::PointerCastTo<const Terrain3D>(node) != nullptr) {
        return true;
    }
    if (const auto* col = Object::PointerCastTo<const CollisionShape3D>(node)) {
        if (col->GetShape().IsValid() &&
            Object::PointerCastTo<const PlaneShape3D>(col->GetShape().Get()) != nullptr) {
            return true;
        }
    }
    const std::string lower = ToLowerAsciiCopy(node->GetName());
    if (lower == "ground" || lower == "floor" || lower == "terrain" ||
        lower == "terrain_world" || lower == "ground_plane" ||
        lower.find("terrain") != std::string::npos ||
        lower.find("heightfield") != std::string::npos ||
        lower.find("ground_plane") != std::string::npos) {
        return true;
    }
    return false;
}

bool IsLargeFlatBackdropBounds(const Vector3& min_pt, const Vector3& max_pt) {
    const Vector3 ext = max_pt - min_pt;
    const RealType horiz = std::max(ext.x(), ext.y());
    const RealType height = std::max(static_cast<RealType>(0.0), ext.z());
    if (horiz >= static_cast<RealType>(16.0) &&
        height <= std::max(static_cast<RealType>(0.5), horiz * static_cast<RealType>(0.08))) {
        return true;
    }
    if (horiz >= static_cast<RealType>(40.0)) {
        return true;
    }
    return false;
}

void ExpandBounds(bool* has_bounds,
                  Vector3* acc_min,
                  Vector3* acc_max,
                  const Vector3& bmin,
                  const Vector3& bmax) {
    if (!IsFiniteVector(bmin) || !IsFiniteVector(bmax)) {
        return;
    }
    if (!(*has_bounds)) {
        *acc_min = bmin;
        *acc_max = bmax;
        *has_bounds = true;
    } else {
        *acc_min = acc_min->cwiseMin(bmin);
        *acc_max = acc_max->cwiseMax(bmax);
    }
}

void CollectTopLevelRobots(const Node* node, std::vector<const Robot3D*>* out_robots) {
    if (node == nullptr || out_robots == nullptr) {
        return;
    }
    if (const auto* robot = Object::PointerCastTo<const Robot3D>(node)) {
        out_robots->push_back(robot);
        return; // ComputeNodeWorldBounds(robot) already covers mounted sub-robots/tools.
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectTopLevelRobots(node->GetChild(static_cast<int>(i)), out_robots);
    }
}

void CollectCompactNonTerrainBounds(const Node* node,
                                    bool* has_bounds,
                                    Vector3* acc_min,
                                    Vector3* acc_max) {
    if (node == nullptr || IsLikelyGroundOrTerrainNode(node)) {
        return;
    }
    if (const auto* mesh = Object::PointerCastTo<const MeshInstance3D>(node)) {
        Vector3 bmin = Vector3::Zero();
        Vector3 bmax = Vector3::Zero();
        if (EditorViewportRenderer::ComputeNodeWorldBounds(mesh, &bmin, &bmax) &&
            !IsLargeFlatBackdropBounds(bmin, bmax)) {
            ExpandBounds(has_bounds, acc_min, acc_max, bmin, bmax);
        }
        return;
    }
    if (const auto* rb = Object::PointerCastTo<const RigidBody3D>(node)) {
        Vector3 bmin = Vector3::Zero();
        Vector3 bmax = Vector3::Zero();
        if (EditorViewportRenderer::ComputeNodeWorldBounds(rb, &bmin, &bmax) &&
            !IsLargeFlatBackdropBounds(bmin, bmax)) {
            ExpandBounds(has_bounds, acc_min, acc_max, bmin, bmax);
        }
        return;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectCompactNonTerrainBounds(node->GetChild(static_cast<int>(i)),
                                       has_bounds, acc_min, acc_max);
    }
}

void CopyMatrix4ToFloatArray(const Matrix4& src, float (&dst)[16]) {
    const RealType* data = src.data();
    for (int i = 0; i < 16; ++i) {
        dst[i] = static_cast<float>(data[i]);
    }
}

Matrix4 FloatArrayToMatrix4(const float (&src)[16]) {
    Matrix4 dst = Matrix4::Identity();
    RealType* data = dst.data();
    for (int i = 0; i < 16; ++i) {
        data[i] = static_cast<RealType>(src[i]);
    }
    return dst;
}

bool FloatArraysApproxEqual(const float (&a)[16], const float (&b)[16], float eps) {
    for (int i = 0; i < 16; ++i) {
        if (std::abs(a[i] - b[i]) > eps) {
            return false;
        }
    }
    return true;
}

bool ManipulateTransformPreservingPrecision(const Matrix4& view,
                                            const Matrix4& projection,
                                            ImGuizmo::OPERATION operation,
                                            ImGuizmo::MODE mode,
                                            const Matrix4& original_matrix,
                                            const float* snap,
                                            Matrix4* out_matrix) {
    float view_f32[16];
    float proj_f32[16];
    float object_f32[16];
    float object_before_f32[16];
    float delta_f32[16];
    CopyMatrix4ToFloatArray(view, view_f32);
    CopyMatrix4ToFloatArray(projection, proj_f32);
    CopyMatrix4ToFloatArray(original_matrix, object_f32);
    std::memcpy(object_before_f32, object_f32, sizeof(object_f32));
    CopyMatrix4ToFloatArray(Matrix4::Identity(), delta_f32);

    static constexpr float kIdentityF32[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
    };
    const bool changed = ImGuizmo::Manipulate(
            view_f32, proj_f32, operation, mode, object_f32, delta_f32, snap);
    if (!changed) {
        return false;
    }
    if (FloatArraysApproxEqual(object_f32, object_before_f32, 0.0f) &&
        FloatArraysApproxEqual(delta_f32, kIdentityF32, 0.0f)) {
        return false;
    }
    const Matrix4 updated = Node3DEditor::ApplyGizmoDeltaToTransform(
            original_matrix,
            object_before_f32,
            object_f32,
            delta_f32,
            static_cast<uint32_t>(operation));
    if (updated == original_matrix) {
        return false;
    }
    if (out_matrix != nullptr) {
        *out_matrix = updated;
    }
    return true;
}

}

Node3DEditor::Node3DEditor() {
    s_singleton = this;
    imguizmo_operation_ = ImGuizmo::TRANSLATE;
    SetName("Node3DEditor");
    camera3d_ = Object::New<Camera3D>();
    camera3d_->SetName("EditorCamera");
    AddChild(camera3d_);
    ResetCamera();
    scene_view3d_panel_ = Object::New<SceneView3DPanel>();
    AddChild(scene_view3d_panel_);
}

void Node3DEditor::ResetCamera() {
    mouse_position_last_.x() = 0;
    mouse_position_last_.y() = 0;
    mouse_position_now_.x() = 0;
    mouse_position_now_.y() = 0;

    mouse_down_ = false;
    prev_left_mouse_down_ = false;
    ctrl_orbit_gesture_active_ = false;
    ctrl_orbit_started_with_press_ = false;
    ctrl_orbit_engaged_ = false;
    ctrl_orbit_press_seq_ = 0;
    ctrl_orbit_anchor_pos_ = Vector2i::Zero();
    fly_speed_ = 3.0f;
    zoom_pivot_ = Vector3::Zero();
    zoom_pivot_valid_ = false;

    camera3d_->SetFovy(75.0);
    SetCameraOrbit({8.0f, 8.0f, 6.0f}, {0.0f, 0.0f, 0.0f}, Vector3::UnitZ());
}

bool Node3DEditor::ComputeDefaultSceneSubjectBounds(const Node* scene_root,
                                                    Vector3* out_min,
                                                    Vector3* out_max) {
    if (scene_root == nullptr || out_min == nullptr || out_max == nullptr) {
        return false;
    }

    // Pass 1: Frame all top-level Robot3D assemblies (ignoring ground/terrain completely).
    std::vector<const Robot3D*> robots;
    CollectTopLevelRobots(scene_root, &robots);
    bool has_bounds = false;
    Vector3 world_min = Vector3::Zero();
    Vector3 world_max = Vector3::Zero();
    for (const Robot3D* robot : robots) {
        Vector3 rmin = Vector3::Zero();
        Vector3 rmax = Vector3::Zero();
        if (EditorViewportRenderer::ComputeNodeWorldBounds(robot, &rmin, &rmax)) {
            ExpandBounds(&has_bounds, &world_min, &world_max, rmin, rmax);
        }
    }

    // Pass 2: If no Robot3D exists, frame compact non-ground/non-terrain scene subjects.
    if (!has_bounds) {
        CollectCompactNonTerrainBounds(scene_root, &has_bounds, &world_min, &world_max);
    }

    if (!has_bounds || !IsFiniteVector(world_min) || !IsFiniteVector(world_max)) {
        return false;
    }
    const RealType radius = (world_max - world_min).norm() * static_cast<RealType>(0.5);
    if (!std::isfinite(radius) || radius <= static_cast<RealType>(1e-4) ||
        radius > static_cast<RealType>(500.0)) {
        return false;
    }
    *out_min = world_min;
    *out_max = world_max;
    return true;
}

bool Node3DEditor::FrameDefaultSceneSubject(const Node* scene_root) {
    if (camera3d_ == nullptr || scene_root == nullptr) {
        return false;
    }
    Vector3 world_min = Vector3::Zero();
    Vector3 world_max = Vector3::Zero();
    if (!ComputeDefaultSceneSubjectBounds(scene_root, &world_min, &world_max)) {
        return false;
    }

    const Vector3 center = (world_min + world_max) * static_cast<RealType>(0.5);
    const Vector3 extents = world_max - world_min;
    const RealType radius = extents.norm() * static_cast<RealType>(0.5);

    constexpr RealType kDefaultHeroFovDeg = 45.0;
    constexpr RealType kDegToRad = Math_PI / 180.0;
    const RealType half_vfov = kDefaultHeroFovDeg * kDegToRad * static_cast<RealType>(0.5);
    const RealType aspect = std::clamp(camera3d_->GetAspect(),
                                       static_cast<RealType>(0.75),
                                       static_cast<RealType>(2.5));
    const RealType half_hfov = std::atan(std::tan(half_vfov) * aspect);

    // Target ~56-58% vertical viewport fill with gentle top headroom clear of wrapped 2-row toolbars.
    const RealType half_h = std::max(extents.z() * static_cast<RealType>(0.5),
                                     radius * static_cast<RealType>(0.62));
    const RealType horiz_radius =
            std::hypot(extents.x(), extents.y()) * static_cast<RealType>(0.5);
    const RealType half_w = std::max(horiz_radius, radius * static_cast<RealType>(0.62));
    const RealType fit_v = (half_h / std::max(std::tan(half_vfov), static_cast<RealType>(1e-3))) *
                           static_cast<RealType>(1.72);
    const RealType fit_h = (half_w / std::max(std::tan(half_hfov), static_cast<RealType>(1e-3))) *
                           static_cast<RealType>(1.55);
    const RealType near_guard = radius + camera3d_->GetNear() * static_cast<RealType>(4.0);
    const RealType dist = std::max({static_cast<RealType>(0.6), fit_v, fit_h, near_guard});

    // Studio front-right 3/4 hero angle (+X forward, +Z up) so humanoids/arms face the camera.
    Vector3 dir_from_target(static_cast<RealType>(0.72),
                            static_cast<RealType>(-0.58),
                            static_cast<RealType>(0.38));
    dir_from_target.normalize();
    const Vector3 look_target(center.x(),
                              center.y(),
                              center.z() + extents.z() * static_cast<RealType>(0.04));
    const Vector3 eye = look_target + dir_from_target * dist;
    if (!IsFiniteVector(eye) || !IsFiniteVector(look_target)) {
        return false;
    }

    mouse_down_ = false;
    prev_left_mouse_down_ = false;
    ctrl_orbit_gesture_active_ = false;
    ctrl_orbit_started_with_press_ = false;
    ctrl_orbit_engaged_ = false;
    zoom_pivot_ = center;
    zoom_pivot_valid_ = true;
    camera3d_->SetFovy(kDefaultHeroFovDeg);
    SetCameraOrbit(eye, look_target, Vector3::UnitZ());
    return true;
}

EditorSceneViewState Node3DEditor::GetSceneViewState() const {
    if (camera3d_ == nullptr) {
        return {};
    }
    return EditorSceneViewState{
            .eye = camera3d_->GetViewMatrixEye(),
            .at = camera3d_->GetViewMatrixAt(),
            .up = camera3d_->GetViewMatrixUp(),
            .fov_y = camera3d_->GetFovy(),
    };
}

void Node3DEditor::ApplySceneViewState(const EditorSceneViewState& state) {
    const Vector3 view_direction = state.at - state.eye;
    if (!IsFiniteVector(state.eye) || !IsFiniteVector(state.at) ||
        !IsFiniteVector(state.up) || view_direction.isZero(CMP_EPSILON) ||
        state.up.isZero(CMP_EPSILON) || !std::isfinite(state.fov_y) ||
        state.fov_y <= 0.0 || state.fov_y >= 180.0) {
        ResetCamera();
        return;
    }

    Vector3 up = state.up.normalized();
    if (std::abs(view_direction.normalized().dot(up)) > 1.0 - CMP_EPSILON) {
        up = Vector3::UnitZ();
        if (std::abs(view_direction.normalized().dot(up)) > 1.0 - CMP_EPSILON) {
            up = Vector3::UnitY();
        }
    }

    camera3d_->SetFovy(state.fov_y);
    SetCameraOrbit(state.eye, state.at, up);
}


Node3DEditor::~Node3DEditor() {
    s_singleton = nullptr;
}


Node3DEditor* Node3DEditor::GetInstance() {
    ERR_FAIL_COND_V_MSG(s_singleton == nullptr, nullptr, "Must call this after initialize Node3DEditor");
    return s_singleton;
}

void Node3DEditor::NotificationCallBack(NotificationType notification) {
    switch (notification) {
        case NotificationType::PreDelete: {
            scene_view3d_panel_ = nullptr;
            camera3d_ = nullptr;
            break;
        }
        case NotificationType::Process: {
            auto delta = GetProcessDeltaTime();

            if (update_camera_) {
                UpdateCamera(delta);
            }
            break;
        }
        default:
            break;
    }
}

void Node3DEditor::SetNeedUpdateCamera(bool update_camera) {
    // If we are editing camera, let the editing finish itself.
    if (!editing_) {
        // Reset mouse scroll offset if we prepare to update camera
        if (!update_camera_ && update_camera) {
            Input::GetInstance()->SetScrollOffset(0.0);
        }
        update_camera_ = update_camera;
    }
}

void Node3DEditor::SetBlockCameraInput(bool block_camera_input) {
    block_camera_input_ = block_camera_input;
}

void Node3DEditor::SetViewportZoomPivot(const Vector3& pivot, bool valid) {
    zoom_pivot_ = pivot;
    zoom_pivot_valid_ = valid && IsFiniteVector(pivot);
}

void Node3DEditor::ClearInteractionState(EngineContext* context) {
    editing_ = false;
    block_camera_input_ = false;
    zoom_pivot_ = Vector3::Zero();
    zoom_pivot_valid_ = false;
    if (gizmo_drag_tx_.IsTransactionActive() || gizmo_drag_tx_.IsGestureCancelled()) {
        if (context != nullptr && !context->IsScenePlayActive()) {
            gizmo_drag_tx_.CommitAndReset(context);
        } else {
            gizmo_drag_tx_.Abandon();
        }
    }
    if (scene_view3d_panel_ != nullptr) {
        scene_view3d_panel_->ClearInteractionState();
    }
}

void Node3DEditor::FocusNode(const Node3D* node) {
    if (node == nullptr || camera3d_ == nullptr || !node->IsInsideTree()) {
        return;
    }

    Vector3 at = node->GetGlobalPosition();
    float target_distance = std::max(distance_, 0.5f);

    Vector3 world_min = Vector3::Zero();
    Vector3 world_max = Vector3::Zero();
    if (EditorViewportRenderer::ComputeNodeWorldBounds(node, &world_min, &world_max)) {
        at = (world_min + world_max) * 0.5;
        const RealType radius = (world_max - world_min).norm() * 0.5;
        if (std::isfinite(radius) && radius > CMP_EPSILON) {
            constexpr RealType kDegToRad = Math_PI / 180.0;
            constexpr RealType kPadding = 1.15;
            const RealType fovy_deg = std::clamp(camera3d_->GetFovy(), static_cast<RealType>(1.0), static_cast<RealType>(175.0));
            const RealType half_vfov = fovy_deg * kDegToRad * 0.5;
            const RealType aspect = std::max(camera3d_->GetAspect(), static_cast<RealType>(0.05));
            const RealType half_hfov = std::atan(std::tan(half_vfov) * aspect);
            const RealType limiting_half_fov = std::min(half_vfov, half_hfov);
            const RealType sin_half_fov = std::max(std::sin(limiting_half_fov), static_cast<RealType>(1e-3));
            const RealType fit_distance = (radius / sin_half_fov) * kPadding;
            const RealType near_guard = radius + camera3d_->GetNear() * 2.0;
            target_distance = static_cast<float>(std::max({static_cast<RealType>(0.25), fit_distance, near_guard}));
        }
    }

    if (!IsFiniteVector(at)) {
        return;
    }

    Vector3 direction = camera3d_->GetViewMatrixAt() - camera3d_->GetViewMatrixEye();
    if (direction.squaredNorm() <= CMP_EPSILON2) {
        direction = Vector3{-1.0, -1.0, -0.75};
    }
    direction.normalize();

    Vector3 up = camera3d_->GetViewMatrixUp();
    if (!IsFiniteVector(up) || up.squaredNorm() <= CMP_EPSILON2 ||
        std::abs(up.normalized().dot(direction)) > 1.0 - CMP_EPSILON) {
        up = Vector3::UnitZ();
    } else {
        up.normalize();
    }

    const Vector3 eye = at - direction * target_distance;
    SetCameraOrbit(eye, at, up);
}

void Node3DEditor::UpdateCamera(double delta_time) {
    auto* input = Input::GetInstance();
    if (block_camera_input_ || ImGuiBlocksViewportInput()) {
        mouse_down_ = false;
        prev_left_mouse_down_ = false;
        ctrl_orbit_gesture_active_ = false;
        ctrl_orbit_started_with_press_ = false;
        ctrl_orbit_engaged_ = false;
        editing_ = false;
        mouse_position_last_ = input->GetMousePosition();
        input->SetScrollOffset(0.0);
        return;
    }

    const float scroll_offset = input->GetScrollOffset();
    input->SetScrollOffset(0.0);

    const bool left_mouse_down = input->GetMouseClickedState(MouseButton::Left) == MouseClickedState::SingleClicked;
    const bool middle_mouse_down = input->GetMouseClickedState(MouseButton::Middle) == MouseClickedState::SingleClicked;
    const bool right_mouse_down = input->GetMouseClickedState(MouseButton::Right) == MouseClickedState::SingleClicked;
    const bool shift_down = input->GetKeyHeld(KeyCode::LeftShift) ||
                            input->GetKeyHeld(KeyCode::RightShift);
    const bool ctrl_down = input->GetKeyHeld(KeyCode::LeftCtrl) ||
                           input->GetKeyHeld(KeyCode::RightCtrl);
    const bool alt_down = input->GetKeyHeld(KeyCode::LeftAlt) ||
                          input->GetKeyHeld(KeyCode::RightAlt);
    const bool gizmo_captures_mouse = ImGui::GetCurrentContext() != nullptr &&
                                      (ImGuizmo::IsUsing() || ImGuizmo::IsOver());

    const Vector2i mouse_pos_now = input->GetMousePosition();
    const bool raw_ctrl_orbit_down =
            left_mouse_down && ctrl_down && !alt_down && !gizmo_captures_mouse;
    const bool raw_alt_orbit_down =
            left_mouse_down && alt_down && !gizmo_captures_mouse;
    const float ctrl_drag_threshold = ImGui::GetCurrentContext() != nullptr
            ? std::max(ImGui::GetIO().MouseDragThreshold, 1.0f)
            : 6.0f;
    const float ctrl_drag_threshold_sqr = ctrl_drag_threshold * ctrl_drag_threshold;

    const std::uint64_t left_press_seq = input->GetMousePressSeq(MouseButton::Left);
    bool ctrl_orbit_just_engaged = false;
    if (!raw_ctrl_orbit_down) {
        ctrl_orbit_gesture_active_ = false;
        ctrl_orbit_started_with_press_ = false;
        ctrl_orbit_engaged_ = false;
    } else {
        const bool is_new_left_press = !prev_left_mouse_down_ || (left_press_seq != ctrl_orbit_press_seq_);
        if (!ctrl_orbit_gesture_active_ || is_new_left_press) {
            ctrl_orbit_gesture_active_ = true;
            ctrl_orbit_started_with_press_ = is_new_left_press;
            ctrl_orbit_press_seq_ = left_press_seq;
            ctrl_orbit_anchor_pos_ = ctrl_orbit_started_with_press_
                    ? input->GetMousePressedPosition(MouseButton::Left)
                    : mouse_pos_now;
            ctrl_orbit_engaged_ = false;
        }
        if (!ctrl_orbit_engaged_) {
            const float dist_from_anchor_sqr =
                    static_cast<float>((mouse_pos_now - ctrl_orbit_anchor_pos_).squaredNorm());
            const float max_drag_sqr = ctrl_orbit_started_with_press_
                    ? std::max(dist_from_anchor_sqr, input->GetMouseDragMaxDistanceSqr(MouseButton::Left))
                    : dist_from_anchor_sqr;
            if (max_drag_sqr >= ctrl_drag_threshold_sqr) {
                ctrl_orbit_engaged_ = true;
                ++ctrl_orbit_engagement_seq_;
                ctrl_orbit_just_engaged = true;
            }
        }
    }
    prev_left_mouse_down_ = left_mouse_down;

    if (ctrl_orbit_just_engaged) {
        mouse_position_last_ = ctrl_orbit_anchor_pos_;
    } else if (!mouse_down_) {
        mouse_position_last_ = mouse_pos_now;
    }

    const bool orbit_mouse_down =
            raw_alt_orbit_down || (raw_ctrl_orbit_down && ctrl_orbit_engaged_);
    const bool pan_mouse_down = (middle_mouse_down ||
                                 (left_mouse_down && shift_down && !ctrl_down && !alt_down)) &&
                                !gizmo_captures_mouse;
    const bool dolly_mouse_down = right_mouse_down && alt_down && !gizmo_captures_mouse;
    const bool fly_look_mouse_down = right_mouse_down && !alt_down && !gizmo_captures_mouse;

    mouse_down_ = orbit_mouse_down || pan_mouse_down || dolly_mouse_down || fly_look_mouse_down;

    Vector2i delta = Vector2i::Zero();
    if (mouse_down_) {
        mouse_position_now_ = mouse_pos_now;
        delta = mouse_position_now_ - mouse_position_last_;

        delta[0] *= -1.0f;
        if (orbit_mouse_down || fly_look_mouse_down) {
            horizontal_angle_ += orbit_speed_ * static_cast<float>(delta[0]);
            vertical_angle_ -= orbit_speed_ * static_cast<float>(delta[1]);
            constexpr float kPitchLimit = static_cast<float>(M_PI * 0.5 - 0.01);
            vertical_angle_ = std::clamp(vertical_angle_, -kPitchLimit, kPitchLimit);
        }
        mouse_position_last_ = mouse_position_now_;

        editing_ = true;
    } else {
        editing_ = false;
    }

    const Vector3 direction = {
        std::cos(vertical_angle_) * std::cos(horizontal_angle_),
        std::cos(vertical_angle_) * std::sin(horizontal_angle_),
        std::sin(vertical_angle_)
    };

    Vector3 right = direction.cross(Vector3::UnitZ());
    if (right.isZero(CMP_EPSILON)) {
        right = Vector3::UnitX();
    } else {
        right.normalize();
    }

    auto eye = camera3d_->GetViewMatrixEye();
    auto at = camera3d_->GetViewMatrixAt();

    Vector3 up = right.cross(direction).normalized();
    if (input->GetMouseClickedState(MouseButton::Middle) == MouseClickedState::DoubleClicked) {
        ResetCamera();
        return;
    } else if (pan_mouse_down) {
        const float scale = std::max(distance_, static_cast<float>(camera3d_->GetNear()) * 10.0f) * pan_speed_;
        const Vector3 offset = up * static_cast<float>(delta[1]) * scale +
                               right * static_cast<float>(delta[0]) * scale;
        eye += offset;
        at += offset;
    } else if (orbit_mouse_down) {
        eye = at - direction * distance_;
    } else if (dolly_mouse_down) {
        const float drag_delta = std::abs(delta[0]) >= std::abs(delta[1])
                ? -static_cast<float>(delta[0])
                : -static_cast<float>(delta[1]);
        const float amount = drag_delta *
                             std::max(distance_, static_cast<float>(camera3d_->GetNear()) * 10.0f) *
                             dolly_speed_;
        const Vector3 offset = direction * amount;
        eye += offset;
        at += offset;
    } else if (fly_look_mouse_down) {
        at = eye + direction * distance_;

        if (std::abs(scroll_offset) > CMP_EPSILON) {
            fly_speed_ *= std::pow(1.25f, scroll_offset);
            fly_speed_ = std::clamp(fly_speed_, 0.05f, 500.0f);
        }

        Vector3 movement = Vector3::Zero();
        movement += direction * static_cast<float>(input->GetKeyHeld(KeyCode::W) - input->GetKeyHeld(KeyCode::S));
        movement += right * static_cast<float>(input->GetKeyHeld(KeyCode::D) - input->GetKeyHeld(KeyCode::A));
        movement += Vector3::UnitZ() * static_cast<float>(input->GetKeyHeld(KeyCode::E) - input->GetKeyHeld(KeyCode::Q));
        if (movement.squaredNorm() > CMP_EPSILON2) {
            const float speed_scale = shift_down ? 4.0f : (ctrl_down ? 0.25f : 1.0f);
            const float frame_delta = static_cast<float>(std::clamp(delta_time, 0.0, 0.1));
            const Vector3 offset = movement.normalized() * fly_speed_ * speed_scale * frame_delta;
            eye += offset;
            at += offset;
        }
    } else {
        if (std::abs(scroll_offset) > CMP_EPSILON) {
            Vector3 dolly_direction = direction;
            float dolly_distance = distance_;
            if (zoom_pivot_valid_) {
                const Vector3 to_pivot = zoom_pivot_ - eye;
                if (to_pivot.squaredNorm() > CMP_EPSILON2) {
                    dolly_distance = static_cast<float>(to_pivot.norm());
                    dolly_direction = to_pivot / dolly_distance;
                }
            }
            const float amount = dolly_distance * (1.0f - std::pow(0.8f, scroll_offset));
            const Vector3 offset = dolly_direction * amount;
            eye += offset;
            at += offset;
        }
    }

    SetCameraOrbit(eye, at, up);
}

void Node3DEditor::SetCameraOrbit(const Vector3& eye, const Vector3& at, const Vector3& up) {
    const Vector3 direction = (at - eye).normalized();
    distance_ = std::max(static_cast<float>((at - eye).norm()), static_cast<float>(camera3d_->GetNear()));
    vertical_angle_ = static_cast<float>(std::asin(std::clamp(direction.z(), static_cast<RealType>(-1.0), static_cast<RealType>(1.0))));
    horizontal_angle_ = static_cast<float>(std::atan2(direction.y(), direction.x()));
    camera3d_->SetViewMatrix(eye, at, up);
}

void Node3DEditor::ApplyCameraViewMatrix(const Matrix4& view_matrix) {
    const Matrix4 inverse_view = view_matrix.inverse();
    const Vector3 eye = inverse_view.block<3, 1>(0, 3);
    const Vector3 forward = (-inverse_view.block<3, 1>(0, 2)).normalized();
    const Vector3 up = inverse_view.block<3, 1>(0, 1).normalized();
    const Vector3 at = eye + forward * distance_;

    SetCameraOrbit(eye, at, up);
}

Matrix4 Node3DEditor::ApplyGizmoDeltaToTransform(const Matrix4& original_matrix,
                                                 const float (&object_before_f32)[16],
                                                 const float (&object_after_f32)[16],
                                                 const float (&delta_matrix_f32)[16],
                                                 uint32_t operation) {
    static constexpr float kIdentityF32[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
    };
    if (FloatArraysApproxEqual(object_before_f32, object_after_f32, 0.0f) &&
        FloatArraysApproxEqual(delta_matrix_f32, kIdentityF32, 0.0f)) {
        return original_matrix;
    }

    const Matrix4 delta = FloatArrayToMatrix4(delta_matrix_f32);
    if (!delta.allFinite()) {
        return original_matrix;
    }

    const Matrix3 delta_linear = delta.block<3, 3>(0, 0);
    const Vector3 delta_translation = delta.block<3, 1>(0, 3);

    const uint32_t effective_op = (operation == InvalidGuizmoOperation())
            ? static_cast<uint32_t>(ImGuizmo::UNIVERSAL)
            : operation;
    const bool allows_translate = (effective_op & static_cast<uint32_t>(ImGuizmo::TRANSLATE)) != 0u;
    const bool allows_rotate = (effective_op & static_cast<uint32_t>(ImGuizmo::ROTATE)) != 0u;
    const bool allows_scale =
            (effective_op & static_cast<uint32_t>(ImGuizmo::SCALE | ImGuizmo::SCALEU)) != 0u;

    auto apply_translation = [&]() -> Matrix4 {
        if (delta_translation.squaredNorm() == static_cast<RealType>(0.0)) {
            return original_matrix;
        }
        Matrix4 result = original_matrix;
        result.block<3, 1>(0, 3) += delta_translation;
        return result;
    };

    auto apply_scale = [&]() -> std::optional<Matrix4> {
        const Vector3 diag = delta_linear.diagonal();
        if (diag.x() <= static_cast<RealType>(0.0) ||
            diag.y() <= static_cast<RealType>(0.0) ||
            diag.z() <= static_cast<RealType>(0.0)) {
            return std::nullopt;
        }
        Matrix4 result = original_matrix;
        result.block<3, 3>(0, 0) = original_matrix.block<3, 3>(0, 0) * diag.asDiagonal();
        return result;
    };

    auto apply_rotation = [&]() -> std::optional<Matrix4> {
        const Matrix3 ortho_err = delta_linear.transpose() * delta_linear - Matrix3::Identity();
        const RealType det = delta_linear.determinant();
        if (ortho_err.cwiseAbs().maxCoeff() > static_cast<RealType>(1.0e-3) ||
            det <= static_cast<RealType>(0.99) || det >= static_cast<RealType>(1.01)) {
            return std::nullopt;
        }
        const Quaternion q_delta(delta_linear);
        if (!q_delta.coeffs().allFinite() || q_delta.squaredNorm() <= static_cast<RealType>(0.0)) {
            return std::nullopt;
        }
        const Matrix3 r_delta_so3 = q_delta.normalized().toRotationMatrix();
        Matrix4 result = original_matrix;
        result.block<3, 3>(0, 0) = r_delta_so3 * original_matrix.block<3, 3>(0, 0);
        return result;
    };

    // Unambiguous dispatch when the active ImGuizmo operation selects a single transform family.
    // Avoids any matrix-tolerance heuristic that could swallow tiny rotations (e.g. 1e-6 rad)
    // or tiny scales (e.g. 1 + 1e-6).
    if (allows_translate && !allows_rotate && !allows_scale) {
        return apply_translation();
    }
    if (allows_scale && !allows_translate && !allows_rotate) {
        if (auto scaled = apply_scale()) {
            return *scaled;
        }
    }
    if (allows_rotate && !allows_translate && !allows_scale) {
        if (auto rotated = apply_rotation()) {
            return *rotated;
        }
    }

    // Combined operation mask (e.g. ImGuizmo::UNIVERSAL or auto-dispatch):
    // ImGuizmo::HandleTranslation produces an exact identity 3x3 linear block and
    // ImGuizmo::HandleScale produces exact zero off-diagonals and exact zero translation,
    // so checking exact zeros preserves arbitrarily small non-zero rotation/scale deltas.
    if (allows_translate) {
        const bool exact_identity_linear =
                (delta_linear - Matrix3::Identity()).cwiseAbs().maxCoeff() == static_cast<RealType>(0.0);
        if (exact_identity_linear) {
            return apply_translation();
        }
    }

    if (allows_scale) {
        Matrix3 off_diag = delta_linear;
        off_diag.diagonal().setZero();
        const bool exact_zero_off_diag = off_diag.cwiseAbs().maxCoeff() == static_cast<RealType>(0.0);
        const bool exact_zero_trans = delta_translation.cwiseAbs().maxCoeff() == static_cast<RealType>(0.0);
        if (exact_zero_off_diag && exact_zero_trans) {
            if (auto scaled = apply_scale()) {
                return *scaled;
            }
        }
    }

    if (allows_rotate) {
        const bool pivot_unchanged_f32 =
                std::abs(object_after_f32[12] - object_before_f32[12]) <= 1.0e-4f &&
                std::abs(object_after_f32[13] - object_before_f32[13]) <= 1.0e-4f &&
                std::abs(object_after_f32[14] - object_before_f32[14]) <= 1.0e-4f;
        if (pivot_unchanged_f32) {
            if (auto rotated = apply_rotation()) {
                return *rotated;
            }
        }
    }

    // General fallback: choose left vs right delta composition matching ImGuizmo's f32 output.
    const Matrix4 before_f32_mat = FloatArrayToMatrix4(object_before_f32);
    const Matrix4 after_f32_mat = FloatArrayToMatrix4(object_after_f32);
    const RealType left_err = (delta * before_f32_mat - after_f32_mat).cwiseAbs().maxCoeff();
    const RealType right_err = (before_f32_mat * delta - after_f32_mat).cwiseAbs().maxCoeff();
    return (left_err <= right_err) ? (delta * original_matrix) : (original_matrix * delta);
}

void Node3DEditor::DrawViewManipulator(const ImVec2& position, const ImVec2& size) {
    const Matrix4 original_view = camera3d_->GetViewMatrix();
    const Matrix4 projection = camera3d_->GetProjectionMatrix();
    float view_f32[16];
    float original_view_f32[16];
    float projection_f32[16];
    float model_f32[16];
    CopyMatrix4ToFloatArray(original_view, view_f32);
    std::memcpy(original_view_f32, view_f32, sizeof(view_f32));
    CopyMatrix4ToFloatArray(projection, projection_f32);
    CopyMatrix4ToFloatArray(Matrix4::Identity(), model_f32);

    ImGuizmo::ViewManipulate(view_f32, projection_f32, ImGuizmo::TRANSLATE, ImGuizmo::LOCAL,
                             model_f32, distance_, position, size, 0x10101010);
    // Compare in float32 space so idle frames never quantize an f64 camera pose to float32.
    if (!FloatArraysApproxEqual(view_f32, original_view_f32, 1.0e-5f)) {
        ApplyCameraViewMatrix(FloatArrayToMatrix4(view_f32));
    }
}

void Node3DEditor::OnImGuizmo() {

    ImGuizmo::SetDrawlist();

    ImGuizmo::SetOrthographic(camera3d_->GetProjectionType() == Camera3D::ProjectionType::Orthogonal);

    auto window_width = (float)ImGui::GetWindowWidth();
    float view_manipulate_right = ImGui::GetWindowPos().x + window_width;
    float view_manipulate_top = ImGui::GetWindowPos().y;
    const ImVec2 view_manipulate_position{view_manipulate_right - 128, view_manipulate_top + 50};
    const ImVec2 view_manipulate_size{128, 128};

    if (Editor::GetInstance()->IsPlayActiveOrResetPending()) {
        if (gizmo_drag_tx_.IsTransactionActive() || gizmo_drag_tx_.IsGestureCancelled()) {
            gizmo_drag_tx_.Abandon();
        }
        editing_ = false;
        auto* editor=Editor::GetInstance();
        auto* context=editor->GetEngineContext();
        Node3D* target=nullptr;
        for(Node* node=editor->GetSelected();node && context;node=node->GetParent()) {
            if(context->HasRuntimePoseTarget(node->GetInstanceId())) { target=Object::PointerCastTo<Node3D>(node);break; }
        }
        if(target && editor->IsRuntimeNode(target) && imguizmo_operation_!=InvalidGuizmoOperation()) {
            imguizmo_operation_=ImGuizmo::TRANSLATE;
            const Matrix4 original_matrix=context->GetRuntimePoseTarget(target->GetInstanceId()).value_or(target->GetGlobalTransform()).matrix();
            const Matrix4 view=camera3d_->GetViewMatrix(),projection=camera3d_->GetProjectionMatrix();
            float snap[3]={.0001f,.0001f,.0001f};
            Matrix4 updated_matrix = original_matrix;
            if(ManipulateTransformPreservingPrecision(view, projection, ImGuizmo::TRANSLATE, ImGuizmo::LOCAL,
                                                      original_matrix, snap_guizmo_ ? snap : nullptr,
                                                      &updated_matrix)) {
                context->SetRuntimePoseTarget(target->GetInstanceId(), Affine3(updated_matrix));
            }
            editing_=ImGuizmo::IsUsing();
        }
        DrawViewManipulator(view_manipulate_position, view_manipulate_size);
        return;
    }

    auto* editor_inst = Editor::GetInstance();
    if (auto* ik_session = editor_inst->GetIKGhostSession();
        ik_session != nullptr && ik_session->HasActiveTarget()) {
        if (gizmo_drag_tx_.IsTransactionActive() || gizmo_drag_tx_.IsGestureCancelled()) {
            gizmo_drag_tx_.CommitAndReset(editor_inst->GetEngineContext());
        }
        ImGuizmo::OPERATION ik_op = ImGuizmo::TRANSLATE;
        if (imguizmo_operation_ == ImGuizmo::ROTATE || imguizmo_operation_ == ImGuizmo::UNIVERSAL) {
            ik_op = static_cast<ImGuizmo::OPERATION>(imguizmo_operation_);
        }
        const Matrix4 original_matrix = ik_session->GetTargetPose().matrix();
        const Matrix4 view = camera3d_->GetViewMatrix();
        const Matrix4 projection = camera3d_->GetProjectionMatrix();
        float snap[3] = {0.01f, 0.01f, 0.01f};
        if (ik_op == ImGuizmo::ROTATE) {
            snap[0] = 5.0f;
            snap[1] = 5.0f;
            snap[2] = 5.0f;
        }
        Matrix4 updated_matrix = original_matrix;
        if (ManipulateTransformPreservingPrecision(view, projection, ik_op, ImGuizmo::LOCAL,
                                                   original_matrix, snap_guizmo_ ? snap : nullptr,
                                                   &updated_matrix)) {
            // Only updates interactive preview goal; never mutates SceneTree or SceneCommandStack.
            ik_session->SetTargetPose(Affine3(updated_matrix));
        }
        editing_ = ImGuizmo::IsUsing();
        DrawViewManipulator(view_manipulate_position, view_manipulate_size);
        return;
    }

    auto* context = editor_inst ? editor_inst->GetEngineContext() : nullptr;

    if (imguizmo_operation_ != InvalidGuizmoOperation()) {
        const bool multi_selected = editor_inst->GetSelectionCount() > 1;
        auto* selected = multi_selected ? nullptr : editor_inst->GetSelected();
        auto* selected_node_3d = Object::PointerCastTo<Node3D>(selected);
        if (!selected_node_3d || !selected_node_3d->IsInsideTree() || IsLockedByRobotMotionMode(selected_node_3d)) {
            if (gizmo_drag_tx_.IsTransactionActive() || gizmo_drag_tx_.IsGestureCancelled()) {
                gizmo_drag_tx_.CommitAndReset(context);
            }
            editing_ = false;
            DrawViewManipulator(view_manipulate_position, view_manipulate_size);
            return;
        }

        const bool escape_pressed = ImGui::IsKeyPressed(ImGuiKey_Escape, false);
        if (escape_pressed && gizmo_drag_tx_.IsTransactionActive()) {
            gizmo_drag_tx_.CancelOnEscape(context);
        }

        const Matrix4 original_matrix = selected_node_3d->GetGlobalTransform().matrix();
        const Matrix4 view = camera3d_->GetViewMatrix();
        const Matrix4 projection = camera3d_->GetProjectionMatrix();
        float snap[3] = {1.0f, 1.0f, 1.0f};
        if (imguizmo_operation_ == ImGuizmo::ROTATE) {
            snap[0] = 15.0f;
            snap[1] = 15.0f;
            snap[2] = 15.0f;
        } else if (imguizmo_operation_ == ImGuizmo::SCALE) {
            snap[0] = 0.1f;
            snap[1] = 0.1f;
            snap[2] = 0.1f;
        }

        const ImGuizmo::MODE active_mode =
                (imguizmo_operation_ == ImGuizmo::SCALE || gizmo_mode_ == GizmoMode::Local)
                        ? ImGuizmo::LOCAL
                        : ImGuizmo::WORLD;
        Matrix4 updated_matrix = original_matrix;
        const bool changed = ManipulateTransformPreservingPrecision(
                view,
                projection,
                static_cast<ImGuizmo::OPERATION>(imguizmo_operation_),
                active_mode,
                original_matrix,
                snap_guizmo_ ? snap : nullptr,
                &updated_matrix);

        if (changed && !gizmo_drag_tx_.IsGestureCancelled()) {
            gizmo_drag_tx_.ExecuteMutation(
                    context,
                    "Transform Node",
                    std::make_unique<SetNode3DTransformCommand>(
                            selected_node_3d->GetInstanceId(),
                            Affine3(updated_matrix),
                            true));
        }

        const bool using_gizmo = ImGuizmo::IsUsing();
        const bool mouse_left_down = ImGui::IsMouseDown(ImGuiMouseButton_Left);
        if (!using_gizmo && !mouse_left_down) {
            gizmo_drag_tx_.CommitAndReset(context);
        }

        editing_ = using_gizmo && !gizmo_drag_tx_.IsGestureCancelled();
    } else if (gizmo_drag_tx_.IsTransactionActive() || gizmo_drag_tx_.IsGestureCancelled()) {
        gizmo_drag_tx_.CommitAndReset(context);
        editing_ = false;
    }

    DrawViewManipulator(view_manipulate_position, view_manipulate_size);

}

bool& Node3DEditor::SnapGuizmo() {
    return snap_guizmo_;
}


}

GOBOT_REGISTRATION {
    Class_<Node3DEditor>("Node3DEditor")
        .constructor()(CtorAsRawPtr);

};
